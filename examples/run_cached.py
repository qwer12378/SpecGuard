"""Train and route SpecGuard from already frozen forecast/target arrays.

NPZ keys: train_pred, train_target, val_pred, val_target, test_pred,
test_target; add train_context, val_context, test_context when using context.
Each array is [samples, horizon, channels], except context uses its own
time length. No base forecaster is trained by this script.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specguard import SpecAda, apply_static, fit_static, mse, sas_select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("run_output"))
    parser.add_argument("--bands", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load(args.input, allow_pickle=False)
    required = [f"{split}_{kind}" for split in ("train", "val", "test")
                for kind in ("pred", "target")]
    missing = set(required) - set(data.files)
    if missing:
        parser.error(f"Missing NPZ arrays: {sorted(missing)}")
    tensors = {key: torch.from_numpy(np.asarray(data[key])).float().to(args.device)
               for key in data.files if key in required or key.endswith("_context")}
    for split in ("train", "val", "test"):
        pred, target = tensors[f"{split}_pred"], tensors[f"{split}_target"]
        if pred.shape != target.shape or pred.ndim != 3:
            parser.error(f"{split} pred/target must match [N,H,C]")
    use_context = all(f"{split}_context" in tensors for split in ("train", "val", "test"))
    if any(f"{split}_context" in tensors for split in ("train", "val", "test")) and not use_context:
        parser.error("Provide context arrays for all three splits, or none")
    horizon = tensors["train_pred"].shape[1]
    channels = tensors["train_pred"].shape[2]
    for split in ("val", "test"):
        if tensors[f"{split}_pred"].shape[1:] != (horizon, channels):
            parser.error("All splits must use the same horizon and channels")
    context_length = tensors["train_context"].shape[1] if use_context else 336
    model = SpecAda(horizon, args.bands, args.hidden, context_length, use_context).to(args.device)
    static_gain = fit_static(tensors["train_pred"], tensors["train_target"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    best_val, best_state = float("inf"), None
    n = len(tensors["train_pred"])
    for _ in range(args.epochs):
        model.train()
        for index in torch.randperm(n, device=args.device).split(args.batch_size):
            context = tensors["train_context"][index] if use_context else None
            output = model(tensors["train_pred"][index], context)
            loss = mse(output, tensors["train_target"][index]) + 0.1 * torch.sigmoid(model.gate).square()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            context = tensors["val_context"] if use_context else None
            value = mse(model(tensors["val_pred"], context), tensors["val_target"]).item()
        if value < best_val:
            best_val = value
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        static_val = apply_static(tensors["val_pred"], static_gain)
        sas, selected = sas_select(tensors["val_pred"], static_val, tensors["val_target"])
        base_test = mse(tensors["test_pred"], tensors["test_target"]).item()
        if selected == "SpecSta":
            corrected = apply_static(tensors["test_pred"], static_gain)
        else:
            context = tensors["test_context"] if use_context else None
            corrected = model(tensors["test_pred"], context)
        corrected_test = mse(corrected, tensors["test_target"]).item()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"gain": static_gain.cpu(), "adaptive": best_state,
                "config": {"horizon": horizon, "bands": args.bands,
                           "hidden": args.hidden, "context_length": context_length,
                           "use_context": use_context}}, args.output / "correctors.pt")
    result = {"sas": sas, "selected": selected, "base_test_mse": base_test,
              "corrected_test_mse": corrected_test,
              "promotion_percent": 100 * (base_test - corrected_test) / base_test,
              "adaptive_best_val_mse": best_val}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
