"""Fit and evaluate SpecGuard from frozen forecast arrays."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specguard import SpecAda, apply_static, mse

SPLITS = ("train", "val", "test")
REQUIRED = tuple(f"{split}_{kind}" for split in SPLITS for kind in ("pred", "target"))


def load_arrays(path: Path):
    if path.is_dir():
        keys = [p.stem for p in path.glob("*.npy")]
        arrays = {key: np.load(path / f"{key}.npy", mmap_mode="r") for key in keys}
    else:
        source = np.load(path, allow_pickle=False)
        arrays = {key: source[key] for key in source.files}
    missing = set(REQUIRED) - set(arrays)
    if missing:
        raise ValueError(f"Missing forecast arrays: {sorted(missing)}")
    context_keys = [f"{split}_context" for split in SPLITS]
    if any(key in arrays for key in context_keys) and not all(key in arrays for key in context_keys):
        raise ValueError("Provide context arrays for all three splits, or none")
    horizon, channels = arrays["train_pred"].shape[1:]
    for split in SPLITS:
        pred, target = arrays[f"{split}_pred"], arrays[f"{split}_target"]
        if pred.ndim != 3 or pred.shape != target.shape or pred.shape[1:] != (horizon, channels):
            raise ValueError(f"{split} pred/target must match [N,H,C] across splits")
        if len(pred) == 0:
            raise ValueError(f"{split} split is empty")
        if context_keys[0] in arrays:
            context = arrays[f"{split}_context"]
            if context.ndim != 3 or len(context) != len(pred) or context.shape[2] != channels:
                raise ValueError(f"{split} context must match [N,context_length,C]")
    return arrays


def get_batch(arrays, split, indices, device, use_context):
    def tensor(key):
        return torch.from_numpy(np.array(arrays[f"{split}_{key}"][indices], copy=True)).float().to(device)
    return tensor("pred"), tensor("target"), tensor("context") if use_context else None


def fit_specsta(arrays, batch_size, device):
    numerator = denominator = None
    for start in range(0, len(arrays["train_pred"]), batch_size):
        pred, target, _ = get_batch(arrays, "train", slice(start, start + batch_size), device, False)
        p = torch.fft.rfft(pred, dim=1)
        y = torch.fft.rfft(target, dim=1)
        num = (p.conj() * y).real.sum((0, 2)).double()
        den = p.abs().square().sum((0, 2)).double()
        numerator = num if numerator is None else numerator + num
        denominator = den if denominator is None else denominator + den
    return (numerator / (denominator + 1e-8)).float()


def band_gain(gain, bands):
    out = gain.clone()
    for section in torch.tensor_split(torch.arange(gain.numel(), device=gain.device),
                                      min(bands, gain.numel())):
        out[section] = gain[section].mean()
    return out


@torch.no_grad()
def evaluate(arrays, split, model, gains, batch_size, device, use_context):
    total = {key: 0.0 for key in ("No correction", "SpecSta", "SpecSta-Bound",
                                     "SpecSta-Band", "SpecAda")}
    count = 0
    model.eval()
    for start in range(0, len(arrays[f"{split}_pred"]), batch_size):
        pred, target, context = get_batch(arrays, split, slice(start, start + batch_size),
                                          device, use_context)
        outputs = {
            "No correction": pred,
            "SpecSta": apply_static(pred, gains["SpecSta"]),
            "SpecSta-Bound": apply_static(pred, gains["SpecSta-Bound"]),
            "SpecSta-Band": apply_static(pred, gains["SpecSta-Band"]),
            "SpecAda": model(pred, context),
        }
        for key, value in outputs.items():
            total[key] += (value - target).square().sum().item()
        count += target.numel()
    return {key: value / count for key, value in total.items()}


def run(input_path: Path, output: Path, *, bands=8, hidden=64, epochs=30,
        batch_size=256, seed=42, device="cpu", lr=3e-4, weight_decay=1e-4,
        gate_penalty=0.1, grad_clip=1.0):
    if bands < 1 or hidden < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("bands, hidden, epochs, and batch_size must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    arrays = load_arrays(input_path)
    use_context = "train_context" in arrays
    horizon = arrays["train_pred"].shape[1]
    context_length = arrays["train_context"].shape[1] if use_context else 336
    model = SpecAda(horizon, bands, hidden, context_length, use_context).to(device)
    static = fit_specsta(arrays, batch_size, device)
    gains = {"SpecSta": static, "SpecSta-Bound": static.clamp(0, 2),
             "SpecSta-Band": band_gain(static, 8)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=1e-6)
    best_val, best_state = float("inf"), None
    train_size = len(arrays["train_pred"])
    for _ in range(epochs):
        model.train()
        for index in torch.randperm(train_size).split(batch_size):
            pred, target, context = get_batch(arrays, "train", index.numpy(), device, use_context)
            loss = mse(model(pred, context), target) + gate_penalty * torch.sigmoid(model.gate).square()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()
        validation = evaluate(arrays, "val", model, gains, batch_size, device, use_context)
        if validation["SpecAda"] < best_val:
            best_val = validation["SpecAda"]
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    validation = evaluate(arrays, "val", model, gains, batch_size, device, use_context)
    base_val = validation["No correction"]
    sas = 100 * (base_val - validation["SpecSta"]) / base_val if base_val > 0 else 0.0
    selected = "SpecSta" if sas > 0 else "SpecAda"
    test = evaluate(arrays, "test", model, gains, batch_size, device, use_context)
    test["SpecGuard"] = test[selected]
    test["Oracle"] = min(test["No correction"], test["SpecSta"], test["SpecAda"])
    base_test = test["No correction"]
    methods = {key: {"mse": value,
                     "delta_mse_percent": 100 * (base_test - value) / base_test
                     if base_test > 0 else 0.0}
               for key, value in test.items()}
    output.mkdir(parents=True, exist_ok=True)
    config = {"horizon": horizon, "bands": bands, "hidden": hidden,
              "context_length": context_length, "use_context": use_context,
              "epochs": epochs, "batch_size": batch_size, "seed": seed,
              "lr": lr, "weight_decay": weight_decay,
              "gate_penalty": gate_penalty, "grad_clip": grad_clip}
    torch.save({"gain": static.cpu(), "adaptive": best_state, "config": config},
               output / "correctors.pt")
    result = {"sas_percent": sas, "selected": selected,
              "adaptive_best_val_mse": best_val, "methods": methods, "config": config}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ file or directory of NPY arrays")
    parser.add_argument("--output", type=Path, default=Path("run_output"))
    parser.add_argument("--bands", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gate-penalty", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    args = parser.parse_args()
    result = run(args.input, args.output, bands=args.bands, hidden=args.hidden,
                 epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                 device=args.device, lr=args.lr, weight_decay=args.weight_decay,
                 gate_penalty=args.gate_penalty, grad_clip=args.grad_clip)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
