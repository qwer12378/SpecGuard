"""Train/load one base forecaster and export chronological forecast arrays."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specguard.backbones import PatchTST, iTransformer
from specguard.data import DATA_FILES, FORECASTERS, HORIZONS, ForecastWindows


def build_supervised(name, horizon, channels):
    cls = PatchTST if name == "PatchTST" else iTransformer
    return cls(seq_len=336, pred_len=horizon, n_vars=channels,
               d_model=128, n_heads=8, n_layers=3, d_ff=512,
               patch_len=16, stride=8, dropout=0.1)


@torch.no_grad()
def supervised_mse(model, dataset, batch_size, device):
    model.eval()
    loss, count = 0.0, 0
    for context, target in DataLoader(dataset, batch_size=batch_size):
        pred = model(context.to(device))
        loss += (pred - target.to(device)).square().sum().item()
        count += target.numel()
    return loss / count


def train_supervised(model, train, val, checkpoint, args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.train_lr,
                                  weight_decay=args.train_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                           T_max=args.train_epochs, eta_min=1e-6)
    best, patience = float("inf"), 0
    for epoch in range(args.train_epochs):
        model.train()
        loader = DataLoader(train, batch_size=args.train_batch_size, shuffle=True)
        for context, target in loader:
            context, target = context.to(args.device), target.to(args.device)
            loss = (model(context) - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        value = supervised_mse(model, val, args.train_batch_size, args.device)
        print(f"Base epoch {epoch + 1}: validation MSE {value:.6f}", flush=True)
        if value < best:
            best, patience = value, 0
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
        else:
            patience += 1
            if patience >= args.train_patience:
                break
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))


def load_forecaster(args, train, val):
    if args.model in ("PatchTST", "iTransformer"):
        model = build_supervised(args.model, args.horizon, train.channels).to(args.device)
        checkpoint = args.checkpoint or args.output / "base_checkpoint.pt"
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location=args.device, weights_only=True)
            model.load_state_dict(state.get("state_dict", state))
        else:
            if args.checkpoint:
                raise FileNotFoundError(checkpoint)
            train_supervised(model, train, val, checkpoint, args)
        model.eval()
        return model
    if not args.checkpoint:
        raise ValueError(f"--checkpoint is required for {args.model}")
    if args.model == "Chronos":
        from chronos import ChronosPipeline
        try:
            return ChronosPipeline.from_pretrained(str(args.checkpoint),
                                                    device_map=args.device, dtype=torch.float32)
        except TypeError:
            return ChronosPipeline.from_pretrained(str(args.checkpoint),
                                                    device_map=args.device, torch_dtype=torch.float32)
    import timesfm
    path = args.checkpoint
    if path.is_dir():
        path = path / "torch_model.ckpt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(
            backend="gpu" if str(args.device).startswith("cuda") else "cpu",
            per_core_batch_size=args.batch_size,
            horizon_len=max(args.horizon, 128), context_len=512),
        checkpoint=timesfm.TimesFmCheckpoint(path=str(path), version="torch"))


@torch.no_grad()
def predict(model, name, context, horizon, device, chunk_size):
    if name in ("PatchTST", "iTransformer"):
        return model(context.to(device)).float().cpu()
    batch, length, channels = context.shape
    flattened = context.permute(0, 2, 1).reshape(batch * channels, length)
    pieces = []
    if name == "Chronos":
        for chunk in flattened.split(chunk_size):
            forecast = model.predict(chunk, prediction_length=horizon,
                                     num_samples=1, limit_prediction_length=False)
            pieces.append(forecast.median(dim=1).values.float().cpu())
        flat = torch.cat(pieces)
    else:
        values = [series.numpy() for series in flattened]
        for start in range(0, len(values), chunk_size):
            part = values[start:start + chunk_size]
            point, _ = model.forecast(part, freq=[0] * len(part))
            pieces.append(torch.as_tensor(point[:, :horizon], dtype=torch.float32))
        flat = torch.cat(pieces)
    return flat.reshape(batch, channels, horizon).permute(0, 2, 1).contiguous()


def export_split(args, model, dataset, split):
    size = min(len(dataset), args.max_windows) if args.max_windows else len(dataset)
    dimensions = {"context": (size, 336, dataset.channels),
                  "pred": (size, args.horizon, dataset.channels),
                  "target": (size, args.horizon, dataset.channels)}
    files = {key: np.lib.format.open_memmap(args.output / f"{split}_{key}.npy",
                                              mode="w+", dtype="float32", shape=shape)
             for key, shape in dimensions.items()}
    loader = DataLoader(torch.utils.data.Subset(dataset, range(size)),
                        batch_size=args.batch_size, shuffle=False)
    start = 0
    for context, target in loader:
        forecast = predict(model, args.model, context, args.horizon,
                           args.device, args.forecast_chunk)
        end = start + len(context)
        files["context"][start:end] = context.numpy()
        files["pred"][start:end] = forecast.numpy()
        files["target"][start:end] = target.numpy()
        start = end
    for file in files.values():
        file.flush()
    print(f"Exported {split}: {size} windows", flush=True)
    return size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=FORECASTERS)
    parser.add_argument("--dataset", required=True, choices=tuple(DATA_FILES))
    parser.add_argument("--horizon", required=True, type=int, choices=HORIZONS)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--forecast-chunk", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-epochs", type=int, default=50)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--train-lr", type=float, default=1e-3)
    parser.add_argument("--train-weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-patience", type=int, default=10)
    parser.add_argument("--max-windows", type=int, help="Limit each split for a quick check")
    args = parser.parse_args()
    if min(args.batch_size, args.forecast_chunk, args.train_batch_size,
           args.train_epochs, args.train_patience) < 1:
        parser.error("Batch sizes, chunks, epochs, and patience must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = {split: ForecastWindows(args.data_root, args.dataset, split, args.horizon)
                for split in ("train", "val", "test")}
    model = load_forecaster(args, datasets["train"], datasets["val"])
    sizes = {split: export_split(args, model, dataset, split)
             for split, dataset in datasets.items()}
    (args.output / "metadata.json").write_text(json.dumps({
        "model": args.model, "dataset": args.dataset, "horizon": args.horizon,
        "seed": args.seed, "windows": sizes, "checkpoint": str(args.checkpoint or
            args.output / "base_checkpoint.pt")}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
