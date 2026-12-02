"""Run the forecaster × dataset × horizon grid from CSVs to metrics."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper_grid.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--chronos-path", type=Path, help="Downloaded chronos-t5-small folder")
    parser.add_argument("--timesfm-path", type=Path, help="Downloaded TimesFM PyTorch folder")
    parser.add_argument("--checkpoint-root", type=Path,
                        help="Optional supervised checkpoints: MODEL/DATASET/HORIZON.pt")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-settings", type=int)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    models = args.models or config["forecasters"]
    datasets = args.datasets or config["datasets"]
    horizons = args.horizons or config["horizons"]
    for key, selected in (("forecasters", models), ("datasets", datasets), ("horizons", horizons)):
        unknown = set(selected) - set(config[key])
        if unknown:
            parser.error(f"Unknown {key}: {sorted(unknown)}")
    settings = list(itertools.product(models, datasets, horizons))
    if args.max_settings:
        settings = settings[:args.max_settings]
    for model, dataset, horizon in settings:
        label = f"{model}/{dataset}/H{horizon}"
        cache = args.output / "forecasts" / model / dataset / f"H{horizon}"
        run = args.output / "runs" / model / dataset / f"H{horizon}"
        if (run / "metrics.json").is_file() and not args.force:
            print(f"SKIP {label}: metrics already exist", flush=True)
            continue
        if not (cache / "test_pred.npy").is_file() or args.force:
            export = [sys.executable, str(ROOT / "scripts/export_forecasts.py"),
                      "--model", model, "--dataset", dataset, "--horizon", str(horizon),
                      "--data-root", str(args.data_root), "--output", str(cache),
                      "--device", args.device, "--seed", str(config["seed"]),
                      "--train-epochs", str(config["supervised_base"]["epochs"]),
                      "--train-batch-size", str(config["supervised_base"]["batch_size"]),
                      "--train-lr", str(config["supervised_base"]["lr"]),
                      "--train-weight-decay", str(config["supervised_base"]["weight_decay"]),
                      "--train-patience", str(config["supervised_base"]["patience"])]
            checkpoint = None
            if model == "Chronos":
                checkpoint = args.chronos_path
            elif model == "TimesFM":
                checkpoint = args.timesfm_path
            elif args.checkpoint_root:
                path = args.checkpoint_root / model / dataset / f"{horizon}.pt"
                checkpoint = path if path.is_file() else None
            if model in ("Chronos", "TimesFM") and checkpoint is None:
                parser.error(f"Missing --{model.lower()}-path for {label}")
            if checkpoint:
                export += ["--checkpoint", str(checkpoint)]
            if args.max_windows:
                export += ["--max-windows", str(args.max_windows)]
            print(" ".join(export), flush=True)
            if not args.dry_run:
                subprocess.run(export, check=True)
        spec = config["specada"]
        correction = [sys.executable, str(ROOT / "run.py"), str(cache),
                      "--output", str(run), "--device", args.device,
                      "--seed", str(config["seed"])]
        for name in ("bands", "hidden", "epochs", "batch_size", "lr",
                     "weight_decay", "gate_penalty", "grad_clip"):
            correction += ["--" + name.replace("_", "-"), str(spec[name])]
        print(" ".join(correction), flush=True)
        if not args.dry_run:
            subprocess.run(correction, check=True)
    summary = [sys.executable, str(ROOT / "scripts/summarize_results.py"),
               "--runs", str(args.output / "runs"),
               "--output", str(args.output / "summary")]
    print(" ".join(summary), flush=True)
    if not args.dry_run:
        subprocess.run(summary, check=True)


if __name__ == "__main__":
    main()
