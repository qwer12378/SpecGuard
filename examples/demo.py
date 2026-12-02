"""Run a small, generated example without downloading a dataset or base model."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.run_cached import run


def main():
    rng = np.random.default_rng(42)
    arrays = {}
    for split, count in (("train", 64), ("val", 24), ("test", 24)):
        target = rng.normal(size=(count, 24, 3)).astype("float32")
        arrays[f"{split}_target"] = target
        arrays[f"{split}_pred"] = (target * 0.8 + 0.03 * rng.normal(size=target.shape)).astype("float32")
        arrays[f"{split}_context"] = rng.normal(size=(count, 48, 3)).astype("float32")
    with TemporaryDirectory() as folder:
        input_path = Path(folder) / "forecasts.npz"
        np.savez(input_path, **arrays)
        result = run(input_path, Path(folder) / "output", epochs=3, batch_size=16)
    print(f"SAS: {result['sas_percent']:+.2f}%")
    print(f"Selected: {result['selected']}")
    print(f"Base test MSE: {result['methods']['No correction']['mse']:.6f}")
    print(f"SpecGuard test MSE: {result['methods']['SpecGuard']['mse']:.6f}")


if __name__ == "__main__":
    main()
