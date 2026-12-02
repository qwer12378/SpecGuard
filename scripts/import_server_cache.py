"""Convert a saved server forecast cache into the public NPY layout."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from specguard.data import DATA_FILES, ForecastWindows


def write_array(output, key, value):
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    destination = np.lib.format.open_memmap(output / f"{key}.npy", mode="w+",
                                             dtype="float32", shape=array.shape)
    for start in range(0, len(array), 256):
        destination[start:start + 256] = array[start:start + 256]
    destination.flush()
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=tuple(DATA_FILES))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--horizon", type=int)
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        if split in cache:
            context, pred, target = cache[split][:3]
        else:
            context = None
            pred, target = cache[f"{split}_p"], cache[f"{split}_t"]
        pred = write_array(args.output, f"{split}_pred", pred)
        target = write_array(args.output, f"{split}_target", target)
        if context is None and args.data_root and args.dataset and args.horizon:
            dataset = ForecastWindows(args.data_root, args.dataset, split, args.horizon)
            if len(dataset) != len(pred):
                raise ValueError(f"{split}: cache has {len(pred)} windows; CSV has {len(dataset)}")
            context = np.stack([dataset[index][0].numpy() for index in range(len(dataset))])
        if context is not None:
            write_array(args.output, f"{split}_context", context)
        counts[split] = len(pred)
    (args.output / "metadata.json").write_text(json.dumps({
        "source_cache": str(args.cache), "windows": counts}, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {args.cache} to {args.output}")


if __name__ == "__main__":
    main()
