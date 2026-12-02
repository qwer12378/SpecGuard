"""Chronological long-term forecasting datasets used by the 144-setting grid."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DATA_FILES = {
    "ECL": "electricity.csv",
    "Weather": "weather.csv",
    "Exchange": "exchange_rate.csv",
    "Traffic-20": "traffic.csv",
    "Solar": "solar_AL.csv",
    "ETTh1": "ETTh1.csv",
    "ETTh2": "ETTh2.csv",
    "ETTm1": "ETTm1.csv",
    "ETTm2": "ETTm2.csv",
}
HORIZONS = (96, 192, 336, 720)
FORECASTERS = ("Chronos", "TimesFM", "PatchTST", "iTransformer")


def read_series(root: Path, name: str) -> np.ndarray:
    if name not in DATA_FILES:
        raise ValueError(f"Unknown dataset: {name}")
    file = Path(root) / DATA_FILES[name]
    if not file.is_file():
        raise FileNotFoundError(f"Missing {file}")
    frame = pd.read_csv(file, header=None if name == "Solar" else 0)
    frame = frame.drop(columns="date", errors="ignore")
    data = frame.to_numpy(dtype=np.float32)
    if name == "Traffic-20":
        if data.shape[1] < 20:
            raise ValueError("Traffic-20 needs at least 20 channels")
        data = data[:, :20]
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f"{file} must contain finite numeric time series")
    return data


def boundaries(name: str, length: int) -> tuple[int, int, int]:
    if name.startswith("ETTh"):
        train, val = 8640, 2880
    elif name.startswith("ETTm"):
        train, val = 34560, 11520
    else:
        train, val = int(length * 0.7), int(length * 0.1)
        return train, int(length * 0.8), length
    if length <= train + val:
        raise ValueError(f"{name} is too short for its ETT split")
    return train, train + val, length


class ForecastWindows(Dataset):
    """Prediction windows with previous context available at split borders."""

    def __init__(self, root: Path, name: str, split: str, horizon: int,
                 context_length: int = 336):
        if split not in ("train", "val", "test") or horizon < 1 or context_length < 1:
            raise ValueError("Invalid split, horizon, or context length")
        data = read_series(root, name)
        train_end, val_end, total = boundaries(name, len(data))
        mean = data[:train_end].mean(axis=0)
        std = data[:train_end].std(axis=0)
        std[std == 0] = 1
        data = (data - mean) / std
        borders = ((0, train_end), (train_end, val_end), (val_end, total))
        first, last = borders[("train", "val", "test").index(split)]
        start = max(0, first - context_length)
        self.data = data[start:last].astype(np.float32, copy=False)
        self.context_length = context_length
        self.horizon = horizon
        self.channels = data.shape[1]
        if len(self) <= 0:
            raise ValueError(f"No {split} windows for {name}, horizon {horizon}")

    def __len__(self) -> int:
        return max(0, len(self.data) - self.context_length - self.horizon + 1)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        middle = index + self.context_length
        return (torch.from_numpy(self.data[index:middle]),
                torch.from_numpy(self.data[middle:middle + self.horizon]))
