from pathlib import Path

import numpy as np
import pandas as pd

from specguard.data import ForecastWindows, boundaries


def test_chronological_windows_and_train_scaling(tmp_path: Path):
    values = np.arange(1000, dtype=np.float32)
    pd.DataFrame({"date": range(len(values)), "value": values}).to_csv(
        tmp_path / "exchange_rate.csv", index=False)
    train = ForecastWindows(tmp_path, "Exchange", "train", 24, context_length=48)
    val = ForecastWindows(tmp_path, "Exchange", "val", 24, context_length=48)
    test = ForecastWindows(tmp_path, "Exchange", "test", 24, context_length=48)
    assert (len(train), len(val), len(test)) == (629, 77, 177)
    assert np.isclose(train.data[:700].mean(), 0, atol=1e-5)
    assert np.isclose(val.data[48, 0], (700 - 349.5) / values[:700].std())
    assert boundaries("ETTh1", 17420) == (8640, 11520, 17420)
