# SpecGuard

Code for **Validation-Guided Post-Hoc Spectral Correction for Frozen Time-Series Forecasters**.

SpecGuard improves completed forecasts with two spectral correctors. SpecSta estimates a frequency-wise gain shared across forecasts; SpecAda predicts forecast-specific band gains. The Static Applicability Score (SAS) uses validation data to choose the corrector for each setting.

![Average test MSE reduction across 144 forecasting settings](pic/results.svg)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or later is recommended. On Windows, activate with `.venv\Scripts\Activate.ps1`.

## Prepare data

Run a frozen forecasting model and save its predictions and targets as an `.npz` file. Required arrays are `train_pred`, `train_target`, `val_pred`, `val_target`, `test_pred`, and `test_target`, all shaped `[samples, horizon, channels]`. For input context, add `train_context`, `val_context`, and `test_context`, shaped `[samples, 336, channels]`. Split the data chronologically and fit standardization on the training period.

## Quick start

```bash
python run.py path/to/frozen_forecasts.npz --output runs/example --device cpu
```

Use `--device cuda:0` for a GPU. The runner fits SpecSta, trains SpecAda, selects a branch on validation, and writes `correctors.pt` and `metrics.json` to the output directory. Its default network uses 8 bands and hidden width 64; use `--bands` and `--hidden` to change them.

The source is organized as `specguard/core.py` (method), `examples/run_cached.py` (training and evaluation), and `run.py` (entry point).

## Citation

If this code is useful, please cite the paper **Validation-Guided Post-Hoc Spectral Correction for Frozen Time-Series Forecasters**.

## License

MIT License; see [LICENSE](LICENSE).
