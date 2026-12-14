# Validation-Guided Spectral Post-Processing for Time Series Forecasting

AAAI 2027 · MIT License · PyTorch

**🚀 Improve time series forecasts in the frequency domain without retraining the base forecaster.**

SpecGuard is a validation-guided spectral post-processing framework that selects between static and forecast-adaptive spectral correction to improve frozen time series forecasts.

| Average MSE reduction | Improved settings | Evaluation settings |
| ---: | ---: | ---: |
| **7.91%** | **91.67%** | **144** |

Authors: Bin Wang, Fengyu Mao, Hina Birahmani, Peilan He, Guiyuan Jiang, Yanyong Huang, and Feng Hong.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
python examples/demo.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The demo generates a small forecast cache and prints base MSE, SpecGuard MSE, SAS, and the selected corrector. Run `python -m pytest` to check the core operations and chronological data splits.

### Run one real-data setting

From the repository root, run PatchTST on ETTh1 with prediction horizon 96:

```bash
bash scripts/quick_start.sh
```

The script downloads ETTh1, trains the base forecaster, exports its forecasts, fits SpecSta and SpecAda, selects a correction with SAS, and prints test metrics. It uses the first 128 windows of each split for a quick run; set `MAX_WINDOWS=256` to use more windows and `DEVICE=cuda:0` for a GPU. Results are saved under `artifacts/quick_start/`.

## Correction modes

| Method | Correction strategy | Selection |
| --- | --- | --- |
| No correction | Original forecast | None |
| SpecSta | Shared frequency-wise gains | Static |
| SpecSta-Bound | Bounded static gains | Static |
| SpecSta-Band | Band-wise static gains | Static |
| SpecAda | Forecast-adaptive band-wise gains | Adaptive |
| **SpecGuard** | **Validation-guided correction** | **SAS** |

## Apply SpecGuard to your own forecaster

Save frozen forecasts and their matching targets in `forecasts.npz`. Each array has shape `[samples, horizon, channels]`:

| Key | Contents |
| --- | --- |
| `train_pred`, `train_target` | Training forecasts and targets |
| `val_pred`, `val_target` | Validation forecasts and targets |
| `test_pred`, `test_target` | Test forecasts and targets |

To use the paper's SpecAda input configuration, also include `train_context`, `val_context`, and `test_context`, each `[samples, context_length, channels]`. Then run:

```bash
python run.py forecasts.npz --output results
```

The same entry point works with any forecaster that provides these arrays.

## Datasets

The full grid uses nine dataset scopes. Put these CSV files in `data/` with the exact names below:

| Dataset scope | File in `data/` | Source |
| --- | --- | --- |
| ECL | `electricity.csv` | [iTransformer benchmark archive](https://github.com/thuml/iTransformer#usage) |
| Weather | `weather.csv` | Same archive |
| Exchange | `exchange_rate.csv` | Same archive |
| Traffic-20 | `traffic.csv` | Same archive; the runner uses its first 20 channels |
| Solar | `solar_AL.csv` | Same archive |
| ETTh1 | `ETTh1.csv` | [ETDataset](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) |
| ETTh2 | `ETTh2.csv` | ETDataset |
| ETTm1 | `ETTm1.csv` | ETDataset |
| ETTm2 | `ETTm2.csv` | ETDataset |

Download and validate all nine scopes from the repository root:

```bash
pip install -e '.[download]'
python scripts/prepare_data.py --download --data-root data
```

If you already have the benchmark CSVs, use `python scripts/prepare_data.py --source-dir /path/to/datasets --data-root data`. For a single scope, add `--datasets ETTh1` (or another name from the table). Preparation checks the files and writes `data/manifest.json`.

The runner uses chronological train/validation/test splits, standardizes values using training data, takes 336 input steps, and evaluates horizons 96, 192, 336, and 720. ETTh and ETTm use their fixed benchmark split boundaries; the other scopes use 70%/10%/20% splits. Dataset loading is defined in [`specguard/data.py`](specguard/data.py).

## Get the four base forecasters

| Forecaster | Model source | Weights or checkpoint |
| --- | --- | --- |
| Chronos | [Official code](https://github.com/amazon-science/chronos-forecasting) | [chronos-t5-small](https://huggingface.co/amazon/chronos-t5-small) |
| TimesFM | [Official v1 code](https://github.com/google-research/timesfm/tree/master/v1) | [timesfm-1.0-200m-pytorch](https://huggingface.co/google/timesfm-1.0-200m-pytorch) |
| PatchTST | [Official code](https://github.com/yuqinie98/PatchTST/tree/main/PatchTST_supervised) | Dataset-specific checkpoints are trained by `scripts/export_forecasts.py` or supplied with `--checkpoint-root` |
| iTransformer | [Official code](https://github.com/thuml/iTransformer) | Dataset-specific checkpoints are trained by `scripts/export_forecasts.py` or supplied with `--checkpoint-root` |

Download the two published foundation-model weights:

```bash
pip install huggingface_hub
hf download amazon/chronos-t5-small --local-dir models/chronos-t5-small
hf download google/timesfm-1.0-200m-pytorch --local-dir models/timesfm-1.0-200m-pytorch
```

Install the inference packages in the environment used for each model: `pip install -e '.[chronos]'` for Chronos and `pip install -e '.[timesfm]'` for TimesFM. TimesFM 1.0 uses the v1 API supplied by `timesfm==1.3.0`.

## Reproduce the 144 settings

The grid is defined in [`configs/paper_grid.json`](configs/paper_grid.json): four forecasters × nine dataset scopes × four horizons. Prepare the datasets above and download the two foundation-model weights before running the full grid:

```bash
python scripts/reproduce.py --data-root data \
  --chronos-path models/chronos-t5-small \
  --timesfm-path models/timesfm-1.0-200m-pytorch \
  --device cuda:0
```

`scripts/reproduce.py` exports base forecasts, fits the correctors, and writes per-setting metrics and an aggregate table under `artifacts/`. Use `--models PatchTST --datasets ETTh1 --horizons 96` for one setting, or `--dry-run` to inspect the commands. Existing supervised checkpoints can be supplied as `MODEL/DATASET/HORIZON.pt` under `--checkpoint-root`.

To reuse frozen forecast caches, import a server `.pt` cache and run the correctors directly:

```bash
python scripts/import_server_cache.py path/to/preds_cache.pt --output artifacts/forecasts/Chronos/ETTh1/H96
python run.py artifacts/forecasts/Chronos/ETTh1/H96 --output artifacts/runs/Chronos/ETTh1/H96 --device cuda:0
python scripts/summarize_results.py --runs artifacts/runs --output artifacts/summary
```

The scripts and [`specguard/core.py`](specguard/core.py) contain the implementation details.

## Main results

Paper results across 144 settings. All entries are percentages. The [per-setting SpecGuard results](results/paper_144.csv) are included for comparison with new runs.

| Method | Avg. ΔMSE ↑ | Imp ↑ | Degr ↓ | No chg | Worst ΔMSE ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| No correction | 0.00 | 0.00 | 0.00 | 100.00 | 0.00 |
| Time domain affine correction | +4.42 | 71.53 | 28.47 | 0.00 | −8.61 |
| δ-Adapter ORC-only | +2.91 | 64.58 | 6.94 | 28.47 | −18.54 |
| SpecSta | +7.07 | 82.64 | 17.36 | 0.00 | −31.46 |
| SpecSta-Bound | +6.91 | 78.47 | 21.53 | 0.00 | −53.79 |
| SpecSta-Band | +4.00 | 72.22 | 27.78 | 0.00 | −42.70 |
| SpecAda | +6.08 | 88.89 | 11.11 | 0.00 | −14.16 |
| **SpecGuard** | **+7.91** | **91.67** | **8.33** | **0.00** | **−14.16** |
| Oracle | +9.05 | 92.36 | 0.00 | 7.64 | 0.00 |

## Citation

```bibtex
@inproceedings{wang2027specguard,
  title={Validation-Guided Spectral Post-Processing for Time Series Forecasting},
  author={Wang, Bin and Mao, Fengyu and Birahmani, Hina and He, Peilan and Jiang, Guiyuan and Huang, Yanyong and Hong, Feng},
  booktitle={Proceedings of the 41st Annual AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

MIT License; see [LICENSE](LICENSE).
