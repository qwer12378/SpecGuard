# Validation-Guided Spectral Post-Processing for Time Series Forecasting - [AAAI 2027]

#### 🚀 Improve frozen time series forecasts without retraining the base forecaster.

**SpecGuard** trains SpecSta and SpecAda on historical forecast–target pairs, then uses the validation-set Static Applicability Score (SAS) to choose one corrector for each forecaster–dataset–horizon setting.

Authors: Bin Wang, Fengyu Mao, Hina Birahmani, Peilan He, Guiyuan Jiang, Yanyong Huang, and Feng Hong.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
python examples/demo.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The demo generates a small forecast cache and prints base MSE, SpecGuard MSE, SAS, and the selected corrector. Run `python -m pytest` to check the core operations and chronological data splits.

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

The grid is defined in [`configs/paper_grid.json`](configs/paper_grid.json): four forecasters × nine dataset scopes × four horizons. The data preparation script downloads the ETT CSVs from [ETDataset](https://github.com/zhouhaoyi/ETDataset) and the remaining benchmarks from the dataset archive linked by [iTransformer](https://github.com/thuml/iTransformer). It also accepts an already downloaded folder.

```bash
pip install -e '.[download]'
python scripts/prepare_data.py --download --data-root data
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

`run.py` also accepts a single `.npz` file with `train_pred`, `train_target`, `val_pred`, `val_target`, `test_pred`, and `test_target`, each `[samples, horizon, channels]`. Add matching `*_context` arrays when using context. The scripts and [`specguard/core.py`](specguard/core.py) contain the implementation details.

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
@misc{wang2027specguard,
  title={Validation-Guided Spectral Post-Processing for Time Series Forecasting},
  author={Wang, Bin and Mao, Fengyu and Birahmani, Hina and He, Peilan and Jiang, Guiyuan and Huang, Yanyong and Hong, Feng},
  year={2027}
}
```

## License

MIT License; see [LICENSE](LICENSE).
