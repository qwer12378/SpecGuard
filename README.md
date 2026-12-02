
# Validation-Guided Spectral Post-Processing for Time Series Forecasting -[Paper Accepted by AAAI 2026]

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.

## Get the four base forecasters

SpecGuard runs on forecasts from the following base models. Download or train the base models first, then export their forecasts to the input format below.

| Forecaster | Source and weights |
| --- | --- |
| Chronos | [Official repository](https://github.com/amazon-science/chronos-forecasting); [chronos-t5-small weights](https://huggingface.co/amazon/chronos-t5-small) |
| TimesFM | [Official repository](https://github.com/google-research/timesfm/tree/master/v1); [timesfm-1.0-200m-pytorch weights](https://huggingface.co/google/timesfm-1.0-200m-pytorch) |
| PatchTST | [Official repository](https://github.com/yuqinie98/PatchTST/tree/main/PatchTST_supervised); train and save a checkpoint with its supervised scripts |
| iTransformer | [Official repository](https://github.com/thuml/iTransformer); train and save a checkpoint with its training scripts |

For the two published foundation-model weights:

```bash
pip install huggingface_hub
hf download amazon/chronos-t5-small --local-dir models/chronos-t5-small
hf download google/timesfm-1.0-200m-pytorch --local-dir models/timesfm-1.0-200m-pytorch
```

For PatchTST and iTransformer, obtain the official code and train the dataset-specific checkpoints:

```bash
git clone https://github.com/yuqinie98/PatchTST.git
git clone https://github.com/thuml/iTransformer.git
```

## Prepare forecast arrays

Save the base model's predictions and targets in one `.npz` file. Include `train_pred`, `train_target`, `val_pred`, `val_target`, `test_pred`, and `test_target`, each shaped `[samples, horizon, channels]`. If using input context, also include `train_context`, `val_context`, and `test_context`, each shaped `[samples, context_length, channels]`.

## Run

```bash
python run.py path/to/forecasts.npz --output runs/example --device cpu
```

Use `--device cuda:0` for a GPU. Results are written to `runs/example/metrics.json`, and the fitted correctors are saved as `runs/example/correctors.pt`. Implementation and configurable options are in [`specguard/core.py`](specguard/core.py) and [`examples/run_cached.py`](examples/run_cached.py).

## Main results

Results over 144 forecasting settings, as reported in the paper. All values are percentages; higher Avg. ΔMSE and Imp are better, while lower Degr is better.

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

Please cite **Validation-Guided Spectral Post-Processing for Time Series Forecasting**.

## License

MIT License; see [LICENSE](LICENSE).

