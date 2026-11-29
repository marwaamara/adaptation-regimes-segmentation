# adaptation-regimes-segmentation

Code for comparing adaptation regimes (static, incremental, constant-rate tracking, retraining) of a k-means segmentation model on windowed data streams.

The associated paper is under review. Details will be added here after the review.

## Contents

| Path | What it is |
|---|---|
| `pipeline/trackers.py` | Window-level centroid trackers: static, count-based, constant rate, self-tuning |
| `pipeline/stage*.py` | Pipeline stages: ingestion, mini-batch k-means, CNN encoder and LSTM forecaster, PCA fusion, Ward clustering |
| `debt/indicators.py` | Measurement functions: matched centroid distance, scaler staleness, ID-matched segment churn, forecast error |
| `evaluation/theory_validation.py` | Synthetic streams with known drift |
| `evaluation/computing_runner.py` | Real streams: trackers, deep pipeline, forecast analysis |
| `evaluation/oos_quantisation.py` | Next-window quantisation error, warm and cold controls, mini-batch ablation |
| `evaluation/rate_rule_study.py` | Subsampling and weekly-window study |
| `evaluation/deep_sound_stage.py` | Deep stages on top of a tracker |
| `output/tables_repaired/` | Result files (JSON) |
| `tests/` | Known-answer tests for the measurement functions |

## Data

The data sets are not redistributed here.

- **Online Retail II**: UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D. Place `online_retail_II.xlsx` in `data/`.
- **Olist**: Kaggle, https://doi.org/10.34740/KAGGLE/DSV/195341. Place the CSV files in `data/olist/`, or set the environment variable `OLIST_DIR` to their folder.

## Running

Python 3.13 with the packages in `requirements.txt`.

```
python -m pytest tests
python evaluation/theory_validation.py
python evaluation/computing_runner.py --dataset or_a --seeds 10
python evaluation/computing_runner.py --dataset or_b --seeds 10
python evaluation/computing_runner.py --dataset olist --seeds 10 --no-deep --sil-sample 2000
python evaluation/oos_quantisation.py
python evaluation/rate_rule_study.py
python evaluation/deep_sound_stage.py
```

All random components are seeded.
