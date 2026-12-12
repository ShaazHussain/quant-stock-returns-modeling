# Cross-Sectional Stock Returns Prediction Modeling

A quant stock modeling approach for predicting continuous stock/asset returns from anonymized, time-indexed panel data.

The central modeling workflow is the temporal-stability feature-selection + LightGBM/XGBoost ensemble generalized from competition-specific anonymized column names to configurable time and asset keys. The second notebook is a reusable data-analysis notebook. The project can be used for experimentation, adaptation and deployment in stockmarket prediction competitions.

## Project layout

```text
quant-stock-returns-modeling/
├── Main/                         # Reusable training, inference, metrics, and I/O code
│   ├── modeling.py               # Main two-stage LightGBM + XGBoost strategy
│   ├── metrics.py                # Per-period IC / rank-IC diagnostics
│   ├── data_io.py                # CSV / Parquet / Feather loading
│   ├── settings.py               # Default paths and schema names
│   ├── train.py                  # Training CLI
│   └── infer.py                  # Inference CLI
├── Scripts/
│   ├── 01_modeling_walkthrough.ipynb
│   └── 02_data_analysis.ipynb
├── Resources/pretrained_models/ 
│   ├── model_registry_template.json
│   └── README.md
├── requirements.txt
└── .gitignore
```

## Expected input schema

The default schema is deliberately generic:

- `period`: time/era identifier (date, week, period number, or another sortable time key).
- `asset_id`: anonymized instrument/entity identifier.
- `target`: continuous return/score to predict.
- Numeric feature columns: every other numeric column in the feature table, unless an explicit feature list is passed to the Python API.

The training feature table and target table are separate by default and are joined on `period` + `asset_id`. Rename the columns in `Main/settings.py` or pass explicit column names to the API/CLI. If a dataset is already merged, split it into an `X` table and a `y` table before calling the training API.

Default file names:

```text
data/features_train.parquet
data/targets_train.parquet
data/features_test.parquet       # optional, for inference
 data/targets_test.parquet       # optional, for evaluation only
```

CSV and Feather files are also supported; change the paths in `Main/settings.py` or use CLI arguments.

## Modeling workflow

1. **Temporal-stability feature selection.** On several recent-period windows, fit one LightGBM and one XGBoost model. Normalize each model's feature importances within a window, average the two model families, then rank features by `mean_importance / (std_importance + epsilon)`. Keep the configured fraction of the most stable features.
2. **Time-bin-stratified folds.** Divide the sorted time periods into chronological quantile bins. For each fold, hold out a rotating subset from each bin, then train LightGBM and XGBoost on the remaining periods.
3. **Equal-weight ensemble.** For each fold, average the LightGBM and XGBoost predictions. Report the average per-period Pearson correlation (IC) for the fold. Save all fold models.
4. **Inference.** Average predictions across all saved LightGBM fold models, average predictions across all XGBoost fold models, then average the two families equally.

The default hyperparameters, 800 estimators per model, four feature-selection windows, 50% feature retention, 10 folds and 10 time bins carry over the supplied strategy. They are configurable through `ModelConfig` in `Main/modeling.py`.

## Quick start

Install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place your files in `data/`, then train from the project root:

```bash
python -m Main.train
```

Run inference:

```bash
python -m Main.infer
```

Useful overrides:

```bash
python -m Main.train \
  --features data/features_train.parquet \
  --targets data/targets_train.parquet \
  --time-col period --id-col asset_id --target-col target \
  --model-dir Resources/trained_models/experiment_01

python -m Main.infer \
  --features data/features_test.parquet \
  --model-dir Resources/trained_models/experiment_01 \
  --output predictions.parquet
```

Open the notebooks in `Scripts/` for a step-by-step modeling walkthrough and a separate exploratory data-analysis workflow.


## Pretrained models / Resources

No pretrained weights or user-specific artifacts were included with the uploaded source files, so this archive does not pretend to contain model weights. `Resources/pretrained_models/` is the location for the existing model artifacts. See `Resources/pretrained_models/README.md` and `Resources/pretrained_models/model_registry_template.json` for an inventory template. A Chronos-style pretrained time-series forecaster can be added as an optional independent signal source, but it is not automatically loaded by the default LightGBM/XGBoost workflow.
