# Resources and pretrained artifacts

This folder is the central location for externally supplied pretrained models, metadata and fitted artifacts. It is kept intentionally empty because we are not using any pre-trained models because of their low performance on anonymized stock datasets.


## Chronos-style forecasters

A pretrained time-series forecaster can be an optional feature/signal generator when the data has a meaningful ordered sequence per instrument. It is not a direct drop-in replacement for a cross-sectional panel model: define how each instrument's history is converted into a forecast, align forecasts to the prediction timestamp without using future data and validate the resulting signal on a chronological holdout. The default training code does not import or invoke Chronos.

## Fitted project models

The default training CLI writes `model.joblib` under `trained_models/tree_ensemble/`. These are fitted artifacts created from the provided dataset.
