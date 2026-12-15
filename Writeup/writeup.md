---
layout: default
title: Model Research Write-up
permalink: /writeup/
---

# Cross-Sectional Stock Returns Prediction with Temporal Stability Feature Selection

*A research write-up on modeling anonymized stock market data with regularized gradient boosted trees.*

## Abstract

This project studies cross-sectional stock-return prediction using historical market observations and anonymized features supplied by different providers like CrunchDAO. The objective is to rank assets by their expected future return or competition target at each time period, using only the feature columns supplied with the dataset.

The central modeling idea is **temporal-stability feature selection**. Rather than selecting features from one fitted model on one historical sample, the approach fits tree-based models on several historical windows, compares normalized feature importance across those windows, and favors features whose importance is both meaningful and consistent. A regularized gradient-boosting ensemble is then trained and evaluated using period-level Pearson Information Coefficient (IC).

In the latest fold table supplied for this write-up, the 10-fold experiment covers **1,115 periods**, with **1,005 training periods and 110 validation periods per fold**. The reported mean fold IC is **0.06077**.

> **Scope:** This is a competition-oriented research framework. IC and competition diagnostics are predictive-performance measures; they are not, by themselves, evidence of a fully costed or deployable trading strategy.

## 1. Introduction and Problem Statement

The task is a cross-sectional prediction problem over a panel of assets and time periods. Each observation represents an asset in a particular period and contains a set of anonymized input features. The model produces a continuous prediction for each observation. Predictions are evaluated within each period by measuring how well the cross-sectional ordering agrees with the target.

The provider-supplied features are anonymized. Their economic meaning is not assumed, and the project does not claim to reconstruct the underlying feature definitions. The focus is instead on learning useful relationships from the supplied feature matrix while attempting to reduce dependence on features whose apparent importance is isolated to one historical regime.

### Data layout

The uploaded training code expects the following logical structure:

| Field | Meaning |
|---|---|
| `moon` | Time-period / era identifier used to group observations for training and scoring |
| `id` | Asset or observation identifier within a period |
| `Feature_*` | Provider-supplied anonymized predictor columns |
| `target` | Prediction target joined to the feature matrix using `moon` and `id` |

The working dataset has been described as containing approximately **2.7 million observations**. The reported cross-validation snapshot contains **1,115 distinct periods** and **1,150 candidate features**.

## 2. Solution overview

The solution has two main stages:

1. **Temporal-stability feature selection:** fit boosted-tree models over multiple historical windows, normalize their feature importances, and rank features by the ratio of mean importance to importance variability.
2. **Cross-sectional model training:** train regularized tree models under a 10-fold period-stratified validation scheme, evaluate predictions using mean per-period IC, and average model predictions at inference time.

```mermaid
flowchart TD
    A[Panel data: period, asset ID, anonymized features, target] --> B[Select candidate Feature_* columns]
    B --> C[Fit tree models on multiple historical windows]
    C --> D[Normalize feature importance within each model and window]
    D --> E[Combine importances and calculate stability score]
    E --> F[Retain top 50 percent of features]
    F --> G[Train regularized fold models]
    G --> H[Predict each validation period]
    H --> I[Calculate Pearson IC separately per period]
    I --> J[Average period ICs into fold scores]
    G --> K[Save fold models and selected feature list]
    K --> L[Average fold-model predictions at inference]
```

## 3. Temporal stability feature selection

### Motivation

Feature importance can change substantially across market regimes. A feature may appear highly predictive in one historical segment but contribute little or even become unreliable in another. Selecting features from a single fitted model can therefore over-emphasize regime-specific behavior.

The temporal-stability procedure addresses this by measuring feature importance across multiple trailing historical windows. Features that remain useful across windows receive stronger stability scores than features whose importance varies sharply from one window to another.

### Procedure

For each selected historical window:

1. Select the observations belonging to the most recent periods in that window.
2. Fit the configured gradient-boosting model family or families on the window's feature matrix and target.
3. Extract feature importance for every candidate feature.
4. Normalize each importance vector so the total importance within that model/window is on a common scale.
5. Combine the normalized importance vectors when multiple model families are used.



For each feature j, let I(j, w) denote its combined normalized
importance in historical window w.

The mean and standard deviation across historical windows are:

    mu_j = mean(I(j, w))
    sigma_j = std(I(j, w))

The temporal stability score is calculated as:

    S_j = mu_j / (sigma_j + 1e-8)

Features are ranked in descending order of S_j, and the top 50%
are retained.

**Numerical stabilizers:**

- `1e-8`: Prevents division by zero or extremely small standard
  deviations when calculating temporal stability scores.
- `1e-12`: Used when normalizing importance vectors to prevent
  numerical instability when their total importance is close to zero.

### Feature selection experiment used in the CrunchDAO DataCrunch competition

The model configuration which gave consistently good results in DataCrunch:

| Item | Recorded value |
|---|---:|
| Candidate features | 1,150 |
| Historical windows | 200, 300 and 400 periods |
| Selected features | 575 |
| Selection ratio | 50% |

The resulting selection keeps half of the candidate features, prioritizing importance that is more consistent across the evaluated historical windows.

### Model implementation 

- **LightGBM and XGBoost** are both fitted in each selection window.
- Their feature-importance vectors are normalized separately and combined with equal weights (50% LightGBM, 50% XGBoost).
- The default window list is **200, 300 and 400 periods**, with the full available history also evaluated. Duplicate window lengths are skipped when the dataset is smaller than a requested window.
- The top **50%** of features are retained using the same mean-to-standard-deviation stability score.

The method is therefore consistent across the artifacts, while the exact window set and model-family configuration differ between the logged LightGBM experiment and the uploaded LightGBM–XGBoost implementation. These should be treated as related experiment versions, not silently combined into one exact run configuration.

## 4. Predictive model training

### Model families

The model implementation uses an equal-weight ensemble of:

- **LightGBM Regressor**
- **XGBoost Regressor**

Both models use a relatively low learning rate and substantial regularization. The intent is to provide enough capacity to learn non-linear interactions while discouraging the trees from fitting idiosyncratic patterns in individual periods.

### LightGBM model configuration

| Parameter | Value |
|---|---:|
| `n_estimators` | 800 |
| `learning_rate` | 0.02 |
| `num_leaves` | 31 |
| `max_depth` | -1 |
| `min_child_samples` | 200 |
| `subsample` | 0.7 |
| `subsample_freq` | 1 |
| `colsample_bytree` | 0.7 |
| `reg_alpha` | 0.5 |
| `reg_lambda` | 3.0 |

### XGBoost model configuration

| Parameter | Value |
|---|---:|
| `n_estimators` | 800 |
| `learning_rate` | 0.02 |
| `max_depth` | 6 |
| `min_child_weight` | 150 |
| `subsample` | 0.7 |
| `colsample_bytree` | 0.7 |
| `reg_alpha` | 0.5 |
| `reg_lambda` | 3.0 |
| `gamma` | 0.001 |
| `tree_method` | `hist` |

The implementation fills missing feature values with zero before model fitting and prediction. 

### Fold ensemble and inference

Each fold trains one LightGBM model and one XGBoost model on the selected features. Within a fold, the two predictions are averaged with equal weights. At inference time, predictions are averaged across the stored LightGBM fold models and across the stored XGBoost fold models; the two family-level means are then combined 50/50.

This produces an ensemble over both model families and fold-specific fits. The selected feature list and trained models are persisted together in a `joblib` artifact.

## 5. Validation methodology

### Period-stratified 10-fold validation

The validation procedure sorts the available periods, divides their indices into ten chronological buckets, and selects validation periods from each group for every fold. This spreads validation observations across the historical timeline instead of validating on only one contiguous terminal block.

For the reported 1,115-period snapshot, each fold contains:

- **1,005 training periods**
- **110 validation periods**

The model is evaluated separately within each validation period. For period \(t\), the Information Coefficient is the Pearson correlation between the model predictions and the target across assets in that period:

IC_t = PearsonCorr(y_pred(i, t), y_true(i, t))

The fold score is the arithmetic mean of the valid per-period IC values in that fold. The overall reported cross-validation score is the mean of the ten fold scores.

## 6. Cross-validation results

The fold-wise results across a subset of the historical dataset are:

| Fold | Training periods | Validation periods | Mean per-period IC |
|---:|---:|---:|---:|
| 1 | 1,005 | 110 | 0.05408 |
| 2 | 1,005 | 110 | 0.06592 |
| 3 | 1,005 | 110 | 0.05015 |
| 4 | 1,005 | 110 | 0.06236 |
| 5 | 1,005 | 110 | 0.05782 |
| 6 | 1,005 | 110 | 0.06002 |
| 7 | 1,005 | 110 | 0.06401 |
| 8 | 1,005 | 110 | 0.06570 |
| 9 | 1,005 | 110 | 0.06447 |
| 10 | 1,005 | 110 | 0.06318 |
| **Mean** | **1,005** | **110** | **0.06077** |

Summary statistics across the ten fold scores:

| Statistic | IC |
|---|---:|
| Mean | **0.06077** |
| Standard deviation (population) | 0.00500 |
| Minimum | 0.05015 |
| Maximum | 0.06592 |

The fold-level scores are positive in all ten folds. The dispersion provides a basic view of variation across folds.


### Fold-wise IC profile

The chart below visualizes the ten fold scores listed above. Each bar is the mean of the per-period Pearson IC values computed within that fold. The dashed horizontal line marks the overall mean of **0.06077**.

![Fold-wise validation IC across the ten folds](images/fold_wise_validation_ic.png)

The fold scores range from **0.05015 to 0.06592**, with a population standard deviation of approximately **0.00500**. All ten fold means are positive. This provides a compact view of the variation between folds.

### Era-level validation correlation

The following diagnostic contains two views of validation correlation across the displayed era range.

![Per-era Validation CORR and cumulative Validation CORR](images/validation_corr_and_cumulative.webp)

- **Validation CORR (left):** plots the correlation measured separately for each displayed era. The values fluctuate over time, with most observations above zero, occasional negative eras, and peaks around **0.05**. This makes the period-to-period variation visible rather than hiding it inside a single average.
- **Cumulative Validation CORR (right):** the plotted cumulative series rises from approximately zero to approximately **12** over the displayed range. This indicates a positive accumulated correlation contribution across that span, despite the variability in individual eras.
- **Time coverage:** the x-axis labels run approximately from era **0587** to **1187**, a displayed span of roughly 600 era identifiers.


## 7. Competition results and additional diagnostics

The project has been evaluated in multiple anonymized market-prediction competition settings. The following values are reported competition results used for this write-up; they come from different evaluation systems and should not be compared as though they were the same metric.

### Cross-sectional competition result

| Measure | Reported result |
|---|---:|
| Competition prize winnings | **Around $120** |
| Prediction IC | **Approximately 0.06** |

<img width="1581" height="570" alt="Screenshot 2026-12-15 215430" src="https://github.com/user-attachments/assets/1b7e7c89-645e-406b-903d-4a439b1981ce" />
<img width="1522" height="645" alt="Screenshot 2026-06-30 194844" src="https://github.com/user-attachments/assets/2bea540b-a3c6-4cbe-b4ea-914c80adbdd9" />



### Detailed Evaluation Metrics for the last two months of 2026

| Metric | Reported value |
|---|---:|
| Correlation with Meta Model | 0.2607 |
| Sharpe Ratio | **1.3601** |
| Correlation with Target | 0.0210 |
| Predictive correlation with Target | 0.0195 |
| Standard deviation | 0.0154 |
| Feature exposure | 0.2543 |
| Maximum drawdown | -0.0475 |
| Autocorrelation | 0.5151 |

These metrics are presented based on the evaluation of the model on the data supplied by the competition dashboard. They should be interpreted in the context of the corresponding competition scoring and diagnostic definitions. 


### Historical v3.1 validation scores

The next figure shows the cumulative validation series labelled `neutral_correlation` and `neutral_contribution_vs_benchmark`.

![Cumulative v3.1 validation scores](images/cumulative_v3_1_validation_scores.webp)

The **neutral_correlation** series rises overall from approximately **0.03** to **1.33**, with a mid-period decline/flattening before a stronger upward trend later in the plotted interval. The **neutral_contribution_vs_benchmark** series also finishes above its starting value, reaching approximately **0.47**. The curves provide a visual record of these cumulative validation metrics over the displayed dates.

This chart comes from a separate older validation subset that was not used for training. Its x-axis runs from **March 29, 2019** into early **2020**; those dates describe the historical data represented in this plot, not the project's deployment date. These v3.1 cumulative metrics are distinct from the 60-day diagnostics above and from the fold-wise Pearson IC results in Section 6.

## 8. What the method is designed to capture

Because the predictor columns are anonymized, feature selection is based on predictive behavior rather than an asserted economic interpretation. The method is intended to favor features that:

- show meaningful importance across more than one historical window;
- do not derive their ranking solely from a single unusually favorable sample;
- remain useful when importance is normalized across different fitted models; and
- contribute to a compact feature set without retaining every supplied predictor.

The method does not prove that a selected feature has a stable causal relationship with future returns. Importance stability is an empirical selection heuristic and can still be affected by correlated features, regime changes, sample size, and the chosen model family.
