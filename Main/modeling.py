"""Temporal-stability selection + LightGBM/XGBoost ensemble.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def _default_lgb_params():
    return {
        "n_estimators": 800,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 200,
        "min_split_gain": 0.0,
        "subsample": 0.7,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "n_jobs": -1,
        "verbose": -1,
    }


def _default_xgb_params():
    return {
        "n_estimators": 800,
        "learning_rate": 0.02,
        "max_depth": 6,
        "min_child_weight": 150,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "gamma": 0.001,
        "tree_method": "hist",
        "n_jobs": -1,
        "verbosity": 0,
    }


@dataclass
class ModelConfig:
    """Research settings; defaults reproduce the supplied model recipe."""
    feature_windows: tuple = (150, 250, 350, 450)
    feature_keep_ratio: float = 0.50
    n_folds: int = 10
    n_time_bins: int = 10
    fill_value: float = 0.0
    random_state: int = 7
    lgb_params: dict = field(default_factory=_default_lgb_params)
    xgb_params: dict = field(default_factory=_default_xgb_params)


def _make_lgb(random_state, params=None):
    model_params = _default_lgb_params()
    if params:
        model_params.update(params)
    model_params["random_state"] = int(random_state)
    return LGBMRegressor(**model_params)


def _make_xgb(random_state, params=None):
    model_params = _default_xgb_params()
    if params:
        model_params.update(params)
    model_params["random_state"] = int(random_state)
    return XGBRegressor(**model_params)


def _clean_features(frame, feature_cols, fill_value=0.0):
    return (
        frame.loc[:, feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(fill_value)
    )


def _select_stable_features(
    frame,
    feature_cols,
    time_col,
    target_col,
    config,
):
    """Rank features by normalized importance stability across recent windows."""
    all_periods = pd.Index(frame[time_col].dropna().unique()).sort_values().to_numpy()
    n_periods = len(all_periods)
    if n_periods < 2:
        return list(feature_cols)

    lgb_importances, xgb_importances = [], []
    used_lengths = set()
    requested_windows = list(config.feature_windows) + [n_periods]

    for window_index, window in enumerate(requested_windows):
        window_size = min(int(window), n_periods)
        if window_size < 2 or window_size in used_lengths:
            continue
        used_lengths.add(window_size)
        selected_periods = all_periods[-window_size:]
        window_frame = frame[frame[time_col].isin(selected_periods)]
        if window_frame.empty:
            continue

        X_window = _clean_features(window_frame, feature_cols, config.fill_value)
        y_window = window_frame[target_col]
        seed = config.random_state + window_index * 17

        model_lgb = _make_lgb(seed, config.lgb_params)
        model_lgb.fit(X_window, y_window)
        lgb_importances.append(model_lgb.feature_importances_)

        model_xgb = _make_xgb(seed + 7, config.xgb_params)
        model_xgb.fit(X_window, y_window)
        xgb_importances.append(model_xgb.feature_importances_)
        print(
            f"    Window={window_size} periods — trained LightGBM + XGBoost"
        )

    if not lgb_importances:
        return list(feature_cols)

    lgb_array = np.vstack(lgb_importances).astype(float)
    xgb_array = np.vstack(xgb_importances).astype(float)

    # Normalize each model/window row so the two families share a common scale.
    lgb_norm = lgb_array / (lgb_array.sum(axis=1, keepdims=True) + 1e-12)
    xgb_norm = xgb_array / (xgb_array.sum(axis=1, keepdims=True) + 1e-12)
    combined = 0.5 * lgb_norm + 0.5 * xgb_norm

    mean_importance = combined.mean(axis=0)
    std_importance = combined.std(axis=0)
    stability_score = mean_importance / (std_importance + 1e-8)

    importance_table = pd.DataFrame({
        "feature": feature_cols,
        "mean_importance": mean_importance,
        "std_importance": std_importance,
        "stability_score": stability_score,
    }).sort_values("stability_score", ascending=False)

    n_keep = max(1, int(len(feature_cols) * config.feature_keep_ratio))
    return importance_table.head(n_keep)["feature"].tolist()


def _stratified_period_folds(periods, n_folds=10, n_time_bins=10):
    """Rotate validation periods within chronological quantile bins.

    This mirrors the supplied period-stratified fold design. It is not a
    forward-chaining split: each fold can train on periods after its validation
    periods. The number of bins is reduced for very short histories so that a
    training set can still exist.
    """
    periods = np.asarray(periods)
    n_periods = len(periods)
    if n_periods < 2:
        raise ValueError("At least two distinct time periods are required.")

    n_bins = min(int(n_time_bins), max(1, n_periods // 2))
    bin_ids = (np.arange(n_periods) / n_periods * n_bins).astype(int)
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    for fold in range(int(n_folds)):
        train_indices, val_indices = [], []
        for bin_number in range(n_bins):
            bin_indices = np.where(bin_ids == bin_number)[0]
            if len(bin_indices) == 0:
                continue
            n_val = max(1, len(bin_indices) // int(n_folds))
            start = (fold * n_val) % len(bin_indices)
            val_positions = np.arange(start, start + n_val) % len(bin_indices)
            is_validation = np.zeros(len(bin_indices), dtype=bool)
            is_validation[val_positions] = True
            val_indices.extend(bin_indices[is_validation].tolist())
            train_indices.extend(bin_indices[~is_validation].tolist())

        if not train_indices or not val_indices:
            raise ValueError(
                "Unable to create non-empty train/validation folds. "
                "Provide more distinct periods or reduce n_time_bins/n_folds."
            )
        yield (
            fold,
            periods[np.asarray(train_indices, dtype=int)].tolist(),
            periods[np.asarray(val_indices, dtype=int)].tolist(),
        )


def _safe_corr(prediction, target):
    prediction = pd.Series(prediction, dtype=float)
    target = pd.Series(target, dtype=float)
    valid = prediction.notna() & target.notna()
    if valid.sum() < 2:
        return np.nan
    if prediction[valid].nunique() < 2 or target[valid].nunique() < 2:
        return np.nan
    return float(prediction[valid].corr(target[valid]))


def _resolve_feature_columns(X, time_col, id_col, feature_cols=None):
    if feature_cols is not None:
        missing = [column for column in feature_cols if column not in X.columns]
        if missing:
            raise ValueError(f"Requested feature columns are missing: {missing}")
        resolved = list(feature_cols)
    else:
        excluded = {time_col, id_col}
        resolved = [
            column for column in X.select_dtypes(include=[np.number]).columns
            if column not in excluded
        ]
    if not resolved:
        raise ValueError(
            "No numeric feature columns found. Pass feature_cols explicitly or "
            "encode non-numeric features before training."
        )
    return resolved


def train_ensemble(
    X_train,
    y_train,
    model_directory_path,
    time_col="period",
    id_col="asset_id",
    target_col="target",
    feature_cols=None,
    config=None,
):
    """Fit the two-stage ensemble and save all fold models.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Feature table containing time_col, id_col, and numeric feature columns.
    y_train : pandas.DataFrame
        Target table containing time_col, id_col, and target_col.
    model_directory_path : path-like
        Directory where ``model.joblib`` will be written.
    """
    config = config or ModelConfig()
    keys = [time_col, id_col]
    for label, data, required in (
        ("X_train", X_train, keys),
        ("y_train", y_train, keys + [target_col]),
    ):
        missing = [column for column in required if column not in data.columns]
        if missing:
            raise ValueError(f"{label} is missing required columns: {missing}")

    feature_cols = _resolve_feature_columns(
        X_train, time_col, id_col, feature_cols=feature_cols
    )
    model_frame = X_train[keys + feature_cols].merge(
        y_train[keys + [target_col]], on=keys, how="inner"
    )
    model_frame = model_frame.dropna(subset=[target_col]).copy()
    periods = pd.Index(model_frame[time_col].dropna().unique()).sort_values().to_numpy()
    n_periods = len(periods)
    if n_periods < 2:
        raise ValueError("Training data must contain at least two labeled periods.")
    if model_frame.empty:
        raise ValueError("No rows remain after joining features and targets.")

    print(f"  Labeled rows: {len(model_frame):,}")
    print(f"  Time periods: {n_periods}   candidate features: {len(feature_cols)}")

    print("  Stage 1 — temporal-stability feature selection (LightGBM + XGBoost)")
    selected_features = _select_stable_features(
        model_frame, feature_cols, time_col, target_col, config
    )
    print(
        f"  Selected {len(selected_features)}/{len(feature_cols)} stable features"
    )

    lgb_models, xgb_models, fold_ics = [], [], []
    print(
        f"  Stage 2 — time-bin-stratified {config.n_folds}-fold "
        f"training across {n_periods} periods"
    )
    for fold, train_periods, validation_periods in _stratified_period_folds(
        periods, config.n_folds, config.n_time_bins
    ):
        train_frame = model_frame[model_frame[time_col].isin(train_periods)]
        validation_frame = model_frame[
            model_frame[time_col].isin(validation_periods)
        ]
        if train_frame.empty or validation_frame.empty:
            raise ValueError(f"Fold {fold} has an empty train or validation frame.")

        X_fold = _clean_features(train_frame, selected_features, config.fill_value)
        y_fold = train_frame[target_col]

        model_lgb = _make_lgb(config.random_state + fold, config.lgb_params)
        model_lgb.fit(X_fold, y_fold)

        model_xgb = _make_xgb(
            config.random_state + 1_000 + fold, config.xgb_params
        )
        model_xgb.fit(X_fold, y_fold)

        period_ics = []
        for period in validation_periods:
            group = validation_frame[validation_frame[time_col] == period]
            if len(group) < 2:
                continue
            X_group = _clean_features(group, selected_features, config.fill_value)
            prediction = 0.5 * model_lgb.predict(X_group) + 0.5 * model_xgb.predict(X_group)
            correlation = _safe_corr(prediction, group[target_col])
            if np.isfinite(correlation):
                period_ics.append(correlation)

        fold_ic = float(np.mean(period_ics)) if period_ics else np.nan
        fold_ics.append(fold_ic)
        lgb_models.append(model_lgb)
        xgb_models.append(model_xgb)
        print(
            f"    Fold {fold + 1:2d}: train={len(train_periods)} periods  "
            f"validation={len(validation_periods)} periods  IC={fold_ic:+.5f}"
        )

    finite_ics = np.asarray(fold_ics, dtype=float)
    finite_ics = finite_ics[np.isfinite(finite_ics)]
    if finite_ics.size:
        print(
            f"  Mean fold IC = {finite_ics.mean():+.5f} "
            f"(std = {finite_ics.std():.5f})"
        )
    else:
        print("  Mean fold IC unavailable (all validation groups were unscorable).")

    model_directory_path = Path(model_directory_path)
    model_directory_path.mkdir(parents=True, exist_ok=True)
    artifact = {
        "lgb_models": lgb_models,
        "xgb_models": xgb_models,
        "features": selected_features,
        "schema": {
            "time_col": time_col,
            "id_col": id_col,
            "target_col": target_col,
            "prediction_col": "prediction",
        },
        "config": config,
        "fold_ics": fold_ics,
        "n_training_periods": n_periods,
    }
    artifact_path = model_directory_path / "model.joblib"
    joblib.dump(artifact, artifact_path)
    print(f"  Saved model artifact: {artifact_path}")
    return artifact


def infer_ensemble(
    X_test,
    model_directory_path,
    time_col=None,
    id_col=None,
    prediction_col="prediction",
):
    """Generate predictions by averaging saved folds and both model families."""
    artifact_path = Path(model_directory_path) / "model.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    schema = artifact.get("schema", {})
    time_col = time_col or schema.get("time_col", "period")
    id_col = id_col or schema.get("id_col", "asset_id")
    prediction_col = prediction_col or schema.get("prediction_col", "prediction")
    features = artifact["features"]

    missing = [column for column in [time_col, id_col] + features if column not in X_test.columns]
    if missing:
        raise ValueError(f"X_test is missing required columns: {missing}")
    X = _clean_features(X_test, features, artifact.get("config", ModelConfig()).fill_value)

    lgb_models = artifact["lgb_models"]
    xgb_models = artifact["xgb_models"]
    if not lgb_models or not xgb_models:
        raise ValueError("Saved artifact does not contain fitted models.")

    predictions_lgb = np.mean([model.predict(X) for model in lgb_models], axis=0)
    predictions_xgb = np.mean([model.predict(X) for model in xgb_models], axis=0)
    predictions = 0.5 * predictions_lgb + 0.5 * predictions_xgb

    return pd.DataFrame({
        time_col: X_test[time_col].to_numpy(),
        id_col: X_test[id_col].to_numpy(),
        prediction_col: predictions,
    }, index=X_test.index)
