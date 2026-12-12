"""Evaluation helpers for panel-style return prediction."""
import numpy as np
import pandas as pd


def _safe_corr(left, right):
    left = pd.Series(left).astype(float)
    right = pd.Series(right).astype(float)
    valid = left.notna() & right.notna()
    if valid.sum() < 2:
        return np.nan
    a, b = left[valid], right[valid]
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return float(a.corr(b))


def per_period_metrics(
    predictions,
    targets,
    time_col="period",
    id_col="asset_id",
    target_col="target",
    prediction_col="prediction",
):
    """Return per-period Pearson IC and rank IC after joining by row keys."""
    keys = [time_col, id_col]
    required_pred = keys + [prediction_col]
    required_target = keys + [target_col]
    for label, frame, required in (
        ("predictions", predictions, required_pred),
        ("targets", targets, required_target),
    ):
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"{label} is missing required columns: {missing}")

    joined = predictions[required_pred].merge(
        targets[required_target], on=keys, how="inner"
    ).dropna(subset=[prediction_col, target_col])
    rows = []
    for period, group in joined.groupby(time_col, sort=True):
        ic = _safe_corr(group[prediction_col], group[target_col])
        rank_ic = _safe_corr(
            group[prediction_col].rank(method="average"),
            group[target_col].rank(method="average"),
        )
        rows.append({
            time_col: period,
            "n_observations": len(group),
            "ic": ic,
            "rank_ic": rank_ic,
        })
    return pd.DataFrame(rows)


def summarize_period_metrics(metric_frame):
    """Summarize period-level IC values; NaN periods are omitted."""
    if metric_frame.empty:
        return pd.Series(dtype=float, name="value")
    ic = metric_frame["ic"].dropna()
    rank_ic = metric_frame["rank_ic"].dropna()
    if ic.empty:
        return pd.Series({"periods_scored": 0}, dtype=float, name="value")
    return pd.Series({
        "periods_scored": int(ic.size),
        "mean_ic": float(ic.mean()),
        "std_ic": float(ic.std(ddof=0)),
        "positive_ic_fraction": float((ic > 0).mean()),
        "mean_rank_ic": float(rank_ic.mean()) if not rank_ic.empty else np.nan,
        "std_rank_ic": float(rank_ic.std(ddof=0)) if not rank_ic.empty else np.nan,
    }, name="value")
