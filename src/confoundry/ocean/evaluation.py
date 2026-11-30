"""Validation splits, scores and month-block uncertainty calculations.

Temporal splits test transfer to later dates. Month-grouped folds test same-month
interpolation across the period; they do not measure future-year performance.
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from confoundry.ocean.defaults import TARGET

__all__ = [
    "split_data",
    "month_folds",
    "forward_folds",
    "metrics",
    "bootstrap_r2",
    "correlation_interval",
]


def split_data(frame, validation_start, test_start):
    """Keep entire dates together; later data never enters training."""
    validation_start, test_start = (
        pd.Timestamp(validation_start),
        pd.Timestamp(test_start),
    )
    if validation_start >= test_start:
        raise ValueError("validation-start must precede test-start")
    return {
        "train": frame[frame.time < validation_start].copy(),
        "validation": frame[
            (frame.time >= validation_start) & (frame.time < test_start)
        ].copy(),
        "test": frame[frame.time >= test_start].copy(),
    }


def metrics(observed, predicted):
    """Return raw/log1p R², correlations, RMSE and MAE for nonnegative abundance.

    Constant predictions have null correlations. Inputs must be finite and
    aligned; scores describe prediction and are not causal effect estimates.
    """
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    varying = np.ptp(observed) > 0 and np.ptp(predicted) > 0
    return {
        "n": len(observed),
        "pearson_r": float(pearsonr(observed, predicted).statistic)
        if varying
        else None,
        "spearman_rho": float(spearmanr(observed, predicted).statistic)
        if varying
        else None,
        "r2": float(r2_score(observed, predicted)),
        "log1p_r2": float(r2_score(np.log1p(observed), np.log1p(predicted))),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "mae": float(mean_absolute_error(observed, predicted)),
    }


def correlation_interval(test, predictions, seed):
    """Bootstrap whole months, not independent neighboring pixel observations."""
    groups = [
        np.flatnonzero(test.time.to_numpy() == time) for time in test.time.unique()
    ]
    rng = np.random.default_rng(seed)
    values = []
    y = test[TARGET].to_numpy()
    for _ in range(1000):
        indices = np.concatenate(
            [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        )
        if np.ptp(y[indices]) > 0 and np.ptp(predictions[indices]) > 0:
            values.append(float(pearsonr(y[indices], predictions[indices]).statistic))
    return np.quantile(values, [0.025, 0.975]).tolist() if values else None


def original_predictions(model, x, logged):
    values = model.predict(x)
    return np.maximum(0, np.expm1(values) if logged else values)


def bootstrap_r2(frame, predictions, seed):
    """Sample entire months to retain within-month spatial dependence."""
    groups = list(frame.groupby("time").indices.values())
    rng = np.random.default_rng(seed)
    observed = frame[TARGET].to_numpy()
    scores = []
    for _ in range(2000):
        indices = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        if np.ptp(observed[indices]) > 0:
            scores.append(r2_score(observed[indices], predictions[indices]))
    return np.quantile(scores, [0.025, 0.975]).tolist()


def forward_folds(frame):
    """Return positional train/validation indices for three forward windows.

    Windows begin in 2012, 2014 and 2016 and end before 2014, 2016 and 2021.
    Each training set strictly precedes its validation dates. Every split needs
    at least 20 rows. Use `month_folds` for contemporaneous grouped validation.
    """
    folds = []
    for start, end in [
        ("2012-01-01", "2014-01-01"),
        ("2014-01-01", "2016-01-01"),
        ("2016-01-01", "2021-01-01"),
    ]:
        train = np.flatnonzero((frame.time < start).to_numpy())
        validation = np.flatnonzero(
            ((frame.time >= start) & (frame.time < end)).to_numpy()
        )
        if min(len(train), len(validation)) < 20:
            raise ValueError("Not enough data for forward validation windows")
        folds.append((train, validation))
    return folds


def month_folds(frame, seed):
    """Return five shuffled folds, keeping an exact timestamp in one fold.

    The frame must contain at least five distinct monthly timestamps in time.
    Indices are positional. Training may include later years than validation;
    this assesses same-month interpolation, not future-year transfer.
    """
    return list(
        GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
            frame, groups=frame.time
        )
    )


def association_interval(x, y, groups):
    valid = np.isfinite(x) & np.isfinite(y)
    score = float(spearmanr(x[valid], y[valid]).statistic)
    rng = np.random.default_rng(17)
    scores = []
    for _ in range(500):
        indices = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        indices = indices[valid[indices]]
        if np.ptp(x[indices]) and np.ptp(y[indices]):
            scores.append(float(spearmanr(x[indices], y[indices]).statistic))
    return score, *np.quantile(scores, [0.025, 0.975])
