"""Environmental predictor construction and training-only selection.

Transforms preserve row order and do not mutate the caller's dataframe. Calendar
identifiers, coordinates, flags and target components are not model inputs.
"""

import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from confoundry.ocean.defaults import TARGET

__all__ = [
    "prepare_inputs",
    "eligible_features",
    "choose_environmental_features",
    "choose_features",
]

EXCLUDED = {
    "time",
    "year",
    "month",
    "row",
    "col",
    "x",
    "y",
    "month_sin",
    "month_cos",
    "WQSF",
    TARGET,
}
ENVIRONMENTAL_INPUTS = {
    "spar": "Surface photosynthetically active radiation: light availability",
    "mlotst": "Mixed-layer thickness: vertical mixing and light environment",
    "thetao": "Mean temperature at depths <=10 m: thermal environment",
    "so": "Mean salinity at depths <=10 m: water-mass and freshwater conditions",
}


def choose_environmental_features(train, maximum=4):
    """Use a prespecified physical subset; never rank it using target values."""
    if maximum < 1:
        raise ValueError("max-features must be positive")
    selected, audit = [], []
    for name, rationale in ENVIRONMENTAL_INPUTS.items():
        x = (
            pd.to_numeric(train[name], errors="coerce")
            if name in train
            else pd.Series(np.nan, index=train.index)
        )
        x = x.replace([np.inf, -np.inf], np.nan)
        coverage = float(x.notna().mean())
        eligible = coverage >= 0.8 and x.nunique() >= 5
        keep = eligible and len(selected) < maximum
        reason = (
            "selected"
            if keep
            else "feature limit"
            if eligible
            else "insufficient coverage or variation"
        )
        if keep:
            selected.append(name)
        audit.append(
            {
                "feature": name,
                "rationale": rationale,
                "train_coverage": coverage,
                "selected": keep,
                "reason": reason,
            }
        )
    if not selected:
        raise ValueError(
            "No sufficiently observed, varying curated environmental predictors"
        )
    return selected, audit


def choose_features(train, maximum=4):
    """Rank training-only associations, excluding target components/coordinates."""
    if maximum < 1:
        raise ValueError("max-features must be positive")
    candidates = [
        c
        for c in train.select_dtypes(include="number").columns
        if c not in EXCLUDED and not c.startswith("abundance_")
    ]
    ranked = []
    clean = {}
    for name in candidates:
        x = train[name].astype(float).replace([np.inf, -np.inf], np.nan)
        if x.notna().mean() < 0.8 or x.nunique() < 5:
            continue
        x = x.fillna(x.median())
        clean[name] = x
        score = float(spearmanr(x, train[TARGET]).statistic)
        if np.isfinite(score):
            ranked.append((name, score))
    ranked.sort(key=lambda item: (-abs(item[1]), item[0]))
    selected = []
    for name, score in ranked:
        if any(
            abs(float(spearmanr(clean[name], clean[other]).statistic)) > 0.9
            for other in selected
        ):
            continue
        selected.append(name)
        if len(selected) == maximum:
            break
    if not selected:
        raise ValueError("No sufficiently observed, varying environmental predictors")
    return selected, [
        {"feature": n, "train_spearman": s, "selected": n in selected}
        for n, s in ranked
    ]


def prepare_inputs(frame):
    """Stateless transformations only; all learned preprocessing is fold-local."""
    result = frame.copy()
    shallow, chlorophyll = [], []
    for name in frame.columns:
        match = re.fullmatch(r"chl_(\d+)p(\d+)m", name)
        if match:
            chlorophyll.append(name)
            if float(match[1] + "." + match[2]) <= 10:
                shallow.append(name)
    if shallow:
        result["chl_mean_le10m"] = (
            frame[shallow].replace([np.inf, -np.inf], np.nan).mean(axis=1)
        )
    result = result.drop(columns=chlorophyll)
    # Calculate the pair from time using the same convention as gather_catalog.
    angle = 2 * np.pi * result.time.dt.month / 12
    result["month_sin"], result["month_cos"] = np.sin(angle), np.cos(angle)
    if {"uo", "vo"}.issubset(result):
        result["current_speed"] = np.hypot(result.uo, result.vo)
    return result


def eligible_features(train):
    """Return (names, audit) for broad environmental/seasonal candidates.

    Supply training data only. Identifiers, quality flags, target components,
    columns with less than 80% finite coverage and fewer than three distinct
    finite values are excluded. The audit records a reason for every column.
    """
    selected, audit = [], []
    for name in train.columns:
        if name in (EXCLUDED - {"month_sin", "month_cos"}) or name.startswith(
            "abundance_"
        ):
            reason = "identifier, quality flag, or target leakage"
        elif not pd.api.types.is_numeric_dtype(train[name]):
            reason = "not numeric"
        else:
            x = train[name].replace([np.inf, -np.inf], np.nan)
            if x.notna().mean() < 0.8:
                reason = "less than 80% finite coverage in earliest training window"
            elif x.nunique() < 3:
                reason = "constant or near-constant in earliest training window"
            else:
                selected.append(name)
                reason = "included"
        audit.append({"variable": name, "reason": reason})
    return selected, audit
