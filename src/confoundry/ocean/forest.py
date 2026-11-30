"""Tune a broad-input random forest using pre-2021 forward validation only.

Run: uv run python scripts/tune_plankton_forest.py
"""

import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

from confoundry.ocean.defaults import ROOT, DEFAULT_DATABASE, TARGET
from confoundry.ocean.features import prepare_inputs, eligible_features
from confoundry.ocean.evaluation import (
    metrics,
    bootstrap_r2,
    original_predictions,
    forward_folds,
)


def predict_forest(frame: pd.DataFrame, model_path: str | Path) -> np.ndarray:
    """Predict abundance with a trusted saved forest on raw or prepared rows.

    Raw rows need time and the variables used to derive shallow chlorophyll and
    current speed. Prepared rows may supply every saved predictor directly.
    No observed abundance is required. Joblib models must come from a trusted
    source because loading them executes Python serialization instructions.
    """
    saved = joblib.load(model_path)
    features = saved["features"]
    prepared = frame if set(features).issubset(frame.columns) else prepare_inputs(frame)
    missing = set(features) - set(prepared.columns)
    if missing:
        raise ValueError(f"Missing model inputs: {sorted(missing)}")
    x = prepared[features].replace([np.inf, -np.inf], np.nan)
    return original_predictions(saved["model"], x, saved["log_target"])


def fit_model(x, y, params, logged, trees, seed):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestRegressor(
            **params, n_estimators=trees, random_state=seed, n_jobs=2
        ),
    )
    return model.fit(x, np.log1p(y) if logged else y)


def fit_forest(
    database: str | Path = DEFAULT_DATABASE,
    *,
    output: str | Path = ROOT / "data/norwegian_ocean/forest_expanded",
    configurations: int = 48,
    seed: int = 42,
):
    """Fit forest and return the saved metrics dictionary.

    Paths may be strings or pathlib.Path objects. Existing fitted outputs are
    protected. Scientific defaults and validation are identical to the CLI.
    """
    database = Path(database)
    output = Path(output)
    if configurations < 1:
        raise ValueError("configurations must be positive")
    if output.exists():
        raise ValueError("Choose a new output directory")
    with duckdb.connect(str(database), read_only=True) as con:
        raw = con.sql(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET}>0 AND isfinite({TARGET}) ORDER BY time,row,col"
        ).df()
    frame = prepare_inputs(raw)
    development = frame[frame.time < "2021-01-01"].reset_index(drop=True)
    test = frame[frame.time >= "2021-01-01"].reset_index(drop=True)
    folds = forward_folds(development)
    features, audit = eligible_features(development.iloc[folds[0][0]])
    x = development[features].replace([np.inf, -np.inf], np.nan)
    y = development[TARGET].to_numpy()
    space = {
        "max_depth": [None, 3, 5, 8, 12],
        "min_samples_leaf": [1, 2, 4, 8, 16],
        "max_features": [0.33, 0.66, 1.0],
        "max_samples": [0.65, 0.85, None],
        "criterion": ["squared_error", "poisson"],
        "min_samples_split": [2, 6, 12],
    }
    parameters = list(ParameterSampler(space, n_iter=configurations, random_state=seed))
    trials, best = [], None
    print("Inputs:", features, flush=True)
    print("Forward folds:", [(len(t), len(v)) for t, v in folds], flush=True)
    for i, params in enumerate(parameters):
        for logged in [False, True]:
            scores, predictions = [], []
            for train_indices, valid_indices in folds:
                model = fit_model(
                    x.iloc[train_indices], y[train_indices], params, logged, 250, seed
                )
                pred = original_predictions(model, x.iloc[valid_indices], logged)
                scores.append(float(r2_score(y[valid_indices], pred)))
                predictions.append(pred)
            trial = {
                "parameters": params,
                "log_target": logged,
                "fold_r2": scores,
                "mean_fold_r2": float(np.mean(scores)),
            }
            trials.append(trial)
            if best is None or trial["mean_fold_r2"] > best[0]["mean_fold_r2"]:
                best = trial, predictions
        if (i + 1) % 8 == 0 or i + 1 == len(parameters):
            print(
                f"{2 * (i + 1)}/{2 * len(parameters)} candidates; best mean forward R² {best[0]['mean_fold_r2']:.3f}",
                flush=True,
            )
    selection, cv_predictions = best
    # Selection is now frozen. More trees reduce Monte Carlo variation at refit.
    model = fit_model(
        x, y, selection["parameters"], selection["log_target"], 1000, seed
    )
    test_x = test[features].replace([np.inf, -np.inf], np.nan)
    pred = original_predictions(model, test_x, selection["log_target"])
    train_pred = original_predictions(model, x, selection["log_target"])
    baseline = np.full(len(test), y.mean())
    cv_rows = []
    for (_, indices), p in zip(folds, cv_predictions):
        subset = development.iloc[indices][["time", "row", "col", TARGET]].copy()
        subset["prediction"] = p
        cv_rows.append(subset)
    cv = pd.concat(cv_rows, ignore_index=True)
    report = {
        "features": features,
        "feature_audit": audit,
        "selection": selection,
        "candidate_count": len(trials),
        "training_rows": len(development),
        "test_rows": len(test),
        "test_months": int(test.time.nunique()),
        "final_trees": 1000,
        "train": metrics(y, train_pred),
        "test": metrics(test[TARGET], pred),
        "training_mean_baseline": metrics(test[TARGET], baseline),
        "test_r2_month_bootstrap_95ci": bootstrap_r2(test, pred, seed),
        "pooled_tuning_validation": metrics(cv[TARGET], cv.prediction),
        "scope": "Forward CV selects mean raw-unit R²; 250 trees during search, 1000 at refit on all pre-2021 data. Validation scores are selection-biased. Test 2021 onward was previously inspected; exploratory, not fresh confirmation. Pixels may recur. Zero target is missing.",
        "preprocessing": "Chlorophyll: unweighted mean of available depths <=10m; exclude deeper chlorophyll. Current speed=hypot(uo,vo). Season=sin/cos(2*pi*month/12). Eligibility determined on earliest training window. Fold-local median imputation.",
        "source_database": str(database.resolve()),
        "seed": seed,
    }
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "search.json").write_text(
        json.dumps(trials, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(audit).to_csv(output / "feature_audit.csv", index=False)
    cv.to_csv(output / "tuning_predictions.csv", index=False)
    predictions = test[["time", "row", "col", TARGET]].copy()
    predictions["prediction"], predictions["training_mean"] = pred, baseline
    predictions.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(
        {
            "model": model,
            "features": features,
            "log_target": selection["log_target"],
            "preprocessing": report["preprocessing"],
        },
        output / "forest.joblib",
    )
    # Diagnostic only, never used for selection. Shuffle sine/cosine together.
    groups = {
        "season (sin + cos)": ["month_sin", "month_cos"],
        "currents (u, v, speed)": ["uo", "vo", "current_speed"],
    }
    grouped = {name for values in groups.values() for name in values}
    groups.update({name: [name] for name in features if name not in grouped})
    rng = np.random.default_rng(seed)
    importance = []
    for name, columns in groups.items():
        columns = [c for c in columns if c in features]
        if not columns:
            continue
        drops = []
        for _ in range(20):
            permuted = test_x.copy()
            permuted[columns] = (
                test_x[columns].iloc[rng.permutation(len(test_x))].to_numpy()
            )
            drops.append(
                report["test"]["r2"]
                - r2_score(
                    test[TARGET],
                    original_predictions(model, permuted, selection["log_target"]),
                )
            )
        importance.append(
            {
                "variable": name,
                "r2_drop": float(np.mean(drops)),
                "shuffle_std": float(np.std(drops)),
            }
        )
    importance = pd.DataFrame(importance).sort_values("r2_drop")
    importance.to_csv(output / "test_permutation_importance.csv", index=False)
    visualize(report, predictions, cv, importance, output)
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "selection",
                    "train",
                    "test",
                    "training_mean_baseline",
                    "test_r2_month_bootstrap_95ci",
                ]
            },
            indent=2,
        ),
        flush=True,
    )
    print("Saved to", output, flush=True)

    return report


def visualize(report, test, cv, importance, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, teal, coral, gray = "#193642", "#087f8c", "#c95d50", "#dce5e8"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": gray,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), layout="constrained")
    fig.suptitle(
        f"Random forest · environmental inputs + seasonality\n"
        f"{len(report['features'])} inputs · {report['candidate_count']} candidates · 3 forward validation windows · 1,000 final trees",
        fontsize=18,
        weight="bold",
    )
    ax = axes[0, 0]
    lim = max(test[TARGET].max(), test.prediction.max()) * 1.06
    for year, marker in [(2021, "o"), (2022, "^")]:
        subset = test[test.time.dt.year == year]
        ax.scatter(
            subset[TARGET],
            subset.prediction,
            s=42,
            alpha=0.7,
            marker=marker,
            label=str(year),
        )
    ax.plot([0, lim], [0, lim], "--", color="gray", label="Perfect prediction")
    ax.set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="Observed abundance",
        ylabel="Predicted abundance",
        title=f"Temporal test · R² {report['test']['r2']:.3f} · r {report['test']['pearson_r']:.3f}",
    )
    ax.legend(frameon=False)
    lo, hi = report["test_r2_month_bootstrap_95ci"]
    ax.text(
        0.04,
        0.96,
        f"{len(test)} records / {report['test_months']} months\nMonth-bootstrap R² interval: [{lo:.2f}, {hi:.2f}]",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
    )
    ax = axes[0, 1]
    vals = report["selection"]["fold_r2"] + [
        report["test"]["r2"],
        report["training_mean_baseline"]["r2"],
    ]
    labels = [
        "CV: 2012–13",
        "CV: 2014–15",
        "CV: 2016–20",
        "Test: 2021–22",
        "Test: mean baseline",
    ]
    ax.barh(labels, vals, color=[teal] * 3 + [coral, "#899ba3"])
    for i, v in enumerate(vals):
        ax.text(
            v + (0.015 if v >= 0 else -0.015),
            i,
            f"{v:.3f}",
            ha="left" if v >= 0 else "right",
            va="center",
        )
    ax.axvline(0, color=ink, lw=0.8)
    ax.set(
        xlabel="R² in original abundance units",
        title="Forward validation and later test",
    )
    ax.set_xlim(min(0, min(vals)) - 0.2, max(0, max(vals)) + 0.2)
    ax.invert_yaxis()
    ax = axes[1, 0]
    monthly = test.groupby("time").agg(
        observed=(TARGET, "mean"), predicted=("prediction", "mean"), n=(TARGET, "size")
    )
    positions = np.arange(len(monthly))
    ax.plot(positions, monthly.observed, "o-", color=teal, label="Observed mean")
    ax.plot(positions, monthly.predicted, "s--", color=coral, label="Predicted mean")
    ax.set(
        xticks=positions,
        xticklabels=[f"{t:%Y-%m}\nn={n}" for t, n in zip(monthly.index, monthly.n)],
        ylabel="Mean abundance at sampled pixels",
        title="Test months · gaps compressed; coverage varies",
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False)
    ax = axes[1, 1]
    ax.barh(
        importance.variable,
        importance.r2_drop,
        xerr=importance.shuffle_std,
        color=teal,
        alpha=0.85,
    )
    ax.axvline(0, color=ink, lw=0.8)
    ax.set(
        xlabel="Test R² loss after shuffling (mean ± shuffle SD)",
        title="What the fitted model uses on the test sample",
    )
    ax.tick_params(axis="y", labelsize=10)
    fig.get_layout_engine().set(rect=(0, 0.065, 1, 0.935), h_pad=0.18, w_pad=0.18)
    fig.text(
        0.04,
        0.035,
        "Validation tuned the model; its scores are optimistic. Test has been inspected in earlier experiments. No causal effects inferred.",
        fontsize=10,
    )
    fig.text(
        0.04,
        0.016,
        "Permutation importance is diagnostic, not a selection step; correlated inputs can hide importance. Zero abundance excluded throughout.",
        fontsize=10,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(output / f"forest_results.{ext}", dpi=180)
    plt.close(fig)
