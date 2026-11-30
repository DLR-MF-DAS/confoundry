"""Compare tree regressors on the existing temporal plankton holdout.

Run: uv run python scripts/benchmark_plankton_regression.py
Selection maximizes validation R² in original abundance units. Test scores are
reported only after all candidate choices are fixed. Zero abundance is missing.
"""

import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

from confoundry.ocean.defaults import DEFAULT_DATABASE, ROOT, TARGET
from confoundry.ocean.features import choose_environmental_features
from confoundry.ocean.evaluation import (
    metrics,
    split_data,
    original_predictions,
    bootstrap_r2,
)


def candidates(seed):
    for name, cls in [
        ("random_forest", RandomForestRegressor),
        ("extra_trees", ExtraTreesRegressor),
    ]:
        for leaf in [2, 5, 15]:
            for depth in [3, None]:
                params = dict(
                    n_estimators=300,
                    min_samples_leaf=leaf,
                    max_depth=depth,
                    max_features=1.0,
                    random_state=seed,
                    n_jobs=2,
                )
                yield name, cls(**params), params
    for leaf in [5, 15]:
        for depth in [1, 2, 3]:
            params = dict(
                n_estimators=200,
                learning_rate=0.03,
                max_depth=depth,
                min_samples_leaf=leaf,
                loss="squared_error",
                random_state=seed,
            )
            yield "gradient_boosting", GradientBoostingRegressor(**params), params


def benchmark_regressors(
    database: str | Path = DEFAULT_DATABASE,
    *,
    output: str | Path = ROOT / "data/norwegian_ocean/tree_benchmark",
    validation_start: str = "2016-01-01",
    test_start: str = "2021-01-01",
    seed: int = 42,
):
    """Benchmark regressors and return the saved metrics dictionary.

    Paths may be strings or pathlib.Path objects. Existing fitted outputs are
    protected. Scientific defaults and validation are identical to the CLI.
    """
    database = Path(database)
    output = Path(output)
    if (output / "metrics.json").exists():
        raise ValueError("Output exists; choose a new --output directory")
    with duckdb.connect(str(database), read_only=True) as con:
        frame = con.sql(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET}>0 "
            f"AND isfinite({TARGET}) ORDER BY time,row,col"
        ).df()
    splits = split_data(frame, validation_start, test_start)
    if any(len(value) < 20 for value in splits.values()):
        raise ValueError("Each temporal split must contain at least 20 rows")
    features, _ = choose_environmental_features(splits["train"])
    x = {k: v[features].replace([np.inf, -np.inf], np.nan) for k, v in splits.items()}
    y = {k: v[TARGET].to_numpy() for k, v in splits.items()}
    winners, trials = {}, []
    for logged in [False, True]:
        for family, estimator, params in candidates(seed):
            model = make_pipeline(SimpleImputer(strategy="median"), estimator)
            model.fit(x["train"], np.log1p(y["train"]) if logged else y["train"])
            prediction = original_predictions(model, x["validation"], logged)
            score = float(r2_score(y["validation"], prediction))
            trial = dict(
                family=family,
                target_transform="log1p" if logged else "raw",
                validation_r2=score,
                parameters=params,
            )
            trials.append(trial)
            if family not in winners or score > winners[family][0]["validation_r2"]:
                winners[family] = trial, model, logged
    # Freeze the choice before computing any test scores; no train+validation refit.
    selected = max(winners, key=lambda name: winners[name][0]["validation_r2"])
    scores, predictions = {}, {}
    for family, (trial, model, logged) in winners.items():
        predictions[family] = original_predictions(model, x["test"], logged)
        scores[family] = dict(
            selection=trial,
            train=metrics(y["train"], original_predictions(model, x["train"], logged)),
            validation=metrics(
                y["validation"], original_predictions(model, x["validation"], logged)
            ),
            test=metrics(y["test"], predictions[family]),
            test_r2_month_bootstrap_95ci=bootstrap_r2(
                splits["test"], predictions[family], seed
            ),
        )
    predictions["training_mean"] = np.full(len(y["test"]), y["train"].mean())
    scores["training_mean"] = {"test": metrics(y["test"], predictions["training_mean"])}
    report = dict(
        features=features,
        split_counts={k: len(v) for k, v in splits.items()},
        test_months=int(splits["test"].time.nunique()),
        selected_by_validation=selected,
        selection="36 candidates; maximize validation R² in original units; train-only imputation; no refit",
        scope="Positive abundance only. Temporal holdout, with recurring pixels. Previously inspected test period: exploratory comparison, not fresh confirmation.",
        validation_start=validation_start,
        test_start=test_start,
        source_database=str(database.resolve()),
        seed=seed,
        scores=scores,
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (output / "trials.json").write_text(
        json.dumps(trials, indent=2, allow_nan=False) + "\n"
    )
    prediction_frame = splits["test"][["time", "row", "col", TARGET]].copy()
    for name, prediction in predictions.items():
        prediction_frame[name] = prediction
    prediction_frame.to_csv(output / "test_predictions.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    limit = max(y["test"].max(), *(p.max() for p in predictions.values())) * 1.05
    for ax, family in zip(axes, winners):
        ax.scatter(y["test"], predictions[family], alpha=0.65, s=24)
        ax.plot([0, limit], [0, limit], "--", color="gray")
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Observed abundance",
            ylabel="Predicted abundance",
            title=f"{family.replace('_', ' ')}\nTest R² = {scores[family]['test']['r2']:.3f}",
        )
    fig.suptitle(
        f"Temporal test: {test_start} onward · {len(y['test'])} observations\n"
        f"Chosen using validation: {selected.replace('_', ' ')}"
    )
    fig.savefig(output / "test_comparison.png", dpi=170)
    fig.savefig(output / "test_comparison.pdf")
    plt.close(fig)
    print(json.dumps(report, indent=2))
    print("Saved to", output)

    return report
