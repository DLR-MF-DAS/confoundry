"""Prune the exported additive KAN equation without consulting test targets.

Greedy backward removal considers individual polynomial terms and entire input
functions. Coefficients are retained, not refitted. At each step the simplest
admissible candidate is selected (ties use validation error). Validation log-MSE
must stay within a fixed tolerance of the original equation's validation error.
"""

import copy
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from confoundry.ocean.kan import (
    TARGET,
    correlation_interval,
    evaluate_polynomial,
    metrics,
    plot_result,
    predict_index,
    split_data,
    transform,
    write_calculator,
)


def prune_polynomial(spec, validation_z, validation_log_y, tolerance=0.05):
    """Remove terms/inputs using validation only; return model and audit trail."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Pruning tolerance must be finite and nonnegative")
    if len(validation_z) == 0:
        raise ValueError("Pruning requires validation observations")
    model = copy.deepcopy(spec)
    powers = np.asarray(model["polynomial"]["powers"], dtype=float).reshape(-1, 3)
    original_terms = int(np.count_nonzero(powers))
    ceiling = spec["log_prediction_ceiling"]

    def loss(weights):
        polynomial = {
            "intercept": spec["polynomial"]["intercept"],
            "powers": weights.tolist(),
        }
        prediction = np.clip(evaluate_polynomial(validation_z, polynomial), 0, ceiling)
        return float(np.mean((prediction - validation_log_y) ** 2))

    initial_error = loss(powers)
    budget = initial_error * (1 + tolerance) + 1e-12
    history = [
        {
            "step": 0,
            "removed": "",
            "terms": original_terms,
            "validation_log_mse": initial_error,
        }
    ]
    while np.any(powers):
        removals = [[(int(j), int(k))] for j, k in zip(*np.nonzero(powers))]
        for j, row in enumerate(powers):
            active = [(j, int(k)) for k in np.flatnonzero(row)]
            if len(active) > 1:
                removals.append(active)
        candidates = []
        for removal in removals:
            candidate = powers.copy()
            for j, k in removal:
                candidate[j, k] = 0
            error = loss(candidate)
            if error <= budget:
                candidates.append(
                    (int(np.count_nonzero(candidate)), error, removal, candidate)
                )
        if not candidates:
            break
        terms, error, removed, powers = min(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )
        history.append(
            {
                "step": len(history),
                "terms": terms,
                "validation_log_mse": error,
                "removed": ", ".join(
                    f"{spec['features'][j]}^{k + 1}" for j, k in removed
                ),
            }
        )
    keep = np.any(powers != 0, axis=1)
    model["features"] = [
        name for name, included in zip(spec["features"], keep) if included
    ]
    model["scaling"] = {name: spec["scaling"][name] for name in model["features"]}
    model["polynomial"]["powers"] = powers[keep].tolist()
    model["architecture"] = (
        "Pruned polynomial exported from additive cubic PyKAN; retained coefficients unchanged"
    )
    # This describes a different equation, not an exact export of the full KAN.
    model.pop("polynomial_max_log_error", None)
    model["pruning"] = {
        "method": "validation-only backward polynomial-term/input removal; no refit",
        "relative_tolerance": tolerance,
        "validation_log_mse_budget": budget,
        "original_validation_log_mse": initial_error,
        "pruned_validation_log_mse": history[-1]["validation_log_mse"],
        "original_terms": original_terms,
        "remaining_terms": int(np.count_nonzero(powers)),
        "removed_inputs": [
            name for name in spec["features"] if name not in model["features"]
        ],
    }
    return model, history


def equation_lines(spec, digits=8):
    lines = [
        "Pruned KAN regression equation",
        "",
        "A_hat = exp(clip(g, 0, "
        + f"{spec['log_prediction_ceiling']:.{digits}g}"
        + ")) - 1",
        f"g = {spec['polynomial']['intercept']:.{digits}g}",
    ]
    for j, (name, powers) in enumerate(
        zip(spec["features"], spec["polynomial"]["powers"]), 1
    ):
        terms = [
            f"{coefficient:+.{digits}g} * z{j}" + (f"^{power}" if power > 1 else "")
            for power, coefficient in enumerate(powers, 1)
            if coefficient != 0
        ]
        lines.append("    " + " ".join(terms))
    lines.extend(["", "Input normalization (training limits; clip before evaluating):"])
    for j, name in enumerate(spec["features"], 1):
        p = spec["scaling"][name]
        lines.append(
            f"z{j} = 1.9 * (clip({name}, {p['low']:.{digits}g}, {p['high']:.{digits}g})"
            f" - {p['low']:.{digits}g}) / {p['high'] - p['low']:.{digits}g} - 0.95"
        )
        lines.append(f"     Missing {name}: substitute {p['median']:.{digits}g}")
    lines.extend(
        [
            "",
            "Units: the same monthly input variables used in the database.",
            "Zero abundance is missing. This estimates observed abundance magnitude, not occurrence.",
            "Displayed coefficients are rounded; pruned_index.json/calculator retain full precision.",
        ]
    )
    return lines


def plot_equation(spec, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = equation_lines(spec, digits=6)
    fig, ax = plt.subplots(figsize=(12, 0.21 * len(lines) + 0.4))
    ax.axis("off")
    ax.text(
        0,
        1,
        "\n".join(lines),
        va="top",
        family="monospace",
        fontsize=10,
        linespacing=1.45,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(output / "pruned_equation.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "pruned_equation.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_input_responses(spec, test, model_path, output):
    """Show observations/predictions at actual inputs and conditional equation curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    features = spec["features"]
    ncols = min(3, max(1, len(features)))
    nrows = max(1, (len(features) + ncols - 1) // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.3 * ncols, 4.6 * nrows),
        squeeze=False,
        layout="constrained",
    )
    predictions = predict_index(test, model_path)
    for ax, name in zip(axes.ravel(), features):
        values = test[name].to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(values)
        limits = spec["scaling"][name]
        low = min(limits["low"], values[valid].min()) if valid.any() else limits["low"]
        high = (
            max(limits["high"], values[valid].max()) if valid.any() else limits["high"]
        )
        grid = np.linspace(low, high, 250)
        probe = pd.DataFrame(
            {
                feature: np.full(len(grid), spec["scaling"][feature]["median"])
                for feature in features
            }
        )
        probe[name] = grid
        ax.scatter(
            values[valid],
            test[TARGET].to_numpy()[valid],
            s=24,
            alpha=0.65,
            color="#667788",
            label="Observed abundance",
        )
        ax.scatter(
            values[valid],
            predictions[valid],
            marker="x",
            s=24,
            color="#167c80",
            label="Equation at actual full inputs",
        )
        ax.plot(
            grid,
            predict_index(probe, model_path),
            color="#b55b25",
            lw=2,
            label="Other inputs fixed at training medians",
        )
        ax.set(
            title=name,
            xlabel=f"{name} (database units)",
            ylabel="Abundance (individuals/m³)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8, frameon=False)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    if not features:
        axes[0, 0].text(
            0.5,
            0.5,
            "Pruning retained a constant equation; no input responses.",
            ha="center",
        )
    fig.suptitle(
        "Pruned equation versus actual environmental inputs\n"
        "Points: held-out observations. Orange lines: conditional responses, not univariate fits.",
        fontsize=12,
    )
    fig.savefig(output / "pruned_input_responses.png", dpi=180)
    fig.savefig(output / "pruned_input_responses.pdf")
    plt.close(fig)


def prune_saved_index(database, model_path, output, tolerance=0.05):
    output, model_path = Path(output), Path(model_path)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "pruned_index.json"
    if destination.exists():
        raise FileExistsError(
            f"Pruned model already exists: {destination}; choose a new output directory"
        )
    spec = json.loads(model_path.read_text())
    with duckdb.connect(str(database), read_only=True) as con:
        frame = con.execute(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET} > 0 "
            f"AND isfinite({TARGET}) ORDER BY time,row,col"
        ).fetchdf()
    splits = split_data(frame, spec["validation_start"], spec["test_start"])
    for key, part in splits.items():
        if len(part) < 2:
            raise ValueError(f"Not enough {key} observations")
        maximum = spec.get("max_rows_per_split", 10000)
        if len(part) > maximum:
            splits[key] = part.sample(maximum, random_state=spec["seed"]).sort_values(
                ["time", "row", "col"]
            )
    validation, test = splits["validation"], splits["test"]
    z = transform(validation, spec["features"], spec["scaling"])
    pruned, history = prune_polynomial(
        spec, z, np.log1p(validation[TARGET].to_numpy()), tolerance
    )
    pruned["source_model"] = str(model_path.resolve())
    destination.write_text(json.dumps(pruned, indent=2, allow_nan=False) + "\n")
    write_calculator(pruned, output / "pruned_index_calculator.py")
    (output / "pruned_equation.txt").write_text(
        "\n".join(equation_lines(pruned)) + "\n"
    )
    pd.DataFrame(history).to_csv(output / "pruning_history.csv", index=False)
    report = {
        "pruning": pruned["pruning"],
        "features": pruned["features"],
        "scores": {},
        "selection": "Pruning consults validation only, never test targets.",
        "evaluation_scope": "Temporal holdout; not a spatial-transfer or causal test.",
    }
    results = []
    for key, part in splits.items():
        prediction = predict_index(part, destination)
        report["scores"][key] = metrics(part[TARGET], prediction)
        rows = part[["time", "row", "col", "x", "y", TARGET]].copy()
        rows["split"], rows["pruned_index"] = key, prediction
        rows["unpruned_index"] = predict_index(part, model_path)
        results.append(rows)
    prediction = predict_index(test, destination)
    report["unpruned_test"] = metrics(test[TARGET], predict_index(test, model_path))
    interval = correlation_interval(test, prediction, spec["seed"])
    report["test_pearson_month_bootstrap_95ci"] = interval
    (output / "pruned_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    pd.concat(results).to_csv(output / "pruned_predictions.csv", index=False)
    plot_result(
        test,
        prediction,
        report["scores"]["test"],
        interval,
        output,
        stem="pruned_vs_actual",
        label="Pruned KAN equation",
    )
    plot_equation(pruned, output)
    plot_input_responses(pruned, test, destination, output)
    print("\n".join(equation_lines(pruned)), flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report
