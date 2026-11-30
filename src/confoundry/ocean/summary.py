"""Build a reproducible scientific overview from the local data and fitted reports.

Run: uv run python scripts/visualize_plankton_summary.py
Outputs a PNG, vector PDF/SVG, and the numerical evidence behind the figure.
"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from confoundry.ocean.defaults import ROOT, DEFAULT_DATABASE, TARGET
from confoundry.ocean.evaluation import split_data

BASE = ROOT / "data/norwegian_ocean"
OUT = BASE / "plankton_summary"
INK, MUTED, GRID = "#193642", "#526b77", "#dce5e8"
TEAL, GOLD, CORAL = "#087f8c", "#b88122", "#c95d50"
COLORS = [TEAL, GOLD, CORAL]


def summarize_models(
    database: str | Path = DEFAULT_DATABASE,
    *,
    results: str | Path = BASE,
    output: str | Path = OUT,
) -> Path:
    """Combine observed data with existing benchmark/KAN reports into an overview.

    ``results`` must contain tree_benchmark/metrics.json and
    kan_environmental/metrics.json. Return the PDF path.
    """
    database, results, output = Path(database), Path(results), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database), read_only=True) as con:
        frame = con.sql(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET}>0 AND isfinite({TARGET}) ORDER BY time,row,col"
        ).df()
    splits = split_data(frame, "2016-01-01", "2021-01-01")
    trees = json.loads((results / "tree_benchmark/metrics.json").read_text())
    kan = json.loads((results / "kan_environmental/metrics.json").read_text())
    assert trees["features"] == kan["features"] == ["spar", "mlotst", "thetao", "so"]
    assert trees["split_counts"] == {key: len(value) for key, value in splits.items()}
    assert kan["sampled_counts"] == trees["split_counts"]
    features = trees["features"]
    correlations = pd.DataFrame(
        {
            key: value[features + [TARGET]].corr(method="spearman")[TARGET][features]
            for key, value in splits.items()
        }
    )
    evidence = {
        "rows": len(frame),
        "pixels": len(frame[["row", "col"]].drop_duplicates()),
        "months": int(frame.time.nunique()),
        "columns": len(frame.columns),
        "split_counts": trees["split_counts"],
        "spearman": correlations.to_dict(),
        "scope": "Positive-abundance monthly rows only; units follow source database; no causal interpretation.",
        "sources": [
            str(database.resolve()),
            "data/norwegian_ocean/tree_benchmark/metrics.json",
            "data/norwegian_ocean/kan_environmental/metrics.json",
        ],
        "method_references": [
            "https://scikit-learn.org/stable/modules/cross_validation.html",
            "https://www.imosoceanreport.org.au/time-series/productivity/phytoplankton-production/",
            "https://www.eea.europa.eu/en/analysis/indicators/chlorophyll-in-transitional-coastal-and",
        ],
    }
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(18, 17), facecolor="#f6f8f7")
    fig.text(
        0.05,
        0.966,
        "NORWEGIAN OCEAN  /  DATA → EVIDENCE → FORMULA",
        fontsize=11,
        color=TEAL,
        weight="bold",
    )
    fig.text(
        0.05,
        0.929,
        "What would make a useful plankton index?",
        fontsize=29,
        weight="bold",
    )
    fig.text(
        0.05,
        0.902,
        "The current inputs describe the environment, but predictive relationships do not yet transfer reliably to later years.",
        fontsize=13,
        color=MUTED,
    )
    stats = [
        (f"{len(frame):,}", "retained pixel-months"),
        (str(evidence["pixels"]), "observed pixels"),
        (str(evidence["months"]), "observed months · 2008–2022"),
        ("4", "environmental model inputs"),
    ]
    for x, (value, label) in zip([0.05, 0.28, 0.51, 0.74], stats):
        fig.text(x, 0.859, value, fontsize=27, weight="bold", color=TEAL)
        fig.text(x, 0.839, label, fontsize=11, color=MUTED)
    fig.text(
        0.05,
        0.811,
        "DATA CONTRACT   One row = one pixel × month. Physical CMEMS depth means use depths ≤10 m; target sums five abundance groups.",
        fontsize=10.5,
    )
    fig.text(
        0.05,
        0.795,
        "Zero total abundance is treated as missing. Results concern abundance magnitude at observed positive locations, not presence or absence.",
        fontsize=10.5,
        color=MUTED,
    )

    gs = fig.add_gridspec(
        2, 3, left=0.065, right=0.965, bottom=0.35, top=0.749, hspace=0.68, wspace=0.38
    )

    def panel(position, title, subtitle):
        ax = fig.add_subplot(gs[position])
        ax.set_facecolor("#f6f8f7")
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=13, weight="bold")
        ax.text(0, 1.075, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
        ax.set_axisbelow(True)
        return ax

    ax = panel((0, 0), "01  Sparse, uneven coverage", "Retained observations by year")
    counts = (
        frame.groupby(frame.time.dt.year)
        .size()
        .reindex(range(2008, 2023), fill_value=0)
    )
    ax.bar(
        counts.index,
        counts,
        color=[TEAL if y < 2016 else GOLD if y < 2021 else CORAL for y in counts.index],
        width=0.75,
    )
    ax.set(xticks=[2008, 2012, 2016, 2020, 2022], ylabel="Pixel-month records")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(
        handles=[
            Line2D([0], [0], color=c, lw=5, label=n)
            for c, n in zip(COLORS, ["Train", "Validation", "Test"])
        ],
        frameon=False,
        fontsize=9,
        loc="upper right",
    )

    ax = panel(
        (0, 1),
        "02  Different seasonal samples",
        "Share of each split falling in each calendar month",
    )
    season = pd.DataFrame(
        {
            key: value.time.dt.month.value_counts().reindex(range(1, 13), fill_value=0)
            / len(value)
            * 100
            for key, value in splits.items()
        }
    )
    for i, (key, color) in enumerate(zip(splits, COLORS)):
        ax.plot(
            range(1, 13),
            season[key],
            marker=["o", "s", "^"][i],
            ms=4,
            color=color,
            label=key.title(),
        )
    ax.set(
        xticks=[1, 3, 5, 7, 9, 11],
        xticklabels=["Jan", "Mar", "May", "Jul", "Sep", "Nov"],
        ylabel="% of split records",
        ylim=(0, None),
    )
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    season.to_csv(output / "seasonal_coverage.csv", index_label="month")

    ax = panel(
        (0, 2),
        "03  A changing target distribution",
        "Positive abundance in database units · logarithmic axis",
    )
    for (key, subset), color in zip(splits.items(), COLORS):
        values = np.sort(subset[TARGET].to_numpy())
        ax.step(
            values,
            np.arange(1, len(values) + 1) / len(values),
            where="post",
            color=color,
            lw=2,
            label=f"{key.title()} · median {np.median(values):.1f}",
        )
    ax.set(
        xscale="log",
        xlabel="Summed abundance",
        ylabel="Cumulative fraction",
        ylim=(0, 1.03),
    )
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = panel(
        (1, 0),
        "04  Associations are not stable",
        "Spearman correlation with abundance · descriptive only",
    )
    cmap = LinearSegmentedColormap.from_list(
        "ocean_diverging", [CORAL, "#f7f7f2", TEAL]
    )
    ax.imshow(correlations.to_numpy(), vmin=-1, vmax=1, cmap=cmap, aspect="auto")
    ax.set(
        xticks=range(3),
        xticklabels=["Train", "Validation", "Test"],
        yticks=range(4),
        yticklabels=[
            "Light\nspar",
            "Mixing depth\nmlotst",
            "Temperature\nthetao",
            "Salinity\nso",
        ],
    )
    ax.tick_params(length=0, pad=8)
    for row in range(4):
        for col in range(3):
            ax.text(
                col,
                row,
                f"{correlations.iloc[row, col]:+.2f}",
                ha="center",
                va="center",
                color=INK,
                weight="bold",
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    correlations.to_csv(output / "split_correlations.csv")

    ax = panel(
        (1, 1),
        "05  Complexity has not solved transfer",
        "R² in original abundance units · higher is better",
    )
    names = [
        "KAN",
        "Random forest",
        "Extra Trees",
        "Gradient boosting",
        "Training mean",
    ]
    val = (
        [kan["scores"]["validation"]["r2"]]
        + [
            trees["scores"][key]["validation"]["r2"]
            for key in ["random_forest", "extra_trees", "gradient_boosting"]
        ]
        + [np.nan]
    )
    test = [kan["scores"]["test"]["r2"]] + [
        trees["scores"][key]["test"]["r2"]
        for key in [
            "random_forest",
            "extra_trees",
            "gradient_boosting",
            "training_mean",
        ]
    ]
    for i, (v, t) in enumerate(zip(val, test)):
        if np.isfinite(v):
            ax.plot([v, t], [i, i], color=GRID, lw=3)
        ax.scatter(v, i, color=GOLD, marker="s", s=44, zorder=3)
        ax.scatter(t, i, color=CORAL, marker="^", s=48, zorder=3)
        ax.text(t - 0.025, i - 0.19, f"{t:.2f}", fontsize=9, ha="right", color=CORAL)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set(
        yticks=range(5),
        yticklabels=names,
        xlim=(-0.55, 0.4),
        ylim=(4.6, -0.6),
        xlabel="R²",
    )
    ax.legend(
        handles=[
            Line2D([], [], marker=m, color=c, ls="", label=n)
            for m, c, n in [("s", GOLD, "Validation"), ("^", CORAL, "Test")]
        ],
        frameon=False,
        fontsize=9,
        loc="lower right",
    )
    ax.grid(axis="x", color=GRID, lw=0.6)

    ax = panel(
        (1, 2),
        "06  Limited independent evidence",
        "Distinct observed months, not independent pixel counts",
    )
    month_counts = [s.time.nunique() for s in splits.values()]
    ax.barh(range(3), month_counts, color=COLORS, height=0.5)
    for i, ((key, subset), n) in enumerate(zip(splits.items(), month_counts)):
        ax.text(n + 1, i, f"{n} months / {len(subset)} rows", va="center", fontsize=10)
    ax.set(
        yticks=range(3),
        yticklabels=["Train\n2008–15", "Validation\n2016–20", "Test\n2021–22"],
        xlim=(0, 83),
        xlabel="Observed months",
        ylim=(2.6, -0.6),
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0,
        -0.35,
        "Test has been inspected repeatedly; new validation\nis needed before claiming a dependable formula.",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
    )

    fig.text(
        0.05, 0.284, "PATHS TOWARD A FORMULA", fontsize=12, weight="bold", color=TEAL
    )
    fig.text(
        0.05,
        0.263,
        "Proposed experiments — not demonstrated improvements",
        fontsize=11,
        color=MUTED,
    )
    routes = [
        (
            "1  Audit the target and alignment",
            "Confirm units and sampling effort for all five groups.\nCheck that their sum is a coherent response.\nAudit raster dates, pixel alignment, and daily zeros\nbefore monthly averaging; current filtering is monthly.",
            "Deliverable: a documented, comparable target.",
        ),
        (
            "2  Test a small set of richer inputs",
            "Test a single chlorophyll mean at depths ≤10 m,\nwith independent provenance checked first.\nCompare light × mixing and lagged environmental\ninputs; derive lags from the full raster time series.",
            "Deliverable: a few stable, interpretable predictors.",
        ),
        (
            "3  Validate first, then simplify",
            "Use rolling year blocks, keeping whole months intact;\ncheck spatial transfer with held-out pixel groups.\nFit regularized low-order terms or a small GAM,\nthen retain terms that survive across folds.",
            "Deliverable: a formula that beats the mean across folds.",
        ),
    ]
    for x, (title, body, deliverable) in zip([0.05, 0.365, 0.68], routes):
        fig.text(x, 0.232, title, fontsize=13, weight="bold")
        fig.text(x, 0.211, body, fontsize=10.8, linespacing=1.65, va="top", color=MUTED)
        fig.text(x, 0.127, deliverable, fontsize=10, weight="bold", color=TEAL)
    fig.text(
        0.05,
        0.091,
        "CANDIDATE STRUCTURE  ·  NOT FITTED",
        fontsize=10,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.05,
        0.065,
        r"$\log(1+A)=\beta_0+f_T(T)+f_S(S)+f_L(L)+f_M(M)+\beta_{LM}\,L\log(1+M)$",
        fontsize=19,
    )
    fig.text(
        0.57,
        0.074,
        "A: summed abundance · T: temperature · S: salinity\nL: light · M: mixing depth · f: small, regularized smooth terms",
        fontsize=10,
        color=MUTED,
        linespacing=1.5,
    )
    fig.text(
        0.05,
        0.033,
        "Evidence: local monthly DuckDB + saved KAN/tree reports. All fits use spar, mlotst, thetao, so. No causal effects inferred.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.019,
        "Research context: scikit-learn temporal validation; IMOS light/mixing synthesis; EEA chlorophyll indicator. Full source links and numerical tables accompany this figure.",
        fontsize=9,
        color=MUTED,
    )
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(
            output / f"plankton_overview.{suffix}",
            dpi=180,
            facecolor=fig.get_facecolor(),
        )
    plt.close(fig)
    print(output / "plankton_overview.png")
    return output / "plankton_overview.pdf"
