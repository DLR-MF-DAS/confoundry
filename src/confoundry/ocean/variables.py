"""Contemporaneous variable diagnostics with repeated whole-month validation.

uv run python scripts/report_plankton_variables.py
"""

import json
from pathlib import Path
import textwrap

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline

from confoundry.ocean.features import prepare_inputs, eligible_features
from confoundry.ocean.defaults import DEFAULT_DATABASE, TARGET, ROOT
from confoundry.ocean.evaluation import month_folds, association_interval

OUT = ROOT / "data/norwegian_ocean/variable_report"
PDF = ROOT / "output/pdf/plankton_variable_report.pdf"
LABELS = {
    "spar": "Light (spar)",
    "mlotst": "Mixed-layer depth",
    "thetao": "Shallow temperature",
    "so": "Shallow salinity",
    "tcc": "Cloud cover",
    "tp": "Precipitation",
    "bottomT": "Bottom temperature",
    "uo": "Eastward current",
    "vo": "Northward current",
    "current_speed": "Current speed",
    "chl_mean_le10m": "Shallow chlorophyll",
    "month_sin": "Season: sine",
    "month_cos": "Season: cosine",
}


def report_variables(
    database: str | Path = DEFAULT_DATABASE,
    *,
    output: str | Path = OUT,
    pdf: str | Path = PDF,
):
    """Write a contemporaneous variable report; return its numerical summary.

    Uses three repeats of five whole-month folds and fixed forests. Input/output
    paths are explicit; no model is selected using the resulting scores.
    """
    database, output, pdf = Path(database), Path(output), Path(pdf)
    if (output / "summary.json").exists():
        raise FileExistsError(
            "Report results already exist; preserve them before rerunning"
        )
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database), read_only=True) as con:
        raw = con.sql(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET}>0 AND isfinite({TARGET}) ORDER BY time,row,col"
        ).df()
    frame = prepare_inputs(raw).reset_index(drop=True)
    features, _ = eligible_features(frame[frame.time < "2012-01-01"])
    season = ["month_sin", "month_cos"]
    physical = [f for f in features if f not in season]
    angle = 2 * np.pi * frame.time.dt.month / 12
    frame["season_sin2"], frame["season_cos2"] = np.sin(2 * angle), np.cos(2 * angle)
    harmonic = season + ["season_sin2", "season_cos2"]
    models = {
        "mean": [],
        "season": season,
        "season_two_harmonics": harmonic,
        "environment": physical,
        "all": features,
    }
    models.update({f"alone:{f}": [f] for f in features})
    models.update({f"season+{f}": season + [f] for f in physical})
    y = frame[TARGET].to_numpy()
    records, prediction_rows, fold_rows = [], [], []
    for seed in [42, 43, 44]:
        folds = month_folds(frame, seed)
        for fold, (_, test) in enumerate(folds):
            fold_rows.extend(
                {
                    "seed": seed,
                    "fold": fold,
                    "row_index": int(i),
                    "time": str(frame.time.iloc[i]),
                }
                for i in test
            )
        for name, columns in models.items():
            prediction = np.empty(len(frame))
            for train, test in folds:
                if not columns:
                    prediction[test] = y[train].mean()
                    continue
                model = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestRegressor(
                        n_estimators=120,
                        min_samples_leaf=8,
                        max_depth=5,
                        max_features=1.0,
                        random_state=123,
                        n_jobs=2,
                    ),
                )
                x = frame[columns].replace([np.inf, -np.inf], np.nan)
                model.fit(x.iloc[train], y[train])
                prediction[test] = model.predict(x.iloc[test])
            records.append(
                {
                    "seed": seed,
                    "model": name,
                    "r2": r2_score(y, prediction),
                    "rmse": float(np.sqrt(np.mean((y - prediction) ** 2))),
                    "mae": float(np.mean(np.abs(y - prediction))),
                }
            )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "model": name,
                        "row_index": np.arange(len(frame)),
                        "observed": y,
                        "prediction": prediction,
                    }
                )
            )
        print(f"Completed month-grouped validation repeat {seed}", flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(output / "model_scores.csv", index=False)
    pd.concat(prediction_rows).to_csv(
        output / "out_of_fold_predictions.csv", index=False
    )
    pd.DataFrame(fold_rows).to_csv(output / "fold_assignments.csv", index=False)
    groups = list(frame.groupby("time").indices.values())
    wide = scores.pivot(index="seed", columns="model", values="r2")
    results = []
    for f in features:
        rho, low, high = association_interval(frame[f].to_numpy(dtype=float), y, groups)
        alone = wide[f"alone:{f}"]
        extra = (
            wide[f"season+{f}"] - wide.season
            if f in physical
            else pd.Series([np.nan] * 3)
        )
        results.append(
            {
                "variable": f,
                "label": LABELS[f],
                "coverage": float(frame[f].notna().mean()),
                "spearman": rho,
                "rho_low": low,
                "rho_high": high,
                "alone_r2": float(alone.mean()),
                "alone_min": float(alone.min()),
                "alone_max": float(alone.max()),
                "gain_over_season": float(extra.mean()),
                "gain_min": float(extra.min()),
                "gain_max": float(extra.max()),
            }
        )
    table = pd.DataFrame(results).sort_values("alone_r2", ascending=False)
    table.to_csv(output / "variable_scores.csv", index=False)
    raw_coverage = pd.DataFrame(
        [
            {
                "variable": f,
                "finite_fraction": float(np.isfinite(raw[f]).mean()),
                "unique_values": int(raw[f].nunique()),
            }
            for f in raw.select_dtypes("number")
        ]
    )
    raw_coverage.to_csv(output / "raw_column_coverage.csv", index=False)
    summary = {
        "rows": len(frame),
        "months": int(frame.time.nunique()),
        "pixels": len(frame[["row", "col"]].drop_duplicates()),
        "features": features,
        "model_mean_r2": wide.mean().to_dict(),
        "method": "3 repeats of shuffled 5-fold GroupKFold by exact month; seeds 42,43,44. Raw-target RF: 120 trees, leaf>=8, depth<=5, all features per split; fixed seed 123. No hyperparameter tuning.",
        "interpretation": "Same-month prediction at months withheld across the full time span. Future years can train earlier validation rows. Not forecasting, spatial transfer, independent confirmation, or causality.",
        "sources": [
            str(database),
            "https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.GroupKFold.html",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(frame, table, scores, summary, pdf)
    print(
        table[["variable", "spearman", "alone_r2", "gain_over_season"]].to_string(
            index=False
        ),
        flush=True,
    )
    print("Report:", pdf, flush=True)
    return summary


def render(frame, table, scores, summary, pdf: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pdf.parent.mkdir(parents=True, exist_ok=True)
    ink, muted, teal, orange = "#193642", "#526b77", "#087f8c", "#c95d50"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#dce5e8",
            "font.family": "DejaVu Sans",
        }
    )
    means = summary["model_mean_r2"]

    def page(title, subtitle, number):
        fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
        fig.text(
            0.06,
            0.95,
            "NORWEGIAN OCEAN / CONTEMPORANEOUS VARIABLE REPORT",
            color=teal,
            fontsize=9,
            weight="bold",
        )
        fig.text(0.06, 0.90, title, fontsize=22, weight="bold")
        fig.text(0.06, 0.86, subtitle, fontsize=10, color=muted)
        fig.text(
            0.06,
            0.025,
            "Positive-abundance pixel-months only | Exploratory association, not causal effects",
            fontsize=8,
            color=muted,
        )
        fig.text(0.94, 0.025, f"{number} / 5", fontsize=8, ha="right", color=muted)
        return fig

    def paragraph(fig, x, y, text, width=110):
        fig.text(
            x, y, textwrap.fill(text, width), fontsize=10, va="top", linespacing=1.5
        )

    with PdfPages(pdf) as pdf:
        fig = page(
            "Which variables contain useful information?",
            f"{summary['rows']} observations | {summary['months']} months | {summary['pixels']} pixels | 2008-2022",
            1,
        )
        best = table.iloc[0]
        paragraph(
            fig,
            0.06,
            0.80,
            f"The best single-variable score in this diagnostic is {best.label}: mean held-out R² {best.alone_r2:.3f}. "
            f"Seasonality alone scores {means['season']:.3f}; all inputs together score {means['all']:.3f}. "
            "These are contemporaneous predictions evaluated on whole months withheld across the full period, not forecasts for later years. Clear seasonal structure and strong rank associations coexist with modest predictive accuracy for abundance magnitude.",
        )
        ax = fig.add_axes([0.26, 0.20, 0.66, 0.43])
        shown = table.iloc[::-1]
        ax.barh(shown.label, shown.alone_r2, color=teal)
        ax.errorbar(
            shown.alone_r2,
            range(len(shown)),
            xerr=np.vstack(
                [shown.alone_r2 - shown.alone_min, shown.alone_max - shown.alone_r2]
            ),
            fmt="none",
            ecolor=ink,
            capsize=2,
            lw=1,
        )
        ax.axvline(
            means["mean"],
            color=orange,
            ls="--",
            label=f"Fold-training mean baseline: {means['mean']:.3f}",
        )
        ax.axvline(0, color=muted, lw=0.6)
        ax.set(
            xlabel="Single-variable out-of-fold R² (raw abundance units)",
            title="Predictive information in each variable alone",
        )
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        paragraph(
            fig,
            0.06,
            0.12,
            "Bars: average pooled out-of-fold R² across three repeated month partitions. Whiskers: minimum to maximum across repeats, not confidence intervals. A negative R² means worse than the overall observed mean. The dashed line is the operational fold-training mean baseline.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(
            "Association versus added predictive information",
            "A high correlation need not imply useful prediction; added information is measured beyond the seasonal pair.",
            2,
        )
        ax = fig.add_axes([0.05, 0.29, 0.9, 0.49])
        ax.axis("off")
        rows = []
        for r in table.itertuples():
            gain = "--" if pd.isna(r.gain_over_season) else f"{r.gain_over_season:+.3f}"
            rows.append(
                [
                    r.variable,
                    f"{r.spearman:+.2f}",
                    f"[{r.rho_low:+.2f}, {r.rho_high:+.2f}]",
                    f"{r.alone_r2:.3f}",
                    gain,
                ]
            )
        t = ax.table(
            cellText=rows,
            colLabels=[
                "Variable",
                "Spearman rho",
                "95% bootstrap interval",
                "Alone R²",
                "Gain over season",
            ],
            colWidths=[0.28, 0.14, 0.25, 0.14, 0.19],
            cellLoc="center",
            bbox=[0, 0, 1, 1],
        )
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#dce5e8")
            cell.set_linewidth(0.4)
            if r == 0:
                cell.set_facecolor("#e5f1f2")
                cell.set_text_props(weight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#f6f8f7")
        paragraph(
            fig,
            0.06,
            0.23,
            "Spearman rho measures monotonic association across all observed rows. Its interval resamples entire months (500 bootstrap draws); it is descriptive, unadjusted for multiple comparisons, and does not account for all dependence across years or recurring pixels.",
        )
        paragraph(
            fig,
            0.06,
            0.14,
            "Gain over season = R²(season + variable) minus R²(season only), on identical folds. Chlorophyll has the largest average gain, but every environmental variable has both positive and negative gains across repeats. None shows a consistently positive addition in this experiment. Sine/cosine are assessed together. These are not causal effects or unique contributions beyond all other inputs.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(
            "Does the dataset contain a seasonal signal?",
            "Descriptive monthly distributions and a controlled comparison on identical validation folds.",
            3,
        )
        ax = fig.add_axes([0.09, 0.48, 0.85, 0.31])
        values = [
            frame.loc[frame.time.dt.month == m, TARGET].to_numpy() for m in range(1, 13)
        ]
        boxes = ax.boxplot(
            values,
            tick_labels=[f"{m}\nn={len(v)}" for m, v in enumerate(values, 1)],
            patch_artist=True,
            flierprops={"markersize": 3, "alpha": 0.4},
        )
        for b in boxes["boxes"]:
            b.set_facecolor("#b9dbdf")
        ax.set(
            yscale="log",
            ylabel="Abundance (log axis)",
            xlabel="Calendar month / number of sampled pixel-months",
        )
        ax = fig.add_axes([0.27, 0.19, 0.67, 0.18])
        names = ["mean", "season", "season_two_harmonics", "environment", "all"]
        labels = [
            "Training mean",
            "Season: sin + cos",
            "Season: two harmonics",
            "Environment only",
            "Environment + season",
        ]
        vals = [means[n] for n in names]
        ax.barh(labels, vals, color=[muted, teal, teal, orange, orange])
        ax.axvline(0, color=muted, lw=0.7)
        ax.invert_yaxis()
        ax.set_xlabel("Mean pooled out-of-fold R²")
        for i, v in enumerate(vals):
            ax.text(
                v + (0.008 if v >= 0 else -0.008),
                i,
                f"{v:.3f}",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=9,
            )
        ax.set_xlim(min(0, min(vals)) - 0.1, max(0, max(vals)) + 0.1)
        paragraph(
            fig,
            0.06,
            0.10,
            "Boxplots pool years and locations and may reflect uneven sampling. Two harmonics add sin/cos at twice the annual frequency. The same fixed random-forest learner and folds are used for every comparison; these scores do not establish the best achievable seasonal model.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(
            "Look at the relationships, not just a ranking",
            "Six highest single-variable scores; dots are observations, lines are descriptive binned medians.",
            4,
        )
        gs = fig.add_gridspec(
            2, 3, left=0.08, right=0.95, bottom=0.16, top=0.78, hspace=0.5, wspace=0.4
        )
        for ax, (_, row) in zip(
            [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)],
            table.head(6).iterrows(),
        ):
            x = frame[row.variable]
            ax.scatter(x, frame[TARGET], s=9, alpha=0.25, color=teal)
            temp = pd.DataFrame({"x": x, "y": frame[TARGET]})
            temp["bin"] = pd.qcut(x, q=8, duplicates="drop")
            med = temp.groupby("bin", observed=True)[["x", "y"]].median()
            ax.plot(med.x, med.y, "o-", color=orange, ms=3)
            ax.set(
                yscale="log",
                xlabel=row.variable,
                ylabel="Abundance (log axis)",
                title=row.label,
            )
            ax.tick_params(labelsize=8)
        paragraph(
            fig,
            0.06,
            0.10,
            "Median lines use all observations and are not fitted regression formulas or cross-validated predictions. Environmental values retain database units; unit metadata has not been independently audited. The target is a sum of five abundance groups, which can conceal group-specific responses.",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = page(
            "Methods, exclusions, and practical interpretation",
            "A repeatable screen for contemporaneous information, not a causal analysis or a forecasting benchmark.",
            5,
        )
        sections = [
            (
                "Data and target",
                "529 retained rows from norwegian_ocean_monthly_simplified.duckdb. Zero total abundance is missing. The target sums all five finite abundance components. Audit source units, sampling effort and daily-to-monthly zero handling before drawing ecological conclusions.",
            ),
            (
                "Inputs",
                "Thirteen environmental/seasonal inputs. Chlorophyll is the unweighted mean of available depths <=10 m; deeper chlorophyll is omitted. Current speed is hypot(uo, vo). Coordinates, row/column, year/month identifiers, quality flags and abundance components are excluded. Satellite products lack training coverage; ice columns are missing or constant. All tested inputs have complete coverage here. Raw-column coverage is supplied in CSV.",
            ),
            (
                "Validation",
                "Five shuffled folds grouped by exact year-month, repeated with seeds 42, 43 and 44. Every row is predicted once per repeat and no month crosses train/test within a fold. Training can include years later than a held-out month: this intentionally tests contemporaneous interpolation. Recurring pixels and nearby months can remain in training; this is not spatial or future-year generalization.",
            ),
            (
                "Fixed predictive probe",
                "Every comparison uses a raw-target random forest with 120 trees, depth <=5, leaf size >=8 and all supplied predictors considered at each split. Median imputation is fitted inside each training fold. No hyperparameters are selected from these results. R² is pooled over all held-out rows within each repeat, then averaged; larger sampled months receive more weight. Rankings are exploratory and depend on the learner.",
            ),
            (
                "What to do with the ranking",
                "Use both association and held-out skill. Favor candidates that predict alone and improve the season-only model consistently; inspect repeat ranges in variable_scores.csv. Correlated variables can substitute for each other. A weak individual score does not exclude interactions or delayed effects, and a strong score does not establish causation. Compare with earlier temporal results without treating their different validation designs as interchangeable.",
            ),
        ]
        y = 0.79
        for title, body in sections:
            fig.text(0.06, y, title, fontsize=11, weight="bold", color=teal)
            paragraph(fig, 0.06, y - 0.026, body, 125)
            y -= 0.137
        fig.text(
            0.06,
            0.075,
            "Method reference: scikit-learn GroupKFold (non-overlapping groups)",
            fontsize=9,
        )
        fig.text(
            0.06,
            0.055,
            "https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.GroupKFold.html",
            fontsize=8,
            color=muted,
        )
        pdf.savefig(fig)
        plt.close(fig)
