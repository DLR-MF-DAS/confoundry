"""Visual atlas of observed Norwegian Ocean data, without model results."""

from pathlib import Path
import calendar

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from confoundry.ocean.features import prepare_inputs
from confoundry.ocean.defaults import DEFAULT_DATABASE, TARGET, ROOT

OUT = ROOT / "data/norwegian_ocean/data_atlas"
TEAL, INK, MUTED = "#087f8c", "#193642", "#526b77"


def create_atlas(
    database: str | Path = DEFAULT_DATABASE,
    *,
    output: str | Path = OUT,
    map_preview: str | Path | None = None,
) -> Path:
    """Write a four-page data atlas and return the PDF path.

    An optional map image is displayed with its attribution intact. Without one,
    a longitude/latitude observation plot is generated directly from the data.
    """
    database, output = Path(database), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database), read_only=True) as con:
        raw = con.sql(
            f"SELECT * FROM norwegian_ocean WHERE {TARGET}>0 AND isfinite({TARGET}) ORDER BY time,row,col"
        ).df()
    frame = prepare_inputs(raw)
    years = list(range(raw.time.dt.year.min(), raw.time.dt.year.max() + 1))
    counts = pd.crosstab(raw.time.dt.year, raw.time.dt.month).reindex(
        index=years, columns=range(1, 13), fill_value=0
    )
    counts.to_csv(output / "observations_by_month.csv")
    pixels = raw.groupby(["row", "col"]).agg(
        x=("x", "first"),
        y=("y", "first"),
        n=("time", "size"),
        abundance=(TARGET, "mean"),
    )
    pixels.to_csv(output / "pixel_summary.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#dce5e8",
        }
    )

    def page(title, sub, number):
        fig = plt.figure(figsize=(16, 11), facecolor="#f7f9f8")
        fig.text(
            0.045,
            0.952,
            "NORWEGIAN OCEAN / THE OBSERVATIONS",
            fontsize=11,
            color=TEAL,
            weight="bold",
        )
        fig.text(0.045, 0.908, title, fontsize=27, weight="bold")
        fig.text(0.045, 0.876, sub, fontsize=11, color=MUTED)
        fig.text(
            0.045,
            0.025,
            "Monthly pixel observations. Zero total abundance excluded. Blank cells mean no retained observations, not zero plankton.",
            fontsize=9,
            color=MUTED,
        )
        fig.text(0.955, 0.025, f"{number} / 4", ha="right", fontsize=9, color=MUTED)
        return fig

    def finish(pdf, fig, name):
        pdf.savefig(fig, facecolor=fig.get_facecolor())
        fig.savefig(output / f"{name}.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)

    with PdfPages(output / "ocean_data_atlas.pdf") as pdf:
        fig = page(
            "Where and when do we have data?",
            f"{len(raw):,} pixel-months  |  {len(pixels):,} distinct pixels  |  {raw.time.nunique()} observed months  |  {len(raw.columns)} columns",
            1,
        )
        ax = fig.add_axes([0.03, 0.36, 0.58, 0.46])
        ax.axis("off")
        if map_preview is not None:
            ax.imshow(plt.imread(map_preview))
        else:
            ax.set_axis_on()
            points = ax.scatter(
                pixels.x, pixels.y, c=pixels.abundance, s=18, cmap="viridis"
            )
            ax.set(xlabel="Longitude", ylabel="Latitude")
            ax.set_aspect(1 / np.cos(np.deg2rad(pixels.y.mean())))
            fig.colorbar(points, ax=ax, shrink=0.7, label="Mean abundance per pixel")
        ax.set_title(
            "Observed locations along the Norwegian coast",
            fontsize=14,
            loc="left",
            pad=10,
        )
        ax = fig.add_axes([0.66, 0.35, 0.28, 0.44])
        image = ax.imshow(
            np.ma.masked_equal(counts.to_numpy(), 0),
            aspect="auto",
            cmap="YlGnBu",
            vmin=1,
        )
        ax.set_facecolor("#e5e9e8")
        ax.set(
            xticks=range(12),
            xticklabels=list("JFMAMJJASOND"),
            yticks=range(len(years)),
            yticklabels=years,
            title="Number of observations per month",
        )
        for i in range(len(years)):
            for j in range(12):
                n = counts.iloc[i, j]
                if n:
                    ax.text(
                        j,
                        i,
                        str(n),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if n > counts.to_numpy().max() * 0.55 else INK,
                    )
        fig.colorbar(image, ax=ax, shrink=0.6, pad=0.03, label="Pixel-month records")
        ax = fig.add_axes([0.08, 0.11, 0.42, 0.16])
        repeats = pixels.n.value_counts().sort_index()
        ax.bar(repeats.index, repeats, color=TEAL)
        ax.set(
            xlabel="Number of observed months at a pixel",
            ylabel="Number of pixels",
            xticks=range(1, int(pixels.n.max()) + 1),
            title="Most locations have very few repeated observations",
        )
        ax = fig.add_axes([0.65, 0.11, 0.29, 0.16])
        categories = {
            "Complete columns": int(raw.notna().all().sum()),
            "Partly available": int((raw.notna().any() & ~raw.notna().all()).sum()),
            "Entirely missing": int(raw.isna().all().sum()),
        }
        ax.barh(
            list(categories),
            list(categories.values()),
            color=[TEAL, "#dfa850", "#bbc7cb"],
        )
        for i, n in enumerate(categories.values()):
            ax.text(n + 0.3, i, str(n), va="center")
        ax.set(
            xlim=(0, max(categories.values()) + 5),
            xlabel="Columns, including metadata",
            title="Coverage across the 57 columns",
        )
        finish(pdf, fig, "01_data_overview")

        fig = page(
            "What does plankton abundance look like?",
            "All retained observations; abundance is the sum of five groups. Values retain the database units.",
            2,
        )
        gs = fig.add_gridspec(
            2,
            2,
            left=0.075,
            right=0.95,
            bottom=0.11,
            top=0.79,
            hspace=0.45,
            wspace=0.27,
        )
        ax = fig.add_subplot(gs[0, 0])
        ax.hist(raw[TARGET], bins=40, color=TEAL)
        ax.axvline(
            raw[TARGET].median(),
            color="#c95d50",
            ls="--",
            label=f"Median {raw[TARGET].median():.1f}",
        )
        ax.set(
            xlabel="Abundance",
            ylabel="Number of observations",
            title="Distribution: a long upper tail",
        )
        ax.legend(frameon=False)
        ax = fig.add_subplot(gs[0, 1])
        values = [
            raw.loc[raw.time.dt.month == m, TARGET].to_numpy() for m in range(1, 13)
        ]
        bp = ax.boxplot(
            values,
            tick_labels=[
                f"{calendar.month_abbr[m]}\n{len(v)}" for m, v in enumerate(values, 1)
            ],
            patch_artist=True,
            flierprops={"markersize": 3, "alpha": 0.5},
        )
        for box in bp["boxes"]:
            box.set_facecolor("#afd4d9")
        ax.set(
            yscale="log",
            ylabel="Abundance (log scale)",
            xlabel="Calendar month / number of observations",
            title="Seasonal distribution across all years and pixels",
        )
        ax.tick_params(axis="x", labelsize=8)
        ax = fig.add_subplot(gs[1, :])
        ax.scatter(raw.time, raw[TARGET], s=15, alpha=0.5, color=TEAL)
        ax.set(
            yscale="log",
            ylabel="Abundance (log scale)",
            xlabel="Observation date",
            title="Every pixel-month in chronological order",
        )
        ax.grid(axis="y", alpha=0.15)
        fig.text(
            0.075,
            0.062,
            f"Minimum {raw[TARGET].min():.3f}   |   Median {raw[TARGET].median():.2f}   |   Mean {raw[TARGET].mean():.2f}   |   Maximum {raw[TARGET].max():.2f}      Seasonal differences may also reflect different sampled locations.",
            fontsize=10,
            color=MUTED,
        )
        finish(pdf, fig, "02_abundance")

        fig = page(
            "What environmental conditions were sampled?",
            "Observed distributions at the same pixels and months as plankton abundance. No fitted curves or predictions.",
            3,
        )
        variables = [
            ("spar", "Light"),
            ("thetao", "Shallow temperature"),
            ("so", "Shallow salinity"),
            ("mlotst", "Mixed-layer depth"),
            ("chl_mean_le10m", "Shallow chlorophyll"),
            ("bottomT", "Bottom temperature"),
            ("tcc", "Cloud cover"),
            ("tp", "Precipitation"),
            ("uo", "Eastward current"),
            ("vo", "Northward current"),
            ("current_speed", "Current speed"),
        ]
        gs = fig.add_gridspec(
            3, 4, left=0.07, right=0.96, bottom=0.14, top=0.79, hspace=0.65, wspace=0.35
        )
        for i, (name, label) in enumerate(variables):
            ax = fig.add_subplot(gs[i // 4, i % 4])
            values = frame[name].dropna()
            ax.hist(values, bins=24, color=TEAL, alpha=0.85)
            ax.axvline(values.median(), color="#c95d50", ls="--", lw=1)
            ax.set(title=label, xlabel=name, ylabel="Records" if i % 4 == 0 else "")
            ax.tick_params(labelsize=8)
        ax = fig.add_subplot(gs[2, 3])
        ax.axis("off")
        ax.text(0, 0.95, "HOW TO READ", weight="bold", color=TEAL, va="top")
        ax.text(
            0,
            0.75,
            "One count = one pixel-month.\n\nDashed line = median.\n\nCurrent speed is derived\nfrom east/north components.\n\nChlorophyll is averaged\nover available depths ≤10 m.",
            va="top",
            fontsize=10,
            linespacing=1.4,
        )
        fig.text(
            0.07,
            0.075,
            "Temperature, salinity and currents use the prepared shallow-depth means. Values are shown in database units; source units have not been independently audited.",
            fontsize=10,
            color=MUTED,
        )
        finish(pdf, fig, "03_environment")

        fig = page(
            "Which measurements are actually available?",
            "Finite-value coverage within the retained observations of each year; gray means no retained observations that year.",
            4,
        )
        excluded = {
            "time",
            "year",
            "month",
            "row",
            "col",
            "x",
            "y",
            "month_sin",
            "month_cos",
        }
        columns = [c for c in raw.columns if c not in excluded]
        coverage = pd.DataFrame(
            {
                year: np.isfinite(raw.loc[raw.time.dt.year == year, columns])
                .fillna(False)
                .mean()
                * 100
                for year in years
            }
        )
        coverage.to_csv(output / "measurement_coverage_percent.csv")
        ax = fig.add_axes([0.19, 0.12, 0.72, 0.69])
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad("#e5e9e8")
        im = ax.imshow(
            coverage.to_numpy(dtype=float, na_value=np.nan),
            aspect="auto",
            vmin=0,
            vmax=100,
            cmap=cmap,
        )
        ax.set(
            xticks=range(len(years)),
            xticklabels=years,
            yticks=range(len(columns)),
            yticklabels=columns,
        )
        ax.tick_params(axis="y", labelsize=7.5, length=0)
        ax.tick_params(axis="x", labelsize=9)
        fig.colorbar(
            im,
            ax=ax,
            pad=0.025,
            shrink=0.65,
            label="% of retained records with a finite value",
        )
        fig.text(
            0.19,
            0.065,
            "Pale yellow = measurements absent in an observed year. Blue = available. Zero-valued measurements count as available; zero total abundance is excluded.",
            fontsize=9,
            color=MUTED,
        )
        finish(pdf, fig, "04_measurement_coverage")
    print(output / "ocean_data_atlas.pdf")
    return output / "ocean_data_atlas.pdf"
