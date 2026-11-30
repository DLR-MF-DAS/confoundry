import os

"""Argument definitions and thin adapters; scientific code lives in domain packages."""
from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option("-i", "--input-db", required=True, help="DuckDB database file")
@click.option("-y", "--year", required=True, type=int, help="Year")
@click.option("-m", "--month", required=True, type=int, help="Month (1-12)")
@click.option("-t", "--table-name", default=None, help="Table name in DuckDB")
@click.option(
    "-c",
    "--columns",
    multiple=True,
    help=(
        "Column specs to show. Use once per column. "
        "Accepted forms: --columns ndvi or --columns ndvi,1 or --columns ndvi,-1. "
        "Here t=1 means previous month and t=-1 means next month."
    ),
)
@click.option("--bins", default=50, show_default=True, type=int, help="Histogram bins")
def database_stats(**kwargs):
    "Run plot database."
    return invoke("reports.rasters", "plot_database", show=True, **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Path to the YAML experiment config.",
)
@click.option(
    "--target",
    "target",
    default=None,
    help="Override target/reference variable, e.g. ndvi. Alias: --outcome.",
)
@click.option(
    "--outcome", "outcome_alias", default=None, help="Deprecated alias for --target."
)
@click.option(
    "--sources",
    required=False,
    default=None,
    help="Exactly two comma-separated source variables, e.g. precipitation,temperature.",
)
@click.option(
    "--effect-mode",
    default="direct",
    show_default=True,
    type=click.Choice(["direct", "total"]),
    help="Use direct adjacency coefficients or total path effects for classification.",
)
@click.option(
    "--point-matrix",
    default=None,
    type=click.Choice(["raw", "consensus", "bootstrap_mean"]),
    help="Point-estimate matrix used for the point classification.",
)
@click.option(
    "--low-quantile",
    default=None,
    type=float,
    help="Override low quantile, default config or 0.10.",
)
@click.option(
    "--high-quantile",
    default=None,
    type=float,
    help="Override high quantile, default config or 0.90.",
)
@click.option(
    "--min-samples", default=None, type=int, help="Override analysis_min_samples."
)
@click.option(
    "--ci",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True, max_open=True),
)
@click.option(
    "--dominance-min-abs-effect",
    default=0.0,
    show_default=True,
    type=click.FloatRange(0.0, None),
    help="Minimum absolute scaled effect for a source to count as influential.",
)
@click.option(
    "--dominance-equal-ratio",
    default=0.8,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="If both sources are above threshold and min(abs)/max(abs) is at least this value, classify as roughly equal.",
)
@click.option(
    "--output-csv",
    default=None,
    type=click.Path(path_type=Path),
    help="Override output CSV path.",
)
@click.option(
    "--output-db",
    default=None,
    type=click.Path(path_type=Path),
    help="Override output DuckDB path.",
)
@click.option("--output-table", default=None, help="Override output DuckDB table name.")
@click.option(
    "--output-map",
    default=None,
    type=click.Path(path_type=Path),
    help="Override categorical map path. The extension selects PNG, PDF, SVG, etc.",
)
@click.option(
    "--plot-dir",
    default=None,
    type=click.Path(path_type=Path),
    help="Override plot directory inherited by load_config.",
)
@click.option(
    "--plot-only",
    is_flag=True,
    help=(
        "Skip all DirectLiNGAM calculations, load the existing output CSV, "
        "reapply the requested dominance thresholds, and regenerate plots only."
    ),
)
@click.option(
    "--effect-diagnostic-maps",
    is_flag=True,
    help="Also write signed scaled-effect maps for each of the two sources.",
)
@click.option("--no-map", is_flag=True, help="Skip writing the categorical map.")
@click.option(
    "--figure-width",
    default=8.0,
    show_default=True,
    type=click.FloatRange(1.0, None, min_open=True),
    help="Figure width in inches.",
)
@click.option(
    "--figure-height",
    default=8.0,
    show_default=True,
    type=click.FloatRange(1.0, None, min_open=True),
    help="Figure height in inches.",
)
@click.option(
    "--plot-dpi",
    default=600,
    show_default=True,
    type=click.IntRange(72, None),
    help="Raster output resolution. Ignored by vector formats where appropriate.",
)
@click.option(
    "--title-font-size",
    default=10.0,
    show_default=True,
    type=click.FloatRange(1.0, None, min_open=True),
    help="Plot title font size in points.",
)
@click.option(
    "--legend-font-size",
    default=8.0,
    show_default=True,
    type=click.FloatRange(1.0, None, min_open=True),
    help="Class-label and colorbar font size in points.",
)
@click.option(
    "--title/--no-title",
    "show_title",
    default=True,
    show_default=True,
    help="Include or omit the plot title.",
)
@click.option(
    "--show", is_flag=True, help="Show plots interactively as they are generated."
)
@click.option("--no-progress", is_flag=True, help="Disable progress bars.")
@click.option(
    "-j",
    "--jobs",
    default=max(1, (os.cpu_count() or 2) - 1),
    show_default=True,
    type=int,
    help="Number of parallel worker processes.",
)
@click.option("--chunksize", default=1, show_default=True, type=int)
def per_pixel_directlingam_two_source_map(**kwargs):
    "Run the two-source analysis, or regenerate figures from saved results."
    return invoke("reports.dominance", "map_two_sources", **kwargs)


@click.command()
@click.option("-i", "--input-db", required=True, help="Output DB from the graph script")
@click.option("-t", "--table", default="pixel_graphs", show_default=True)
@click.option("--row-col-cols", nargs=2, default=("row", "col"), show_default=True)
@click.option(
    "--label",
    "labels",
    multiple=True,
    required=True,
    help="Variable label to include. Repeat for multiple labels, e.g. --label A --label B --label C",
)
@click.option("-o", "--output", required=True, help="Output PNG file")
@click.option(
    "--figscale",
    default=3.0,
    show_default=True,
    type=float,
    help="Size multiplier per subplot",
)
def per_pixel_visualize(**kwargs):
    "Build an N x N matrix of rasters, where subplot (i, j) shows\nP(labels[i] -> labels[j]) across the spatial grid."
    return invoke("reports.adjacency", "plot_adjacency", **kwargs)


@click.command()
@click.option(
    "--diagnostics-db",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--diagnostics-table",
    default="pixel_graph_diagnostics",
    show_default=True,
)
@click.option(
    "--effects-db",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--effects-table",
    default="pixel_varlingam_effects",
    show_default=True,
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(path_type=Path, file_okay=False),
)
@click.option(
    "--row-column",
    "row_columns",
    multiple=True,
    default=("row", "col"),
    show_default=True,
)
@click.option(
    "--residual-corr-threshold",
    default=0.20,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--residual-crosslag-corr-threshold",
    default=0.30,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--autocorr-threshold",
    default=0.30,
    show_default=True,
    type=click.FloatRange(0.0, None),
)
@click.option(
    "--bootstrap-stable-fraction-min",
    default=0.95,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
)
@click.option("--no-plots", is_flag=True)
def prepare_varlingam_paper_outputs(**kwargs):
    "Create paper populations and summaries from diagnostics and effects."
    return invoke("reports.paper", "prepare_paper_outputs", **kwargs)


@click.command()
@click.option("-i", "--input-database", required=True, help="Input DuckDB file")
@click.option("-t", "--table", required=True, help="Table name with adjacency matrices")
@click.option(
    "-c", "--column", required=True, help="Column name with adjacency matrices"
)
@click.option(
    "--labels-column",
    default="labels",
    show_default=True,
    help="Column with node labels",
)
@click.option(
    "-o",
    "--outfile",
    default="fci_endpoint_hist_grid.png",
    show_default=True,
    help="Output image",
)
def visualize_bootstrapped_graph(**kwargs):
    "Run plot bootstrap graphs."
    return invoke("reports.bootstraps", "plot_bootstrap_graphs", show=True, **kwargs)


@click.command()
@click.option(
    "--diagnostics-db",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="DuckDB file containing the pixel_graph_diagnostics table.",
)
@click.option("--table", default="pixel_graph_diagnostics", show_default=True)
@click.option(
    "--metadata-table", default="graph_statistics_run_metadata", show_default=True
)
@click.option(
    "--comparison-diagnostics-db",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Optional second diagnostics database for a paired temporal-"
        "dependence comparison."
    ),
)
@click.option(
    "--comparison-table",
    default="pixel_graph_diagnostics",
    show_default=True,
)
@click.option(
    "--comparison-metadata-table",
    default="graph_statistics_run_metadata",
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory. Defaults to <diagnostics-db-stem>_diagnostics_report next to the database.",
)
@click.option(
    "--top-n",
    default=25,
    show_default=True,
    type=int,
    help="Number of aggregate items to show in bar plots.",
)
@click.option(
    "--variable-label",
    "variable_labels",
    multiple=True,
    metavar="RAW=DISPLAY",
    help=(
        "Override a publication label, for example "
        "'--variable-label temperature_resid=Air temperature anomaly'. Repeat as needed."
    ),
)
def visualize_directlingam_diagnostics(**kwargs):
    "Create plots and an HTML report for LiNGAM diagnostics."
    return invoke("reports.diagnostics", "report_diagnostics", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help=(
        "Residualized experiment YAML generated by residualize_timeseries.py. "
        "The original YAML also works with the residualizer's default outputs."
    ),
)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option(
    "--variable",
    "variables",
    multiple=True,
    help="Original variable to show. Repeat to control figure rows and order.",
)
@click.option(
    "--label",
    "label_values",
    multiple=True,
    help="Publication label override as RAW=DISPLAY. Repeat as needed.",
)
@click.option("--suffix", default=None, help="Residual column suffix.")
@click.option(
    "--expected-suffix",
    default=None,
    help="Fitted seasonal/trend expectation column suffix.",
)
@click.option("--row", default=None, type=int, help="Explicit pixel row.")
@click.option("--col", default=None, type=int, help="Explicit pixel column.")
@click.option(
    "--selection",
    type=click.Choice(
        ["representative", "random", "highest-explained"],
        case_sensitive=False,
    ),
    default="representative",
    show_default=True,
    help=(
        "Automatic pixel selection. 'representative' chooses the pixel nearest "
        "the median mean explained fraction; 'highest-explained' is useful for "
        "a deliberately illustrative example but should be reported as such."
    ),
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--min-samples",
    default=60,
    show_default=True,
    type=click.IntRange(min=12),
)
@click.option(
    "--output-dir",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
)
@click.option("--dpi", default=300, show_default=True, type=click.IntRange(min=72))
def visualize_residualization_sample(**kwargs):
    "Export a transparent paper-ready residualization example."
    return invoke("reports.residualization", "plot_residualization", **kwargs)


@click.command()
@click.option(
    "--effects-db",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--effects-table",
    default="pixel_varlingam_effects_primary",
    show_default=True,
)
@click.option(
    "--qc-csv",
    default=None,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Full-footprint pixel QC CSV used to draw excluded pixels.",
)
@click.option(
    "--qc-primary-column",
    default="primary_eligible",
    show_default=True,
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(path_type=Path, file_okay=False),
)
@click.option("--target", default=None)
@click.option(
    "--sources",
    default=None,
    help="Comma-separated source order; defaults to all available sources.",
)
@click.option("--main-horizon", default=12, show_default=True, type=int)
@click.option(
    "--supplement-horizons",
    default="0,1,3,6,12",
    show_default=True,
)
@click.option(
    "--color-quantile",
    default=0.98,
    show_default=True,
    type=click.FloatRange(0.5, 1.0),
    help="Absolute-effect quantile used for symmetric color limits.",
)
@click.option(
    "--stipple-stride",
    default=2,
    show_default=True,
    type=click.IntRange(1, None),
)
@click.option("--row-column", default="row", show_default=True)
@click.option("--col-column", default="col", show_default=True)
@click.option(
    "--variable-label",
    "variable_labels",
    multiple=True,
    metavar="RAW=DISPLAY",
)
@click.option("--no-supplement", is_flag=True)
def visualize_varlingam_effect_maps(**kwargs):
    "Plot paper-ready spatial maps of per-pixel VAR-LiNGAM effects."
    return invoke("reports.effects", "map_var_effects", **kwargs)
