"""Argument definitions and thin adapters; scientific code lives in domain packages."""

from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--evaluation-year",
    "evaluation_years",
    required=True,
    multiple=True,
    type=int,
    help="Held-out evaluation year. Repeat for a multi-year hindcast.",
)
@click.option(
    "--observed-target-month",
    "observed_target_months",
    multiple=True,
    type=click.IntRange(min=1, max=12),
    default=(6, 7),
    show_default=True,
    help="Observed held-out target month. Repeat as needed.",
)
@click.option("--training-end-year", default=None, type=int)
@click.option("--target-variable", default=None)
@click.option(
    "--graph-db",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Override graph database path, e.g. a graph DB trained only on pre-holdout years.",
)
@click.option("--graph-table", default="pixel_graphs", show_default=True)
@click.option(
    "--graph-training-max-year",
    default=None,
    type=int,
    help="Explicit maximum year used to train the supplied graph DB.",
)
@click.option(
    "--graph-window-size", default=0, show_default=True, type=click.IntRange(min=0)
)
@click.option(
    "--min-train-samples", default=30, show_default=True, type=click.IntRange(min=2)
)
@click.option(
    "--prediction-mode",
    type=click.Choice(["level", "response"]),
    default="response",
    show_default=True,
    help=(
        "level predicts raw held-out NDVI; response predicts the held-out "
        "departure from historical same-month NDVI by propagating held-out "
        "driver departures through the graph."
    ),
)
@click.option(
    "--effect-mode",
    type=click.Choice(["direct", "total"]),
    default="total",
    show_default=True,
    help=(
        "Graph effects used for adjacency predictions. direct uses only direct "
        "edges into the target; total also propagates indirect paths."
    ),
)
@click.option(
    "--fit-mode",
    type=click.Choice(["adjacency", "ridge"]),
    default="adjacency",
    show_default=True,
    help=(
        "adjacency uses the saved consensus adjacency coefficients and only "
        "calibrates an intercept from historical means; ridge refits slopes "
        "using the graph-selected parents."
    ),
)
@click.option(
    "--ridge-alpha", default=1.0, show_default=True, type=click.FloatRange(min=0.0)
)
@click.option(
    "--large-difference-percentile",
    default=90.0,
    show_default=True,
    type=click.FloatRange(min=0.0, max=100.0),
    help="Absolute residual percentile used to highlight large-difference areas.",
)
@click.option(
    "--bootstrap-resamples",
    default=1000,
    show_default=True,
    type=click.IntRange(min=1),
    help="Spatial-block bootstrap resamples for paired skill intervals.",
)
@click.option(
    "--spatial-block-size",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    help="Row/column grid-cell width of bootstrap spatial blocks.",
)
@click.option(
    "--random-seed",
    default=42,
    show_default=True,
    type=int,
    help="Random seed for bootstrap resampling.",
)
@click.option(
    "--allow-unverified-graph-training",
    is_flag=True,
    help=(
        "Allow exploratory runs when the config does not record graph_discovery.max_year. "
        "Known leakage is still rejected."
    ),
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
)
def causal_holdout_validation(**kwargs):
    "Validate graph-constrained structural equations on held-out observations."
    return invoke("validation.holdout", "validate_holdout", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Experiment YAML configuration.",
)
@click.option(
    "--graph-table",
    default="pixel_graphs",
    show_default=True,
    help="Table containing the graph-discovery output.",
)
@click.option(
    "--graph-window-size",
    default=0,
    show_default=True,
    type=click.IntRange(min=0),
    help=("Neighborhood radius used during graph discovery. 0=1x1, 1=3x3, 2=5x5."),
)
@click.option(
    "--feature-set",
    type=click.Choice(["consensus", "raw", "probability", "total_effect", "combined"]),
    default="combined",
    show_default=True,
    help="Graph representation supplied to the classifier.",
)
@click.option(
    "--exclude-variable",
    "excluded_variables",
    multiple=True,
    default=("month_sin", "month_cos"),
    show_default=True,
    help="Graph variable to omit from features. Repeat as needed.",
)
@click.option(
    "--class-set",
    type=click.Choice(["vegetation", "terrestrial", "all"]),
    default="all",
    show_default=True,
    help="WorldCover classes retained as classification targets.",
)
@click.option(
    "--min-purity",
    default=0.70,
    show_default=True,
    type=click.FloatRange(min=0.0, max=1.0),
    help="Minimum dominant-class fraction within a graph footprint.",
)
@click.option(
    "--min-valid-landcover-fraction",
    default=0.80,
    show_default=True,
    type=click.FloatRange(min=0.0, max=1.0),
    help="Minimum fraction of footprint samples covered by WorldCover.",
)
@click.option(
    "--landcover-samples-per-axis",
    default=11,
    show_default=True,
    type=click.IntRange(min=1),
    help="Regular WorldCover samples along each footprint axis.",
)
@click.option(
    "--min-class-samples",
    default=2,
    show_default=True,
    type=click.IntRange(min=2),
    help="Discard target classes represented by fewer graph samples.",
)
@click.option(
    "--block-size-km",
    default=100.0,
    show_default=True,
    type=click.FloatRange(min=1.0),
    help="Spatial cross-validation block width in kilometres.",
)
@click.option(
    "--folds",
    default=5,
    show_default=True,
    type=click.IntRange(min=2),
    help="Requested number of spatial cross-validation folds.",
)
@click.option(
    "--classifier",
    "classifier_name",
    type=click.Choice(["random_forest", "logistic"]),
    default="random_forest",
    show_default=True,
)
@click.option(
    "--trees",
    default=500,
    show_default=True,
    type=click.IntRange(min=10),
    help="Number of trees for the random-forest classifier.",
)
@click.option(
    "--workers",
    default=-1,
    show_default=True,
    type=int,
    help="Parallel workers used by the random forest.",
)
@click.option(
    "--seed",
    default=0,
    show_default=True,
    type=int,
    help="Random seed for folds and classifiers.",
)
@click.option(
    "--raw-baseline/--no-raw-baseline",
    default=True,
    show_default=True,
    help="Evaluate raw time-series summary and combined baselines.",
)
@click.option(
    "--download/--no-download",
    default=True,
    show_default=True,
    help="Download missing WorldCover tiles automatically.",
)
@click.option(
    "--overwrite-worldcover",
    is_flag=True,
    help="Redownload WorldCover tiles that already exist.",
)
@click.option(
    "--reuse-labels",
    is_flag=True,
    help="Reuse saved land-cover labels from the output database.",
)
@click.option(
    "--reference-raster",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional explicit reference raster, overriding catalog discovery.",
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory. Defaults inside the experiment directory.",
)
@click.option(
    "--request-timeout",
    default=120.0,
    show_default=True,
    type=click.FloatRange(min=1.0),
    help="HTTP timeout in seconds.",
)
@click.option(
    "--top-features",
    default=30,
    show_default=True,
    type=click.IntRange(min=1),
    help="Number of final-model feature importances to plot.",
)
def landcover_graph_validation(**kwargs):
    "Run spatially blocked graph-to-land-cover validation."
    return invoke("validation.landcover", "validate_landcover", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--input-db", default=None, type=click.Path(path_type=Path))
@click.option("--input-table", default=None)
@click.option("--residualization-model-table", default=None)
@click.option(
    "--graphs-db",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--graphs-table", default="pixel_graphs", show_default=True)
@click.option(
    "--row", required=True, type=int, help="Reference-grid row of the source pixel."
)
@click.option(
    "--col", required=True, type=int, help="Reference-grid column of the source pixel."
)
@click.option(
    "--target",
    default=None,
    help="Residual target label; defaults to config reference_var.",
)
@click.option(
    "--n-samples", default=240, show_default=True, type=click.IntRange(min=24)
)
@click.option(
    "--replicates", default=200, show_default=True, type=click.IntRange(min=1)
)
@click.option("--burnin", default=200, show_default=True, type=click.IntRange(min=0))
@click.option(
    "--noise-mode",
    type=click.Choice(
        ["empirical-independent", "empirical-joint", "gaussian-independent"]
    ),
    default="empirical-independent",
    show_default=True,
)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option("--workers", default=1, show_default=True, type=click.IntRange(min=1))
@click.option("--var-lags", default=None, type=click.IntRange(min=1))
@click.option(
    "--var-criterion",
    default=None,
    type=click.Choice(["source", "none", "aic", "fpe", "hqic", "bic"]),
    show_default=True,
)
@click.option("--var-prune/--no-var-prune", default=None)
@click.option(
    "--edge-threshold", default=0.01, show_default=True, type=click.FloatRange(min=0.0)
)
@click.option("--horizon", default=12, show_default=True, type=click.IntRange(min=0))
@click.option(
    "--low-quantile",
    default=0.10,
    show_default=True,
    type=click.FloatRange(min=0.0, max=1.0),
)
@click.option(
    "--high-quantile",
    default=0.90,
    show_default=True,
    type=click.FloatRange(min=0.0, max=1.0),
)
@click.option(
    "--min-fit-samples", default=60, show_default=True, type=click.IntRange(min=4)
)
@click.option(
    "--min-month-samples", default=3, show_default=True, type=click.IntRange(min=1)
)
@click.option(
    "--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option("--dpi", default=300, show_default=True, type=click.IntRange(min=72))
def validate_varlingam_synthetic(**kwargs):
    "Run a repeated, full-pipeline synthetic recovery experiment for one pixel."
    return invoke("validation.synthetic", "validate_synthetic", **kwargs)
