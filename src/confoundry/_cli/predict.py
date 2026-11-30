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
    help="Experiment YAML configuration.",
)
@click.option(
    "--evaluation-year",
    required=True,
    type=int,
    help="Held-out year used only for target construction.",
)
@click.option(
    "--target-variable",
    default=None,
    help="Vegetation variable to predict. Defaults to reference_var or ndvi.",
)
@click.option(
    "--target-month",
    "target_months",
    multiple=True,
    type=click.IntRange(min=1, max=12),
    default=(6, 7, 8, 9),
    show_default=True,
    help="Month included in the held-out target. Repeat as needed.",
)
@click.option("--baseline-start-year", default=None, type=int)
@click.option("--baseline-end-year", default=None, type=int)
@click.option(
    "--graph-table",
    default="pixel_graphs",
    show_default=True,
    help="Table containing graph-discovery output.",
)
@click.option(
    "--graph-window-size",
    default=0,
    show_default=True,
    type=click.IntRange(min=0),
    help="Neighborhood radius used during graph discovery.",
)
@click.option(
    "--feature-set",
    type=click.Choice(["consensus", "raw", "probability", "total_effect", "combined"]),
    default="combined",
    show_default=True,
)
@click.option(
    "--exclude-variable",
    "excluded_variables",
    multiple=True,
    default=("month_sin", "month_cos"),
    show_default=True,
    help="Graph/raw variable to omit from features. Repeat as needed.",
)
@click.option(
    "--class-mode",
    type=click.Choice(["quantile", "zscore"]),
    default="quantile",
    show_default=True,
    help="How to convert continuous anomaly values into classes.",
)
@click.option(
    "--n-quantile-classes",
    default=3,
    show_default=True,
    type=click.IntRange(min=2),
)
@click.option(
    "--z-threshold",
    default=1.0,
    show_default=True,
    type=click.FloatRange(min=0.0),
    help="Absolute z-score threshold for zscore class mode.",
)
@click.option(
    "--min-class-samples",
    default=20,
    show_default=True,
    type=click.IntRange(min=2),
)
@click.option(
    "--block-size-km",
    default=100.0,
    show_default=True,
    type=click.FloatRange(min=1.0),
)
@click.option("--folds", default=5, show_default=True, type=click.IntRange(min=2))
@click.option(
    "--classifier",
    "classifier_name",
    type=click.Choice(["random_forest", "logistic"]),
    default="random_forest",
    show_default=True,
)
@click.option("--trees", default=500, show_default=True, type=click.IntRange(min=10))
@click.option("--workers", default=-1, show_default=True, type=int)
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--raw-baseline/--no-raw-baseline",
    default=True,
    show_default=True,
    help="Evaluate historical raw-summary and combined baselines.",
)
@click.option(
    "--regather-if-missing",
    is_flag=True,
    help=(
        "Rebuild/extend the ARD table from the source DB if the evaluation "
        "year is absent. This never changes the graph DB."
    ),
)
@click.option(
    "--download-if-missing",
    is_flag=True,
    help=(
        "Download supported target rasters and shifted ERA5 model covariates "
        "into the source DB before regathering ARD. Currently supports "
        "targets mapped from modis_ndvi and configured ERA5 variables."
    ),
)
@click.option(
    "--prepare-data-only",
    is_flag=True,
    help=(
        "Stop after ensuring source rasters and ARD rows exist. Use this "
        "before confoundry.causal_holdout_validation for the actual unseen-year "
        "causal model validation."
    ),
)
@click.option(
    "-o",
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory. Defaults inside the experiment directory.",
)
@click.option(
    "--top-features", default=30, show_default=True, type=click.IntRange(min=1)
)
def future_ndvi_prediction(**kwargs):
    "Classify held-out-year NDVI anomaly classes from historical graphs."
    return invoke("prediction.ndvi", "predict_future_ndvi", **kwargs)
