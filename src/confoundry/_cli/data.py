"""Argument definitions and thin adapters; scientific code lives in domain packages."""

from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option(
    "--config-path",
    "-c",
    default="config.yaml",
    show_default=True,
    help="Path to YAML config file.",
)
def download_to_db(**kwargs):
    "Run FetchEOLoader from the command line."
    return invoke("data.downloads", "download_from_config", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Experiment YAML configuration used by graph discovery.",
)
@click.option(
    "--window-size",
    default=0,
    show_default=True,
    type=click.IntRange(min=0),
    help=(
        "Neighborhood radius, matching graph discovery. A value of 1 gives "
        "a 3x3 window; 2 gives a 5x5 window."
    ),
)
@click.option(
    "--min-samples",
    default=50,
    show_default=True,
    type=click.IntRange(min=1),
    help="Minimum pooled sample count, matching graph discovery.",
)
@click.option(
    "--seed",
    default=None,
    type=int,
    help="Random seed. Change it to select another reproducible point.",
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Output CSV path. By default, a filename containing the selected "
        "row, column, window size, and seed is written beside the config."
    ),
)
@click.option(
    "--require-equal-time-index/--allow-different-time-index",
    default=True,
    show_default=True,
    help=(
        "Require every pixel in the window to contain the same year/month "
        "observations after shifting and complete-case filtering."
    ),
)
@click.option(
    "--include-metadata/--variables-only",
    default=True,
    show_default=True,
    help="Include row, col, year, and month alongside the model variables.",
)
def export_random_directlingam_window(**kwargs):
    "Write one random complete DirectLiNGAM pixel/window matrix to CSV."
    return invoke("data.samples", "export_window", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    help="Path to the YAML config file with experiment parameters",
    required=True,
)
@click.option("-w", "--max-workers", help="Number of parallel processes", default=1)
def gather(**kwargs):
    "Run gather from config."
    return invoke("data.ingestion", "gather_from_config", **kwargs)
