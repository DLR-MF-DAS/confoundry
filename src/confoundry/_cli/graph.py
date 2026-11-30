"""Argument definitions and thin adapters; scientific code lives in domain packages."""

from pathlib import Path
import click
from confoundry._cli import invoke


@click.command()
@click.option(
    "-d", "--db", required=True, help="DuckDB database produced by graph_discovery."
)
@click.option("-t", "--table", default="pixel_graphs", show_default=True)
@click.option("-o", "--output-dir", default="graph_clusters", show_default=True)
@click.option("--adjacency-col", default="adjacency_consensus_json", show_default=True)
@click.option("--n-clusters", default=6, show_default=True, type=int)
@click.option(
    "--mode",
    type=click.Choice(["signed", "abs", "binary"]),
    default="signed",
    show_default=True,
    help="How adjacency matrices are converted into feature vectors.",
)
@click.option("--drop-diag/--keep-diag", default=True, show_default=True)
@click.option("--write-table", default="pixel_graph_clusters", show_default=True)
def cluster_graphs(**kwargs):
    "Run cluster graphs."
    return invoke("graphs.clustering", "cluster_graphs", **kwargs)


@click.command()
@click.option(
    "-d", "--db", required=True, help="DuckDB database containing pixel_graphs."
)
@click.option("-t", "--table", default="pixel_graphs", show_default=True)
@click.option(
    "--row-col-cols", multiple=True, default=("row", "col"), show_default=True
)
@click.option(
    "--mode",
    type=click.Choice(["topology", "signed", "weighted"]),
    default="topology",
    show_default=True,
    help="Definition of a unique graph.",
)
@click.option("--weight-decimals", default=3, show_default=True)
@click.option("--out-prefix", default="graph_groups", show_default=True)
@click.option("--top-n-legend", default=20, show_default=True)
def graph_analysis(**kwargs):
    "Run group graphs."
    return invoke("graphs.grouping", "group_graphs", **kwargs)


@click.command()
@click.option(
    "-c",
    "--config-path",
    help="Path to the YAML config file with experiment parameters",
)
@click.option(
    "--mode", type=click.Choice(["signed", "abs", "binary"]), default="signed"
)
@click.option("--drop-diag/--keep-diag", default=True)
@click.option(
    "--omit-heatmap-variable",
    multiple=True,
    help="Variable to omit from the edge-signature heatmap. Can be used multiple times.",
)
def order_graphs(**kwargs):
    "Run order graphs."
    return invoke("graphs.ordering", "order_graphs", **kwargs)
