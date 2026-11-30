"Graph signatures, grouping, clustering, ordering, and prior knowledge.\n\nGraph workflows accept explicit database/configuration paths and return the\nannotated pixel table. Their configured output tables and figures are also saved.\nGrouping compares graph structure; clustering uses adjacency features; ordering\nproduces deterministic signatures and plot ordering. These are distinct operations."

from typing import TYPE_CHECKING


from confoundry._lazy import resolve

_EXPORTS = {
    "cluster_graphs": ("graphs.clustering", "cluster_graphs"),
    "group_graphs": ("graphs.grouping", "group_graphs"),
    "order_graphs": ("graphs.ordering", "order_graphs"),
    "prior_knowledge": ("graphs.priors", "child_parent_dict_to_prior_knowledge"),
}
__all__ = ["cluster_graphs", "group_graphs", "order_graphs", "prior_knowledge"]


def __getattr__(name):
    return resolve(name, _EXPORTS)


if TYPE_CHECKING:
    from confoundry.graphs.clustering import cluster_graphs as cluster_graphs
    from confoundry.graphs.grouping import group_graphs as group_graphs
    from confoundry.graphs.ordering import order_graphs as order_graphs
    from confoundry.graphs.priors import (
        child_parent_dict_to_prior_knowledge as prior_knowledge,
    )
