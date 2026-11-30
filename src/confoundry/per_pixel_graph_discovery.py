"""Compatibility import for :mod:`confoundry.causal.discovery`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.discovery",
    ("graph_discovery", "causal:per_pixel_graph_discovery"),
)
