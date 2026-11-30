"""Compatibility import for :mod:`confoundry.causal.diagnostics`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.diagnostics",
    ("graph_statistics", "causal:per_pixel_graph_diagnostics"),
)
