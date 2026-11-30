"""Compatibility import for :mod:`confoundry.causal.graph_effects`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.graph_effects",
    ("per_pixel_analysis", "causal:per_pixel_analysis"),
)
