"""Compatibility import for :mod:`confoundry.causal.var`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.var",
    ("per_pixel_varlingam_analysis", "causal:per_pixel_varlingam_analysis"),
)
