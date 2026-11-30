"""Compatibility import for :mod:`confoundry.causal.var_interventions`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.var_interventions",
    ("per_pixel_varlingam_interventions", "causal:per_pixel_varlingam_interventions"),
)
