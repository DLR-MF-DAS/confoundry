"""Compatibility import for :mod:`confoundry.causal.interventions`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.interventions",
    (
        "per_pixel_directlingam_interventions",
        "causal:per_pixel_directlingam_interventions",
    ),
)
