"""Compatibility import for :mod:`confoundry.causal.direct`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.direct",
    (
        "per_pixel_directlingam_bootstrap_analysis",
        "causal:per_pixel_directlingam_analysis",
    ),
)
