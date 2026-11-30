"""Compatibility import for :mod:`confoundry.causal.attribution`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "causal.attribution",
    (
        "per_pixel_directlingam_process_attribution",
        "causal:per_pixel_directlingam_process_attribution",
    ),
)
