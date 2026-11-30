"""Compatibility import for :mod:`confoundry.reports.dominance`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.dominance",
    (
        "per_pixel_directlingam_two_source_map",
        "report:per_pixel_directlingam_two_source_map",
    ),
)
