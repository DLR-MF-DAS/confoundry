"""Compatibility import for :mod:`confoundry.reports.adjacency`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.adjacency",
    ("arrow_probability_matrix", "report:per_pixel_visualize"),
)
