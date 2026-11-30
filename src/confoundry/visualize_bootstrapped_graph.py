"""Compatibility import for :mod:`confoundry.reports.bootstraps`."""

from confoundry._compat import redirect

redirect(
    __name__,
    "reports.bootstraps",
    ("visualize_bootstrapped_graph", "report:visualize_bootstrapped_graph"),
)
