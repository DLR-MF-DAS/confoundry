"""Compatibility import for :mod:`confoundry.reports.rasters`."""

from confoundry._compat import redirect

redirect(__name__, "reports.rasters", ("main", "report:database_stats"))
