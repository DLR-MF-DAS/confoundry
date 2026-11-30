"""Compatibility import for :mod:`confoundry.data.ingestion`."""

from confoundry._compat import redirect

redirect(__name__, "data.ingestion", ("main", "data:gather"))
