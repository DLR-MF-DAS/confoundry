"""Compatibility import for :mod:`confoundry.data.downloads`."""

from confoundry._compat import redirect

redirect(__name__, "data.downloads", ("main", "data:download_to_db"))
