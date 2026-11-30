"""Compatibility import for :mod:`confoundry._io`."""

from confoundry._compat import redirect

redirect(__name__, "_io", None)
