"""Compatibility imports for the ocean and staged-holdout CLI adapters."""

from confoundry._compat import redirect

redirect(__name__, "_cli.ocean")
