"""Compatibility import for :mod:`confoundry.causal.fci`."""

from confoundry._compat import redirect

redirect(__name__, "causal.fci", ("graph_discovery", "causal:graph_discovery"))
