"""Compatibility import for :mod:`confoundry.graphs.clustering`."""

from confoundry._compat import redirect

redirect(__name__, "graphs.clustering", ("cluster_graphs", "graph:cluster_graphs"))
