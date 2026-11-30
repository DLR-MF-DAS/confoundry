"""Compatibility import for :mod:`confoundry.graphs.grouping`."""

from confoundry._compat import redirect

redirect(__name__, "graphs.grouping", ("group_pixel_graphs", "graph:graph_analysis"))
