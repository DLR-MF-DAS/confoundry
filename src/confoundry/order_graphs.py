"""Compatibility import for :mod:`confoundry.graphs.ordering`."""

from confoundry._compat import redirect

redirect(__name__, "graphs.ordering", ("order_graphs", "graph:order_graphs"))
