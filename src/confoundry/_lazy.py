"""Shared lazy public exports, without importing unrelated scientific stacks."""

from importlib import import_module


def resolve(name, exports):
    if name not in exports:
        raise AttributeError(name)
    module, symbol = exports[name]
    return getattr(import_module(f"confoundry.{module}"), symbol)
