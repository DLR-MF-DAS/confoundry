"""Command presentation; never import this package from scientific workflows."""

from importlib import import_module
import logging


def invoke(module, function, **kwargs):
    """Call a Python workflow and present expected input errors through Click."""
    import click

    logger = logging.getLogger("confoundry")
    handler = logging.StreamHandler(click.get_text_stream("stdout"))
    handler.setFormatter(logging.Formatter("%(message)s"))
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        return getattr(import_module(f"confoundry.{module}"), function)(**kwargs)
    except (ValueError, OSError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
