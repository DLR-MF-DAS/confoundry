"""Library progress uses namespaced logging; CLI adapters decide presentation."""

import logging


def report(message="", *, err=False):
    """Emit progress without changing the application's logging configuration."""
    logging.getLogger("confoundry").log(
        logging.WARNING if err else logging.INFO, str(message)
    )
