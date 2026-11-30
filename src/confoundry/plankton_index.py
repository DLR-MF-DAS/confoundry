"""Compatibility module. Prefer :mod:`confoundry.ocean.kan`."""
from .ocean.kan import *  # noqa: F403 - preserve existing imports
from .commands import kan_main as main

if __name__ == '__main__':
    main()
