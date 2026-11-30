"""Compatibility module. Prefer :mod:`confoundry.ocean.pruning`."""
from .ocean.pruning import *  # noqa: F403 - preserve existing imports
from .commands import pruning_main as main

if __name__ == '__main__':
    main()
