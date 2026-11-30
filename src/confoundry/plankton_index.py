"""Compatibility module. Prefer :mod:`confoundry.ocean.kan`."""

from confoundry.ocean.kan import *  # noqa: F403 - preserve existing imports
from confoundry.commands import kan_main as main

if __name__ == "__main__":
    main()
