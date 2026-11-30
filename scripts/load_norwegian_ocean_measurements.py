"""Compatibility entry point; implementation: confoundry.ocean.data."""
from confoundry.commands import measurements_main as main

if __name__ == "__main__":
    df = main()
