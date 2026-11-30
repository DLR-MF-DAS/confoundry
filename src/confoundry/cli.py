"""Unified CLI with lazy command loading and preserved legacy options."""

import importlib
import sys

_COMMANDS = {
    "ocean": {
        "load": "commands:measurements_main",
        "catalog": "commands:catalog_main",
        "forest": "commands:forest_main",
        "benchmark": "commands:benchmark_main",
        "kan": "commands:kan_main",
        "prune": "commands:pruning_main",
        "simplify": "simplify_ocean:main",
    },
    "report": {
        "atlas": "commands:atlas_main",
        "variables": "commands:variables_main",
        "summary": "commands:summary_main",
    },
    "validate": {
        "real": "commands:real_holdout_main",
        "residualized": "commands:residualized_holdout_main",
    },
    "download": "download_to_db:main",
    "gather": "gather:main",
    "residualize": "residualize_timeseries:residualize_timeseries",
    "discover": "per_pixel_graph_discovery:graph_discovery",
    "remote": "remote_dataframe:main",
}


def main(argv=None):
    """Dispatch a command without importing unrelated scientific dependencies."""
    args = list(sys.argv[1:] if argv is None else argv)
    commands = _COMMANDS
    prefix = "confoundry"
    while isinstance(commands, dict):
        if not args or args[0] in ("-h", "--help"):
            print(f"Usage: {prefix} <command> [options]\n")
            print("Commands: " + ", ".join(commands))
            print(f"\nRun {prefix} <command> --help for options.")
            return
        command = args.pop(0)
        if command not in commands:
            raise SystemExit(f"Unknown command {command!r}. Run {prefix} --help.")
        commands = commands[command]
        prefix += " " + command
    module, name = commands.split(":")
    callback = getattr(importlib.import_module(f"confoundry.{module}"), name)
    import click

    if isinstance(callback, click.Command):
        callback.main(args=args, prog_name=prefix, standalone_mode=True)
    else:
        try:
            callback(args)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            raise SystemExit(str(exc)) from exc
