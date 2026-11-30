"""Unified CLI with lazy command loading and preserved legacy options."""

import importlib
import sys
from ._registry import WORKFLOWS

_COMMANDS = {
    "ocean": {
        "load": "_cli.ocean:measurements_main",
        "catalog": "_cli.ocean:catalog_main",
        "forest": "_cli.ocean:forest_main",
        "benchmark": "_cli.ocean:benchmark_main",
        "kan": "_cli.ocean:kan_main",
        "prune": "_cli.ocean:pruning_main",
        "simplify": "_cli.argparse:simplify_ocean",
    },
    "report": {
        "atlas": "_cli.ocean:atlas_main",
        "variables": "_cli.ocean:variables_main",
        "summary": "_cli.ocean:summary_main",
    },
    "validate": {
        "real": "_cli.ocean:real_holdout_main",
        "residualized": "_cli.ocean:residualized_holdout_main",
    },
}

for _legacy, _command, _module, _function, _group, _adapter, _path in WORKFLOWS:
    _branch = _COMMANDS
    _parts = _path.split()
    for _part in _parts[:-1]:
        _branch = _branch.setdefault(_part, {})
    _branch[_parts[-1]] = f"_cli.{_group}:{_adapter}"

# Domain-oriented aliases for the original top-level commands.
_COMMANDS.setdefault("data", {}).update(
    download=_COMMANDS["download"],
    gather=_COMMANDS["gather"],
    remote=_COMMANDS["remote"],
)
_COMMANDS.setdefault("causal", {}).update(
    discover=_COMMANDS["discover"], residualize=_COMMANDS["residualize"]
)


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
