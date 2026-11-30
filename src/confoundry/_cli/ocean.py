"""Backward-compatible command adapters. Scientific work lives in library modules."""

import argparse
from pathlib import Path
from confoundry.ocean.defaults import (
    ROOT,
    DEFAULT_DATABASE,
    DEFAULT_MAP,
    DATA_DIRECTORY,
)


def kan_main(argv=None):
    from confoundry.ocean.kan import fit_index as workflow

    parser = argparse.ArgumentParser(description=workflow.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/norwegian_ocean/kan_index"
    )
    parser.add_argument("--validation-start", default="2016-01-01")
    parser.add_argument("--test-start", default="2021-01-01")
    parser.add_argument("--max-features", type=int, default=4)
    parser.add_argument(
        "--feature-selection",
        choices=["environmental", "association"],
        default="environmental",
        help="Default: curated light, mixing, temperature and salinity inputs; "
        "association restores exploratory correlation ranking",
    )
    parser.add_argument("--max-rows-per-split", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prune-tolerance",
        type=float,
        default=0.05,
        help="Maximum relative validation log-MSE increase allowed during pruning",
    )
    args = parser.parse_args(argv)
    return workflow(**vars(args))


def pruning_main(argv=None):
    from confoundry.ocean.pruning import prune_saved_index

    parser = argparse.ArgumentParser(description=prune_saved_index.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)
    return prune_saved_index(args.database, args.model, args.output, args.tolerance)


def benchmark_main(argv=None):
    from confoundry.ocean.benchmark import benchmark_regressors as workflow

    parser = argparse.ArgumentParser(description=workflow.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/norwegian_ocean/tree_benchmark"
    )
    parser.add_argument("--validation-start", default="2016-01-01")
    parser.add_argument("--test-start", default="2021-01-01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return workflow(**vars(args))


def forest_main(argv=None):
    from confoundry.ocean.forest import fit_forest as workflow

    parser = argparse.ArgumentParser(description=workflow.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/norwegian_ocean/forest_expanded"
    )
    parser.add_argument(
        "--configurations",
        type=int,
        default=48,
        help="Forest configurations, each tested on raw and log1p abundance",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    return workflow(**vars(args))


def measurements_main(argv=None):
    from confoundry.ocean.data import load_dataframe
    from confoundry.ocean.maps import create_map, write_inspectable_map

    parser = argparse.ArgumentParser(
        description="Load gathered measurements into pandas; optionally create a pixel map."
    )
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--variable", action="append")
    parser.add_argument(
        "--map",
        nargs="?",
        const=DEFAULT_MAP,
        type=Path,
        metavar="HTML",
        help="Save and open an interactive map; optionally specify its HTML path",
    )
    parser.add_argument("--map-variable", default="plankton_abundance")
    parser.add_argument(
        "--map-month", help="Map one month (YYYY-MM), without changing df"
    )
    parser.add_argument(
        "--map-positive-only",
        action="store_true",
        help="Compatibility flag: zero-abundance rows are now always excluded",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Save the map without opening it"
    )
    args = parser.parse_args(argv)
    variables = args.variable
    if args.map and variables:
        variables = list(
            dict.fromkeys(variables + [args.map_variable, "plankton_abundance"])
        )
    frame = load_dataframe(args.database, args.start_date, args.end_date, variables)
    print(f"df: {len(frame):,} rows × {len(frame.columns)} columns")
    print(f"Memory: {frame.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    print(frame.head())
    if args.map:
        try:
            fig = create_map(
                frame, args.map_variable, args.map_month, args.map_positive_only
            )
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        path = args.map.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        details = (
            load_dataframe(args.database, args.start_date, args.end_date)
            if variables
            else frame
        )
        write_inspectable_map(fig, details, path)
        print(f"Map: {path.as_uri()}")
        print("Background map tiles require an internet connection.")
        if not args.no_browser:
            import webbrowser

            webbrowser.open(path.as_uri())
    return frame


def catalog_main(argv=None):
    from confoundry.ocean.data import load_catalog
    import duckdb

    parser = argparse.ArgumentParser(
        description="Load source-file catalogue metadata into pandas."
    )
    parser.add_argument(
        "--database", type=Path, default=DATA_DIRECTORY / "dive_db.duckdb"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/norwegian_ocean/catalogue.parquet"
    )
    args = parser.parse_args(argv)
    frame = load_catalog(args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.register("catalogue", frame)
        con.execute(
            "COPY catalogue TO '"
            + str(args.output).replace("'", "''")
            + "' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        recovered = con.read_parquet(str(args.output)).fetchdf()
    import pandas as pd

    pd.testing.assert_frame_equal(frame, recovered)
    print(f"df: {len(frame):,} records, {len(frame.columns)} columns")
    print(f"Saved and verified: {args.output}")
    print(frame.groupby(["data_source", "download_status"]).size().to_string())
    return frame


def variables_main(argv=None):
    from confoundry.ocean.variables import report_variables

    parser = argparse.ArgumentParser(description=report_variables.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output", type=Path, default=DATA_DIRECTORY / "variable_report"
    )
    parser.add_argument(
        "--pdf", type=Path, default=Path("output/pdf/plankton_variable_report.pdf")
    )
    return report_variables(**vars(parser.parse_args(argv)))


def atlas_main(argv=None):
    from confoundry.ocean.atlas import create_atlas

    parser = argparse.ArgumentParser(description=create_atlas.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, default=DATA_DIRECTORY / "data_atlas")
    preview = DATA_DIRECTORY / "norwegian_ocean_map_preview.png"
    parser.add_argument(
        "--map-preview", type=Path, default=preview if preview.exists() else None
    )
    return create_atlas(**vars(parser.parse_args(argv)))


def summary_main(argv=None):
    from confoundry.ocean.summary import summarize_models

    parser = argparse.ArgumentParser(description=summarize_models.__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output", type=Path, default=DATA_DIRECTORY / "plankton_summary"
    )
    parser.add_argument("--results", type=Path, default=DATA_DIRECTORY)
    return summarize_models(**vars(parser.parse_args(argv)))


def residualized_holdout_main(argv=None):
    from confoundry.validation.residualized import (
        ResidualizedHoldoutOptions,
        run_residualized_holdout,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Safely stage raw ARD, rebuild residualized data, and run 2025 "
            "causal holdout validation without overwriting the working DBs."
        )
    )
    parser.add_argument("-c", "--config", default="experiment.yaml")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--training-end-year", type=int, default=2024)
    parser.add_argument(
        "--month",
        dest="months",
        action="append",
        type=int,
        help="Observed target month to try. Defaults to all months 1..12.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--stage-dir",
        default=None,
        help="Directory for staged DBs/config. Defaults to holdout_stage_<year>.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Validation output directory. Defaults to causal_holdout_<year>_residualized.",
    )
    parser.add_argument(
        "--graph-db",
        default=None,
        help=(
            "Existing residualized graph DB trained through training-end-year. "
            "Defaults to <name>_residualized_graphs.duckdb."
        ),
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not try to download missing 2025 source rasters.",
    )
    parser.add_argument(
        "--allow-january",
        action="store_true",
        help=(
            "Allow January even if target shifting maps it onto the training "
            "year. By default it is skipped for strict holdout validation."
        ),
    )
    parser.add_argument(
        "--min-fit-samples",
        type=int,
        default=24,
        help="Minimum samples for each residualization fit.",
    )
    parser.add_argument(
        "--validation-min-train-samples",
        type=int,
        default=None,
        help=(
            "Minimum samples for holdout validation. Defaults to the number "
            "of historical years, capped at the validator default of 30."
        ),
    )
    return run_residualized_holdout(
        ResidualizedHoldoutOptions(**vars(parser.parse_args(argv)))
    )


def real_holdout_main(argv=None):
    from confoundry.validation.real import RealHoldoutOptions, validate_real_holdout

    parser = argparse.ArgumentParser(
        description="Validate a frozen residualized causal graph on real held-out data."
    )
    parser.add_argument("-c", "--config", required=True, help="Raw experiment YAML.")
    parser.add_argument("--evaluation-year", type=int, required=True)
    parser.add_argument("--training-end-year", type=int, required=True)
    parser.add_argument(
        "--month",
        dest="months",
        action="append",
        type=int,
        help="Observed target month. Repeat. Defaults to all available months.",
    )
    parser.add_argument("--source-db", default=None)
    parser.add_argument("--raw-ard-db", default=None)
    parser.add_argument("--raw-table", default=None)
    parser.add_argument("--graph-db", default=None)
    parser.add_argument("--graph-table", default="pixel_graphs")
    parser.add_argument("--graph-window-size", type=int, default=0)
    parser.add_argument("--effect-mode", choices=["direct", "total"], default="direct")
    parser.add_argument("--min-monthly-train-samples", type=int, default=10)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stage-dir", default=None)
    parser.add_argument("-o", "--output-dir", required=True)
    return validate_real_holdout(RealHoldoutOptions(**vars(parser.parse_args(argv))))
