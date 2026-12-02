"""Gather daily GeoTIFF catalogues onto a fixed grid, streaming to DuckDB."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from multiprocessing import get_context
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol, xy
from rasterio.warp import transform


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def sample_raster(path, grid, bitmask=False):
    """Sample band 1 at reference pixel centres, as in gather.map_pixel_to_all.

    Read masks before scaling. Coordinate-based indexing also handles south-up
    rasters, differing grids and CRSs without interpolating measurements.
    """
    with rasterio.open(path) as src:
        if src.count != 1:
            raise ValueError(f"Expected one raster band: {path} has {src.count}")
        if src.crs is None:
            raise ValueError(f"Raster has no CRS: {path}")
        x, y = grid["x"], grid["y"]
        if src.crs != rasterio.crs.CRS.from_string(grid["crs"]):
            x, y = transform(grid["crs"], src.crs, x, y)
        rows, cols = rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        if bitmask:
            if src.scales[0] != 1 or src.offsets[0] != 0:
                raise ValueError(f"Bit flags must have identity scale/offset: {path}")
            values = src.read(1, masked=True)
            sampled = values[rows[inside], cols[inside]]
            valid = sampled.compressed()
            if np.issubdtype(values.dtype, np.floating):
                if (
                    np.any(~np.isfinite(valid))
                    or np.any(valid != np.floor(valid))
                    or np.any(valid > 2**53)
                ):
                    raise ValueError(
                        f"Bit flags are not exactly representable integers: {path}"
                    )
            if np.any(valid < 0):
                raise ValueError(f"Negative bit flags: {path}")
            result = np.ma.masked_all(len(x), dtype=np.uint64)
            result[inside] = sampled
            return result
        result = np.full(len(x), np.nan)
        values = src.read(1, masked=True).astype("float64").filled(np.nan)
        result[inside] = values[rows[inside], cols[inside]]
        result = result * src.scales[0] + src.offsets[0]
        result[~np.isfinite(result)] = np.nan
        return result


def _reduce(paths, grid, reducer):
    total = np.zeros(len(grid["x"]))
    count = np.zeros(len(total), dtype=np.int32)
    flags = np.zeros(len(total), dtype=np.uint64)
    for path in paths:
        values = sample_raster(path, grid, bitmask=reducer == "bitwise_or")
        if reducer == "bitwise_or":
            valid = ~np.ma.getmaskarray(values)
            flags[valid] |= values.data[valid]
        else:
            valid = np.isfinite(values)
            total[valid] += values[valid]
        count[valid] += 1
    if reducer == "bitwise_or":
        return np.ma.array(flags, mask=count == 0)
    return np.divide(total, count, out=np.full(len(total), np.nan), where=count > 0)


def _gather_period(task):
    period, records, grid, variables, reducers = task
    timestamp = pd.Timestamp(period)
    frame = pd.DataFrame(
        {
            "time": timestamp,
            "year": timestamp.year,
            "month": timestamp.month,
            "row": grid["row"],
            "col": grid["col"],
            "x": grid["x"],
            "y": grid["y"],
            "month_sin": np.sin(2 * np.pi * timestamp.month / 12),
            "month_cos": np.cos(2 * np.pi * timestamp.month / 12),
        }
    )
    for variable in variables:
        selected = records[records.variable_name == variable]
        reducer = reducers.get(variable, "mean")
        total = np.zeros(len(frame))
        count = np.zeros(len(frame), dtype=np.int32)
        flags = np.zeros(len(frame), dtype=np.uint64)
        # First combine scenes within a day, then equally weight valid days.
        for _, day in selected.groupby("day", sort=True):
            values = _reduce(day.path, grid, reducer)
            if reducer == "bitwise_or":
                valid = ~np.ma.getmaskarray(values)
                flags[valid] |= values.data[valid]
            else:
                valid = np.isfinite(values)
                total[valid] += values[valid]
            count[valid] += 1
        if reducer == "bitwise_or":
            # Nullable integers preserve the meaning of the flag bit field.
            frame[variable] = pd.array(flags, dtype="UInt64")
            frame.loc[count == 0, variable] = pd.NA
        else:
            frame[variable] = np.divide(
                total, count, out=np.full(len(frame), np.nan), where=count > 0
            )
    return frame


def _gather_observed_period(task):
    period, records, grid, variables, reducers, observation_columns = task
    observed = _gather_period((period, records, grid, observation_columns, reducers))
    values = observed[list(observation_columns)].to_numpy(dtype=float)
    total = values.sum(axis=1)
    keep = np.isfinite(values).all(axis=1) & np.isfinite(total) & (total > 0)
    selected_grid = {
        key: value if key == "crs" else value[keep]
        for key, value in grid.items()
    }
    if not keep.any():
        return None
    return _gather_period((period, records, selected_grid, variables, reducers))


def gather_catalog_to_database(
    database,
    output,
    raster_base,
    location,
    reference_var,
    temporal_resolution,
    *,
    start_date=None,
    end_date=None,
    variables=None,
    reducers=None,
    observation_columns=None,
    max_workers=1,
):
    """Gather successful daily catalogue records into a measurement database.

    Output has one row per reference pixel and day/month. Multiple scenes in a
    day are averaged; monthly values equally weight valid daily means. Optional
    ``bitwise_or`` reducers combine flags. No scientific quality thresholds are
    applied. Failed downloads are excluded; missing successful files are errors.
    The first reference raster fixes the grid for the whole selected period.
    The output must not exist and becomes visible only on successful completion.
    With ``observation_columns``, require daily resolution and retain only pixels
    where all listed components are finite and their sum is finite and positive.
    Other variables are sampled on that same calendar date; missing values are
    not filled from other dates. Daily products do not establish subdaily matches.
    """
    if temporal_resolution not in ("daily", "monthly"):
        raise ValueError("temporal_resolution must be daily or monthly")
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    reducers = dict(reducers or {})
    if observation_columns is not None:
        observation_columns = tuple(observation_columns)
        if not observation_columns or len(set(observation_columns)) != len(observation_columns):
            raise ValueError("observation_columns must be nonempty and unique")
        if temporal_resolution != "daily":
            raise ValueError("observation_columns requires daily temporal resolution")
        if any(reducers.get(c, "mean") != "mean" for c in observation_columns):
            raise ValueError("Observation components require the mean reducer")
    if any(r not in ("mean", "bitwise_or") for r in reducers.values()):
        raise ValueError("Supported reducers: mean, bitwise_or")
    output = Path(output).resolve()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Output or partial output already exists: {output}")
    with duckdb.connect(str(database), read_only=True) as con:
        catalog = con.execute(
            "SELECT * FROM geotiff_catalog WHERE location_nickname = ? "
            "AND download_status = 'success' ORDER BY acquisition_time, catalog_id",
            [location],
        ).fetchdf()
    catalog["day"] = pd.to_datetime(catalog.acquisition_time).dt.normalize()
    if start_date:
        catalog = catalog[catalog.day >= pd.Timestamp(start_date)]
    if end_date:
        catalog = catalog[catalog.day <= pd.Timestamp(end_date)]
    if variables is not None:
        missing = set(variables) - set(catalog.variable_name)
        if missing:
            raise ValueError(f"Variables not present in date range: {sorted(missing)}")
        catalog = catalog[catalog.variable_name.isin(variables)]
    if catalog.empty or reference_var not in set(catalog.variable_name):
        raise ValueError("No matching data or reference variable missing")
    if set(catalog.frequency) != {"daily"} or catalog.day.isna().any():
        raise ValueError("Expected daily rasters with acquisition timestamps")
    collisions = catalog.groupby("variable_name").data_source.nunique()
    if (collisions > 1).any():
        raise ValueError("Variable names must be unique across data sources")
    variables = sorted(catalog.variable_name.unique())
    if observation_columns and not set(observation_columns).issubset(variables):
        raise ValueError("Observation columns must be present in selected variables")
    reserved = {
        "time",
        "year",
        "month",
        "row",
        "col",
        "x",
        "y",
        "month_sin",
        "month_cos",
    }
    if reserved.intersection(variables):
        raise ValueError("Variable names collide with coordinate columns")
    catalog = catalog.copy()
    catalog["path"] = [
        str(Path(raster_base) / root / name)
        for root, name in zip(catalog.root_dir, catalog.file_name)
    ]
    # A stat per raster can take many minutes on an HPC parallel filesystem.
    # Scan each directory once, using directory-entry type information instead.
    by_directory = {}
    for filename in catalog.path.unique():
        path = Path(filename)
        by_directory.setdefault(path.parent, set()).add(path.name)
    missing = []
    for directory, names in by_directory.items():
        try:
            with os.scandir(directory) as entries:
                available = {
                    entry.name
                    for entry in entries
                    if entry.name in names and entry.is_file()
                }
        except FileNotFoundError:
            available = set()
        missing.extend(str(directory / name) for name in sorted(names - available))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} catalogue rasters missing; first: {missing[0]}"
        )
    reference_path = catalog.loc[catalog.variable_name == reference_var, "path"].iloc[0]
    with rasterio.open(reference_path) as ref:
        if ref.crs is None:
            raise ValueError("Reference raster has no CRS")
        rows, cols = np.indices(ref.shape)
        rows, cols = rows.ravel(), cols.ravel()
        x, y = xy(ref.transform, rows, cols)
        grid = dict(
            row=rows, col=cols, x=np.asarray(x), y=np.asarray(y), crs=str(ref.crs)
        )
        grid_metadata = dict(
            height=ref.height,
            width=ref.width,
            crs=str(ref.crs),
            transform=list(ref.transform),
            reference_path=reference_path,
        )
    catalog["period"] = (
        catalog.day.dt.to_period("M").dt.to_timestamp()
        if temporal_resolution == "monthly"
        else catalog.day
    )
    tasks = [
        (period, rows, grid, variables, reducers)
        for period, rows in catalog.groupby("period", sort=True)
    ]
    worker = _gather_period
    if observation_columns:
        tasks = [task + (observation_columns,) for task in tasks
                 if set(observation_columns).issubset(task[1].variable_name)]
        worker = _gather_observed_period
    settings = dict(
        location=location,
        reference_var=reference_var,
        temporal_resolution=temporal_resolution,
        start_date=start_date,
        end_date=end_date,
        reducers=reducers,
        variables=variables,
        grid=grid_metadata,
        aggregation="scene mean then equal-weight daily mean",
        spatial_sampling="reference pixel centre; nearest source pixel",
        quality_filter="raster masks and finite values only",
        observation_columns=observation_columns,
        observation_filter=("all components finite; finite positive sum; same calendar date"
                            if observation_columns else None),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    table = quote(location)
    nrows = 0
    with duckdb.connect(str(partial)) as con:
        con.execute("SET threads = 2")
        con.register("catalog_frame", catalog)
        con.execute("CREATE TABLE source_catalog AS SELECT * FROM catalog_frame")
        con.execute("CREATE TABLE gather_metadata (settings JSON)")
        con.execute("INSERT INTO gather_metadata VALUES (?)", [json.dumps(settings)])
        context = (
            ProcessPoolExecutor(
                max_workers=max_workers, mp_context=get_context("spawn")
            )
            if max_workers > 1
            else nullcontext()
        )
        with context as pool:
            # Bound queued results so large daily runs do not accumulate in RAM.
            for offset in range(0, len(tasks), max_workers):
                batch = tasks[offset : offset + max_workers]
                results = (
                    pool.map(worker, batch)
                    if pool
                    else map(worker, batch)
                )
                for frame in results:
                    if frame is None:
                        continue
                    con.register("period_frame", frame)
                    if nrows == 0:
                        con.execute(
                            f"CREATE TABLE {table} AS SELECT * FROM period_frame"
                        )
                    else:
                        con.execute(f"INSERT INTO {table} SELECT * FROM period_frame")
                    nrows += len(frame)
                    print(
                        f"{frame.time.iloc[0].date()}: {nrows:,} rows written",
                        flush=True,
                    )
        if nrows == 0:
            raise ValueError("No valid observations found; partial output retained for inspection")
        con.execute("CHECKPOINT")
    partial.rename(output)
    return {
        "output": str(output),
        "table": location,
        "rows": nrows,
        "pixels": len(grid["row"]),
        "periods": len(tasks),
        "variables": len(variables),
    }
