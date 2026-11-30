"""Simplify gathered ocean measurements at each existing pixel/time row.

CMEMS depth means ignore missing depths and include depths <= 10 m. Plankton
totals require all five components. Zero total abundance is missing, so those
pixel/time rows are excluded. Individual groups can be zero when the total is positive.
Temporal resolution is inherited from the input (no temporal reaggregation).
"""

import argparse
import json
from pathlib import Path
import re

import duckdb


PLANKTON = (
    "abundance_carnivore",
    "abundance_detritivore",
    "abundance_herbivore",
    "abundance_onmivore",
    "abundance_undefined",
)


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def simplify_database(database, output, table="norwegian_ocean"):
    """Write a separate, filtered database and return its dimensions/recipe."""
    database, output = Path(database).resolve(), Path(output).resolve()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Output or partial output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(partial)) as con:
        con.execute(
            "ATTACH '" + str(database).replace("'", "''") + "' AS original (READ_ONLY)"
        )
        source = "original.main." + quote(table)
        columns = [r[0] for r in con.execute("DESCRIBE " + source).fetchall()]
        if not set(PLANKTON).issubset(columns):
            raise ValueError("Input must contain all five plankton abundance columns")
        cmems = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT variable_name FROM original.main.source_catalog "
                "WHERE data_source = 'CMEMS' ORDER BY variable_name"
            ).fetchall()
        ]
        groups = {}
        for name in cmems:
            if name not in columns:
                raise ValueError(
                    f"CMEMS variable missing from measurement table: {name}"
                )
            match = re.fullmatch(r"(.+)_depth_([0-9]+(?:\.[0-9]+)?)m", name)
            if not match:
                raise ValueError(f"Unrecognized CMEMS depth variable: {name}")
            variable, depth = match.group(1), float(match.group(2))
            if depth <= 10:
                groups.setdefault(variable, []).append((depth, name))
        retained = [c for c in columns if c not in set(cmems) | set(PLANKTON)]
        aggregated_names = set(groups) | {"plankton_abundance"}
        if aggregated_names.intersection(retained) or "plankton_abundance" in groups:
            raise ValueError("Aggregated names collide with existing columns")
        groups = {
            name: [column for _, column in sorted(depths)]
            for name, depths in sorted(groups.items())
        }
        expressions = [quote(c) for c in retained]
        for name, depths in groups.items():
            expressions.append(
                "list_avg(list_value("
                + ", ".join(map(quote, depths))
                + ")) AS "
                + quote(name)
            )
        total = "(" + " + ".join(map(quote, PLANKTON)) + ")"
        expressions.append(total + " AS plankton_abundance")
        # A missing trophic group must not silently be interpreted as zero.
        available = " AND ".join("isfinite(" + quote(c) + ")" for c in PLANKTON)
        available += " AND " + total + " > 0"
        input_rows = con.execute("SELECT count(*) FROM " + source).fetchone()[0]
        con.execute(
            "CREATE TABLE "
            + quote(table)
            + " AS SELECT "
            + ", ".join(expressions)
            + " FROM "
            + source
            + " WHERE "
            + available
        )
        con.execute(
            "CREATE TABLE source_catalog AS SELECT * FROM original.main.source_catalog"
        )
        con.execute(
            "CREATE TABLE gather_metadata AS SELECT * FROM original.main.gather_metadata"
        )
        rows = con.execute("SELECT count(*) FROM " + quote(table)).fetchone()[0]
        recipe = dict(
            input=str(database),
            table=table,
            input_rows=input_rows,
            rows=rows,
            columns=len(expressions),
            cmems_depth_groups=groups,
            excluded_deep_columns=sorted(
                set(cmems) - {c for g in groups.values() for c in g}
            ),
            depth_reduction="unweighted mean of available depths <= 10 m at each pixel/time",
            temporal_reduction="none; inherits existing input time resolution",
            plankton_columns=list(PLANKTON),
            plankton_reduction="sum of all five components",
            zero_abundance_is_missing=True,
            row_filter="all five components finite and summed abundance > 0 at this pixel/time",
        )
        con.execute("CREATE TABLE preprocessing_metadata (settings JSON)")
        con.execute(
            "INSERT INTO preprocessing_metadata VALUES (?)", [json.dumps(recipe)]
        )
        con.execute("CHECKPOINT")
    partial.rename(output)
    return recipe
