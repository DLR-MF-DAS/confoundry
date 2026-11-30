"""Exercise the whole-library API and its compatibility boundary."""

import ast
import contextlib
import importlib
import inspect
import io
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
import yaml

from confoundry import causal, data, graphs, reports
from confoundry._registry import MODULES, WORKFLOWS
from confoundry.cli import main


def test_legacy_namespace_supports_dictionary_based_patch_restoration():
    from confoundry import gather as legacy
    from confoundry.data import ingestion

    original = ingestion.rowcol
    assert vars(legacy) is vars(ingestion)
    replacement = lambda *args: (0, 0)
    with patch.object(legacy, "rowcol", replacement):
        assert ingestion.rowcol is replacement
        assert vars(legacy)["rowcol"] is replacement
    assert legacy.rowcol is original
    assert ingestion.rowcol is original
    with patch.dict(vars(legacy), rowcol=replacement):
        assert legacy.rowcol is replacement
        assert ingestion.rowcol is replacement
    assert legacy.rowcol is original
    assert ingestion.rowcol is original


@pytest.mark.parametrize("entry", WORKFLOWS, ids=lambda entry: entry[0])
def test_migrated_workflows_have_python_functions_and_working_commands(entry):
    legacy, old_name, module, function, _, _, command = entry
    implementation = importlib.import_module(f"confoundry.{module}")
    if function:
        callback = getattr(implementation, function)
        assert inspect.isfunction(callback)
        assert not any(
            p.kind == p.VAR_KEYWORD
            for p in inspect.signature(callback).parameters.values()
        ), "Public workflows need explicit signatures"
    compatibility = importlib.import_module(f"confoundry.{legacy}")
    assert callable(getattr(compatibility, old_name))
    with contextlib.redirect_stdout(io.StringIO()) as output:
        try:
            main([*command.split(), "--help"])
        except SystemExit as exc:
            assert exc.code in (0, None)
    assert "usage:" in output.getvalue().lower()


def test_domain_code_does_not_depend_on_command_adapters():
    root = Path(__file__).parents[1] / "src/confoundry"
    forbidden = set(MODULES) | {"commands", "cli", "_cli"}
    for domain in (
        "data",
        "causal",
        "graphs",
        "prediction",
        "reports",
        "stratification",
        "validation",
        "ocean",
    ):
        for path in (root / domain).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    assert not any(alias.name == "click" for alias in node.names), path
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module not in {
                        f"confoundry.{name}" for name in forbidden
                    }, path
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "parse_args", path


def test_domain_imports_do_not_load_scientific_stacks_or_configure_logging(tmp_path):
    code = """
import logging, sys
before = list(logging.getLogger().handlers)
from confoundry import data, causal, graphs, prediction, reports, stratification, validation, downloaders, ocean
assert logging.getLogger().handlers == before
assert not {'lingam', 'torch', 'matplotlib.pyplot', 'duckdb'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


def test_drought_pipeline_runs_from_python_without_process_arguments(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-01", periods=72, freq="MS")
    frames = []
    for col in range(2):
        rain = rng.exponential(size=len(dates))
        seasonal = np.sin(2 * np.pi * dates.month / 12)
        frames.append(
            pd.DataFrame(
                {
                    "row": 0,
                    "col": col,
                    "year": dates.year,
                    "month": dates.month,
                    "x": float(col),
                    "y": 1.0,
                    "rain": rain + seasonal,
                    "ndvi": 0.8 * rain
                    + rng.exponential(size=len(dates)) / 3
                    + seasonal,
                }
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    raw = tmp_path / "raw.duckdb"
    with duckdb.connect(str(raw)) as connection:
        connection.register("frame", frame)
        connection.execute("CREATE TABLE demo AS SELECT * FROM frame")
    config = tmp_path / "demo.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "demo",
                "timeseries_table": "demo",
                "columns": [{"name": name, "shift": 0} for name in ("rain", "ndvi")],
            }
        )
    )
    residual_db = tmp_path / "residuals.duckdb"
    residual_config = tmp_path / "residuals.yaml"
    graph_db = tmp_path / "graphs.duckdb"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["notebook", "--unrelated"])
    residuals, models = causal.residualize_database(
        str(config),
        input_db=str(raw),
        output_db=str(residual_db),
        output_config=str(residual_config),
        graph_db=str(graph_db),
        fit_end_year=2014,
        min_fit_samples=36,
    )
    assert len(residuals) == len(frame)
    assert len(models) == 4
    assert set(models.status) == {"fit"}
    pd.testing.assert_frame_equal(data.load_table(raw, "demo"), frame)

    discovered = causal.discover_graphs(
        str(residual_config),
        bootstrap_samples=3,
        min_samples=30,
        output_db=str(graph_db),
        max_year=2014,
        workers=1,
    )
    assert len(discovered) == 2
    assert discovered.n_samples.eq(60).all()
    pd.testing.assert_frame_equal(
        discovered.dropna(axis=1, how="all").reset_index(drop=True),
        data.load_table(graph_db, "pixel_graphs").dropna(axis=1, how="all"),
        check_dtype=False,
    )
    diagnostic_db = tmp_path / "diagnostics.duckdb"
    diagnostics = causal.diagnose_graphs(
        str(residual_config),
        graphs_db_path=str(graph_db),
        diagnostics_db_path=str(diagnostic_db),
        whiteness_lags=3,
        workers=1,
    )
    assert len(diagnostics) == 2
    report = reports.report_diagnostics(
        diagnostics_db=str(diagnostic_db),
        output_dir=str(tmp_path / "diagnostic_report"),
    )
    assert report.is_file()
    grouped = graphs.group_graphs(db=str(graph_db), out_prefix=str(tmp_path / "groups"))
    assert len(grouped) == 2
    assert "graph_signature" in grouped


def test_configured_gathering_returns_measurements_and_summary(tmp_path, monkeypatch):
    raster = tmp_path / "source.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        width=2,
        height=1,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=-9999,
    ) as dst:
        dst.write(np.array([[7, 11]], dtype="int16"), 1)
    catalogue = pd.DataFrame(
        {
            "variable_name": ["temperature"],
            "acquisition_time": [pd.Timestamp("2020-01-01")],
            "file_name": [raster.name],
            "location_nickname": ["demo"],
            "data_source": ["fixture"],
            "frequency": ["daily"],
            "root_dir": [str(tmp_path)],
            "download_status": ["success"],
            "catalog_id": ["a"],
        }
    )
    source = tmp_path / "source.duckdb"
    with duckdb.connect(str(source)) as con:
        con.register("catalogue", catalogue)
        con.execute("CREATE TABLE geotiff_catalog AS SELECT * FROM catalogue")
    output = tmp_path / "measurements.duckdb"
    config = tmp_path / "gather.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "input_db": str(source),
                "output_db": str(output),
                "raster_base": str(tmp_path),
                "name": "demo",
                "reference_var": "temperature",
                "temporal_resolution": "monthly",
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    result = data.gather_from_config(str(config))
    assert result["rows"] == 2
    measurements = data.load_table(output, "demo")
    assert measurements.temperature.tolist() == [7, 11]
    sampled = data.sample_rasters(
        {"temperature": raster}, "temperature", year=2020, month=1
    )
    assert sampled.temperature.tolist() == [7, 11]
    assert sampled.col.tolist() == [0, 1]
    monkeypatch.setattr(
        plt, "show", lambda: pytest.fail("Library plotting opened a window")
    )
    figure = reports.plot_database(
        input_db=str(output),
        table_name="demo",
        year=2020,
        month=1,
        columns=("temperature",),
    )
    assert len(figure.axes) == 3
    plt.close(figure)


def test_invalid_library_parameters_raise_python_errors_before_io():
    with pytest.raises(ValueError, match="horizon"):
        causal.analyze_var_effects("absent.yaml", horizon=-1)
    with pytest.raises(ValueError, match="ci"):
        causal.intervene_direct("absent.yaml", targets_raw=("ndvi",), ci=1.5)
