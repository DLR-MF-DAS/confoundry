"""Public contracts: installation, thin commands, library calls and packaged assets."""

import ast
import os
from pathlib import Path
import runpy
import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

from confoundry import data, ocean, reports

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ocean_database(tmp_path):
    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
            "year": [2020] * 3,
            "month": [1, 2, 3],
            "row": [0] * 3,
            "col": [0] * 3,
            "x": [10.0] * 3,
            "y": [67.0] * 3,
            "thetao": [5.0, 6.0, 100.0],
            "plankton_abundance": [2.0, 3.0, 0.0],
        }
    )
    path = tmp_path / "ocean.duckdb"
    with duckdb.connect(str(path)) as con:
        con.register("frame", frame)
        con.execute("CREATE TABLE norwegian_ocean AS SELECT * FROM frame")
        con.execute('CREATE TABLE "odd table" ("a""b" INTEGER)')
        con.execute('INSERT INTO "odd table" VALUES (42)')
    return path


def test_read_only_library_and_map_outside_checkout(
    ocean_database, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["unrelated-notebook", "--unknown-option"])
    frame = ocean.load_dataframe(str(ocean_database))
    assert frame.thetao.tolist() == [5.0, 6.0]
    # Generic access does not silently apply the ocean population filter.
    assert len(data.load_table(ocean_database, "norwegian_ocean")) == 3
    assert (
        data.load_table(ocean_database, "odd table", columns=['a"b']).iloc[0, 0] == 42
    )
    with pytest.raises(ValueError):
        data.load_table(ocean_database, "odd table", columns=[])
    html = reports.save_map(frame, tmp_path / "nested/map.html")
    assert html.exists()
    assert "plotly_click" in html.read_text()
    assert "2020-02-01" in html.read_text()


def test_interactive_legacy_loader_still_exposes_df(ocean_database, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["load_norwegian_ocean_measurements.py", "--database", str(ocean_database)],
    )
    namespace = runpy.run_path(
        str(ROOT / "scripts/load_norwegian_ocean_measurements.py"), run_name="__main__"
    )
    assert len(namespace["df"]) == 2


def test_predict_forest_roundtrip(tmp_path):
    import joblib
    from confoundry.ocean.forest import fit_model

    x = pd.DataFrame({"thetao": np.arange(20.0)})
    model = fit_model(x, np.arange(20.0) ** 2, {"max_depth": 3}, False, 5, 42)
    path = tmp_path / "forest.joblib"
    joblib.dump({"model": model, "features": ["thetao"], "log_target": False}, path)
    np.testing.assert_allclose(ocean.predict_forest(x, path), model.predict(x))


def test_top_level_import_is_lightweight_and_has_no_data_side_effects(tmp_path):
    # Do not inherit pytest's source-path injection: test the installed package.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import confoundry, sys; "
            'assert not any(n in sys.modules for n in ["torch", "duckdb", "matplotlib.pyplot"]); '
            "print(confoundry.__version__)",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "0.2.3"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "command",
    [
        ["--help"],
        ["ocean", "load", "--help"],
        ["ocean", "forest", "--help"],
        ["ocean", "kan", "--help"],
        ["report", "atlas", "--help"],
        ["report", "variables", "--help"],
        ["validate", "real", "--help"],
        ["validate", "residualized", "--help"],
        ["gather", "--help"],
    ],
)
def test_unified_commands_offer_help_without_data(command, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "confoundry", *command],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage" in result.stdout.lower()


def test_scripts_are_entry_points_not_implementations():
    for path in (ROOT / "scripts").glob("*.py"):
        tree = ast.parse(path.read_text())
        assert not any(
            isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in tree.body
        ), path
        assert "sys.path" not in path.read_text(), path


def test_public_exports_are_resolvable():
    import confoundry

    for name in confoundry.__all__:
        module = getattr(confoundry, name)
        for export in module.__all__:
            assert callable(getattr(module, export)), (name, export)


def test_legacy_kan_imports_use_same_implementation():
    from confoundry.plankton_index import predict_index
    from confoundry.plankton_pruning import prune_saved_index

    assert predict_index is ocean.predict_index
    assert prune_saved_index is ocean.prune_saved_index


def test_causal_api_preserves_dataframe_contract():
    from confoundry import causal

    time = pd.date_range("2010-01-01", periods=48, freq="MS")
    frame = pd.DataFrame(
        {
            "row": 0,
            "col": 0,
            "year": time.year,
            "month": time.month,
            "temperature": time.month + np.arange(48) / 48,
        }
    )
    result, models = causal.residualize(
        frame,
        ["temperature"],
        fit_end_year=2012,
        min_fit_samples=24,
        min_month_samples=2,
    )
    assert "temperature_resid" in result
    assert "temperature_resid" not in frame
    assert len(result) == len(frame)
    assert not models.empty


def test_benchmark_runs_as_library_and_writes_results(tmp_path, monkeypatch):
    from confoundry.ocean import benchmark
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(7)
    dates = pd.date_range('2010-01-01', '2022-12-01', freq='MS')
    frame = pd.DataFrame({'time': dates, 'row': 0, 'col': 0,
                          'plankton_abundance': rng.uniform(1, 20, len(dates))})
    for name in ['spar', 'mlotst', 'thetao', 'so']:
        frame[name] = rng.normal(size=len(dates))
    path = tmp_path / 'bench.duckdb'
    with duckdb.connect(str(path)) as con:
        con.register('frame', frame)
        con.execute('CREATE TABLE norwegian_ocean AS SELECT * FROM frame')
    monkeypatch.setattr(benchmark, 'candidates', lambda seed: iter([
        ('forest', RandomForestRegressor(n_estimators=5, random_state=seed), {'n_estimators': 5})]))
    output = tmp_path / 'results'
    report = ocean.benchmark_regressors(str(path), output=str(output))
    assert report['split_counts']['test'] == 24
    predictions = pd.read_csv(output / 'test_predictions.csv')
    assert len(predictions) == 24
    assert np.isfinite(predictions.forest).all()
    assert (output / 'test_comparison.pdf').is_file()
