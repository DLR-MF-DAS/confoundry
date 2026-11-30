import shlex
import subprocess
import sys

import duckdb
import pandas as pd
import pytest

from confoundry import remote_dataframe as remote


@pytest.fixture
def local_transport(monkeypatch):
    """Execute the exact remote payload locally, without an SSH server."""
    original = remote._command

    def command(*args, **kwargs):
        argv = shlex.split(original(*args, **kwargs)[-1])
        argv[0] = sys.executable
        return argv

    monkeypatch.setattr(remote, "_command", command)


def test_round_trip(tmp_path, local_transport):
    database = tmp_path / "source.duckdb"
    expected = pd.DataFrame({"time": pd.to_datetime(["2020-01-01", "2020-02-01"]),
                             "temperature": [2.5, float("nan")]})
    with duckdb.connect(str(database)) as con:
        con.register("source", expected)
        con.execute('CREATE TABLE "ocean""measurements" AS SELECT * FROM source')
    metadata = remote.inspect_remote_database(database=database)
    assert metadata[0]["table"] == 'ocean"measurements'
    output = tmp_path / "local.parquet"
    actual = remote.fetch_dataframe(output, database=database,
                                    table='ocean"measurements')
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    pd.testing.assert_frame_equal(remote.read_local_dataframe(output), actual)
    assert len(remote.fetch_dataframe(output, database=database, limit=1)) == 1


def test_catalogue_is_not_implicitly_measurements(tmp_path, local_transport):
    database = tmp_path / "catalogue.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("CREATE TABLE geotiff_catalog (file_name VARCHAR)")
        con.execute("CREATE TABLE locations (location_nickname VARCHAR)")
    output = tmp_path / "existing.parquet"
    output.write_bytes(b"previous export")
    with pytest.raises(subprocess.CalledProcessError):
        remote.fetch_dataframe(output, database=database)
    assert output.read_bytes() == b"previous export"
    assert not list(tmp_path.glob("*.part"))


def test_ambiguous_database_requires_table(tmp_path, local_transport):
    database = tmp_path / "multiple.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("CREATE TABLE a (x INTEGER)")
        con.execute("CREATE TABLE b (x INTEGER)")
    with pytest.raises(subprocess.CalledProcessError):
        remote.fetch_dataframe(tmp_path / "data.parquet", database=database)


def test_command_quotes_shell_arguments():
    command = remote._command("terrabyte", "/path with spaces/python",
                              "/data/it's a database.duckdb")
    argv = shlex.split(command[-1])
    assert argv[:3] == ["/path with spaces/python", "-c", remote.REMOTE_SCRIPT]
    with pytest.raises(ValueError):
        remote._command("terrabyte", "python3", "data.duckdb", limit=-1)
