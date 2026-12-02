#!/bin/bash
#SBATCH --job-name=norwegian-daily
#SBATCH --partition=hpda2_compute
#SBATCH --account=hpda-c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=gather-daily-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export GDAL_NUM_THREADS=1
# Confoundry must be installed in the selected environment.
RUN_PYTHON="${CONFOUNDRY_PYTHON:-$HOME/miniforge3/envs/confoundry/bin/python}"
"$RUN_PYTHON" -m confoundry.gather \
  --config-path "${1:-configs/norwegian_ocean_daily.yaml}" \
  --max-workers "${SLURM_CPUS_PER_TASK:-1}"
"$RUN_PYTHON" - "${1:-configs/norwegian_ocean_daily.yaml}" <<'PY'
import json
import sys
from pathlib import Path
import yaml
from confoundry.ocean.simplification import simplify_database

config = yaml.safe_load(Path(sys.argv[1]).read_text())
database = Path(config["output_db"])
output = database.with_name(database.stem + "_simplified.duckdb")
print(json.dumps(simplify_database(database, output, table=config["name"]), indent=2))
PY
