#!/bin/bash
#SBATCH --job-name=norwegian-gather
#SBATCH --partition=hpda2_compute
#SBATCH --account=hpda-c
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=gather-%j.log
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export GDAL_NUM_THREADS=1
"$HOME/miniforge3/envs/confoundry/bin/python" -m confoundry.gather \
  --config-path "${1:-configs/norwegian_ocean.yaml}" \
  --max-workers "${SLURM_CPUS_PER_TASK:-1}"
