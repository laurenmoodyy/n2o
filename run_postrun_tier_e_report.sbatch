#!/bin/bash
#SBATCH --job-name=postrun_e_report
#SBATCH --partition=serc
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/postrun_e_report_%j.out
#SBATCH --error=logs/postrun_e_report_%j.err
#
# Run ONCE, AFTER every task of run_postrun_tier_e.sbatch's array has
# finished (check with: sacct -j <array_jobid> --format=JobID,State --
# every one of the 8 rows should show COMPLETED). This reads the already-
# solved postrun/tierE/{cat}/{arm}.npz files written by the array job (no
# re-solving, cheap -- I/O and arithmetic, not Gauss-Newton) and builds the
# consolidated report sections (removal_burden, exchange rate, linearity
# fit, GWP100->CO2-fe->exchange-rate ladder, solver diagnostics, config
# count, CO2-fe real-vs-placeholder comparison) into postrun/RESULTS.md.
#
# NOT an array job and NOT safe to run concurrently with the array job or
# with itself -- it reads-modifies-writes the single shared RESULTS.md
# file (see postrun_tier_e.py's --solve-only docstring for why that race
# matters and why report-building was split out of the array job).
#
set -euo pipefail

export WAE_PROJECT_DIR=/scratch/users/lemoody/non_co2
SIF=/scratch/users/lemoody/non_co2/wae_sweep.sif

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${WAE_PROJECT_DIR}/logs"

echo "=== postrun Tier E -- report consolidation ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/postrun_tier_e.py" --report-only

echo "finished   : $(date -Is)"

# Submit with:
#   sbatch run_postrun_tier_e_report.sbatch
#
# Then, once Tiers A/B/C, C, and E are all done:
#   python3 postrun_manifest.py
