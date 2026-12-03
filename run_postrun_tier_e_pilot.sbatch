#!/bin/bash
#SBATCH --job-name=postrun_e_pilot
#SBATCH --partition=serc
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/postrun_e_pilot_%j.out
#SBATCH --error=logs/postrun_e_pilot_%j.err
#
# MUST run before run_postrun_tier_e.sbatch. 3 scenarios, full 841 configs,
# one (category, arm) pair -- runs the EXACT same solve function the full
# job calls (postrun_tier_e.run_one_category_arm), so the timing measured
# here is real, not extrapolated from a simplified stand-in. Prints
# measured s/scenario, peak RSS, and recommended --mem/--cpus-per-task/
# --time for run_postrun_tier_e.sbatch -- READ THE LOG before editing that
# file's #SBATCH lines; do not submit the full job on the numbers already
# written there, they are placeholders pending this measurement.
#
# Requires postrun_tier_abc.py to have already run at least once for THIS
# category (it needs postrun/scenario_index.npz and scenario_metadata.csv).
#
set -euo pipefail

export WAE_PROJECT_DIR=/scratch/users/lemoody/non_co2
SIF=/scratch/users/lemoody/non_co2/wae_sweep.sif

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${WAE_PROJECT_DIR}/logs"

echo "=== postrun Tier E PILOT ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/postrun_tier_e_pilot.py" \
        --category C1 --arm zeroN2O_nzco2 --n-scenarios 3

echo "finished   : $(date -Is)"

# Submit with:
#   sbatch run_postrun_tier_e_pilot.sbatch
#
# C1/zeroN2O_nzco2 chosen as the pilot case because C1 has both the
# highest anchor coverage (so a per-scenario-anchor p0 is actually
# exercised, not skipped) and is the correctness case the rest of this
# project has consistently used first. Rerun with --arm grid_2026_25 too
# if you want a second data point for a FIXED-p0 arm (batched differently
# internally -- see postrun_tier_e.py's module docstring) before trusting
# a single measurement for every arm type.
