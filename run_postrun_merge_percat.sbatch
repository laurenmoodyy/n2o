#!/bin/bash
#SBATCH --job-name=postrun_merge
#SBATCH --partition=serc
#SBATCH --mem=32G
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/postrun_merge_%j.out
#SBATCH --error=logs/postrun_merge_%j.err
#
# Run ONCE, AFTER every task of run_postrun_tiers_abc.sbatch's array shows
# COMPLETED (sacct -j <array_jobid> --format=JobID,State -- all 8 rows).
# Concatenates postrun/_percat/{CAT}/ into postrun/tierA|tierB|tierC/
# (full 1174-scenario pool), placed by the real global_idx from
# postrun/scenario_index.npz. Fails loudly, writes nothing, if any
# category is missing. Does not touch postrun/tierE/. Appends to
# postrun/RESULTS.md, does not overwrite it.
#
# --mem=32G: this process holds ONE full-pool-sized array at a time (the
# 17.18 GB pool-wide baseline computed earlier applies to all 15 Tier B
# vars/14 Tier A vars/2 Tier C arrays if summed, but merge_tier_b/a/c only
# ever hold ONE variable's own full-pool array, plus each category's
# small per-category slice being copied in) -- comfortably under 32G;
# generous, not tight, consistent with "memory is not the budget being
# protected" here either.
#
set -euo pipefail

export WAE_PROJECT_DIR=/scratch/users/lemoody/non_co2
SIF=/scratch/users/lemoody/non_co2/wae_sweep.sif

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${WAE_PROJECT_DIR}/logs"

echo "=== postrun Tiers A/B/C -- merge ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/postrun_merge_percat.py"

echo "finished   : $(date -Is)"

# Submit with:
#   sbatch run_postrun_merge_percat.sbatch
