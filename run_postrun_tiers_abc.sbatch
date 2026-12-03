#!/bin/bash
#SBATCH --job-name=postrun_abc
#SBATCH --partition=serc
#SBATCH --array=1-8
#SBATCH --mem=256G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/postrun_abc_%A_%a.out
#SBATCH --error=logs/postrun_abc_%A_%a.err
#
# ARRAY JOB, one task per AR6 category -- same pattern as run_n2o_big_
# cluster.sbatch and run_postrun_tier_e.sbatch. Each task processes
# EXACTLY ONE category via --category, with its accumulators sized to
# that category's own scenario count (not the 1174-scenario pool), and
# writes only to postrun/_percat/{CATEGORY}/ -- no shared writes between
# tasks. Every category is (re)computed from scratch; this run does NOT
# reuse or check any pre-existing tierABC__*.done checkpoint (the old
# sequential run's C1/C2 checkpoints are irrelevant here and never
# consulted).
#
# The previous sequential run (all 8 categories, one process, pool-wide
# accumulators) OOM-killed at exactly 64 GB, ~4h19m in, partway through
# C3 -- the accumulators were sized to the full 1174-scenario pool
# (17.18 GB baseline, computed from the array shapes) regardless of which
# category was running, so peak memory was pool-wide, not category-wide.
#
# ---------------------------------------------------------------------------
# SIZING
#
# Per-category computed floor (accumulator baseline, sized to n_scenarios
# for THAT category only, + ar6_chan/ar6_forcing pinned reference data for
# the whole category call, + one float64 upcast during percentile/paired-
# diff computation -- all computed from the actual array shapes, not
# estimated):
#   C1  90 scen -> 3.3 GB   C4 158 scen -> 5.9 GB   C7 153 scen -> 5.7 GB
#   C2 132 scen -> 4.9 GB   C5 210 scen -> 7.8 GB   C8  29 scen -> 1.1 GB
#   C3 305 scen -> 11.3 GB  C6  97 scen -> 3.6 GB
#
# --mem=256G / --cpus-per-task=8 (ceil(256/32)=8, serc's per-CPU memory
# cap) is MANDATED, not computed from the above -- deliberately not sized
# to the ~11.3 GB floor. The previous sizing pass computed 24-27 GB for
# C3 and it OOM-killed at 64 GB: a ~2.4x miss, with heap fragmentation
# across tens of thousands of array create/destroy cycles named
# explicitly as an unbounded contributor no code-level shape computation
# can capture. 256G is ~20x even the (also code-computed, so equally
# capable of under-shooting) 11.3 GB per-category floor. The goal here is
# not efficiency, it's making a second OOM impossible.
#
# --time=12:00:00: the failed run's own per-category wall times (C1 71min,
# C2 113min, both BEFORE the per-category memory fix) scale roughly
# linearly with scenario count (~0.8-0.86 min/scenario) -- C3 at that rate
# is ~4.4h. The per-category design also removes a real cost the old one
# had: every category rewrote the FULL 17 GB pool-wide array to disk,
# every time, regardless of category size; here each task only ever
# writes its own (much smaller) slice, so this should run faster than
# that extrapolation, not slower. 12h leaves generous headroom either way.
# ---------------------------------------------------------------------------
#
# NOT resumable across categories by design for this run -- each task
# either completes and writes postrun/_percat/{CATEGORY}/, or it doesn't
# and that category is simply missing when postrun_merge_percat.py runs
# (which fails loudly on a missing category rather than merging seven).
# If ONE task fails, resubmit just that array index:
#   sbatch --array=3 run_postrun_tiers_abc.sbatch
#
set -euo pipefail

export WAE_PROJECT_DIR=/scratch/users/lemoody/non_co2
SIF=/scratch/users/lemoody/non_co2/wae_sweep.sif

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${WAE_PROJECT_DIR}/logs"

CATEGORIES=(C1 C2 C3 C4 C5 C6 C7 C8)
CATEGORY="${CATEGORIES[$((SLURM_ARRAY_TASK_ID - 1))]}"

echo "=== postrun Tiers A/B/C (array task ${SLURM_ARRAY_TASK_ID}/8): ${CATEGORY} ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"
echo "mem alloc  : ${SLURM_MEM_PER_NODE:-unset} MB"
echo "cpus       : ${SLURM_CPUS_PER_TASK:-unset}"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/postrun_tier_abc.py" \
        --category "${CATEGORY}"

echo "finished   : $(date -Is)"

# Submit with:
#   sbatch run_postrun_tiers_abc.sbatch
#
# After ALL 8 array tasks show COMPLETED (sacct -j <jobid> --format=JobID,State):
#   sbatch run_postrun_merge_percat.sbatch
