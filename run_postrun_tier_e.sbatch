#!/bin/bash
#SBATCH --job-name=postrun_e
#SBATCH --partition=serc
#SBATCH --array=1-8
#SBATCH --mem=24G
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/postrun_e_%A_%a.out
#SBATCH --error=logs/postrun_e_%A_%a.err
#
# ARRAY JOB, one task per AR6 category -- same pattern as the sweep itself
# (run_n2o_big_cluster.sbatch's --array=1-8 / CATEGORIES=(...) indexing).
# Every (scenario, config) solve is independent and per-task memory is
# small (see sizing below), so category-parallel is the natural unit; C3
# dominates single-threaded wall time (~29% of the total workload, not an
# even 1/8th -- see the report), so this array turns a ~51h single-
# threaded run into ~14-15h wall time, not ~6h.
#
# ---------------------------------------------------------------------------
# SIZING -- from the pilot (postrun_tier_e_pilot.py, C1/zeroN2O_nzco2,
# 3 scenarios, full 841 configs): 16.61 s/scenario-arm-pair, peak RSS 2.29 GB.
#
# Real per-category workload (6 always-defined arms -- the 5 grid_2026_*
# plus zeroN2O_2026, the X=1/100%-abatement endpoint of that same curve --
# x n_scenarios, + 4 nzco2-family arms x n_reaching_nzco2, + 4 nzghg-family
# arms x n_reaching_nzghg -- computed from data/n2o_netzero_t0.csv /
# n2o_netzero_co2_t0.csv, not assumed):
#   C1 1084 pairs -> 5.0h   C4 1612 pairs -> 7.4h   C7  918 pairs -> 4.2h
#   C2 1784 pairs -> 8.2h   C5 1636 pairs -> 7.6h   C8  174 pairs -> 0.8h
#   C3 3190 pairs -> 14.7h  C6  582 pairs -> 2.7h
# Total: 10980 pairs, ~50.7h single-threaded. C3 is the long pole.
# --time=24:00:00 gives C3 ~1.6x headroom over its measured-rate estimate.
#
# --mem=24G is NOT a second measurement -- the pilot only tested n=3
# scenarios in one (category, arm) call. run_one_category_arm() accumulates
# each scenario's removal trajectory in a Python list across the whole
# call, so peak RSS should grow somewhat with scenario count, not stay
# flat the way the sweep's own channel-wise consolidation does. Extrapolated
# from the pilot's own numbers: at n=3, ~11 MB of the 2.29 GB is
# attributable to that per-scenario accumulation (550x841x8 bytes each),
# so the remaining ~2.28 GB looks like fixed overhead (pandas/numpy/
# calibration-file loading), and C3's worst single-arm call (up to 305
# scenarios) would add roughly another 1.1 GB on top of that same floor --
# an estimated ~3.4 GB peak for C3, not measured. 24G is ~7x that estimate;
# --cpus-per-task=1 satisfies ceil(24/32)=1 (serc's per-CPU memory cap).
# If you want a measured number instead of this extrapolation, rerun the
# pilot against C3 with a larger --n-scenarios before trusting this at the
# edges -- 24G leaves enough headroom that this is offered, not required.
# ---------------------------------------------------------------------------
#
# RESUMABLE PER CATEGORY (and per arm, within a category): each (category,
# arm) pair is checkpointed independently via postrun/_checkpoints/
# tierE__{cat}_{arm}.done, validated by opening the file, not just
# checking it exists (see postrun_common.checkpoint_done). If a task times
# out mid-category, resubmitting the SAME --array index (or the same
# CATEGORIES entry) skips every already-completed arm and continues from
# where it stopped -- no lost work, no re-solving.
#
# --solve-only: REQUIRED here. Report-building (build_report /
# compare_co2fe_n2o_choice) reads and re-writes the single shared
# postrun/RESULTS.md file -- running it from 8 concurrent array tasks
# would race. Run run_postrun_tier_e_report.sbatch ONCE, separately, after
# every array task in this job has finished.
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

echo "=== postrun Tier E (array task ${SLURM_ARRAY_TASK_ID}/8): ${CATEGORY} ==="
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
    python3 "${WAE_PROJECT_DIR}/postrun_tier_e.py" \
        --categories "${CATEGORY}" \
        --solve-only

echo "finished   : $(date -Is)"

# Submit with:
#   sbatch run_postrun_tier_e.sbatch
#
# After ALL 8 array tasks show COMPLETED (check with: sacct -j <jobid> --format=JobID,State):
#   sbatch run_postrun_tier_e_report.sbatch
