#!/bin/bash
#SBATCH --job-name=n2onz
#SBATCH --partition=serc
#SBATCH --array=1-8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/n2onz_%A_%a.out
#SBATCH --error=logs/n2onz_%A_%a.err
#
# t0-anchored zero-N2O counterfactual: ONE arm, one array task per category.
#
# ---------------------------------------------------------------------------
# NOTE ON THIS FILE'S HISTORY -- the previous version was broken
# ---------------------------------------------------------------------------
# It contained `cd /Users/laurenmoody/PycharmProjects/PythonProject`, a LOCAL
# laptop path that does not exist on the cluster, so with `set -e` every array
# task exited in ~5 s. It also had no --partition, no apptainer/SIF, and no
# thread pinning. The scaffolding below follows submit_n2o_sweep.sh.
#
# There is NO `cd` here by design: N2O_netzero_counterfactual.py resolves its
# own working directory from WAE_PROJECT_DIR
#   (FOLDERNAME = os.environ.get('WAE_PROJECT_DIR', <laptop default>)
#    followed by os.chdir(FOLDERNAME))
# so exporting that variable is both necessary and sufficient. Never cd to a
# local path.
#
# >>> VERIFY BEFORE SUBMITTING: WAE_PROJECT_DIR below is INFERRED from the SIF
# >>> location, because submit_n2o_sweep.sh is not in the local tree for me to
# >>> copy verbatim. If the project directory differs, fix that one line.
# ---------------------------------------------------------------------------
# SIZING -- measured, not scaled
# ---------------------------------------------------------------------------
# Two measured points on a laptop -- (2 scenarios, 5.58 GB) and a full C1
# (69 scenarios, 6.04 GB, 499.6 s, 0 errors, all checks through the
# consolidation tail) -- give
#
#     peak(n) ~= 0.0068 GB/scenario * n + 5.57 GB fixed
#
# against the 10-arm sweep's 0.79 * n + 3.4. Per-scenario consolidation cost
# is ~116x lower: one arm instead of ten, and float32 consolidation instead of
# upcasting to float64 on reload. With a single arm the peak is dominated by
# fixed overhead (interpreter + the 340 MB AR6 database + FaIR objects), not
# by consolidation, so it barely grows with category size:
#
#     C3 (213 scen, the sizing case)  ~7.0 GB     C5 (155)  ~6.6 GB
#     C7 (114)  ~6.3 GB               C1  (69)    ~6.0 GB   C8 (24) ~5.7 GB
#
# 32G is ~4.6x headroom on C3. Deliberately not trimmed to ~10G: this pipeline
# has already had one OOM kill, headroom is cheap at this size, and a killed
# C3 costs more than an over-request.
#
# Wall: 7.5 s/scenario measured (vs 44 s/scenario for the 10-arm sweep, which
# ran 11 FaIR scenarios per batch against 2 here). C3 ~27 min. 02:00:00 is
# ~4.4x headroom, and the run is resumable, so a timeout is recoverable.
#
# Disk: 3.2 MB/scenario -> ~2.7 GB for all eight categories.
# ---------------------------------------------------------------------------
# INPUT REQUIRED ON THE CLUSTER: data/n2o_netzero_t0.csv (836 rows), written
# locally by detect_netzero_ghg.py. The run asserts every scenario has a t0
# row and fails at load if it is missing, so upload it before submitting.
#
# This run does NOT regenerate the 'ar6' reference arm -- pair against the
# completed n2opct_calibrated_<cat>_ar6_raw.npz. Interim scope: clip_all is
# retained to match that output, so downstream reporting is 2100 only.
# ---------------------------------------------------------------------------

set -euo pipefail

# >>> the one line to check <<<
export WAE_PROJECT_DIR=/scratch/users/lemoody/non_co2
SIF=/scratch/users/lemoody/non_co2/wae_sweep.sif

# One thread per BLAS backend: the work is already parallel across the array,
# and unpinned BLAS oversubscribes the allocated cores.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${WAE_PROJECT_DIR}/logs" "${WAE_PROJECT_DIR}/raw_output"

CATEGORIES=(C1 C2 C3 C4 C5 C6 C7 C8)
CATEGORY="${CATEGORIES[$((SLURM_ARRAY_TASK_ID - 1))]}"

echo "=== n2o netzero counterfactual: ${CATEGORY} ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"
echo "project dir: ${WAE_PROJECT_DIR}"
echo "sif        : ${SIF}"
echo "mem alloc  : ${SLURM_MEM_PER_NODE:-unset} MB"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/N2O_netzero_counterfactual.py" \
        --category "${CATEGORY}" \
        --no-figures

echo "finished   : $(date -Is)"
ls -lh "${WAE_PROJECT_DIR}"/raw_output/n2onz_calibrated_"${CATEGORY}"_*_raw.npz
