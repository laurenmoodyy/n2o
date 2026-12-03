#!/bin/bash
#SBATCH --job-name=n2opct
#SBATCH --partition=serc
#SBATCH --array=1-8
#SBATCH --cpus-per-task=4
#SBATCH --mem=140G
#SBATCH --time=10:00:00
#SBATCH --output=logs/n2opct_%A_%a.out
#SBATCH --error=logs/n2opct_%A_%a.err
#
# 10-arm empirical N2O percentile sweep: one array task per AR6 category.
#
# ---------------------------------------------------------------------------
# NOTE ON THIS FILE'S HISTORY -- the previous version was broken
# ---------------------------------------------------------------------------
# It contained `cd /Users/laurenmoody/PycharmProjects/PythonProject`, a LOCAL
# laptop path that does not exist on the cluster, so with `set -e` every array
# task would exit immediately. It also had no --partition, no apptainer/SIF,
# and no thread pinning. The scaffolding below follows submit_n2o_sweep.sh.
#
# There is NO `cd` here by design: N2O_percentile_exploration.py resolves its
# own working directory from WAE_PROJECT_DIR and chdir's itself, so exporting
# that variable is both necessary and sufficient. Never cd to a local path.
#
# >>> VERIFY BEFORE SUBMITTING: WAE_PROJECT_DIR below is INFERRED from the SIF
# >>> location. If the project directory differs, fix that one line.
# ---------------------------------------------------------------------------
# SIZING -- measured on a full C8 run (24 scenarios, 10 arms, 975 s wall,
# 14.39 GB peak, 0.80 GB output), which fixes
#
#     peak(n) ~= 0.371 GB/scenario * n + 5.5 GB overhead
#
# The binding constraint is CONSOLIDATION, which holds
#     10 policies x 10 arrays x (time x n_scen x 841 configs)
# in float64. Extrapolating: C3 (213) ~84.5 GB, C5 (155) ~63 GB, C7 (114)
# ~47 GB. 96G would leave only ~12% headroom on C3, and this pipeline has
# already had one OOM kill (a 7-arm run, 5 tasks at 24G), so 140G is used.
#
# If 140G cannot be granted, the fix is NOT to lower --mem but to make
# consolidation stream (keep float32 instead of upcasting to float64 on
# reload, as N2O_netzero_counterfactual.py now does). Do not lower it and
# hope; C3 will be killed.
#
# Wall: ~44 s/scenario measured -> C3 ~2.6 h + ~0.2 h consolidation tail.
# 10:00:00 is generous; the run is resumable so a timeout is recoverable.
#
# Disk: 34 MB/scenario -> ~29 GB for all eight categories.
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

echo "=== n2o percentile sweep: ${CATEGORY} ==="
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
    python3 "${WAE_PROJECT_DIR}/N2O_percentile_exploration.py" \
        --category "${CATEGORY}" \
        --no-figures

echo "finished   : $(date -Is)"
ls -lh "${WAE_PROJECT_DIR}"/raw_output/n2opct_calibrated_"${CATEGORY}"_*_raw.npz
