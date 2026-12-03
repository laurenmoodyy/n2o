#!/bin/bash
#SBATCH --job-name=n2obig
#SBATCH --partition=serc
#SBATCH --array=1-8
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/n2obig_%A_%a.out
#SBATCH --error=logs/n2obig_%A_%a.err
#
# 23-arm harmonised-space N2O cluster sweep (N2O_big_cluster_run.py): one
# array task per AR6 category. Rewrite of run_n2o_percentile_sweep.sbatch
# (kept unmodified -- this is a new file, not an edit) for the harmonised
# source swap and the 10->23 arm expansion (MIGRATION_MANIFEST.md).
#
# ---------------------------------------------------------------------------
# SIZING -- filled in from the post-Fix-2/Fix-3 single-scenario smoke test
# (AIM/CGE 2.2 | EN_NPi2020_300f, C1, reaches both anchors -> all 23 arms):
#   measured peak: 11.6 GB (maximum resident set size / RSS) --
#                  63.97 GB (macOS "peak memory footprint", a different,
#                  larger accounting; RSS is the more Linux/cgroup-comparable
#                  figure). Wall time: 899.6 s for that ONE scenario,
#                  including the one-time RUN_REGRESSION_CHECK overhead
#                  (2 extra full FaIR passes on batch 0 only -- NOT
#                  per-scenario) plus the real run plus consolidation.
#
# Fix 2 (channel-wise consolidation of ALL 9 non-forcing keys, matching the
# forcing_all pattern; also stopped needlessly upcasting float32 -> float64
# on reload) removed the memory risk this file's sizing note used to flag:
# before Fix 2, the temp/emissions/concentration consolidation reload held
# every scenario x every policy x all 8 keys simultaneously, which scaled
# to ~234 GB for C3 (305 scenarios) alone. After Fix 2, consolidation peak
# is bounded to ONE (policy, key) pair's worth of data at a time --
# ~551 x n_scenarios x 841 x 4 bytes, ~566 MB even for C3's 305 scenarios --
# so it is no longer the binding cost for ANY category. FaIR's own
# per-scenario run state (the 11.6 GB/64 GB figures above) now dominates,
# and that does NOT grow with category size: BATCH_SIZE=1 means exactly one
# scenario is ever "in flight" in FaIR at a time, processed, saved, and
# `del`+gc.collect()'d before the next. That claim -- memory flat with n --
# rests only on a single-scenario (n=1) measurement plus this architectural
# argument; no multi-scenario data point existed to confirm it.
#
# 128G / --cpus-per-task=4 (serc caps 32 GB/CPU, ceil(128/32)=4) is used
# UNIFORMLY across all 8 array tasks -- roughly 11x the single-scenario
# measured RSS. Deliberately not the previously-considered 48G: 48G rests
# on the same single n=1 data point and the same architectural argument,
# with no multi-scenario measurement behind it, and memory is nearly free
# on serc (nodes carry 1-2 TB, the cap is per-CPU not per-node) against the
# cost of an OOM kill eight-plus hours into a 24h job. C1 (submitted alone,
# first -- see below) is what actually supplies the missing multi-scenario
# data point, cheaply, before the other 7 categories are committed to this
# sizing.
#
# Wall time: FaIR compute is ~90-100 s/scenario (measured); Fix 1 raised
# anchor coverage materially (see the report), so C3's 305 scenarios each
# still cost ~90-100 s of FaIR time regardless of arm count (arm count only
# changes what gets SAVED, not the FaIR run itself, per the caveat below).
# C3: ~305 x 95 s =~ 8.0 h of FaIR compute + ~10 min one-time overhead
# (module/RCMIP setup + the two extra RUN_REGRESSION_CHECK passes) =~ 8.2 h.
# 24:00:00 leaves ~3x headroom. C1/C2/C4/C5 (fewer scenarios) and C6/C7/C8
# (97/153/29 scenarios, 15 arms flat -- no anchor arms ever run) all finish
# well inside this same window; MaxTime is 7 days, so a uniform generous
# --time costs nothing.
#
# IMPORTANT CAVEAT ON ARM COUNT, found while building this rewrite: Fix 3
# (define only the arms a scenario actually needs, before f.define_scenarios())
# was implemented and confirmed working -- a no-anchor scenario now defines
# 15 FaIR scenario columns, not 23, and a both-anchor scenario defines 23.
# This reduces FaIR's OWN compute AND memory for anchor-poor categories
# (C6/C7/C8 always 15; C1-C5 a mix), on top of Fix 2's consolidation fix --
# both are already reflected in the measured figures above, since the
# smoke-test scenario reaches both anchors (the worst case, 23 arms).
#
# Fix 3's structural correctness -- that dropping a no-anchor scenario's 8
# undefined columns can't perturb the 15 that remain, since FaIR integrates
# each scenario column independently -- was verified EMPIRICALLY, not just
# argued, before this sizing was finalized: a no-anchor C7 scenario run
# twice, once under Fix 3 (15 arms) and once with all 23 force-defined (the
# pre-Fix-3 behaviour, via a temporary WAE_FORCE_ALL_ARMS=1 override), then
# diffed element-wise across the 15 common arms -- temperature, both
# concentrations, forcing_total, all 61 forcing-specie channels, and all 5
# emissions channels, full time axis, all 841 configs. Max abs diff: exactly
# 0 for every key. Confirmed, not just structurally argued.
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

# RCMIP/pooch cache location, set explicitly rather than left to pooch's
# own default: on Linux, pooch.os_cache('pooch') resolves to
# $XDG_CACHE_HOME/pooch if XDG_CACHE_HOME is set, else ~/.cache/pooch
# (confirmed against the installed pooch/platformdirs source, not
# assumed). This project pre-stages the 3 RCMIP files
# fill_from_rcmip() needs under WAE_PROJECT_DIR/pooch_cache/pooch/ --
# pointing XDG_CACHE_HOME at WAE_PROJECT_DIR/pooch_cache makes that the
# SAME directory pooch will actually look in, so nothing needs
# downloading. Not left as a default: a 2026-08-17 incident on this same
# project had a compute node's pre-existing XDG_CACHE_HOME (observed
# resolving to /tmp/pooch) silently win over an in-script setdefault(),
# and the job hung trying to download 74 MB with no outbound route.
# N2O_big_cluster_run.py now hard-overrides this itself too (not just
# setdefault) as a second layer, but setting it here, explicitly, before
# apptainer even starts, is the more direct fix and doesn't depend on
# that script-level line surviving a future edit.
export XDG_CACHE_HOME="${WAE_PROJECT_DIR}/pooch_cache"

mkdir -p "${WAE_PROJECT_DIR}/logs" "${WAE_PROJECT_DIR}/raw_output"

CATEGORIES=(C1 C2 C3 C4 C5 C6 C7 C8)
CATEGORY="${CATEGORIES[$((SLURM_ARRAY_TASK_ID - 1))]}"

echo "=== n2o BIG (harmonised, 23-arm) cluster sweep: ${CATEGORY} ==="
echo "host       : $(hostname)"
echo "started    : $(date -Is)"
echo "project dir: ${WAE_PROJECT_DIR}"
echo "sif        : ${SIF}"
echo "mem alloc  : ${SLURM_MEM_PER_NODE:-unset} MB"
echo "cpus       : ${SLURM_CPUS_PER_TASK:-unset}"

apptainer exec \
    --bind "${WAE_PROJECT_DIR}:${WAE_PROJECT_DIR}" \
    --env WAE_PROJECT_DIR="${WAE_PROJECT_DIR}" \
    --env OMP_NUM_THREADS=1 \
    --env OPENBLAS_NUM_THREADS=1 \
    --env MKL_NUM_THREADS=1 \
    --env XDG_CACHE_HOME="${XDG_CACHE_HOME}" \
    "${SIF}" \
    python3 "${WAE_PROJECT_DIR}/N2O_big_cluster_run.py" \
        --category "${CATEGORY}" \
        --no-figures

echo "finished   : $(date -Is)"
# Fix 2 output layout: per-(policy, key) files under _channels/, per-
# (policy, forcing specie) files under _forcing_channels/ -- not one
# combined file per policy (see N2O_big_cluster_run.py's Fix 2 comments).
echo "-- _channels/ (temp + 8 emissions/concentration/forcing_total keys) --"
ls "${WAE_PROJECT_DIR}"/raw_output/_channels/n2opct_harm_calibrated_"${CATEGORY}"_*_raw.npz | wc -l
echo "-- _forcing_channels/ (61 forcing species x arms actually run) --"
ls "${WAE_PROJECT_DIR}"/raw_output/_forcing_channels/n2opct_harm_calibrated_"${CATEGORY}"_*_raw.npz | wc -l
echo "-- summary CSVs --"
ls -lh "${WAE_PROJECT_DIR}"/n2opct_harm_calibrated_"${CATEGORY}"_*.csv
