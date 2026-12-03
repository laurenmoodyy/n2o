#!/usr/bin/env python
"""
postrun_tier_e_pilot.py -- MUST be run before the full Tier E job.

Runs the real solve (postrun_tier_e.run_one_category_arm, the exact same
function the full run calls -- not a mock or a simplified stand-in) on a
small subset: one category, one arm, a handful of scenarios, all 841
configs (config count is what the memory estimate scales with; scenario
count is what wall-time scales with, and both need to be seen at
close-to-real config count to be trustworthy).

Reports measured GtCO2/yr-removal-solve wall time per scenario and peak
RSS, then extrapolates to the full 1,174-scenario x ~13-arm workload and
prints the recommended --mem / --cpus-per-task / --time for
run_postrun_tier_e.sbatch. Does NOT silently reduce the config axis for
the real run -- if the extrapolation looks prohibitive, it says so with
the measured numbers and stops there; sub-sampling configs is flagged as
a decision for you to make, never applied on its own.
"""
import argparse
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

import postrun_common as pc
import postrun_tier_e as te


def _peak_rss_gb():
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0 * 1024.0
    # Linux ru_maxrss is KB -> GB needs /1024/1024; macOS is bytes -> GB needs /1024**3.
    if sys.platform == "darwin":
        return raw / (1024.0 ** 3)
    return raw / (1024.0 ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="C1")
    ap.add_argument("--arm", default="zeroN2O_nzco2")
    ap.add_argument("--n-scenarios", type=int, default=3)
    ap.add_argument("--n-configs", type=int, default=841, help="841 = full ensemble; reduce ONLY to sanity-check the code runs, never for the timing estimate you'll act on")
    args = ap.parse_args()

    pc.log(f"PILOT: {args.category}/{args.arm}, {args.n_scenarios} scenarios, {args.n_configs} configs")

    idx_path = os.path.join(pc.OUT_DIR, "scenario_index.npz")
    if not pc.npz_is_valid(idx_path):
        pc.log("scenario_index.npz not found -- run postrun_tier_abc.py first (it builds this as a side effect).")
        sys.exit(1)
    scenario_index = pd.DataFrame(dict(np.load(idx_path, allow_pickle=False)))
    meta = pd.read_csv(os.path.join(pc.OUT_DIR, "scenario_metadata.csv"))

    t0 = time.time()
    out = te.run_one_category_arm(args.category, args.arm, scenario_index, meta,
                                  max_scenarios=args.n_scenarios,
                                  max_configs=(None if args.n_configs >= 841 else args.n_configs),
                                  time_solve=True)
    wall = time.time() - t0
    peak_gb = _peak_rss_gb()

    if out is None:
        pc.log(f"PILOT FAILED: {args.category}/{args.arm} produced no results "
              f"(no scenarios reach this arm's anchor in this category, or the files are missing).")
        sys.exit(1)

    n_scen = out["n_scenarios"]
    n_cfg = out["n_configs"]
    s_per_scenario = wall / max(n_scen, 1)

    pc.log(f"PILOT RESULT: {n_scen} scenarios x {n_cfg} configs, wall={wall:.1f}s "
          f"({s_per_scenario:.2f} s/scenario at {n_cfg} configs), peak RSS={peak_gb:.2f} GB")

    # ---- extrapolate ----
    TOTAL_SCENARIOS = 1174
    N_ARMS_TIER_E = len(te.REMOVAL_ARMS) + len(te.EXCHANGE_ARMS)  # 2 + 11 = 13
    # a scenario only contributes to an arm if it reaches that arm's anchor
    # (grid_2026_* are always-defined; nzco2/nzghg arms are anchor-gated) --
    # this pilot doesn't know the true reach fractions, so it reports the
    # WORST CASE (every scenario x every arm) and notes that the real total
    # will be somewhat less.
    total_scenario_arm_pairs_worst_case = TOTAL_SCENARIOS * N_ARMS_TIER_E
    est_wall_hours_worst = total_scenario_arm_pairs_worst_case * s_per_scenario / 3600.0

    pc.log("")
    pc.log(f"EXTRAPOLATION (worst case: every scenario reaches every one of the {N_ARMS_TIER_E} "
          f"solved arms -- the real total will be lower, since only 647/1174 reach net-zero CO2 "
          f"and 337/1174 reach net-zero GHG, so the nzco2/nzghg-anchored arms have far fewer "
          f"scenario-arm pairs than this worst case assumes):")
    pc.log(f"  {total_scenario_arm_pairs_worst_case} scenario-arm pairs x {s_per_scenario:.2f} s/scenario "
          f"= {est_wall_hours_worst:.1f} hours single-threaded wall time")
    pc.log("")

    mem_gb_recommended = max(8, int(np.ceil(peak_gb * 3)))  # 3x measured single-pilot RSS as headroom
    cpus_recommended = max(1, -(-mem_gb_recommended // 32))  # ceil(GB/32), serc's MaxMemPerCPU
    time_recommended_h = max(4, int(np.ceil(est_wall_hours_worst * 1.5)))  # 1.5x headroom over the worst-case estimate

    pc.log(f"RECOMMENDED sbatch resources for run_postrun_tier_e.sbatch (from this measurement):")
    pc.log(f"  --mem={mem_gb_recommended}G")
    pc.log(f"  --cpus-per-task={cpus_recommended}   (ceil({mem_gb_recommended}/32), serc's per-CPU memory cap)")
    pc.log(f"  --time={time_recommended_h}:00:00" if time_recommended_h < 24 else
          f"  --time={time_recommended_h // 24}-{time_recommended_h % 24:02d}:00:00")
    if est_wall_hours_worst > 24 * 7:
        pc.log(f"  *** WARNING: worst-case estimate ({est_wall_hours_worst:.0f}h) EXCEEDS serc's 7-day MaxTime. ***")
        pc.log(f"      This is a report, not a silent workaround. Options if this holds after the real "
              f"reach-fraction is accounted for: (a) split Tier E into multiple sbatch submissions by "
              f"category/arm (the checkpointing already supports this -- submit disjoint --categories/--arms "
              f"subsets as separate jobs), (b) parallelise within the job (the per-scenario loop is "
              f"independent across scenarios and configs are already chunked -- multiprocessing across "
              f"scenarios would need adding, not currently implemented), or (c) deliberately sub-sample "
              f"configs -- a decision for you, not something this script will do on its own.")

    pc.results_md_append("Tier E pilot", [
        f"category={args.category} arm={args.arm} n_scenarios={n_scen} n_configs={n_cfg}",
        f"wall={wall:.1f}s ({s_per_scenario:.3f} s/scenario), peak RSS={peak_gb:.2f} GB",
        f"worst-case full-run extrapolation: {total_scenario_arm_pairs_worst_case} scenario-arm pairs, "
        f"~{est_wall_hours_worst:.1f}h single-threaded",
        f"recommended: --mem={mem_gb_recommended}G --cpus-per-task={cpus_recommended} --time~={time_recommended_h}h",
    ])


if __name__ == "__main__":
    main()
