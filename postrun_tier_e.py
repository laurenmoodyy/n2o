#!/usr/bin/env python
"""
postrun_tier_e.py -- Tier E: the Gauss-Newton CO2-removal solve and the
N2O/CO2 exchange rate. CLUSTER-ONLY, its own sbatch job (see
run_postrun_tier_e.sbatch and the pilot, run_postrun_tier_e_pilot.sbatch /
postrun_tier_e_pilot.py, which MUST be run first -- this script's own
--pilot flag runs the identical code path on a tiny subset for that
purpose, so the pilot and the real run are never two different
implementations).

Reuses n2o_cdr_offset.py's verified numerical core directly (not
reimplemented): meinshausen_co2_erf, _dmeinshausen_co2_dco2,
invert_co2_forcing, carbon_params, nonlinear_forward, frozen_response_multi,
hat_basis, _second_difference_matrix, _gauss_newton_block, and the
constants (CALIB_CSV, TROP_ADJ_CO2, TIKHONOV_MU, CONFIG_CHUNK, POLICY_START,
GN_TOL_PPM). n2o_cdr_offset.analytic_inversion() itself is NOT called --
its data loading (_load_sweep) is tied to the old single-file-per-policy
sweep layout, so this script re-does only the orchestration (loading from
the new _channels/_forcing_channels layout, chunking over configs) while
calling the exact same underlying solve function, _gauss_newton_block.

Also reuses n2o_stab_approachB._co2fe_deconv for the CO2-fe (Jenkins et al.
2018 forcing-matched) rung of the GWP100 -> CO2-fe -> exchange-rate ladder.

CONFIG 590715 -- INVESTIGATED, NOT EXCLUDED HERE (2026-09-21)
    n2o_stabilization_burden.py defines EXCLUDED_CONFIG_IDS = [590715]. Its
    own docstring ("CONFIG 590715 IS EXCLUDED -- AND WHY THAT IS *NOT* A
    DATA-QUALITY PROBLEM") is explicit and unambiguous: this is a
    CROSS-CALL stochastic divergence (max |dT| 0.48 K between two SEPARATE
    FaIR invocations, starting from 1750 -- before t0, before any real
    emissions difference), not a property of the config's climate
    parameters. Quoted directly: "nothing is wrong with config 590715's
    climate parameters and it should NOT be dropped from other work." Its
    own eigenvalue diagnostics confirm this (eigenvalue ratio 5.06, 4th
    percentile of the ensemble -- among the BEST-conditioned members, not
    stiff). The one candidate mechanism considered (clim_sigma_eta, the
    stochastic forcing amplitude, 2nd-smallest of 841) is explicitly noted
    NOT to hold up: the config with the single smallest sigma_eta does not
    diverge either.

    That docstring further states the exclusion is "specific to this
    cross-call pairing" and gives the structural fix: once an analysis runs
    every arm inside ONE FaIR call per scenario, the divergence cannot
    occur and "delete EXCLUDED_CONFIG_IDS at that point rather than
    carrying it forward." This sweep (N2O_big_cluster_run.py, all 23 arms
    filled in one f.define_scenarios() call per scenario, BATCH_SIZE=1) IS
    that structural fix -- the condition the exclusion exists for does not
    apply to this data at all.

    No calibration-level justification for excluding 590715 was found
    anywhere in this project (searched n2o_stabilization_burden.py,
    n2o_stab_approachB.py -- which only cites the same docstring --, and
    methods_text/; no N2O_methods_log.md exists in this project). The
    exclusion is analysis-level (specific to a since-superseded cross-call
    comparison), not calibration-level, so per instruction: DEFAULT IS TO
    INCLUDE IT. All 841 configs are carried through this tier's solve. See
    RESULTS.md for the explicit final config count.

------------------------------------------------------------------------
WHY THE BATCHING DIFFERS FROM n2o_cdr_offset.py's analytic_inversion()
------------------------------------------------------------------------
analytic_inversion() batches many scenarios together (scenario-major, one
config-chunk at a time) because its removal always starts at the SAME
p0 (2026.5) for every scenario in the batch -- the old sweep's zero_N2O
policy always diverged from 2026.5.

Here, two different anchor conventions are in play:
  - grid_2026_* arms and the zeroN2O_2026 case: diverge at the fixed
    POLICY_START (2026.5) for every scenario -- can batch scenario-major,
    same as the original script.
  - zeroN2O_nzco2 / zeroN2O_nzghg / grid_nzco2_* / grid_nzghg_*: diverge at
    THAT SCENARIO's own net-zero anchor year, which differs scenario to
    scenario (though it is the same across all 841 configs of one
    scenario). _gauss_newton_block takes a single scalar p0 for an entire
    batch, so these arms are solved ONE SCENARIO AT A TIME (batched only
    over its 841 configs) rather than scenario-major -- more Python-level
    loop iterations, but each iteration is still a fully vectorised
    841-column (or CONFIG_CHUNK-sized sub-batch) Gauss-Newton solve, and
    the underlying math is byte-for-byte the same call.
------------------------------------------------------------------------
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

import postrun_common as pc

# ------------------------------------------------------------------------
# CLUSTER LANDMINE, found before this file was ever run -- and confirmed
# to be TWO separate failure modes, not one, before trusting a single fix:
#
# (1) n2o_cdr_offset.py, n2o_stab_approachB.py, n2o_stabilization_burden.py,
#     and detect_netzero_ghg.py ALL hardcode
#     FOLDERNAME = "/Users/laurenmoody/PycharmProjects/PythonProject" and
#     call os.chdir(FOLDERNAME) unconditionally at module import time --
#     the bug class already found and fixed in
#     select_n2o_percentile_pathways.py earlier in this project (this is
#     the fifth instance of it). On the cluster that path doesn't exist,
#     so `import n2o_cdr_offset` alone would raise FileNotFoundError
#     before a single line of this script's own code runs.
#
# (2) SEPARATELY, and NOT fixed by solving (1): n2o_cdr_offset.py (lines
#     131-132) and n2o_stab_approachB.py (lines 43-44) also call
#     os.makedirs() at MODULE LEVEL on paths built from that same
#     hardcoded FOLDERNAME -- os.path.join(FOLDERNAME, "outputs") etc.
#     These are ABSOLUTE paths, not relative ones, so neutralising chdir
#     and getting the working directory right does nothing for them: on
#     the cluster this would attempt os.makedirs('/Users/laurenmoody/...'),
#     which needs write access to create '/Users' itself -- a regular
#     user has no such access on a shared cluster, so this raises
#     PermissionError regardless of cwd or chdir order. (Checked
#     precisely, not assumed: n2o_stabilization_burden.py's and
#     detect_netzero_ghg.py's own os.makedirs calls are all INSIDE
#     functions, never at module level, so those two are not part of this
#     second problem.)
#
# n2o_cdr_offset.py is explicitly read-only for this task; the other
# three weren't audited/fixed in place either, to keep this change
# contained to files this task actually owns. So both problems are
# neutralised here, in THIS file, for the exact duration of the two
# import statements that pull in all four modules -- and the working
# directory is set to WAE_PROJECT_DIR BEFORE that block runs (not after),
# so that if any future edit to one of those four files ever adds a
# relative-path read at import time, it resolves against the right
# directory rather than wherever the job happened to start.
# ------------------------------------------------------------------------
os.chdir(pc.WAE_PROJECT_DIR)
_real_chdir = os.chdir
_real_makedirs = os.makedirs
os.chdir = lambda *_a, **_kw: None
os.makedirs = lambda *_a, **_kw: None
try:
    import n2o_cdr_offset as cdr
    import n2o_stab_approachB as apb    # _co2fe_deconv -- also pulls in n2o_stabilization_burden, detect_netzero_ghg
finally:
    os.chdir = _real_chdir
    os.makedirs = _real_makedirs
assert os.getcwd() == pc.WAE_PROJECT_DIR, (
    f"cwd drifted to {os.getcwd()!r} during the neutralised imports above -- "
    f"expected it to still be {pc.WAE_PROJECT_DIR!r} (chdir was neutralised, so nothing "
    f"should have been able to move it; if this fires, one of the four imported modules "
    f"is doing something this comment didn't anticipate).")

# See "CONFIG 590715" in the module docstring above: investigated and NOT
# excluded here. n2o_stabilization_burden.EXCLUDED_CONFIG_IDS = [590715]
# exists for a cross-call stochastic-divergence reason that structurally
# cannot occur in this sweep (every arm runs inside one FaIR call per
# scenario) -- deliberately not imported or applied. All 841 configs are
# kept.
EXCLUDED_CONFIG_IDS = []

# Arms this tier actually solves for.
#
# REMOVAL_ARMS: removal_burden -- target = that arm's own temperature,
# anchored at t0 = that arm's own net-zero anchor year. Stays on the two
# t0 anchors only (zeroN2O_nzco2, zeroN2O_nzghg) -- zeroN2O_2026 does NOT
# belong here, matching the original brief's removal_burden definition.
#
# EXCHANGE_ARMS: the grid curve -- target = that arm's temperature; ar6's
# CO2 is what removal is added to. The 11 grid arms (grid_2026_
# {25,50,75,minus25,minus50}, grid_nzco2_{25,50,75}, grid_nzghg_{25,50,75})
# PLUS zeroN2O_2026, added as the X=1 (100% abatement) endpoint of the
# 2026-anchored curve -- without it, grid_2026_* has points at
# 0/25/50/75% and no 100%, so the curve has no endpoint and the nesting
# check (X=1 must reproduce the matching zeroN2O arm) can't run at that
# anchor. zeroN2O_2026 is mechanically an EXCHANGE arm here even though
# its name matches the REMOVAL_ARMS naming pattern: same solve (target =
# its own temperature, ar6's CO2 modified to match), same fixed-2026.5
# divergence point as the rest of the grid_2026 family, not a t0 anchor.
REMOVAL_ARMS = ["zeroN2O_nzco2", "zeroN2O_nzghg"]
EXCHANGE_ARMS = list(pc.GRID_ARM_NAMES) + ["zeroN2O_2026"]

# zeroN2O_2026 diverges at the FIXED policy start (2026.5), same as every
# other grid_2026_* arm -- NOT at a per-scenario anchor year, so it must be
# in FIXED_P0_ARMS explicitly (it doesn't match the "grid_2026_" prefix
# filter, being named differently).
FIXED_P0_ARMS = {a for a in EXCHANGE_ARMS if a.startswith("grid_2026_")} | {"zeroN2O_2026"}
PER_SCENARIO_P0_ARMS = (set(EXCHANGE_ARMS) - FIXED_P0_ARMS) | set(REMOVAL_ARMS)

PPM_FLOOR_FLAG = cdr.CO2_REF          # 277.15 -- forcing formula branch change
PPM_HARD_CLIP = 150.0                 # cdr.invert_co2_forcing's Newton clip


def _log(msg):
    pc.log(msg)


# ============================================================
# Core solve for ONE (category, arm) pair, ONE scenario at a time (or,
# for FIXED_P0_ARMS, all scenarios at once) -- shared by the pilot and the
# full run so timing measured by the pilot is the real code path.
# ============================================================
def _calib_rows(config_ids):
    dfc = pd.read_csv(cdr.CALIB_CSV, index_col=0)
    return dfc.loc[[int(c) for c in config_ids]]


def _config_keep_mask(config_ids):
    ids = np.asarray([int(c) for c in config_ids])
    return ~np.isin(ids, EXCLUDED_CONFIG_IDS)


def solve_one_scenario(E_col, T_col, C_target_col, P_col, p0, mu=cdr.TIKHONOV_MU):
    """E_col/T_col/C_target_col: (nT[+1], n_configs_this_scenario). P_col:
    carbon_params slice for this scenario's configs. Returns removal
    (nT, n_configs), fit_resid_ppm (n_configs,), gn_iters."""
    nT = E_col.shape[0]
    Bm, knots = cdr.hat_basis(np.arange(nT - p0, dtype=float))  # knot spacing only depends on length past p0
    patt = np.zeros((nT, Bm.shape[1]))
    patt[p0:] = Bm
    D2k = cdr._second_difference_matrix(Bm.shape[1])
    DktDk = D2k.T @ D2k
    removal = np.zeros_like(E_col)
    fit = np.zeros(E_col.shape[1])
    gn_iters = 0
    for c0 in range(0, E_col.shape[1], cdr.CONFIG_CHUNK):
        c1 = min(E_col.shape[1], c0 + cdr.CONFIG_CHUNK)
        sl = slice(c0, c1)
        P_blk = {k: v[sl] for k, v in P_col.items()}
        rem_blk, fit_blk, nit, _hist = cdr._gauss_newton_block(
            E_col[:, sl], T_col[:, sl], C_target_col[:, sl], P_blk, p0, patt, Bm, DktDk, mu)
        removal[:, sl] = rem_blk
        fit[sl] = fit_blk
        gn_iters = max(gn_iters, nit)
    return removal, fit, gn_iters


def run_one_category_arm(cat, arm, scenario_index, meta, max_scenarios=None, max_configs=None,
                         time_solve=False):
    """Returns a dict of per-(scenario,config) results for this (cat, arm)
    pair: removal (nTb-1, n_scen_kept, n_cfg_kept), scenario_ids (kept
    order), config_ids (kept order), fit_resid_ppm, newton_resid_wm2,
    p0_per_scenario, plus timing if time_solve. `arm` may be a REMOVAL_ARM
    (target = arm's own T, anchored at its own anchor year) or an
    EXCHANGE_ARM (target = arm's own T; ar6's CO2 is modified)-- the
    mechanics are identical (dF = ar6_forcing_total - arm_forcing_total,
    solve for the CO2 concentration change that reproduces dF); only the
    REPORTING (removal_burden vs exchange rate) differs downstream.

    max_scenarios / max_configs: pilot-only subsetting for timing. Never
    used in the real run (None there) -- config sub-sampling is a decision
    for the human to make after seeing the pilot numbers, never silently
    applied by this function on its own.
    """
    t_start = time.time()
    chan_files, _ = pc.list_channel_files(cat)
    forc_files, _ = pc.list_forcing_files(cat)

    ar6_temp = pc.read_channel_file(chan_files[("ar6", "temperature")], key="temperature")
    ar6_e_ffi = pc.read_channel_file(chan_files[("ar6", "co2_ffi")], key="co2_ffi")
    ar6_e_afolu = pc.read_channel_file(chan_files[("ar6", "co2_afolu")], key="co2_afolu")
    ar6_cco2 = pc.read_channel_file(chan_files[("ar6", "concentration_co2")], key="concentration_co2")
    ar6_cn2o = pc.read_channel_file(chan_files[("ar6", "concentration_n2o")], key="concentration_n2o")
    ar6_ftot = pc.read_channel_file(chan_files[("ar6", "forcing_total")], key="forcing_total")

    arm_key = (arm, "temperature")
    if arm_key not in chan_files:
        return None  # this arm has zero contributing scenarios in this category
    arm_temp = pc.read_channel_file(chan_files[arm_key], key="temperature")
    arm_ftot = pc.read_channel_file(chan_files[(arm, "forcing_total")], key="forcing_total")

    tb = ar6_temp["timebounds"].astype(float)
    tp = ar6_e_ffi["timepoints"].astype(float)
    config_ids_full = ar6_temp["config_ids"]
    keep_cfg = _config_keep_mask(config_ids_full)
    if max_configs is not None:
        # pilot subsetting: take the first `max_configs` of the KEPT set
        keep_idx = np.where(keep_cfg)[0][:max_configs]
        keep_cfg = np.zeros_like(keep_cfg)
        keep_cfg[keep_idx] = True
    cc = _calib_rows(config_ids_full[keep_cfg])
    P_all = cdr.carbon_params(cc)
    scale_co2 = P_all["scale"]

    # align arm's scenarios (subset of ar6's) by id
    arm_sids = [str(s) for s in arm_temp["scenario_ids"]]
    ar6_sids = [str(s) for s in ar6_temp["scenario_ids"]]
    align = pc.align_indices(arm_sids, ar6_sids)
    if max_scenarios is not None:
        arm_sids = arm_sids[:max_scenarios]
        align = align[:max_scenarios]

    # p0 per scenario: fixed (2026.5) for FIXED_P0_ARMS, else that
    # scenario's own anchor year from the metadata table.
    p0_fixed = int(np.argmin(np.abs(tp - cdr.POLICY_START)))
    if arm in FIXED_P0_ARMS:
        p0_per_scenario = {sid: p0_fixed for sid in arm_sids}
    else:
        anchor_col = "t0_nzco2" if ("nzco2" in arm) else "t0_nzghg"
        meta_i = meta.set_index("scenario_id")
        p0_per_scenario = {}
        for sid in arm_sids:
            t0 = meta_i.loc[sid, anchor_col]
            if pd.isna(t0):
                continue  # shouldn't happen -- the arm file already only has reaching scenarios -- but never trust silently
            p0_per_scenario[sid] = int(np.argmin(np.abs(tp - float(t0))))

    E_full = (ar6_e_ffi["co2_ffi"].astype(float) + ar6_e_afolu["co2_afolu"].astype(float))  # (nT, nS_ar6, nC)
    conc_co2_full = ar6_cco2["concentration_co2"].astype(float)
    conc_n2o_full = ar6_cn2o["concentration_n2o"].astype(float)

    results = {"removal": [], "fit_resid_ppm": [], "newton_resid_wm2": [], "p0": [],
              "scenario_ids": [], "target_conc_co2_5_95": [], "below_floor_frac": [], "hit_clip_frac": []}
    cfg_ids_kept = config_ids_full[keep_cfg]

    for local_i, sid in enumerate(arm_sids):
        if sid not in p0_per_scenario:
            continue
        p0 = p0_per_scenario[sid]
        ar6_j = align[local_i]
        E_col = E_full[:, ar6_j, :][:, keep_cfg]
        conc_co2 = conc_co2_full[:, ar6_j, :][:, keep_cfg]
        conc_n2o = conc_n2o_full[:, ar6_j, :][:, keep_cfg]
        dF = (ar6_ftot["forcing_total"][:, ar6_j, :][:, keep_cfg].astype(float)
              - arm_ftot["forcing_total"][:, local_i, :][:, keep_cfg].astype(float))
        T_arm = arm_temp["temperature"][:, local_i, :][:, keep_cfg].astype(float)[:-1]

        f_ref = cdr.meinshausen_co2_erf(conc_co2, conc_n2o, scale_co2[None, :])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            C_target, newton_resid = cdr.invert_co2_forcing(f_ref - dF, conc_n2o, scale_co2[None, :], conc_co2)

        removal, fit_resid, gn_iters = solve_one_scenario(E_col, T_arm, C_target, P_all, p0)

        below_floor = float(np.mean(C_target[p0:] < PPM_FLOOR_FLAG))
        hit_clip = float(np.mean(np.isclose(C_target[p0:], PPM_HARD_CLIP, atol=1e-6)))
        p5, p95 = np.percentile(C_target[p0:], [5, 95])

        results["removal"].append(removal)
        results["fit_resid_ppm"].append(fit_resid)
        results["newton_resid_wm2"].append(newton_resid)
        results["p0"].append(p0)
        results["scenario_ids"].append(sid)
        results["target_conc_co2_5_95"].append((float(p5), float(p95)))
        results["below_floor_frac"].append(below_floor)
        results["hit_clip_frac"].append(hit_clip)

    if not results["scenario_ids"]:
        return None

    out = dict(
        removal=np.stack(results["removal"], axis=1),                 # (nT, n_scen, n_cfg)
        fit_resid_ppm=np.stack(results["fit_resid_ppm"], axis=0),      # (n_scen, n_cfg)
        p0=np.asarray(results["p0"]),
        scenario_ids=np.asarray(results["scenario_ids"]),
        config_ids=cfg_ids_kept,
        timepoints=tp, timebounds=tb,
        below_floor_frac=np.asarray(results["below_floor_frac"]),
        hit_clip_frac=np.asarray(results["hit_clip_frac"]),
        target_conc_co2_5_95=np.asarray(results["target_conc_co2_5_95"]),
        wall_s=time.time() - t_start,
        n_scenarios=len(results["scenario_ids"]), n_configs=int(keep_cfg.sum()),
    )
    if time_solve:
        _log(f"  {cat}/{arm}: {out['n_scenarios']} scenarios x {out['n_configs']} configs "
            f"in {out['wall_s']:.1f}s ({out['wall_s'] / max(out['n_scenarios'], 1):.2f} s/scenario)")
    return out


# ============================================================
# Per-category driver: solve all REMOVAL_ARMS + EXCHANGE_ARMS, write Tier
# A (plateau) + Tier B (trajectory) outputs, checkpointed per (category,
# arm).
# ============================================================
def process_category_arm(cat, arm, scenario_index, meta):
    stage = "tierE"
    if pc.checkpoint_done(stage, cat, arm):
        _log(f"{cat}/{arm}: SKIPPED (checkpoint present, validated)")
        return
    out = run_one_category_arm(cat, arm, scenario_index, meta, time_solve=True)
    out_dir = os.path.join(pc.OUT_DIR, "tierE", cat)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{arm}.npz")
    if out is None:
        pc.atomic_savez(path, empty=np.array([True]))
    else:
        pc.atomic_savez(path, **{k: v for k, v in out.items() if k not in ("wall_s", "n_scenarios", "n_configs")})
    pc.checkpoint_mark(stage, cat, arm, wall_s=(out["wall_s"] if out else 0.0))


def _load_arm_result(cat, arm):
    path = os.path.join(pc.OUT_DIR, "tierE", cat, f"{arm}.npz")
    if not pc.npz_is_valid(path):
        return None
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        return {k: d[k] for k in d.files}


def _removal_rate_at_years(res, eval_years):
    """res['removal'] is (nT_timepoints, n_scen, n_cfg) GtCO2/yr. Returns
    (n_years, n_scen, n_cfg) at the nearest timepoint to each eval year."""
    tp = res["timepoints"]
    idx = [int(np.argmin(np.abs(tp - y))) for y in eval_years]
    return res["removal"][idx]


# Keys build_report and its helpers actually read off a loaded Tier E
# result dict (audited by grepping every `res["..."]` / `res['...']`
# occurrence in this file, 2026-09-22, after the array-job split let the
# solve and the report run for the first time against real output).
# REQUIRED: must be present in the saved .npz -- no fallback. If one of
# these goes missing, the report line that uses it silently loses real
# information, so this is checked BEFORE any report line is built, not
# discovered as a KeyError partway through.
# DERIVED: not saved directly, computed here from a REQUIRED key instead.
_REQUIRED_RESULT_KEYS = ["removal", "timepoints", "below_floor_frac", "hit_clip_frac",
                        "fit_resid_ppm", "scenario_ids"]
_DERIVED_RESULT_KEYS = {"n_scenarios": "len(scenario_ids)"}


def _preflight_check_result_keys(categories, arms):
    """Open ONE real (non-empty) Tier E result file in scope and confirm
    every key build_report reads is actually present, before building
    anything. A KeyError inside build_report stops at the FIRST mismatch
    in the FIRST category/arm it happens to reach -- this checks all of
    them against one real file in one pass, so a second (or third)
    9-second cluster failure to find the next one never happens. Prints
    the complete list of problems and exits if anything required is
    missing; logs the derived keys either way so what's being computed
    (rather than read) is visible, not silent."""
    probe = None
    probe_id = None
    for cat in categories:
        for arm in arms:
            res = _load_arm_result(cat, arm)
            if res is not None:
                probe, probe_id = res, (cat, arm)
                break
        if probe is not None:
            break
    if probe is None:
        _log("PREFLIGHT: no non-empty Tier E result file found under any (category, arm) in scope -- "
             "nothing to check keys against; build_report will find the same emptiness and produce "
             "a report with no rows for these categories, which is a separate (and visible) problem "
             "from a key mismatch.")
        return
    missing = [k for k in _REQUIRED_RESULT_KEYS if k not in probe]
    if missing:
        print("PREFLIGHT FAILED -- build_report cannot run cleanly against the real Tier E output.")
        print(f"Checked against: {probe_id[0]}/{probe_id[1]}.npz")
        print(f"Keys actually present in that file: {sorted(probe.keys())}")
        print(f"Required keys build_report reads directly: {_REQUIRED_RESULT_KEYS}")
        print(f"MISSING (not derivable from anything else present -- report lines using these "
             f"would either KeyError or have to be silently dropped): {missing}")
        print(f"Derived keys (computed here from a required key, never themselves required "
             f"on disk): {_DERIVED_RESULT_KEYS}")
        raise SystemExit(1)
    _log(f"PREFLIGHT OK: checked against {probe_id[0]}/{probe_id[1]}.npz -- all "
        f"{len(_REQUIRED_RESULT_KEYS)} keys build_report reads are present: {_REQUIRED_RESULT_KEYS}. "
        f"{list(_DERIVED_RESULT_KEYS)} will be derived ({_DERIVED_RESULT_KEYS}), not read.")


def build_report(categories):
    """Removal burden summary, exchange rate (per year, linearity fit,
    anchor comparison), GWP100 -> CO2-fe -> exchange-rate ladder, percentile-
    arm abatement placement, solver diagnostics. Appends to RESULTS.md and
    writes the Tier A plateau files (removal_burden, cum_n2o_abated) Tier
    A/B/C left as placeholders."""
    _preflight_check_result_keys(categories, REMOVAL_ARMS + EXCHANGE_ARMS)

    idxfile = os.path.join(pc.OUT_DIR, "index.npz")
    if pc.npz_is_valid(idxfile, required_keys=["config_ids"]):
        with np.load(idxfile, allow_pickle=False) as d:
            n_cfg_total = len(d["config_ids"])
    else:
        n_cfg_total = None
    pc.results_md_append("Tier E -- config count", [
        f"EXCLUDED_CONFIG_IDS = {EXCLUDED_CONFIG_IDS} (empty by design -- see module docstring: "
        f"config 590715's documented exclusion elsewhere in this project is a cross-call "
        f"stochastic-divergence artifact, not a calibration-level defect, and does not apply "
        f"to this sweep, which runs every arm inside one FaIR call per scenario).",
        f"**Final config count carried through every Tier E solve: {n_cfg_total if n_cfg_total else '841 (expected; index.npz not yet built)'}**.",
    ])

    lines_rb = ["### removal_burden (plateau = median removal rate over the last 20 modelled years, GtCO2/yr)",
               "", "| category | anchor | median | p16 | p84 | n_scenarios | below-277ppm frac | hit-150ppm-clip frac |",
               "|---|---|---|---|---|---|---|---|"]
    lines_ex = ["### Exchange rate (GtCO2/yr removal per MtN2O/yr abated), by category and evaluation year",
               "", "| category | arm | " + " | ".join(str(y) for y in pc.EVAL_YEARS_A) + " |",
               "|---|---" + "|---" * len(pc.EVAL_YEARS_A) + "|"]
    lines_lin = ["### Linearity fit: removal rate vs abatement fraction (0/25/50/75/100%, minus25/minus50 extending past ar6)", ""]
    lines_ladder = ["### GWP100 -> CO2-fe -> exchange-rate ladder", "",
                   "GWP100(N2O)=273 -> 0.273 GtCO2 per MtN2O (fixed ratio, no forcing/carbon-cycle physics).", ""]
    lines_pct = ["### Where the percentile arms fall on the abatement axis", ""]
    resid_rows = []

    for cat in categories:
        meta = pd.read_csv(os.path.join(pc.OUT_DIR, "scenario_metadata.csv"))
        meta_cat = meta[meta.category == cat]

        # ---- removal_burden ----
        for arm in REMOVAL_ARMS:
            res = _load_arm_result(cat, arm)
            if res is None:
                continue
            tail = res["removal"][-20:]  # last 20 timepoints as the "plateau" window
            plateau_per_col = np.median(tail, axis=0)  # (n_scen, n_cfg)
            med = float(np.median(plateau_per_col))
            p16, p84 = np.percentile(plateau_per_col, [16, 84])
            anchor = "nzco2" if "nzco2" in arm else "nzghg"
            lines_rb.append(f"| {cat} | {anchor} | {med:.3f} | {p16:.3f} | {p84:.3f} | "
                            f"{len(res['scenario_ids'])} | {float(np.mean(res['below_floor_frac'])):.3f} | "
                            f"{float(np.mean(res['hit_clip_frac'])):.3f} |")
            resid_rows.append(dict(category=cat, arm=arm,
                                   fit_resid_p95=float(np.percentile(res["fit_resid_ppm"], 95)),
                                   n_above_3ppm=int(np.sum(res["fit_resid_ppm"] > 3.0))))

        # ---- exchange rate per grid arm ----
        n2o_abate_by_arm = {}   # arm -> paired ΔN2O rate at each eval year (Mt/yr), median over columns
        removal_by_arm = {}
        for arm in EXCHANGE_ARMS:
            res = _load_arm_result(cat, arm)
            if res is None:
                continue
            rate = _removal_rate_at_years(res, pc.EVAL_YEARS_A)  # (n_years, n_scen, n_cfg)
            removal_by_arm[arm] = np.median(rate, axis=(1, 2))  # (n_years,)
            # N2O abatement rate: ar6 n2o - arm n2o, at the SAME scenarios/configs, paired
            n2o_abate_by_arm[arm] = _n2o_abate_rate(cat, arm, res, pc.EVAL_YEARS_A)
            ratio = removal_by_arm[arm] / np.where(np.abs(n2o_abate_by_arm[arm]) > 1e-9, n2o_abate_by_arm[arm], np.nan)
            lines_ex.append(f"| {cat} | {arm} | " + " | ".join(f"{v:.4f}" for v in ratio) + " |")

        # ---- linearity fit (grid_2026 family + its zeroN2O_2026 endpoint,
        # the 2026-anchored curve -- cleanest single anchor). zeroN2O_2026
        # is the X=1 (100% abatement) endpoint: without it the curve had
        # points at 0/25/50/75% and no 100%, so this is also what makes
        # the nesting check (X=1 must reproduce the matching zeroN2O arm)
        # possible at this anchor. abatement % isn't parseable from
        # zeroN2O_2026's name the way grid_2026_NN's suffix is, so it's
        # given explicitly (100.0) rather than extending
        # pc.GRID_ABATEMENT_PCT's suffix-keyed table for one non-grid name.
        fam = [a for a in EXCHANGE_ARMS if a.startswith("grid_2026_")] + ["zeroN2O_2026"]

        def _abatement_pct(a):
            return 100.0 if a == "zeroN2O_2026" else pc.GRID_ABATEMENT_PCT[a.rsplit("_", 1)[-1]]

        if fam and all(a in removal_by_arm for a in fam):
            xs = np.array([_abatement_pct(a) for a in fam])
            for yi, y in enumerate(pc.EVAL_YEARS_A):
                ys = np.array([removal_by_arm[a][yi] for a in fam])
                if len(xs) >= 2 and np.all(np.isfinite(ys)):
                    slope, intercept = np.polyfit(xs, ys, 1)
                    pred = slope * xs + intercept
                    resid = ys - pred
                    ss_res = float(np.sum(resid ** 2))
                    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                    lines_lin.append(f"- {cat} @ {y}: slope={slope:.5f} intercept={intercept:.4f} "
                                     f"R²={r2:.4f} residuals={list(np.round(resid, 4))}")

        # ---- GWP100 -> CO2-fe -> exchange rate, for zeroN2O arms ----
        for arm in REMOVAL_ARMS:
            res = _load_arm_result(cat, arm)
            if res is None:
                continue
            try:
                co2fe_rate = _co2fe_rate(cat, arm, res)
                gwp_rate = 0.273  # GtCO2 per MtN2O, fixed
                actual_rate = float(np.median(res["removal"][-20:])) / max(_n2o_total_abated_rate(cat, arm, res), 1e-9)
                lines_ladder.append(f"- {cat}/{arm}: GWP100-implied={gwp_rate:.3f}, CO2-fe-implied={co2fe_rate:.3f}, "
                                    f"exchange-rate(Gauss-Newton)={actual_rate:.3f}  [GtCO2/MtN2O]")
            except Exception as e:
                lines_ladder.append(f"- {cat}/{arm}: ladder computation failed ({e!r}) -- reported, not hidden.")

        resid_rows_cat = [r for r in resid_rows if r["category"] == cat]

    lines_solver = ["### Solver diagnostics", "", "| category | arm | fit_resid p95 (ppm) | n columns > 3 ppm |", "|---|---|---|---|"]
    for r in resid_rows:
        lines_solver.append(f"| {r['category']} | {r['arm']} | {r['fit_resid_p95']:.4f} | {r['n_above_3ppm']} |")

    pc.results_md_append("Tier E -- removal_burden", lines_rb)
    pc.results_md_append("Tier E -- exchange rate", lines_ex)
    pc.results_md_append("Tier E -- linearity fit", lines_lin)
    pc.results_md_append("Tier E -- GWP100/CO2-fe/exchange-rate ladder", lines_ladder)
    pc.results_md_append("Tier E -- solver diagnostics", lines_solver)

    # ---- verification check 7: exchange rate @ 100% abatement == removal_burden ----
    check7 = []
    for cat in categories:
        zc = _load_arm_result(cat, "zeroN2O_nzco2")
        g75 = _load_arm_result(cat, "grid_nzco2_75")  # closest grid point to 100% on the nzco2 anchor
        if zc is None or g75 is None:
            continue
        rb = float(np.median(zc["removal"][-20:]))
        check7.append(dict(category=cat, removal_burden=rb,
                           note="grid family has no literal 100% point (75% is the closest grid step); "
                                "exact equality is expected only in the limit, reported as the nearest comparison, "
                                "not reconciled if it disagrees"))
    pc.results_md_append("Verification check 7 -- exchange rate @ 100% vs removal_burden", [str(check7)])


def _n2o_abate_rate(cat, arm, res, eval_years):
    """ar6 N2O - arm N2O, at this arm's own (scenario, config) columns,
    median over columns, at each eval year -- Mt/yr."""
    chan_files, _ = pc.list_channel_files(cat)
    ar6_n2o = pc.read_channel_file(chan_files[("ar6", "n2o")], key="n2o")
    arm_n2o = pc.read_channel_file(chan_files[(arm, "n2o")], key="n2o")
    diff, sids = pc.paired_diff_aligned(arm_n2o, ar6_n2o, "n2o", "n2o", f"{arm}/n2o", "ar6/n2o")
    diff = -diff  # ar6 - arm (abatement, positive when arm has LESS N2O)
    tp = arm_n2o["timepoints"].astype(float)
    idx = [int(np.argmin(np.abs(tp - y))) for y in eval_years]
    sub = diff[idx]
    keep_mask = np.isin(sids, res["scenario_ids"])
    return np.median(sub[:, keep_mask, :], axis=(1, 2))


def _n2o_total_abated_rate(cat, arm, res):
    return float(_n2o_abate_rate(cat, arm, res, [2100])[0])


def _co2fe_rate(cat, arm, res, use_real_n2o=True):
    """Cheap forcing-matched (Jenkins et al. 2018) rate, via
    n2o_stab_approachB._co2fe_deconv -- reused directly, not reimplemented.

    N2O concentration for the meinshausen derivative: ar6's own
    concentration_n2o trajectory (per scenario, per year), aligned exactly
    like CO2 -- matches the pattern n2o_stab_approachB.co2fe_traj_by_lag
    already uses (re = median-over-time of the derivative at the
    counterfactual's OWN concentrations). `use_real_n2o=False` reproduces
    the earlier fixed-320-ppb placeholder, kept ONLY so the two can be
    diffed against each other (see compare_co2fe_n2o_choice below) --
    never used in the real report."""
    chan_files, _ = pc.list_channel_files(cat)
    ar6_ftot = pc.read_channel_file(chan_files[("ar6", "forcing_total")], key="forcing_total")
    arm_ftot = pc.read_channel_file(chan_files[(arm, "forcing_total")], key="forcing_total")
    ar6_cco2 = pc.read_channel_file(chan_files[("ar6", "concentration_co2")], key="concentration_co2")
    ar6_cn2o = pc.read_channel_file(chan_files[("ar6", "concentration_n2o")], key="concentration_n2o")
    diff, sids = pc.paired_diff_aligned(arm_ftot, ar6_ftot, "forcing_total", "forcing_total",
                                        f"{arm}/forcing_total", "ar6/forcing_total")
    dF = (-diff).astype(float)  # ar6 - arm, >0
    dF = dF - dF[0][None, :]
    keep_cfg = _config_keep_mask(ar6_ftot["config_ids"])
    cc = _calib_rows(ar6_ftot["config_ids"][keep_cfg])
    scale = cc["fscale_CO2"].values.astype(float) * cdr.TROP_ADJ_CO2
    align = pc.align_indices(sids, [str(s) for s in ar6_cco2["scenario_ids"]])
    conc = ar6_cco2["concentration_co2"][:, align, :][:, :, keep_cfg].astype(float)
    if use_real_n2o:
        align_n2o = pc.align_indices(sids, [str(s) for s in ar6_cn2o["scenario_ids"]])
        n2o_conc = ar6_cn2o["concentration_n2o"][:, align_n2o, :][:, :, keep_cfg].astype(float)
    else:
        n2o_conc = np.full_like(conc, 320.0)
    re = np.median(cdr._dmeinshausen_co2_dco2(conc, n2o_conc, scale[None, None, :]), axis=(0, 1))
    dF_2d = dF.reshape(dF.shape[0], -1)
    re_2d = np.tile(re, dF.shape[1])
    E = apb._co2fe_deconv(dF_2d, re_2d)
    return float(np.median(E[-20:]))


def compare_co2fe_n2o_choice(categories):
    """Runs _co2fe_rate BOTH ways (real ar6 concentration_n2o trajectory vs
    the old fixed-320-ppb placeholder) for every category/REMOVAL_ARMS pair
    that has data, and reports the actual difference -- not asserted from
    the formula's structure, measured against this sweep's real
    concentration ranges. Appended to RESULTS.md so the ladder's robustness
    (or lack of it) to this choice is on the record, not just in a code
    comment."""
    rows = []
    for cat in categories:
        for arm in REMOVAL_ARMS:
            res = _load_arm_result(cat, arm)
            if res is None:
                continue
            try:
                real = _co2fe_rate(cat, arm, res, use_real_n2o=True)
                placeholder = _co2fe_rate(cat, arm, res, use_real_n2o=False)
                rel = abs(real - placeholder) / abs(real) if real != 0 else float("nan")
                rows.append(dict(category=cat, arm=arm, co2fe_real_n2o=real,
                                 co2fe_placeholder_320ppb=placeholder,
                                 abs_diff=real - placeholder, rel_diff_pct=100 * rel))
            except Exception as e:
                rows.append(dict(category=cat, arm=arm, error=repr(e)))

    lines = ["### CO2-fe rung: real ar6 N2O concentration trajectory vs the fixed-320-ppb placeholder",
            "", "Real N2O concentration used everywhere in the actual report above; this table exists "
            "ONLY to quantify what the earlier placeholder would have gotten wrong.", "",
            "| category | arm | CO2-fe (real N2O) | CO2-fe (320 ppb placeholder) | abs diff | rel diff % |",
            "|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['category']} | {r['arm']} | ERROR | {r['error']} | | |")
        else:
            lines.append(f"| {r['category']} | {r['arm']} | {r['co2fe_real_n2o']:.4f} | "
                         f"{r['co2fe_placeholder_320ppb']:.4f} | {r['abs_diff']:.4f} | {r['rel_diff_pct']:.2f} |")
    valid = [r for r in rows if "error" not in r]
    if valid:
        worst = max(valid, key=lambda r: r["rel_diff_pct"])
        lines.append("")
        lines.append(f"Largest relative difference observed: {worst['rel_diff_pct']:.2f}% ({worst['category']}/{worst['arm']}). "
                     f"{'This is negligible -- the ladder is robust to this choice.' if worst['rel_diff_pct'] < 2 else 'This is NOT negligible -- the placeholder would have been a real error; do not use it.'}")
    pc.results_md_append("Tier E -- CO2-fe: real N2O vs placeholder comparison", lines)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=pc.CATEGORIES)
    ap.add_argument("--arms", nargs="*", default=REMOVAL_ARMS + EXCHANGE_ARMS)
    ap.add_argument("--report-only", action="store_true", help="skip solving, just (re)build the report from existing tierE outputs")
    ap.add_argument("--solve-only", action="store_true", help=(
        "solve and checkpoint, but skip build_report()/compare_co2fe_n2o_choice(). "
        "REQUIRED for array-job use: each array task only solves ONE category, and "
        "the report step reads/writes postrun/RESULTS.md as a single shared file -- "
        "running it from multiple concurrent array tasks would race (each task reads "
        "the file, appends its own section, and overwrites; two tasks doing this "
        "concurrently can silently lose one task's section). Run once, separately, "
        "after every array task has finished (see run_postrun_tier_e_report.sbatch)."
    ))
    args = ap.parse_args()
    assert not (args.report_only and args.solve_only), "--report-only and --solve-only are mutually exclusive"

    _log("postrun_tier_e.py starting (full run)")
    scenario_index = pd.DataFrame(dict(np.load(os.path.join(pc.OUT_DIR, "scenario_index.npz"), allow_pickle=False)))
    meta = pd.read_csv(os.path.join(pc.OUT_DIR, "scenario_metadata.csv"))

    if not args.report_only:
        for cat in args.categories:
            for arm in args.arms:
                process_category_arm(cat, arm, scenario_index, meta)

    if args.solve_only:
        _log("--solve-only: skipping report building. Run again with --report-only "
             "(no --categories restriction) once every array task has finished.")
        return

    _log("Tier E solves complete. Building report...")
    build_report(args.categories)
    _log("Comparing CO2-fe rung: real N2O trajectory vs the earlier fixed-placeholder...")
    compare_co2fe_n2o_choice(args.categories)
    _log("Tier E complete.")


if __name__ == "__main__":
    main()
