"""
n2o_stab_approachB.py -- exploratory driver: run n2o_stabilization_burden's
Approach B (removal burden -- the N2O-attributable slice of the removal each scenario
ALREADY deploys) across all eight AR6 categories at 2100, and lay out the
five panels the analysis needs before a narrative is settled.

Rough panels, numbers printed alongside. NOT a finished figure.

Scope / caveats carried straight through from n2o_stabilization_burden.py:
  * 2100 ONLY. The sweep ran NEGATIVE_CO2_POST2100='clip_all', so post-2100
    would measure "the scenario's own removal switched off at 2100", not N2O
    accumulating. t0 sits ~2073-2093, so the post-net-zero window is only
    ~10-30 yr against N2O's ~110-yr lifetime -- magnitudes here are a floor.
  * config 590715 excluded (cross-call stochastic divergence, not a data
    problem -- see that file's docstring).
  * 9 POLES/EMF30 N2O-artifact scenarios already excluded upstream (t0 CSV).
  * Q1/Q2 (flat-target stabilization burden = "Approach A") are NOT trusted
    yet (GN not converged, negative medians) and are not reported here.
  * The counterfactual arm is netzero_zeroN2O: N2O = the scenario's own
    trajectory until its net-zero-GHG year t0, then exactly 0. So every
    "N2O contribution" here is the POST-t0 residual-N2O contribution, not
    total N2O. Non-net-zero scenarios (t0 = 2099.5 fallback) therefore have
    a near-zero contribution by construction -- that is correct, not a bug.
"""
import os
import sys
import time
import pickle

import numpy as np
import pandas as pd

import n2o_stabilization_burden as sb
import n2o_cdr_offset as cdr              # CO2 IRF constants (CO2_PF, CO2_TAU, CPE_CO2)
import detect_netzero_ghg as dz          # GWP table + ghg_co2e

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
RAW = os.path.join(FOLDERNAME, "raw_output")
OUT = os.path.join(FOLDERNAME, "outputs")
FIGDIR = os.path.join(FOLDERNAME, "figures_n2o")
CACHE = os.path.join(OUT, "_approachB_cache")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(FIGDIR, exist_ok=True)

CATS = [f"C{i}" for i in range(1, 9)]
YEAR = 2100
GWP_N2O = dz.GWP["GWP100"]["N2O"]        # 273
GWP_CH4 = dz.GWP["GWP100"]["CH4"]        # 28.4

try:
    import figure_style as fs
    CATCOL = fs.AR6_CATEGORY_COLOR
except Exception:
    CATCOL = {c: f"C{i}" for i, c in enumerate(CATS)}


# ======================================================================
# PART A -- fast, npz only: counts, dT(2100), residual share, t0, N2O(t0)
# ======================================================================
def part_a():
    t0df = pd.read_csv(sb.T0_CSV).set_index("scenario")
    per_scen = []           # one row per scenario
    per_cat = []            # one row per category
    for cat in CATS:
        ar = np.load(os.path.join(RAW, f"n2opct_calibrated_{cat}_ar6_raw.npz"), allow_pickle=True)
        cf = np.load(os.path.join(RAW, f"n2onz_calibrated_{cat}_netzero_zeroN2O_raw.npz"),
                     allow_pickle=True)
        tb = ar["timebounds"].astype(float)
        tp = ar["timepoints"].astype(float)
        i2100_tb = int(np.argmin(np.abs(tb - (YEAR + 0.5))))
        i2100_tp = int(np.argmin(np.abs(tp - (YEAR + 0.5))))
        i2026 = int(np.argmin(np.abs(tp - 2026.5)))

        keep, ids = sb.config_mask(ar["config_ids"])
        ar_names = [str(s) for s in ar["scenario_ids"]]
        cf_names = [str(s) for s in cf["scenario_ids"]]
        pos = {s: i for i, s in enumerate(ar_names)}
        assert set(cf_names) <= set(ar_names)

        # config-invariant emissions -> (n_scen,) at 2100 and at t0
        e2100 = {k: ar[k][i2100_tp, :, 0].astype(float)
                 for k in ("co2_ffi", "co2_afolu", "ch4", "n2o")}
        co2_2100 = e2100["co2_ffi"] + e2100["co2_afolu"]
        ch4_co2e = e2100["ch4"] * GWP_CH4 / 1000.0
        n2o_co2e = e2100["n2o"] * GWP_N2O / 1000.0
        # "remaining GHG flow at 2100" = gross POSITIVE CO2e still being emitted
        # (net-negative CO2 removed rather than netted, so the ratio can't flip
        # sign). N2O's share of that.
        gross_pos = np.clip(co2_2100, 0, None) + np.clip(ch4_co2e, 0, None) + np.clip(n2o_co2e, 0, None)
        net_tot = co2_2100 + ch4_co2e + n2o_co2e
        with np.errstate(divide="ignore", invalid="ignore"):
            share_gross = np.where(gross_pos > 1e-9, 100.0 * n2o_co2e / gross_pos, np.nan)
            share_net = np.where(np.abs(net_tot) > 1e-9, 100.0 * n2o_co2e / net_tot, np.nan)

        # paired dT(2100) = T(ar6) - T(netzero_zeroN2O), per (scenario, config)
        Tar_2100 = ar["temperature"][i2100_tb, :, :][:, keep].astype(float)   # (n_ar, ncfg)
        Tcf_2100 = cf["temperature"][i2100_tb, :, :][:, keep].astype(float)   # (n_cf, ncfg)

        dT_by_scen = {}
        for k, nm in enumerate(cf_names):
            j = pos[nm]
            dT_by_scen[nm] = Tar_2100[j] - Tcf_2100[k]        # (ncfg,) paired

        # N2O emission at each scenario's own t0 (ar6 arm, config-invariant)
        for nm in cf_names:
            j = pos[nm]
            t0 = float(t0df.loc[nm, "t0_sustained"])
            reached = bool(t0df.loc[nm, "reached_netzero"])
            it0 = int(np.argmin(np.abs(tp - t0)))
            n2o_t0 = float(ar["n2o"][it0, j, 0])
            n2o_2026 = float(ar["n2o"][i2026, j, 0])
            si = cf_names.index(nm)
            per_scen.append(dict(
                category=cat, scenario=nm, t0=t0, reached_netzero=reached,
                n2o_t0_Mt=n2o_t0, n2o_frac_2026=n2o_t0 / n2o_2026,
                n2o_co2e_2100_Gt=float(n2o_co2e[j]),
                dT2100_med=float(np.median(dT_by_scen[nm])),
                dT2100_16=float(np.percentile(dT_by_scen[nm], 16)),
                dT2100_84=float(np.percentile(dT_by_scen[nm], 84)),
                share_gross_2100=float(share_gross[j]),
                _dT_cols=dT_by_scen[nm],
            ))

        # category rollups
        idx = [pos[nm] for nm in cf_names]
        dT_all = np.concatenate([dT_by_scen[nm] for nm in cf_names])
        rr = np.array([bool(t0df.loc[nm, "reached_netzero"]) for nm in cf_names])
        dT_nz = np.concatenate([dT_by_scen[nm] for nm, r in zip(cf_names, rr) if r]) if rr.any() else np.array([])
        dT_non = np.concatenate([dT_by_scen[nm] for nm, r in zip(cf_names, rr) if not r]) if (~rr).any() else np.array([])
        per_cat.append(dict(
            category=cat, n_scen=len(cf_names), n_cfg=int(keep.sum()),
            n_reached=int(rr.sum()), n_notreached=int((~rr).sum()),
            dT_all_med=np.median(dT_all), dT_all_16=np.percentile(dT_all, 16), dT_all_84=np.percentile(dT_all, 84),
            dT_nz_med=(np.median(dT_nz) if dT_nz.size else np.nan),
            dT_nz_16=(np.percentile(dT_nz, 16) if dT_nz.size else np.nan),
            dT_nz_84=(np.percentile(dT_nz, 84) if dT_nz.size else np.nan),
            dT_non_med=(np.median(dT_non) if dT_non.size else np.nan),
            share_gross_med=np.nanmedian(share_gross[idx]),
            share_gross_16=np.nanpercentile(share_gross[idx], 16),
            share_gross_84=np.nanpercentile(share_gross[idx], 84),
            share_net_med=np.nanmedian(share_net[idx]),
            n2o_co2e_2100_med=np.median(n2o_co2e[idx]),
        ))
    return pd.DataFrame(per_scen), pd.DataFrame(per_cat)


# ======================================================================
# CO2-FORCING-EQUIVALENT cross-check  (Jenkins et al. 2018 GRL, building on
# Allen & Millar).  CO2-fe = the CO2 emission rate whose CO2-only forcing,
# via the CO2 impulse response, reproduces a given forcing pathway.  Here
# the pathway is N2O's post-t0 total-forcing contribution dF = F_ar - F_cf.
#
# Analytic deconvolution -- NO iterative fit, NO knot basis, NO smoothness
# prior, so none of the artifacts the GN solve can have:
#   * CO2 airborne IRF  = FaIR's own Joos-2013 partitions/timescales
#     (cdr.CO2_PF / cdr.CO2_TAU) with alpha fixed at 1 (the published linear
#     IRF -- GN instead lets alpha evolve with the iirf feedback).
#   * radiative efficiency re = dF_CO2/dCO2 (Meinshausen), LINEARISED and
#     frozen at the median counterfactual CO2 concentration over t0..2100
#     for that column (GN inverts the full nonlinear Meinshausen ERF).
# A few-% removal burden-vs-CO2fe gap is the expected price of those two linearisations;
# a large gap means the GN solve is doing something wrong.
# ======================================================================
def _co2fe_deconv(dF, re, cpe=cdr.CPE_CO2):
    """dF (nt, ncol) W/m2 forcing to attribute (dF[0]=0 at t0); re (ncol,)
    linearised W/m2 per ppm. Returns E (nt, ncol) GtCO2/yr."""
    pf, tau = cdr.CO2_PF, cdr.CO2_TAU
    d = np.exp(-1.0 / tau)                      # yearly decay per box (d[0]~1)
    gain = pf * tau * (1.0 - d)                 # airborne added per unit E, this yr
    denom = float(gain.sum())
    nt, ncol = dF.shape
    d_airborne = (dF / re[None, :]) / cpe       # (nt,ncol) GtCO2 extra airborne wanted
    box = np.zeros((4, ncol))
    E = np.zeros((nt, ncol))
    for i in range(1, nt):
        carry = (box * d[:, None]).sum(axis=0)
        E[i] = (d_airborne[i] - carry) / denom
        box = gain[:, None] * E[i][None, :] + box * d[:, None]
    return E


def co2fe_category(cat, truncate_at=YEAR):
    """CO2-fe(2100) for each reached-net-zero scenario, per (scenario, config)
    column, paired the same way removal burden is."""
    ar, cf = sb.load_pair(cat)
    tb = ar["timebounds"].astype(float)
    keep, ids = sb.config_mask(ar["config_ids"])
    t0df = pd.read_csv(sb.T0_CSV).set_index("scenario")
    scale = pd.read_csv(cdr.CALIB_CSV, index_col=0).loc[
        [int(c) for c in ids[keep]]]["fscale_CO2"].values.astype(float) * cdr.TROP_ADJ_CO2
    cf_names = [str(s) for s in cf["scenario_ids"]]
    pos = {str(s): i for i, s in enumerate(ar["scenario_ids"])}
    i2100 = int(np.argmin(np.abs(tb - (truncate_at + 0.5))))

    rows, pooled = [], []
    for k, nm in enumerate(cf_names):
        if not bool(t0df.loc[nm, "reached_netzero"]):
            continue
        j = pos[nm]
        t0 = float(t0df.loc[nm, "t0_sustained"])
        i0 = int(np.argmin(np.abs(tb - t0)))
        w = slice(i0, i2100 + 1)
        F_ar = ar["forcing_total"][w, j, :][:, keep].astype(float)
        F_cf = cf["forcing_total"][w, k, :][:, keep].astype(float)
        C_cf = cf["concentration_CO2"][w, k, :][:, keep].astype(float)
        N_cf = cf["concentration_N2O"][w, k, :][:, keep].astype(float)
        dF = F_ar - F_cf                                    # >0, dF[0]~0
        dF = dF - dF[0][None, :]                            # pin exactly 0 at t0
        re = np.median(cdr._dmeinshausen_co2_dco2(C_cf, N_cf, scale[None, :]), axis=0)
        E = _co2fe_deconv(dF, re)                           # (nt, ncol)
        e2100 = E[-1]                                       # rate at 2100
        pooled.append(e2100)
        rows.append(dict(category=cat, scenario=nm, t0=t0,
                         co2fe_med=float(np.median(e2100)),
                         co2fe_16=float(np.percentile(e2100, 16)),
                         co2fe_84=float(np.percentile(e2100, 84))))
    return pd.DataFrame(rows), (np.concatenate(pooled) if pooled else np.array([]))


TRAJ_DIR = os.path.join(OUT, "_approachB_traj")


def extract_trajectories(cats=("C1", "C2", "C3", "C4", "C5"), force=False):
    """Re-run the IDENTICAL removal burden solve (no method change) and persist the per-
    scenario removal TRAJECTORY -- solve_category already builds the full
    (timepoints, config) removal path as r['removal_burden_full'], part_b just
    discarded everything but the 2100 slice. Stores config median/16/84 per
    reached-net-zero scenario (small) -> outputs/_approachB_traj/{cat}.pkl,
    for n2o_stab_timeseries.figure_b(). Leaves the main _approachB_cache
    pkls untouched."""
    os.makedirs(TRAJ_DIR, exist_ok=True)
    for cat in cats:
        tpath = os.path.join(TRAJ_DIR, f"{cat}.pkl")
        if os.path.exists(tpath) and not force:
            print(f"[{cat}] trajectory cache exists")
            continue
        ar = np.load(os.path.join(RAW, f"n2opct_calibrated_{cat}_ar6_raw.npz"), allow_pickle=True)
        tp = ar["timepoints"].astype(float)
        t = time.time()
        print(f"[{cat}] re-solving for removal burden trajectories ...", flush=True)
        rows, B, _ = sb.solve_category(cat, verbose=True, do_q1q2=False, only_reached=True)
        scen = []
        for r in rows:
            if r["year"] != YEAR or not r["reached_netzero"]:
                continue
            traj = np.abs(r["removal_burden_full"])                 # (nt, B) GtCO2/yr
            scen.append(dict(name=r["scenario"], t0=float(r["t0"]),
                             traj_med=np.median(traj, axis=1).astype(np.float32),
                             traj_16=np.percentile(traj, 16, axis=1).astype(np.float32),
                             traj_84=np.percentile(traj, 84, axis=1).astype(np.float32)))
        with open(tpath, "wb") as fh:
            pickle.dump(dict(tp=tp.astype(np.float32), scenarios=scen), fh)
        print(f"[{cat}] {len(scen)} trajectories -> {tpath}  ({time.time()-t:.0f}s)", flush=True)


# ======================================================================
# PART B -- slow: removal burden solve per category (Gauss-Newton carbon cycle)
# ======================================================================
def part_b(cats=CATS, force=False):
    summ_all, bind_all, removal_burden_scen_all, co2fe_all = [], [], [], []
    for cat in cats:
        cpath = os.path.join(CACHE, f"{cat}.pkl")
        if os.path.exists(cpath) and not force:
            with open(cpath, "rb") as fh:
                blob = pickle.load(fh)
            print(f"[{cat}] loaded cache")
        else:
            t = time.time()
            print(f"[{cat}] solving removal burden for REACHED-net-zero scenarios only "
                  f"(Q1/Q2 skipped; non-net-zero removal burden not solved -- 200-yr window "
                  f"artifact, see solve_category docstring) ...", flush=True)
            rows, B, bdiag = sb.solve_category(cat, verbose=True, do_q1q2=False,
                                               only_reached=True)
            summ = sb.summarise(rows, B)
            # per-scenario removal burden (median over configs) + t0 + reached, for panels 2/5
            removal_burden_scen = pd.DataFrame([dict(
                category=cat, scenario=r["scenario"], t0=r["t0"],
                reached_netzero=r["reached_netzero"],
                removal_burden_solved=bool(r["reached_netzero"]),
                removal_burden_med=float(np.median(r["removal_burden_abs"])),
                removal_burden_16=float(np.percentile(r["removal_burden_abs"], 16)),
                removal_burden_84=float(np.percentile(r["removal_burden_abs"], 84)),
                fit_removal_burden_max=float(np.max(r["fit_ppm_removal_burden"])),
                fit_removal_burden_med=float(np.median(r["fit_ppm_removal_burden"])),
                nbelow_removal_burden=int(r.get("n_below_ref_removal_burden", 0)),
                nclip_removal_burden=int(r.get("n_hard_clip_removal_burden", 0)),
            ) for r in rows if r["year"] == YEAR])
            # keep the pooled removal burden columns for the box/strip panel
            removal_burden_cols_all = np.concatenate([r["removal_burden_abs"] for r in rows if r["year"] == YEAR])
            removal_burden_cols_nz = np.concatenate([r["removal_burden_abs"] for r in rows
                                         if r["year"] == YEAR and r["reached_netzero"]]) \
                if any(r["reached_netzero"] for r in rows if r["year"] == YEAR) else np.array([])
            removal_burden_cols_non = np.concatenate([r["removal_burden_abs"] for r in rows
                                          if r["year"] == YEAR and not r["reached_netzero"]]) \
                if any(not r["reached_netzero"] for r in rows if r["year"] == YEAR) else np.array([])
            co2fe_scen, co2fe_pool = co2fe_category(cat)
            blob = dict(summ=summ, bdiag=bdiag, removal_burden_scen=removal_burden_scen,
                        removal_burden_cols_all=removal_burden_cols_all, removal_burden_cols_nz=removal_burden_cols_nz, removal_burden_cols_non=removal_burden_cols_non,
                        co2fe_scen=co2fe_scen, co2fe_pool=co2fe_pool)
            with open(cpath, "wb") as fh:
                pickle.dump(blob, fh)
            print(f"[{cat}] done in {time.time() - t:.0f}s -> {cpath}", flush=True)
        blob["summ"]["category"] = cat
        summ_all.append(blob["summ"])
        blob["bdiag"]["category"] = cat
        bind_all.append(blob["bdiag"])
        removal_burden_scen_all.append(blob["removal_burden_scen"])
        # stash pooled arrays on a side dict keyed by cat
        part_b._pool[cat] = dict(all=blob["removal_burden_cols_all"], nz=blob["removal_burden_cols_nz"],
                                 non=blob["removal_burden_cols_non"],
                                 co2fe=blob.get("co2fe_pool", np.array([])))
        cf_s = blob.get("co2fe_scen")
        if cf_s is not None and len(cf_s):
            cf_s = cf_s.copy(); cf_s["category"] = cat
            co2fe_all.append(cf_s)
    return (pd.concat(summ_all, ignore_index=True),
            pd.concat(bind_all, ignore_index=True),
            pd.concat(removal_burden_scen_all, ignore_index=True),
            pd.concat(co2fe_all, ignore_index=True) if co2fe_all else pd.DataFrame())


part_b._pool = {}


# ======================================================================
def fmt_ci(m, lo, hi, u=""):
    if not np.isfinite(m):
        return "     n/a        "
    return f"{m:6.3f} [{lo:6.3f},{hi:6.3f}]{u}"


def print_numbers(scen, catA, summ, bind, removal_burden_scen, co2fe=None):
    print("\n" + "=" * 100)
    print("APPROACH B (REMOVAL BURDEN) -- ALL EIGHT CATEGORIES AT 2100")
    print("=" * 100)

    print("\n-- scenario / config counts after all exclusions "
          "(9 N2O-artifact scenarios; config 590715) --")
    print(f"  {'cat':4s} {'scen':>5s} {'cfg':>5s} {'reached NZ':>11s} {'not reached':>12s}")
    tot = 0
    for _, r in catA.iterrows():
        tot += r.n_scen
        print(f"  {r.category:4s} {r.n_scen:5d} {r.n_cfg:5d} {r.n_reached:11d} {r.n_notreached:12d}")
    print(f"  {'ALL':4s} {tot:5d}   (expected 836 = 845 - 9)")

    # merge summarise groups
    S = summ.set_index(["category", "group"])
    print("\n-- PANEL 1  removal burden = N2O-attributable deployed removal, GtCO2/yr  (median [16-84%]) --")
    print("   removal burden solved for REACHED-net-zero scenarios only (non-net-zero t0=2099.5 -> "
          "200-yr\n   window artifact / GN divergence; NOT reported). C6/C7/C8 have 0 "
          "reached -> n/a.")
    print(f"  {'cat':4s} {'reached-net-zero removal burden':>34s}   {'n scen':>6s}   {'GN fit med/max ppm':>19s}")
    for cat in CATS:
        def g(grp, col):
            try:
                return S.loc[(cat, grp), col]
            except KeyError:
                return np.nan
        q = removal_burden_scen[(removal_burden_scen.category == cat) & removal_burden_scen.get("removal_burden_solved", removal_burden_scen.reached_netzero)]
        if len(q) == 0:
            print(f"  {cat:4s} {'n/a (no net-zero scenario)':>26s}")
            continue
        print(f"  {cat:4s} {fmt_ci(g('net-zero','removal_burden_med'), g('net-zero','removal_burden_16'), g('net-zero','removal_burden_84'))}"
              f"   {len(q):6d}   {q.fit_removal_burden_med.median():8.2f} / {q.fit_removal_burden_max.max():8.1f}")

    # ---- CO2-fe cross-check (Jenkins et al. 2018) ----
    print("\n-- CROSS-CHECK  removal burden (GN solve) vs CO2-fe (analytic IRF deconvolution), "
          "GtCO2/yr @2100, reached-NZ, pooled columns --")
    print(f"  {'cat':4s} {'removal burden median [16-84%]':>33s}   {'CO2-fe median [16-84%]':>26s}   "
          f"{'gap (CO2fe-removal burden)':>29s}   {'% of removal burden':>22s}")
    if co2fe is not None and len(co2fe):
        for cat in CATS:
            qv = part_b._pool.get(cat, {}).get("nz", np.array([]))
            fv = part_b._pool.get(cat, {}).get("co2fe", np.array([]))
            qv, fv = qv[np.isfinite(qv)], fv[np.isfinite(fv)]
            if qv.size == 0 or fv.size == 0:
                print(f"  {cat:4s} {'n/a':>26s}")
                continue
            qm, fm = np.median(qv), np.median(fv)
            print(f"  {cat:4s} {fmt_ci(qm, np.percentile(qv,16), np.percentile(qv,84))}"
                  f"   {fmt_ci(fm, np.percentile(fv,16), np.percentile(fv,84))}"
                  f"   {fm - qm:+14.3f}   {100.0*(fm-qm)/qm:+7.1f}%")
    else:
        print("  (CO2-fe not computed)")

    print("\n-- PANEL 3  N2O post-t0 warming contribution, paired dT(2100) K  (median [16-84%]) --")
    print(f"  {'cat':4s} {'all':>24s} {'net-zero':>24s}  {'non-nz median':>13s}")
    for _, r in catA.iterrows():
        print(f"  {r.category:4s} {fmt_ci(r.dT_all_med, r.dT_all_16, r.dT_all_84)} "
              f"{fmt_ci(r.dT_nz_med, r.dT_nz_16, r.dT_nz_84)}  {r.dT_non_med:13.4f}")

    print("\n-- PANEL 4  residual N2O as % of gross-positive GHG flow at 2100  (median [16-84%]) --")
    print(f"  {'cat':4s} {'N2O share of gross':>24s}   {'(share of NET total)':>22s}   {'N2O Gt CO2e/yr':>14s}")
    for _, r in catA.iterrows():
        print(f"  {r.category:4s} {fmt_ci(r.share_gross_med, r.share_gross_16, r.share_gross_84, ' %')}"
              f"   {r.share_net_med:20.1f} %   {r.n2o_co2e_2100_med:14.3f}")

    print("\n-- GN fit residual (removal burden carbon-cycle solve), ppm  -- convergence check, ALL categories --")
    print(f"  tol used {sb.GN_TOL_PPM:.2f} ppm; model forward floor ~{sb.CARBON_FORWARD_FLOOR_PPM} ppm; "
          f"1 ppm ~ {sb.PPM_TO_GTCO2:.1f} GtCO2")
    print(f"  {'cat':4s} {'median ppm':>11s} {'max ppm':>9s} {'max GtCO2e':>11s}")
    for cat in CATS:
        try:
            mx = S.loc[(cat, 'all'), 'fit_max_removal_burden']
            md = S.loc[(cat, 'all'), 'fit_med_removal_burden']
        except KeyError:
            mx = md = np.nan
        print(f"  {cat:4s} {md:11.3f} {mx:9.3f} {mx * sb.PPM_TO_GTCO2:11.2f}")

    print("\n-- flag counts (removal burden ppm-target inversion): sub-277.15 ppm targets / 150 ppm hard clips --")
    print(f"  {'cat':4s} {'sub-277 (col-hits)':>18s} {'150-clip (col-hits)':>19s}   "
          f"{'sub-277 Q1+Q2':>13s} {'150-clip Q1+Q2':>14s}")
    for cat in CATS:
        def g(col):
            try:
                return int(S.loc[(cat, 'all'), col])
            except KeyError:
                return -1
        print(f"  {cat:4s} {g('below_ref_removal_burden'):18d} {g('hard_clip_removal_burden'):19d}   "
              f"{g('below_ref'):13d} {g('hard_clip'):14d}")

    print("\n-- binding fraction per category (expect ~0 throughout) + T-vs-dF criterion disagreement --")
    print(f"  {'cat':4s} {'bind% (all)':>11s} {'n_bind_T':>9s} {'n_bind_dF':>10s} {'n_disagree':>11s} {'scen':>5s}")
    for cat in CATS:
        b = bind[bind.category == cat]
        if b.empty:
            continue
        try:
            bf = S.loc[(cat, 'all'), 'bind_frac']
        except KeyError:
            bf = np.nan
        print(f"  {cat:4s} {bf:11.3f} {int(b.n_bind_T.sum()):9d} {int(b.n_bind_dF.sum()):10d} "
              f"{int(b.n_disagree.sum()):11d} {len(b):5d}")


# ======================================================================
def panels(scen, catA, summ, removal_burden_scen, co2fe_df=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pl

    fig, ax = pl.subplots(2, 3, figsize=(17, 10))
    ax = ax.ravel()

    removal_burden_ok = removal_burden_scen[removal_burden_scen.get("removal_burden_solved", removal_burden_scen.reached_netzero)].copy()

    # Panel 1: removal burden by category, strip -- REACHED-net-zero scenarios only
    a = ax[0]
    for i, cat in enumerate(CATS):
        v = part_b._pool.get(cat, {}).get("nz", np.array([]))
        v = v[np.isfinite(v)] if v.size else v
        if v.size == 0:
            a.text(i, 0, "no net-zero\nscenario" if cat in ("C6", "C7", "C8") else "pending",
                   ha="center", va="bottom", fontsize=6, color="0.5")
            continue
        xs = np.random.default_rng(0).normal(i, 0.05, size=min(v.size, 2000))
        a.scatter(xs, v[:min(v.size, 2000)], s=3, alpha=0.12, color=CATCOL.get(cat, "gray"), lw=0)
        a.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, color="k", lw=2)
        a.plot([i, i], [np.percentile(v, 16), np.percentile(v, 84)], color="k", lw=1)
    a.set_xticks(range(8)); a.set_xticklabels(CATS)
    a.set_ylabel("removal burden  N2O-attributable deployed removal (GtCO2/yr)")
    a.set_title("1  removal burden by category (reached net-zero only)", fontsize=10)
    a.axhline(0, color="0.6", lw=0.6)

    # Panel 2: removal burden vs t0  (reached-net-zero only)
    a = ax[1]
    for cat in CATS:
        s = removal_burden_ok[removal_burden_ok.category == cat]
        if len(s):
            a.scatter(s.t0, s.removal_burden_med, s=20, alpha=0.7, color=CATCOL.get(cat, "gray"), label=cat)
    if len(removal_burden_ok) > 2:
        b1, b0 = np.polyfit(removal_burden_ok.t0, removal_burden_ok.removal_burden_med, 1)
        xx = np.linspace(removal_burden_ok.t0.min(), removal_burden_ok.t0.max(), 20)
        a.plot(xx, b1 * xx + b0, "k-", lw=1.2)
        a.set_title(f"2  removal burden vs t0 (n={len(removal_burden_ok)}, "
                    f"slope {b1:+.3f} GtCO2/yr/yr)", fontsize=10)
    else:
        a.set_title("2  removal burden vs t0", fontsize=10)
    a.set_xlabel("net-zero GHG year t0")
    a.set_ylabel("removal burden median over configs (GtCO2/yr)")
    a.legend(fontsize=7, ncol=2)

    # Panel 3: dT by category
    a = ax[2]
    for i, cat in enumerate(CATS):
        s = scen[scen.category == cat]
        v = s.dT2100_med.values
        xs = np.random.default_rng(1).normal(i, 0.06, size=v.size)
        a.scatter(xs, v, s=10, alpha=0.5, color=CATCOL.get(cat, "gray"))
        a.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, color="k", lw=2)
    a.set_xticks(range(8)); a.set_xticklabels(CATS)
    a.set_ylabel("paired dT(2100)  T(ar6) - T(netzero_zeroN2O)  (K)")
    a.set_title("3  N2O post-t0 warming contribution by category", fontsize=10)
    a.axhline(0, color="0.6", lw=0.6)

    # Panel 4: residual share by category
    a = ax[3]
    xs = np.arange(8)
    a.bar(xs, catA.share_gross_med.values,
          yerr=[catA.share_gross_med.values - catA.share_gross_16.values,
                catA.share_gross_84.values - catA.share_gross_med.values],
          color=[CATCOL.get(c, "gray") for c in CATS], alpha=0.85, capsize=3)
    for i, v in enumerate(catA.share_gross_med.values):
        a.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    a.set_xticks(xs); a.set_xticklabels(CATS)
    a.set_ylabel("N2O % of gross-positive GHG flow at 2100")
    a.set_title("4  Step-1 residual share  (median + 16-84%)", fontsize=10)

    # Panel 5: removal burden vs residual N2O emission at t0  (reached-net-zero only)
    a = ax[4]
    m = removal_burden_ok.merge(scen[["scenario", "n2o_t0_Mt"]], on="scenario", how="left")
    for cat in CATS:
        s = m[m.category == cat]
        if len(s):
            a.scatter(s.n2o_t0_Mt, s.removal_burden_med, s=18, alpha=0.65, color=CATCOL.get(cat, "gray"), label=cat)
    mm = m[np.isfinite(m.n2o_t0_Mt) & np.isfinite(m.removal_burden_med)]
    if len(mm) > 2:
        b1, b0 = np.polyfit(mm.n2o_t0_Mt, mm.removal_burden_med, 1)
        xx = np.linspace(mm.n2o_t0_Mt.min(), mm.n2o_t0_Mt.max(), 20)
        yh = b1 * mm.n2o_t0_Mt + b0
        r2 = 1 - np.sum((mm.removal_burden_med - yh) ** 2) / np.sum((mm.removal_burden_med - mm.removal_burden_med.mean()) ** 2)
        a.plot(xx, b1 * xx + b0, "k-", lw=1.3)
        a.set_title(f"5  removal burden vs N2O(t0)  slope {b1:.3f}/Mt, "
                    f"R2={r2:.3f} (n={len(mm)})", fontsize=10)
    else:
        a.set_title("5  removal burden vs residual N2O(t0)", fontsize=10)
    a.set_xlabel("N2O emission at t0  (Mt/yr, ar6 arm)")
    a.set_ylabel("removal burden median over configs (GtCO2/yr)")
    a.legend(fontsize=7, ncol=2)

    # Panel 6: removal burden vs CO2-fe cross-check (per scenario, reached-NZ)
    a = ax[5]
    lo = hi = None
    for cat in CATS:
        cfe = co2fe_df[co2fe_df.category == cat] if co2fe_df is not None else None
        if cfe is None or len(cfe) == 0:
            continue
        mm = cfe.merge(removal_burden_ok[removal_burden_ok.category == cat][["scenario", "removal_burden_med"]], on="scenario")
        if len(mm) == 0:
            continue
        a.scatter(mm.removal_burden_med, mm.co2fe_med, s=18, alpha=0.65,
                  color=CATCOL.get(cat, "gray"), label=cat)
        lo = min(lo, mm[["removal_burden_med", "co2fe_med"]].min().min()) if lo is not None else mm[["removal_burden_med", "co2fe_med"]].min().min()
        hi = max(hi, mm[["removal_burden_med", "co2fe_med"]].max().max()) if hi is not None else mm[["removal_burden_med", "co2fe_med"]].max().max()
    if lo is not None:
        a.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
    a.set_xlabel("removal burden (GN solve)  GtCO2/yr")
    a.set_ylabel("CO2-fe (analytic IRF deconv.)  GtCO2/yr")
    a.set_title("6  removal burden vs CO2-fe  (Jenkins et al. 2018)", fontsize=10)
    a.legend(fontsize=7, ncol=2)

    fig.suptitle("N2O stabilization burden -- Approach B (removal burden), all 8 categories @ 2100  "
                 "[EXPLORATORY, 2100-only, post-t0 residual N2O]", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(FIGDIR, "n2o_stab_approachB_panels.png")
    fig.savefig(p, dpi=130)
    print(f"\nsaved {p}")


# ======================================================================
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("Approach B driver -- verification self-check first")
    sb.ebm_selfcheck()

    scen, catA = part_a()
    scen.drop(columns=["_dT_cols"]).to_csv(os.path.join(OUT, "approachB_per_scenario.csv"), index=False)
    catA.to_csv(os.path.join(OUT, "approachB_per_category.csv"), index=False)
    print("PART A done (dT, residual share, t0, N2O(t0)).")

    if which in ("a", "parta", "fast"):
        print(catA.to_string())
        sys.exit(0)

    # smallest categories first, so a crash still leaves most of them cached
    summ, bind, removal_burden_scen, co2fe = part_b(["C8", "C6", "C1", "C2", "C4", "C7", "C5", "C3"])
    summ.to_csv(os.path.join(OUT, "approachB_summarise.csv"), index=False)
    removal_burden_scen.to_csv(os.path.join(OUT, "approachB_removal_burden_per_scenario.csv"), index=False)
    if len(co2fe):
        co2fe.to_csv(os.path.join(OUT, "approachB_co2fe_per_scenario.csv"), index=False)

    print_numbers(scen, catA, summ, bind, removal_burden_scen, co2fe)
    panels(scen, catA, summ, removal_burden_scen, co2fe)
