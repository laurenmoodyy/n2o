"""
netzero_co2_anchor.py -- does temperature keep rising after a scenario's own
net-zero CO2 year, instead of after its (later, metric-dependent) net-zero
GHG year?

MOTIVATION
    The existing stabilization analysis (n2o_stabilization_burden.py)
    anchors at net-zero GHG. That anchor needs a GWP choice, arrives late
    (t0 mostly 2073-2093, 10-30 yr to 2100), and only 227/836 scenarios
    reach it (zero in C6/C7/C8). Net-zero CO2 needs no metric, arrives
    ~20 yr earlier, and far more scenarios reach it -- including, this
    script checks, some in C6/C7. Whether temperature is still rising
    after that earlier anchor is the open question; it is NOT assumed to
    bind in either direction.

SCOPE -- light local post-processing only
    Reads the saved ar6-arm arrays from
    raw_output/n2opct_calibrated_{cat}_ar6_raw.npz for C1..C8. No FaIR
    run, no cluster job -- everything here is arithmetic on arrays FaIR
    already produced. Read-only on raw_output/.

POOL -- 845 scenarios pre-exclusion, 836 post-exclusion
    This is the PRE-INFILLING pool (the 9-scenario POLES/EMF30 N2O-artifact
    exclusion applied via select_n2o_percentile_pathways.load_artifact_
    exclusions(), reused rather than re-derived). A separate migration to a
    1202-scenario POST-INFILLING pool is in progress elsewhere in this
    project; this script does not touch it. The counts and fractions below
    are a qualitative binding test on the smaller pool -- expect them to
    move (window lengths and binding fractions especially) once this is
    re-run on the full 1202-scenario set.

REPORT HORIZON -- 2100, not later
    The sweep this reads ran with NEGATIVE_CO2_POST2100='clip_all' and
    frozen post-2100 emissions (see detect_netzero_ghg.py's SEARCH_HI
    comment). Beyond 2100 that measures "the scenario's own removal
    switched off", not physics. 2150 is computed ONLY as a labelled
    sensitivity, never as the headline.

T* CONVENTION -- identical to the net-zero-GHG (Approach B) work
    T* = value at t0 of a local quadratic least-squares fit over t0+/-10
    yr (n2o_stabilization_burden.local_quadratic_at, imported not copied).
    The sweep is stochastic_run=True, so a single-year T is partly noise;
    a plain centred mean undershoots at a turning point, which is exactly
    where an anchor sits. ΔT(2100) = T(2100) - T* uses the RAW point value
    at 2100 (not smoothed) minus the smoothed anchor -- this is what the
    brief asks for; it is a deliberate asymmetry, not an oversight.

FORCING DECOMPOSITION -- CO2 recovered analytically, CH4/aerosols NOT split
    The npz saves only forcing_N2O and forcing_total separately -- no
    forcing_CO2, forcing_CH4, or forcing_aerosol. But concentration_CO2 and
    concentration_N2O are both saved, and CO2 ERF is an exact, closed-form
    function of those two concentrations under FaIR's meinshausen2020
    formula (MEIN_A1/B1/C1/D1, imported from n2o_cdr_offset.py, not
    re-derived), including its N2O overlap term. So this script recovers:
        CO2   -- analytic, from concentration_CO2 + concentration_N2O
        N2O   -- forcing_N2O, straight from the file
        rest  -- forcing_total - CO2 - N2O, reported honestly as "CH4,
                 aerosols, ozone and other, combined" -- CH4 needs its own
                 gas-cycle lifetime per config and ERFari/ERFaci need
                 config-specific aerosol scalings, neither of which is
                 worth standing up for this descriptive pass.
    The Meinshausen formula needs a per-config forcing-scale factor
    (fscale_CO2 * 1.05 tropospheric adjustment, from
    data/calibrated_constrained_parameters_v1.4.0.csv, the same file
    n2o_cdr_offset.py reads) -- CONFIRMED the ensemble does apply one, and
    it is applied per config below. Any additive baseline offset in FaIR's
    own F_CO2 (it stores forcing minus a baseline-concentration term)
    cancels exactly in a t0-to-2100 DIFFERENCE, so it is not needed here.

WHAT THIS IS NOT
    Step 3 is a forcing DECOMPOSITION, not an N2O attribution. A genuine
    attribution at this anchor would need a zero-N2O counterfactual arm
    re-anchored at net-zero CO2, which does not exist -- the only
    zero-N2O counterfactual in this project (N2O_netzero_counterfactual.py)
    is anchored at net-zero GHG. That is flagged as an input to a future
    arm-design decision, not worked around here.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import select_n2o_percentile_pathways as sp          # load_artifact_exclusions() -- reused, not re-derived
import detect_netzero_ghg as dnz                      # crossings(), load_ar6_emissions() -- reused, not re-derived
from n2o_stabilization_burden import local_quadratic_at, TSTAR_HALFWIDTH
import n2o_cdr_offset as cdr                          # meinshausen_co2_erf, MEIN_*, TROP_ADJ_CO2 -- reused
import figure_style as fs

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)

RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
FIG_DIR = os.path.join(FOLDERNAME, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CATEGORIES = [f"C{i}" for i in range(1, 9)]
ARM = "ar6"

OUT_T0_CSV = os.path.join(FOLDERNAME, "data", "n2o_netzero_co2_t0.csv")
EXISTING_GHG_T0_CSV = os.path.join(FOLDERNAME, "data", "n2o_netzero_t0.csv")

REPORT_YEAR = 2100.0
SENSITIVITY_YEAR = 2150.0
ALIGN_WINDOW = 51                       # x = 0..50 years since anchor
BASE_LO, BASE_HI = 1850.0, 1900.0       # temperature-anomaly baseline, matches n2o_stabilization_burden


# ======================================================================
# STEP 1 -- net-zero CO2 detection
# ======================================================================
def detect_netzero_co2():
    """Sustained + first-crossing net-zero CO2 year per scenario, on the
    836-scenario post-exclusion pool. Reuses dnz.load_ar6_emissions() and
    dnz.crossings() -- same search window (2020.5-2099.5) and the same
    "sum of CO2 FFI+AFOLU <= 0" test detect_netzero_ghg.py already applies,
    so t0_co2_sustained below should reproduce its netzero_co2_year column
    exactly; any mismatch is reported as a bug, not absorbed."""
    tp, names, cats, E = dnz.load_ar6_emissions()          # 845 scenarios, config-invariant emissions
    artifact = sp.load_artifact_exclusions(names)           # the existing 9-scenario logic, reused
    keep = ~artifact
    names, cats = names[keep], cats[keep]
    E = {k: v[:, keep] for k, v in E.items()}
    N = len(names)

    co2 = E["co2_ffi"] + E["co2_afolu"]
    t_first = np.full(N, np.nan)
    t_sust = np.full(N, np.nan)
    for j in range(N):
        t_first[j], t_sust[j] = dnz.crossings(co2[:, j], tp)
    reached = np.isfinite(t_sust)

    ghg = pd.read_csv(EXISTING_GHG_T0_CSV).set_index("scenario")
    t0_ghg = ghg.reindex(names)["t0_sustained"].values
    reached_ghg = ghg.reindex(names)["reached_netzero"].values.astype(bool)
    existing_nzco2 = ghg.reindex(names)["netzero_co2_year"].values

    out = pd.DataFrame({
        "scenario": names,
        "category": cats,
        "t0_co2_sustained": t_sust,
        "t0_co2_first": t_first,
        "t0_ghg": t0_ghg,
        "reached_netzero_co2": reached,
    })
    out.to_csv(OUT_T0_CSV, index=False)

    both_finite = np.isfinite(t_sust) & np.isfinite(existing_nzco2)
    mism = both_finite & (np.abs(t_sust - existing_nzco2) > 1e-6)
    only_here = np.isfinite(t_sust) & ~np.isfinite(existing_nzco2)
    only_there = ~np.isfinite(t_sust) & np.isfinite(existing_nzco2)

    print("=" * 78)
    print("STEP 1 -- net-zero CO2 detection")
    print("=" * 78)
    print(f"Wrote {OUT_T0_CSV}  ({N} scenarios, post 9-scenario artifact exclusion)")
    print(f"\nCross-check against data/n2o_netzero_t0.csv's existing netzero_co2_year "
          f"column (same sustained-crossing convention, same source data):")
    print(f"  exact matches (both finite, |diff|<=1e-6): {int((both_finite & ~mism).sum())}")
    print(f"  MISMATCHES (both finite, differ):          {int(mism.sum())}")
    if mism.any():
        j = np.where(mism)[0][:10]
        for jj in j:
            print(f"    BUG? {names[jj]}: t0_co2_sustained={t_sust[jj]} vs "
                  f"existing netzero_co2_year={existing_nzco2[jj]}")
    print(f"  reached here but not in existing column:   {int(only_here.sum())}")
    print(f"  reached in existing column but not here:   {int(only_there.sum())}")

    return names, cats, t_sust, t_first, t0_ghg, reached, reached_ghg


def report_step1(names, cats, t0_co2, t0_first, t0_ghg, reached_co2, reached_ghg):
    print("\n" + "-" * 78)
    print("STEP 1 -- per-category: net-zero CO2 vs net-zero GHG")
    print("-" * 78)
    hdr = (f"  {'cat':4s} {'n':>4s} | {'CO2 reach':>9s} {'CO2 t0':>22s} {'CO2 window':>14s} | "
           f"{'GHG reach':>9s} {'GHG t0':>22s} {'GHG window':>14s}")
    print(hdr)

    def summarise(vals):
        v = vals[np.isfinite(vals)]
        if v.size == 0:
            return "n/a"
        return f"med {np.median(v):.1f} [{v.min():.1f}-{v.max():.1f}]"

    for cat in CATEGORIES + ["ALL"]:
        m = np.ones(len(names), dtype=bool) if cat == "ALL" else (cats == cat)
        n = int(m.sum())
        rc, rg = reached_co2 & m, reached_ghg & m
        wc = REPORT_YEAR - t0_co2[rc]
        wg = REPORT_YEAR - t0_ghg[rg]
        print(f"  {cat:4s} {n:4d} | "
              f"{int(rc.sum()):5d}/{n:<3d} {summarise(t0_co2[rc]):>22s} {summarise(wc):>14s} | "
              f"{int(rg.sum()):5d}/{n:<3d} {summarise(t0_ghg[rg]):>22s} {summarise(wg):>14s}")

    c1 = cats == "C1"
    c1_t0 = t0_co2[c1 & reached_co2]
    print(f"\nEXTERNAL SANITY CHECK -- AR6 puts C1 net-zero CO2 around 2050-2055:")
    print(f"  this run: median {np.median(c1_t0):.1f}, range {c1_t0.min():.1f}-{c1_t0.max():.1f} "
          f"(n={len(c1_t0)})")
    if not (2045 <= np.median(c1_t0) <= 2060):
        print("  *** OUT OF EXPECTED RANGE -- stop and check before trusting downstream numbers ***")
    else:
        print("  consistent with AR6 -- proceeding.")

    for cat in ("C6", "C7", "C8"):
        m = cats == cat
        n_ghg = int((reached_ghg & m).sum())
        n_co2 = int((reached_co2 & m).sum())
        print(f"\n{cat}: net-zero GHG reached by {n_ghg}/{int(m.sum())} (0 in the existing "
              f"Approach-B analysis); net-zero CO2 reached by {n_co2}/{int(m.sum())}.")


# ======================================================================
# per-config CO2 forcing-scale factor
# ======================================================================
def load_co2_scale(config_ids):
    """fscale_CO2 * TROP_ADJ_CO2, aligned to `config_ids` in that exact
    order -- the same per-config CO2 forcing-scale term n2o_cdr_offset.py
    applies (carbon_params()). CONFIRMS the ensemble does scale CO2 forcing
    per config; this is not a flat constant across the 841 members."""
    dfc = pd.read_csv(cdr.CALIB_CSV, index_col=0)
    ids = config_ids.astype(int)
    missing = set(ids) - set(dfc.index)
    assert not missing, f"config ids missing from {cdr.CALIB_CSV}: {missing}"
    row = dfc.reindex(ids)
    scale = row["fscale_CO2"].values.astype(np.float64) * cdr.TROP_ADJ_CO2
    print(f"\nPer-config CO2 forcing scale (fscale_CO2 * {cdr.TROP_ADJ_CO2}): "
          f"median {np.median(scale):.4f}, range {scale.min():.4f}-{scale.max():.4f} "
          f"({len(scale)} configs) -- confirms a config-specific scaling IS applied, not a constant.")
    return scale


def recovered_co2_erf(conc_co2, conc_n2o, scale):
    """meinshausen_co2_erf, vectorised over (tb, scen, cfg) or any shape;
    `scale` broadcasts on the last (config) axis."""
    return cdr.meinshausen_co2_erf(conc_co2, conc_n2o, scale)


def validate_co2_recovery(cat, tb, conc_co2, conc_n2o, forcing_n2o, forcing_total, scale):
    """Data-only validation (no FaIR run): recovered CO2 ERF + saved N2O ERF
    should account for nearly all of forcing_total at 2100, since CO2 is by
    far the largest forcing term in this ensemble (forcing_N2O tops out
    around 0.6 W/m2; forcing_total spans several W/m2). A residual that is
    small relative to forcing_total confirms the formula AND the per-config
    scale are both wired up correctly; a residual blowing up or flipping
    sign systematically would mean a units/alignment bug."""
    i2100 = int(np.argmin(np.abs(tb - REPORT_YEAR)))
    f_co2 = recovered_co2_erf(conc_co2[i2100], conc_n2o[i2100], scale[None, :])
    f_n2o = forcing_n2o[i2100]
    f_tot = forcing_total[i2100]
    resid = f_tot - f_co2 - f_n2o
    frac = np.divide(resid, f_tot, out=np.full_like(f_tot, np.nan), where=np.abs(f_tot) > 0.5)

    # formula sanity: F=0 at the reference concentration, by construction
    zero_check = cdr.meinshausen_co2_erf(np.array([cdr.CO2_REF]), np.array([273.0]), np.array([1.0]))

    print("\n" + "-" * 78)
    print(f"VALIDATION -- recovered CO2 ERF vs forcing_total, at 2100, category {cat}")
    print("-" * 78)
    print(f"  formula sanity: meinshausen_co2_erf(CO2_REF, ...) = {float(zero_check[0]):.2e} "
          f"W/m2 (should be ~0 by construction)")
    print(f"  forcing_total  at 2100: median {np.median(f_tot):.3f}, "
          f"5-95% {np.percentile(f_tot,5):.3f} to {np.percentile(f_tot,95):.3f} W/m2")
    print(f"  recovered CO2  at 2100: median {np.median(f_co2):.3f}, "
          f"5-95% {np.percentile(f_co2,5):.3f} to {np.percentile(f_co2,95):.3f} W/m2")
    print(f"  saved N2O      at 2100: median {np.median(f_n2o):.3f}")
    print(f"  residual (total-CO2-N2O), i.e. CH4+aerosols+ozone+other: "
          f"median {np.median(resid):.3f}, 5-95% {np.percentile(resid,5):.3f} to "
          f"{np.percentile(resid,95):.3f} W/m2")
    fv = frac[np.isfinite(frac)]
    print(f"  residual as a fraction of forcing_total (|total|>0.5 W/m2 only, n={fv.size}): "
          f"median {100*np.median(fv):.1f}%, 5-95% {100*np.percentile(fv,5):.1f}% to "
          f"{100*np.percentile(fv,95):.1f}%")
    print("  a residual of a few tens of percent, matching CH4+aerosol+ozone's known share "
          "of total anthropogenic forcing, validates the CO2 term; it would be far larger "
          "or wrong-signed under a units or config-alignment bug.")


# ======================================================================
# main per-category pass
# ======================================================================
def main():
    (names, cats, t0_co2, t0_first, t0_ghg,
     reached_co2, reached_ghg) = detect_netzero_co2()
    report_step1(names, cats, t0_co2, t0_first, t0_ghg, reached_co2, reached_ghg)

    scen_row = {n: i for i, n in enumerate(names)}
    N = len(names)
    n_cfg = None

    # -- global per-(scenario,config) summaries --
    Tstar_co2 = None
    T2100 = None
    dT2100_co2 = None
    Tpeak_co2 = None
    TpeakYear_co2 = None
    Tstar_ghg = None
    dT2100_ghg = None
    # 2150 sensitivity
    dT2150_co2 = None

    # -- forcing decomposition at 2100, co2 anchor, per column --
    dF_co2 = None
    dF_n2o = None
    dF_resid = None

    # -- aligned time series for figures (years-since-anchor 0..50) --
    fig1_series = {cat: [] for cat in CATEGORIES}          # list of (51,ncfg) T-T*, co2 anchor
    fig2_series_co2 = {cat: [] for cat in CATEGORIES}       # subset: reached BOTH anchors
    fig2_series_ghg = {cat: [] for cat in CATEGORIES}
    fig3_series = {cat: [] for cat in CATEGORIES}           # list of dict(co2=,n2o=,resid=) (51,ncfg)
    fig5_series = {cat: [] for cat in CATEGORIES}           # absolute T, calendar 2020-2100, ALL scenarios

    global_scale = None

    for cat in CATEGORIES:
        path = os.path.join(RAW_DIR, f"n2opct_calibrated_{cat}_{ARM}_raw.npz")
        d = np.load(path, allow_pickle=True)
        tb = d["timebounds"].astype(float)
        cids = d["config_ids"]
        sids = [str(s) for s in d["scenario_ids"]]
        if n_cfg is None:
            n_cfg = len(cids)
        if global_scale is None:
            global_scale = load_co2_scale(cids)
        scale = global_scale

        temperature = d["temperature"].astype(np.float32)          # (nT, nscen, ncfg)
        conc_co2 = d["concentration_CO2"].astype(np.float64)
        conc_n2o = d["concentration_N2O"].astype(np.float64)
        forcing_n2o = d["forcing_N2O"].astype(np.float64)
        forcing_total = d["forcing_total"].astype(np.float64)

        # baseline-subtract temperature IN PLACE (1850-1900 mean), matching
        # n2o_stabilization_burden's convention for the saved-anomaly series
        base_m = (tb >= BASE_LO) & (tb <= BASE_HI)
        base = temperature[base_m].mean(axis=0)                    # (nscen, ncfg)
        temperature -= base[None, :, :]

        if Tstar_co2 is None:
            Tstar_co2 = np.full((N, n_cfg), np.nan)
            T2100 = np.full((N, n_cfg), np.nan)
            dT2100_co2 = np.full((N, n_cfg), np.nan)
            Tpeak_co2 = np.full((N, n_cfg), np.nan)
            TpeakYear_co2 = np.full((N, n_cfg), np.nan)
            Tstar_ghg = np.full((N, n_cfg), np.nan)
            dT2100_ghg = np.full((N, n_cfg), np.nan)
            dT2150_co2 = np.full((N, n_cfg), np.nan)
            dF_co2 = np.full((N, n_cfg), np.nan)
            dF_n2o = np.full((N, n_cfg), np.nan)
            dF_resid = np.full((N, n_cfg), np.nan)

        if cat == "C1":
            validate_co2_recovery(cat, tb, conc_co2, conc_n2o, forcing_n2o, forcing_total, scale)

        i2100 = int(np.argmin(np.abs(tb - REPORT_YEAR)))
        i2150 = int(np.argmin(np.abs(tb - SENSITIVITY_YEAR)))

        f_co2_raw = recovered_co2_erf(conc_co2, conc_n2o, scale[None, None, :])   # (nT, nscen, ncfg)

        for local_i, name in enumerate(sids):
            gi = scen_row.get(name)
            if gi is None:
                continue      # dropped by the 9-scenario artifact exclusion

            T_i = temperature[:, local_i, :]                       # (nT, ncfg)
            T2100[gi] = T_i[i2100]

            if reached_co2[gi]:
                t0c = float(t0_co2[gi])
                Tstar_co2[gi] = local_quadratic_at(tb, T_i, t0c)
                dT2100_co2[gi] = T2100[gi] - Tstar_co2[gi]
                dT2150_co2[gi] = T_i[i2150] - Tstar_co2[gi]

                mask_peak = (tb >= t0c) & (tb <= REPORT_YEAR)
                seg = T_i[mask_peak]
                pk = np.argmax(seg, axis=0)
                Tpeak_co2[gi] = seg[pk, np.arange(n_cfg)]
                TpeakYear_co2[gi] = tb[mask_peak][pk]

                t0_year = int(np.floor(t0c))
                i0 = int(np.argmin(np.abs(tb - t0_year)))
                i1 = min(i0 + ALIGN_WINDOW, len(tb))
                series = T_i[i0:i1] - Tstar_co2[gi][None, :]
                if series.shape[0] < ALIGN_WINDOW:
                    pad = np.full((ALIGN_WINDOW - series.shape[0], n_cfg), np.nan)
                    series = np.vstack([series, pad])
                fig1_series[cat].append(series)

                # forcing decomposition, t0 -> 2100 (linear-interp forcing/
                # concentration at t0, which sit exactly between two annual
                # timebounds -- these channels are deterministic given
                # emissions, unlike T, so interpolation needs no smoothing)
                w = t0c - t0_year                                    # 0.5, always
                fco2_t0 = (1 - w) * f_co2_raw[i0, local_i] + w * f_co2_raw[min(i0 + 1, len(tb) - 1), local_i]
                fn2o_t0 = (1 - w) * forcing_n2o[i0, local_i] + w * forcing_n2o[min(i0 + 1, len(tb) - 1), local_i]
                ftot_t0 = (1 - w) * forcing_total[i0, local_i] + w * forcing_total[min(i0 + 1, len(tb) - 1), local_i]
                fco2_2100 = f_co2_raw[i2100, local_i]
                fn2o_2100 = forcing_n2o[i2100, local_i]
                ftot_2100 = forcing_total[i2100, local_i]
                dF_co2[gi] = fco2_2100 - fco2_t0
                dF_n2o[gi] = fn2o_2100 - fn2o_t0
                dF_resid[gi] = (ftot_2100 - ftot_t0) - dF_co2[gi] - dF_n2o[gi]

                if cat in ("C1", "C2", "C3", "C4", "C5"):
                    fco2_series = f_co2_raw[i0:i1, local_i] - fco2_t0
                    fn2o_series = forcing_n2o[i0:i1, local_i] - fn2o_t0
                    ftot_series = forcing_total[i0:i1, local_i] - ftot_t0
                    if fco2_series.shape[0] < ALIGN_WINDOW:
                        pad = np.full((ALIGN_WINDOW - fco2_series.shape[0], n_cfg), np.nan)
                        fco2_series = np.vstack([fco2_series, pad])
                        fn2o_series = np.vstack([fn2o_series, pad])
                        ftot_series = np.vstack([ftot_series, pad])
                    resid_series = ftot_series - fco2_series - fn2o_series
                    fig3_series[cat].append(dict(co2=fco2_series, n2o=fn2o_series, resid=resid_series))

            if reached_ghg[gi]:
                t0g = float(t0_ghg[gi])
                Tstar_ghg[gi] = local_quadratic_at(tb, T_i, t0g)
                dT2100_ghg[gi] = T2100[gi] - Tstar_ghg[gi]

                if reached_co2[gi]:
                    t0_year_g = int(np.floor(t0g))
                    i0g = int(np.argmin(np.abs(tb - t0_year_g)))
                    i1g = min(i0g + ALIGN_WINDOW, len(tb))
                    series_g = T_i[i0g:i1g] - Tstar_ghg[gi][None, :]
                    if series_g.shape[0] < ALIGN_WINDOW:
                        pad = np.full((ALIGN_WINDOW - series_g.shape[0], n_cfg), np.nan)
                        series_g = np.vstack([series_g, pad])
                    t0_year_c = int(np.floor(float(t0_co2[gi])))
                    i0c = int(np.argmin(np.abs(tb - t0_year_c)))
                    i1c = min(i0c + ALIGN_WINDOW, len(tb))
                    series_c = T_i[i0c:i1c] - Tstar_co2[gi][None, :]
                    if series_c.shape[0] < ALIGN_WINDOW:
                        pad = np.full((ALIGN_WINDOW - series_c.shape[0], n_cfg), np.nan)
                        series_c = np.vstack([series_c, pad])
                    fig2_series_co2[cat].append(series_c)
                    fig2_series_ghg[cat].append(series_g)

            # Fig 5: absolute calendar-time series, 2020-2100, every scenario
            cal_m = (tb >= 2020) & (tb <= REPORT_YEAR)
            fig5_series[cat].append(T_i[cal_m])

        del temperature, conc_co2, conc_n2o, forcing_n2o, forcing_total, f_co2_raw, d

    both_anchor = reached_co2 & reached_ghg
    print(f"\nScenarios reaching BOTH net-zero CO2 and net-zero GHG (like-for-like sample "
          f"for binding-fraction and Figure 2 comparisons): {int(both_anchor.sum())}/{N}")

    report_step2(names, cats, reached_co2, reached_ghg, both_anchor,
                 dT2100_co2, dT2100_ghg, dT2150_co2, Tpeak_co2, TpeakYear_co2, t0_co2)
    report_step3(names, cats, reached_co2, dF_co2, dF_n2o, dF_resid)

    tb_ref = None
    for cat in CATEGORIES:
        p = os.path.join(RAW_DIR, f"n2opct_calibrated_{cat}_{ARM}_raw.npz")
        tb_ref = np.load(p, allow_pickle=True)["timebounds"].astype(float)
        break

    make_figures(cats, reached_co2, reached_ghg, both_anchor, t0_co2, t0_ghg,
                 fig1_series, fig2_series_co2, fig2_series_ghg, fig3_series, fig5_series)

    print("\n" + "=" * 78)
    print("DONE. Figures written to figures/nzco2_*.png. See printed report above for numbers.")
    print("=" * 78)


# ======================================================================
# STEP 2 report
# ======================================================================
def _pctiles(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return dict(med=np.median(v), lo16=np.percentile(v, 16), hi84=np.percentile(v, 84),
                lo5=np.percentile(v, 5), hi95=np.percentile(v, 95), n=v.size)


def report_step2(names, cats, reached_co2, reached_ghg, both_anchor,
                  dT2100_co2, dT2100_ghg, dT2150_co2, Tpeak_co2, TpeakYear_co2, t0_co2):
    print("\n" + "=" * 78)
    print("STEP 2 -- does temperature rise after net-zero CO2?")
    print("=" * 78)

    print("\nBinding fraction (share of (scenario,config) columns with ΔT(2100) > 0):")
    print(f"  {'cat':4s} {'n_scen':>7s} | {'CO2 anchor':>12s} {'GHG anchor':>12s}   "
          f"(both computed on scenarios reaching BOTH anchors)")
    pooled_co2_cols, pooled_ghg_cols = [], []
    for cat in CATEGORIES:
        m = (cats == cat) & both_anchor
        if not m.any():
            print(f"  {cat:4s} {int((cats==cat).sum()):7d} | {'n/a (0 both)':>12s} {'n/a':>12s}")
            continue
        co2_cols = dT2100_co2[m].ravel()
        ghg_cols = dT2100_ghg[m].ravel()
        co2_cols = co2_cols[np.isfinite(co2_cols)]
        ghg_cols = ghg_cols[np.isfinite(ghg_cols)]
        pooled_co2_cols.append(co2_cols)
        pooled_ghg_cols.append(ghg_cols)
        bf_co2 = 100 * np.mean(co2_cols > 0) if co2_cols.size else np.nan
        bf_ghg = 100 * np.mean(ghg_cols > 0) if ghg_cols.size else np.nan
        print(f"  {cat:4s} {int(m.sum()):7d} | {bf_co2:11.1f}% {bf_ghg:11.1f}%")
    if pooled_co2_cols:
        pc = np.concatenate(pooled_co2_cols)
        pg = np.concatenate(pooled_ghg_cols)
        print(f"  {'ALL':4s} {int(both_anchor.sum()):7d} | {100*np.mean(pc>0):11.1f}% "
              f"{100*np.mean(pg>0):11.1f}%   <-- THE headline number")

    print("\nΔT(2100) = T(2100) - T*, per category, CO2 anchor (all scenarios reaching net-zero CO2, "
          "not just the both-anchor subset):")
    print(f"  {'cat':4s} {'n_scen':>7s} {'median K':>10s} {'16-84%':>18s} {'5-95%':>18s}")
    pooled = []
    for cat in CATEGORIES:
        m = (cats == cat) & reached_co2
        if not m.any():
            print(f"  {cat:4s} {'0':>7s}  -- none reach net-zero CO2 --")
            continue
        cols = dT2100_co2[m].ravel()
        pooled.append(cols)
        p = _pctiles(cols)
        print(f"  {cat:4s} {int(m.sum()):7d} {p['med']:10.3f} "
              f"[{p['lo16']:6.3f},{p['hi84']:6.3f}] [{p['lo5']:6.3f},{p['hi95']:6.3f}]")
    if pooled:
        p = _pctiles(np.concatenate(pooled))
        print(f"  {'ALL':4s} {'-':>7s} {p['med']:10.3f} "
              f"[{p['lo16']:6.3f},{p['hi84']:6.3f}] [{p['lo5']:6.3f},{p['hi95']:6.3f}]")

    print("\nSame ΔT(2100), GHG anchor (all scenarios reaching net-zero GHG), for reference:")
    for cat in CATEGORIES:
        m = (cats == cat) & reached_ghg
        if not m.any():
            continue
        p = _pctiles(dT2100_ghg[m].ravel())
        print(f"  {cat:4s} {int(m.sum()):7d} {p['med']:10.3f} "
              f"[{p['lo16']:6.3f},{p['hi84']:6.3f}] [{p['lo5']:6.3f},{p['hi95']:6.3f}]")

    print("\nPeak warming after t0 (CO2 anchor), and the year it occurs -- per category:")
    for cat in CATEGORIES:
        m = (cats == cat) & reached_co2
        if not m.any():
            continue
        pk = Tpeak_co2[m].ravel()
        pk_yr = TpeakYear_co2[m].ravel()
        tstar_gap = pk[np.isfinite(pk)]
        p = _pctiles(tstar_gap)
        yrs = pk_yr[np.isfinite(pk_yr)]
        print(f"  {cat:4s} peak T(anom) median {p['med']:.3f} K [{p['lo16']:.3f},{p['hi84']:.3f}]  "
              f"peak year median {np.median(yrs):.0f} [{np.percentile(yrs,16):.0f},"
              f"{np.percentile(yrs,84):.0f}]")

    print(f"\n2150 SENSITIVITY (labelled, not headline -- post-2100 clip regime applies):")
    for cat in CATEGORIES:
        m = (cats == cat) & reached_co2
        if not m.any():
            continue
        p = _pctiles(dT2150_co2[m].ravel())
        if p is None:
            continue
        print(f"  {cat:4s} ΔT(2150) median {p['med']:.3f} K [{p['lo16']:.3f},{p['hi84']:.3f}]")


def report_step3(names, cats, reached_co2, dF_co2, dF_n2o, dF_resid):
    print("\n" + "=" * 78)
    print("STEP 3 -- forcing decomposition, t0 (net-zero CO2) to 2100")
    print("(descriptive decomposition, NOT an N2O attribution -- see module docstring)")
    print("=" * 78)
    print(f"  {'cat':4s} {'n':>5s} | {'ΔF CO2 (W/m2)':>22s} | {'ΔF N2O (W/m2)':>22s} | "
          f"{'ΔF rest* (W/m2)':>22s}")
    for cat in CATEGORIES + ["ALL"]:
        m = np.ones(len(cats), dtype=bool) if cat == "ALL" else (cats == cat)
        m = m & reached_co2
        if not m.any():
            continue
        pc = _pctiles(dF_co2[m].ravel())
        pn = _pctiles(dF_n2o[m].ravel())
        pr = _pctiles(dF_resid[m].ravel())
        print(f"  {cat:4s} {int(m.sum()):5d} | "
              f"{pc['med']:8.3f} [{pc['lo16']:6.3f},{pc['hi84']:6.3f}] | "
              f"{pn['med']:8.3f} [{pn['lo16']:6.3f},{pn['hi84']:6.3f}] | "
              f"{pr['med']:8.3f} [{pr['lo16']:6.3f},{pr['hi84']:6.3f}]")
    print("\n  *'rest' = CH4 + aerosols (ERFari+ERFaci) + ozone + other, combined -- not split "
          "further (see module docstring for why).")


# ======================================================================
# Figures
# ======================================================================
def _median_band(stack):
    """stack: (n, W) -> (median, lo16, hi84, lo5, hi95) each (W,), nan-aware."""
    med = np.nanmedian(stack, axis=0)
    lo16 = np.nanpercentile(stack, 16, axis=0)
    hi84 = np.nanpercentile(stack, 84, axis=0)
    lo5 = np.nanpercentile(stack, 5, axis=0)
    hi95 = np.nanpercentile(stack, 95, axis=0)
    return med, lo16, hi84, lo5, hi95


def make_figures(cats, reached_co2, reached_ghg, both_anchor, t0_co2, t0_ghg,
                  fig1_series, fig2_series_co2, fig2_series_ghg, fig3_series, fig5_series):
    fs.apply_rcparams()
    x = np.arange(ALIGN_WINDOW)

    # ---- Figure 1 ----
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cat in CATEGORIES:
        if not fig1_series[cat]:
            continue
        stack = np.concatenate(fig1_series[cat], axis=1).T          # (n_scen*ncfg, W)
        med, lo16, hi84, *_ = _median_band(stack)
        c = fs.category_ink(cat)
        ax.plot(x, med, color=c, lw=1.8, label=cat)
        ax.fill_between(x, lo16, hi84, color=c, alpha=0.15, lw=0)
    ax.axhline(0, color="0.15", lw=1.4, zorder=5)
    ax.set_xlabel("years since net-zero CO2")
    ax.set_ylabel("temperature minus T* at net-zero CO2 (K)")
    ax.set_title("Does temperature keep rising after net-zero CO2?")
    ax.legend(ncol=4, loc="upper left")
    fig.savefig(os.path.join(FIG_DIR, "nzco2_fig1_headline.png"), dpi=300)
    plt.close(fig)

    # ---- Figure 2 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, series_dict, title in ((axes[0], fig2_series_co2, "anchored on net-zero CO2"),
                                    (axes[1], fig2_series_ghg, "anchored on net-zero GHG")):
        for cat in CATEGORIES:
            if not series_dict[cat]:
                continue
            stack = np.concatenate(series_dict[cat], axis=1).T
            med, lo16, hi84, *_ = _median_band(stack)
            c = fs.category_ink(cat)
            ax.plot(x, med, color=c, lw=1.8, label=cat)
            ax.fill_between(x, lo16, hi84, color=c, alpha=0.15, lw=0)
        ax.axhline(0, color="0.15", lw=1.4, zorder=5)
        ax.set_xlabel("years since anchor")
        ax.set_title(f"{title}\n(scenarios reaching both anchors only)")
    axes[0].set_ylabel("temperature minus T* at anchor (K)")

    for ax, m in ((axes[0], reached_co2), (axes[1], reached_ghg)):
        m_both = m & both_anchor
        t0v = t0_co2 if ax is axes[0] else t0_ghg
        med_window = np.median(REPORT_YEAR - t0v[m_both]) if m_both.any() else np.nan
        ax.annotate(f"median window to 2100: {med_window:.0f} yr", xy=(0.98, 0.02),
                    xycoords="axes fraction", ha="right", fontsize=8)
    axes[1].legend(ncol=4, loc="upper left")
    fig.savefig(os.path.join(FIG_DIR, "nzco2_fig2_two_anchors.png"), dpi=300)
    plt.close(fig)

    # ---- Figure 3 ----
    c5 = [c for c in CATEGORIES if c in ("C1", "C2", "C3", "C4", "C5")]
    fig, axes = plt.subplots(1, len(c5), figsize=(4 * len(c5), 4.2), sharey=True)
    if len(c5) == 1:
        axes = [axes]
    for ax, cat in zip(axes, c5):
        if not fig3_series[cat]:
            ax.set_title(f"{cat} (no data)")
            continue
        co2_stack = np.concatenate([s["co2"] for s in fig3_series[cat]], axis=1).T
        n2o_stack = np.concatenate([s["n2o"] for s in fig3_series[cat]], axis=1).T
        res_stack = np.concatenate([s["resid"] for s in fig3_series[cat]], axis=1).T
        med_co2 = np.nanmedian(co2_stack, axis=0)
        med_n2o = np.nanmedian(n2o_stack, axis=0)
        med_res = np.nanmedian(res_stack, axis=0)
        ax.plot(x, med_co2, color="#08519c", lw=1.8, label="CO$_2$")
        ax.plot(x, med_n2o, color="#D55E00", lw=2.4, label="N$_2$O")
        ax.plot(x, med_res, color="#999999", lw=1.5, ls="--", label="CH$_4$+aerosols+O$_3$+other")
        ax.axhline(0, color="0.15", lw=1.0)
        ax.set_title(cat)
        ax.set_xlabel("years since net-zero CO2")
    axes[0].set_ylabel("change in ERF since t0 (W/m$^2$)")
    axes[-1].legend(loc="upper left", fontsize=7)
    fig.suptitle("What's driving forcing after net-zero CO2 (median across columns)")
    fig.savefig(os.path.join(FIG_DIR, "nzco2_fig3_forcing_decomposition.png"), dpi=300)
    plt.close(fig)

    # ---- Figure 4 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for cat in CATEGORIES:
        m = (cats == cat) & both_anchor
        if not m.any():
            continue
        c = fs.category_ink(cat)
        yco2 = t0_co2[m]
        yghg = t0_ghg[m]
        for a, b in zip(yco2, yghg):
            axes[0].plot([0, 1], [a, b], color=c, alpha=0.25, lw=0.8)
        axes[0].scatter(np.zeros(m.sum()), yco2, color=c, s=10, label=cat)
        axes[0].scatter(np.ones(m.sum()), yghg, color=c, s=10)

        wco2 = REPORT_YEAR - yco2
        wghg = REPORT_YEAR - yghg
        for a, b in zip(wco2, wghg):
            axes[1].plot([0, 1], [a, b], color=c, alpha=0.25, lw=0.8)
        axes[1].scatter(np.zeros(m.sum()), wco2, color=c, s=10)
        axes[1].scatter(np.ones(m.sum()), wghg, color=c, s=10)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["net-zero CO2", "net-zero GHG"])
    axes[0].set_ylabel("year")
    axes[0].set_title("anchor year, paired per scenario")
    axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["net-zero CO2", "net-zero GHG"])
    axes[1].set_ylabel("years from anchor to 2100")
    axes[1].set_title("window length to 2100")
    axes[0].legend(ncol=4, fontsize=7)
    fig.savefig(os.path.join(FIG_DIR, "nzco2_fig4_anchor_years.png"), dpi=300)
    plt.close(fig)

    # ---- Figure 5 ----
    cal_years = np.arange(2020, int(REPORT_YEAR) + 1)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cat in CATEGORIES:
        if not fig5_series[cat]:
            continue
        stack = np.concatenate(fig5_series[cat], axis=1).T           # (n_scen*ncfg, len(cal_years))
        med, lo16, hi84, *_ = _median_band(stack)
        c = fs.category_ink(cat)
        ax.plot(cal_years, med, color=c, lw=1.8, label=cat)
        ax.fill_between(cal_years, lo16, hi84, color=c, alpha=0.12, lw=0)

        m = cats == cat
        r_co2 = m & reached_co2
        r_ghg = m & reached_ghg
        if r_co2.any():
            ax.axvline(np.median(t0_co2[r_co2]), color=c, ls=":", lw=1.0)
        if r_ghg.any():
            ax.axvline(np.median(t0_ghg[r_ghg]), color=c, ls="--", lw=1.0)
    ax.set_xlabel("year")
    ax.set_ylabel("temperature anomaly, 1850-1900 baseline (K)")
    ax.set_title("Absolute temperature, 2020-2100 (dotted = median net-zero CO2, "
                  "dashed = median net-zero GHG)", fontsize=9)
    ax.legend(ncol=4, loc="upper left")
    fig.savefig(os.path.join(FIG_DIR, "nzco2_fig5_calendar_context.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
