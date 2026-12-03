#!/usr/bin/env python
"""
figure_3_stab_timeseries.py -- reproduces n2o_stab_timeseries.py's
figure_a() and figure_b(), UNCHANGED in design, sourced from postrun/
instead of raw_output/*.npz + the pickled _approachB_traj caches.

Figure A: unchanged design, sourced from Tier B's ar6 arm (p50 column,
config-invariant -- exact, not an approximation). Scenario count is now
1174 (was 836) -- title text updated. Stops at 2099.5, unchanged (post-
2100 is freeze-forward, share becomes a convention artifact -- same
reasoning as the original held under raw_output's NEGATIVE_CO2_POST2100
='freeze').

Figure B: sourced from postrun/tierE/{CAT}/{arm}.npz -- removal is (550,
n_scen, 841) on TIMEPOINTS. Tier E's own p0 gives each scenario's anchor
index directly (used for B(ii)'s years-since-t0 alignment instead of
re-deriving t0 from a separate anchor CSV). Grounded in the zeroN2O_nzco2
arm (matches the worked C1 example: peaks ~-3.27 GtCO2/yr in the 2070s,
-2.878 at 2100, -1.084 by 2290) -- C6/C7 have no net-zero-anchored arms at
all, so Figure B is a C1-C5 figure there, annotated rather than silently
missing two categories.

⚠ C8 EXCLUDED from Figure B (named constant EXCLUDED_CATEGORIES, not a
loop filter): its Tier E inversion did not converge (fit_resid_ppm p95
2322-2810 ppm vs 1.2-2.4 ppm elsewhere, ~20% of cells, reverified below).
C8 stays in Figure A -- only the inversion failed, the sweep is sound.

x-axis extended to 2300 (was 2099, all the original ever had). 2100 and
the 2280-2299 plateau window are marked explicitly -- they differ by a
factor of ~2.7 and both are candidate headline conventions.

CO2-fe overlay: NOT reproducible from the new intermediates (see
_co2fe_overlay_status() and the module report) -- omitted, not
approximated. It needs the FULL per-config-axis, CONTINUOUS-time
forcing_total/concentration_co2/concentration_n2o for ar6 and the removal
arm; Tier A has the full config axis but only 7 discrete eval years (not
continuous), Tier B has continuous time but only 5 percentiles (not
per-config); the underlying continuous per-config arrays live only in
raw_output/_channels/, which is cluster-only and was never downloaded.

Run: ./.venv/bin/python figure_3_stab_timeseries.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import figure_style as fs
import postrun_load as pl_data

CATS = [f"C{i}" for i in range(1, 9)]
GWP_N2O = 273.0     # dz.GWP["GWP100"]["N2O"] -- hardcoded, not imported: detect_netzero_ghg.py
GWP_CH4 = 28.4      # chdirs to a hardcoded Mac path at module level (the landmine class this
                    # project's general requirements now forbid importing into new code).
Y0, Y1 = 2020, 2100
EXCLUDED_CATEGORIES = ["C8"]     # Tier E inversion did not converge -- see module docstring
NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]   # only these reach the nzco2 anchor at all
PLATEAU_N_YEARS = 20
HEADLINE_YEAR = 2100.0
CC = fs.AR6_CATEGORY_COLOR


# ======================================================================
# FIGURE A
# ======================================================================
def figure_a(outdir):
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174, f"scenario_index.npz has {len(sidx)} scenarios, expected 1174"
    arm_names = pl_data._arm_names()
    ar6_i = arm_names.index("ar6")
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp = idxfile["timepoints"].astype(float)
    m = (tp >= Y0 + 0.5 - 1e-6) & (tp <= Y1 - 0.5 + 1e-6)
    yrs = tp[m] - 0.5

    raw = {}
    for var in ("co2_ffi", "co2_afolu", "ch4", "n2o"):
        data, grid = pl_data.load_tier_b_raw(var)
        assert data.shape[0] == 1174 and grid == "timepoints"
        block = data[:, ar6_i, :, :].astype(np.float64)
        p50 = block[:, :, 2]
        assert np.allclose(block[:, :, [0, 1, 3, 4]], p50[:, :, None], equal_nan=True), \
            f"tierB/{var}.npz ar6 arm not config-invariant"
        raw[var] = p50[:, m]   # (1174, n_years)

    rows_share, rows_abs = [], []
    band = {}
    for cat in CATS:
        gi = sidx[sidx.category == cat].global_idx.values
        co2 = raw["co2_ffi"][gi] + raw["co2_afolu"][gi]
        ch4e = raw["ch4"][gi] * GWP_CH4 / 1000.0
        n2oe = raw["n2o"][gi] * GWP_N2O / 1000.0
        gross_pos = np.clip(co2, 0, None) + np.clip(ch4e, 0, None) + np.clip(n2oe, 0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(gross_pos > 1e-9, 100.0 * n2oe / gross_pos, np.nan)  # (n_scen, n_years)
        med_share = np.nanmedian(share, axis=0)
        med_abs = np.median(n2oe, axis=0)
        for i, y in enumerate(yrs):
            rows_share.append(dict(category=cat, year=y, share_med=med_share[i],
                                   share_16=np.nanpercentile(share[:, i], 16),
                                   share_84=np.nanpercentile(share[:, i], 84)))
            rows_abs.append(dict(category=cat, year=y, n2o_co2e_med=med_abs[i],
                                 n2o_co2e_16=np.percentile(n2oe[:, i], 16),
                                 n2o_co2e_84=np.percentile(n2oe[:, i], 84)))
        band[cat] = (yrs, np.nanpercentile(share, 16, axis=0), np.nanpercentile(share, 84, axis=0))

    ds, da = pd.DataFrame(rows_share), pd.DataFrame(rows_abs)
    ds.to_csv(os.path.join(outdir, "timeseries_A_residual_share.csv"), index=False)
    da.to_csv(os.path.join(outdir, "timeseries_A_n2o_absolute.csv"), index=False)

    fs.apply_rcparams()
    fig, ax = pl.subplots(2, 1, figsize=(11, 9), sharex=True)
    for cat in CATS:
        s = ds[ds.category == cat]
        ax[0].plot(s.year, s.share_med, color=CC.get(cat, "gray"), lw=2, label=cat)
        if cat in ("C1", "C8"):
            yrs2, lo, hi = band[cat]
            ax[0].fill_between(yrs2, lo, hi, color=CC.get(cat, "gray"), alpha=0.18, lw=0)
        a = da[da.category == cat]
        ax[1].plot(a.year, a.n2o_co2e_med, color=CC.get(cat, "gray"), lw=2, label=cat)
    ax[0].set_ylabel("N2O % of gross-positive GHG flow  (GWP100)")
    ax[0].set_title("FIGURE A (i)  N2O residual share over time  (median by category; bands = 16-84% "
                    "for C1, C8; all 1174 scenarios)", fontsize=10, loc="left")
    ax[0].legend(fontsize=8, ncol=4)
    ax[1].set_ylabel("N2O absolute level  (Gt CO2e/yr, GWP100)")
    ax[1].set_title("FIGURE A (ii)  N2O absolute level over time  (median by category)  "
                    "-- ~flat while the share above climbs => CO2 being solved, not N2O growing",
                    fontsize=10, loc="left")
    ax[1].set_xlabel("year")
    ax[1].set_xlim(Y0, Y1 - 1)
    ax[1].set_ylim(bottom=0)   # true absolute level -- don't let matplotlib autoscale away from zero
    for a_ in ax:
        a_.grid(alpha=0.15)
    fig.tight_layout()
    p = os.path.join(outdir, "n2o_stab_timeseries_A.png")
    fig.savefig(p, dpi=130)
    pl.close(fig)
    print(f"saved {p}")
    return ds, da


# ======================================================================
# FIGURE B
# ======================================================================
def _load_tier_e(cat, arm):
    path = os.path.join(pl_data.POSTRUN_DIR, "tierE", cat, f"{arm}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected for category {cat!r}, arm {arm!r}")
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        return {k: d[k] for k in d.files}


def _confirm_c8_excluded():
    rows = []
    for arm in ("grid_2026_25", "zeroN2O_2026"):
        res = _load_tier_e("C8", arm)
        if res is not None:
            fr = res["fit_resid_ppm"]
            rows.append((arm, float(np.percentile(fr, 95))))
    assert rows and min(p95 for _, p95 in rows) > 100, (
        f"C8's fit_resid_ppm p95 values ({rows}) don't look non-converged any more -- "
        f"EXCLUDED_CATEGORIES may be stale.")
    print(f"  C8 exclusion confirmed: fit_resid_ppm p95 = {rows} ppm (vs ~1-2 ppm elsewhere)")


def _co2fe_overlay_status():
    print("  CO2-fe overlay: NOT reproducible from postrun/ -- needs full per-config-axis, continuous-"
         "time forcing/concentration arrays (raw_output/_channels/, cluster-only, not downloaded). "
         "Tier A has the config axis but only 7 discrete years; Tier B has continuous time but only 5 "
         "percentiles, not per-config. Omitted rather than approximated.")


def figure_b(outdir):
    _confirm_c8_excluded()
    _co2fe_overlay_status()
    categories = [c for c in CATS if c not in EXCLUDED_CATEGORIES]
    long_rows = []
    below_floor = {}
    for cat in categories:
        res = _load_tier_e(cat, "zeroN2O_nzco2")
        if res is None:
            continue
        removal, tp, p0, sids = res["removal"], res["timepoints"], res["p0"], res["scenario_ids"]
        assert removal.shape[1] == len(sids) == len(p0), f"{cat}: array-length mismatch, joined incorrectly"
        below_floor[cat] = dict(mean=float(np.mean(res["below_floor_frac"])), n=len(sids),
                                n_clean=int(np.sum(res["below_floor_frac"] == 0)))
        config_med = np.median(removal, axis=2)   # (550, n_scen) -- median over config, per scenario per timepoint
        for si, sid in enumerate(sids):
            t0_year = float(tp[int(p0[si])])
            for ti, yr in enumerate(tp):
                if yr < t0_year - 1e-6 or yr > 2299.5 + 1e-6:
                    continue
                long_rows.append(dict(category=cat, scenario_id=str(sid), t0=t0_year, year=yr,
                                      years_since_t0=round(yr - t0_year),
                                      removal_configmed=float(config_med[ti, si])))
    dl = pd.DataFrame(long_rows)
    dl.to_csv(os.path.join(outdir, "timeseries_B_removal_burden_trajectories.csv"), index=False)

    fs.apply_rcparams()
    fig, ax = pl.subplots(1, 2, figsize=(15, 6.8))

    # ---- B(i): calendar year ----
    for cat in categories:
        s = dl[dl.category == cat]
        if s.empty:
            continue
        ns = s.scenario_id.nunique()
        g = s.groupby("year")
        n = g["scenario_id"].nunique()
        med = g["removal_configmed"].median()
        lo = g["removal_configmed"].quantile(0.16)
        hi = g["removal_configmed"].quantile(0.84)
        keep = (n >= max(6, 0.6 * ns)).values
        x = med.index.values[keep]
        ax[0].plot(x, med.values[keep], color=CC.get(cat, "gray"), lw=2, label=f"{cat} (n={ns})")
        if cat in ("C1", "C3"):
            ax[0].fill_between(x, lo.values[keep], hi.values[keep], color=CC.get(cat, "gray"), alpha=0.15, lw=0)
    ax[0].axvline(HEADLINE_YEAR, color="0.4", lw=0.8, ls=":")
    ax[0].axvspan(2280, 2299, color="0.85", alpha=0.5, zorder=0)
    ax[0].set_xlabel("calendar year"); ax[0].set_ylabel("removal burden  (GtCO2/yr)")
    ax[0].set_title("FIGURE B (i)  removal burden trajectory, calendar year  (median over active scenarios; "
                    "drawn where >=60% of the category's reached scenarios have passed t0; C8 excluded)",
                    fontsize=9, loc="left")
    ax[0].legend(fontsize=7); ax[0].set_xlim(2050, 2300); ax[0].grid(alpha=0.15)
    ax[0].text(HEADLINE_YEAR, ax[0].get_ylim()[1], f" {int(HEADLINE_YEAR)}", va="top", ha="left",
              fontsize=6.5, color="0.4", rotation=90)
    ax[0].text(2280, ax[0].get_ylim()[1], " plateau\n 2280-2299", va="top", ha="left", fontsize=6.5, color="0.4")

    # ---- B(ii): years since t0 ----
    for cat in categories:
        s = dl[dl.category == cat]
        if s.empty:
            continue
        ns = s.scenario_id.nunique()
        g = s.groupby("years_since_t0")
        med = g["removal_configmed"].median()
        n = g["scenario_id"].nunique()
        keep = (n >= max(3, 0.5 * ns)).values
        x = med.index.values[keep]
        ax[1].plot(x, med.values[keep], color=CC.get(cat, "gray"), lw=2, label=f"{cat} (n={ns})")
        if cat in ("C1", "C3"):
            lo = g["removal_configmed"].quantile(0.16).values[keep]
            hi = g["removal_configmed"].quantile(0.84).values[keep]
            ax[1].fill_between(x, lo, hi, color=CC.get(cat, "gray"), alpha=0.15, lw=0)
    ax[1].set_xlabel("years since t0"); ax[1].set_ylabel("removal burden  (GtCO2/yr)")
    ax[1].set_title("FIGURE B (ii)  removal burden trajectory aligned at t0  (bands 16-84% across "
                    "scenarios for C1, C3; C8 excluded; CO2-fe overlay omitted -- not reproducible, "
                    "see caption)", fontsize=9, loc="left")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.15); ax[1].axvline(0, color="0.6", lw=0.6)
    if "nzghg" not in ():  # floor caveat annotation, C1/C2 (worst breach)
        note = "\n".join(f"{cat}: below-floor breach {below_floor[cat]['mean']*100:.0f}% "
                         f"(n_clean={below_floor[cat]['n_clean']}/{below_floor[cat]['n']})"
                         for cat in ("C1", "C2") if cat in below_floor)
        ax[1].text(0.98, 0.03, note, transform=ax[1].transAxes, fontsize=6, color="0.4",
                  ha="right", va="bottom", style="italic")
    fig.suptitle("C6, C7: no net-zero-anchored arms (0/0 scenarios reach net-zero CO2) -- this is a "
                "C1-C5 figure by construction, not missing data", fontsize=8.5, color="0.4", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(outdir, "n2o_stab_timeseries_B.png")
    fig.savefig(p, dpi=130)
    pl.close(fig)
    print(f"saved {p}")
    print(f"  {os.path.join(outdir, 'timeseries_B_removal_burden_trajectories.csv')}")

    txt_path = os.path.join(outdir, "figure_3_B_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_3_stab_timeseries figure_b -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write(f"EXCLUDED_CATEGORIES = {EXCLUDED_CATEGORIES} (Tier E inversion did not converge).\n")
        f.write("Source: postrun/tierE/{CAT}/zeroN2O_nzco2.npz. C6/C7 absent (no net-zero-CO2-anchored "
               "arms). Joined by scenario_id within each Tier E file (p0/removal/scenario_ids share "
               "index by construction within one file); years-since-t0 uses Tier E's own p0.\n\n")
        f.write("Below-floor breach fractions (nzco2 anchor):\n")
        for cat, d in below_floor.items():
            f.write(f"  {cat}: mean={d['mean']:.3f}  n_clean={d['n_clean']}/{d['n']}\n")
        f.write("\nHeadline evaluation windows marked on B(i): 2100 (dotted line) and the 2280-2299 "
               "plateau window (shaded) -- these differ by a factor of ~2.7, see Figure 3 (removal_burden) "
               "for the exact numbers.\n")
    print(f"Wrote {txt_path}")
    return dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    figure_a(args.outdir)
    figure_b(args.outdir)


if __name__ == "__main__":
    main()
