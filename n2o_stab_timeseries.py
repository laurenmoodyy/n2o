"""
n2o_stab_timeseries.py -- time-series replacement for the 6-panel cross-
sectional Approach B figure.  Two figures:

  A  N2O's residual share of gross-positive GHG flow over time (2020-2100),
     median by category + 16-84% bands (C1, C8), with N2O's ABSOLUTE level
     (GtCO2e/yr) beneath it -- the absolute line stays ~flat while the share
     climbs, so the rise is CO2 being solved, not N2O growing.
     ALL 836 scenarios (share is defined without needing net-zero).

  B  removal burden trajectory over time, reached-net-zero scenarios only:
       B1  calendar year x-axis  (each curve starts at its own t0)
       B2  years-since-t0 x-axis (aligns the post-net-zero shape)

Stops at 2100: past that, emissions are frozen and net-negative CO2 is
clipped, so the share is a convention artifact.

Figure A needs no solve (npz emissions only).  Figure B reads the removal burden
trajectories cached by n2o_stab_approachB.part_b (keep_traj=True).
"""
import os
import glob
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import detect_netzero_ghg as dz
import n2o_cdr_offset as cdr
import n2o_stab_approachB as apb           # _co2fe_deconv, config_mask, load_pair via sb
import n2o_stabilization_burden as sb

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
RAW = os.path.join(FOLDERNAME, "raw_output")
OUT = os.path.join(FOLDERNAME, "outputs")
FIGDIR = os.path.join(FOLDERNAME, "figures_n2o")
TRAJ_DIR = os.path.join(OUT, "_approachB_traj")

CATS = [f"C{i}" for i in range(1, 9)]
GWP_N2O = dz.GWP["GWP100"]["N2O"]        # 273
GWP_CH4 = dz.GWP["GWP100"]["CH4"]        # 28.4
Y0, Y1 = 2020, 2100

try:
    import figure_style as fs
    CC = fs.AR6_CATEGORY_COLOR
except Exception:
    CC = {c: f"C{i}" for i, c in enumerate(CATS)}


# ======================================================================
# FIGURE A -- residual share + absolute N2O, over time
# ======================================================================
def figure_a():
    rows_share, rows_abs = [], []
    band = {}                                   # cat -> (yrs, lo, hi) share bands
    for cat in CATS:
        d = np.load(os.path.join(RAW, f"n2opct_calibrated_{cat}_ar6_raw.npz"), allow_pickle=True)
        tp = d["timepoints"].astype(float)
        # stop at the last PRE-CLIP timepoint: the sweep zeroes net-negative
        # CO2 from 2100.5, so tp=2100.5 onward is a convention artifact.
        m = (tp >= Y0 + 0.5 - 1e-6) & (tp <= Y1 - 0.5 + 1e-6)     # 2020.5 .. 2099.5
        yrs = tp[m] - 0.5
        co2 = (d["co2_ffi"][m, :, 0] + d["co2_afolu"][m, :, 0]).astype(float)      # (nt, nscen) GtCO2/yr
        ch4e = d["ch4"][m, :, 0].astype(float) * GWP_CH4 / 1000.0
        n2oe = d["n2o"][m, :, 0].astype(float) * GWP_N2O / 1000.0
        gross_pos = np.clip(co2, 0, None) + np.clip(ch4e, 0, None) + np.clip(n2oe, 0, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(gross_pos > 1e-9, 100.0 * n2oe / gross_pos, np.nan)   # (nt, nscen)

        med_share = np.nanmedian(share, axis=1)
        med_abs = np.median(n2oe, axis=1)
        for y, s, a in zip(yrs, med_share, med_abs):
            rows_share.append(dict(category=cat, year=y, share_med=s,
                                   share_16=np.nanpercentile(share[yrs == y], 16),
                                   share_84=np.nanpercentile(share[yrs == y], 84)))
            rows_abs.append(dict(category=cat, year=y, n2o_co2e_med=a,
                                 n2o_co2e_16=np.percentile(n2oe[yrs == y], 16),
                                 n2o_co2e_84=np.percentile(n2oe[yrs == y], 84)))
        band[cat] = (yrs, np.nanpercentile(share, 16, axis=1), np.nanpercentile(share, 84, axis=1))

    ds = pd.DataFrame(rows_share)
    da = pd.DataFrame(rows_abs)
    ds.to_csv(os.path.join(OUT, "timeseries_A_residual_share.csv"), index=False)
    da.to_csv(os.path.join(OUT, "timeseries_A_n2o_absolute.csv"), index=False)

    fig, ax = pl.subplots(2, 1, figsize=(11, 9), sharex=True)
    for cat in CATS:
        s = ds[ds.category == cat]
        ax[0].plot(s.year, s.share_med, color=CC.get(cat, "gray"), lw=2, label=cat)
        if cat in ("C1", "C8"):
            yrs, lo, hi = band[cat]
            ax[0].fill_between(yrs, lo, hi, color=CC.get(cat, "gray"), alpha=0.18, lw=0)
        a = da[da.category == cat]
        ax[1].plot(a.year, a.n2o_co2e_med, color=CC.get(cat, "gray"), lw=2, label=cat)
    ax[0].set_ylabel("N2O % of gross-positive GHG flow  (GWP100)")
    ax[0].set_title("FIGURE A (i)  N2O residual share over time  (median by category; bands = 16-84% "
                    "for C1, C8; all 836 scenarios)", fontsize=10, loc="left")
    ax[0].legend(fontsize=8, ncol=4)
    ax[1].set_ylabel("N2O absolute level  (Gt CO2e/yr, GWP100)")
    ax[1].set_title("FIGURE A (ii)  N2O absolute level over time  (median by category)  "
                    "-- ~flat while the share above climbs => CO2 being solved, not N2O growing",
                    fontsize=10, loc="left")
    ax[1].set_xlabel("year")
    ax[1].set_xlim(Y0, Y1 - 1)
    ax[1].set_ylim(bottom=0)   # true absolute level: don't let matplotlib autoscale away from zero
    for a in ax:
        a.grid(alpha=0.15)
    fig.tight_layout()
    p = os.path.join(FIGDIR, "n2o_stab_timeseries_A.png")
    fig.savefig(p, dpi=130)
    pl.close(fig)
    print(f"saved {p}")
    print(f"  {os.path.join(OUT, 'timeseries_A_residual_share.csv')}")
    print(f"  {os.path.join(OUT, 'timeseries_A_n2o_absolute.csv')}")
    return ds, da


# ======================================================================
# CO2-fe trajectory (causal deconvolution) -- for overlaying on Figure B to
# show where removal burden's knot basis + smoothness prior distort the EARLY shape
# (removal burden pre-loads ~2.5 GtCO2/yr at t0 where dF~0 and it should be ~0).
# ======================================================================
def co2fe_traj_by_lag(cats=("C1", "C3")):
    out = {}
    t0df = pd.read_csv(sb.T0_CSV).set_index("scenario")
    for cat in cats:
        ar, cf = sb.load_pair(cat)
        tb = ar["timebounds"].astype(float)
        keep, ids = sb.config_mask(ar["config_ids"])
        scale = pd.read_csv(cdr.CALIB_CSV, index_col=0).loc[
            [int(c) for c in ids[keep]]]["fscale_CO2"].values.astype(float) * cdr.TROP_ADJ_CO2
        cf_names = [str(s) for s in cf["scenario_ids"]]
        pos = {str(s): i for i, s in enumerate(ar["scenario_ids"])}
        i2099 = int(np.argmin(np.abs(tb - 2099.5)))
        rows = []
        for k, nm in enumerate(cf_names):
            if not bool(t0df.loc[nm, "reached_netzero"]):
                continue
            j = pos[nm]
            t0 = float(t0df.loc[nm, "t0_sustained"])
            i0 = int(np.argmin(np.abs(tb - t0)))
            w = slice(i0, i2099 + 1)
            F_ar = ar["forcing_total"][w, j, :][:, keep].astype(float)
            F_cf = cf["forcing_total"][w, k, :][:, keep].astype(float)
            C_cf = cf["concentration_CO2"][w, k, :][:, keep].astype(float)
            N_cf = cf["concentration_N2O"][w, k, :][:, keep].astype(float)
            dF = F_ar - F_cf
            dF = dF - dF[0][None, :]
            re = np.median(cdr._dmeinshausen_co2_dco2(C_cf, N_cf, scale[None, :]), axis=0)
            E = apb._co2fe_deconv(dF, re)                       # (nt, ncol)
            emed = np.median(E, axis=1)
            for lag, v in enumerate(emed):
                rows.append(dict(years_since_t0=lag, co2fe=v))
        d = pd.DataFrame(rows)
        out[cat] = d.groupby("years_since_t0").co2fe.median()
    return out


def figure_b():
    files = sorted(glob.glob(os.path.join(TRAJ_DIR, "*.pkl")))
    if not files:
        print(f"NO trajectory caches in {TRAJ_DIR} -- run n2o_stab_approachB with keep_traj first.")
        return None
    recs = []
    for f in files:
        cat = os.path.basename(f)[:-4]
        blob = pickle.load(open(f, "rb"))
        tp = blob["tp"]
        for sc in blob["scenarios"]:               # each: name, t0, traj_med (nt,), traj_16, traj_84
            recs.append(dict(category=cat, **sc, tp=tp))
    # long-form CSV: category, scenario, t0, year, removal_burden_med(config), removal_burden_16, removal_burden_84
    # stop at 2099.5 -- 2100.5 onward is the CO2-clip artifact.
    long = []
    for r in recs:
        tp = r["tp"].astype(float)
        m = (tp >= r["t0"] - 1e-6) & (tp <= Y1 - 0.5 + 1e-6)
        for y, a, lo, hi in zip(tp[m] - 0.5, r["traj_med"][m], r["traj_16"][m], r["traj_84"][m]):
            long.append(dict(category=r["category"], scenario=r["name"], t0=r["t0"],
                             year=y, years_since_t0=round(y - (r["t0"] - 0.5)),
                             removal_burden_configmed=abs(a), removal_burden_config16=abs(lo), removal_burden_config84=abs(hi)))
    dl = pd.DataFrame(long)
    dl.to_csv(os.path.join(OUT, "timeseries_B_removal_burden_trajectories.csv"), index=False)

    fig, ax = pl.subplots(1, 2, figsize=(15, 6))
    # B1 calendar year -- median over scenarios ACTIVE (past t0) that year.
    # Only drawn once >=60% of the category's reached scenarios are active AND
    # n>=6, so the noisy first-few-scenarios edge is dropped.
    for cat in CATS:
        s = dl[dl.category == cat]
        if s.empty:
            continue
        ns = s.scenario.nunique()
        g = s.groupby("year")
        n = g["scenario"].nunique()
        med = g["removal_burden_configmed"].median()
        lo = g["removal_burden_configmed"].quantile(0.16)
        hi = g["removal_burden_configmed"].quantile(0.84)
        keep = ((n >= max(6, 0.6 * ns))).values
        x = med.index.values[keep]
        ax[0].plot(x, med.values[keep], color=CC.get(cat, "gray"), lw=2, label=f"{cat} (n={ns})")
        if cat in ("C1", "C3"):
            ax[0].fill_between(x, lo.values[keep], hi.values[keep],
                               color=CC.get(cat, "gray"), alpha=0.15, lw=0)
    ax[0].set_xlabel("calendar year"); ax[0].set_ylabel("removal burden  (GtCO2/yr)")
    ax[0].set_title("FIGURE B (i)  removal burden trajectory, calendar year  (median over active scenarios; "
                    "drawn where >=60% of the category's reached scenarios have passed t0)",
                    fontsize=9, loc="left")
    ax[0].legend(fontsize=7); ax[0].set_xlim(2055, 2099); ax[0].grid(alpha=0.15)

    # B2 years since t0
    try:
        cfe = co2fe_traj_by_lag(("C1", "C3"))
    except Exception as e:
        print("co2fe overlay skipped:", e); cfe = {}
    for cat in CATS:
        s = dl[dl.category == cat]
        if s.empty:
            continue
        g = s.groupby("years_since_t0")
        med = g["removal_burden_configmed"].median()
        n = g["scenario"].nunique()
        keep = (n >= max(3, 0.5 * s.scenario.nunique())).values
        x = med.index.values[keep]
        ax[1].plot(x, med.values[keep], color=CC.get(cat, "gray"), lw=2,
                   label=f"{cat} removal burden (n={s.scenario.nunique()})")
        if cat in ("C1", "C3"):
            lo = g["removal_burden_configmed"].quantile(0.16).values[keep]
            hi = g["removal_burden_configmed"].quantile(0.84).values[keep]
            ax[1].fill_between(x, lo, hi, color=CC.get(cat, "gray"), alpha=0.15, lw=0)
            if cat in cfe:
                c = cfe[cat]
                c = c[c.index <= x.max()]
                ax[1].plot(c.index, c.values, color=CC.get(cat, "gray"), lw=1.5, ls="--",
                           label=f"{cat} CO2-fe (causal deconv.)")
    ax[1].set_xlabel("years since t0"); ax[1].set_ylabel("removal burden  (GtCO2/yr)")
    ax[1].set_title("FIGURE B (ii)  removal burden trajectory aligned at t0  (controls for window length; "
                    "bands 16-84% across scenarios for C1, C3)", fontsize=9, loc="left")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.15); ax[1].axvline(0, color="0.6", lw=0.6)
    fig.tight_layout()
    p = os.path.join(FIGDIR, "n2o_stab_timeseries_B.png")
    fig.savefig(p, dpi=130)
    pl.close(fig)
    print(f"saved {p}")
    print(f"  {os.path.join(OUT, 'timeseries_B_removal_burden_trajectories.csv')}")
    return dl


if __name__ == "__main__":
    import sys
    os.makedirs(FIGDIR, exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("a", "both"):
        figure_a()
    if which in ("b", "both"):
        figure_b()
