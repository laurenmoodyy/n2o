#!/usr/bin/env python
"""
figure_7_forcing_matched.py -- R, the forcing-matched exchange rate, and
everything downstream of it: the cost-ratio contour (Part 1) and the
forcing-matched Figure 3A variants (Part 2).

======================================================================
R -- NOT A METRIC, A MEASUREMENT
======================================================================
    R(cat, anchor, t) = removal(zeroN2O_arm, t) / N2O_abated(zeroN2O_arm, t)

  numerator:   postrun/tierE/{CAT}/{arm}.npz, key 'removal', GtCO2/yr.
  denominator: n2o[ar6] - n2o[arm] from Tier B, MtN2O/yr -- NOT
               postrun/tierA/cum_n2o_abated_Mt.npz (all-NaN, unfilled;
               checked again this session, still true). Emissions are
               config-invariant so this difference is exact, no
               approximation.

Paired per (scenario, config) column before reducing (N2O_abated is
config-invariant, so the same per-scenario denominator applies to every
config of that scenario's column) -- median-of-ratio, not ratio-of-medians,
consistent with this project's established paired-difference discipline.
Tier E's own scenario subset joined to Tier B's global pool BY SCENARIO_ID.

UNIT CONVERSION (printed at runtime, not just asserted here):
    R [tCO2/tN2O] = 1000 x (removal [GtCO2/yr]) / (N2O_abated [MtN2O/yr])
  because GtCO2/yr = 1e9 tCO2/yr, MtN2O/yr = 1e6 tN2O/yr, and
  (1e9 tCO2/yr) / (1e6 tN2O/yr) = 1000 x (Gt/Mt, the raw numeric ratio).
  Equivalently: the raw (Gt/Mt) ratio is itself "kt CO2 per t N2O" --
  multiplying by 1000 converts it to "t CO2 per t N2O".

⚠ R IS NOT THE SAME KIND OF QUANTITY AS GWP100 -- stated once, here, and
repeated on every figure/caption that uses R:
  GWP100 is a PULSE metric -- integrated forcing over 100 years from a
  ONE-TONNE PULSE emission. R is a SUSTAINED-FLOW equivalence -- the
  removal RATE that matches a sustained abatement RATE's forcing
  trajectory, solved directly from the sweep, not derived from a pulse
  response. For a policy that MAINTAINS an abatement level (which is what
  every grid/percentile arm in this sweep actually does), the sustained-
  flow rate is the physically relevant quantity -- this is why R is used
  here, not a caveat that weakens it. No bespoke reconciliation between R
  and GWP100 is constructed. A standard sustained-flow alternative exists
  in the literature (GWP* / CGTP, Allen et al. 2018 and successors) but is
  not computed here -- it requires an emission-RATE-CHANGE formulation
  this sweep's arms don't map onto directly (they are fixed abatement
  fractions from a point in time, not year-on-year rate changes), and
  building that mapping would be exactly the kind of bespoke construction
  this project's standing rule forbids without asking first. GWP100/AR4
  appear on the figures below ONLY as labelled reference lines.

Run: ./.venv/bin/python figure_7_forcing_matched.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import postrun_load as pl_data
import cdr_cost_parameters as cdrcost
from figure_6_substitution import _load_tier_e, _join_by_scenario_id, MACC_CSV, _load_macc

EXCLUDED_CATEGORIES = ["C8"]
NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]
ALL_2026_CATEGORIES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
ZERO_ARM = {"nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg", "2026": "zeroN2O_2026"}
PLATEAU_N_YEARS = 20
HEADLINE_YEAR = 2100.0
GWP100_AR6, GWP100_AR4 = 273.0, 298.0
GWP_N2O = GWP100_AR6              # matches n2o_stab_timeseries.py's own GWP_N2O (dz.GWP["GWP100"]["N2O"] = 273)
GWP_CH4 = 28.4                    # matches n2o_stab_timeseries.py's own GWP_CH4 (dz.GWP["GWP100"]["CH4"])
GT_MT_TO_TCO2_PER_TN2O = 1000.0   # see module docstring


# ============================================================
# R -- the core measurement
# ============================================================
def compute_R(cat, anchor, window="2100"):
    """Returns (R_median, R_p16, R_p84, n_scen) -- tCO2/tN2O, paired per
    (scenario,config), median/16/84 over the pool. window: '2100' (rate at
    the nearest timepoint) or 'plateau' (median rate over the last
    PLATEAU_N_YEARS timepoints, same window removal_burden itself uses)."""
    arm = ZERO_ARM[anchor]
    te = _load_tier_e(cat, arm)
    if te is None:
        return None
    removal, tp, sids_te = te["removal"], te["timepoints"], [str(s) for s in te["scenario_ids"]]

    sidx = pl_data.scenario_index()
    arm_names = pl_data._arm_names()
    data_n2o, grid = pl_data.load_tier_b_raw("n2o")
    assert grid == "timepoints"
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp_full = idxfile["timepoints"].astype(float)
    ar6_i, arm_i = arm_names.index("ar6"), arm_names.index(arm)

    cat_sidx = sidx[sidx.category == cat].set_index("scenario_id")
    gidx_te = np.array([int(cat_sidx.loc[s, "global_idx"]) for s in sids_te])
    n2o_ar6 = data_n2o[gidx_te, ar6_i, :, 2]     # (n_scen, n_tp_full) -- config-invariant, p50 exact
    n2o_arm = data_n2o[gidx_te, arm_i, :, 2]
    n2o_abated_full = n2o_ar6 - n2o_arm           # (n_scen, n_tp_full), MtN2O/yr, aligned to tp_full

    # align tp_full (index.npz) to tp (Tier E's own timepoints) -- both are
    # the sweep's canonical timepoints array, but index explicitly rather
    # than assume identical arrays.
    assert len(tp) == len(tp_full) and np.allclose(tp, tp_full, atol=1e-6), \
        f"{cat}/{arm}: Tier E timepoints != index.npz timepoints -- cannot align"

    if window == "2100":
        ti = int(np.argmin(np.abs(tp - HEADLINE_YEAR)))
        removal_rate = removal[ti]                       # (n_scen, n_cfg) GtCO2/yr
        n2o_rate = n2o_abated_full[:, ti]                 # (n_scen,) MtN2O/yr
    elif window == "plateau":
        removal_rate = np.median(removal[-PLATEAU_N_YEARS:], axis=0)          # (n_scen, n_cfg)
        n2o_rate = np.median(n2o_abated_full[:, -PLATEAU_N_YEARS:], axis=1)   # (n_scen,)
    else:
        raise ValueError(window)

    valid = np.abs(n2o_rate) > 1e-6
    R_col = (removal_rate[valid, :] / n2o_rate[valid, None]) * (-GT_MT_TO_TCO2_PER_TN2O)
    # removal is negative (= removal); N2O_abated is positive (ar6 - arm > 0
    # for a real abatement arm); ratio is negative without the sign flip --
    # R is reported as a positive tCO2-removed-per-tN2O-abated rate.
    R_col = R_col[np.isfinite(R_col)]
    return dict(median=float(np.median(R_col)), p16=float(np.percentile(R_col, 16)),
               p84=float(np.percentile(R_col, 84)), n_scen=int(valid.sum()))


def build_R_table():
    rows = []
    for anchor, cats in (("nzco2", NZ_CATEGORIES), ("nzghg", NZ_CATEGORIES), ("2026", ALL_2026_CATEGORIES)):
        for cat in cats:
            for window in ("2100", "plateau"):
                r = compute_R(cat, anchor, window)
                if r is None:
                    continue
                rows.append(dict(category=cat, anchor=anchor, window=window, **r))
    return pd.DataFrame(rows)


# ============================================================
# PART 1 -- cost-ratio contour
# ============================================================
def build_contour(outdir, R_table, anchor="nzco2", window="2100", cats=None):
    cats = cats or (NZ_CATEGORIES if anchor != "2026" else ALL_2026_CATEGORIES)
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9, 7.5))

    cdr_lo, cdr_hi = cdrcost.CDR_COST_AXIS["min"], cdrcost.CDR_COST_AXIS["max"]
    n = cdrcost.CDR_COST_AXIS["n_points"]
    p_cdr = np.logspace(np.log10(cdr_lo), np.log10(cdr_hi), n)

    sub = R_table[(R_table.anchor == anchor) & (R_table.window == window) & (R_table.category.isin(cats))]
    assert len(sub) > 0, f"no R values for anchor={anchor} window={window}"
    R_med = sub["median"].values
    p_n2o_lo = max(1.0, 0.2 * (R_med.min() * cdr_lo))
    p_n2o_hi = 5.0 * (R_med.max() * cdr_hi)
    p_n2o = np.logspace(np.log10(p_n2o_lo), np.log10(p_n2o_hi), n)

    R_ref = float(np.median(R_med))  # representative R for the FIELD (category lines drawn separately, exactly)
    PC, PN = np.meshgrid(p_cdr, p_n2o)
    ratio = PN / (R_ref * PC)
    log_ratio = np.log10(ratio)
    lim = max(1.0, np.max(np.abs(log_ratio[np.isfinite(log_ratio)])))
    levels = np.linspace(-lim, lim, 21)
    cs = ax.contourf(p_cdr, p_n2o, log_ratio, levels=levels, cmap="RdBu_r", extend="both")
    ax.contour(p_cdr, p_n2o, log_ratio, levels=[0.0], colors="black", linewidths=1.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    cbar = fig.colorbar(cs, ax=ax, pad=0.02)
    cbar.set_label("log$_{10}$(P$_{N_2O}$ / (R x P$_{CDR}$))\n(blue: abatement cheaper -- red: CDR cheaper)")

    # ---- break-even lines, one per category, using each category's OWN measured R ----
    cmap_cat = pl.cm.tab10(np.linspace(0, 1, max(len(cats), 2)))
    breakeven = {}
    for i, cat in enumerate(cats):
        row = sub[sub.category == cat]
        if row.empty:
            continue
        R_cat = float(row["median"].iloc[0])
        y_line = R_cat * p_cdr
        ax.plot(p_cdr, y_line, color=cmap_cat[i], lw=1.6, label=f"{cat} (R={R_cat:.0f})", zorder=5)
        breakeven[cat] = R_cat

    # ---- GWP100 / AR4 reference lines -- subordinate style, clearly labelled ----
    ax.plot(p_cdr, GWP100_AR6 * p_cdr, color="0.15", lw=1.2, ls="--", zorder=4, label=f"GWP100 (AR6)={GWP100_AR6:.0f}")
    ax.plot(p_cdr, GWP100_AR4 * p_cdr, color="0.15", lw=1.2, ls=":", zorder=4, label=f"GWP100 (AR4)={GWP100_AR4:.0f}")

    # ---- CDR cost markers ----
    for label, cost, src in cdrcost.CDR_COST_MARKERS:
        ax.axvline(cost, color="0.5", lw=0.7, ls="-", alpha=0.6, zorder=1)
        ax.text(cost, p_n2o_hi, f" {label}\n ${cost:.0f}", rotation=90, fontsize=6, color="0.4",
               va="top", ha="left")

    # ---- Harmsen MACC overlay, if it exists ----
    macc_status = "not checked"
    try:
        macc = _load_macc(int(HEADLINE_YEAR) if window == "2100" else 2050)
        macc_frac_probe = np.linspace(0.01, macc["max_frac"], 50)
        macc_costs = macc["marginal_cost_of_fraction"](macc_frac_probe)
        lo, hi = float(np.nanmin(macc_costs)), float(np.nanmax(macc_costs))
        ax.axhspan(max(lo, p_n2o_lo), min(hi, p_n2o_hi), color="darkorange", alpha=0.12, zorder=0)
        ax.text(cdr_lo * 1.1, hi, f" Harmsen MACC range ({macc['year']}, 0-{macc['max_frac']*100:.0f}% "
               f"global coverage)", fontsize=6.5, color="darkorange", va="bottom", ha="left")
        macc_status = f"exists, plotted: {macc['year']}, ${lo:,.0f}-${hi:,.0f}/tN2O over 0-{macc['max_frac']*100:.1f}% coverage"
    except FileNotFoundError as e:
        macc_status = f"NOT FOUND: {e}"

    ax.set_xlim(cdr_lo, cdr_hi); ax.set_ylim(p_n2o_lo, p_n2o_hi)
    ax.set_xlabel("CDR cost, P$_{CDR}$ ($/tCO$_2$)")
    ax.set_ylabel("N$_2$O abatement cost, P$_{N_2O}$ ($/tN$_2$O)")
    ax.set_title(f"Cost ratio P$_{{N_2O}}$/(R·P$_{{CDR}}$): {anchor} anchor, {window}", loc="left", fontsize=11)
    ax.legend(fontsize=6.5, frameon=True, loc="upper left", ncol=1)
    fig.suptitle("R is a sustained-flow forcing-matched rate, not a pulse metric like GWP100 -- "
                "GWP100/AR4 shown as reference lines only, not the headline claim", fontsize=8.5, color="0.35")
    p_pdf = os.path.join(outdir, f"figure7_contour_{anchor}_{window}.pdf")
    p_png = os.path.join(outdir, f"figure7_contour_{anchor}_{window}.png")
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p_pdf}\n       {p_png}")
    return breakeven, macc_status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Computing R for every category, anchor, window...")
    R_table = build_R_table()
    print(R_table.to_string())

    print("\nBuilding contour, nzco2/2100 (primary)...")
    breakeven, macc_status = build_contour(args.outdir, R_table, anchor="nzco2", window="2100")
    print(f"  MACC status: {macc_status}")
    print("Building contour variants: 2026/2100, nzco2/plateau...")
    build_contour(args.outdir, R_table, anchor="2026", window="2100")
    build_contour(args.outdir, R_table, anchor="nzco2", window="plateau")

    for label, cost, src in cdrcost.CDR_COST_MARKERS:
        lines = []
        for cat, R_cat in breakeven.items():
            lines.append(f"{cat}: below ${R_cat*cost:,.0f}/tN2O")
        print(f"  at {label} (${cost:.0f}/tCO2): N2O abatement cheaper below " +
             ", ".join(lines))

    txt_path = os.path.join(args.outdir, "figure7_R_numbers.txt")
    R_table.to_csv(os.path.join(args.outdir, "figure7_R_table.csv"), index=False)
    with open(txt_path, "w") as f:
        f.write("figure_7_forcing_matched -- R table\n" + "=" * 60 + "\n\n")
        f.write("R [tCO2/tN2O] = 1000 x removal[GtCO2/yr] / N2O_abated[MtN2O/yr], paired per (scenario,"
               "config), median-of-ratio (not ratio-of-medians).\n")
        f.write("R is a SUSTAINED-FLOW forcing-matched rate, not a pulse metric like GWP100 -- not "
               "directly comparable, shown for reference only.\n\n")
        f.write(R_table.to_string(index=False))
        f.write(f"\n\nGWP100 (AR6) = {GWP100_AR6}, GWP100 (AR4) = {GWP100_AR4}\n")
        f.write(f"\nMACC status (nzco2/2100 build): {macc_status}\n")
        f.write("\nBreak-even P_N2O at each CDR cost marker (nzco2/2100, per-category R):\n")
        for label, cost, src in cdrcost.CDR_COST_MARKERS:
            f.write(f"  {label} (${cost:.0f}/tCO2):\n")
            for cat, R_cat in breakeven.items():
                f.write(f"    {cat}: N2O abatement cheaper below ${R_cat*cost:,.0f}/tN2O\n")
    print(f"\nWrote {txt_path}")

    print("\n" + "=" * 60 + "\nPart 2: forcing-matched Figure 3A variants\n" + "=" * 60)
    build_fig3a_forcing_matched(args.outdir)


# ======================================================================
# PART 2 -- forcing-matched Figure 3A variants
# (additional outputs, alongside n2o_stab_timeseries.py::figure_a --
# that script is never imported or modified)
# ======================================================================
FIG3A_ANCHOR = "2026"    # covers C1-C7 (all real Tier E categories except the excluded C8) --
                          # broader coverage than nzco2/nzghg (C1-C5 only), closer to the
                          # original figure_a's full C1-C8 scope. Stated explicitly per the
                          # "anchor must be stated" requirement.
_ALL_CATS = [f"C{i}" for i in range(1, 9)]
FIG3A_CATS = [c for c in _ALL_CATS if c not in EXCLUDED_CATEGORIES]
R_DENOM_FLOOR_FRAC = 0.02   # mask timepoints where |N2O_abated(t)| < this fraction of its own
                            # 2100 value -- avoids R exploding near t0 where the abated rate is
                            # still ramping from ~0 (a near-zero denominator, not a real effect)


def compute_R_timeseries(cat, anchor=FIG3A_ANCHOR):
    """(tp, R(t)) -- tCO2/tN2O, category's OWN R at every Tier E timepoint
    from Y0 to Y1, median-of-ratio over (scenario,config) pooled, masked
    where the denominator is too small to be meaningful (see
    R_DENOM_FLOOR_FRAC). Returns None if this category has no scenario at
    this anchor."""
    arm = ZERO_ARM[anchor]
    te = _load_tier_e(cat, arm)
    if te is None:
        return None
    removal, tp, sids_te = te["removal"], te["timepoints"], [str(s) for s in te["scenario_ids"]]
    sidx = pl_data.scenario_index()
    arm_names = pl_data._arm_names()
    data_n2o, grid = pl_data.load_tier_b_raw("n2o")
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp_full = idxfile["timepoints"].astype(float)
    ar6_i, arm_i = arm_names.index("ar6"), arm_names.index(arm)
    cat_sidx = sidx[sidx.category == cat].set_index("scenario_id")
    gidx_te = np.array([int(cat_sidx.loc[s, "global_idx"]) for s in sids_te])
    n2o_abated = data_n2o[gidx_te, ar6_i, :, 2] - data_n2o[gidx_te, arm_i, :, 2]   # (n_scen, n_tp) MtN2O/yr

    Y0, Y1 = 2020, 2100
    m = (tp >= Y0 - 1e-6) & (tp <= Y1 + 1e-6)
    tp_m = tp[m]
    removal_m = removal[m]                    # (n_t, n_scen, n_cfg)
    n2o_m = n2o_abated[:, m]                   # (n_scen, n_t)
    i2100 = int(np.argmin(np.abs(tp_m - 2100)))
    denom_floor = R_DENOM_FLOOR_FRAC * np.median(n2o_m[:, i2100])

    R_t = np.full(len(tp_m), np.nan)
    for ti in range(len(tp_m)):
        n2o_rate = n2o_m[:, ti]
        valid = n2o_rate > denom_floor
        if valid.sum() < 3:
            continue
        R_col = (removal_m[ti][valid, :] / n2o_rate[valid, None]) * (-GT_MT_TO_TCO2_PER_TN2O)
        R_col = R_col[np.isfinite(R_col)]
        if len(R_col) > 0:
            R_t[ti] = np.median(R_col)
    return tp_m, R_t


def _load_ar6_emissions_for_fig3a(cat):
    sidx = pl_data.scenario_index()
    arm_names = pl_data._arm_names()
    ar6_i = arm_names.index("ar6")
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp = idxfile["timepoints"].astype(float)
    m = (tp >= 2020 - 1e-6) & (tp <= 2100 - 1e-6)
    yrs = tp[m]
    gi = sidx[sidx.category == cat].global_idx.values
    out = {}
    for var in ("co2_ffi", "co2_afolu", "ch4", "n2o"):
        data, grid = pl_data.load_tier_b_raw(var)
        out[var] = data[gi][:, ar6_i, m, 2]   # (n_scen, n_t), config-invariant p50
    return yrs, out, gi


def build_fig3a_forcing_matched(outdir):
    fs.apply_rcparams() if hasattr(fs, "apply_rcparams") else None
    variants_rows_share = {"gwp100": [], "mixed": [], "co2n2o": []}
    variants_rows_abs = {"gwp100": [], "mixed": [], "co2n2o": []}
    n2o_physical_rows = []
    band_share = {}   # (variant, cat) -> (yrs, lo, hi)

    for cat in FIG3A_CATS:
        out = compute_R_timeseries(cat, FIG3A_ANCHOR)
        yrs_r, R_t = out if out is not None else (None, None)
        yrs, raw, gi = _load_ar6_emissions_for_fig3a(cat)
        co2 = raw["co2_ffi"] + raw["co2_afolu"]
        ch4_co2e = raw["ch4"] * GWP_CH4 / 1000.0   # CH4 stays GWP100 in every variant -- never solved by Tier E
        n2o_mt = raw["n2o"]  # (n_scen, n_t) MtN2O/yr

        if R_t is not None:
            R_on_yrs = np.interp(yrs, yrs_r, R_t, left=np.nan, right=R_t[np.isfinite(R_t)][-1] if np.any(np.isfinite(R_t)) else np.nan)
        else:
            R_on_yrs = np.full(len(yrs), np.nan)
        n2o_Rweighted = n2o_mt * R_on_yrs[None, :] / 1000.0   # MtN2O * (tCO2/tN2O) / 1000 = GtCO2e/yr

        n2o_gwp = n2o_mt * GWP_N2O / 1000.0   # original GWP100 conversion, for the (c) side-by-side comparator

        for tag, ch4_term, n2o_term in (
            ("gwp100", ch4_co2e, n2o_gwp),
            ("mixed", ch4_co2e, n2o_Rweighted),
            ("co2n2o", None, n2o_Rweighted),
        ):
            gross_pos = np.clip(co2, 0, None) + np.clip(n2o_term, 0, None)
            if ch4_term is not None:
                gross_pos = gross_pos + np.clip(ch4_term, 0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(gross_pos > 1e-9, 100.0 * n2o_term / gross_pos, np.nan)
            med_share = np.nanmedian(share, axis=0)
            med_abs = np.nanmedian(n2o_term, axis=0)
            for i, y in enumerate(yrs):
                variants_rows_share[tag].append(dict(category=cat, year=y, share_med=med_share[i]))
                variants_rows_abs[tag].append(dict(category=cat, year=y, n2o_co2e_med=med_abs[i]))
            if cat in ("C1", "C8"):
                band_share[(tag, cat)] = (yrs, np.nanpercentile(share, 16, axis=0), np.nanpercentile(share, 84, axis=0))
        n2o_physical_rows += [dict(category=cat, year=y, n2o_mt_med=float(np.median(n2o_mt[:, i])))
                              for i, y in enumerate(yrs)]

    ds = {tag: pd.DataFrame(rows) for tag, rows in variants_rows_share.items()}
    da = {tag: pd.DataFrame(rows) for tag, rows in variants_rows_abs.items()}
    dphys = pd.DataFrame(n2o_physical_rows)
    for tag in ds:
        ds[tag].to_csv(os.path.join(outdir, f"figure7_fig3A_{tag}_share.csv"), index=False)
        da[tag].to_csv(os.path.join(outdir, f"figure7_fig3A_{tag}_absolute.csv"), index=False)
    dphys.to_csv(os.path.join(outdir, "figure7_fig3A_n2o_physical_mt.csv"), index=False)

    def _three_panel(tag, out_name, title_suffix):
        fig, ax = pl.subplots(3, 1, figsize=(11, 12.5), sharex=True)
        for cat in FIG3A_CATS:
            s = ds[tag][ds[tag].category == cat]
            ax[0].plot(s.year, s.share_med, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), lw=2, label=cat)
            if (tag, cat) in band_share:
                yrs_b, lo, hi = band_share[(tag, cat)]
                ax[0].fill_between(yrs_b, lo, hi, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), alpha=0.18, lw=0)
            a = da[tag][da[tag].category == cat]
            ax[1].plot(a.year, a.n2o_co2e_med, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), lw=2, label=cat)
            p = dphys[dphys.category == cat]
            ax[2].plot(p.year, p.n2o_mt_med, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), lw=2, label=cat)
        ax[0].set_ylabel("N2O % of gross-positive GHG flow")
        ax[0].set_title(f"FIGURE 3A(i), forcing-matched -- {title_suffix}  ({FIG3A_ANCHOR} anchor, category's "
                        "own R(t), 2020-2100; bands 16-84% for C1,C8; masked where N2O_abated(t) is "
                        f"< {R_DENOM_FLOOR_FRAC*100:.0f}% of its 2100 value)", fontsize=9, loc="left")
        ax[0].legend(fontsize=8, ncol=4)
        ax[1].set_ylabel("N2O absolute level (Gt CO2e/yr,\nforcing-matched R(t))")
        ax[1].set_title("FIGURE 3A(ii), forcing-matched -- absolute level moves for TWO reasons now: "
                        "emissions change AND R(t) changes", fontsize=9, loc="left")
        ax[1].set_ylim(bottom=0)   # unchanged from the original: true absolute level, don't autoscale from 0
        ax[2].set_ylabel("N2O physical level\n(Mt N2O/yr, unconverted)")
        ax[2].set_title("FIGURE 3A(iii), NEW -- physical N2O, unconverted -- isolates the emissions-only "
                        "signal from R(t)'s own drift", fontsize=9, loc="left")
        ax[2].set_xlabel("year"); ax[2].set_xlim(2020, 2099)
        ax[2].set_ylim(bottom=0)
        for a_ in ax:
            a_.grid(alpha=0.15)
        fig.tight_layout()
        p = os.path.join(outdir, out_name)
        fig.savefig(p, dpi=130)
        pl.close(fig)
        print(f"  saved {p}")

    print("Building variant (a) mixed (N2O@R, CH4@GWP100, CO2@1)...")
    _three_panel("mixed", "figure7_fig3A_mixed.png", "(a) mixed: N2O at R(t), CH4 at GWP100=28.4, CO2 at 1")
    print("Building variant (b) CO2+N2O only (CH4 dropped from denominator)...")
    _three_panel("co2n2o", "figure7_fig3A_co2n2o_only.png", "(b) CO2+N2O only: CH4 dropped from the denominator entirely")

    print("Building variant (c) side-by-side (GWP100 vs mixed)...")
    fig, ax = pl.subplots(2, 2, figsize=(15, 9), sharex=True)
    for col, tag, label in ((0, "gwp100", "GWP100 (fixed 273)"), (1, "mixed", "forcing-matched (R(t))")):
        for cat in FIG3A_CATS:
            s = ds[tag][ds[tag].category == cat]
            ax[0, col].plot(s.year, s.share_med, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), lw=2, label=cat)
            if (tag, cat) in band_share:
                yrs_b, lo, hi = band_share[(tag, cat)]
                ax[0, col].fill_between(yrs_b, lo, hi, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), alpha=0.18, lw=0)
            a = da[tag][da[tag].category == cat]
            ax[1, col].plot(a.year, a.n2o_co2e_med, color=fs.AR6_CATEGORY_COLOR.get(cat, "gray"), lw=2, label=cat)
        ax[0, col].set_title(f"{label}: N2O % of gross-positive GHG flow", fontsize=9, loc="left")
        ax[1, col].set_title(f"{label}: N2O absolute level (Gt CO2e/yr)", fontsize=9, loc="left")
        ax[1, col].set_ylim(bottom=0)
        ax[1, col].set_xlabel("year"); ax[1, col].set_xlim(2020, 2099)
    ax[0, 0].legend(fontsize=7, ncol=4)
    ax[0, 0].set_ylabel("N2O % share"); ax[1, 0].set_ylabel("N2O abs. (GtCO2e/yr)")
    for a_ in ax.flat:
        a_.grid(alpha=0.15)
    fig.suptitle(f"(c) side-by-side: GWP100=273 (fixed) vs forcing-matched R(t) ({FIG3A_ANCHOR} anchor, "
                f"category's own R)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(outdir, "figure7_fig3A_side_by_side.png")
    fig.savefig(p, dpi=130)
    pl.close(fig)
    print(f"  saved {p}")

    # ---- how much does the share move? ----
    # years are on the timepoints grid (X.5, e.g. 2050.5) -- match nearest,
    # not exact equality against a bare integer year.
    shift_report = []
    for cat in FIG3A_CATS:
        g = ds["gwp100"][ds["gwp100"].category == cat].set_index("year").share_med.sort_index()
        r = ds["mixed"][ds["mixed"].category == cat].set_index("year").share_med.sort_index()
        for y in (2050, 2075, 2099):
            if g.empty or r.empty:
                continue
            gy = g.index[np.argmin(np.abs(g.index.values - y))]
            ry = r.index[np.argmin(np.abs(r.index.values - y))]
            if abs(gy - y) < 1.0 and abs(ry - y) < 1.0:
                shift_report.append(dict(category=cat, year=y, gwp100_share=g.loc[gy], forcing_matched_share=r.loc[ry],
                                         diff_pct_points=r.loc[ry] - g.loc[gy]))
    shift_df = pd.DataFrame(shift_report)
    print("\nShare shift, GWP100 vs forcing-matched (percentage points):")
    print(shift_df.to_string(index=False))
    shift_df.to_csv(os.path.join(outdir, "figure7_fig3A_share_shift.csv"), index=False)
    return shift_df


if __name__ == "__main__":
    main()
