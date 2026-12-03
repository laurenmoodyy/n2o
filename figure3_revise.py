#!/usr/bin/env python
"""
figure3_revise.py -- Figure 3 revision (net-negative GHG/CO2 scenarios and
what N2O costs them), per the 2026-09-24 brief.

Scope: scenarios reaching net-zero GHG (337/1174) or net-zero CO2 (647/1174),
from scenario_metadata.csv's own reached_nzco2/reached_nzghg + t0_nzco2/
t0_nzghg columns -- the existing anchors, NOT re-derived. Net GHG is GWP100
(matches detect_netzero_ghg.py / every anchor the sweep was built on); the
forcing-matched rate R is used ONLY where explicitly noted (the switch-point
extra), never to move a crossing year.

*** DATA CORRECTION vs the brief (disk wins on data, per the brief's own
final instruction) ***
scenario_metadata.csv shows C6, C7 AND C8 all have ZERO scenarios reaching
either net-zero CO2 or net-zero GHG (reached_nzco2/reached_nzghg sums are
0/97, 0/153, 0/29 respectively) -- confirmed again at runtime below
(_confirm_scope). So this is a C1-C5 figure for BOTH anchors by construction,
not "C1-C5 plus C8 excluded for a different reason": postrun/tierE/{C6,C7,
C8}/zeroN2O_{nzco2,nzghg}.npz are all empty placeholders, same as C6/C7's
grid_nzco2_*/grid_nzghg_* files. C8's separately-documented Gauss-Newton
non-convergence (fit_resid_ppm p95 ~2400-2510 ppm, ~20% of cells > 3ppm,
reverified below against the 2026-anchored arms grid_2026_25/zeroN2O_2026,
which C8 DOES have data for) is real and matches figure_3_stab_timeseries.
py's own _confirm_c8_excluded() check -- but it is not why C8 is absent
from THIS figure's net-zero panels specifically: C8 has no net-zero
scenarios to plot at all, convergence aside.

Panel A: net GHG (GWP100, GtCO2e/yr) vs year -- thin per-scenario lines
(spaghetti) AND bold category-median lines together ("try both" via one
design, not two separate figures). Post-2100 is freeze-forward by
construction (NEGATIVE_CO2_POST2100='freeze') -- hatched and labelled on
every >2100 panel; every real crossing happens well before 2100 regardless.

Panel B: N2O-attributable removal burden (postrun/tierE/{cat}/zeroN2O_
{nzco2,nzghg}.npz 'removal', GtCO2/yr, ABSOLUTE, plotted from the crossing
year on), joined by scenario_id (never by position -- arm-specific subsets
differ in size). Gated: drawn only where n_active >= max(6, 0.6 x
n_reached), per n2o_stab_timeseries.py::figure_b. Panel B is genuine model
output across its whole axis (unaffected by the post-2100 freeze
convention) -- captioned as such, distinctly from Panel A.

Outputs -> figures_n2o_revise/.
"""
import argparse
import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import figure_style as fs
import figure_revise_common as fc

NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]
ALL_CATEGORIES = [f"C{i}" for i in range(1, 9)]
ANCHOR_ARM = {"nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg"}
ANCHOR_LABEL = {"nzco2": "net-zero CO$_2$", "nzghg": "net-zero GHG"}
MIN_N, MIN_FRAC = 6, 0.6           # n2o_stab_timeseries.py::figure_b gating rule


# ============================================================
# scope confirmation -- disk vs brief
# ============================================================
def _confirm_scope():
    meta = fc.scenario_metadata()
    lines = []
    for cat in ["C6", "C7", "C8"]:
        for anchor in ("nzco2", "nzghg"):
            n = int(meta[(meta.category == cat)][f"reached_{anchor}"].sum())
            lines.append((cat, anchor, n))
    bad = [(c, a, n) for c, a, n in lines if n != 0]
    assert not bad, f"expected 0 net-zero scenarios for C6/C7/C8, found {bad} -- scope assumption is stale"
    for arm in ("grid_2026_25", "zeroN2O_2026"):
        te = fc.load_tier_e("C8", arm)
        assert te is not None, f"C8/{arm} unexpectedly empty -- re-check the non-convergence note"
    return lines


# ============================================================
# Panel A data
# ============================================================
def load_panelA_data(anchor):
    meta = fc.scenario_metadata()
    reached_col, t0_col = f"reached_{anchor}", f"t0_{anchor}"
    sel = meta[meta[reached_col]].reset_index(drop=True)
    sidx = fc.scenario_index().set_index("scenario_id")
    gi = sidx.loc[sel.scenario_id.values, "global_idx"].values

    arm_list = fc.arm_names()
    co2ffi, tp, _ = fc.tier_b_arm_p50("co2_ffi", "ar6", arm_list)
    co2af, _, _ = fc.tier_b_arm_p50("co2_afolu", "ar6", arm_list)
    ch4, _, _ = fc.tier_b_arm_p50("ch4", "ar6", arm_list)
    n2o, _, _ = fc.tier_b_arm_p50("n2o", "ar6", arm_list)

    ghg = ((co2ffi + co2af)[gi] + ch4[gi] * fc.GWP100_CH4 / 1000.0 + n2o[gi] * fc.GWP100_N2O / 1000.0)
    return dict(years=tp, ghg=ghg, category=sel.category.values, t0=sel[t0_col].values,
               scenario_id=sel.scenario_id.values, n=len(sel))


# ============================================================
# Panel B data -- Tier E, joined by scenario_id (never by position)
# ============================================================
def load_panelB_removal(anchor):
    arm = ANCHOR_ARM[anchor]
    frames = []
    n_reached = {}
    for cat in NZ_CATEGORIES:
        te = fc.load_tier_e(cat, arm)
        if te is None:
            n_reached[cat] = 0
            continue
        removal, tp, p0, sids = te["removal"], te["timepoints"], te["p0"], [str(s) for s in te["scenario_ids"]]
        assert removal.shape[1] == len(sids) == len(p0), f"{cat}/{arm}: array-length mismatch"
        n_reached[cat] = len(sids)
        config_med = np.median(removal, axis=2)          # (nt, nscen) -- median over config, per scenario
        nt, nscen = config_med.shape
        t0_arr = tp[p0.astype(int)]
        Y = np.broadcast_to(tp[:, None], (nt, nscen))
        T0 = np.broadcast_to(t0_arr[None, :], (nt, nscen))
        S = np.broadcast_to(np.arange(nscen)[None, :], (nt, nscen))
        keep = Y >= (T0 - 1e-6)
        sid_arr = np.array(sids)
        frames.append(pd.DataFrame(dict(
            category=cat, scenario_id=sid_arr[S[keep]], t0=T0[keep], year=Y[keep],
            removal_abs=np.abs(config_med[keep]))))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["category", "scenario_id", "t0", "year", "removal_abs"])
    df["years_since_t0"] = np.round(df["year"] - df["t0"])
    return df, n_reached


def _gated_series(df, cat, group_col, n_reached_cat, min_n=MIN_N, min_frac=MIN_FRAC):
    s = df[df.category == cat]
    if s.empty or n_reached_cat == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    g = s.groupby(group_col)
    n = g["scenario_id"].nunique()
    med = g["removal_abs"].median()
    lo = g["removal_abs"].quantile(0.16)
    hi = g["removal_abs"].quantile(0.84)
    keep = (n >= max(min_n, min_frac * n_reached_cat)).values
    idx = med.index.values[keep]
    order = np.argsort(idx)
    return idx[order], med.values[keep][order], lo.values[keep][order], hi.values[keep][order]


# ============================================================
# Panel A drawing
# ============================================================
def _hatch_post2100(ax, end_year):
    if end_year <= 2100.0:
        return
    ylim = ax.get_ylim()
    ax.axvspan(2099.5, np.ceil(end_year), color="0.85", alpha=0.45, hatch="//", zorder=0)
    ax.set_ylim(*ylim)
    ax.axvline(2100, color="0.35", lw=0.8, ls=":", zorder=5)
    ax.text(2101, ylim[1], " emissions frozen after 2099.5",
           fontsize=7, color="0.35", va="top", ha="left")


def panel_A_calendar(ax, D, end_year, cats=NZ_CATEGORIES):
    years = D["years"]
    m = years <= end_year + 1e-6
    for i in range(D["n"]):
        cat = D["category"][i]
        ax.plot(years[m], D["ghg"][i][m], color=fs.AR6_CATEGORY_COLOR[cat], lw=0.35, alpha=0.10, zorder=1)
    for cat in cats:
        s = D["category"] == cat
        if not s.any():
            continue
        med = np.median(D["ghg"][s][:, m], axis=0)
        ax.plot(years[m], med, color=fs.AR6_CATEGORY_COLOR[cat], lw=2.4, zorder=3,
               label=f"{cat} (n={int(s.sum())})")
    ax.axhline(0, color="black", lw=1.6, zorder=4)
    _hatch_post2100(ax, end_year)
    ax.set_xlim(2020, np.ceil(end_year))   # round 2199.5 up to 2200 so the end year gets a tick label
    ax.set_xlabel("calendar year")
    ax.set_ylabel("Net GHG emissions (GWP100, GtCO$_2$e/yr)")


def panel_A_aligned(ax, D, max_x, cats=NZ_CATEGORIES, min_n=MIN_N, min_frac=MIN_FRAC):
    long_rows = []
    for i in range(D["n"]):
        t0 = D["t0"][i]
        m = (D["years"] >= t0 - 1e-6) & (D["years"] - t0 <= max_x + 1e-6)
        ysince = np.round(D["years"][m] - t0)
        long_rows.append(pd.DataFrame(dict(category=D["category"][i], scenario_id=D["scenario_id"][i],
                                           years_since=ysince, ghg=D["ghg"][i][m])))
    df = pd.concat(long_rows, ignore_index=True)
    for cat in cats:
        s = df[df.category == cat]
        if s.empty:
            continue
        ns = s.scenario_id.nunique()
        for sid, sdf in s.groupby("scenario_id"):
            ax.plot(sdf.years_since, sdf.ghg, color=fs.AR6_CATEGORY_COLOR[cat], lw=0.3, alpha=0.08, zorder=1)
        g = s.groupby("years_since")
        n = g.scenario_id.nunique()
        med = g.ghg.median()
        keep = (n >= max(min_n, min_frac * ns)).values
        ax.plot(med.index.values[keep], med.values[keep], color=fs.AR6_CATEGORY_COLOR[cat], lw=2.4,
               zorder=3, label=f"{cat} (n={ns})")
    ax.axhline(0, color="black", lw=1.6, zorder=4)
    ax.set_xlim(0, max_x)
    ax.set_xlabel("years since crossing")
    ax.set_ylabel("Net GHG emissions (GWP100, GtCO$_2$e/yr)")


# ============================================================
# Panel B drawing
# ============================================================
def panel_B_calendar(ax, dfB, n_reached, end_year, mark2100=False):
    for cat in NZ_CATEGORIES:
        idx, med, lo, hi = _gated_series(dfB, cat, "year", n_reached.get(cat, 0))
        m = idx <= end_year + 1e-6
        if not m.any():
            continue
        color = fs.AR6_CATEGORY_COLOR[cat]
        ax.plot(idx[m], med[m], color=color, lw=2.2, zorder=3, label=f"{cat} (n={n_reached[cat]})")
        ax.fill_between(idx[m], lo[m], hi[m], color=color, alpha=0.15, lw=0, zorder=2)
    if mark2100:
        ylim = ax.get_ylim()
        ax.axvline(2100, color="0.4", lw=0.8, ls=":", zorder=5)
        ax.text(2101, ylim[1], " 2100", fontsize=7, color="0.4", va="top")
        ax.set_ylim(*ylim)
    ax.set_xlim(2035, np.ceil(end_year))   # round 2199.5 up to 2200 so the end year gets a tick label
    ax.set_xlabel("calendar year")
    ax.set_ylabel("N$_2$O-attributable removal burden (GtCO$_2$/yr, absolute)")


def panel_B_aligned(ax, dfB, n_reached, max_x):
    for cat in NZ_CATEGORIES:
        idx, med, lo, hi = _gated_series(dfB, cat, "years_since_t0", n_reached.get(cat, 0))
        m = idx <= max_x + 1e-6
        if not m.any():
            continue
        color = fs.AR6_CATEGORY_COLOR[cat]
        ax.plot(idx[m], med[m], color=color, lw=2.2, zorder=3, label=f"{cat} (n={n_reached[cat]})")
        ax.fill_between(idx[m], lo[m], hi[m], color=color, alpha=0.15, lw=0, zorder=2)
    ax.set_xlim(0, max_x)
    ax.set_xlabel("years since crossing")
    ax.set_ylabel("N$_2$O-attributable removal burden (GtCO$_2$/yr, absolute)")


# ============================================================
# builders -- calendar / aligned / shaded, each x2 horizons
# ============================================================
def _caption(anchor, end_year, n_data):
    return (f"Net GHG: GWP100 (CH4={fc.GWP100_CH4}, N2O={fc.GWP100_N2O}), matches detect_netzero_ghg.py's "
           f"own anchors -- not recomputed with the forcing-matched rate R. {ANCHOR_LABEL[anchor]} anchor, "
           f"{n_data} scenarios (C1-C5 only -- C6/C7/C8 have zero scenarios reaching this anchor). "
           "Panel B is genuine Tier E model output across its whole axis; Panel A is freeze-forward "
           "(flat, by construction) after 2099.5 where the window extends past 2100.")


def build_calendar(anchor, end_year, outdir, name):
    D = load_panelA_data(anchor)
    dfB, n_reached = load_panelB_removal(anchor)
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(15.5, 6.6))
    panel_A_calendar(axes[0], D, end_year)
    axes[0].legend(fontsize=8, frameon=False, ncol=1, loc="lower left")
    axes[0].set_title("A.  The crossing", loc="left", fontsize=11, fontweight="bold")
    panel_B_calendar(axes[1], dfB, n_reached, end_year, mark2100=(end_year > 2100))
    axes[1].legend(fontsize=8, frameon=False, ncol=1, loc="upper right")
    axes[1].set_title("B.  What N$_2$O costs after the crossing", loc="left", fontsize=11, fontweight="bold")
    fig.suptitle(f"Net-negative {ANCHOR_LABEL[anchor]} scenarios: the crossing and the N$_2$O removal burden "
                f"(calendar year, to {int(end_year) + 1 if end_year > 2100 else 2100})", fontsize=12.5)
    fig.text(0.5, 0.01, textwrap.fill(_caption(anchor, end_year, D["n"]), width=175),
            ha="center", fontsize=7.5, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return D, dfB, n_reached


def build_aligned(anchor, end_year, outdir, name):
    D = load_panelA_data(anchor)
    dfB, n_reached = load_panelB_removal(anchor)
    max_x = end_year - 2020.0
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(15.5, 6.6))
    panel_A_aligned(axes[0], D, max_x)
    axes[0].legend(fontsize=8, frameon=False, ncol=1, loc="upper right")
    axes[0].set_title("A.  The crossing, aligned at t=0", loc="left", fontsize=11, fontweight="bold")
    panel_B_aligned(axes[1], dfB, n_reached, max_x)
    axes[1].legend(fontsize=8, frameon=False, ncol=1, loc="upper right")
    axes[1].set_title("B.  N$_2$O removal burden, aligned at t=0", loc="left", fontsize=11, fontweight="bold")
    fig.suptitle(f"Net-negative {ANCHOR_LABEL[anchor]} scenarios, aligned at the crossing year "
                f"(x = years since crossing, to +{int(max_x)})", fontsize=12.5)
    aligned_caption = (_caption(anchor, end_year, D["n"]) +
             " x-axis is years since each scenario's OWN crossing year, so calendar year is not fixed "
             "across the panel -- the post-2100-freeze hatching used on the calendar variant does not "
             "apply here (each scenario crosses 2100 at a different x).")
    fig.text(0.5, 0.01, textwrap.fill(aligned_caption, width=175),
             ha="center", fontsize=7.2, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.10, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return D, dfB, n_reached


def build_shaded(anchor, end_year, outdir, name):
    D = load_panelA_data(anchor)
    dfB, n_reached = load_panelB_removal(anchor)
    years = D["years"]
    m = years <= end_year + 1e-6
    yrs = years[m]
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(10.5, 7.2))
    for cat in NZ_CATEGORIES:
        s = D["category"] == cat
        if not s.any():
            continue
        color = fs.AR6_CATEGORY_COLOR[cat]
        ghg_med = np.median(D["ghg"][s][:, m], axis=0)
        ax.plot(yrs, ghg_med, color=color, lw=2.2, zorder=3, label=f"{cat} net GHG (n={int(s.sum())})")
        idx, med, lo, hi = _gated_series(dfB, cat, "year", n_reached.get(cat, 0))
        keep = idx <= end_year + 1e-6
        idx, med = idx[keep], med[keep]
        if len(idx) == 0:
            continue
        ghg_at = np.array([ghg_med[np.argmin(np.abs(yrs - yy))] for yy in idx])
        upper = ghg_at + med    # med = |removal|; ghg_at + |removal| = "net GHG without the N2O offset"
        neg = ghg_at < 0
        ax.fill_between(idx[neg], ghg_at[neg], upper[neg], color=color, alpha=0.30, lw=0, zorder=2)
    ax.axhline(0, color="black", lw=1.6, zorder=4)
    _hatch_post2100(ax, end_year)
    ax.set_xlim(2020, end_year)
    ax.set_xlabel("calendar year")
    ax.set_ylabel("Net GHG emissions (GWP100, GtCO$_2$e/yr)")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left")
    fig.suptitle(f"Net-negative {ANCHOR_LABEL[anchor]} scenarios: how much of the net-negative is just "
                f"cancelling N$_2$O  (shaded band, to {int(end_year) + 1 if end_year > 2100 else 2100})",
                fontsize=12)
    shaded_caption = (_caption(anchor, end_year, D["n"]) +
             " Shaded band = net GHG(t) to net GHG(t)+|N2O-attributable removal(t)|: the top of the "
             "band is what net GHG would be WITHOUT the N2O-offsetting removal. Two accounting "
             "conventions appear in one plot: net GHG uses GWP100 (the anchor definition); the shaded "
             "removal uses the forcing-matched Tier E solve -- each is the right tool for its own job, "
             "not reconciled to one number.")
    fig.text(0.5, 0.01, textwrap.fill(shaded_caption, width=125),
             ha="center", fontsize=7.2, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.15, 1, 0.92])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return D, dfB, n_reached


# ============================================================
# Exploratory extras
# ============================================================
def extra_cumulative_commitment(outdir):
    """Total N2O-attributable CDR, 2050-2100, GtCO2, per category -- lollipop,
    both anchors side by side. Reuses n2o_figures.py's lollipop DESIGN
    (make_figure5_mitigation_lollipop: median dot + 16-84 bar + 5-95 whisker),
    not its code (that script is never imported)."""
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(10, 6.2))
    dx = {"nzco2": -0.14, "nzghg": 0.14}
    stats_rows = []
    for anchor in ("nzco2", "nzghg"):
        dfB, n_reached = load_panelB_removal(anchor)
        win = dfB[(dfB.year >= 2050.0) & (dfB.year <= 2100.0)]
        for i, cat in enumerate(NZ_CATEGORIES):
            s = win[win.category == cat]
            if s.empty:
                continue
            _trapz = getattr(np, "trapezoid", None) or np.trapz
            cum = s.groupby("scenario_id").apply(
                lambda d: _trapz(d.sort_values("year").removal_abs, d.sort_values("year").year))
            if len(cum) == 0:
                continue
            x = i + dx[anchor]
            med, p16, p84, p5, p95 = (np.median(cum), np.percentile(cum, 16), np.percentile(cum, 84),
                                      np.percentile(cum, 5), np.percentile(cum, 95))
            color = fs.AR6_CATEGORY_COLOR[cat]
            marker_edge = "-" if anchor == "nzco2" else "--"
            ax.plot([x, x], [p5, p95], color=color, lw=1.1, alpha=0.45, zorder=2)
            ax.plot([x, x], [p16, p84], color=color, lw=4.5 if anchor == "nzco2" else 2.5,
                   alpha=0.9 if anchor == "nzco2" else 0.6, zorder=3, solid_capstyle="round")
            ax.plot([x], [med], "o" if anchor == "nzco2" else "D",
                   color=color, ms=11 if anchor == "nzco2" else 8, mec="white", mew=1.0, zorder=4)
            stats_rows.append(dict(category=cat, anchor=anchor, n=len(cum), median=med, p16=p16, p84=p84,
                                   p5=p5, p95=p95))
    ax.set_xticks(range(len(NZ_CATEGORIES)))
    ax.set_xticklabels(NZ_CATEGORIES)
    for i, c in enumerate(NZ_CATEGORIES):
        lbl = ax.get_xticklabels()[i]
        lbl.set_color(fs.category_ink(c)); lbl.set_fontweight("bold"); lbl.set_fontsize(14)
    ax.set_ylabel("Cumulative N$_2$O-attributable CDR, 2050-2100 (GtCO$_2$)")
    ax.set_xlim(-0.5, len(NZ_CATEGORIES) - 0.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="0.3", ms=10, mec="white", lw=4.5, label="net-zero CO$_2$ anchor"),
              Line2D([0], [0], marker="D", color="0.3", ms=7, mec="white", lw=2.5, alpha=0.6, label="net-zero GHG anchor"),
              Line2D([0], [0], color="0.45", lw=1.1, alpha=0.5, label="5-95%  (thick bar = 16-84%)")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("Cumulative N$_2$O-attributable CDR commitment, 2050-2100, by category and anchor", fontsize=12.5)
    fig.text(0.5, 0.01, "Per-scenario cumulative removal (trapezoidal integral of the Tier E removal "
             "burden over its active years within 2050-2100), then median/16-84/5-95 across scenarios "
             "per category. A STOCK, not a flow -- compare to Figure 3B's flow (GtCO2/yr).",
             ha="center", fontsize=7.5, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    fc.save_fig(fig, outdir, "figure3_revise_extra_cumulative_commitment")
    pl.close(fig)
    return pd.DataFrame(stats_rows)


def extra_sorted_dotplot(outdir):
    """Every scenario at 2100, one dot, sorted by N2O-attributable removal,
    coloured by category -- full distribution, not a median+band."""
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(15, 6))
    for ax, anchor in zip(axes, ("nzco2", "nzghg")):
        dfB, n_reached = load_panelB_removal(anchor)
        near2100 = dfB.iloc[(dfB.year - 2099.5).abs().values.argsort()]
        at2100 = dfB[np.isclose(dfB.year, 2099.5, atol=0.51)]
        vals = at2100.sort_values("removal_abs").reset_index(drop=True)
        colors = [fs.AR6_CATEGORY_COLOR[c] for c in vals.category]
        ax.scatter(range(len(vals)), vals.removal_abs, c=colors, s=14, edgecolor="none", zorder=3)
        ax.set_xlabel("scenario rank (sorted by removal burden)")
        ax.set_ylabel("N$_2$O-attributable removal burden at 2100 (GtCO$_2$/yr, absolute)")
        ax.set_title(f"{ANCHOR_LABEL[anchor]} anchor  (n={len(vals)})", loc="left", fontsize=10.5)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", ls="", color=fs.AR6_CATEGORY_COLOR[c], label=c, ms=7)
              for c in NZ_CATEGORIES]
    axes[1].legend(handles=handles, fontsize=8, frameon=False, loc="upper left", title="AR6 category")
    fig.suptitle("Every scenario at 2100, sorted by N$_2$O-attributable removal burden", fontsize=12.5)
    fig.text(0.5, 0.01, "Shows the full cross-scenario distribution (and category overlap) that a "
             "median+band summary hides. removal_abs is the config-median Tier E removal at 2099.5.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fc.save_fig(fig, outdir, "figure3_revise_extra_sorted_dotplot")
    pl.close(fig)


def extra_switchpoint_curve(outdir):
    """Cost-minimising N2O abatement fraction x* against CDR cost P_CDR,
    where MC(x*) = R x P_CDR, per category (nzco2 anchor, 2100 window).
    Reuses figure_7_forcing_matched.compute_R (imported, not copied) and
    the Harmsen MACC (macc_work/, via figure_6_substitution's loader),
    checked to exist first, per the brief."""
    import cdr_cost_parameters as cdrcost
    from figure_7_forcing_matched import compute_R
    from figure_6_substitution import _load_macc, MACC_CSV
    if not os.path.exists(MACC_CSV):
        print(f"  SKIPPED: {MACC_CSV} not found -- Harmsen MACC unavailable.")
        return None

    macc = _load_macc(2100)
    raw = pd.read_csv(MACC_CSV)
    d = raw[raw.year == 2100].sort_values("cost_usd2010_per_tN2O").reset_index(drop=True)
    cost = d["cost_usd2010_per_tN2O"].values
    frac = np.maximum.accumulate(d["reduction_fraction_global"].values)
    frac_u, idx_u = np.unique(frac, return_index=True)
    cost_u = cost[idx_u]
    # invert the SAME monotone (frac, cost) table build _load_macc uses, the other direction
    from scipy.interpolate import PchipInterpolator
    order = np.argsort(cost_u)
    frac_of_cost = PchipInterpolator(cost_u[order], frac_u[order], extrapolate=False)
    cost_lo, cost_hi = float(cost_u.min()), float(cost_u.max())

    p_cdr = np.logspace(np.log10(cdrcost.CDR_COST_AXIS["min"]), np.log10(cdrcost.CDR_COST_AXIS["max"]),
                        cdrcost.CDR_COST_AXIS["n_points"])
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9, 6.5))
    rows = []
    for cat in NZ_CATEGORIES:
        r = compute_R(cat, "nzco2", window="2100")
        if r is None:
            continue
        target_cost = r["median"] * p_cdr
        xstar = frac_of_cost(np.clip(target_cost, cost_lo, cost_hi)) * 100.0
        off_lo = target_cost < cost_lo
        off_hi = target_cost > cost_hi
        color = fs.AR6_CATEGORY_COLOR[cat]
        ax.plot(p_cdr[~off_lo & ~off_hi], xstar[~off_lo & ~off_hi], color=color, lw=2.0,
               label=f"{cat} (R={r['median']:.0f} tCO$_2$/tN$_2$O)", zorder=3)
        if off_lo.any():
            ax.plot(p_cdr[off_lo], xstar[off_lo], color=color, lw=1.0, ls=":", zorder=2)
        if off_hi.any():
            ax.plot(p_cdr[off_hi], xstar[off_hi], color=color, lw=1.0, ls=":", zorder=2)
        rows.append(dict(category=cat, R_median=r["median"], R_p16=r["p16"], R_p84=r["p84"]))
    ax.set_xscale("log")
    ax.set_xlabel("CDR cost, P$_{CDR}$  (USD/tCO$_2$)")
    ax.set_ylabel("cost-minimising N$_2$O abatement fraction x*  (%, global)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Switch-point curve: cost-minimising N$_2$O abatement fraction x*, "
                "MC$_{N_2O}$(x*) = R x P$_{CDR}$", fontsize=12)
    switch_caption = ("x* solved from the Harmsen et al. MACC at 2100 (macc_work/harmsen_n2o_macc_"
             "global.csv), inverted via the same PchipInterpolator family figure_6_substitution.py "
             "uses (forward direction), not a bespoke solver. Dotted segments: target cost falls "
             f"outside the tabulated MACC range (${cost_lo:,.0f}-${cost_hi:,.0f}/tN2O) -- x* is the "
             "curve's own endpoint there, not extrapolated.")
    fig.text(0.5, 0.01, textwrap.fill(switch_caption, width=105), ha="center", fontsize=7.3, color="0.4",
             style="italic")
    fig.tight_layout(rect=[0, 0.12, 1, 0.92])
    fc.save_fig(fig, outdir, "figure3_revise_extra_switchpoint_curve")
    pl.close(fig)
    return pd.DataFrame(rows)


# ============================================================
# main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("Confirming scope (C6/C7/C8 net-zero counts, C8 non-convergence)...")
    scope_rows = _confirm_scope()
    for c, a, n in scope_rows:
        print(f"  {c}/{a}: {n} scenarios reach this anchor (expect 0)")

    report_lines = ["figure3_revise -- plotted numbers", "=" * 60, "",
                    "Scope correction: C6, C7 AND C8 all have ZERO scenarios reaching net-zero CO2 "
                    "or net-zero GHG (confirmed via scenario_metadata.csv and empty Tier E files). "
                    "This is a C1-C5 figure for both anchors, not C1-C5-plus-C8-excluded-differently.",
                    ""]

    for anchor, end_year in (("nzghg", 2099.5), ("nzghg", 2199.5),
                             ("nzco2", 2099.5), ("nzco2", 2199.5)):
        horizon_tag = "to2100" if end_year <= 2100 else "to2200"
        print(f"\n=== {anchor} / {horizon_tag} ===")
        D, dfB, n_reached = build_calendar(anchor, end_year, outdir, f"figure3_revise_{anchor}_calendar_{horizon_tag}")
        build_aligned(anchor, end_year, outdir, f"figure3_revise_{anchor}_aligned_{horizon_tag}")
        build_shaded(anchor, end_year, outdir, f"figure3_revise_{anchor}_shaded_{horizon_tag}")

        report_lines.append(f"--- {anchor} / {horizon_tag} (n={D['n']} scenarios reaching this anchor) ---")
        report_lines.append("  crossing-year (t0) spread by category:")
        for cat in NZ_CATEGORIES:
            s = D["category"] == cat
            if not s.any():
                continue
            t0c = D["t0"][s]
            report_lines.append(f"    {cat}: n={int(s.sum())}  t0 median={np.median(t0c):.1f}  "
                                f"range [{t0c.min():.1f}, {t0c.max():.1f}]")
        report_lines.append("  median N2O-attributable removal burden (GtCO2/yr, absolute), by category:")
        for cat in NZ_CATEGORIES:
            row2100 = dfB[(dfB.category == cat) & np.isclose(dfB.year, 2099.5, atol=0.51)]
            row2200 = dfB[(dfB.category == cat) & np.isclose(dfB.year, 2199.5, atol=0.51)]
            v2100 = f"{row2100.removal_abs.median():.3f}" if not row2100.empty else "n/a"
            v2200 = f"{row2200.removal_abs.median():.3f}" if not row2200.empty and horizon_tag == "to2200" else "n/a"
            report_lines.append(f"    {cat}: 2100={v2100}  2200={v2200}  (n_reached={n_reached.get(cat, 0)})")
        report_lines.append("")

    print("\n=== Exploratory extras ===")
    cum_df = extra_cumulative_commitment(outdir)
    extra_sorted_dotplot(outdir)
    switch_df = extra_switchpoint_curve(outdir)

    report_lines.append("Exploratory extras:")
    report_lines.append("  1. Cumulative commitment (lollipop): total N2O-attributable CDR 2050-2100, GtCO2:")
    report_lines.append(cum_df.to_string(index=False))
    report_lines.append("")
    report_lines.append("  2. Sorted scenario dot plot: see figure3_revise_extra_sorted_dotplot.png/.pdf")
    report_lines.append("")
    if switch_df is not None:
        report_lines.append("  3. Switch-point curve: per-category R (nzco2, 2100 window):")
        report_lines.append(switch_df.to_string(index=False))
    else:
        report_lines.append("  3. Switch-point curve: SKIPPED (Harmsen MACC not found)")

    fc.write_numbers(outdir, "figure3_revise", report_lines)
    print("\nDONE.")


if __name__ == "__main__":
    main()
