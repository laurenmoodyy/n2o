#!/usr/bin/env python
"""
figure1_revise.py -- Figure 1 revision, per the 2026-09-24 brief.

Panel A: n2o_figures.py::make_figure1's layout (one panel, right-edge
5-95%/25-75% box-whisker, pre-policy grey span, dashed 2026.5 line,
axhline(100)/axhline(0)), but the LINES are the eight AR6 categories
(fs.AR6_CATEGORY_COLOR) instead of the three gases, plotted for N2O only.
Source: Tier B 'ar6' arm, p50 column (config-invariant for emissions,
reconfirmed here, not assumed -- figure_revise_common.tier_b_arm_p50 asserts
it). Ends at 2099.5, exactly like n2o_figures.py / figure_1_harmonised.py,
so the box-whisker keeps meaning "2099.5 spread".

Panel B: n2o_figures.py::make_figure6_n2o_vs_co2's question (N2O mitigation
vs CO2 mitigation) but per-SCENARIO (n=1174), not per-category median --
x = % N2O reduction 2025.5->2099.5, y = % CO2 (FFI+AFOLU) reduction, both
relative to the SAME 2025.5 baseline Panel A uses. CO2 reduction is not
clipped at 100% (net-negative scenarios read >100%, which is real).

Five Panel-B variants (scatter / 3 fried-egg treatments / kde+points), all
sharing one xlim/ylim so they are visually comparable. KDE: scipy.stats.
gaussian_kde, Scott's rule (its default bw_method), per the brief's
"do not hand-roll a density estimator."

Outputs -> figures_n2o_revise/, PDF+PNG+companion numbers file per variant,
plus the two combined figures.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, to_rgb

import figure_style as fs
import figure_revise_common as fc

CATS = [f"C{i}" for i in range(1, 9)]
END_YEAR = 2099.5          # matches n2o_figures.py / figure_1_harmonised.py -- "2099.5 spread"
REF_YEAR = 2025.5
BOX_X_OFFSETS = {c: 4 + 7 * i for i, c in enumerate(CATS)}   # spacing 7, same step the originals used
BOX_W = 1.0

_CAT_DESC = {
    "C1": "1.5°C at >50%, no/limited overshoot", "C2": "1.5°C at >50%, high overshoot",
    "C3": "2°C at >67%", "C4": "2°C at >50%", "C5": "2.5°C at >50%",
    "C6": "3°C at >50%", "C7": "4°C at >50%", "C8": "exceed 4°C at >=50%",
}


# ============================================================
# Data loading
# ============================================================
def load_data():
    sidx = fc.scenario_index()
    arm_list = fc.arm_names()
    n2o_p50, tp, grid = fc.tier_b_arm_p50("n2o", "ar6", arm_list)
    co2ffi_p50, _, _ = fc.tier_b_arm_p50("co2_ffi", "ar6", arm_list)
    co2af_p50, _, _ = fc.tier_b_arm_p50("co2_afolu", "ar6", arm_list)
    assert grid == "timepoints"
    mask = tp <= END_YEAR + 1e-6
    years = tp[mask]
    n2o = n2o_p50[:, mask]
    co2 = (co2ffi_p50 + co2af_p50)[:, mask]

    ref_idx = int(np.argmin(np.abs(years - REF_YEAR)))
    end_idx = len(years) - 1
    assert abs(years[end_idx] - END_YEAR) < 1e-6

    by_cat = {}
    for cat in CATS:
        gi = sidx[sidx.category == cat].global_idx.values
        assert len(gi) > 0
        n2o_cat = n2o[gi]
        ref = np.median(n2o_cat[:, ref_idx])
        by_cat[cat] = dict(pct=n2o_cat / ref * 100.0, n=len(gi))

    reduction_n2o = -(n2o[:, end_idx] / n2o[:, ref_idx] - 1.0) * 100.0
    reduction_co2 = -(co2[:, end_idx] / co2[:, ref_idx] - 1.0) * 100.0
    category = sidx["category"].values

    return dict(years=years, ref_idx=ref_idx, end_idx=end_idx, by_cat=by_cat,
               reduction_n2o=reduction_n2o, reduction_co2=reduction_co2, category=category,
               n_total=len(sidx))


# ============================================================
# PANEL A
# ============================================================
def _endpoint_label(ax, x_box, y_text, cat, color, fontsize=7.5):
    ax.text(x_box, y_text, cat, ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold", color=color, clip_on=False)


def _panel_A_ylim(by_cat):
    lo, hi = np.inf, -np.inf
    for cat in CATS:
        pct = by_cat[cat]["pct"]
        lo = min(lo, float(np.percentile(pct, 5, axis=0).min()))
        hi = max(hi, float(np.percentile(pct, 95, axis=0).max()))
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def panel_A(ax, D, with_ci):
    years, end_idx = D["years"], D["end_idx"]
    ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
    ylim = _panel_A_ylim(D["by_cat"])
    for cat in CATS:
        pct = D["by_cat"][cat]["pct"]
        color = fs.AR6_CATEGORY_COLOR[cat]
        med = np.median(pct, axis=0)
        ax.plot(years, med, color=color, lw=2, zorder=3, label=f"{cat} (n={D['by_cat'][cat]['n']})")
        if with_ci:
            ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                            color=color, alpha=0.14, lw=0, zorder=2)
        end_vals = pct[:, end_idx]
        p5, p95 = np.percentile(end_vals, [5, 95])
        p25, p75 = np.percentile(end_vals, [25, 75])
        center_v = np.median(end_vals)
        x = years[end_idx] + BOX_X_OFFSETS[cat]
        ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
        ax.fill_betweenx([p25, p75], x - BOX_W, x + BOX_W, color=color, alpha=0.65, clip_on=False)
        ax.plot([x - BOX_W, x + BOX_W], [center_v, center_v], color="black", lw=1.8, clip_on=False)
        ax.plot([years[end_idx]], [med[end_idx]], marker="o", color=color, ms=4.5, mec="white",
               mew=0.5, zorder=5, clip_on=False)
        _endpoint_label(ax, x, p95 + 2, cat, color)
    ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
    ax.axhline(0, color="lightgrey", lw=0.9)
    ax.axvline(2026.5, color="k", ls="--", lw=0.7)
    ax.set_xlim(2020, years.max())
    ax.set_ylim(*ylim)
    ax.set_xlabel("Year")
    ax.set_ylabel("N$_2$O emissions, % of 2025 level (category median)")
    ax.set_title("A.  N$_2$O emissions by AR6 category", loc="left", fontsize=11, fontweight="bold")


def build_panel_A_standalone(D, with_ci, outdir, name):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9.5, 6.5))
    panel_A(ax, D, with_ci)
    ci_note = " with 5-95% bands" if with_ci else ""
    fig.suptitle(f"N$_2$O emissions by AR6 category{ci_note} -- median across each category's scenarios\n"
                f"(Tier B, ar6 arm, config-invariant; box-whisker at right = 2099.5 spread, "
                f"5-95% whisker / 25-75% box / median centre line; grey = pre-policy_start; "
                f"n={D['n_total']} scenarios)", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


# ============================================================
# PANEL A -- v2, per 2026-09-24 follow-up feedback:
#   - drop the grey pre-2026.5 span / dashed 2026.5 line (Panel A has no
#     policy divergence to mark -- it's the same convention borrowed from
#     Figure 2, but nothing actually diverges here; the real "all lines
#     cross" point is 2025.5, the normalisation anchor, not 2026.5)
#   - start the x-axis at 2025 instead of 2020
#   - box-whiskers pulled much closer together (tighter x-offsets + width)
#   - box-whisker is now optional (with_box=False drops it entirely)
# median (not mean) kept throughout, per the same feedback discussion.
# ============================================================
START_YEAR_V2 = 2025.0
BOX_X_OFFSETS_V2 = {c: 3.0 + 3.0 * i for i, c in enumerate(CATS)}   # was 4..53 step 7; now 3..24 step 3
BOX_W_V2 = 0.8


def panel_A_v2(ax, D, with_ci, with_box):
    years, end_idx = D["years"], D["end_idx"]
    ylim = _panel_A_ylim(D["by_cat"])
    for cat in CATS:
        pct = D["by_cat"][cat]["pct"]
        color = fs.AR6_CATEGORY_COLOR[cat]
        med = np.median(pct, axis=0)
        ax.plot(years, med, color=color, lw=2, zorder=3, label=f"{cat} (n={D['by_cat'][cat]['n']})")
        if with_ci:
            ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                            color=color, alpha=0.14, lw=0, zorder=2)
        if with_box:
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals)
            x = years[end_idx] + BOX_X_OFFSETS_V2[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - BOX_W_V2, x + BOX_W_V2, color=color, alpha=0.65, clip_on=False)
            ax.plot([x - BOX_W_V2, x + BOX_W_V2], [center_v, center_v], color="black", lw=1.8, clip_on=False)
            ax.plot([years[end_idx]], [med[end_idx]], marker="o", color=color, ms=4.5, mec="white",
                   mew=0.5, zorder=5, clip_on=False)
            _endpoint_label(ax, x, p95 + 2, cat, color, fontsize=6.8)
        else:
            ax.annotate(cat, (years[end_idx], med[end_idx]), xytext=(4, 0), textcoords="offset points",
                       fontsize=8, fontweight="bold", color=color, va="center", clip_on=False)
    ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
    ax.axhline(0, color="lightgrey", lw=0.9)
    ax.set_xlim(START_YEAR_V2, years.max() + (BOX_X_OFFSETS_V2["C8"] + BOX_W_V2 + 2 if with_box else 3))
    ax.set_ylim(*ylim)
    ax.set_xlabel("Year")
    ax.set_ylabel("N$_2$O emissions, % of 2025 level (category median)")
    box_note = "" if with_box else ", box-whisker omitted"
    ax.set_title(f"A.  N$_2$O emissions by AR6 category{box_note}", loc="left", fontsize=11, fontweight="bold")


def build_panel_A_v2_standalone(D, with_ci, with_box, outdir, name):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9.5, 6.5))
    panel_A_v2(ax, D, with_ci, with_box)
    ci_note = " with 5-95% bands" if with_ci else ""
    box_note = "; box-whisker at right = 2099.5 spread (5-95%/25-75%/median)" if with_box else ""
    fig.suptitle(f"N$_2$O emissions by AR6 category{ci_note} -- median across each category's scenarios\n"
                f"(Tier B, ar6 arm, config-invariant{box_note}; n={D['n_total']} scenarios; "
                f"v2: starts 2025, no pre-2026.5 shading -- see chat)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


# ============================================================
# PANEL A -- v3, per 2026-09-24 second follow-up:
#   - box-whisker variant: the axis/gridlines are now visibly CUT OFF at
#     2100 (spine bounded to [start,2100], ticks stop at 2100, the box
#     region is painted white so gridlines don't run through it) -- boxes
#     read as sitting in plain margin space, not a continuation of the
#     time series.
#   - shorter/larger axis labels ("N2O emissions (% of 2025 level)").
#   - a real legend (2 cols x 4 rows, bigger font, no title) -- was
#     inline per-line/per-box text labels only.
# ============================================================
def panel_A_v3(ax, D, with_ci, with_box):
    years, end_idx = D["years"], D["end_idx"]
    ylim = _panel_A_ylim(D["by_cat"])
    meds = {}
    for cat in CATS:
        pct = D["by_cat"][cat]["pct"]
        color = fs.AR6_CATEGORY_COLOR[cat]
        med = np.median(pct, axis=0)
        meds[cat] = med
        ax.plot(years, med, color=color, lw=2, zorder=3, label=f"{cat}  (n={D['by_cat'][cat]['n']})")
        if with_ci:
            ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                            color=color, alpha=0.14, lw=0, zorder=2)

    ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7, zorder=1)
    ax.axhline(0, color="lightgrey", lw=0.9, zorder=1)

    if with_box:
        box_start = 2100.0
        box_area_end = box_start + BOX_X_OFFSETS_V2["C8"] + BOX_W_V2 + 2.0
        # paint the box margin white FIRST so the y-gridlines (which span the
        # full xlim) don't run through it -- the boxes then read as sitting
        # in plain white space, not a continuation of the chart.
        ax.axvspan(box_start, box_area_end, color="white", zorder=2, lw=0)
        for cat in CATS:
            pct = D["by_cat"][cat]["pct"]
            color = fs.AR6_CATEGORY_COLOR[cat]
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals)
            x = box_start + BOX_X_OFFSETS_V2[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, zorder=5, clip_on=False)
            ax.fill_betweenx([p25, p75], x - BOX_W_V2, x + BOX_W_V2, color=color, alpha=0.65,
                            zorder=5, clip_on=False)
            ax.plot([x - BOX_W_V2, x + BOX_W_V2], [center_v, center_v], color="black", lw=1.8,
                   zorder=6, clip_on=False)
            ax.plot([years[end_idx]], [meds[cat][end_idx]], marker="o", color=color, ms=4.5,
                   mec="white", mew=0.5, zorder=6, clip_on=False)
        ax.set_xlim(START_YEAR_V2, box_area_end)
        ax.set_xticks([2025, 2050, 2075, 2100])
        ax.spines["bottom"].set_bounds(START_YEAR_V2, 2100.0)
    else:
        for cat in CATS:
            ax.annotate(cat, (years[end_idx], meds[cat][end_idx]), xytext=(4, 0),
                       textcoords="offset points", fontsize=8, fontweight="bold",
                       color=fs.AR6_CATEGORY_COLOR[cat], va="center", clip_on=False)
        ax.set_xlim(START_YEAR_V2, years.max() + 3)
        ax.set_xticks([2025, 2050, 2075, 2100])

    ax.set_ylim(*ylim)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("N$_2$O emissions (% of 2025 level)", fontsize=12.5)
    ax.legend(loc="lower left", ncol=2, fontsize=10.5, frameon=False, handlelength=1.6,
             labelspacing=0.45, columnspacing=1.1)
    box_note = "" if with_box else ", box-whisker omitted"
    ax.set_title(f"A.  N$_2$O Emissions by AR6 Category{box_note}", loc="left", fontsize=12, fontweight="bold")


def build_panel_A_v3_standalone(D, with_ci, with_box, outdir, name):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9.5, 6.5))
    panel_A_v3(ax, D, with_ci, with_box)
    ci_note = " with 5-95% bands" if with_ci else ""
    box_note = "; box-whisker at right = 2099.5 spread, axis cut off at 2100" if with_box else ""
    fig.suptitle(f"N$_2$O emissions by AR6 category{ci_note} -- median across each category's scenarios\n"
                f"(Tier B, ar6 arm, config-invariant{box_note}; n={D['n_total']} scenarios; v3)",
                fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


# ============================================================
# PANEL A -- v4, per 2026-09-24 third follow-up:
#   - legend removed again; back to per-box "C1".."C8" colour-matched text
#     labels directly above each box-whisker (as in v1/v2), since a legend
#     next to 8 already-colour-coded boxes was redundant.
#   - y-axis floor forced to exactly 0 (was -12.3, an artefact of the 8%
#     padding _panel_A_ylim adds below the lowest 5th-percentile band).
#   - category median lines drawn a bit bolder (lw 2.0 -> 2.6).
# ============================================================
def panel_A_v4(ax, D, with_ci, with_box):
    years, end_idx = D["years"], D["end_idx"]
    ylim = _panel_A_ylim(D["by_cat"])
    meds = {}
    for cat in CATS:
        pct = D["by_cat"][cat]["pct"]
        color = fs.AR6_CATEGORY_COLOR[cat]
        med = np.median(pct, axis=0)
        meds[cat] = med
        ax.plot(years, med, color=color, lw=2.6, zorder=3)
        if with_ci:
            ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                            color=color, alpha=0.14, lw=0, zorder=2)

    ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7, zorder=1)
    ax.axhline(0, color="lightgrey", lw=0.9, zorder=1)

    if with_box:
        box_start = 2100.0
        box_area_end = box_start + BOX_X_OFFSETS_V2["C8"] + BOX_W_V2 + 2.0
        ax.axvspan(box_start, box_area_end, color="white", zorder=2, lw=0)
        for cat in CATS:
            pct = D["by_cat"][cat]["pct"]
            color = fs.AR6_CATEGORY_COLOR[cat]
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals)
            x = box_start + BOX_X_OFFSETS_V2[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, zorder=5, clip_on=False)
            ax.fill_betweenx([p25, p75], x - BOX_W_V2, x + BOX_W_V2, color=color, alpha=0.65,
                            zorder=5, clip_on=False)
            ax.plot([x - BOX_W_V2, x + BOX_W_V2], [center_v, center_v], color="black", lw=1.8,
                   zorder=6, clip_on=False)
            ax.plot([years[end_idx]], [meds[cat][end_idx]], marker="o", color=color, ms=4.5,
                   mec="white", mew=0.5, zorder=6, clip_on=False)
            _endpoint_label(ax, x, p95 + 2, cat, color, fontsize=8)
        ax.set_xlim(START_YEAR_V2, box_area_end)
        ax.set_xticks([2025, 2050, 2075, 2100])
        ax.spines["bottom"].set_bounds(START_YEAR_V2, 2100.0)
    else:
        for cat in CATS:
            ax.annotate(cat, (years[end_idx], meds[cat][end_idx]), xytext=(4, 0),
                       textcoords="offset points", fontsize=8, fontweight="bold",
                       color=fs.AR6_CATEGORY_COLOR[cat], va="center", clip_on=False)
        ax.set_xlim(START_YEAR_V2, years.max() + 3)
        ax.set_xticks([2025, 2050, 2075, 2100])

    ax.set_ylim(0, ylim[1])
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("N$_2$O emissions (% of 2025 level)", fontsize=12.5)
    box_note = "" if with_box else ", box-whisker omitted"
    ax.set_title(f"A.  N$_2$O Emissions by AR6 Category{box_note}", loc="left", fontsize=12, fontweight="bold")


def build_panel_A_v4_standalone(D, with_ci, with_box, outdir, name):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9.5, 6.5))
    panel_A_v4(ax, D, with_ci, with_box)
    ci_note = " with 5-95% bands" if with_ci else ""
    box_note = "; box-whisker at right = 2099.5 spread, axis cut off at 2100" if with_box else ""
    fig.suptitle(f"N$_2$O emissions by AR6 category{ci_note} -- median across each category's scenarios\n"
                f"(Tier B, ar6 arm, config-invariant{box_note}; n={D['n_total']} scenarios; v4)",
                fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


# ============================================================
# PANEL B
# ============================================================
XLIM = (-135.0, 100.0)   # N2O reduction axis, padded around the pooled range (-121, +75)
YLIM = (-160.0, 185.0)   # CO2 reduction axis, padded around the pooled range (-149, +170)


def _panel_B_frame(ax):
    ax.axhline(100.0, color="0.25", lw=1.1, ls="--", zorder=1)
    ax.text(XLIM[0] + 3, 103, "100% CO$_2$ reduction (net-zero FFI+AFOLU) -- beyond this, net-negative",
           fontsize=7, color="0.3", va="bottom")
    ax.axhline(0.0, color="0.6", lw=0.7, zorder=1)
    ax.axvline(0.0, color="0.6", lw=0.7, zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("N$_2$O emissions reduction, 2025.5 $\\to$ 2099.5  (%,  baseline = scenario's own 2025.5)")
    ax.set_ylabel("CO$_2$ (FFI+AFOLU) emissions reduction, 2025.5 $\\to$ 2099.5  (%,  same baseline)")


def _cat_legend(ax, **kw):
    handles = [Line2D([0], [0], marker="o", ls="", color=fs.AR6_CATEGORY_COLOR[c], label=c, ms=7)
              for c in CATS]
    opts = dict(fontsize=7.5, frameon=False, ncol=4, loc="lower right", title="AR6 category", title_fontsize=8)
    opts.update(kw)
    ax.legend(handles=handles, **opts)


def panel_B_scatter(ax, D, cats=None):
    cats = cats or CATS
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in cats:
        s = cat == c
        ax.scatter(x[s], y[s], s=10, color=fs.AR6_CATEGORY_COLOR[c], alpha=0.55,
                  edgecolor="none", zorder=3, label=c)
    _panel_B_frame(ax)
    ax.set_title("B.  N$_2$O reduction vs CO$_2$ reduction by 2100  (plain scatter, all "
                f"{D['n_total']} scenarios)", loc="left", fontsize=11, fontweight="bold")


def _egg_cmap(color):
    r, g, b = to_rgb(color)
    return LinearSegmentedColormap.from_list("egg", [(r, g, b, 0.0), (r, g, b, 1.0)])


def _fried_egg(ax, x, y, color, levels_frac=(0.12, 0.3, 0.5, 0.7, 0.9), alpha=0.6, lw=0.0, outline_only=False):
    XX, YY, ZZ, _ = fc.kde_grid(x, y, XLIM, YLIM, n=130)
    Zn = ZZ / ZZ.max()
    if outline_only:
        ax.contour(XX, YY, Zn, levels=[levels_frac[0]], colors=[color], linewidths=1.3, zorder=2)
        return
    cmap = _egg_cmap(color)
    levels = list(levels_frac) + [1.0]
    ax.contourf(XX, YY, Zn, levels=levels, cmap=cmap, alpha=alpha, zorder=2)
    ax.contour(XX, YY, Zn, levels=[levels_frac[0]], colors=[color], linewidths=0.6, alpha=0.9, zorder=2)


def panel_B_friedegg_all(ax, D):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        _fried_egg(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c], alpha=0.45)
    _panel_B_frame(ax)
    _cat_legend(ax)
    ax.set_title("B.  N$_2$O vs CO$_2$ reduction -- 2D KDE per category, nested filled contours, "
                "all 8 alpha-blended", loc="left", fontsize=11, fontweight="bold")


# ------------------------------------------------------------------
# v2 fried egg: just two contours per category, the standard 50%/90%
# HIGHEST-DENSITY REGION convention (the region containing 50%/90% of that
# category's probability mass -- corner.py / seaborn kdeplot's own
# construction, via figure_revise_common.hdi_thresholds), not a fraction-
# of-peak-density threshold. Same hue per category, two alphas: the 50%
# core drawn darker (higher alpha), the 90% shell lighter (lower alpha) --
# per the 2026-09-24 follow-up feedback.
# ------------------------------------------------------------------
def _fried_egg_hdi(ax, x, y, color, levels=(0.5, 0.9), alpha_core=0.75, alpha_shell=0.32, edge=True):
    XX, YY, ZZ, _ = fc.kde_grid(x, y, XLIM, YLIM, n=150)
    thresh_50, thresh_90 = fc.hdi_thresholds(ZZ, XLIM, YLIM, levels=levels)
    zmax = float(ZZ.max())
    if thresh_90 >= thresh_50:   # degenerate (very few points) -- skip rather than draw garbage
        return
    ax.contourf(XX, YY, ZZ, levels=[thresh_90, thresh_50], colors=[color], alpha=alpha_shell, zorder=2)
    ax.contourf(XX, YY, ZZ, levels=[thresh_50, zmax], colors=[color], alpha=alpha_core, zorder=2)
    if edge:
        ax.contour(XX, YY, ZZ, levels=[thresh_90], colors=[color], linewidths=0.7, alpha=0.9, zorder=2)


def panel_B_friedegg_all_v2(ax, D):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        _fried_egg_hdi(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c])
    _panel_B_frame(ax)
    _cat_legend(ax)
    ax.set_title("B.  N$_2$O vs CO$_2$ reduction -- 2D KDE per category, 50%/90% highest-density "
                "regions, all 8", loc="left", fontsize=11, fontweight="bold")


# ------------------------------------------------------------------
# Panel B -- v3: shorter/larger axis labels + shorter title, and the
# dashed net-zero-CO2 line relabelled from a full sentence to a short
# "Net-Negative CO2 Emissions ^" tag right above the line.
# ------------------------------------------------------------------
def _panel_B_frame_v3(ax, arrow_fontsize=9):
    ax.axhline(100.0, color="0.25", lw=1.1, ls="--", zorder=1)
    ax.text(XLIM[0] + 3, 102, "Net-Negative CO$_2$ Emissions $\\uparrow$", fontsize=arrow_fontsize,
           color="0.25", va="bottom", fontweight="bold")
    ax.axhline(0.0, color="0.6", lw=0.7, zorder=1)
    ax.axvline(0.0, color="0.6", lw=0.7, zorder=1)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xlabel("N$_2$O emissions reduction 2025-2100 (%)", fontsize=12.5)
    ax.set_ylabel("CO$_2$ emissions reduction 2025-2100 (%)", fontsize=12.5)


def panel_B_friedegg_all_v3(ax, D, show_legend=True):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        _fried_egg_hdi(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c])
    _panel_B_frame_v3(ax)
    if show_legend:
        _cat_legend(ax, title=None, ncol=2, fontsize=10.5)
    ax.set_title("B.  N$_2$O vs CO$_2$ Emissions Reduction", loc="left", fontsize=12, fontweight="bold")


# ------------------------------------------------------------------
# Panel B -- v4: drop the legend, label each fried egg directly on the
# plot instead (same "C1".."C8" text as the Panel A box-whisker labels,
# colour-matched), placed at that category's OWN KDE peak (mode) with a
# white outline for legibility against the busy overlap. Title gets the
# "(2100)" the brief asked for; the net-negative arrow text is bigger.
# ------------------------------------------------------------------
def panel_B_friedegg_all_v4(ax, D):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    peak_xy = {}
    for c in CATS:
        s = cat == c
        _fried_egg_hdi(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c])
        XX, YY, ZZ, _ = fc.kde_grid(x[s], y[s], XLIM, YLIM, n=150)
        iy, ix = np.unravel_index(np.argmax(ZZ), ZZ.shape)
        peak_xy[c] = (float(XX[iy, ix]), float(YY[iy, ix]))
    _panel_B_frame_v3(ax, arrow_fontsize=11)
    for c in CATS:
        xpk, ypk = peak_xy[c]
        ax.text(xpk, ypk, c, fontsize=11, fontweight="bold", color=fs.category_ink(c),
               ha="center", va="center", zorder=10,
               path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    ax.set_title("B.  N$_2$O vs CO$_2$ Emissions Reduction (2100)", loc="left", fontsize=12, fontweight="bold")


# ------------------------------------------------------------------
# Panel B -- v5: manual label offsets, per 2026-09-24 fourth follow-up.
# The KDE-peak positions land four categories (C1/C3/C4/C5) almost on top
# of each other around (35-42, 97-106) and C7/C8 nearly on top of each
# other around (-6..-9, -40..-42) -- both confirmed in v4's render. Nudged
# by hand into a small spread around each cluster's own peak, in whatever
# direction stays inside that category's own coloured region.
# ------------------------------------------------------------------
LABEL_OFFSET_V5 = {
    "C1": (-22, +18), "C2": (0, 0), "C3": (-22, -16), "C4": (+20, +16),
    "C5": (+16, -18), "C6": (0, 0), "C7": (+18, +28), "C8": (-6, -14),
}


def panel_B_friedegg_all_v5(ax, D):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    peak_xy = {}
    for c in CATS:
        s = cat == c
        _fried_egg_hdi(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c])
        XX, YY, ZZ, _ = fc.kde_grid(x[s], y[s], XLIM, YLIM, n=150)
        iy, ix = np.unravel_index(np.argmax(ZZ), ZZ.shape)
        peak_xy[c] = (float(XX[iy, ix]), float(YY[iy, ix]))
    _panel_B_frame_v3(ax, arrow_fontsize=11)
    for c in CATS:
        xpk, ypk = peak_xy[c]
        dx, dy = LABEL_OFFSET_V5[c]
        ax.text(xpk + dx, ypk + dy, c, fontsize=11, fontweight="bold", color=fs.category_ink(c),
               ha="center", va="center", zorder=10,
               path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    ax.set_title("B.  N$_2$O vs CO$_2$ Emissions Reduction (2100)", loc="left", fontsize=12, fontweight="bold")


def panel_B_kde50_dots(ax, D):
    """The 50% HDI only (no 90% shell), with the raw per-scenario points
    plotted lightly underneath as a "cloud" -- an alternative to showing
    two nested contour levels."""
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        color = fs.AR6_CATEGORY_COLOR[c]
        ax.scatter(x[s], y[s], s=7, color=color, alpha=0.28, edgecolor="none", zorder=2)
        XX, YY, ZZ, _ = fc.kde_grid(x[s], y[s], XLIM, YLIM, n=150)
        (thresh_50,) = fc.hdi_thresholds(ZZ, XLIM, YLIM, levels=(0.5,))
        zmax = float(ZZ.max())
        if thresh_50 >= zmax:
            continue
        ax.contourf(XX, YY, ZZ, levels=[thresh_50, zmax], colors=[color], alpha=0.55, zorder=3)
        ax.contour(XX, YY, ZZ, levels=[thresh_50], colors=[color], linewidths=0.9, alpha=0.9, zorder=3)
    _panel_B_frame_v3(ax)
    _cat_legend(ax, title=None, ncol=2, fontsize=10.5)
    ax.set_title("B.  N$_2$O vs CO$_2$ Emissions Reduction  (50% HDI + points)", loc="left",
                fontsize=12, fontweight="bold")


def panel_B_friedegg_subset(ax, D, highlight=("C1", "C3", "C8")):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        if c in highlight:
            continue
        _fried_egg(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c], outline_only=True)
    for c in highlight:
        s = cat == c
        _fried_egg(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c], alpha=0.7)
    _panel_B_frame(ax)
    _cat_legend(ax)
    ax.set_title(f"B.  N$_2$O vs CO$_2$ reduction -- fried eggs for {'/'.join(highlight)} only "
                "(filled); rest as outline contours", loc="left", fontsize=11, fontweight="bold")


def panel_B_friedegg_smallmult(D, outdir, name):
    x_all, y_all, cat_all = D["reduction_n2o"], D["reduction_co2"], D["category"]
    fs.apply_rcparams()
    fig, axes = pl.subplots(2, 4, figsize=(19, 9.2), sharex=True, sharey=True)
    for k, c in enumerate(CATS):
        ax = axes[k // 4][k % 4]
        ax.scatter(x_all, y_all, s=4, color="0.75", alpha=0.35, zorder=1, edgecolor="none")
        s = cat_all == c
        _fried_egg(ax, x_all[s], y_all[s], fs.AR6_CATEGORY_COLOR[c], alpha=0.65)
        ax.scatter(x_all[s], y_all[s], s=8, color=fs.AR6_CATEGORY_COLOR[c], alpha=0.5,
                  edgecolor="none", zorder=3)
        ax.axhline(100.0, color="0.25", lw=0.9, ls="--", zorder=1)
        ax.axhline(0.0, color="0.6", lw=0.6, zorder=1)
        ax.axvline(0.0, color="0.6", lw=0.6, zorder=1)
        ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
        ax.set_title(f"{c}  (n={int(s.sum())})", fontsize=11, fontweight="bold",
                    color=fs.category_ink(c), loc="left")
        if k // 4 == 1:
            ax.set_xlabel("N$_2$O reduction (%)")
        if k % 4 == 0:
            ax.set_ylabel("CO$_2$ reduction (%)")
    fig.suptitle("N$_2$O reduction vs CO$_2$ reduction by 2100 -- small multiples, one panel per "
                "AR6 category\n(grey = all 1174 scenarios ghosted behind; coloured = this panel's "
                "category, KDE + points)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def panel_B_kde_points(ax, D):
    x, y, cat = D["reduction_n2o"], D["reduction_co2"], D["category"]
    for c in CATS:
        s = cat == c
        color = fs.AR6_CATEGORY_COLOR[c]
        ax.scatter(x[s], y[s], s=8, color=color, alpha=0.45, edgecolor="none", zorder=3)
        XX, YY, ZZ, _ = fc.kde_grid(x[s], y[s], XLIM, YLIM, n=130)
        Zn = ZZ / ZZ.max()
        ax.contour(XX, YY, Zn, levels=[0.35, 0.75], colors=[fs.category_ink(c)],
                  linewidths=[0.8, 1.4], zorder=4)
    _panel_B_frame(ax)
    _cat_legend(ax)
    ax.set_title("B.  N$_2$O vs CO$_2$ reduction -- per-category KDE contours (35%/75% of peak "
                "density) with raw points overplotted", loc="left", fontsize=11, fontweight="bold")


# ============================================================
# main
# ============================================================
def build_standalone(fig_fn, D, outdir, name, title, caption):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(10, 8.5))
    fig_fn(ax, D)
    fig.suptitle(title, fontsize=12.5)
    fig.text(0.5, 0.01, caption, ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def build_combined(D, with_ci, outdir, name):
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(17.5, 7.2))
    panel_A(axes[0], D, with_ci)
    panel_B_scatter(axes[1], D)
    axes[1].legend(*axes[1].get_legend_handles_labels(), fontsize=7, frameon=False, ncol=4,
                  loc="lower right", title="AR6 category", title_fontsize=8)
    ci_note = " (Panel A: 5-95% bands shown)" if with_ci else " (Panel A: box-whisker only, no continuous band)"
    fig.suptitle(f"N$_2$O emissions by category, and N$_2$O mitigation vs CO$_2$ mitigation{ci_note}",
                fontsize=13)
    fig.text(0.5, 0.015, f"Panel B uses the plain scatter (all {D['n_total']} scenarios) as the "
             "combined-figure default -- see the report for the fried-egg alternatives.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def build_combined_v2(D, with_ci, with_box, outdir, name):
    """v2 combined: Panel A (2025 start, no pre-2026.5 shading, box-whisker
    optional) + Panel B = the full 8-category HDI fried egg (all 8, liked
    as-is per feedback, just the 50%/90% HDI simplification)."""
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(17.5, 7.2))
    panel_A_v2(axes[0], D, with_ci, with_box)
    panel_B_friedegg_all_v2(axes[1], D)
    ci_note = "with 5-95% bands" if with_ci else "no continuous band"
    box_note = "with box-whisker" if with_box else "no box-whisker"
    fig.suptitle(f"N$_2$O emissions by category, and N$_2$O vs CO$_2$ reduction (fried egg)  "
                f"-- Panel A: {ci_note}, {box_note}", fontsize=13)
    fig.text(0.5, 0.015, "Panel B: 50%/90% highest-density regions per category (same estimator/"
             "construction as the standalone v2 fried-egg figure).",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def build_combined_v3(D, with_ci, with_box, outdir, name):
    """v3 combined: Panel A (axis cut off at 2100 for the box-whisker
    variant, bigger/shorter axis labels, its own 2x4 legend) + Panel B
    (shorter title/labels, 'Net-Negative CO2 Emissions' dashed-line tag).
    Panel B's own category legend is suppressed here -- Panel A's legend
    already covers the whole figure."""
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(17.5, 7.2))
    panel_A_v3(axes[0], D, with_ci, with_box)
    panel_B_friedegg_all_v3(axes[1], D, show_legend=False)
    ci_note = "with 5-95% bands" if with_ci else "no continuous band"
    box_note = "with box-whisker (axis cut at 2100)" if with_box else "no box-whisker"
    fig.suptitle(f"N$_2$O Emissions by Category, and N$_2$O vs CO$_2$ Emissions Reduction  "
                f"-- Panel A: {ci_note}, {box_note}", fontsize=13)
    fig.text(0.5, 0.015, "Panel B: 50%/90% highest-density regions per category (scipy.stats."
             "gaussian_kde, Scott's rule); category colours match Panel A's legend.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def build_combined_v4(D, with_ci, with_box, outdir, name):
    """v4 combined: Panel A back to per-box colour-matched text labels
    (no legend); Panel B's fried eggs each labelled directly on the plot
    at their own KDE peak (no legend either)."""
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(17.5, 7.2))
    panel_A_v4(axes[0], D, with_ci, with_box)
    panel_B_friedegg_all_v4(axes[1], D)
    ci_note = "with 5-95% bands" if with_ci else "no continuous band"
    box_note = "with box-whisker (axis cut at 2100)" if with_box else "no box-whisker"
    fig.suptitle(f"N$_2$O Emissions by Category, and N$_2$O vs CO$_2$ Emissions Reduction  "
                f"-- Panel A: {ci_note}, {box_note}", fontsize=13)
    fig.text(0.5, 0.015, "Panel B: 50%/90% highest-density regions per category (scipy.stats."
             "gaussian_kde, Scott's rule); each egg labelled at its own KDE peak.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def build_combined_v5(D, with_ci, with_box, outdir, name):
    """v5 combined: identical to v4 except Panel B's fried-egg labels get
    the manual LABEL_OFFSET_V5 nudge so C1/C3/C4/C5 and C7/C8 stop
    colliding."""
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 2, figsize=(17.5, 7.2))
    panel_A_v4(axes[0], D, with_ci, with_box)
    panel_B_friedegg_all_v5(axes[1], D)
    ci_note = "with 5-95% bands" if with_ci else "no continuous band"
    box_note = "with box-whisker (axis cut at 2100)" if with_box else "no box-whisker"
    fig.suptitle(f"N$_2$O Emissions by Category, and N$_2$O vs CO$_2$ Emissions Reduction  "
                f"-- Panel A: {ci_note}, {box_note}", fontsize=13)
    fig.text(0.5, 0.015, "Panel B: 50%/90% highest-density regions per category (scipy.stats."
             "gaussian_kde, Scott's rule); each egg labelled near its own KDE peak (manually "
             "nudged apart where peaks cluster -- see LABEL_OFFSET_V5).",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.035, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("Loading Tier B data (ar6 arm, N2O + CO2 FFI/AFOLU)...")
    D = load_data()
    print(f"  pool: {D['n_total']} scenarios")

    print("\n--- Panel A ---")
    build_panel_A_standalone(D, with_ci=True, outdir=outdir, name="figure1_revise_panelA_ci")
    build_panel_A_standalone(D, with_ci=False, outdir=outdir, name="figure1_revise_panelA_noci")

    print("\n--- Panel B ---")
    build_standalone(panel_B_scatter, D, outdir, "figure1_revise_panelB_scatter",
                     "N$_2$O reduction vs CO$_2$ reduction by 2100 -- plain scatter",
                     f"All {D['n_total']} AR6 scenarios, coloured by AR6 category. Both axes: % "
                     "reduction 2025.5->2099.5 relative to the scenario's own 2025.5 level. "
                     "CO2 reduction is not clipped at 100% -- points above the dashed line are "
                     "net-negative CO2 scenarios.")
    build_standalone(lambda ax, d: panel_B_friedegg_all(ax, d), D, outdir,
                     "figure1_revise_panelB_friedegg_all",
                     "N$_2$O vs CO$_2$ reduction -- 2D KDE per category (all 8, alpha-blended)",
                     "scipy.stats.gaussian_kde, Scott's rule bandwidth (bw_method=None, factor "
                     "n_eff**(-1/(d+4))). Filled contours at 12/30/50/70/90% of each category's "
                     "own peak density.")
    build_standalone(lambda ax, d: panel_B_friedegg_subset(ax, d), D, outdir,
                     "figure1_revise_panelB_friedegg_subset",
                     "N$_2$O vs CO$_2$ reduction -- fried eggs for C1/C3/C8, others as outlines",
                     "C1/C3/C8 shown as filled nested KDE contours; C2/C4/C5/C6/C7 shown as a "
                     "single outline contour (12% of peak density) only, to avoid the 8-egg "
                     "overlap becoming unreadable.")
    panel_B_friedegg_smallmult(D, outdir, "figure1_revise_panelB_friedegg_smallmult")
    build_standalone(lambda ax, d: panel_B_kde_points(ax, d), D, outdir,
                     "figure1_revise_panelB_kde_points",
                     "N$_2$O vs CO$_2$ reduction -- per-category KDE contours with raw points",
                     "scipy.stats.gaussian_kde, Scott's rule. Contour lines at 35% and 75% of "
                     "each category's own peak density; points are the raw per-scenario values.")

    print("\n--- Combined ---")
    build_combined(D, with_ci=True, outdir=outdir, name="figure1_revise_combined_ci")
    build_combined(D, with_ci=False, outdir=outdir, name="figure1_revise_combined_noci")

    print("\n--- v2 (2026-09-24 follow-up: 2025 start, no pre-2026.5 shading, tighter box-whiskers, "
         "50%/90% HDI fried egg) ---")
    build_panel_A_v2_standalone(D, with_ci=True, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v2_ci")
    build_panel_A_v2_standalone(D, with_ci=False, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v2_noci")
    build_standalone(panel_B_friedegg_all_v2, D, outdir, "figure1_revise_panelB_friedegg_all_v2",
                     "N$_2$O vs CO$_2$ reduction -- 2D KDE per category, 50%/90% highest-density "
                     "regions, all 8",
                     "scipy.stats.gaussian_kde, Scott's rule. 50% HDI core drawn darker (alpha 0.75), "
                     "90% HDI shell lighter (alpha 0.32) -- per-category hue, not a peak-density "
                     "fraction (see figure_revise_common.hdi_thresholds).")
    for with_ci in (True, False):
        for with_box in (True, False):
            tag = f"{'ci' if with_ci else 'noci'}_{'box' if with_box else 'nobox'}"
            build_combined_v2(D, with_ci, with_box, outdir, f"figure1_revise_combined_v2_{tag}")

    print("\n--- v3 (2026-09-24 second follow-up: axis cut off at 2100, shorter/bigger axis labels, "
         "Panel A legend, 'Net-Negative CO2' tag, 50%-only + points variant) ---")
    build_panel_A_v3_standalone(D, with_ci=True, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v3_ci")
    build_panel_A_v3_standalone(D, with_ci=False, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v3_noci")
    build_standalone(lambda ax, d: panel_B_friedegg_all_v3(ax, d), D, outdir,
                     "figure1_revise_panelB_friedegg_all_v3",
                     "N$_2$O vs CO$_2$ Emissions Reduction",
                     "scipy.stats.gaussian_kde, Scott's rule. 50%/90% highest-density regions, "
                     "per-category hue -- same construction as the v2 fried egg, shorter labels/title.")
    build_standalone(lambda ax, d: panel_B_kde50_dots(ax, d), D, outdir,
                     "figure1_revise_panelB_kde50_dots_v3",
                     "N$_2$O vs CO$_2$ Emissions Reduction  (50% HDI + points)",
                     "50% highest-density region only (no 90% shell), per category, with the raw "
                     "per-scenario points plotted lightly underneath as a cloud.")
    for with_ci in (True, False):
        for with_box in (True, False):
            tag = f"{'ci' if with_ci else 'noci'}_{'box' if with_box else 'nobox'}"
            build_combined_v3(D, with_ci, with_box, outdir, f"figure1_revise_combined_v3_{tag}")

    print("\n--- v4 (2026-09-24 third follow-up: legend -> on-plot labels, fried eggs labelled at "
         "their own KDE peak, y-axis floor 0, bolder lines, bigger arrow text, Panel B title "
         "'(2100)') ---")
    build_panel_A_v4_standalone(D, with_ci=True, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v4_ci")
    build_panel_A_v4_standalone(D, with_ci=False, with_box=True, outdir=outdir,
                                name="figure1_revise_panelA_v4_noci")
    build_standalone(lambda ax, d: panel_B_friedegg_all_v4(ax, d), D, outdir,
                     "figure1_revise_panelB_friedegg_all_v4",
                     "N$_2$O vs CO$_2$ Emissions Reduction (2100)",
                     "scipy.stats.gaussian_kde, Scott's rule. 50%/90% highest-density regions; each "
                     "category labelled directly at its own KDE peak (mode), colour-matched, white "
                     "outline for legibility -- some labels may still sit close together where "
                     "categories overlap heavily (e.g. C7/C8).")
    for with_ci in (True, False):
        for with_box in (True, False):
            tag = f"{'ci' if with_ci else 'noci'}_{'box' if with_box else 'nobox'}"
            build_combined_v4(D, with_ci, with_box, outdir, f"figure1_revise_combined_v4_{tag}")

    print("\n--- v5 (2026-09-24 fourth follow-up: manual label offsets for the overlapping fried-egg "
         "labels) ---")
    build_standalone(lambda ax, d: panel_B_friedegg_all_v5(ax, d), D, outdir,
                     "figure1_revise_panelB_friedegg_all_v5",
                     "N$_2$O vs CO$_2$ Emissions Reduction (2100)",
                     "Same 50%/90% HDI construction as v4; labels manually nudged apart where KDE "
                     "peaks cluster (C1/C3/C4/C5 near (35-42,97-106); C7/C8 near (-6..-9,-40..-42)) "
                     "-- see LABEL_OFFSET_V5.")
    for with_ci in (True, False):
        for with_box in (True, False):
            tag = f"{'ci' if with_ci else 'noci'}_{'box' if with_box else 'nobox'}"
            build_combined_v5(D, with_ci, with_box, outdir, f"figure1_revise_combined_v5_{tag}")

    # ---- numbers ----
    n_exceed_100 = int(np.sum(D["reduction_co2"] > 100.0))
    n_exceed_100_n2o = int(np.sum(D["reduction_n2o"] > 100.0))
    lines = [
        "figure1_revise -- plotted numbers", "=" * 60, "",
        f"Pool: {D['n_total']} scenarios (Tier B, ar6 arm, p50 column, config-invariant -- "
        "verified, not assumed).",
        f"Baseline for both panels: each scenario's own 2025.5 level. End year: 2099.5 "
        "(last real AR6 timepoint before the post-2100 freeze convention).",
        "",
        "Panel A: category medians and 2099.5 box-whisker spread (5-95%/25-75%) per category "
        "-- see the figure for exact per-category endpoint values.",
        "",
        "Panel B:",
        f"  scenarios with CO2 (FFI+AFOLU) reduction > 100% by 2100 (net-negative): "
        f"{n_exceed_100} / {D['n_total']}",
        f"  scenarios with N2O reduction > 100% by 2100 (net-negative N2O): "
        f"{n_exceed_100_n2o} / {D['n_total']}",
        f"  N2O reduction range: [{np.nanmin(D['reduction_n2o']):.1f}, {np.nanmax(D['reduction_n2o']):.1f}] %, "
        f"median {np.nanmedian(D['reduction_n2o']):.1f}%",
        f"  CO2 reduction range: [{np.nanmin(D['reduction_co2']):.1f}, {np.nanmax(D['reduction_co2']):.1f}] %, "
        f"median {np.nanmedian(D['reduction_co2']):.1f}%",
        "",
        "By category (median N2O reduction %, median CO2 reduction %, n):",
    ]
    for c in CATS:
        s = D["category"] == c
        lines.append(f"  {c}: N2O {np.median(D['reduction_n2o'][s]):+6.1f}%   "
                     f"CO2 {np.median(D['reduction_co2'][s]):+6.1f}%   n={int(s.sum())}")
    lines += [
        "",
        "KDE estimator: scipy.stats.gaussian_kde, default bw_method (Scott's rule, factor "
        "n_eff**(-1/(d+4)), d=2).",
        "",
        "v2 (2026-09-24 follow-up, _v2/_v2_* files, originals untouched):",
        "  Panel A v2: x-axis starts 2025 (was 2020); dropped the pre-2026.5 grey span and dashed "
        "2026.5 line (that marks Figure 2's policy divergence, which doesn't happen in this panel "
        "-- the actual point all 8 lines cross is 2025.5, the normalisation anchor); box-whisker "
        "x-offsets tightened from {4..53 step 7} to {3..24 step 3}, width 1.0->0.8; box-whisker "
        "now optional (with_box=False). Median kept for both the line and the box centre.",
        "  Panel B v2 fried egg: 50%/90% HIGHEST-DENSITY REGIONS (fraction of each category's own "
        "probability mass enclosed -- corner.py/seaborn kdeplot's construction, via "
        "figure_revise_common.hdi_thresholds), not the original 5-level fraction-of-peak-density "
        "contours. Same hue per category; 50% core alpha=0.75 (darker), 90% shell alpha=0.32 "
        "(lighter).",
        "",
        "v3 (2026-09-24 second follow-up, _v3/_v3_* files, v1/v2 untouched):",
        "  Panel A v3: box-whisker variant's x-axis is now visibly CUT OFF at 2100 -- bottom spine "
        "bounded to [2025,2100], ticks stop at 2100, and the box-whisker margin (2100 -> ~2126) is "
        "painted white (drawn after the axhlines/gridlines, before the boxes) so the boxes read as "
        "sitting in plain margin space, not a continuation of the time series. Axis labels shortened "
        "+ enlarged: 'N2O emissions (% of 2025 level)' at fontsize 12.5. Added a real legend (2 cols "
        "x 4 rows, fontsize 10.5, no title) -- replaces relying only on inline per-line/per-box text.",
        "  Panel B v3: title shortened to 'N2O vs CO2 Emissions Reduction'; axis labels shortened + "
        "enlarged ('N2O/CO2 emissions reduction 2025-2100 (%)', fontsize 12.5); the net-zero-CO2 "
        "reference line's caption shortened from a full sentence to 'Net-Negative CO2 Emissions ↑' "
        "directly above the line. Combined v3 figures suppress Panel B's own category legend (Panel "
        "A's new legend already covers the whole figure).",
        "  New Panel B variant, figure1_revise_panelB_kde50_dots_v3: 50% HDI only (no 90% shell), "
        "raw per-scenario points plotted lightly (alpha 0.28) underneath as a cloud, per category.",
        "  Caveat (unchanged from v2, still visible in v3): C8 (n=29) throws a couple of small "
        "isolated 90%-HDI islands away from its main blob -- a real property of HDI contours on a "
        "sparse sample (isolated outlier points clearing a low density threshold on their own), not "
        "a plotting bug.",
        "",
        "v4 (2026-09-24 third follow-up, _v4/_v4_* files, v1/v2/v3 untouched):",
        "  Panel A: legend removed again -- back to per-box 'C1'..'C8' colour-matched text labels "
        "directly above each box-whisker (as in v1/v2). Y-axis floor forced to exactly 0 (was -12.3, "
        "an artefact of _panel_A_ylim's 8% padding below the lowest 5th-percentile band). Category "
        "median lines drawn bolder (lw 2.0 -> 2.6).",
        "  Panel B: legend removed -- each fried egg is labelled directly on the plot instead, at "
        "that category's OWN KDE peak (np.argmax over the same 150x150 grid _fried_egg_hdi already "
        "computes), colour-matched with a white path-effect outline for legibility. The "
        "'Net-Negative CO2 Emissions' arrow text is bigger (9pt -> 11pt). Title now reads 'N2O vs "
        "CO2 Emissions Reduction (2100)'.",
        "  Caveat: labelling at the KDE peak places some labels close together where categories "
        "overlap heavily (C7/C8 in particular, and C2/C3/C4 near the top) -- flagged rather than "
        "hand-tuned with manual offsets, since that would stop being a principled position.",
        "",
        "v5 (2026-09-24 fourth follow-up, _v5/_v5_* files, v1-v4 untouched): manual per-category "
        "(dx,dy) offsets applied to the v4 KDE-peak label positions (LABEL_OFFSET_V5), spreading "
        "C1/C3/C4/C5 into a small diamond around their shared cluster and nudging C7 up-right away "
        "from C8. Panel A unchanged from v4.",
    ]
    fc.write_numbers(outdir, "figure1_revise", lines)

    print("\nDONE.")
    print(f"  N2O reduction range: [{np.nanmin(D['reduction_n2o']):.1f}, {np.nanmax(D['reduction_n2o']):.1f}] %")
    print(f"  CO2 reduction range: [{np.nanmin(D['reduction_co2']):.1f}, {np.nanmax(D['reduction_co2']):.1f}] %")
    print(f"  n exceeding 100% CO2 reduction: {n_exceed_100} / {D['n_total']}")


if __name__ == "__main__":
    main()
