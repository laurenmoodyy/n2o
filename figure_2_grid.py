#!/usr/bin/env python
"""
figure_2_grid.py -- SECOND Figure 2, same three-panel grammar as
n2o_percentile_figure.py (figure_2_percentile.py), for the GRID arms
instead of the percentile arms. The percentile arms answer "what do real
scenarios do"; the grid arms answer "what if we abate by X%".

One figure per anchor (2026.5 / net-zero CO2 / net-zero GHG). The 2026.5
anchor carries 7 arms (5 grid_2026_* + zeroN2O_2026, including BOTH
negative-abatement arms grid_2026_minus25/minus50 -- these were only ever
run at this anchor); each t0 anchor carries 5 (ar6 + 3 grid_nzXXX_* +
zeroN2O_nzXXX). C6-C8 have no scenario reaching either t0 anchor -- their
absence from the nzco2/nzghg panels is annotated explicitly on the figure
and in the companion text, not left to look like missing data.

Panel A/B reuse exactly the panel_A/panel_B mechanics from
figure_2_percentile.py (same data source, same pairing rules); Panel C
uses mode='total' only (x = T(ar6) - T(zeroN2O_<anchor>) at 2100) -- the
grid family has no percentile-style "range" pair the way pct05/pct95 do,
so that variant isn't offered here rather than inventing one.

Run: ./.venv/bin/python figure_2_grid.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import figure_style_arms as fsa
import postrun_load as pl_data
from figure_2_percentile import _fit, HIST_START, PLOT_END_YEAR, POLICY_START, HEADLINE_YEAR

ANCHOR_ARMS = {
    "2026":  ["grid_2026_minus50", "grid_2026_minus25", "grid_2026_25", "grid_2026_50",
             "grid_2026_75", "zeroN2O_2026"],
    "nzco2": ["grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75", "zeroN2O_nzco2"],
    "nzghg": ["grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75", "zeroN2O_nzghg"],
}
ANCHOR_TITLE = {"2026": "2026.5 anchor (7 arms)", "nzco2": "net-zero CO$_2$ anchor (5 arms, C1-C5 only)",
               "nzghg": "net-zero GHG anchor (5 arms, C1-C5 only)"}
ZERO_ARM = {"2026": "zeroN2O_2026", "nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg"}


def load_all():
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174, f"scenario_index.npz has {len(sidx)} scenarios, expected 1174"
    arm_names = pl_data._arm_names()
    all_arms = ["ar6"] + sorted({a for arms in ANCHOR_ARMS.values() for a in arms})
    for a in all_arms:
        assert a in arm_names, f"{a!r} not in arm_names"

    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tb_full, tp_full = idxfile["timebounds"].astype(float), idxfile["timepoints"].astype(float)
    tb_m = (tb_full >= HIST_START - 1.0) & (tb_full <= PLOT_END_YEAR + 1.0)
    tp_m = (tp_full >= HIST_START - 1.0) & (tp_full <= PLOT_END_YEAR + 1.0)
    tb, tp = tb_full[tb_m], tp_full[tp_m]

    data_n2o, grid_n2o = pl_data.load_tier_b_raw("n2o")
    data_dT, grid_dT = pl_data.load_tier_b_raw("paired_dT")
    assert data_n2o.shape[0] == 1174 and grid_n2o == "timepoints"
    assert data_dT.shape[0] == 1174 and grid_dT == "timebounds"
    n2o_b, dT_b = {}, {}
    for a in all_arms:
        ai = arm_names.index(a)
        block = data_n2o[:, ai, :, :][:, tp_m, :]
        p50 = block[:, :, 2]
        others = block[:, :, [0, 1, 3, 4]]
        dev = float(np.nanmax(np.abs(others - p50[:, :, None])))
        assert dev == 0.0, f"tierB/n2o.npz arm={a!r}: not config-invariant (dev={dev:.3e})"
        n2o_b[a] = p50
        dT_b[a] = data_dT[:, ai, :, :][:, tb_m, 2]

    data_ta, eval_years = pl_data.load_tier_a_raw("temperature")
    assert HEADLINE_YEAR in eval_years
    yi_a = int(np.where(eval_years == HEADLINE_YEAR)[0][0])
    temp_a_2100 = {a: data_ta[:, arm_names.index(a), yi_a, :] for a in all_arms}

    return dict(sidx=sidx, tb=tb, tp=tp, n2o=n2o_b, dT=dT_b, temp_a_2100=temp_a_2100,
               n_scen=1174, n_cfg=data_ta.shape[-1])


def panel_A(ax, D, anchor):
    tp = D["tp"]
    i0 = int(np.argmin(np.abs(tp - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    base = D["n2o"]["ar6"][:, i0][:, None]
    for a in ["ar6"] + ANCHOR_ARMS[anchor]:
        e = D["n2o"][a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = 100.0 * e / base
        n_real = int(np.sum(np.any(np.isfinite(e), axis=1)))
        if n_real == 0:
            continue
        y = np.nanmedian(frac, axis=0)[m]
        style = fsa.ARM_STYLE[a]
        ax.plot(tp[m], y, color=style["color"], ls=style["ls"], lw=style["lw"],
               zorder=5 if a == "ar6" else 3)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("N$_2$O emissions, % of scenario's 2026.5 level")
    ax.set_title("A.  N$_2$O grid pathways (all categories pooled)", loc="left", fontsize=10)


def panel_B(ax, D, anchor):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    for a in ANCHOR_ARMS[anchor]:
        med = D["dT"][a]
        n_real = int(np.sum(np.any(np.isfinite(med), axis=1)))
        if n_real == 0:
            continue
        line = np.nanmedian(med, axis=0)[m]
        style = fsa.ARM_STYLE[a]
        ax.plot(tb[m], line, color=style["color"], ls=style["ls"], lw=style["lw"], zorder=3)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(0.0, color="0.35", lw=0.9, zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("$\\Delta$T vs ar6  (K)")
    ax.set_title("B.  Warming attributable to the grid pathway  (vs ar6)", loc="left", fontsize=10)


def panel_C(ax, D, anchor):
    zero_arm = ZERO_ARM[anchor]
    dT = (D["temp_a_2100"]["ar6"] - D["temp_a_2100"][zero_arm]).astype(np.float64)
    x = np.nanmedian(dT, axis=1)
    y = np.nanmedian(D["temp_a_2100"]["ar6"].astype(np.float64), axis=1)
    finite = np.isfinite(x) & np.isfinite(y)
    sidx = D["sidx"]
    for cat in fs.AR6_CATEGORY_COLOR:
        s = (sidx.category == cat).values & finite
        if not s.any():
            continue
        ax.scatter(x[s], y[s], s=17, color=fs.AR6_CATEGORY_COLOR[cat],
                  edgecolor="white", linewidth=0.3, label=cat, zorder=3)
    n = int(finite.sum())
    if n >= 3:
        f = _fit(y[finite], x[finite])
        yy = np.linspace(y[finite].min(), y[finite].max(), 50)
        ax.plot(f["slope"] * yy + f["intercept"], yy, color="0.2", lw=1.6, zorder=4)
        ax.axvline(float(np.nanmean(x)), color="0.6", ls=":", lw=1.0, zorder=2)
        stats_txt = f"slope = {f['slope']:+.4f} K/K     $R^2$ = {f['r2']:.3f}     n = {f['n']}"
    else:
        f = None
        stats_txt = f"n={n} -- too few scenarios reach this anchor to fit"
    ax.set_xlabel(f"N$_2$O Contribution to Warming in 2100 (K)  (ar6 − {zero_arm})")
    ax.set_ylabel("scenario's own 2100 warming, ar6 arm (K)")
    ax.set_title("C.  N$_2$O effect vs. background scenario", loc="left", fontsize=10)
    ax.text(0.03, 0.97, stats_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
           bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))
    if anchor != "2026":
        ax.text(0.97, 0.03, "C6-C8: no scenario in these categories\nreaches this anchor -- absent by "
               "construction,\nnot missing data", transform=ax.transAxes, fontsize=6.5, color="0.4",
               style="italic", ha="right", va="bottom")
    return f


def build(D, anchor, outdir):
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 3, figsize=(19.5, 5.6))
    panel_A(axes[0], D, anchor)
    panel_B(axes[1], D, anchor)
    f = panel_C(axes[2], D, anchor)

    arms_here = ANCHOR_ARMS[anchor]
    h = [Line2D([0], [0], color=fsa.ARM_STYLE["ar6"]["color"], ls=fsa.ARM_STYLE["ar6"]["ls"],
                lw=fsa.ARM_STYLE["ar6"]["lw"], label="ar6")]
    h += [Line2D([0], [0], color=fsa.ARM_STYLE[a]["color"], ls=fsa.ARM_STYLE[a]["ls"], lw=2.0,
                label=fsa.ARM_STYLE[a]["label"]) for a in arms_here]
    axes[0].legend(handles=h, fontsize=7, frameon=False, ncol=2, loc="lower left",
                  columnspacing=1.0, labelspacing=0.3, handlelength=1.8)
    axes[2].legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2,
                  title="AR6 category", title_fontsize=8, columnspacing=0.9, labelspacing=0.3, handlelength=1.2)
    if anchor != "2026":
        fig.text(0.5, 0.985, "C6-C8 excluded from this anchor: no scenario in those categories reaches "
                 "net-zero CO2/GHG", ha="center", fontsize=8.5, color="0.35", style="italic")
    fig.suptitle(f"N$_2$O abatement grid: emissions, attributable warming, and dependence on the "
                f"background scenario -- {ANCHOR_TITLE[anchor]}", fontsize=12.5, y=1.05 if anchor != "2026" else 0.99)
    fig.text(0.5, 0.015,
             f"{D['n_scen']} AR6 scenarios (C1-C8, post-exclusion pool) x {D['n_cfg']} climate configs. "
             f"Every $\\Delta$T is paired per (scenario, config) column, then summarised. "
             f"Panel C: one point per scenario, median across configs (Tier A, 2100 eval year).",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.90 if anchor != "2026" else 0.94])
    p = os.path.join(outdir, f"n2o_grid_3panel_{anchor}.png")
    fig.savefig(p, dpi=140)
    pl.close(fig)
    print(f"  saved {p}")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Loading Tier A/B data...")
    D = load_all()
    print(f"  pool: {D['n_scen']} scenarios x {D['n_cfg']} configs")

    fits = {}
    for anchor in ("2026", "nzco2", "nzghg"):
        print(f"\nBuilding grid figure, {anchor} anchor...")
        fits[anchor] = build(D, anchor, args.outdir)

    txt_path = os.path.join(args.outdir, "figure_2_grid_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_2_grid -- plotted numbers\n" + "=" * 60 + "\n\n")
        for anchor in ("2026", "nzco2", "nzghg"):
            f.write(f"--- {anchor} anchor: arms {ANCHOR_ARMS[anchor]} ---\n")
            fit = fits[anchor]
            if fit is not None:
                f.write(f"  Panel C fit: slope={fit['slope']:+.5f} K/K  95% CI [{fit['lo']:+.5f}, "
                       f"{fit['hi']:+.5f}]  R2={fit['r2']:.4f}  n={fit['n']}\n")
            else:
                f.write("  Panel C: too few scenarios to fit\n")
            f.write("\n")
    print(f"\nWrote {txt_path}")


if __name__ == "__main__":
    main()
