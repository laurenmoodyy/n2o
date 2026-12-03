"""
demo_macc_costcomp_C.py -- single-panel version of costcomp_C_measures.png
(the measure-level comparison from costcomp_part_c.py) re-drawn against the
State of CDR 3rd-ed. costs in demo_macc_cdr_costs.py, so it is directly
comparable with the demo_macc_figure.py MACC figures.

What is the same as costcomp_part_c.py: the measures and their costs
(costcomp_measure_costs.MEASURES, decoded to 2024 USD per physical t N2O by
costcomp_part_c.to_usd2024_per_tn2o -- imported, not copied).

What changes:
  * one panel at R = 339 tCO2/tN2O (2026 anchor, evaluated 2100) -- the same
    fixed R as the MACC figures, instead of Part B's pooled R with its
    16-84% band;
  * CDR comparators are the four State of CDR technologies (DACCS current,
    DACCS at scale, BECCS (IPCC), Biochar), not cdr_cost_parameters.py;
  * no "A./B. Break-even at ..." panel titles.

Two renderings:
  *_mean   : one vertical line per CDR tech at the arithmetic mean of its
             reported range, (low + high) / 2
  *_ranges : each CDR tech's full low-high range as its own grey row at the
             top, on the same x axis

Usage: ./.venv/bin/python demo_macc_costcomp_C.py [--R 339] [--outdir figures_demo_macc]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figure_style as fs
import costcomp_measure_costs as mc
import demo_macc_cdr_costs as cdr
from costcomp_part_c import SECTOR_COLOR, to_usd2024_per_tn2o
from demo_macc_figure import _dollar_tick

PROJECT_DIR = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
FLOOR = 30.0   # $0 measures drawn here on the log axis, hollow dot (as in costcomp_part_c.py)

# Greyscale for CDR so it never competes with the sector hues (Cropland is orange).
CDR_STYLE = {
    "daccs_current": dict(color="#000000", ls="-"),
    "daccs_scale":   dict(color="#000000", ls="--"),
    "biochar":       dict(color="#555555", ls=(0, (5, 2, 1, 2))),
    "beccs_ipcc":    dict(color="#555555", ls=":"),
}


def measure_table():
    rows = []
    for m in mc.MEASURES:
        lo, hi = to_usd2024_per_tn2o(m["low"], m), to_usd2024_per_tn2o(m["high"], m)
        rows.append(dict(measure=m["measure"], sector=m["sector"], lo=lo, hi=hi,
                         lower_bound_only=m["high"] is None, deflated=m["price_year"] is not None))
    tab = pd.DataFrame(rows)
    unknown = sorted(set(tab.sector) - set(SECTOR_COLOR))
    if unknown:
        raise KeyError(f"costcomp_measure_costs.py: sectors {unknown} have no colour in costcomp_part_c.SECTOR_COLOR")
    rank = {k: i for i, k in enumerate(SECTOR_COLOR)}
    return tab.sort_values(["sector", "lo"], key=lambda s: s.map(rank) if s.name == "sector" else s
                           ).reset_index(drop=True)


def draw(tab, R, mode, outbase):
    fs.apply_rcparams()
    matplotlib.rcParams["text.parse_math"] = False
    bands = [dict(e, y0=cdr.to_usd_per_tN2O(e["low"], R), y1=cdr.to_usd_per_tN2O(e["high"], R),
                  mean=cdr.to_usd_per_tN2O(0.5 * (e["low"] + e["high"]), R))
             for e in cdr.drawn_bands(include_afforestation=False)]

    n_cdr_rows = len(bands) if mode == "ranges" else 0
    n_rows = len(tab) + n_cdr_rows + (1 if n_cdr_rows else 0)
    fig, ax = plt.subplots(figsize=(9.5, 0.34 * n_rows + 2.0))

    # measures (same encoding as costcomp_part_c.py)
    for i, r in tab.iterrows():
        col = SECTOR_COLOR[r.sector]
        lo = max(r.lo, FLOOR)
        hi = max(r.hi if np.isfinite(r.hi) else lo, FLOOR)
        ax.plot([lo, hi], [i, i], color=col, lw=4.0, alpha=0.85, solid_capstyle="round")
        zero = r.lo <= 0
        ax.plot([lo], [i], "o", ms=6.5, mfc="white" if zero else col, mec=col, mew=1.4)
        if r.lower_bound_only:
            ax.annotate("", (lo * 3.2, i), (lo, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        if not r.deflated:
            ax.text(hi * 1.25, i, "*", va="center", fontsize=9, color="0.4")

    labels = list(tab.measure)
    handles = [Line2D([0], [0], color=c, lw=4, label=s) for s, c in SECTOR_COLOR.items()]
    if mode == "mean":
        for e in bands:
            st = CDR_STYLE[e["key"]]
            ax.axvline(e["mean"], color=st["color"], ls=st["ls"], lw=1.3, zorder=0)
            mean_tco2 = 0.5 * (e["low"] + e["high"])
            handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=1.3,
                                  label=f"{e['label']} ${mean_tco2:,.0f}/tCO₂"))
    else:
        top = len(tab) + 1   # one empty row as a divider
        ax.axhline(len(tab), color="0.75", lw=0.6)
        for k, e in enumerate(bands):
            y = top + k
            ax.plot([e["y0"], e["y1"]], [y, y], color="0.25", lw=6, solid_capstyle="butt", alpha=0.75)
        labels = list(tab.measure) + [""] + [f"{e['label']}  ${e['low']:,}–{e['high']:,}/tCO₂" for e in bands]

    ax.set_xscale("log")
    ax.set_xlim(FLOOR * 0.7, 3e6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_dollar_tick))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.8)
    if mode == "ranges":
        for t in ax.get_yticklabels()[len(tab) + 1:]:
            t.set_fontweight("bold")
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlabel("Cost (2024 USD per t N₂O, log)")
    ax.grid(axis="x", alpha=0.08)
    ax.grid(axis="y", alpha=0)
    fig.legend(handles=handles, loc="upper center", ncol=3 if mode == "mean" else 5, fontsize=7.5,
               bbox_to_anchor=(0.55, 1.0 + (0.045 if mode == "mean" else 0.02)))
    fig.text(0.01, -0.02, "* = price year not stated, not deflated.   Hollow dot = reported at $0.   "
                          "Arrow = lower bound only.", fontsize=7.3, color="0.35")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(f"{outbase}.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=float, default=cdr.R_2026_ANCHOR_2100)
    ap.add_argument("--outdir", default=os.path.join(PROJECT_DIR, "figures_demo_macc"))
    args = ap.parse_args()
    cdr.check_brief_arithmetic()
    os.makedirs(args.outdir, exist_ok=True)
    tab = measure_table()
    for mode in ("mean", "ranges"):
        base = os.path.join(args.outdir, f"demo_macc_costcomp_C_R{args.R:g}_{mode}")
        draw(tab, args.R, mode, base)
        print(f"wrote {base}.pdf / .png")


if __name__ == "__main__":
    main()
