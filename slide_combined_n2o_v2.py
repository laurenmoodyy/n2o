#!/usr/bin/env python
"""
slide_combined_n2o_v2.py -- v2 of the two-panel slide figure (slide_combined_n2o.py is
v1, left unchanged). v2 change: C2 recoloured to a medium sky blue (#3D9BD8) everywhere
it appears -- lines, bands, box-whisker, C-label, % label, key, legend -- for clearer
contrast against C4's light green. All other colours as in v1.

  left : N2O emissions by IPCC category (C2, C4, C6), % of 2025 level, with the
         2100 box-whisker column; each box's median (% of 2025) is written under
         its whisker, and a colour-coded key (C2 = <1.5°C (overshoot), ...) sits
         top-left.
  right: "N2O-Attributable Carbon Removal" -- removal burden after the net-zero
         GHG crossing, 2070-2200, C2 and C4 only; legend text in the same
         category colours as the left panel.

Drawing is delegated to the single-panel slide scripts (no new plotting code):
  slide_panel_n2o_pathways.panel_A_v4   (copy of figure1_revise.panel_A_v4)
  slide_panel_removal_burden.panel_B_calendar (copy of figure3_revise.panel_B_calendar)
Both panels share one font scale (axis + tick labels 13 pt, titles 14 pt,
everything else >= 12 pt) and both x-axes are labelled "Year".

Note: the black bar in each box is the MEDIAN across the category's scenarios
(as in Figure 1), so the labels are median % of 2025 at t = 2099.5 (shown as
"2100").

Read-only against postrun/. Outputs (in --outdir, default figures_n2o_slides/):
    slide_combined_n2o_v2.{pdf,png}, slide_combined_n2o_v2_values.txt
Run:  python slide_combined_n2o_v2.py [--outdir DIR] [--dpi 300]
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402

import figure_style as fs  # noqa: E402
import slide_panel_n2o_pathways as left  # noqa: E402
import slide_panel_removal_burden as right  # noqa: E402

LEFT_CATS = ["C2", "C4", "C6"]
# v2 palette: AR6 colours, except C2 -> medium sky blue (one place to change it).
PALETTE = dict(fs.AR6_CATEGORY_COLOR, C2="#3D9BD8")
RIGHT_CATS = ["C2", "C4"]
RIGHT_X_START = 2070.0
RIGHT_XTICKS = [2075, 2100, 2125, 2150, 2175, 2200]

LEFT_TITLE = "N$_2$O Emissions by IPCC Category"
RIGHT_TITLE = "N$_2$O-Attributable Carbon Removal"
# Plain-language key for a non-expert audience (top-left of the left panel).
CATEGORY_KEY = {"C2": "<1.5°C (overshoot)", "C4": "<2°C", "C6": "<3°C"}
KEY_X, KEY_TOP = 0.93, 0.95   # axes fraction: right edge / top of the key
KEY_LINE_STEP = 0.068     # axes-fraction spacing between key lines (~1.1 line heights)
# Left panel wider than the right: it carries the 2100 box column as well as the lines.
WIDTH_RATIOS = [1.2, 1.0]
LEFT_YLABEL = "N$_2$O emissions (% of 2025 level)"
RIGHT_YLABEL = "Removal burden (GtCO$_2$/yr)"
XLABEL = "Year"

# Box column: the "%" labels sit under each whisker (mirroring the C-labels on
# top), so the slots only need room for one label's width.
SLOT_STEP = 8.0
PCT_LABEL_ROOM = 3.0      # years of margin after the last box

FIG_SIZE = (12.0, 4.5)    # two 6 x 4.5 panels side by side; fits a 16:9 slide with a caption
DPI = 200
TICK_FONT, AXIS_LABEL_FONT, TITLE_FONT, SMALL_FONT, MIN_FONT = 13, 13, 14, 12, 12


def label_median_bars(ax, D, cats, box_offsets):
    """Write each box's median (% of 2025) under its whisker, centred on the box --
    mirroring the C-label above it, in the same colour."""
    end_idx = D["end_idx"]
    values = {}
    for cat in cats:
        end_vals = D["by_cat"][cat]["pct"][:, end_idx]
        median_pct = float(np.median(end_vals))
        p5 = float(np.percentile(end_vals, 5))
        values[cat] = median_pct
        ax.text(2100.0 + box_offsets[cat], p5 - 2, f"{median_pct:.0f}%", ha="center",
                va="top", fontsize=SMALL_FONT, fontweight="bold",
                color=PALETTE[cat], zorder=7, clip_on=False)
    return values


def draw_category_key(ax, cats):
    """Colour-coded plain-language key, right-aligned in the top-right corner."""
    for i, cat in enumerate(cats):
        ax.text(KEY_X, KEY_TOP - KEY_LINE_STEP * i, f"{cat} = {CATEGORY_KEY[cat]}",
                transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_FONT,
                fontweight="bold",
                color=PALETTE[cat], zorder=7)


def smallest_font(fig):
    return min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
               if t.get_text().strip() and t.get_visible())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_slides",
                    help="output folder (default: figures_n2o_slides)")
    ap.add_argument("--dpi", type=int, default=DPI,
                    help=f"PNG resolution (default {DPI}); non-default adds a _<dpi>dpi suffix")
    args = ap.parse_args()
    suffix = "" if args.dpi == DPI else f"_{args.dpi}dpi"
    os.makedirs(args.outdir, exist_ok=True)

    # ---- data ----
    D = left.load_data(left.ALL_VARIANT_CATS)
    # Same shared y-axis as the five single-panel variants, so this left panel
    # matches slide_panel_n2o_pathways_C2C4C6 exactly.
    ylim_left = left._panel_A_ylim(D["by_cat"], left.ALL_VARIANT_CATS)
    scope = right._confirm_scope()
    dfB, n_reached = right.load_panelB_removal(right.ANCHOR)

    # ---- figure ----
    fs.apply_rcparams()
    pl.rcParams.update({"xtick.labelsize": TICK_FONT, "ytick.labelsize": TICK_FONT,
                        "font.size": SMALL_FONT, "legend.fontsize": SMALL_FONT,
                        "savefig.bbox": "standard"})   # fs sets "tight"; need exact size
    fig, (ax_l, ax_r) = pl.subplots(1, 2, figsize=FIG_SIZE,
                                    gridspec_kw={"width_ratios": WIDTH_RATIOS})
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.14, top=0.90, wspace=0.20)

    box_offsets = left.panel_A_v4(ax_l, D, with_ci=True, with_box=True, cats=LEFT_CATS,
                                  ylim=ylim_left, slot_step=SLOT_STEP,
                                  label_room=PCT_LABEL_ROOM, title=LEFT_TITLE,
                                  palette=PALETTE)
    pct_values = label_median_bars(ax_l, D, LEFT_CATS, box_offsets)
    draw_category_key(ax_l, LEFT_CATS)
    ax_l.set_xlabel(XLABEL, fontsize=AXIS_LABEL_FONT)
    ax_l.set_ylabel(LEFT_YLABEL, fontsize=AXIS_LABEL_FONT)

    drawn = right.panel_B_calendar(ax_r, dfB, n_reached, right.END_YEAR, RIGHT_X_START,
                                   cats=RIGHT_CATS, label_2100=False, palette=PALETTE)
    ax_r.set_xticks(RIGHT_XTICKS)
    ax_r.set_xlabel(XLABEL, fontsize=AXIS_LABEL_FONT)
    ax_r.set_ylabel(RIGHT_YLABEL, fontsize=AXIS_LABEL_FONT)
    legend = ax_r.legend(fontsize=SMALL_FONT, frameon=False, ncol=1, loc="upper right")
    for text, cat in zip(legend.get_texts(), RIGHT_CATS):     # same colours as the left labels
        text.set_color(PALETTE[cat])
        text.set_fontweight("bold")
    ax_r.set_title(RIGHT_TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold")

    for ax in (ax_l, ax_r):   # no gridlines on the slide (fs.apply_rcparams turns a y-grid on)
        ax.grid(False)

    smallest = smallest_font(fig)
    if smallest < MIN_FONT:
        raise ValueError(f"text at {smallest} pt is below the {MIN_FONT} pt floor")

    written = []
    for ext in ("pdf", "png"):
        path = os.path.join(args.outdir, f"slide_combined_n2o_v2{suffix}.{ext}")
        fig.savefig(path, dpi=args.dpi)
        written.append(path)
    ylim_right = ax_r.get_ylim()
    pl.close(fig)

    # ---- companion values ----
    end_year = float(D["years"][D["end_idx"]])
    lines = [
        "slide_combined_n2o_v2 -- plotted values (C2 drawn in #3D9BD8)", "=" * 60, "",
        "LEFT: N2O emissions by IPCC (AR6) category, % of each category's median 2025.5 level.",
        f"Box-whisker column labelled '2100' = t = {end_year}. Labels beside the black bars are",
        "the MEDIAN across the category's scenarios (the bar is a median, not a mean).",
        "",
        f"{'category':<9}{'n':>5}{'median % of 2025':>18}{'Mt N2O/yr @2099.5':>20}",
    ]
    for cat in LEFT_CATS:
        b = D["by_cat"][cat]
        lines.append(f"{cat:<9}{b['n']:>5}{pct_values[cat]:>17.1f}%{b['abs_end_median']:>20.3f}")
    lines += [
        f"Left y-axis: 0 to {ylim_left[1]:.1f} % (shared with the five single-panel variants).",
        "",
        f"RIGHT: N2O-attributable removal burden after the net-zero GHG crossing, "
        f"{RIGHT_X_START:.0f}-{right.END_YEAR}, {', '.join(RIGHT_CATS)} only.",
        "Line = median across scenarios (after median over configs), band = 16th-84th pct;",
        "gated where n_active >= max(6, 0.6 x n_reached). n = scenarios reaching net-zero GHG",
        "(a different population from the left panel's).",
        "Scope check (C6/C7/C8 net-zero scenarios, expected 0): "
        + "; ".join(f"{c}/{a}={n}" for c, a, n in scope),
        "",
        f"{'category':<9}{'n_reached':>10}{'first point':>13}{'median there':>14}"
        f"{'median @2100':>14}{'median @2200':>14}  (GtCO2/yr)",
    ]
    for cat, idx, med, lo, hi in drawn:
        i2100 = int(np.argmin(np.abs(idx - 2099.5)))
        lines.append(f"{cat:<9}{n_reached[cat]:>10}{idx[0]:>13.1f}{med[0]:>14.3f}"
                     f"{med[i2100]:>14.3f}{med[-1]:>14.3f}")
    lines += [f"Right y-axis: 0 to {ylim_right[1]:.2f} GtCO2/yr (fitted to C2/C4 in the window).",
              "", f"Smallest text on the figure: {smallest} pt."]
    values_path = os.path.join(args.outdir, f"slide_combined_n2o_v2{suffix}_values.txt")
    with open(values_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    written.append(values_path)
    print("\n".join(lines[6:6 + len(LEFT_CATS) + 1]))
    print("Wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
