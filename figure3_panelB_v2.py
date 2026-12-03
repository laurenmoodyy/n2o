#!/usr/bin/env python
"""
figure3_panelB_v2.py -- Figure 3 Panel B (N2O-attributable removal burden, net-zero
GHG anchor, calendar years to 2200) as a standalone single-axes figure, three
styling variants. Same data, same categories (C1-C5), same y quantity in all three.

Drawing: slide_panel_removal_burden.panel_B_calendar -- the copy of
figure3_revise.panel_B_calendar (same data path, 16-84% bands, gating rule).

  _v2_legend       original styling lifted to one panel: x from 2035, dotted 2100
                   marker, legend with n= counts (upper right).
  _v2_directlabel  no legend: "C1 (n=49)" etc. at the right-hand end of each line in
                   the line's colour; labels spread vertically with short leader lines
                   where line ends sit close together.
  _v2_crop2100     as _v2_directlabel, x from 2100, y-axis resized to the visible window.
  _v2_crop2070     as _v2_directlabel, x from 2070 (2100 marker kept), y resized likewise.

Review-slide styling: larger type (nothing under 11 pt, axis labels 13 pt), method
footnote moved to figure3_panelB_v2_notes.txt.

Read-only against postrun/. Outputs (default figures_n2o_revise/):
    figure3_revise_nzghg_panelB_v2_{legend,directlabel,crop2100,crop2070}.{pdf,png}
    figure3_panelB_v2_notes.txt
Run:  python figure3_panelB_v2.py [--outdir DIR]
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402

import figure_style as fs  # noqa: E402
import figure_revise_common as fc  # noqa: E402
import slide_panel_removal_burden as right  # noqa: E402

FIG_SIZE = (8.5, 5.6)
TICK_FONT, AXIS_LABEL_FONT, TITLE_FONT, LABEL_FONT, MIN_FONT = 12, 13, 14, 12, 11
TITLE = "What N$_2$O costs after the crossing"
ORIGINAL_X_START = 2035.0          # figure3_revise.panel_B_calendar's xlim start
CROP_X_START = 2100.0
X_START = {"legend": ORIGINAL_X_START, "directlabel": ORIGINAL_X_START,
           "crop2100": CROP_X_START, "crop2070": 2070.0}
XTICKS = {"crop2100": [2100, 2125, 2150, 2175, 2200],
          "crop2070": [2075, 2100, 2125, 2150, 2175, 2200]}
LABEL_GAP_PT = 3.0                 # clear space between stacked direct labels


def direct_labels(ax, drawn, n_reached):
    """Label each line at its right-hand end, in its colour; spread labels apart
    vertically (leader lines back to the true line end) where they would collide."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    from_px = ax.transData.inverted().transform
    line_h_px = (LABEL_FONT + LABEL_GAP_PT) * fig.dpi / 72.0

    ends = []
    for cat, idx, med, lo, hi in drawn:
        x_end, y_end = float(idx[-1]), float(med[-1])
        ends.append([cat, x_end, y_end, to_px((x_end, y_end))[1]])
    ends.sort(key=lambda e: e[3])                       # bottom -> top in pixels
    label_px = [e[3] for e in ends]
    for i in range(1, len(label_px)):                   # push up to clear the label below
        label_px[i] = max(label_px[i], label_px[i - 1] + line_h_px)
    # centre the stack on the line ends' own span so it does not drift upward
    shift = (np.mean([e[3] for e in ends]) - np.mean(label_px))
    label_px = [p + shift for p in label_px]
    for i in range(1, len(label_px)):
        label_px[i] = max(label_px[i], label_px[i - 1] + line_h_px)

    x_end_px = to_px((ends[0][1], ends[0][2]))[0]
    x_text_px = x_end_px + 0.35 * fig.dpi
    texts, moved = [], []
    for (cat, x_end, y_end, end_px), lab_px in zip(ends, label_px):
        colour = fs.AR6_CATEGORY_COLOR[cat]
        _, y_lab = from_px((x_text_px, lab_px))
        x_text, _ = from_px((x_text_px, lab_px))
        x_elbow, _ = from_px((x_end_px + 0.18 * fig.dpi, lab_px))
        ax.plot([x_end, x_elbow, x_text - (x_text - x_elbow) * 0.15], [y_end, y_lab, y_lab],
                color=colour, lw=0.9, clip_on=False, zorder=4)
        texts.append(ax.text(x_text, y_lab, f"{cat} (n={n_reached[cat]})", ha="left",
                             va="center", fontsize=LABEL_FONT, fontweight="bold",
                             color=fs.category_ink(cat), clip_on=False))
        if abs(lab_px - end_px) > 1.0:
            moved.append(cat)
    fig.canvas.draw()
    boxes = sorted((t.get_window_extent(renderer) for t in texts), key=lambda b: b.y0)
    for a, b in zip(boxes, boxes[1:]):
        if a.y1 > b.y0 + 0.5:
            raise ValueError("Direct labels still overlap after spreading -- needs a decision.")
    if max(b.x1 for b in boxes) > fig.bbox.x1:
        raise ValueError("Direct labels run off the right edge of the figure.")
    return moved


def build(dfB, n_reached, variant, outdir):
    fs.apply_rcparams()
    pl.rcParams.update({"xtick.labelsize": TICK_FONT, "ytick.labelsize": TICK_FONT,
                        "font.size": LABEL_FONT, "legend.fontsize": LABEL_FONT})
    fig, ax = pl.subplots(figsize=FIG_SIZE)
    x_start = X_START[variant]
    drawn = right.panel_B_calendar(ax, dfB, n_reached, right.END_YEAR, x_start,
                                   label_2100=(variant != "crop2100"))
    if variant in XTICKS:
        ax.set_xticks(XTICKS[variant])
    ax.set_title(TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold")
    moved = []
    if variant == "legend":
        ax.legend(fontsize=LABEL_FONT, frameon=False, ncol=1, loc="upper right")
        fig.subplots_adjust(left=0.13, right=0.96, bottom=0.12, top=0.91)
    else:
        fig.subplots_adjust(left=0.13, right=0.78, bottom=0.12, top=0.91)  # room for labels
        moved = direct_labels(ax, drawn, n_reached)
    smallest = min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
                   if t.get_text().strip() and t.get_visible())
    if smallest < MIN_FONT:
        raise ValueError(f"{variant}: text at {smallest} pt is below {MIN_FONT} pt")
    ylim = ax.get_ylim()
    name = f"figure3_revise_nzghg_panelB_v2_{variant}"
    for ext in ("pdf", "png"):     # fixed canvas (labels sit inside the right margin)
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=170, bbox_inches=None)
    pl.close(fig)
    return name, ylim, moved, drawn


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    scope = right._confirm_scope()
    dfB, n_reached = right.load_panelB_removal(right.ANCHOR)
    results = {v: build(dfB, n_reached, v, args.outdir)
               for v in ("legend", "directlabel", "crop2100", "crop2070")}
    for v, (name, ylim, moved, _) in results.items():
        print(f"  {name}: y {ylim[0]:.2f}-{ylim[1]:.2f} GtCO2/yr"
              + (f" | labels spread: {', '.join(moved) or 'none'}" if v != "legend" else ""))

    drawn = results["directlabel"][3]
    lines = [
        "figure3_panelB_v2 -- notes (method detail moved off the figure)", "=" * 64, "",
        "N2O-attributable removal burden = postrun/tierE/{cat}/zeroN2O_nzghg.npz 'removal',",
        "absolute, median over configs per scenario, then median (line) and 16th-84th",
        "percentiles (band) across scenarios, from each scenario's net-zero-GHG crossing on.",
        "Joined by scenario_id. Gated: drawn only where n_active >= max(6, 0.6 x n_reached).",
        "Genuine Tier E model output across the whole axis. Net GHG anchor = GWP100.",
        "C1-C5 only -- scope check (expected 0): "
        + "; ".join(f"{c}/{a}={n}" for c, a, n in scope),
        "n = scenarios in the category that reach net-zero GHG.", "",
        "y-axis: 0 to 5% above the highest 84th percentile in the plotted window.",
    ]
    for v, (name, ylim, moved, _) in results.items():
        lines.append(f"  {name}: x from {X_START[v]:.0f},"
                     f" y 0-{ylim[1]:.2f} GtCO2/yr"
                     + (f"; direct labels spread apart: {', '.join(moved) or 'none'}"
                        if v != "legend" else ""))
    lines += ["", "Line-end medians at 2199.5 (GtCO2/yr):"]
    lines += [f"  {cat} (n={n_reached[cat]}): {med[-1]:.3f}" for cat, idx, med, lo, hi in drawn]
    notes = os.path.join(args.outdir, "figure3_panelB_v2_notes.txt")
    with open(notes, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {notes}")


if __name__ == "__main__":
    main()
