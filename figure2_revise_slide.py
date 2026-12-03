#!/usr/bin/env python
"""
figure2_revise_slide.py -- slide version (v5) of the Figure 2 fan (Panel C omitted),
in the same four Okabe-Ito hues as figure2_revise_v4.py.

Same drawing code: figure2_revise.panel_A_v3 / panel_B_v3 / add_ranking_key_v3
(unmodified), with the hue swapped by figure2_revise_v4.single_hue_base.
Slide changes only:
  * no suptitle and no italic caption (method notes -> figure2_revise_slide_notes.txt)
  * larger type: titles 14 pt (no "A."/"B."), axis labels 13 pt, ticks 12 pt,
    right-edge values 11 pt, "Zero N2O" 12 pt, key 11-12 pt
  * the right-edge value labels are de-cluttered with a gap sized for 11 pt text
    (figure2_revise._label_gap_in_data_units is wrapped for the duration of a build,
    so its nudging logic runs unchanged with a bigger gap)
  * the key's label keeps "not a confidence interval" (moved from the dropped caption)
  * 16:9-friendly canvas, 13.33 x 6.0 in, fixed size, PNG at 300 dpi for Google Slides

Outputs (default figures_n2o_revise/):
    figure2_revise_fan_v5_slide_{blue,vermillion,bluishgreen,purple}.{pdf,png}
    figure2_revise_slide_notes.txt
Run:  python figure2_revise_slide.py [--outdir DIR] [--dpi 300]
"""
import argparse
import contextlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402

import figure_style as fs  # noqa: E402
import figure2_revise as f2  # noqa: E402
from figure2_revise_v4 import HUES, single_hue_base  # noqa: E402

FIG_SIZE = (13.33, 6.0)
AX_A = [0.065, 0.31, 0.355, 0.58]
AX_B = [0.565, 0.31, 0.345, 0.58]
KEY_RECT = (0.33, 0.085, 0.34, 0.045)
TITLE_FONT, AXIS_LABEL_FONT, TICK_FONT = 14, 13, 12
EDGE_VALUE_FONT, ZERO_LABEL_FONT, KEY_TICK_FONT, KEY_LABEL_FONT = 11, 12, 11, 12
MIN_FONT = 11
EDGE_VALUE_SHIFT_YEARS = 1.5   # nudge the bigger edge values right of the bar/median tick
TITLES = ("N$_2$O Emissions Pathways (Ranked Ambition)",
          "Warming Attributable to the N$_2$O Pathway")
KEY_LABEL = ("N$_2$O ambition rank (percentile of scenarios) \u2014 not a confidence interval;"
             " black line = median")


@contextlib.contextmanager
def label_gap_for(points):
    """Run the original de-clutter with a gap sized for bigger edge-value text."""
    original = f2._label_gap_in_data_units

    def wider(ax, gap_points=10.0):
        return original(ax, gap_points=points)

    f2._label_gap_in_data_units = wider
    try:
        yield
    finally:
        f2._label_gap_in_data_units = original


def enlarge_panel_text(ax, title):
    for text in ax.texts:                      # edge values (6.3 pt) and "Zero N2O" (8.5 pt)
        size = text.get_fontsize()
        if size < 7:
            text.set_fontsize(EDGE_VALUE_FONT)
            x, y = text.get_position()
            text.set_position((x + EDGE_VALUE_SHIFT_YEARS, y))   # clear the median tick
        else:
            text.set_fontsize(ZERO_LABEL_FONT)
    ax.set_title(title, loc="left", fontsize=TITLE_FONT, fontweight="bold")
    ax.xaxis.label.set_size(AXIS_LABEL_FONT)
    ax.yaxis.label.set_size(AXIS_LABEL_FONT)
    ax.tick_params(labelsize=TICK_FONT)


def build(D, base, name, outdir, dpi):
    fs.apply_rcparams()
    pl.rcParams["savefig.bbox"] = "standard"      # fixed slide canvas
    fig = pl.figure(figsize=FIG_SIZE)
    ax_a, ax_b = fig.add_axes(AX_A), fig.add_axes(AX_B)
    with single_hue_base(*base), label_gap_for(EDGE_VALUE_FONT * 1.3):
        scheme = f2.panel_A_v3(ax_a, D, "single_hue")
        f2.panel_B_v3(ax_b, D, "single_hue")
        enlarge_panel_text(ax_a, TITLES[0])
        enlarge_panel_text(ax_b, TITLES[1])
        n_texts_before = len(fig.texts)
        f2.add_ranking_key_v3(fig, scheme, "single_hue", rect=KEY_RECT)
    key_ax = fig.axes[-1]
    for label in key_ax.get_xticklabels():
        label.set_fontsize(KEY_TICK_FONT)
    for text in fig.texts[n_texts_before:]:       # the key's own label
        text.set_text(KEY_LABEL)
        text.set_fontsize(KEY_LABEL_FONT)
        text.set_x(0.5)
        text.set_ha("center")
        text.set_y(KEY_RECT[1] - 0.02)
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
             if t.get_text().strip() and t.get_visible()]
    if min(sizes) < MIN_FONT:
        raise ValueError(f"{name}: text at {min(sizes)} pt is below {MIN_FONT} pt")
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible():
            box = t.get_window_extent(renderer)
            if box.x1 > fig.bbox.x1 + 1 or box.x0 < -1 or box.y0 < -1:
                raise ValueError(f"{name}: text {t.get_text()!r} runs off the canvas")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=dpi)
    pl.close(fig)
    return min(sizes)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_revise")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    D = f2.load_all()
    written = []
    for suffix, base in HUES.items():
        name = f"figure2_revise_fan_v5_slide_{suffix}"
        smallest = build(D, base, name, args.outdir, args.dpi)
        written += [os.path.join(args.outdir, f"{name}.{e}") for e in ("pdf", "png")]
        print(f"  {name}: smallest text {smallest} pt")

    notes = [
        "figure2_revise_slide -- method notes moved off the slide", "=" * 60, "",
        f"{D['n_scen']} AR6 scenarios (C1-C8, merged pool) x {D['n_cfg']} climate configs.",
        "Bands are the middle 50/80/90% of scenarios BY N2O AMBITION (not a confidence",
        "interval); black line = median (pct50). Numbers at the right edge of each panel are",
        "each band's actual value at 2200; labels nudged apart (with a leader line) where two",
        "values sit close together -- the colour blocks themselves are unaffected.",
        "Panel A: N2O emissions as % of the ar6 arm's 2026 level. Panel B: warming vs the",
        "ar6 arm (K). Dashed black line = Zero N2O from 2026. Grey span = pre-policy period.",
        "",
        "Drawn by figure2_revise.panel_A_v3 / panel_B_v3 / add_ranking_key_v3 (unmodified);",
        "hue swapped via figure2_revise_v4.single_hue_base; text enlarged after drawing.",
        *[f"  _v5_slide_{s}: {b} ({n})" for s, (b, n) in HUES.items()],
    ]
    path = os.path.join(args.outdir, "figure2_revise_slide_notes.txt")
    with open(path, "w") as f:
        f.write("\n".join(notes) + "\n")
    written.append(path)
    print("Wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
