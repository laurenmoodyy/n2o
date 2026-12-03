#!/usr/bin/env python
"""
figure1_revise_v6.py -- Figure 1 (v5 combined layout) for five category triples,
restyled in the review-slide visual language.

Panel A: slide_panel_n2o_pathways.panel_A_v4 -- the copy of figure1_revise.panel_A_v4
         with a `cats` argument and evenly spaced box slots (5-95% bands and the 2100
         box-whisker column unchanged).
Panel B: the v5 KDE "eggs", drawn by figure1_revise's own helpers (_fried_egg_hdi,
         _panel_B_frame_v3, figure_revise_common.kde_grid) for the three categories.
         Labels sit at each egg's own KDE peak; the v5 manual offsets
         (figure1_revise.LABEL_OFFSET_V5) are applied only to categories whose
         peak-placed labels would actually overlap (reported per variant).

Review-slide styling: category labels in their own colours (no legend box), larger
type (nothing under 11 pt, axis labels 13 pt), no suptitle or italic footnote (moved
to figure1_revise_v6_notes.txt). The heavy reference lines stay where the original
has them (100% line in Panel A, net-zero-CO2 line in Panel B).

Shared Panel A y-axis across the five variants, from C1/C2/C4/C6/C7 only. Panel B
uses the original fixed XLIM/YLIM, already shared.

Read-only against postrun/ (merged tiers via figure_revise_common).
Outputs (default figures_n2o_revise/):
    figure1_revise_combined_v6_{C1C4C7,C2C4C7,C2C4C6,C4C6C7,C1C4C6}.{pdf,png}
    figure1_revise_v6_notes.txt
Run:  python figure1_revise_v6.py [--outdir DIR]
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

import figure_style as fs  # noqa: E402
import figure_revise_common as fc  # noqa: E402
import figure1_revise as f1  # noqa: E402
import slide_panel_n2o_pathways as left  # noqa: E402

VARIANTS = {
    "C1C4C7": ["C1", "C4", "C7"],
    "C2C4C7": ["C2", "C4", "C7"],
    "C2C4C6": ["C2", "C4", "C6"],
    "C4C6C7": ["C4", "C6", "C7"],
    "C1C4C6": ["C1", "C4", "C6"],
}
ALL_VARIANT_CATS = sorted({c for cats in VARIANTS.values() for c in cats})

FIG_SIZE = (17.5, 7.2)          # same canvas as build_combined_v5
TICK_FONT, AXIS_LABEL_FONT, TITLE_FONT, LABEL_FONT, MIN_FONT = 12, 13, 14, 12, 11
SLOT_STEP = 6.0                 # evenly spaced box slots for three boxes
LABEL_ROOM = 1.0                # margin after the last box (no extra labels here)
PANEL_A_TITLE = "A.  N$_2$O Emissions by AR6 Category"
PANEL_B_TITLE = "B.  N$_2$O vs CO$_2$ Emissions Reduction (2100)"


def load_reductions():
    """Per-scenario N2O and CO2 (FFI+AFOLU) reduction 2025.5 -> 2099.5, as in
    figure1_revise.load_data (copied so a category restriction there cannot leak in)."""
    sidx = fc.scenario_index()
    arm_list = fc.arm_names()
    n2o, tp, grid = fc.tier_b_arm_p50("n2o", "ar6", arm_list)
    co2ffi, _, _ = fc.tier_b_arm_p50("co2_ffi", "ar6", arm_list)
    co2af, _, _ = fc.tier_b_arm_p50("co2_afolu", "ar6", arm_list)
    if grid != "timepoints":
        raise ValueError(f"postrun/tierB/n2o.npz: expected grid 'timepoints', found {grid!r}")
    ref_idx = int(np.argmin(np.abs(tp - f1.REF_YEAR)))
    end_idx = int(np.argmin(np.abs(tp - f1.END_YEAR)))
    if abs(tp[end_idx] - f1.END_YEAR) > 1e-6:
        raise ValueError(f"postrun/index.npz: no timepoint at {f1.END_YEAR}")
    co2 = co2ffi + co2af
    return dict(reduction_n2o=-(n2o[:, end_idx] / n2o[:, ref_idx] - 1.0) * 100.0,
                reduction_co2=-(co2[:, end_idx] / co2[:, ref_idx] - 1.0) * 100.0,
                category=sidx["category"].values)


def labels_overlap(ax, texts, pad_px=2):
    renderer = ax.figure.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer).expanded(1.0, 1.0) for t in texts]
    pairs = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a.x0 - pad_px < b.x1 and b.x0 - pad_px < a.x1 and \
                    a.y0 - pad_px < b.y1 and b.y0 - pad_px < a.y1:
                pairs.append((i, j))
    return pairs


def panel_B_eggs(ax, R, cats):
    """v5 egg panel for `cats`: figure1_revise's own _fried_egg_hdi / frame; labels at
    each KDE peak, falling back to LABEL_OFFSET_V5 only for labels that overlap."""
    x, y, category = R["reduction_n2o"], R["reduction_co2"], R["category"]
    peaks = {}
    for c in cats:
        s = category == c
        f1._fried_egg_hdi(ax, x[s], y[s], fs.AR6_CATEGORY_COLOR[c])
        XX, YY, ZZ, _ = fc.kde_grid(x[s], y[s], f1.XLIM, f1.YLIM, n=150)
        iy, ix = np.unravel_index(np.argmax(ZZ), ZZ.shape)
        peaks[c] = (float(XX[iy, ix]), float(YY[iy, ix]))
    f1._panel_B_frame_v3(ax, arrow_fontsize=LABEL_FONT)
    ax.set_xlabel(ax.get_xlabel(), fontsize=AXIS_LABEL_FONT)
    ax.set_ylabel(ax.get_ylabel(), fontsize=AXIS_LABEL_FONT)

    texts = []
    for c in cats:
        texts.append(ax.text(*peaks[c], c, fontsize=LABEL_FONT, fontweight="bold",
                             color=fs.category_ink(c), ha="center", va="center", zorder=10,
                             path_effects=[pe.withStroke(linewidth=2.6, foreground="white")]))
    ax.figure.canvas.draw()
    nudged = []
    for i, j in labels_overlap(ax, texts):
        for k in (i, j):
            c = cats[k]
            if c not in nudged:
                dx, dy = f1.LABEL_OFFSET_V5[c]
                texts[k].set_position((peaks[c][0] + dx, peaks[c][1] + dy))
                nudged.append(c)
    if nudged:
        ax.figure.canvas.draw()
        if labels_overlap(ax, texts):
            raise ValueError(f"Panel B labels {cats} still overlap after LABEL_OFFSET_V5 -- "
                             "needs a manual decision.")
    ax.set_title(PANEL_B_TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold")
    return peaks, nudged


def smallest_font(fig):
    return min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
               if t.get_text().strip() and t.get_visible())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    D = left.load_data(ALL_VARIANT_CATS)
    ylim = left._panel_A_ylim(D["by_cat"], ALL_VARIANT_CATS)
    R = load_reductions()

    report = []
    for suffix, cats in VARIANTS.items():
        fs.apply_rcparams()
        pl.rcParams.update({"xtick.labelsize": TICK_FONT, "ytick.labelsize": TICK_FONT,
                            "font.size": LABEL_FONT})
        fig, (ax_a, ax_b) = pl.subplots(1, 2, figsize=FIG_SIZE)
        left.panel_A_v4(ax_a, D, with_ci=True, with_box=True, cats=cats, ylim=ylim,
                        slot_step=SLOT_STEP, label_room=LABEL_ROOM, title=PANEL_A_TITLE)
        peaks, nudged = panel_B_eggs(ax_b, R, cats)
        fig.tight_layout()
        smallest = smallest_font(fig)
        if smallest < MIN_FONT:
            raise ValueError(f"{suffix}: text at {smallest} pt is below {MIN_FONT} pt")
        name = f"figure1_revise_combined_v6_{suffix}"
        fc.save_fig(fig, args.outdir, name)
        pl.close(fig)
        end = {c: float(np.median(D["by_cat"][c]["pct"][:, D["end_idx"]])) for c in cats}
        report.append((suffix, cats, peaks, nudged, end))
        print(f"  {suffix}: label nudging {'applied to ' + ', '.join(nudged) if nudged else 'NOT needed'}"
              f" | smallest text {smallest} pt")

    lines = [
        "figure1_revise_v6 -- notes (method detail moved off the figure)", "=" * 64, "",
        "Panel A: N2O emissions by AR6 category with 5-95% bands -- median across each",
        "category's scenarios (Tier B, ar6 arm, config-invariant). Box-whisker at right =",
        "2099.5 spread (whisker 5-95%, box 25-75%, bar = median), axis cut off at 2100.",
        "Each line normalised to its category's median 2025.5 level.",
        f"Shared Panel A y-axis: 0 to {ylim[1]:.1f} % of 2025 (from {', '.join(ALL_VARIANT_CATS)} only).",
        "",
        "Panel B: 50%/90% highest-density regions per category (scipy.stats.gaussian_kde,",
        "Scott's rule); each egg labelled at its own KDE peak. Both axes: % reduction",
        "2025.5 -> 2099.5 relative to each scenario's own 2025.5 level; CO2 = FFI + AFOLU,",
        "not clipped at 100% (net-negative CO2 reads > 100%).", "",
        "Per variant (Panel A medians at 2099.5 as % of 2025; Panel B peak positions):",
    ]
    for suffix, cats, peaks, nudged, end in report:
        lines.append(f"  _v6_{suffix}: " + "; ".join(f"{c} {end[c]:.1f}%" for c in cats)
                     + f" | peaks " + "; ".join(f"{c} ({peaks[c][0]:.0f}, {peaks[c][1]:.0f})"
                                                for c in cats)
                     + f" | LABEL_OFFSET_V5 used: {', '.join(nudged) if nudged else 'none'}")
    lines += ["", "C1 sits above C2 and C4 at 2100 (absolute 6.95 vs 6.53 / 6.74 Mt N2O/yr):",
              "non-monotonic with ambition. Real feature of the data; not reordered."]
    notes = os.path.join(args.outdir, "figure1_revise_v6_notes.txt")
    with open(notes, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {notes}")


if __name__ == "__main__":
    main()
