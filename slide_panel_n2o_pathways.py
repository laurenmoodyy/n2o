#!/usr/bin/env python
"""
slide_panel_n2o_pathways.py -- single-panel slide version of Figure 1 Panel A
("N2O Emissions by AR6 Category"), one output per category triple.

Lifted from figure1_revise.py (left unmodified): panel_A_v4 and the N2O part
of load_data are COPIED here (not imported), because figure1_revise.py may be
restricted to other categories by a separate edit. Same colours
(fs.AR6_CATEGORY_COLOR), same 5-95% bands, same box-whisker construction
(5-95% whisker, 25-75% box, median bar), same 100% reference line.

Slide-only changes:
  * `cats` argument -- three categories per figure; the three boxes sit in
    evenly spaced slots and the freed margin carries each category's absolute
    2099.5 N2O level (Mt N2O/yr, pooled median across scenario x config --
    exact, since Tier B N2O emissions are config-invariant; no band attached).
  * Shared y-axis across the five variants, computed from the categories used
    in those five only (C1, C2, C4, C6, C7).
  * Type scaled for projection (min 12 pt; axis + tick labels 13 pt), title
    without the "A." prefix, no method footnote (it goes to the companion file).
  * Fixed 6 x 4.5 in canvas (no bbox_inches="tight"), dpi 200, PDF + PNG.

Units: postrun/tierB/n2o.npz is Mt N2O/yr (postrun_manifest.UNITS, asserted at
run time) -- so NO 44/28 conversion is applied.

Read-only against postrun/ (merged tiers via figure_revise_common).
Run:  python slide_panel_n2o_pathways.py [--outdir DIR]
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402

import figure_style as fs  # noqa: E402
import figure_revise_common as fc  # noqa: E402
import postrun_manifest  # noqa: E402

VARIANTS = {
    "_C1C4C7": ["C1", "C4", "C7"],
    "_C2C4C7": ["C2", "C4", "C7"],
    "_C2C4C6": ["C2", "C4", "C6"],
    "_C4C6C7": ["C4", "C6", "C7"],
    "_C1C4C6": ["C1", "C4", "C6"],
}
ALL_VARIANT_CATS = sorted({c for cats in VARIANTS.values() for c in cats})

# --- copied from figure1_revise.py (values unchanged) ---
END_YEAR = 2099.5
REF_YEAR = 2025.5
START_YEAR_V2 = 2025.0
BOX_W_V2 = 0.8

# --- slide-only layout ---
SLOT_STEP = 6.0           # evenly spaced box slots (years) for three boxes
FIRST_SLOT = 4.0
LABEL_GAP = 2.5           # years between last box and the Mt labels
LABEL_ROOM = 17.0         # years of margin reserved for the Mt labels
FIG_SIZE = (6.0, 4.5)
DPI = 200
TICK_FONT = 13
AXIS_LABEL_FONT = 13
TITLE_FONT = 14
SMALL_FONT = 12           # floor for every other piece of text
MIN_FONT = 12
TITLE = "N$_2$O Emissions by AR6 Category"
EXPECTED_N2O_UNIT = "Mt N2O/yr"


# ============================================================
# Data -- copy of the N2O part of figure1_revise.load_data, plus the absolute
# 2099.5 level per category.
# ============================================================
def load_data(cats):
    unit = postrun_manifest.UNITS.get("n2o")
    if unit != EXPECTED_N2O_UNIT:
        raise ValueError(f"postrun/tierB/n2o.npz: expected units {EXPECTED_N2O_UNIT!r} "
                         f"(postrun_manifest.UNITS['n2o']), found {unit!r} -- "
                         "the absolute labels would need a conversion; stopping.")
    sidx = fc.scenario_index()
    n2o_p50, tp, grid = fc.tier_b_arm_p50("n2o", "ar6", fc.arm_names())
    if grid != "timepoints":
        raise ValueError(f"postrun/tierB/n2o.npz: expected grid 'timepoints', found {grid!r}")
    mask = tp <= END_YEAR + 1e-6
    years = tp[mask]
    n2o = n2o_p50[:, mask]
    ref_idx = int(np.argmin(np.abs(years - REF_YEAR)))
    end_idx = len(years) - 1
    if abs(years[end_idx] - END_YEAR) > 1e-6:
        raise ValueError(f"postrun/index.npz timepoints: expected last point <= "
                         f"{END_YEAR} to be {END_YEAR}, found {years[end_idx]}")

    by_cat = {}
    for cat in cats:
        gi = sidx[sidx.category == cat].global_idx.values
        if len(gi) == 0:
            raise ValueError(f"postrun/scenario_index.npz: no scenarios for category {cat}")
        n2o_cat = n2o[gi]
        if not np.isfinite(n2o_cat[:, [ref_idx, end_idx]]).all():
            raise ValueError(f"postrun/tierB/n2o.npz: non-finite N2O for {cat} at "
                             f"{REF_YEAR} or {END_YEAR}")
        ref = np.median(n2o_cat[:, ref_idx])
        by_cat[cat] = dict(pct=n2o_cat / ref * 100.0, n=len(gi),
                           abs_end_median=float(np.median(n2o_cat[:, end_idx])),
                           abs_ref_median=float(ref))
    return dict(years=years, ref_idx=ref_idx, end_idx=end_idx, by_cat=by_cat)


def _panel_A_ylim(by_cat, cats):
    """Copy of figure1_revise._panel_A_ylim with an explicit category list."""
    lo, hi = np.inf, -np.inf
    for cat in cats:
        pct = by_cat[cat]["pct"]
        lo = min(lo, float(np.percentile(pct, 5, axis=0).min()))
        hi = max(hi, float(np.percentile(pct, 95, axis=0).max()))
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def _endpoint_label(ax, x_box, y_text, cat, color, fontsize=SMALL_FONT):
    ax.text(x_box, y_text, cat, ha="center", va="bottom", fontsize=fontsize,
            fontweight="bold", color=color, clip_on=False)


# ============================================================
# Panel -- copy of panel_A_v4
# ============================================================
def panel_A_v4(ax, D, with_ci, with_box, cats, ylim, slot_step=SLOT_STEP, label_room=LABEL_ROOM,
               title=TITLE, palette=None):
    """Copy of figure1_revise.panel_A_v4 as of 2026-12-01, plus a `cats` argument (slide)."""
    palette = palette or fs.AR6_CATEGORY_COLOR   # optional per-category colour override
    years, end_idx = D["years"], D["end_idx"]
    box_offsets = {c: FIRST_SLOT + slot_step * i for i, c in enumerate(cats)}  # slide: even slots
    meds = {}
    for cat in cats:
        pct = D["by_cat"][cat]["pct"]
        color = palette[cat]
        med = np.median(pct, axis=0)
        meds[cat] = med
        ax.plot(years, med, color=color, lw=2.6, zorder=3)
        if with_ci:
            ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                            color=color, alpha=0.14, lw=0, zorder=2)

    ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7, zorder=1)
    ax.axhline(0, color="lightgrey", lw=0.9, zorder=1)

    box_start = 2100.0
    if with_box:
        last_box = box_start + box_offsets[cats[-1]] + BOX_W_V2
        box_area_end = last_box + LABEL_GAP + label_room   # slide: room for labels
        ax.axvspan(box_start, box_area_end, color="white", zorder=2, lw=0)
        for cat in cats:
            pct = D["by_cat"][cat]["pct"]
            color = palette[cat]
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals)
            x = box_start + box_offsets[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, zorder=5, clip_on=False)
            ax.fill_betweenx([p25, p75], x - BOX_W_V2, x + BOX_W_V2, color=color, alpha=0.65,
                             zorder=5, clip_on=False)
            ax.plot([x - BOX_W_V2, x + BOX_W_V2], [center_v, center_v], color="black", lw=1.8,
                    zorder=6, clip_on=False)
            ax.plot([years[end_idx]], [meds[cat][end_idx]], marker="o", color=color, ms=4.5,
                    mec="white", mew=0.5, zorder=6, clip_on=False)
            _endpoint_label(ax, x, p95 + 2, cat, color)
        ax.set_xlim(START_YEAR_V2, box_area_end)
        ax.set_xticks([2025, 2050, 2075, 2100])
        ax.spines["bottom"].set_bounds(START_YEAR_V2, 2100.0)
    else:
        for cat in cats:
            ax.annotate(cat, (years[end_idx], meds[cat][end_idx]), xytext=(4, 0),
                        textcoords="offset points", fontsize=SMALL_FONT, fontweight="bold",
                        color=palette[cat], va="center", clip_on=False)
        ax.set_xlim(START_YEAR_V2, years.max() + 3)
        ax.set_xticks([2025, 2050, 2075, 2100])

    ax.set_ylim(0, ylim[1])
    ax.set_xlabel("Year", fontsize=AXIS_LABEL_FONT)
    ax.set_ylabel("N$_2$O emissions (% of 2025 level)", fontsize=AXIS_LABEL_FONT)
    box_note = "" if with_box else ", box-whisker omitted"
    ax.set_title(f"{title}{box_note}", loc="left", fontsize=TITLE_FONT, fontweight="bold")
    return box_offsets


# ============================================================
# Slide-only annotation: absolute N2O level beside the box column
# ============================================================
def annotate_absolute_levels(ax, D, cats, box_offsets, ylim_top):
    """Mt N2O/yr labels to the right of the box column, at each box's median
    height (nudged apart vertically if two would overlap)."""
    end_idx = D["end_idx"]
    x_label = 2100.0 + box_offsets[cats[-1]] + BOX_W_V2 + LABEL_GAP
    min_sep = 0.075 * ylim_top
    rows = []
    for cat in cats:
        end_vals = D["by_cat"][cat]["pct"][:, end_idx]
        rows.append([cat, float(np.median(end_vals))])
    rows.sort(key=lambda r: r[1])
    for i in range(1, len(rows)):            # push upward to keep labels apart
        rows[i][1] = max(rows[i][1], rows[i - 1][1] + min_sep)
    for cat, y in rows:
        value = D["by_cat"][cat]["abs_end_median"]
        ax.text(x_label, y, f"{value:.2f}", ha="left", va="center", fontsize=SMALL_FONT,
                fontweight="bold", color=fs.category_ink(cat), zorder=7, clip_on=False)
    column_centre = 2100.0 + (box_offsets[cats[0]] + box_offsets[cats[-1]]) / 2
    # "2100" sits under the box column (whiskers never reach the floor; C-labels sit on top).
    ax.text(column_centre, ylim_top * 0.02, "2100", ha="center", va="bottom",
            fontsize=SMALL_FONT, fontweight="bold", color="0.25", zorder=7)
    ax.text(x_label, ylim_top * 0.02, "Mt N$_2$O\n/yr", ha="left", va="bottom",
            fontsize=SMALL_FONT, color="0.25", zorder=7, linespacing=1.0)


def smallest_font(fig):
    return min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
               if t.get_text().strip() and t.get_visible())


def build_variant(D, cats, ylim, outdir, suffix):
    fs.apply_rcparams()
    # savefig.bbox: fs.apply_rcparams sets "tight"; the slide needs exactly 6 x 4.5 in.
    pl.rcParams.update({"xtick.labelsize": TICK_FONT, "ytick.labelsize": TICK_FONT,
                        "font.size": SMALL_FONT,
                        "savefig.bbox": "standard"})
    fig, ax = pl.subplots(figsize=FIG_SIZE)
    box_offsets = panel_A_v4(ax, D, with_ci=True, with_box=True, cats=cats, ylim=ylim)
    annotate_absolute_levels(ax, D, cats, box_offsets, ylim[1])
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.14, top=0.90)
    smallest = smallest_font(fig)
    if smallest < MIN_FONT:
        raise ValueError(f"{suffix}: text at {smallest} pt is below the {MIN_FONT} pt floor")
    paths = []
    for ext in ("pdf", "png"):
        path = os.path.join(outdir, f"slide_panel_n2o_pathways{suffix}.{ext}")
        fig.savefig(path, dpi=DPI)     # fixed 6 x 4.5 in -- no bbox_inches="tight"
        paths.append(path)
    pl.close(fig)
    return paths, smallest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_slides",
                    help="output folder (default: figures_n2o_slides)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    D = load_data(ALL_VARIANT_CATS)
    ylim = _panel_A_ylim(D["by_cat"], ALL_VARIANT_CATS)
    print(f"Shared y-axis from {ALL_VARIANT_CATS}: 0 to {ylim[1]:.1f} %")

    written = []
    for suffix, cats in VARIANTS.items():
        paths, smallest = build_variant(D, cats, ylim, args.outdir, suffix)
        written += paths
        print(f"  {suffix}: {', '.join(cats)}  (smallest text {smallest} pt)")

    end_year = float(D["years"][D["end_idx"]])
    lines = [
        "slide_panel_n2o_pathways -- labelled values and method notes",
        "=" * 64, "",
        "Absolute N2O level shown beside the box-whisker column (labelled '2100' on the",
        f"figure; the data point is t = {end_year} -- the last AR6 timepoint before the",
        "post-2100 freeze convention).",
        "Source: postrun/tierB/n2o.npz, arm 'ar6', p50 column (config-invariant -- asserted",
        "by figure_revise_common.tier_b_arm_p50), median across the category's scenarios",
        "= pooled median across (scenario x config). Exact; no uncertainty band attached.",
        f"Units: {postrun_manifest.UNITS['n2o']} (postrun_manifest.UNITS) -- NO 44/28 "
        "conversion applied.", "",
        f"{'category':<9}{'n':>5}{'2025.5 median':>16}{f'{end_year} median':>16}  (Mt N2O/yr)",
    ]
    for cat in ALL_VARIANT_CATS:
        b = D["by_cat"][cat]
        lines.append(f"{cat:<9}{b['n']:>5}{b['abs_ref_median']:>16.3f}{b['abs_end_median']:>16.3f}")
    lines += [
        "", "Variants:",
        *[f"  slide_panel_n2o_pathways{s}: {', '.join(c)}" for s, c in VARIANTS.items()],
        "",
        f"Shared y-axis: 0 to {ylim[1]:.2f} % of 2025 level, from the 5-95% bands of "
        f"{', '.join(ALL_VARIANT_CATS)} only (not all eight categories).",
        "",
        "Note: C1 sits ABOVE C2 and C4 at 2100 in absolute N2O -- non-monotonic with",
        "ambition. Real feature of the data; not reordered or rescaled.",
        "",
        "Method notes (dropped from the slide, kept here):",
        "  N2O emissions by AR6 category with 5-95% bands -- median across each category's",
        "  scenarios (Tier B, ar6 arm, config-invariant); box-whisker at right = 2099.5",
        "  spread (whisker 5-95%, box 25-75%, bar = median), axis cut off at 2100.",
        "  Each line is normalised to its category's median 2025.5 level.",
        "  Panel code: copy of figure1_revise.panel_A_v4 as of 2026-12-01, plus `cats`,",
        "  evenly spaced box slots, and slide font sizes.",
    ]
    numbers_path = os.path.join(args.outdir, "slide_panel_n2o_pathways_values.txt")
    with open(numbers_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    written.append(numbers_path)
    print("Wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
