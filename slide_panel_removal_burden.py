#!/usr/bin/env python
"""
slide_panel_removal_burden.py -- single-panel slide version of Figure 3 Panel B
("What N2O costs after the crossing"), net-zero GHG anchor. Writes two
versions: x from 2100 (slide_panel_removal_burden.*) and x from 2070
(slide_panel_removal_burden_2070.*).

Lifted from figure3_revise.py (left unmodified): panel_B_calendar,
load_panelB_removal, _gated_series and _confirm_scope are COPIED here (not
imported), so an edit to figure3_revise.py cannot change this slide. Same
colours (fs.AR6_CATEGORY_COLOR), same 16-84% bands, same gating rule
(n_active >= max(6, 0.6 x n_reached)), same legend with n= counts.

Slide-only changes:
  * x-axis starts at 2100 (smooth part only) or 2070 (_2070 version; lines
    begin once enough scenarios have crossed, 2072.5-2094.5 by category, so the
    early stretch is jagged). Original starts at 2035. The dotted "2100"
    marker from the original is drawn whenever 2100 is inside the axis.
  * y-axis fitted to the plotted window (from 0 to just above the highest band).
  * Type scaled for projection (min 12 pt; axis + tick labels 13 pt), title
    without the "B." prefix, no method footnote (it goes to the companion file).
  * Fixed 6 x 4.5 in canvas (no bbox_inches="tight"), dpi 200, PDF + PNG.

Categories: C1-C5. C6/C7/C8 have zero scenarios reaching net-zero GHG
(asserted at run time by _confirm_scope).

Read-only against postrun/ (merged tiers via figure_revise_common).
Run:  python slide_panel_removal_burden.py [--outdir DIR]
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl  # noqa: E402

import figure_style as fs  # noqa: E402
import figure_revise_common as fc  # noqa: E402

# --- copied from figure3_revise.py (values unchanged) ---
NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]
ANCHOR_ARM = {"nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg"}
MIN_N, MIN_FRAC = 6, 0.6

# --- slide settings ---
ANCHOR = "nzghg"
END_YEAR = 2199.5
FIG_SIZE = (6.0, 4.5)
DPI = 200
TICK_FONT = 13
AXIS_LABEL_FONT = 13
TITLE_FONT = 14
SMALL_FONT = 12
MIN_FONT = 12
TITLE = "What N$_2$O costs after the crossing"


# ============================================================
# Copies from figure3_revise.py
# ============================================================
def _confirm_scope():
    """Copy of figure3_revise._confirm_scope (C6/C7/C8 must have no net-zero scenarios)."""
    meta = fc.scenario_metadata()
    lines = []
    for cat in ["C6", "C7", "C8"]:
        for anchor in ("nzco2", "nzghg"):
            n = int(meta[(meta.category == cat)][f"reached_{anchor}"].sum())
            lines.append((cat, anchor, n))
    bad = [(c, a, n) for c, a, n in lines if n != 0]
    if bad:
        raise ValueError(f"postrun/scenario_metadata.csv: expected 0 net-zero scenarios for "
                         f"C6/C7/C8, found {bad} -- the C1-C5 scope is stale")
    return lines


def load_panelB_removal(anchor):
    """Copy of figure3_revise.load_panelB_removal as of 2026-12-01."""
    arm = ANCHOR_ARM[anchor]
    frames = []
    n_reached = {}
    for cat in NZ_CATEGORIES:
        te = fc.load_tier_e(cat, arm)   # raises FileNotFoundError naming the file
        if te is None:
            raise ValueError(f"postrun/tierE/{cat}/{arm}.npz is an empty placeholder -- "
                             f"expected removal data for {cat} (net-zero GHG category)")
        removal, tp, p0, sids = te["removal"], te["timepoints"], te["p0"], [str(s) for s in te["scenario_ids"]]
        if not (removal.shape[1] == len(sids) == len(p0)):
            raise ValueError(f"postrun/tierE/{cat}/{arm}.npz: array-length mismatch "
                             f"(removal {removal.shape}, {len(sids)} ids, {len(p0)} p0)")
        n_reached[cat] = len(sids)
        config_med = np.median(removal, axis=2)          # (nt, nscen) -- median over config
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
    df = pd.concat(frames, ignore_index=True)
    df["years_since_t0"] = np.round(df["year"] - df["t0"])
    return df, n_reached


def _gated_series(df, cat, group_col, n_reached_cat, min_n=MIN_N, min_frac=MIN_FRAC):
    """Copy of figure3_revise._gated_series (median, 16th/84th percentiles, gated)."""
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


def panel_B_calendar(ax, dfB, n_reached, end_year, x_start, cats=NZ_CATEGORIES,
                     label_2100=True, palette=None):
    """Copy of figure3_revise.panel_B_calendar as of 2026-12-01; x starts at x_start (slide),
    y fitted to the visible window."""
    palette = palette or fs.AR6_CATEGORY_COLOR   # optional per-category colour override
    visible_hi = 0.0
    drawn = []
    for cat in cats:
        idx, med, lo, hi = _gated_series(dfB, cat, "year", n_reached.get(cat, 0))
        m = (idx <= end_year + 1e-6) & (idx >= x_start - 0.5)      # slide: crop at x_start
        if not m.any():
            raise ValueError(f"{cat}: no gated removal-burden points in {x_start}-{end_year} "
                             f"(postrun/tierE/{cat}/{ANCHOR_ARM[ANCHOR]}.npz)")
        color = palette[cat]
        ax.plot(idx[m], med[m], color=color, lw=2.2, zorder=3, label=f"{cat} (n={n_reached[cat]})")
        ax.fill_between(idx[m], lo[m], hi[m], color=color, alpha=0.15, lw=0, zorder=2)
        visible_hi = max(visible_hi, float(hi[m].max()))
        drawn.append((cat, idx[m], med[m], lo[m], hi[m]))
    ax.set_ylim(0, visible_hi * 1.05)
    if x_start < 2100 < end_year:          # original mark2100 marker, slide-sized text
        ax.axvline(2100, color="0.4", lw=0.8, ls=":", zorder=5)
        if label_2100:
            ax.text(2101, visible_hi * 1.05, " 2100", fontsize=SMALL_FONT, color="0.4", va="top")
    ax.set_xlim(x_start, np.ceil(end_year))
    ax.set_xlabel("calendar year", fontsize=AXIS_LABEL_FONT)
    ax.set_ylabel("N$_2$O-attributable removal burden\n(GtCO$_2$/yr, absolute)",
                  fontsize=AXIS_LABEL_FONT)
    return drawn


def smallest_font(fig):
    return min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
               if t.get_text().strip() and t.get_visible())


# Two versions, both written on every run: (x-axis start, filename suffix, x ticks)
VERSIONS = [
    (2100.0, "", [2100, 2125, 2150, 2175, 2200]),
    (2070.0, "_2070", [2075, 2100, 2125, 2150, 2175, 2200]),
]


def build_version(dfB, n_reached, scope, x_start, suffix, xticks, outdir):
    fs.apply_rcparams()
    # savefig.bbox: fs.apply_rcparams sets "tight"; the slide needs exactly 6 x 4.5 in.
    pl.rcParams.update({"xtick.labelsize": TICK_FONT, "ytick.labelsize": TICK_FONT,
                        "font.size": SMALL_FONT,
                        "savefig.bbox": "standard", "legend.fontsize": SMALL_FONT})
    fig, ax = pl.subplots(figsize=FIG_SIZE)
    drawn = panel_B_calendar(ax, dfB, n_reached, END_YEAR, x_start)
    ax.set_xticks(xticks)
    ax.legend(fontsize=SMALL_FONT, frameon=False, ncol=1, loc="upper right")
    ax.set_title(TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold")
    fig.subplots_adjust(left=0.16, right=0.95, bottom=0.14, top=0.90)
    smallest = smallest_font(fig)
    if smallest < MIN_FONT:
        raise ValueError(f"{suffix or 'base'}: text at {smallest} pt is below the {MIN_FONT} pt floor")

    written = []
    for ext in ("pdf", "png"):
        path = os.path.join(outdir, f"slide_panel_removal_burden{suffix}.{ext}")
        fig.savefig(path, dpi=DPI)     # fixed 6 x 4.5 in -- no bbox_inches="tight"
        written.append(path)
    ylim_top = ax.get_ylim()[1]
    pl.close(fig)

    first_col = f"median @{x_start:.0f}+"
    lines = [
        f"slide_panel_removal_burden{suffix} -- plotted values and method notes", "=" * 64, "",
        f"Anchor: net-zero GHG ({ANCHOR_ARM[ANCHOR]}). Window plotted: {x_start:.0f}-{END_YEAR}.",
        "Categories plotted: " + ", ".join(c for c, *_ in drawn),
        "Scope check (scenarios reaching each anchor, expected 0): "
        + "; ".join(f"{c}/{a}={n}" for c, a, n in scope),
        "",
        f"{'category':<9}{'n_reached':>10}{'first median':>14}{'median @2200':>14}"
        f"{'first 16-84%':>18}  (GtCO2/yr)",
    ]
    for cat, idx, med, lo, hi in drawn:
        lines.append(f"{cat:<9}{n_reached[cat]:>10}{med[0]:>14.3f}{med[-1]:>14.3f}"
                     f"{f'{lo[0]:.2f}-{hi[0]:.2f}':>18}   (first point t={idx[0]}, last t={idx[-1]})")
    lines += [
        "",
        f"y-axis: 0 to {ylim_top:.2f} GtCO2/yr (5% above the highest 84th percentile in the window).",
        "",
        "Method notes (dropped from the slide, kept here):",
        "  N2O-attributable removal burden = postrun/tierE/{cat}/zeroN2O_nzghg.npz 'removal',",
        "  absolute, median over configs per scenario, then median (line) and 16th-84th",
        "  percentiles (band) across scenarios, plotted from each scenario's crossing year on.",
        "  Joined by scenario_id. Gated: drawn only where n_active >= max(6, 0.6 x n_reached).",
        "  Genuine Tier E model output across the whole axis (unaffected by the post-2100",
        "  emissions-freeze convention). Net GHG anchor = GWP100 (CH4=28.4, N2O=273).",
        "  C1-C5 only: C6/C7/C8 have zero scenarios reaching net-zero GHG.",
        "  n = scenarios in the category that reach net-zero GHG (a different population",
        "  from Figure 1's n).",
        f"  Panel code: copy of figure3_revise.panel_B_calendar as of 2026-12-01 (x from "
        f"{x_start:.0f},",
        "  y fitted to the window, slide font sizes; dotted 2100 marker when 2100 is inside).",
    ]
    values_path = os.path.join(outdir, f"slide_panel_removal_burden{suffix}_values.txt")
    with open(values_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    written.append(values_path)
    return written, smallest, [c for c, *_ in drawn]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_slides",
                    help="output folder (default: figures_n2o_slides)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    scope = _confirm_scope()
    dfB, n_reached = load_panelB_removal(ANCHOR)
    written = []
    for x_start, suffix, xticks in VERSIONS:
        files, smallest, cats = build_version(dfB, n_reached, scope, x_start, suffix, xticks,
                                              args.outdir)
        written += files
        print(f"x from {x_start:.0f}: categories {cats} | smallest text {smallest} pt")
    print("Wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
