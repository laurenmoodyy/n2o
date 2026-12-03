"""
figure_n2o_percentile_bands.py -- what the band-averaged N2O percentile
pathways actually look like, and what they are averaging over.

Same two-panel layout as the earlier eyeball figure (2026-2100 | 2026-2300),
but each percentile now shows BOTH the band mean that goes into
data/n2o_percentile_pathways.csv AND the spread of the real AR6 scenarios
that mean is built from -- which is the whole point of band-averaging: the
ranking metric is an integral, so it fixes cumulative burden but leaves
timing free, and the members spread out exactly along that free direction.

Post-processing only. Reads the same inputs select_n2o_percentile_pathways.py
reads, runs no FaIR, writes nothing but the PNG.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import select_n2o_percentile_pathways as sp

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
OUT_DIR = os.path.join(FOLDERNAME, "figures_n2o")
OUT_NAME = "n2o_percentile_bands.png"

# blue (least ambition) -> red (most ambition), matching the eyeball figure.
# RdYlBu's midpoint is a very pale yellow that vanishes against white, so the
# LINE colours are pinned to a common lightness (hue still separates them,
# and every line now carries equal visual weight). The fills keep a lighter
# version so the shading stays subordinate to the mean it surrounds.
_CMAP = pl.cm.RdYlBu
_LINE_LIGHTNESS = 0.44
_FILL_LIGHTNESS = 0.60


def band_colours(n):
    """(line_colours, fill_colours) as hex, least -> most ambition."""
    raw = [matplotlib.colors.to_hex(c)
           for c in _CMAP(np.linspace(0.05, 0.95, n))[::-1]]
    line = [fs._set_lightness(c, _LINE_LIGHTNESS) for c in raw]
    fill = [fs._set_lightness(c, _FILL_LIGHTNESS) for c in raw]
    return line, fill


def load_bands():
    """(tp, frac, rows) where rows[k] carries the members and mean of band k."""
    tp, names, cats, _ = sp.load_pool()
    raw_rows = sp.load_raw_n2o_rows(names)
    n2o, _, _ = sp.build_n2o(raw_rows, tp)

    i2026 = int(np.argmin(np.abs(tp - sp.POLICY_START)))
    n0 = n2o[i2026]
    artifact = sp.load_artifact_exclusions(names)   # data/n2o_artifact_exclusions.csv, not re-derived
    frac = n2o / n0[None, :]
    metrics = sp.integral_metric(frac, tp, sp.WINDOW)
    clean = np.where(~artifact)[0]

    rows = []
    for p in sp.TARGET_AMBITION_PCTILES:
        mem, lo, hi = sp.band_members(metrics, clean, p)
        rows.append(dict(pct=p, members=mem, mean=sp.band_mean(frac, mem),
                         lo=lo, hi=hi))
    # the mean must be exactly 1.0 at policy start -- every member is
    assert np.allclose([r["mean"][i2026] for r in rows], 1.0, rtol=0, atol=1e-12)
    return tp, frac, rows, i2026


def make_figure(tp, frac, rows, out_path):
    line_cols, fill_cols = band_colours(len(rows))
    fig, axes = pl.subplots(1, 2, figsize=(15, 6.4))

    spans = [(2026.5, 2100.5, "2026 – 2100"),
             (2026.5, 2304.5, "2026 – 2300  (post-2100 frozen)")]

    for ax, (x0, x1, ttl) in zip(axes, spans):
        m = (tp >= x0) & (tp <= x1)
        for r, lcol, fcol in zip(rows, line_cols, fill_cols):
            mem = frac[:, r["members"]]
            lo = mem.min(axis=1)[m]
            hi = mem.max(axis=1)[m]
            p16 = np.percentile(mem, 16, axis=1)[m]
            p84 = np.percentile(mem, 84, axis=1)[m]
            # full member range, then the 16-84 core, then the mean
            ax.fill_between(tp[m], lo, hi, color=fcol, alpha=0.11, lw=0, zorder=1)
            ax.fill_between(tp[m], p16, p84, color=fcol, alpha=0.28, lw=0, zorder=2)
            ax.plot(tp[m], r["mean"][m], color=lcol, lw=2.6, zorder=3,
                    solid_capstyle="round")

        ax.axhline(1.0, color="0.55", lw=0.9, ls=":", zorder=0)
        ax.set_xlim(x0, x1)
        ax.set_title(ttl, fontsize=12)
        ax.set_xlabel("year")
        ax.set_ylabel("N$_2$O, fraction of the scenario's own 2026.5 value")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # Right panel: label each frozen plateau instead of a legend entry.
    # pct90 (0.590) and pct95 (0.571) plateau close enough to overprint, so
    # nudge labels apart along y while keeping a leader line to the true
    # value -- the printed number stays exact, only the text moves.
    ax = axes[1]
    i2100 = int(np.argmin(np.abs(tp - 2100.5)))
    ys = np.array([r["mean"][i2100] for r in rows])
    y0, y1 = ax.get_ylim()
    min_gap = 0.030 * (y1 - y0)
    lab_y = ys.astype(float).copy()
    order = np.argsort(-lab_y)                       # top -> bottom
    for a, b in zip(order, order[1:]):
        if lab_y[a] - lab_y[b] < min_gap:
            lab_y[b] = lab_y[a] - min_gap

    for k, (r, lcol) in enumerate(zip(rows, line_cols)):
        txt_col = fs.darken(lcol, 0.82)
        if abs(lab_y[k] - ys[k]) > 1e-9:
            ax.plot([2304.5, 2318.0], [ys[k], lab_y[k]], color=txt_col,
                    lw=0.8, alpha=0.75, clip_on=False, zorder=4)
        ax.annotate(f"pct{r['pct']:02d}  {ys[k]:.3f}", xy=(2320.0, lab_y[k]),
                    xytext=(0, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8.5, color=txt_col,
                    fontweight="bold", annotation_clip=False)
    ax.set_xlim(2026.5, 2304.5)

    handles = [Line2D([0], [0], color=c, lw=2.8,
                      label=f"pct{r['pct']:02d}  (n={len(r['members'])})")
               for r, c in zip(rows, line_cols)]
    handles += [
        pl.Rectangle((0, 0), 1, 1, fc="0.45", alpha=0.26, ec="none", label="band 16–84%"),
        pl.Rectangle((0, 0), 1, 1, fc="0.45", alpha=0.10, ec="none", label="band full range"),
    ]
    axes[0].legend(handles=handles, fontsize=8.5, frameon=False, loc="lower left",
                   ncol=2, columnspacing=1.4, handlelength=1.8)

    fig.suptitle(
        "Band-averaged empirical N$_2$O percentile pathways\n"
        "line = band mean (what the sweep uses); shading = the real AR6 scenarios it averages over",
        fontsize=13)
    fig.text(0.5, 0.012,
             "Each band is every AR6 scenario within ±2 ambition-percentile points of its target, where ambition is ranked by "
             "∫ N$_2$O(t)/N$_2$O(2026.5) dt over 2026.5–2100.5 (lower = more mitigation).  "
             "Pool: 836 scenarios (845 minus 9 N$_2$O-artifact scenarios).  Adjacent bands share no members.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.045, 0.955, 0.90])
    fig.savefig(out_path, dpi=140)
    pl.close(fig)
    print(f"saved {out_path}")


def main():
    fs.apply_rcparams()
    os.makedirs(OUT_DIR, exist_ok=True)
    tp, frac, rows, i2026 = load_bands()

    i2050 = int(np.argmin(np.abs(tp - 2050.5)))
    i2100 = int(np.argmin(np.abs(tp - 2100.5)))
    print(f"{'band':>6} {'n':>4} {'mean 2050.5':>12} {'mean 2100.5':>12} "
          f"{'member 2100.5 range':>24}")
    for r in rows:
        mem2100 = frac[i2100, r["members"]]
        print(f"  pct{r['pct']:02d} {len(r['members']):>4} {r['mean'][i2050]:>12.4f} "
              f"{r['mean'][i2100]:>12.4f} "
              f"{mem2100.min():>10.3f} – {mem2100.max():.3f}")

    make_figure(tp, frac, rows, os.path.join(OUT_DIR, OUT_NAME))


if __name__ == "__main__":
    main()
