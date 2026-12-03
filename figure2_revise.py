#!/usr/bin/env python
"""
figure2_revise.py -- Figure 2 revision, per the 2026-09-24 brief.

Starts from figure_2_percentile.py's build()/panel_A/panel_B/panel_C (itself
the postrun-sourced, UNCHANGED-design successor of n2o_percentile_figure.py
-- read-only imported here for its data-loading pattern, never modified).
Preserved verbatim: one row of 3 panels, figsize=(19.5, 5.6), fs.mark_
policy_start(), PLOT_END_YEAR=2200, the suptitle/footnote convention, and
Panel A's normalisation of every arm by ar6's OWN 2026.5 value (never each
arm's own -- zeroN2O_2026 divided by itself is 0/0 and drops the bound line).

THE CHANGE: the seven individual pct05..pct95 lines become three NESTED
FILLED BANDS (outer 5-95%, middle 10-90%, inner 25-75%) with pct50 as a
solid median line on top, in both Panel A (emissions) and Panel B (dT).
These are NOT a confidence interval -- pct05..pct95 rank scenarios by N2O
AMBITION (pct05 = least ambitious/highest N2O, pct95 = most ambitious/
deepest cut). Direction reconfirmed below, against Tier B N2O, before
drawing anything (see _confirm_pct_direction()).

Panel C: x-axis tightened to the data's own range (explicit small-pad
xlim, not a shared/wide default) so the N2O-attributable-dT spread is
visible; OLS fit, vertical mean line and stats box kept.

Three colour treatments (viridis / single-hue / diverging about pct50),
plus a Panel-C-with-marginals variant. Outputs -> figures_n2o_revise/.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import figure_style as fs
import figure_style_arms as fsa
import figure_revise_common as fc

PCT = fsa.PCT   # ["pct05","pct10","pct25","pct50","pct75","pct90","pct95"]
REFS = ["ar6", "zeroN2O_2026"]
ALL_ARMS = REFS + ["2026_frozen"] + PCT
BAND_PAIRS = [("pct05", "pct95", "outer"), ("pct10", "pct90", "middle"), ("pct25", "pct75", "inner")]

PLOT_END_YEAR = 2200
HIST_START = 2015
POLICY_START = fs.POLICY_START
HEADLINE_YEAR = 2100.0


# ============================================================
# Data loading -- same contract as figure_2_percentile.load_all()
# ============================================================
def load_all():
    sidx = fc.scenario_index()
    arm_list = fc.arm_names()
    for a in ALL_ARMS:
        assert a in arm_list, f"{a!r} not in arm_names"

    idxfile = fc.load_index()
    tb_full, tp_full = idxfile["timebounds"].astype(float), idxfile["timepoints"].astype(float)
    tb_m = (tb_full >= HIST_START - 1.0) & (tb_full <= PLOT_END_YEAR + 1.0)
    tp_m = (tp_full >= HIST_START - 1.0) & (tp_full <= PLOT_END_YEAR + 1.0)
    tb, tp = tb_full[tb_m], tp_full[tp_m]

    import postrun_load as pl_data
    data_n2o, grid_n2o = pl_data.load_tier_b_raw("n2o")
    assert grid_n2o == "timepoints"
    data_dT, grid_dT = pl_data.load_tier_b_raw("paired_dT")
    assert grid_dT == "timebounds"

    n2o_b, dT_b = {}, {}
    for a in ALL_ARMS:
        ai = arm_list.index(a)
        block = data_n2o[:, ai, :, :][:, tp_m, :]
        p50 = block[:, :, 2]
        dev = float(np.nanmax(np.abs(block[:, :, [0, 1, 3, 4]] - p50[:, :, None])))
        assert dev == 0.0, f"tierB/n2o.npz arm={a!r}: not config-invariant (dev={dev:.3e})"
        n2o_b[a] = p50
        dT_b[a] = data_dT[:, ai, :, :][:, tb_m, 2]

    data_ta, eval_years = pl_data.load_tier_a_raw("temperature")
    assert HEADLINE_YEAR in eval_years
    yi_a = int(np.where(eval_years == HEADLINE_YEAR)[0][0])
    temp_a_2100 = {a: data_ta[:, arm_list.index(a), yi_a, :] for a in ALL_ARMS}

    return dict(sidx=sidx, tb=tb, tp=tp, n2o=n2o_b, dT=dT_b, temp_a_2100=temp_a_2100,
               n_scen=len(sidx), n_cfg=data_ta.shape[-1])


def _confirm_pct_direction(D):
    """pct05 must be the LEAST ambitious (highest N2O), pct95 the MOST
    (lowest N2O) -- checked directly against Tier B, not assumed. This
    exact direction bug has bitten this project before (see the brief)."""
    i2100 = int(np.argmin(np.abs(D["tp"] - HEADLINE_YEAR)))
    n05 = float(np.nanmedian(D["n2o"]["pct05"][:, i2100]))
    n95 = float(np.nanmedian(D["n2o"]["pct95"][:, i2100]))
    assert n05 > n95, (
        f"pct05/pct95 DIRECTION IS WRONG: median N2O(2100) pct05={n05:.3f} should be > "
        f"pct95={n95:.3f} (pct05 = least ambitious = highest N2O). Refusing to draw bands "
        f"with an unverified direction.")
    return n05, n95


# ============================================================
# Colour schemes
# ============================================================
def _scheme_symmetric(kind):
    if kind == "viridis":
        cmap = pl.cm.viridis
        return dict(outer=cmap(0.12), middle=cmap(0.42), inner=cmap(0.72), center="black")
    if kind == "single_hue":
        base = "#0072B2"   # Okabe-Ito blue, distinct from the black ar6/zeroN2O_2026 reference lines
        return dict(outer=fs._set_lightness(base, 0.88), middle=fs._set_lightness(base, 0.68),
                   inner=fs._set_lightness(base, 0.46), center=fs._set_lightness(base, 0.16))
    raise ValueError(kind)


def _scheme_diverging():
    cmap = pl.cm.RdBu_r
    # warm = "above" pct50 (pct05 side, least ambitious / most N2O remaining)
    # cool = "below" pct50 (pct95 side, most ambitious / least N2O remaining)
    warm = dict(inner=cmap(0.62), middle=cmap(0.78), outer=cmap(0.92))
    cool = dict(inner=cmap(0.38), middle=cmap(0.22), outer=cmap(0.08))
    return warm, cool, "black"


def _pct_color_lookup(scheme, kind):
    """color used to draw pct<label>'s line/edge, for the ranking-key legend."""
    if kind == "diverging":
        warm, cool, center = scheme
        return {"pct05": warm["outer"], "pct10": warm["middle"], "pct25": warm["inner"],
               "pct50": center, "pct75": cool["inner"], "pct90": cool["middle"], "pct95": cool["outer"]}
    return {"pct05": scheme["outer"], "pct10": scheme["middle"], "pct25": scheme["inner"],
           "pct50": scheme["center"], "pct75": scheme["inner"], "pct90": scheme["middle"],
           "pct95": scheme["outer"]}


def draw_fan(ax, x, y, kind):
    """y: dict arm-name -> (n,) array, must contain every PCT label."""
    if kind in ("viridis", "single_hue"):
        s = _scheme_symmetric(kind)
        z = 2
        for lo, hi, level in BAND_PAIRS:
            ax.fill_between(x, y[lo], y[hi], color=s[level], lw=0, zorder=z)
            z += 1
        ax.plot(x, y["pct50"], color=s["center"], lw=2.0, zorder=z + 1)
        return s
    if kind == "diverging":
        warm, cool, center = _scheme_diverging()
        ax.fill_between(x, y["pct50"], y["pct25"], color=warm["inner"], lw=0, zorder=2)
        ax.fill_between(x, y["pct25"], y["pct10"], color=warm["middle"], lw=0, zorder=2)
        ax.fill_between(x, y["pct10"], y["pct05"], color=warm["outer"], lw=0, zorder=2)
        ax.fill_between(x, y["pct75"], y["pct50"], color=cool["inner"], lw=0, zorder=2)
        ax.fill_between(x, y["pct90"], y["pct75"], color=cool["middle"], lw=0, zorder=2)
        ax.fill_between(x, y["pct95"], y["pct90"], color=cool["outer"], lw=0, zorder=2)
        ax.plot(x, y["pct50"], color=center, lw=2.0, zorder=6)
        return (warm, cool, center)
    raise ValueError(kind)


def add_ranking_key(fig, scheme_result, kind, rect=(0.355, 0.095, 0.16, 0.028)):
    """A horizontal stacked bar BENEATH the panel row (figure-level axes,
    not an inset on Panel A -- an inset collided with Panel A's own y-tick
    labels). Left edge = pct05 (least ambitious), right edge = pct95 (most
    ambitious); edges labelled 5/10/25/50/75/90/95."""
    colors = _pct_color_lookup(scheme_result, kind)
    levels = ["05", "10", "25", "50", "75", "90", "95"]
    key_ax = fig.add_axes(rect)
    for i, lv in enumerate(levels):
        key_ax.axvspan(i, i + 1, color=colors[f"pct{lv}"], lw=0)
    key_ax.set_xlim(0, 7)
    key_ax.set_ylim(0, 1)
    key_ax.set_xticks(range(8))
    key_ax.set_xticklabels(["05", "10", "25", "50", "75", "90", "95", ""], fontsize=6.5)
    key_ax.xaxis.tick_top()
    key_ax.set_yticks([])
    for sp in key_ax.spines.values():
        sp.set_linewidth(0.5)
    fig.text(rect[0] - 0.005, rect[1] - 0.018, "N$_2$O ambition rank (percentile of scenarios) --  "
             "NOT a confidence interval", fontsize=7, color="0.3", ha="left", va="top")


# ============================================================
# v2 -- 2026-09-24 second Figure 2 follow-up:
#   - drop the ar6 line from Panel A/B (Panel A: the solid "unmodified"
#     line; Panel B: the bold axhline(0) styled as an "ar6 reference")
#   - fix the key: it had a literal BLACK FILL at the pct50 position
#     (scheme["center"] was "black", used both for the median LINE colour
#     and, by mistake, for the key's pct50 fill segment). pct50 now gets
#     no fill of its own -- the gradient runs smoothly through it, and the
#     median is marked with a black LINE only, drawn on top.
#   - key x-axis is now the ACTUAL PERCENTILE VALUE (5..95), not 7 equal
#     steps, so segment widths are proportional (25-50 is 25 wide, 5-10 is
#     5 wide -- exactly 5x, as requested) and the gradient is smooth
#     (imshow), not discrete blocks.
#   - a matching smooth vertical "range indicator" at the right edge of
#     Panel A/B, coloured the same way, with the actual endpoint value
#     labelled at each of the 7 percentile positions.
# ============================================================
def _gradient_stops(scheme_result, kind):
    """pct -> colour, for the SMOOTH gradient (key + range indicator).
    No black: pct50 gets a real (non-black) colour so the gradient stays
    continuous there; the median is marked separately with a black LINE."""
    order = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
    if kind == "diverging":
        warm, cool, _ = scheme_result
        core = tuple((w + c) / 2.0 for w, c in zip(warm["inner"], cool["inner"]))
        vals = {"pct05": warm["outer"], "pct10": warm["middle"], "pct25": warm["inner"],
               "pct50": core, "pct75": cool["inner"], "pct90": cool["middle"], "pct95": cool["outer"]}
    else:
        s = scheme_result
        core = pl.cm.viridis(0.92) if kind == "viridis" else fs._set_lightness("#0072B2", 0.22)
        vals = {"pct05": s["outer"], "pct10": s["middle"], "pct25": s["inner"], "pct50": core,
               "pct75": s["inner"], "pct90": s["middle"], "pct95": s["outer"]}
    return {p: vals[p] for p in order}


def _gradient_cmap(stops_dict, positions):
    """positions: dict pct -> value in [0,1] (or any comparable scale, then
    renormalised here). Returns a LinearSegmentedColormap through the 7
    stops at their proportional locations."""
    order = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
    lo = min(positions[p] for p in order)
    hi = max(positions[p] for p in order)
    stops = sorted(((positions[p] - lo) / (hi - lo), stops_dict[p]) for p in order)
    return LinearSegmentedColormap.from_list("smooth", stops), lo, hi


def add_ranking_key_v2(fig, scheme_result, kind, rect=(0.40, 0.085, 0.16, 0.032)):
    """Smooth gradient key, x-axis = the ACTUAL percentile value (5..95),
    so segment widths are proportional; a black LINE (not a fill) marks
    pct50."""
    stops_dict = _gradient_stops(scheme_result, kind)
    pct_vals = {"pct05": 5, "pct10": 10, "pct25": 25, "pct50": 50, "pct75": 75, "pct90": 90, "pct95": 95}
    cmap, lo, hi = _gradient_cmap(stops_dict, pct_vals)
    key_ax = fig.add_axes(rect)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    key_ax.imshow(grad, aspect="auto", cmap=cmap, extent=(lo, hi, 0, 1))
    key_ax.axvline(50, color="black", lw=2.4, zorder=5)
    key_ax.set_xlim(lo, hi)
    key_ax.set_ylim(0, 1)
    key_ax.set_xticks([5, 10, 25, 50, 75, 90, 95])
    key_ax.set_xticklabels(["05", "10", "25", "50", "75", "90", "95"], fontsize=6.5)
    key_ax.xaxis.tick_top()
    key_ax.set_yticks([])
    for sp in key_ax.spines.values():
        sp.set_linewidth(0.5)
    fig.text(rect[0] - 0.005, rect[1] - 0.018, "N$_2$O ambition rank (percentile of scenarios); "
             "black line = median --  NOT a confidence interval", fontsize=7, color="0.3",
             ha="left", va="top")


def _range_indicator(ax, x_pos, y_at_end, scheme_result, kind, width, value_fmt="{:.0f}"):
    """Smooth vertical gradient bar just past the right edge of the panel
    (clip_on=False, so it draws outside the axes' own xlim), coloured the
    same way as the key, with the actual endpoint VALUE of each named
    percentile arm labelled alongside -- a reader can read off what the
    top/bottom of each band means without tracing back to the y-axis."""
    stops_dict = _gradient_stops(scheme_result, kind)
    order = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
    y_at = {p: float(y_at_end[p]) for p in order}
    cmap, y_lo, y_hi = _gradient_cmap(stops_dict, y_at)
    if y_hi <= y_lo:
        return
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    im = ax.imshow(grad, aspect="auto", cmap=cmap, extent=(x_pos, x_pos + width, y_lo, y_hi),
                   origin="lower", zorder=6)
    im.set_clip_on(False)
    ax.plot([x_pos, x_pos + width], [y_at["pct50"], y_at["pct50"]], color="black", lw=2.2,
           zorder=7, clip_on=False)
    for p in order:
        ax.text(x_pos + width * 1.25, y_at[p], value_fmt.format(y_at[p]), fontsize=6.3,
               va="center", ha="left", clip_on=False, zorder=7, color="0.25")


# ============================================================
# v3 -- 2026-09-24 third Figure 2 follow-up: the key and the range
# indicator should NOT be a smooth/blended gradient -- they should be
# DISCRETE colour blocks that line up EXACTLY with where draw_fan's own
# fill_between calls actually change colour (outer/middle/inner, or the
# diverging warm/cool sub-bands), not an invented smooth interpolation
# through a synthetic "core" colour at pct50.
# ============================================================
_SEG_BOUNDS = [(5, 10), (10, 25), (25, 50), (50, 75), (75, 90), (90, 95)]
_SEG_PCT_OF = {5: "pct05", 10: "pct10", 25: "pct25", 50: "pct50", 75: "pct75", 90: "pct90", 95: "pct95"}


def _segment_colors(scheme_result, kind):
    """The 6 (lo, hi, colour) segments EXACTLY as draw_fan actually fills
    them: [05,10]=outer, [10,25]=middle, [25,50]=inner, [50,75]=inner (or
    cool-inner), [75,90]=middle (or cool-middle), [90,95]=outer (or
    cool-outer). No colour is invented for pct50 -- it is a boundary
    between two segments, marked separately with a line."""
    if kind == "diverging":
        warm, cool, _ = scheme_result
        colors = [warm["outer"], warm["middle"], warm["inner"], cool["inner"], cool["middle"], cool["outer"]]
    else:
        s = scheme_result
        colors = [s["outer"], s["middle"], s["inner"], s["inner"], s["middle"], s["outer"]]
    return list(zip(_SEG_BOUNDS, colors))


def _declutter_labels(order, y_at, min_gap):
    """Nudge label Y-POSITIONS (only) so consecutive labels keep at least
    min_gap (data units) between them. Every label starts at its TRUE value;
    working from the top down, a label that is too close to the one above
    it is pushed DOWN just enough to clear. So only the lower label of a
    crowded pair moves (e.g. the pct95 'bottom of dark blue' label) and
    nothing gets shifted upward. Does NOT move the coloured blocks."""
    items = sorted(((y_at[p], p) for p in order), key=lambda t: t[0], reverse=True)
    vals = [v for v, _ in items]
    for i in range(1, len(vals)):
        if vals[i - 1] - vals[i] < min_gap:
            vals[i] = vals[i - 1] - min_gap
    return {p: v for (_, p), v in zip(items, vals)}


def _label_gap_in_data_units(ax, gap_points=10.0):
    """Convert a gap in typographic points (roughly one line of 6.3pt
    text) into y-axis data units, so labels never overlap regardless of
    the panel's y-range."""
    ax.figure.canvas.draw()
    y0, y1 = ax.get_ylim()
    height_pts = ax.get_window_extent().height * 72.0 / ax.figure.dpi
    return gap_points * (y1 - y0) / height_pts


def add_ranking_key_v3(fig, scheme_result, kind, rect=(0.40, 0.085, 0.16, 0.032)):
    """Discrete-block key, x-axis = the actual percentile value (5..95),
    so segment widths stay proportional; colours match draw_fan's own
    fill_between segments exactly (no blending); pct50 marked with a
    black LINE, not a fill."""
    segs = _segment_colors(scheme_result, kind)
    key_ax = fig.add_axes(rect)
    for (lo, hi), color in segs:
        key_ax.axvspan(lo, hi, color=color, lw=0)
    key_ax.axvline(50, color="black", lw=2.4, zorder=5)
    key_ax.set_xlim(5, 95)
    key_ax.set_ylim(0, 1)
    key_ax.set_xticks([5, 10, 25, 50, 75, 90, 95])
    key_ax.set_xticklabels(["05", "10", "25", "50", "75", "90", "95"], fontsize=6.5)
    key_ax.xaxis.tick_top()
    key_ax.set_yticks([])
    for sp in key_ax.spines.values():
        sp.set_linewidth(0.5)
    fig.text(rect[0] - 0.005, rect[1] - 0.018, "N$_2$O ambition rank (percentile of scenarios); "
             "black line = median", fontsize=7, color="0.3",
             ha="left", va="top")


def _range_indicator_v3(ax, x_pos, y_at_end, scheme_result, kind, width, value_fmt="{:.0f}"):
    """Discrete-block vertical bar at the right edge of the panel, coloured
    to match the key/fan exactly (no blending), with each percentile's
    actual endpoint value labelled -- label Y-positions decluttered (see
    _declutter_labels) so close values (e.g. pct90/pct95 sitting within a
    few units of each other) don't overlap; the coloured blocks themselves
    stay at their true positions."""
    order = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
    y_at = {p: float(y_at_end[p]) for p in order}
    y_lo, y_hi = min(y_at.values()), max(y_at.values())
    if y_hi <= y_lo:
        return
    segs = _segment_colors(scheme_result, kind)
    for (lo, hi), color in segs:
        y1, y2 = y_at[_SEG_PCT_OF[lo]], y_at[_SEG_PCT_OF[hi]]
        ylo, yhi = (y1, y2) if y1 <= y2 else (y2, y1)
        ax.add_patch(Rectangle((x_pos, ylo), width, yhi - ylo, facecolor=color, edgecolor="none",
                               clip_on=False, zorder=6))
    ax.plot([x_pos, x_pos + width], [y_at["pct50"], y_at["pct50"]], color="black", lw=2.2,
           zorder=7, clip_on=False)
    label_y = _declutter_labels(order, y_at, _label_gap_in_data_units(ax))
    text_x = x_pos + width * 1.25
    for p in order:
        ax.text(text_x, label_y[p], value_fmt.format(y_at[p]), fontsize=6.3,
               va="center", ha="left", clip_on=False, zorder=7, color="0.25")
        if abs(label_y[p] - y_at[p]) > 1e-12:
            # label was nudged: thin leader line from the bar edge to the text
            ax.plot([x_pos + width, text_x - width * 0.15], [y_at[p], label_y[p]],
                   color="0.45", lw=0.5, clip_on=False, zorder=7)


def _end_value_label(ax, x_pos, width, y_end, value_fmt, color="black"):
    """Label a single line's value at the right edge (same column as the
    range-indicator labels), with a short tick at the line's end."""
    ax.plot([x_pos, x_pos + width], [y_end, y_end], color=color, lw=1.2, clip_on=False, zorder=7)
    ax.text(x_pos + width * 1.25, y_end, value_fmt.format(y_end), fontsize=6.3,
           va="center", ha="left", clip_on=False, zorder=7, color="0.25")


# ============================================================
# Panels
# ============================================================
def panel_A(ax, D, kind):
    tp = D["tp"]
    i0 = int(np.argmin(np.abs(tp - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    base = D["n2o"]["ar6"][:, i0][:, None]
    y = {}
    for a in ALL_ARMS:
        e = D["n2o"][a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = 100.0 * e / base
        y[a] = np.nanmedian(frac, axis=0)[m]
    x = tp[m]
    scheme = draw_fan(ax, x, y, kind)
    style_ar6 = fsa.ARM_STYLE["ar6"]
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    ax.plot(x, y["ar6"], color=style_ar6["color"], ls=style_ar6["ls"], lw=style_ar6["lw"], zorder=8)
    ax.plot(x, y["zeroN2O_2026"], color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("N$_2$O emissions, % of scenario's 2026.5 level")
    ax.set_title("A.  N$_2$O pathways -- nested ambition bands", loc="left", fontsize=10)
    return scheme


def panel_B(ax, D, kind):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    y = {a: np.nanmedian(D["dT"][a], axis=0)[m] for a in PCT}
    x = tb[m]
    draw_fan(ax, x, y, kind)
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    ax.plot(x, np.nanmedian(D["dT"]["zeroN2O_2026"], axis=0)[m],
           color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    ax.axhline(0.0, color="black", lw=1.4, zorder=8)   # ar6 reference: dT(ar6 vs ar6) == 0 identically
    fs.mark_policy_start(ax, HIST_START)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("$\\Delta$T vs ar6  (K)")
    ax.set_title("B.  Warming attributable to the N$_2$O pathway", loc="left", fontsize=10)


# ============================================================
# Panel A/B -- v2 (see the module-level comment above _gradient_stops):
# ar6 line dropped, "Zero N2O" plain text label instead of a legend, new
# title/ylabel (Panel A only, per the brief), range indicator at the
# right edge instead of just ending abruptly at PLOT_END_YEAR.
# ============================================================
def panel_A_v2(ax, D, kind):
    tp = D["tp"]
    i0 = int(np.argmin(np.abs(tp - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    base = D["n2o"]["ar6"][:, i0][:, None]
    y = {}
    for a in ALL_ARMS:
        e = D["n2o"][a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = 100.0 * e / base
        y[a] = np.nanmedian(frac, axis=0)[m]
    x = tp[m]
    scheme = draw_fan(ax, x, y, kind)
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    ax.plot(x, y["zeroN2O_2026"], color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    xi = int(np.argmin(np.abs(x - 2115)))
    ax.text(x[xi], y["zeroN2O_2026"][xi] + 3, "Zero N$_2$O", fontsize=8.5, color=style_zero["color"],
           fontweight="bold", ha="left", va="bottom", zorder=8)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("N$_2$O emissions (% of 2026)")
    ax.set_title("A.  N$_2$O Pathways (Ranked Ambition)", loc="left", fontsize=11, fontweight="bold")
    y_at_end = {p: y[p][-1] for p in PCT}
    _range_indicator(ax, PLOT_END_YEAR + 3, y_at_end, scheme, kind, width=4, value_fmt="{:.0f}%")
    return scheme


def panel_B_v2(ax, D, kind):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    y = {a: np.nanmedian(D["dT"][a], axis=0)[m] for a in PCT}
    x = tb[m]
    scheme = draw_fan(ax, x, y, kind)
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    zero_y = np.nanmedian(D["dT"]["zeroN2O_2026"], axis=0)[m]
    ax.plot(x, zero_y, color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    xi = int(np.argmin(np.abs(x - 2115)))
    ax.text(x[xi], zero_y[xi] - 0.006, "Zero N$_2$O", fontsize=8.5, color=style_zero["color"],
           fontweight="bold", ha="left", va="top", zorder=8)
    ax.axhline(0.0, color="0.75", lw=0.8, zorder=1)   # plain zero reference -- not a highlighted "ar6" line
    fs.mark_policy_start(ax, HIST_START)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("$\\Delta$T vs ar6  (K)")
    ax.set_title("B.  Warming attributable to the N$_2$O pathway", loc="left", fontsize=10)
    y_at_end = {p: y[p][-1] for p in PCT}
    _range_indicator(ax, PLOT_END_YEAR + 3, y_at_end, scheme, kind, width=4, value_fmt="{:+.3f}")
    return scheme


# ============================================================
# Panel A/B -- v3, per 2026-09-24 third follow-up:
#   - key/range indicator switched to the DISCRETE-block versions
#     (_segment_colors / add_ranking_key_v3 / _range_indicator_v3)
#   - Panel A title -> Title Case ("N2O Emissions Pathways (Ranked
#     Ambition)"); "year" -> "Year" on both panels' x-axis
#   - Panel B's "Zero N2O" label moved up and to the right
# ============================================================
def panel_A_v3(ax, D, kind):
    tp = D["tp"]
    i0 = int(np.argmin(np.abs(tp - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    base = D["n2o"]["ar6"][:, i0][:, None]
    y = {}
    for a in ALL_ARMS:
        e = D["n2o"][a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = 100.0 * e / base
        y[a] = np.nanmedian(frac, axis=0)[m]
    x = tp[m]
    scheme = draw_fan(ax, x, y, kind)
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    ax.plot(x, y["zeroN2O_2026"], color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    xi = int(np.argmin(np.abs(x - 2115)))
    ax.text(x[xi], y["zeroN2O_2026"][xi] + 3, "Zero N$_2$O", fontsize=8.5, color=style_zero["color"],
           fontweight="bold", ha="left", va="bottom", zorder=8)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("Year")
    ax.set_ylabel("N$_2$O emissions (% of 2026)")
    ax.set_title("A.  N$_2$O Emissions Pathways (Ranked Ambition)", loc="left", fontsize=11, fontweight="bold")
    y_at_end = {p: y[p][-1] for p in PCT}
    _range_indicator_v3(ax, PLOT_END_YEAR + 3, y_at_end, scheme, kind, width=4, value_fmt="{:.0f}%")
    _end_value_label(ax, PLOT_END_YEAR + 3, 4, float(y["zeroN2O_2026"][-1]), "{:.0f}%",
                     color=style_zero["color"])
    return scheme


def panel_B_v3(ax, D, kind):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    y = {a: np.nanmedian(D["dT"][a], axis=0)[m] for a in PCT}
    x = tb[m]
    scheme = draw_fan(ax, x, y, kind)
    style_zero = fsa.ARM_STYLE["zeroN2O_2026"]
    zero_y = np.nanmedian(D["dT"]["zeroN2O_2026"], axis=0)[m]
    ax.plot(x, zero_y, color=style_zero["color"], ls=style_zero["ls"], lw=style_zero["lw"], zorder=8)
    xi = int(np.argmin(np.abs(x - 2160)))   # moved right (was 2115)
    ax.text(x[xi], zero_y[xi] + 0.012, "Zero N$_2$O", fontsize=8.5, color=style_zero["color"],
           fontweight="bold", ha="left", va="bottom", zorder=8)   # moved up (was below the line)
    ax.axhline(0.0, color="0.75", lw=0.8, zorder=1)   # plain zero reference -- not a highlighted "ar6" line
    fs.mark_policy_start(ax, HIST_START)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("Year")
    ax.set_ylabel("$\\Delta$T vs ar6  (K)")
    ax.set_title("B.  Warming attributable to the N$_2$O pathway", loc="left", fontsize=10)
    y_at_end = {p: y[p][-1] for p in PCT}
    _range_indicator_v3(ax, PLOT_END_YEAR + 3, y_at_end, scheme, kind, width=4, value_fmt="{:+.3f}")
    _end_value_label(ax, PLOT_END_YEAR + 3, 4, float(zero_y[-1]), "{:+.3f}", color=style_zero["color"])
    return scheme


def panel_C(ax, D, xpad_frac=0.04):
    a, b = "pct05", "pct95"
    dT = (D["temp_a_2100"][a] - D["temp_a_2100"][b]).astype(np.float64)
    x = np.nanmedian(dT, axis=1)
    y = np.nanmedian(D["temp_a_2100"]["ar6"].astype(np.float64), axis=1)
    sidx = D["sidx"]
    for cat in fs.AR6_CATEGORY_COLOR:
        s = (sidx.category == cat).values
        if not s.any():
            continue
        ax.scatter(x[s], y[s], s=17, color=fs.AR6_CATEGORY_COLOR[cat], edgecolor="white",
                  linewidth=0.3, label=cat, zorder=3)
    finite = np.isfinite(x) & np.isfinite(y)
    f = fc.ols_fit(y[finite], x[finite])
    yy = np.linspace(y[finite].min(), y[finite].max(), 50)
    ax.plot(f["slope"] * yy + f["intercept"], yy, color="0.2", lw=1.6, zorder=4)
    ax.axvline(float(np.nanmean(x)), color="0.6", ls=":", lw=1.0, zorder=2, label="mean")
    xr = float(np.nanmax(x) - np.nanmin(x))
    ax.set_xlim(np.nanmin(x) - xpad_frac * xr, np.nanmax(x) + xpad_frac * xr)   # tight to the data, not a wide default
    ax.set_xlabel("N$_2$O contribution to warming in 2100 (K)   (pct05 $-$ pct95)")
    ax.set_ylabel("scenario's own 2100 warming, ar6 arm (K)")
    ax.set_title("C.  N$_2$O effect vs. background scenario", loc="left", fontsize=10)
    ax.text(0.03, 0.97, f"slope = {f['slope']:+.4f} K/K  95% CI [{f['lo']:+.4f}, {f['hi']:+.4f}]\n"
           f"$R^2$ = {f['r2']:.3f}   n = {f['n']}", transform=ax.transAxes, va="top", ha="left",
           fontsize=7.5, bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))
    return f, x, y


# ============================================================
# build
# ============================================================
def build_fan(D, kind, outdir, name):
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 3, figsize=(19.5, 5.6))
    scheme = panel_A(axes[0], D, kind)
    panel_B(axes[1], D, kind)
    f, x, y = panel_C(axes[2], D)
    add_ranking_key(fig, scheme, kind)
    axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2, title="AR6 category",
                  title_fontsize=8, columnspacing=0.9, labelspacing=0.3, handlelength=1.2)
    h = [Line2D([0], [0], color=fsa.ARM_STYLE["ar6"]["color"], ls=fsa.ARM_STYLE["ar6"]["ls"],
                lw=fsa.ARM_STYLE["ar6"]["lw"], label="ar6 (unmodified)"),
        Line2D([0], [0], color=fsa.ARM_STYLE["zeroN2O_2026"]["color"], ls=fsa.ARM_STYLE["zeroN2O_2026"]["ls"],
               lw=fsa.ARM_STYLE["zeroN2O_2026"]["lw"], label="zero N$_2$O (bound)")]
    axes[0].legend(handles=h, fontsize=7.5, frameon=False, loc="lower left",
                  bbox_to_anchor=(0.14, 0.01), handlelength=1.6)
    kind_label = {"viridis": "viridis sequential", "single_hue": "single hue (Okabe-Ito blue), light→dark",
                 "diverging": "diverging about pct50 (RdBu)"}[kind]
    fig.suptitle(f"N$_2$O percentile pathways: nested ambition bands ({kind_label}) -- "
                "emissions, attributable warming, and dependence on the background scenario",
                fontsize=12.5, y=0.99)
    fig.text(0.5, 0.015,
             f"{D['n_scen']} AR6 scenarios (C1-C8, merged pool) x {D['n_cfg']} climate configs. Bands are "
             "the middle 50/80/90% of scenarios BY N2O AMBITION (not a confidence interval) -- see the "
             "legend key in Panel A. Panel C: Tier A, 2100 eval year, one point per scenario (config median).",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.15, 1, 0.93])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return f


_KIND_LABEL = {"viridis": "viridis sequential", "single_hue": "single hue (Okabe-Ito blue), light→dark",
              "diverging": "diverging about pct50 (RdBu)"}


def build_fan_v2(D, kind, outdir, name, show_panelC=True):
    """v2: no ar6 line (Panel A/B), fixed key (no black fill, proportional
    percentile-value widths, smooth gradient, median as a line not a
    segment), range indicators at the right edge of Panel A/B, shorter
    Panel A title/ylabel, "Zero N2O" text label instead of a legend, and
    an optional Panel C (show_panelC=False drops it -- 2-panel figure)."""
    fs.apply_rcparams()
    ncols = 3 if show_panelC else 2
    figsize = (19.5, 5.6) if show_panelC else (13.5, 5.8)
    fig, axes = pl.subplots(1, ncols, figsize=figsize)
    scheme = panel_A_v2(axes[0], D, kind)
    panel_B_v2(axes[1], D, kind)
    f = None
    if show_panelC:
        f, x, y = panel_C(axes[2], D)
        axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2, title="AR6 category",
                      title_fontsize=8, columnspacing=0.9, labelspacing=0.3, handlelength=1.2)
    key_rect = (0.40, 0.085, 0.16, 0.032) if show_panelC else (0.38, 0.085, 0.22, 0.032)
    add_ranking_key_v2(fig, scheme, kind, rect=key_rect)
    panelC_note = "" if show_panelC else " (Panel C omitted)"
    fig.suptitle(f"N$_2$O percentile pathways: nested ambition bands ({_KIND_LABEL[kind]}){panelC_note}",
                fontsize=12.5, y=0.99)
    cap = (f"{D['n_scen']} AR6 scenarios (C1-C8, merged pool) x {D['n_cfg']} climate configs. Bands "
          "are the middle 50/80/90% of scenarios BY N2O AMBITION (not a confidence interval) -- see "
          "the legend key. Numbers at the right edge of each panel are each band's actual value at "
          "2200.")
    if show_panelC:
        cap += " Panel C: Tier A, 2100 eval year, one point per scenario (config median)."
    fig.text(0.5, 0.015, cap, ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.16, 1, 0.92])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return f


def build_fan_v3(D, kind, outdir, name, show_panelC=True):
    """v3: discrete-block key/range-indicator (matching draw_fan's actual
    fill colours exactly, no blending), Title-Case Panel A title, "Year"
    capitalised, Zero N2O label moved on Panel B, and decluttered range-
    indicator value labels (see _declutter_labels)."""
    fs.apply_rcparams()
    ncols = 3 if show_panelC else 2
    figsize = (19.5, 5.6) if show_panelC else (13.5, 5.8)
    fig, axes = pl.subplots(1, ncols, figsize=figsize)
    scheme = panel_A_v3(axes[0], D, kind)
    panel_B_v3(axes[1], D, kind)
    f = None
    if show_panelC:
        f, x, y = panel_C(axes[2], D)
        axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2, title="AR6 category",
                      title_fontsize=8, columnspacing=0.9, labelspacing=0.3, handlelength=1.2)
    key_rect = (0.40, 0.085, 0.16, 0.032) if show_panelC else (0.38, 0.085, 0.22, 0.032)
    add_ranking_key_v3(fig, scheme, kind, rect=key_rect)
    panelC_note = "" if show_panelC else " (Panel C omitted)"
    fig.suptitle(f"N$_2$O percentile pathways: nested ambition bands ({_KIND_LABEL[kind]}){panelC_note}",
                fontsize=12.5, y=0.99)
    cap = (f"{D['n_scen']} AR6 scenarios (C1-C8, merged pool) x {D['n_cfg']} climate configs. Bands "
          "are the middle 50/80/90% of scenarios BY N2O AMBITION (not a confidence interval) -- see "
          "the legend key. Numbers at the right edge of each panel are each band's actual value at "
          "2200 (colour blocks match the fan exactly; only the lower label nudged down (with a leader line) where two "
          "values sit close together -- the blocks themselves are unaffected).")
    if show_panelC:
        cap += " Panel C: Tier A, 2100 eval year, one point per scenario (config median)."
    fig.text(0.5, 0.015, cap, ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.16, 1, 0.92])
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return f


def build_panelC_marginals(D, outdir, name):
    fs.apply_rcparams()
    fig = pl.figure(figsize=(9, 9.2))
    gs = GridSpec(4, 4, figure=fig, hspace=0.12, wspace=0.05, top=0.92)
    ax_main = fig.add_subplot(gs[1:4, 0:3])
    ax_top = fig.add_subplot(gs[0, 0:3], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1:4, 3], sharey=ax_main)

    f, x, y = panel_C(ax_main, D)
    ax_main.set_title("")   # the gridspec's own ax_top title carries the headline instead
    finite = np.isfinite(x) & np.isfinite(y)
    ax_top.hist(x[finite], bins=40, color="0.5", alpha=0.75)
    ax_top.axvline(float(np.nanmean(x)), color="0.6", ls=":", lw=1.0)
    ax_right.hist(y[finite], bins=40, orientation="horizontal", color="0.5", alpha=0.75)
    for a in (ax_top, ax_right):
        a.tick_params(labelbottom=False, labelleft=False, length=0)
        a.set_yticks([]) if a is ax_top else a.set_xticks([])
        for sp in ("top", "right", "left" if a is ax_top else "bottom"):
            a.spines[sp].set_visible(False)
    ax_top.set_title("N$_2$O effect vs. background scenario, with marginal distributions", fontsize=11, loc="left")
    fig.text(0.5, 0.01, "Marginal histograms make the two axes' very different scales explicit: "
             "x spans a few tenths of a K, y spans several K -- the same information the x-axis "
             "tightening (Panel C proper) conveys via limits alone.", ha="center", fontsize=7.5,
             color="0.4", style="italic")
    fc.save_fig(fig, outdir, name)
    pl.close(fig)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("Loading Tier A/B data...")
    D = load_all()
    print(f"  pool: {D['n_scen']} scenarios x {D['n_cfg']} configs")

    n05, n95 = _confirm_pct_direction(D)
    print(f"\nDirection check (median N2O, Mt/yr, at 2100): pct05={n05:.3f} > pct95={n95:.3f}  -- OK, "
         "pct05 is least ambitious (highest N2O), pct95 most ambitious.")

    fits = {}
    print("\nBuilding fan-chart variants...")
    for kind, tag in (("viridis", "viridis"), ("single_hue", "single_hue"), ("diverging", "diverging")):
        fits[kind] = build_fan(D, kind, outdir, f"figure2_revise_fan_{tag}")

    print("\nBuilding Panel C marginals variant...")
    f_marg = build_panelC_marginals(D, outdir, "figure2_revise_panelC_marginals")

    print("\nBuilding v2 fan-chart variants (no ar6 line, fixed key, range indicators; "
         "with and without Panel C)...")
    for kind, tag in (("viridis", "viridis"), ("single_hue", "single_hue"), ("diverging", "diverging")):
        build_fan_v2(D, kind, outdir, f"figure2_revise_fan_v2_{tag}", show_panelC=True)
        build_fan_v2(D, kind, outdir, f"figure2_revise_fan_v2_{tag}_noC", show_panelC=False)

    print("\nBuilding v3 fan-chart variants (discrete-block key/range indicator, Title-Case Panel A "
         "title, 'Year' capitalised, Zero N2O moved, decluttered value labels)...")
    for kind, tag in (("viridis", "viridis"), ("single_hue", "single_hue"), ("diverging", "diverging")):
        build_fan_v3(D, kind, outdir, f"figure2_revise_fan_v3_{tag}", show_panelC=True)
        build_fan_v3(D, kind, outdir, f"figure2_revise_fan_v3_{tag}_noC", show_panelC=False)

    lines = [
        "figure2_revise -- plotted numbers", "=" * 60, "",
        f"Pool: {D['n_scen']} scenarios x {D['n_cfg']} configs (Tier A/B, merged postrun pool).",
        "",
        "Direction check (median N2O, Mt/yr, at 2100.0, across all scenarios):",
        f"  pct05 = {n05:.4f}  (least ambitious -- highest N2O)",
        f"  pct95 = {n95:.4f}  (most ambitious -- lowest N2O)",
        "  Confirmed pct05 > pct95, i.e. the documented ranking direction, before drawing any band.",
        "",
        "Panel C fit (x = pct05-pct95 dT at 2100, y = ar6 2100 warming), same across all three "
        "colour variants (bands don't change the panel C data):",
    ]
    for kind, f in fits.items():
        lines.append(f"  {kind:>11s}: slope={f['slope']:+.5f} K/K  95% CI [{f['lo']:+.5f}, {f['hi']:+.5f}]  "
                    f"R2={f['r2']:.4f}  n={f['n']}")
    lines += [
        "",
        "Band construction: fill_between of the ACROSS-SCENARIOS median line of each named "
        "percentile arm (pct05/10/25/75/90/95), nested around the pct50 line -- NOT a per-scenario "
        "spread (each pctXX arm is a single shared fractional pathway grafted onto every scenario's "
        "own 2026.5 level, so its across-scenario spread is ~0 by construction; see the module "
        "docstring and figure_revise_common.py).",
        "",
        "Colour treatments: viridis (sequential, 3 points sampled at 0.12/0.42/0.72), single_hue "
        "(Okabe-Ito blue #0072B2, lightness 0.88/0.68/0.46 outer->inner), diverging (RdBu_r, split "
        "at pct50: warm=less-ambitious side, cool=more-ambitious side).",
        "",
        "v2 (2026-09-24 follow-up, _v2/_v2_*_noC files, v1 untouched):",
        "  Dropped the ar6 line from Panel A (the solid 'unmodified' line) and Panel B (the bold "
        "axhline(0) styled as an ar6 reference -- now a plain thin grey zero line, unlabelled).",
        "  Fixed the key: pct50 used to get its OWN fill segment coloured literally 'black' (the "
        "scheme's line colour, reused by mistake for the fill too). Now pct50 has no fill of its own "
        "-- the gradient runs smoothly through it -- and the median is marked with a black LINE only. "
        "Key x-axis is now the actual percentile VALUE (5..95), not 7 equal steps, so segment widths "
        "are proportional (25-50 spans 25 units, 5-10 spans 5 units -- exactly 5x) and the gradient "
        "is smooth (imshow), not discrete blocks.",
        "  Added a matching smooth vertical range indicator at the right edge of Panel A and Panel B: "
        "same gradient construction, positioned by each band's ACTUAL VALUE at 2200 (not percentile "
        "rank), with the value labelled at all 7 percentile positions and a black line at the median.",
        "  Panel A: title shortened to 'N2O Pathways (Ranked Ambition)'; y-label shortened to 'N2O "
        "emissions (% of 2026)'; legend removed, replaced with a plain 'Zero N2O' text label on the "
        "dashed line (Panel B gets the same text label, no legend change needed there since it never "
        "had one).",
        "  New: figure2_revise_fan_v2_{viridis,single_hue,diverging}_noC -- same Panel A/B, Panel C "
        "omitted (2-panel figure).",
        "",
        "v3 (2026-09-24 follow-up, _v3/_v3_*_noC files, v1/v2 untouched):",
        "  Key and range indicator switched from a smooth/blended gradient to DISCRETE colour "
        "blocks that match draw_fan's own fill_between segments exactly (outer/middle/inner, or the "
        "diverging warm/cool sub-bands) -- no colour is invented at pct50 any more; it's a boundary "
        "between two real segments, marked with a black line. Key x-axis unchanged (actual "
        "percentile value 5..95, proportional widths).",
        "  Range-indicator value labels are now decluttered (_declutter_labels): if two consecutive "
        "values (e.g. pct90/pct95) sit closer together than 13% of the panel's y-range, the lower "
        "label is nudged down just enough to clear -- the coloured blocks/median line stay at their "
        "true positions, only the TEXT moves.",
        "  Panel A title -> Title Case ('N2O Emissions Pathways (Ranked Ambition)'); 'year' -> "
        "'Year' on both panels' x-axis. Panel B's 'Zero N2O' label moved up and to the right (was "
        "sitting below the line near x=2115; now above it, near x=2160).",
    ]
    fc.write_numbers(outdir, "figure2_revise", lines)
    print("\nDONE.")


if __name__ == "__main__":
    main()
