"""
demo_macc_figure.py -- PROVISIONAL, demonstrative N2O marginal abatement
cost curve (MACC) with CDR cost bands drawn across it at R x P_CDR.

NOT A RESULT. Most measures in n2o_measure_table_working.csv have a cost but
no sourced global potential; this figure shows the shape of the comparison
and makes the gaps visible. Every rendering carries a PROVISIONAL banner.

Construction (standard MACC, nothing bespoke):
  * one block per measure; width = annual abatement potential (Mt N2O/yr),
    height = cost ($/tN2O, low end of the source range); a thin bar runs to
    the high end of the range;
  * blocks sorted by (low-end) cost, cheapest first, laid end to end, so x is
    cumulative potential;
  * CDR technologies as horizontal bands at R x P_CDR (demo_macc_cdr_costs.py).

Inclusion rule (from the brief, not relaxed): INCLUDE_IN_MACC == YES and a
non-empty cost and a non-empty potential with a named source. One documented
exception, also from the brief (Sec. 1, option a): the four adipic/nitric acid
measures have no per-measure potential, but the table's notes give one
combined UNEP/FAO 2024 figure (0.60 Mt N2O/yr, 2050). They are collapsed into
a single block at that width spanning their cost range. --strict-potential-column
turns this off and applies the rule to the potential column only.

Usage:
  ./.venv/bin/python demo_macc_figure.py                 # R = 339 and 416
  ./.venv/bin/python demo_macc_figure.py --R 339 --outdir figures_demo_macc
"""
import argparse
import math
import os
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import figure_style as fs
import demo_macc_cdr_costs as cdr

PROJECT_DIR = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TABLE = os.path.join(PROJECT_DIR, "n2o_measure_table_working.csv")
DEFAULT_OUTDIR = os.path.join(PROJECT_DIR, "figures_demo_macc")

REQUIRED_COLUMNS = ["measure", "sector", "cost_usd_per_tN2O", "cost_per_tN2O_source",
                    "global_potential_MtN2O_yr", "potential_source", "INCLUDE_IN_MACC",
                    "notes_and_gaps", "n2o_effect_pct", "efficacy_source"]

# Industrial combined potential (brief Sec. 1, option a). Lives in the
# table's notes_and_gaps column, not in global_potential_MtN2O_yr; we check
# the note still says this before using it.
INDUSTRIAL_COMBINED_POTENTIAL = 0.60
INDUSTRIAL_COMBINED_SOURCE = "UNEP/FAO 2024 (2050), adipic + nitric acid combined"
INDUSTRIAL_NOTE_PATTERN = r"0\.60 Mt for adipic\+nitric combined"

DIETARY_SHIFT_RANGE = (0.055, 0.181)   # checked against the table at load time

# Local colours (figure_style defines none for CDR); same hue = same tech family.
BAND_COLOR = {
    "daccs_current": "#6A3D9A",
    "daccs_scale": "#B07CC6",
    "beccs_ipcc": "#D98E04",
    "biochar": "#8C510A",
    "afforestation": "#1B7837",
}
BLOCK_FILL = "#4D4D4D"
BLOCK_EDGE = "#1A1A1A"
COST_ONLY_INK = "#555555"
PROVISIONAL_RED = "#B2182B"

LOG_FLOOR = 10.0          # $/tN2O; zero-cost items sit in [LOG_FLOOR, ZERO_BAND_TOP]
ZERO_BAND_TOP = 16.0
LOG_YMAX = 5.0e6


# ======================================================================
# Loading
# ======================================================================
def _fail(path, msg):
    raise ValueError(f"{path}: {msg}")


def parse_number_range(text, path, measure, column):
    """'66' -> (66, 66); '16700-33100' -> (16700, 33100); 'a or b' -> ('or', [a, b])."""
    s = str(text).strip()
    m = re.fullmatch(r"([\d.]+)\s+or\s+([\d.]+)", s)
    if m:
        return ("or", [float(m.group(1)), float(m.group(2))])
    m = re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    try:
        v = float(s)
    except ValueError:
        _fail(path, f"row {measure!r}: cannot parse {column}={s!r}; expected a number, 'lo-hi' or 'a or b'")
    return (v, v)


def load_table(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected the N2O measure working table "
                                f"(n2o_measure_table_working.csv) with columns {REQUIRED_COLUMNS}")
    df = pd.read_csv(path, dtype=str)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        _fail(path, f"missing columns {missing}; have {list(df.columns)}")
    df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
    df = df.replace("", np.nan)
    bad = sorted(set(df["INCLUDE_IN_MACC"].dropna()) - {"YES", "NO", "MAYBE", "EXCLUDE"})
    if bad:
        _fail(path, f"unexpected INCLUDE_IN_MACC values {bad}; expected YES/NO/MAYBE/EXCLUDE")
    return df


def build_inputs(df, path, strict):
    """Split the table into curve blocks, cost-only points and gap lists."""
    yes = df[df["INCLUDE_IN_MACC"] == "YES"]
    has_cost = yes["cost_usd_per_tN2O"].notna()
    has_pot = yes["global_potential_MtN2O_yr"].notna() & yes["potential_source"].notna()

    blocks, cost_only = [], []

    # -- 1. rows passing the literal rule
    for _, r in yes[has_cost & has_pot].iterrows():
        cost = parse_number_range(r["cost_usd_per_tN2O"], path, r["measure"], "cost_usd_per_tN2O")
        pot = parse_number_range(r["global_potential_MtN2O_yr"], path, r["measure"], "global_potential_MtN2O_yr")
        if pot[0] != pot[1]:
            _fail(path, f"row {r['measure']!r}: potential is a range {pot}; a block needs one width")
        base = dict(measure=r["measure"], members=r["measure"], sector=r["sector"],
                    potential=pot[0], potential_source=r["potential_source"])
        if cost[0] == "or":
            # Unresolved conflict (wastewater): one block, drawn once per cost value.
            if r["cost_per_tN2O_source"] != "CONFLICT":
                _fail(path, f"row {r['measure']!r}: 'a or b' cost but cost_per_tN2O_source is not CONFLICT")
            variant_names = _conflict_variant_names(r, path)
            variants = [dict(name=n, low=v, high=v) for n, v in zip(variant_names, cost[1])]
            blocks.append(dict(base, conflict=True, variants=variants, cost_source="CONFLICT"))
        else:
            blocks.append(dict(base, conflict=False,
                               variants=[dict(name="", low=cost[0], high=cost[1])],
                               cost_source=r["cost_per_tN2O_source"]))

    # -- 2. industrial combined block (brief Sec. 1, option a)
    ind = yes[has_cost & ~has_pot & (yes["sector"] == "industrial")]
    if not strict:
        if len(ind) == 0:
            _fail(path, "no industrial rows with cost and no potential; the option-(a) grouping has nothing to group")
        notes_ok = ind["notes_and_gaps"].fillna("").str.contains(INDUSTRIAL_NOTE_PATTERN, regex=True)
        if not notes_ok.any():
            _fail(path, f"industrial notes no longer contain /{INDUSTRIAL_NOTE_PATTERN}/; "
                        f"re-check the combined potential before using {INDUSTRIAL_COMBINED_POTENTIAL}")
        ranges = [parse_number_range(c, path, m, "cost_usd_per_tN2O")
                  for m, c in zip(ind["measure"], ind["cost_usd_per_tN2O"])]
        lows, highs = [lo for lo, _ in ranges], [hi for _, hi in ranges]
        blocks.append(dict(
            measure="Adipic + nitric acid abatement (4 measures, combined)",
            members="; ".join(f"{m} (${c})" for m, c in zip(ind["measure"], ind["cost_usd_per_tN2O"])),
            sector="industrial", potential=INDUSTRIAL_COMBINED_POTENTIAL,
            potential_source=INDUSTRIAL_COMBINED_SOURCE + " [from notes_and_gaps column]",
            conflict=False, variants=[dict(name="", low=min(lows), high=max(highs))],
            member_costs=sorted(lows + highs), cost_source="Winiwarter 2018 T1 (range across the 4 measures)"))

    # -- 3. cost-only measures (cost known, potential not sourced)
    ind_measures = set() if strict else set(ind["measure"])
    for _, r in yes[has_cost & ~has_pot].iterrows():
        if r["measure"] in ind_measures:
            continue
        lo, hi = parse_number_range(r["cost_usd_per_tN2O"], path, r["measure"], "cost_usd_per_tN2O")
        cost_only.append(dict(measure=r["measure"], sector=r["sector"], low=lo, high=hi,
                              cost_source=r["cost_per_tN2O_source"]))
    cost_only.sort(key=lambda d: d["measure"].lower())

    # -- 4. gaps reported but not plotted as blocks
    pot_only = yes[~has_cost & has_pot][["measure", "global_potential_MtN2O_yr", "potential_source"]]
    excluded_no = df[df["INCLUDE_IN_MACC"] == "NO"][["measure", "n2o_effect_pct", "notes_and_gaps"]]
    diet = df[df["measure"].str.lower().str.startswith("dietary shift")]
    if len(diet) != 1:
        _fail(path, f"expected exactly one 'Dietary shift' row, found {len(diet)}")
    d_lo, d_hi = parse_number_range(diet.iloc[0]["global_potential_MtN2O_yr"], path, "Dietary shift",
                                    "global_potential_MtN2O_yr")
    if (d_lo, d_hi) != DIETARY_SHIFT_RANGE:
        _fail(path, f"Dietary shift potential is {(d_lo, d_hi)}, figure text assumes {DIETARY_SHIFT_RANGE}")

    # Sort cheapest first by the low end of each block's cost (the block
    # height). A conflicted block sorts on its lowest variant.
    blocks.sort(key=lambda b: min(v["low"] for v in b["variants"]))
    x = 0.0
    for b in blocks:
        b["x0"], b["x1"] = x, x + b["potential"]
        x = b["x1"]

    n_in_curve = sum(len(b["members"].split("; ")) for b in blocks)
    return dict(blocks=blocks, cost_only=cost_only, pot_only=pot_only, excluded_no=excluded_no,
                diet=(d_lo, d_hi), diet_source=diet.iloc[0]["potential_source"],
                n_in_curve=n_in_curve, m_total=len(yes), total_potential=x)


def _conflict_variant_names(row, path):
    """Name each value of a CONFLICT cost from the row's own notes, so the
    labels come from the table rather than from this script."""
    notes = row["notes_and_gaps"] or ""
    if "Winiwarter" in notes and "UNEP-FAO" in notes:
        return ["Winiwarter 2018 (free co-benefit)", "UNEP/FAO 2024"]
    _fail(path, f"row {row['measure']!r}: CONFLICT cost but notes do not name both sources: {notes!r}")


def load_n2o_2020_reference():
    """Pooled median (all scenarios) of Tier B ar6-arm N2O emissions at 2020,
    Mt N2O/yr. Uses the project's existing loader (fails loudly with the
    filename if postrun/ is missing)."""
    import costcomp_common as cc
    data, tp, sidx, arms = cc.tier_b_n2o()
    ti = cc.time_index(tp, 2020)
    vals = data[:, arms.index("ar6"), ti, 2].astype(float)
    if np.isnan(vals).any():
        raise ValueError(f"postrun/tierB/n2o.npz: {np.isnan(vals).sum()} NaN ar6 values at 2020")
    return float(np.median(vals)), len(vals)


# ======================================================================
# Crossing structure
# ======================================================================
def relation(low, high, band_low, band_high):
    """Standard interval comparison of a measure's cost range with a band."""
    if high < band_low:
        return "below"
    if low > band_high:
        return "above"
    return "overlaps"


def band_ranges(R, include_afforestation):
    return [dict(e, y0=cdr.to_usd_per_tN2O(e["low"], R), y1=cdr.to_usd_per_tN2O(e["high"], R))
            for e in cdr.drawn_bands(include_afforestation)]


def crossing_rows(inp, bands, R):
    rows = []
    for b in inp["blocks"]:
        for v in b["variants"]:
            row = dict(measure=b["measure"] + (f" [{v['name']}]" if v["name"] else ""),
                       members=b["members"], sector=b["sector"],
                       cost_low_usd_per_tN2O=v["low"], cost_high_usd_per_tN2O=v["high"],
                       cost_source=v["name"] or b["cost_source"],
                       potential_MtN2O_yr=b["potential"], potential_source=b["potential_source"],
                       x_start=round(b["x0"], 6), x_end=round(b["x1"], 6), R_tCO2_per_tN2O=R)
            rels = {e["key"]: relation(v["low"], v["high"], e["y0"], e["y1"]) for e in bands}
            row.update({f"vs_{k}": r for k, r in rels.items()})
            row["below_bands"] = ";".join(k for k, r in rels.items() if r == "below")
            rows.append(row)
    return pd.DataFrame(rows)


def cost_only_rows(inp, bands, R):
    rows = []
    for c in inp["cost_only"]:
        row = dict(measure=c["measure"], sector=c["sector"], cost_low_usd_per_tN2O=c["low"],
                   cost_high_usd_per_tN2O=c["high"], cost_source=c["cost_source"],
                   potential="NOT SOURCED", R_tCO2_per_tN2O=R)
        rels = {e["key"]: relation(c["low"], c["high"], e["y0"], e["y1"]) for e in bands}
        row.update({f"vs_{k}": r for k, r in rels.items()})
        row["below_bands"] = ";".join(k for k, r in rels.items() if r == "below")
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================
# Drawing
# ======================================================================
def _dollar_tick(v, _pos):
    """Log-axis tick text without mathtext: 10 -> $10, 1e5 -> $100k."""
    if v >= 1e6:
        return f"${v / 1e6:g}M"
    if v >= 1e3:
        return f"${v / 1e3:g}k"
    return f"${v:g}"


def _y(v, log):
    """Where a cost sits on the y axis. $0 on a log axis cannot be drawn at
    0, so it goes in the labelled floor strip -- not fudged to $1."""
    if log and v <= 0:
        return math.sqrt(LOG_FLOOR * ZERO_BAND_TOP)
    return v


def _spread_labels(ys, log, min_gap):
    """Nudge label positions apart (in log10 or linear units) so the band
    labels at the right edge never overprint. Order is preserved."""
    t = [math.log10(y) if log else y for y in ys]
    order = np.argsort(t)
    out = list(t)
    for k in range(1, len(order)):
        i, j = order[k], order[k - 1]
        if out[i] - out[j] < min_gap:
            out[i] = out[j] + min_gap
    return [10 ** v if log else v for v in out]


def draw(inp, R, log, outbase, include_afforestation, n2o_ref, n_ref_scen, linear_ymax):
    fs.apply_rcparams()
    # Every label here contains literal dollar signs; turn mathtext off for
    # this figure only (local override, figure_style.py is not modified).
    matplotlib.rcParams["text.parse_math"] = False
    bands = band_ranges(R, include_afforestation)
    ymin, ymax = (LOG_FLOOR, LOG_YMAX) if log else (0.0, linear_ymax)

    fig = plt.figure(figsize=(14, 10.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.25], wspace=0.05,
                          left=0.08, right=0.83, top=0.87, bottom=0.37)
    ax = fig.add_subplot(gs[0])
    axc = fig.add_subplot(gs[1], sharey=ax)
    for a in (ax, axc):
        a.set_yscale("log" if log else "linear")
        a.set_ylim(ymin, ymax)

    # --- CDR bands (both panels, shared y) ---
    for e in bands:
        faint = e["draw"] == "faint"
        col = BAND_COLOR[e["key"]]
        for a in (ax, axc):
            a.axhspan(e["y0"], e["y1"], color=col, alpha=0.05 if faint else 0.10, lw=0, zorder=0)
            for yv in (e["y0"], e["y1"]):
                a.axhline(yv, color=col, lw=0.8 if faint else 1.2, ls=(0, (2, 3)) if faint else (0, (6, 3)),
                          alpha=0.55 if faint else 0.95, zorder=1)
    # labels at the right-hand edge, de-collided
    mids = [math.sqrt(e["y0"] * e["y1"]) if log else 0.5 * (e["y0"] + min(e["y1"], ymax)) for e in bands]
    lab_y = _spread_labels(mids, log, 0.52 if log else 0.085 * (ymax - ymin))
    for e, m, ly in zip(bands, mids, lab_y):
        faint = e["draw"] == "faint"
        txt = (f"{e['label']}{' *' if faint else ''}\n${e['low']:,}–{e['high']:,}/tCO₂"
               f" (p.{e['page']})\n→ ${e['y0']:,.0f}–{e['y1']:,.0f}/tN₂O")
        axc.annotate(txt, xy=(1.0, m), xycoords=("axes fraction", "data"),
                     xytext=(1.04, ly), textcoords=("axes fraction", "data"),
                     fontsize=7.3, va="center", ha="left", color="#222222" if not faint else "#666666",
                     arrowprops=dict(arrowstyle="-", color=BAND_COLOR[e["key"]], lw=0.8),
                     annotation_clip=False)
        axc.plot([1.005, 1.03], [m, m], transform=axc.get_yaxis_transform(), color=BAND_COLOR[e["key"]],
                 lw=4, solid_capstyle="butt", clip_on=False)

    # --- zero-cost floor strip (log only) ---
    if log:
        for a in (ax, axc):
            a.axhspan(LOG_FLOOR, ZERO_BAND_TOP, color="#000000", alpha=0.06, lw=0, zorder=0)
        ax.text(-0.012, math.sqrt(LOG_FLOOR * ZERO_BAND_TOP), "$0 / negative cost ▽",
                transform=ax.get_yaxis_transform(), fontsize=7.5, va="center", ha="right", color="#333333")

    # --- MACC blocks ---
    y_floor = ymin
    # On a linear axis every block sits near $0, so stack their labels at
    # fixed heights instead of at the block tops (which would overprint).
    lin_slot = iter(ymin + f * (ymax - ymin) for f in (0.10, 0.19, 0.28, 0.37, 0.46, 0.55))

    def label_pos(x_text, y_log):
        return (x_text, y_log) if log else (x_text + 0.6, next(lin_slot))

    for b in inp["blocks"]:
        w = b["x1"] - b["x0"]
        xc = 0.5 * (b["x0"] + b["x1"])
        if b["conflict"]:
            hatches = ["\\\\\\\\", "////"]
            for v, h in zip(b["variants"], hatches):
                top = ZERO_BAND_TOP if (log and v["low"] <= 0) else max(v["low"], y_floor)
                if not log and v["low"] <= 0:
                    top = y_floor + 0.006 * (ymax - ymin)
                ax.add_patch(Rectangle((b["x0"], y_floor), w, top - y_floor, facecolor="none",
                                       edgecolor=BLOCK_EDGE, hatch=h, lw=1.1, zorder=3))
                if v["low"] <= 0:
                    ax.plot(xc, _y(0, log), marker="v", ms=8, color=BLOCK_EDGE, mfc="white", zorder=5)
                ax.annotate(f"{b['measure']}\n{v['name']}: ${v['low']:,.0f}/tN₂O"
                            + ("  (hatched \\\\)" if h.startswith("\\") else "  (hatched //)"),
                            xy=(b["x1"], _y(v["low"], log)),
                            xytext=label_pos(b["x1"] + (2.2 if v["low"] <= 0 else 0.6),
                                             _y(v["low"], log) * (1.9 if (log and v["low"] <= 0) else 1)),
                            fontsize=7.5, va="center",
                            arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
        else:
            v = b["variants"][0]
            ax.add_patch(Rectangle((b["x0"], y_floor), w, v["low"] - y_floor, facecolor=BLOCK_FILL,
                                   edgecolor="white", lw=1.5, zorder=3))
            if v["high"] > v["low"]:
                ax.plot([xc, xc], [v["low"], min(v["high"], ymax)], color=BLOCK_EDGE, lw=1.0, zorder=4)
                ax.plot([xc - 0.06 * w, xc + 0.06 * w], [v["high"]] * 2, color=BLOCK_EDGE, lw=1.0, zorder=4)
            for mc in b.get("member_costs", []):
                ax.plot(xc, mc, marker="_", ms=7, color=BLOCK_EDGE, zorder=4)
            ax.annotate(f"{b['measure']}\n${v['low']:,.0f}–{v['high']:,.0f}/tN₂O (Winiwarter 2018);"
                        f" width {b['potential']:.2f} Mt ({INDUSTRIAL_COMBINED_SOURCE.split(' (')[0]})",
                        xy=(b["x1"], _y(v["low"], log)), xytext=label_pos(b["x1"] + 0.25, _y(v["low"], log) * 1.6),
                        fontsize=7.5, va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))

    # --- reference line: 2020 anthropogenic N2O ---
    xmax = max(n2o_ref * 1.06, inp["total_potential"] * 1.5)
    ax.set_xlim(0, xmax)
    ax.axvline(n2o_ref, color="#000000", lw=0.9, alpha=0.35, ls=(0, (1, 2)), zorder=1)
    ax.text(n2o_ref, 0.5, f"2020 anthropogenic N₂O\n{n2o_ref:.2f} Mt N₂O/yr\n(Tier B ar6, pooled median,\n"
                          f"n={n_ref_scen} scenarios)", transform=ax.get_xaxis_transform(),
            rotation=90, ha="right", va="center", fontsize=7.3, color="#444444")
    ax.axvline(inp["total_potential"], color=BLOCK_EDGE, lw=0.6, alpha=0.5, zorder=1)

    # --- dietary shift: non-technical wedge, NOT a block, NOT priced ---
    d_lo, d_hi = inp["diet"]
    x0 = inp["total_potential"]
    yb = 0.955
    tr = ax.get_xaxis_transform()
    ax.annotate("", xy=(x0 + d_hi, yb), xytext=(x0, yb), xycoords=tr,
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#2C7FB8"))
    ax.plot([x0 + d_lo] * 2, [yb - 0.012, yb + 0.012], transform=tr, color="#2C7FB8", lw=1.2)
    ax.text(x0 + d_hi + 0.15, yb, f"Dietary shift {d_lo}–{d_hi} Mt N₂O/yr (Cui 2024 et al.): "
                                  "non-technical wedge, not a technology, not priced",
            transform=tr, fontsize=7.5, va="center", color="#1F5F8B")

    # --- gap box: potential sourced, cost not ---
    po = inp["pot_only"]
    gap = "Potential sourced, cost NOT yet sourced (not drawn):\n" + "\n".join(
        f"  • {m}: {p} Mt ({s.split(' (')[0]})" for m, p, s in
        zip(po["measure"], po["global_potential_MtN2O_yr"], po["potential_source"]))
    ax.text(0.45 if log else 0.33, 0.29 if log else 0.62, gap, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#BBBBBB", lw=0.6), zorder=6)

    ax.set_xlabel("Cumulative abatement potential (Mt N₂O/yr)")
    ax.set_ylabel(f"Cost (US$ per t N₂O){'  — log scale' if log else f'  — linear, clipped at ${ymax:,.0f}'}\n"
                  f"CDR bands at R = {R:g} tCO₂/tN₂O ({cdr.describe_R(R)})")
    ax.set_title("N₂O abatement measures (blocks) vs CO₂ removal that offsets the same forcing (bands)",
                 loc="left")
    if log:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_dollar_tick))
    if not log:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # --- cost-only panel ---
    co = inp["cost_only"]
    xs = np.arange(len(co))
    for xi, c in zip(xs, co):
        lo, hi = c["low"], c["high"]
        if not log and lo > ymax:
            axc.annotate(f"↑ ${lo:,.0f}", xy=(xi, ymax), xytext=(xi, ymax * 0.93), ha="center", fontsize=6.5,
                         color=COST_ONLY_INK, rotation=90, va="top")
            continue
        if hi > lo:
            axc.plot([xi, xi], [lo, min(hi, ymax)], color=COST_ONLY_INK, lw=1.0, zorder=4)
            if not log and hi > ymax:
                axc.annotate(f"↑ ${hi:,.0f}", xy=(xi, ymax), xytext=(xi + 0.15, ymax * 0.97), fontsize=6.5,
                             color=COST_ONLY_INK, va="top", rotation=90)
        if lo <= 0:
            axc.plot(xi, _y(0, log), marker="v", ms=8, color=COST_ONLY_INK, mfc="white", zorder=5)
        else:
            axc.plot(xi, lo, marker="o", ms=6, color=COST_ONLY_INK, mfc="white", mew=1.2, zorder=5)
    axc.set_xlim(-0.7, len(co) - 0.3)
    axc.set_xticks(xs)
    axc.set_xticklabels([textwrap.shorten(c["measure"], 44, placeholder="…") for c in co], rotation=90,
                        ha="center", fontsize=7.0)
    axc.tick_params(axis="y", labelleft=False)
    axc.grid(False, axis="x")
    axc.set_title("Cost known,\npotential not yet sourced", fontsize=9.5, loc="left", pad=14)
    axc.text(0.0, 1.005, "alphabetical; x has no meaning", transform=axc.transAxes, ha="left", va="bottom",
             fontsize=6.8, color="#666666")

    # --- PROVISIONAL banner ---
    banner = (f"PROVISIONAL — abatement potentials incomplete. Only {inp['n_in_curve']} measures of "
              f"{inp['m_total']} in the working table have a sourced cost and a sourced global potential"
              f"{'' if inp.get('strict') else ' (4 of them share one combined industrial potential)'}.\n"
              f"Cost-only measures shown in the right-hand panel. Not for citation.")
    fig.text(0.08, 0.975, banner, fontsize=10.5, fontweight="bold", color=PROVISIONAL_RED, va="top",
             bbox=dict(boxstyle="square,pad=0.5", fc="#FDECEC", ec=PROVISIONAL_RED, lw=1.5))
    fig.text(0.5, 0.6, "PROVISIONAL", fontsize=70, color=PROVISIONAL_RED, alpha=0.06, rotation=18,
             ha="center", va="center", fontweight="bold", zorder=0)

    fig.text(0.08, 0.012, caption(inp, R, n2o_ref, include_afforestation, log, ymax), fontsize=7.6,
             va="bottom", ha="left", color="#222222", wrap=False)

    for ext in ("pdf", "png"):
        fig.savefig(f"{outbase}.{ext}")
    plt.close(fig)


# Short display names for the minimal figure (full names stay in the CSVs).
SHORT_BLOCK_NAME = {
    "Wastewater - process optimisation": "Wastewater process optimisation",
    "Adipic + nitric acid abatement (4 measures, combined)": "Adipic + nitric acid",
}
SHORT_VARIANT_NAME = {"Winiwarter 2018 (free co-benefit)": "Winiwarter", "UNEP/FAO 2024": "UNEP/FAO"}


CDR_POINT_TITLE = {
    "mid": "CDR lines = arithmetic midpoint of each source range, (low + high) / 2",
    "geomean": "CDR lines = geometric midpoint of each source range, \u221a(low \u00d7 high)",
}


def cdr_point_value(entry, how):
    """One summary number for a CDR cost RANGE ($/tCO2). The source gives
    ranges only, no mean: 'mid' is the arithmetic midpoint, 'geomean' the
    geometric midpoint (the visual centre of the band on a log axis)."""
    if how == "mid":
        return 0.5 * (entry["low"] + entry["high"])
    if how == "geomean":
        return math.sqrt(entry["low"] * entry["high"])
    raise ValueError(f"cdr_point must be 'mid' or 'geomean', got {how!r}")


def point_crossing_rows(inp, R, include_afforestation, how):
    """Each block / cost-only measure vs each single CDR line: is the whole
    cost range cheaper, dearer, or does it straddle the line?"""
    rows = []
    items = [(b["measure"] + (f" [{v['name']}]" if v["name"] else ""), "curve", v["low"], v["high"])
             for b in inp["blocks"] for v in b["variants"]]
    items += [(c["measure"], "cost-only", c["low"], c["high"]) for c in inp["cost_only"]]
    for e in cdr.drawn_bands(include_afforestation):
        p = cdr_point_value(e, how)
        line = cdr.to_usd_per_tN2O(p, R)
        for name, panel, lo, hi in items:
            rel = "abatement cheaper" if hi < line else ("removal cheaper" if lo > line else "straddles")
            rows.append(dict(cdr=e["label"], summary=how, cdr_usd_per_tCO2=round(p, 1),
                             cdr_usd_per_tN2O=round(line), measure=name, panel=panel,
                             cost_low_usd_per_tN2O=lo, cost_high_usd_per_tN2O=hi, result=rel, R_tCO2_per_tN2O=R))
    return pd.DataFrame(rows)


def draw_minimal(inp, R, outbase, include_afforestation, cdr_point=None, clean=False):
    """Low-text version of the log-y figure: band names + costs, measure
    names + costs, R, and a one-line PROVISIONAL tag (required on every
    rendering). No caption, gap box, reference line or dietary arrow --
    those live in the full figure and the notes file. The x axis is zoomed
    to the curve itself so the blocks are wide enough to read."""
    fs.apply_rcparams()
    matplotlib.rcParams["text.parse_math"] = False
    bands = band_ranges(R, include_afforestation)

    fig = plt.figure(figsize=(12, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.2], wspace=0.05,
                          left=0.08, right=0.80, top=0.90, bottom=0.30)
    ax = fig.add_subplot(gs[0])
    axc = fig.add_subplot(gs[1], sharey=ax)
    for a in (ax, axc):
        a.set_yscale("log")
        a.set_ylim(LOG_FLOOR, LOG_YMAX)
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_dollar_tick))

    # CDR: either the full band (default) or one solid line per technology at
    # a single summary value of its range (cdr_point = "mid" or "geomean").
    for e in bands:
        e["point_tco2"] = cdr_point_value(e, cdr_point) if cdr_point else None
    for e in bands:
        faint = e["draw"] == "faint"
        col = BAND_COLOR[e["key"]]
        for a in (ax, axc):
            if cdr_point:
                a.axhline(cdr.to_usd_per_tN2O(e["point_tco2"], R), color=col, lw=1.0 if faint else 2.0,
                          ls=(0, (2, 2)) if faint else "-", alpha=0.6 if faint else 1.0, zorder=1)
                continue
            a.axhspan(e["y0"], e["y1"], color=col, alpha=0.05 if faint else 0.10, lw=0, zorder=0)
            for yv in (e["y0"], e["y1"]):
                a.axhline(yv, color=col, lw=0.8 if faint else 1.2,
                          ls=(0, (2, 3)) if faint else (0, (6, 3)), alpha=0.55 if faint else 0.95, zorder=1)
    if cdr_point:
        mids = [cdr.to_usd_per_tN2O(e["point_tco2"], R) for e in bands]
    else:
        mids = [math.sqrt(e["y0"] * e["y1"]) for e in bands]
    for e, m, ly in zip(bands, mids, _spread_labels(mids, True, 0.30 if cdr_point else 0.46)):
        name = "Afforestation (low confidence)" if e["key"] == "afforestation" else e["label"]
        if cdr_point:
            txt = f"{name}  ${e['point_tco2']:,.0f}/tCO₂"
        else:
            txt = f"{name}\n${e['low']:,}–{e['high']:,}/tCO₂"
        axc.annotate(txt, xy=(1.0, m), xycoords=("axes fraction", "data"),
                     xytext=(1.05, ly), textcoords=("axes fraction", "data"), fontsize=8, va="center",
                     color="#666666" if e["draw"] == "faint" else "#222222",
                     arrowprops=dict(arrowstyle="-", color=BAND_COLOR[e["key"]], lw=0.8), annotation_clip=False)
        axc.plot([1.005, 1.035], [m, m], transform=axc.get_yaxis_transform(), color=BAND_COLOR[e["key"]],
                 lw=4, solid_capstyle="butt", clip_on=False)
    if cdr_point and not clean:
        ax.set_title(CDR_POINT_TITLE[cdr_point], loc="left", fontsize=9.5, fontweight="normal", color="#444444")

    # $0 floor strip
    for a in (ax, axc):
        a.axhspan(LOG_FLOOR, ZERO_BAND_TOP, color="#000000", alpha=0.06, lw=0, zorder=0)
    ax.text(-0.012, _y(0, True), "$0", transform=ax.get_yaxis_transform(), fontsize=9, va="center", ha="right")

    # Blocks: one short label each.
    for b in inp["blocks"]:
        w, xc = b["x1"] - b["x0"], 0.5 * (b["x0"] + b["x1"])
        name = SHORT_BLOCK_NAME.get(b["measure"], b["measure"])
        if b["conflict"]:
            for v, h in zip(b["variants"], ["xxxx", "////"]):
                top = ZERO_BAND_TOP if v["low"] <= 0 else v["low"]
                ax.add_patch(Rectangle((b["x0"], LOG_FLOOR), w, top - LOG_FLOOR, facecolor="none",
                                       edgecolor=BLOCK_EDGE, hatch=h, lw=1.1, zorder=3))
                label = f"{name}: ${v['low']:,.0f} ({SHORT_VARIANT_NAME.get(v['name'], v['name'])})"
                if v["low"] <= 0:
                    # $0 variant lies in the floor strip; label it to the right of the curve
                    ax.annotate(label, xy=(xc, _y(0, True)), xytext=(inp["total_potential"] + 0.04, 28),
                                fontsize=8.5, va="center", zorder=6,
                                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555"))
                else:
                    ax.text(b["x0"] + 0.02, v["low"] * 1.35, label, fontsize=8.5, va="bottom", zorder=6)
        else:
            v = b["variants"][0]
            ax.add_patch(Rectangle((b["x0"], LOG_FLOOR), w, v["low"] - LOG_FLOOR, facecolor=BLOCK_FILL,
                                   edgecolor="white", lw=1.5, zorder=3))
            ax.plot([xc, xc], [v["low"], v["high"]], color=BLOCK_EDGE, lw=1.0, zorder=4)
            ax.plot([xc - 0.08 * w, xc + 0.08 * w], [v["high"]] * 2, color=BLOCK_EDGE, lw=1.0, zorder=4)
            ax.text(b["x1"] + 0.04, v["low"] * 1.4, f"{name}: ${v['low']:,.0f}–{v['high']:,.0f}",
                    fontsize=8.5, va="center", zorder=6)
    ax.set_xlim(0, inp["total_potential"] * 2.1)
    ax.set_xlabel("Cumulative abatement potential (Mt N₂O/yr)")
    if clean:
        # --clean: R and the CDR summary method are NOT on the figure, so the
        # caption wherever it is used must state them.
        ax.set_ylabel("Cost (US$ per t N₂O)")
    else:
        ax.set_ylabel(f"Cost (US$ per t N₂O)\nCDR {'lines' if cdr_point else 'bands'} at R = {R:g} tCO₂/tN₂O")

    # Cost-only panel
    co = inp["cost_only"]
    for xi, c in enumerate(co):
        if c["high"] > c["low"]:
            axc.plot([xi, xi], [max(c["low"], LOG_FLOOR), c["high"]], color=COST_ONLY_INK, lw=1.0, zorder=4)
        axc.plot(xi, _y(c["low"], True), marker="v" if c["low"] <= 0 else "o", ms=6 if c["low"] > 0 else 7,
                 color=COST_ONLY_INK, mfc="white", mew=1.2, zorder=5)
    axc.set_xlim(-0.7, len(co) - 0.3)
    axc.set_xticks(range(len(co)))
    axc.set_xticklabels([c["measure"] for c in co],
                        rotation=90, ha="center", fontsize=7.5)
    axc.tick_params(axis="y", labelleft=False)
    axc.grid(False, axis="x")
    axc.set_title("Cost only (no potential yet)", fontsize=9.5, loc="left")

    if not clean:
        fig.text(0.08, 0.965, "PROVISIONAL — not for citation", fontsize=10, fontweight="bold",
             color=PROVISIONAL_RED, va="top")
    for ext in ("pdf", "png"):
        fig.savefig(f"{outbase}.{ext}")
    plt.close(fig)


def caption(inp, R, n2o_ref, include_afforestation, log, ymax):
    frac = inp["total_potential"] / n2o_ref
    parts = [
        f"Standard MACC: one block per measure, width = annual abatement potential, height = low end of the "
        f"source cost range (thin bar to the high end); blocks sorted by low-end cost, cheapest first. "
        f"Curve covers {inp['total_potential']:.2f} Mt N2O/yr = {100 * frac:.1f}% of 2020 anthropogenic N2O "
        f"({n2o_ref:.2f} Mt N2O/yr; this project's Tier B ar6-arm emissions at 2020, pooled median across scenarios). "
        f"Potentials are 2050 figures (UNEP/FAO 2024); the reference is 2020 emissions.",
        f"CDR bands at R = {R:g} tCO2/tN2O ({cdr.describe_R(R).replace('$_2$', '2')}), i.e. cost of "
        f"removing the CO2 that offsets 1 t N2O = R x P_CDR. R is the forcing-matched sustained-flow rate, not GWP100 "
        f"(AR6 273). CDR costs: {cdr.SOCDR_CITATION}; nominal US$, not deflated. Report framing (p. "
        f"{cdr.SOCDR_FRAMING_PAGE}): \"{cdr.SOCDR_FRAMING_QUOTE}\"",
    ]
    if not inp.get("strict"):
        parts.append("Industrial grouping (option a): adipic- and nitric-acid measures collapsed into one block, "
                     f"width {INDUSTRIAL_COMBINED_POTENTIAL:.2f} Mt (UNEP/FAO 2024 combined 2050 potential, not split "
                     "in the source), cost spanning the four measures ($66–1,311; ticks mark each). No split assumed.")
    parts.append("UNRESOLVED CONFLICTS, both shown, no winner picked: (1) wastewater process optimisation cost — "
                 "Winiwarter 2018 €0/tCO2eq (free co-benefit, \\\\ hatch) vs UNEP/FAO 2024 $5,500/tN2O (// hatch); "
                 "(2) grazing-cattle nitrification inhibitors efficacy — Winiwarter −24% vs Soares et al. 2023 −56.6% "
                 "(95% CI −51.1 to −61.5); affects potential only, which is not yet sourced, so not visible here.")
    if include_afforestation:
        parts.append("* Afforestation/reforestation drawn faint: the source (p. 237) notes a small evidence base "
                     "focused on implementation and opportunity costs; MRV and transaction costs would raise it. "
                     "Band shows the 5–53 $/tCO2 at-scale range; wider range 0–240.")
    if not log:
        parts.append(f"Linear y clipped at ${ymax:,.0f}/tN2O; off-scale values marked ↑.")
    return "\n".join(textwrap.fill(p, 205) for p in parts)


# ======================================================================
# Companion files
# ======================================================================
def write_notes(inp, blocks_df, R, path, n2o_ref):
    L = [f"demo_macc_figure.py companion notes -- R = {R:g} tCO2/tN2O ({cdr.describe_R(R)})",
         "PROVISIONAL. Not a result. Not for citation.", "",
         f"Measures in curve: {inp['n_in_curve']} of {inp['m_total']} INCLUDE_IN_MACC=YES rows.",
         f"Total potential represented: {inp['total_potential']:.3f} Mt N2O/yr = "
         f"{100 * inp['total_potential'] / n2o_ref:.1f}% of 2020 ar6 N2O ({n2o_ref:.3f} Mt N2O/yr, Tier B pooled median).",
         "", "CROSSING STRUCTURE (below = whole cost range under the band's low edge):"]
    band_cols = [c for c in blocks_df.columns if c.startswith("vs_")]
    for _, r in blocks_df.iterrows():
        L.append(f"  {r['measure']}: ${r['cost_low_usd_per_tN2O']:,.0f}-{r['cost_high_usd_per_tN2O']:,.0f}  "
                 + ", ".join(f"{c[3:]}={r[c]}" for c in band_cols))
    if not inp.get("strict"):
        L += ["", "INDUSTRIAL GROUPING: option (a). The 0.60 Mt N2O/yr UNEP/FAO 2024 (2050) potential covers adipic +",
              "  nitric acid combined and is NOT split in any source in the table, so the four measures are one block",
              "  at width 0.60, cost spanning $66 (adipic catalytic) to $1,311 (adipic twin device). NOTE: this",
              "  potential sits in notes_and_gaps, not global_potential_MtN2O_yr; under the literal inclusion rule the",
              "  block would be excluded (run with --strict-potential-column to see that version)."]
    L += ["", "CONFLICTS (not resolved):",
          "  Wastewater process optimisation cost: Winiwarter 2018 EUR0/tCO2eq vs UNEP/FAO 2024 $5,500/tN2O. Both drawn.",
          "  Grazing cattle nitrification inhibitors EFFICACY: Winiwarter -24% vs Soares et al. 2023 -56.6%",
          "    (n=2164 obs, 95% CI -51.1 to -61.5). This changes POTENTIAL (x-width), not cost. The measure has no",
          "    sourced global potential yet, so it appears only in the cost-only panel ($97,700); when a potential is",
          "    sourced, the two efficacies give widths differing by a factor 56.6/24 = 2.36.",
          "", "EXCLUDED -- INCLUDE_IN_MACC = NO (do not reduce N2O, or effect too weak/unmeasured):"]
    for _, r in inp["excluded_no"].iterrows():
        L.append(f"  {r['measure']}: N2O effect {r['n2o_effect_pct']}  -- {r['notes_and_gaps']}")
    L += ["", f"DIETARY SHIFT (EXCLUDE): {inp['diet'][0]}-{inp['diet'][1]} Mt N2O/yr ({inp['diet_source']}).",
          "  Shown as a non-technical wedge arrow outside the curve; not a technology; no $/t constructed.",
          "", "POTENTIAL SOURCED, COST NOT SOURCED (not drawn as blocks):"]
    for _, r in inp["pot_only"].iterrows():
        L.append(f"  {r['measure']}: {r['global_potential_MtN2O_yr']} Mt ({r['potential_source']})")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=float, nargs="+",
                    default=[cdr.R_2026_ANCHOR_2100, cdr.R_NZCO2_ANCHOR_2100],
                    help="forcing-matched exchange rate(s), tCO2/tN2O; one figure set per value (default 339 416)")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--linear-ymax", type=float, default=250_000, help="clip for the linear-y variant, $/tN2O")
    ap.add_argument("--no-afforestation", action="store_true", help="drop the optional faint afforestation band")
    ap.add_argument("--strict-potential-column", action="store_true",
                    help="apply the inclusion rule to global_potential_MtN2O_yr only (drops the industrial block)")
    ap.add_argument("--cdr-point", nargs="+", choices=["mid", "geomean"],
                    help="also write minimal figures with one line per CDR tech at this summary of its range")
    ap.add_argument("--clean", action="store_true",
                    help="also write label-free minimal figures: CDR mean lines (*_clean_mean) and ranges "
                         "(*_clean_ranges); no PROVISIONAL tag, no R in the axis label")
    ap.add_argument("--minimal", action="store_true",
                    help="also write a low-text log-y version (*_logy_minimal.pdf/.png)")
    args = ap.parse_args()

    cdr.check_brief_arithmetic()
    df = load_table(args.table)
    inp = build_inputs(df, args.table, strict=args.strict_potential_column)
    inp["strict"] = args.strict_potential_column
    if not inp["blocks"]:
        raise ValueError(f"{args.table}: no measure passes the inclusion rule; nothing to draw")
    n2o_ref, n_ref = load_n2o_2020_reference()
    os.makedirs(args.outdir, exist_ok=True)
    tag_s = "_strict" if args.strict_potential_column else ""

    for R in args.R:
        bands = band_ranges(R, not args.no_afforestation)
        tag = f"R{R:g}{tag_s}"
        for log in (True, False):
            base = os.path.join(args.outdir, f"demo_macc_figure_{tag}_{'logy' if log else 'lineary'}")
            draw(inp, R, log, base, not args.no_afforestation, n2o_ref, n_ref, args.linear_ymax)
            print(f"wrote {base}.pdf / .png")
        if args.minimal:
            base = os.path.join(args.outdir, f"demo_macc_figure_{tag}_logy_minimal")
            draw_minimal(inp, R, base, not args.no_afforestation)
            print(f"wrote {base}.pdf / .png")
        if args.clean:
            for how, suffix in (("mid", "mean"), (None, "ranges")):
                base = os.path.join(args.outdir, f"demo_macc_figure_{tag}_logy_clean_{suffix}")
                draw_minimal(inp, R, base, not args.no_afforestation, cdr_point=how, clean=True)
                print(f"wrote {base}.pdf / .png")
        for how in args.cdr_point or []:
            base = os.path.join(args.outdir, f"demo_macc_figure_{tag}_logy_minimal_cdr{how}")
            draw_minimal(inp, R, base, not args.no_afforestation, cdr_point=how)
            point_crossing_rows(inp, R, not args.no_afforestation, how).to_csv(
                os.path.join(args.outdir, f"demo_macc_point_crossings_{tag}_cdr{how}.csv"), index=False)
            print(f"wrote {base}.pdf / .png + crossings CSV")
        blocks_df = crossing_rows(inp, bands, R)
        blocks_df.to_csv(os.path.join(args.outdir, f"demo_macc_blocks_{tag}.csv"), index=False)
        cost_only_rows(inp, bands, R).to_csv(os.path.join(args.outdir, f"demo_macc_cost_only_{tag}.csv"), index=False)
        write_notes(inp, blocks_df, R, os.path.join(args.outdir, f"demo_macc_notes_{tag}.txt"), n2o_ref)
        print(f"wrote companion CSVs + notes for {tag}")


if __name__ == "__main__":
    main()
