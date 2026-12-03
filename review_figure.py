#!/usr/bin/env python3
"""
review_figure.py — three-panel N2O abatement review figure.

Panel A: efficacy (% change in N2O on the treated field/plant), plus a
         separated block of aggregate (% of sector / global) estimates.
Panel B: abatement cost (2026 US$/tCO2e, log scale) with a $0 floor strip,
         a "no cost data" column, and reference cost bands.
Panel C: source size from Zhu et al. 2025 (two variants: bars and pies).

Inputs (read-only, resolved next to this script):
    figure_data.csv, aggregate_block.csv
Outputs (in --outdir, default = this script's folder):
    review_figure_bars.{pdf,png}, review_figure_pies.{pdf,png},
    review_figure_values.csv

Run:  python review_figure.py [--outdir DIR]
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DATA_PATH = SCRIPT_DIR / "figure_data.csv"
AGGREGATE_PATH = SCRIPT_DIR / "aggregate_block.csv"

# ---------------------------------------------------------------------------
# Mappings from the brief. Anything not listed here raises — no defaults.
# ---------------------------------------------------------------------------
SECTOR_TO_GROUP = {
    "Industrial processes": "Industrial & energy",
    "Energy / combustion": "Industrial & energy",
    "Wastewater": "Wastewater",
    "Cropland soils": "Cropland soils",
    "Organic soils": "Cropland soils",
    "Grazing / pasture": "Livestock & grazing",
    "Manure management": "Livestock & grazing",
    "N2O use": "N2O use",
}
GROUP_ORDER = [
    "Industrial & energy",
    "Wastewater",
    "Cropland soils",
    "Livestock & grazing",
    "N2O use",
]
# Okabe-Ito (colour-blind safe). Orange and vermillion are never adjacent.
GROUP_COLOURS = {
    "Industrial & energy": "#0072B2",  # blue
    "Wastewater": "#CC79A7",           # reddish purple
    "Cropland soils": "#E69F00",       # orange
    "Livestock & grazing": "#009E73",  # bluish green
    "N2O use": "#D55E00",              # vermillion
}
AGGREGATE_GREY = "#6E6E6E"
NO_TECH_GREY = "#4D4D4D"
MISSING_COST_GREY = "#9A9A9A"

STUDY_TYPE_TO_SHAPE = {
    "meta-analysis": "filled circle",
    "second-order meta-analysis": "filled circle",
    "field study (single site)": "filled triangle",
    "lab/reactor study": "filled triangle",
    "lab study + techno-economic analysis": "filled triangle",
    "integrated model": "open square",
    "sector assessment": "open square",
    "commentary": "open square",
    "policy and techno-economic analysis": "open square",
    "narrative review": "open square",
}
SHAPE_TO_MARKER = {
    "filled circle": ("o", True),
    "filled triangle": ("^", True),
    "open square": ("s", False),
}

# spread_type -> drawing style. "ci" = capped line; "range" = uncapped thin line.
TECH_SPREAD_STYLE = {
    "95% CI": "ci",
    "reported range": "range",
    "typical range": "range",
    "none": "none",
}
# None of the aggregate spreads is a statistical CI, so none is capped.
AGG_SPREAD_STYLE = {
    "uncertainty range": "range",
    "reported range across studies": "range",
    "none": "none",
}
DENOMINATOR_SHORT = {
    "% of global anthropogenic N2O": "% of global N2O",
    "% of a sector or cropland total": "% of sector total",
}

# Zhu et al. 2025, Nat. Rev. Earth Environ. 6, 574-592, Table 1 (Tg N/yr, 1980-2020)
ZHU_SOURCES = {
    "Cropland soils": (1.2, 2.1),
    "Livestock & grazing": (1.1, 1.7),
    "Industrial & energy": (1.0, 1.1),
    "Wastewater": (0.1, 0.3),
}
NO_TECH_LABEL = "No abatement technology in this review"
NO_TECH_RANGE = (1.7, 2.2)
NO_TECH_COMPONENTS = ("N deposition on land 0.5–0.8 · inland water/estuaries/"
                      "coastal 0.3–0.4 · post-deforestation 0.9 · aquaculture 0.01–0.12")

# Reference cost bands ($/tCO2e) — already in CO2e, no conversion applied.
SOCIAL_COST_BAND = ("Social cost of N2O", 167, 414)
CDR_BANDS = [
    ("DACCS, current", 400, 2500),
    ("DACCS, gigatonne scale", 100, 600),
    ("BECCS", 15, 400),
    ("Biochar (as CDR)", 70, 360),
    ("Enhanced weathering", 50, 300),
]

# Axis limits and layout constants
EFFICACY_XLIM = (-105, 65)       # values beyond the right edge are drawn as off-scale
COST_XLIM = (0.1, 30000)
SOURCE_XLIM = (0, 3.1)
TECH_ROW_PITCH = 1.0
HEADER_PITCH = 0.95
GROUP_GAP = 0.45
BLOCK_GAP = 1.3
AGG_ROW_PITCH = 1.3
AGG_HEADER_PITCH = 1.6
TECH_LABEL_WRAP = 34
AGG_LABEL_WRAP = 38

BASE_FONT = 11
plt.rcParams.update({
    "font.size": BASE_FONT,
    "axes.labelsize": BASE_FONT,
    "xtick.labelsize": BASE_FONT - 1,
    "ytick.labelsize": BASE_FONT,
    "legend.fontsize": BASE_FONT - 1,
    "pdf.fonttype": 42,  # keep text editable in the PDF
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Validation — every failure prints the offending row and raises
# ---------------------------------------------------------------------------
def fail(message, row):
    raise ValueError(f"{message}\nOffending row:\n{row.to_string()}")


def is_blank(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def validate_technology_rows(plotted):
    for _, row in plotted.iterrows():
        if row["sector"] not in SECTOR_TO_GROUP:
            fail(f"Unmapped sector {row['sector']!r}", row)
        if row["study_type"] not in STUDY_TYPE_TO_SHAPE:
            fail(f"Unmapped study_type {row['study_type']!r}", row)
        if row["spread_type"] not in TECH_SPREAD_STYLE:
            fail(f"Unexpected spread_type {row['spread_type']!r}", row)

        low, high, central = row["efficacy_low"], row["efficacy_high"], row["efficacy_central"]
        if not is_blank(low) and not is_blank(high) and low > high:
            fail("efficacy_low > efficacy_high", row)
        if is_blank(low) != is_blank(high):
            fail("Only one of efficacy_low / efficacy_high is present", row)
        has_bounds = not is_blank(low)
        style = TECH_SPREAD_STYLE[row["spread_type"]]
        if style == "none" and has_bounds:
            fail("spread_type is 'none' but low/high are present", row)
        if style != "none" and not has_bounds:
            fail(f"spread_type {row['spread_type']!r} but low/high are missing", row)
        if is_blank(central) and not has_bounds:
            fail("No efficacy_central and no low/high to take a midpoint from", row)
        if not is_blank(central) and has_bounds and not (low <= central <= high):
            fail("efficacy_central lies outside [efficacy_low, efficacy_high]", row)

        cost_low = row["cost_2026USD_per_tCO2e_low"]
        cost_high = row["cost_2026USD_per_tCO2e_high"]
        if is_blank(cost_low) != is_blank(cost_high):
            fail("Only one of the two cost columns is present", row)
        if not is_blank(cost_low):
            if cost_low < 0 or cost_high < 0:
                fail("Negative cost", row)
            if cost_low > cost_high:
                fail("cost low > cost high", row)
            if (cost_low == 0) != (cost_high == 0):
                fail("Cost range straddles zero — cannot be drawn on a log axis", row)


def validate_aggregate_rows(aggregate):
    for _, row in aggregate.iterrows():
        if row["study_type"] not in STUDY_TYPE_TO_SHAPE:
            fail(f"Unmapped study_type {row['study_type']!r}", row)
        if row["spread_type"] not in AGG_SPREAD_STYLE:
            fail(f"Unexpected aggregate spread_type {row['spread_type']!r}", row)
        if row["denominator"] not in DENOMINATOR_SHORT:
            fail(f"Unmapped denominator {row['denominator']!r}", row)
        low, high, central = row["low"], row["high"], row["central"]
        if is_blank(low) != is_blank(high):
            fail("Only one of low / high is present", row)
        if not is_blank(low) and low > high:
            fail("low > high", row)
        style = AGG_SPREAD_STYLE[row["spread_type"]]
        if style == "none" and not is_blank(low):
            fail("spread_type is 'none' but low/high are present", row)
        if style != "none" and is_blank(low):
            fail("Ranged spread_type but low/high are missing", row)
        if is_blank(central) and is_blank(low):
            fail("No central and no range", row)
        if not is_blank(central) and not is_blank(low) and not (low <= central <= high):
            fail("central lies outside [low, high]", row)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def counted_study(study):
    """'IPCC 2019 via Kanter et al. 2026' -> 'Kanter et al. 2026'."""
    return study.split(" via ")[-1].strip()


def load_data():
    figure_data = pd.read_csv(FIGURE_DATA_PATH)
    aggregate = pd.read_csv(AGGREGATE_PATH)

    bad_flag = figure_data[~figure_data["include_in_figure"].isin(["Y", "N"])]
    if len(bad_flag):
        fail("include_in_figure must be 'Y' or 'N'", bad_flag.iloc[0])

    excluded = figure_data[figure_data["include_in_figure"] == "N"].copy()
    plotted = figure_data[figure_data["include_in_figure"] == "Y"].copy()

    validate_technology_rows(plotted)
    validate_aggregate_rows(aggregate)

    plotted["colour_group"] = plotted["sector"].map(SECTOR_TO_GROUP)
    plotted["marker_shape"] = plotted["study_type"].map(STUDY_TYPE_TO_SHAPE)
    plotted["spread_style"] = plotted["spread_type"].map(TECH_SPREAD_STYLE)
    plotted["study_counted_as"] = plotted["study"].map(counted_study)
    # Marker position: the central value, or the span midpoint if central is empty.
    plotted["marker_x"] = plotted["efficacy_central"].fillna(
        (plotted["efficacy_low"] + plotted["efficacy_high"]) / 2)
    plotted["marker_at_midpoint"] = plotted["efficacy_central"].isna()

    aggregate["marker_shape"] = aggregate["study_type"].map(STUDY_TYPE_TO_SHAPE)
    aggregate["spread_style"] = aggregate["spread_type"].map(AGG_SPREAD_STYLE)
    aggregate["denominator_short"] = aggregate["denominator"].map(DENOMINATOR_SHORT)
    return plotted, aggregate, excluded


def build_layout(plotted, aggregate):
    """Assign a y position to every header, technology and aggregate row.

    y grows downward (axis is inverted), so the first group sits at the top.
    """
    technology_rows = []   # dicts: technology, group, y, label
    header_rows = []       # dicts: group, y
    group_spans = {}       # group -> (y_first_tech, y_last_tech)
    y = 0.0
    for group_index, group in enumerate(GROUP_ORDER):
        if group_index > 0:
            y += GROUP_GAP
        header_rows.append({"group": group, "y": y})
        y += HEADER_PITCH
        in_group = plotted[plotted["colour_group"] == group]
        medians = (in_group.groupby("technology")["marker_x"].median()
                   .sort_values(kind="mergesort"))  # most negative first = top
        first_y = y
        for technology, _median in medians.items():
            n_studies = in_group.loc[in_group["technology"] == technology,
                                     "study_counted_as"].nunique()
            label = textwrap.fill(f"{technology} ({n_studies})", TECH_LABEL_WRAP)
            technology_rows.append({"technology": technology, "group": group,
                                    "y": y, "label": label,
                                    "n_studies": n_studies})
            y += TECH_ROW_PITCH
        group_spans[group] = (first_y, y - TECH_ROW_PITCH)

    tech_block_end = y - TECH_ROW_PITCH
    divider_y = y - TECH_ROW_PITCH / 2 + BLOCK_GAP / 2
    y = divider_y + BLOCK_GAP / 2
    agg_header_y = y + (AGG_HEADER_PITCH - HEADER_PITCH) / 2
    y += AGG_HEADER_PITCH
    aggregate_y = []
    for _ in range(len(aggregate)):
        aggregate_y.append(y)
        y += AGG_ROW_PITCH
    bottom = y - AGG_ROW_PITCH + 1.75
    return {
        "technology_rows": pd.DataFrame(technology_rows),
        "header_rows": header_rows,
        "group_spans": group_spans,
        "tech_block_end": tech_block_end,
        "divider_y": divider_y,
        "agg_header_y": agg_header_y,
        "aggregate_y": aggregate_y,
        "ylim": (bottom, -0.7),
    }


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_marker(ax, x, y, shape, colour, size=8.0, zorder=4, clip_on=True):
    marker, filled = SHAPE_TO_MARKER[shape]
    if marker == "^":
        size += 1.0  # triangles read smaller than circles at equal size
    ax.plot(x, y, linestyle="none", marker=marker, markersize=size,
            markerfacecolor=colour if filled else "white",
            markeredgecolor="white" if filled else colour,
            markeredgewidth=0.8 if filled else 1.7,
            zorder=zorder, clip_on=clip_on)


def draw_spread(ax, low, high, y, style, colour):
    if style == "ci":
        ax.errorbar((low + high) / 2, y, xerr=[[(high - low) / 2], [(high - low) / 2]],
                    fmt="none", ecolor=colour, elinewidth=1.8, capsize=4.5,
                    capthick=1.8, zorder=3)
    elif style == "range":
        ax.hlines(y, low, high, colors=colour, linewidth=1.1, alpha=0.55, zorder=3)


def style_axis(ax):
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def add_divider(axes, divider_y):
    for ax in axes:
        ax.axhline(divider_y, color="black", linewidth=1.0, zorder=2, clip_on=False)


# ---------------------------------------------------------------------------
# Panel A — efficacy
# ---------------------------------------------------------------------------
def draw_panel_a(ax, plotted, aggregate, layout, record_rows):
    tech_rows = layout["technology_rows"].set_index("technology")

    # Zero line: the most important reference in the panel.
    ax.axvline(0, color="black", linewidth=2.4, zorder=2.5)

    # Guide: the deepest aggregate estimate, carried up through the technology block.
    deepest_aggregate = np.nanmin(np.r_[aggregate["central"].values, aggregate["low"].values])
    shallowest_aggregate = np.nanmax(np.r_[aggregate["central"].values, aggregate["high"].values])
    ax.vlines(deepest_aggregate, layout["ylim"][1], layout["divider_y"],
              colors=AGGREGATE_GREY, linestyles=(0, (4, 3)), linewidth=1.0, zorder=1.5)
    ax.text(deepest_aggregate, 1.004,
            f"← dashed: deepest aggregate estimate ({deepest_aggregate:.0f}%)",
            transform=blended_transform_factory(ax.transData, ax.transAxes),
            ha="left", va="bottom", fontsize=BASE_FONT - 2, color=AGGREGATE_GREY)

    off_scale = []
    for _, row in plotted.iterrows():
        y = tech_rows.loc[row["technology"], "y"]
        colour = GROUP_COLOURS[row["colour_group"]]
        if row["spread_style"] != "none":
            draw_spread(ax, row["efficacy_low"], row["efficacy_high"], y,
                        row["spread_style"], colour)
        x = row["marker_x"]
        is_off_scale = x > EFFICACY_XLIM[1]
        if is_off_scale:
            off_scale.append((y, x, row))
        else:
            draw_marker(ax, x, y, row["marker_shape"], colour)
        record_rows[row.name]["off_scale_panel_a"] = is_off_scale

    # Off-scale values: marker pinned at the right edge, value written next to it.
    for y in sorted({item[0] for item in off_scale}):
        items = [item for item in off_scale if item[0] == y]
        for _, _, row in items:
            draw_marker(ax, EFFICACY_XLIM[1], y, row["marker_shape"],
                        GROUP_COLOURS[row["colour_group"]], clip_on=False, zorder=6)
        values = ", ".join(f"+{item[1]:.0f}%" for item in sorted(items, key=lambda i: i[1]))
        ax.text(EFFICACY_XLIM[1] - 1, y + 0.3, f"off scale: {values} →",
                ha="right", va="top", fontsize=BASE_FONT - 2.5, color="black")

    # Aggregate block — grey, own labels, denominators annotated on each row.
    for i, (_, row) in enumerate(aggregate.iterrows()):
        y = layout["aggregate_y"][i]
        if row["spread_style"] != "none":
            ax.hlines(y, row["low"], row["high"], colors=AGGREGATE_GREY,
                      linewidth=1.4, alpha=0.75, zorder=3)
        if not is_blank(row["central"]):
            draw_marker(ax, row["central"], y, row["marker_shape"], AGGREGATE_GREY)
        ax.text(EFFICACY_XLIM[1] - 2, y, row["denominator_short"], ha="right",
                va="center", fontsize=BASE_FONT - 2, style="italic",
                color="black" if "global" in row["denominator_short"] else "#555555",
                fontweight="bold" if "global" in row["denominator_short"] else "normal")

    ax.text(EFFICACY_XLIM[0] + 1, layout["agg_header_y"],
            "Aggregate estimates —\n% of sector or global emissions\n"
            "(different denominator from above)",
            ha="left", va="center", fontsize=BASE_FONT - 0.5, fontweight="bold",
            color="black", linespacing=1.1, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    span_y = layout["aggregate_y"][-1] + 0.75
    ax.annotate("", xy=(deepest_aggregate, span_y),
                xytext=(shallowest_aggregate, span_y),
                arrowprops=dict(arrowstyle="|-|", color=AGGREGATE_GREY, linewidth=1.0,
                                mutation_scale=4))
    ax.text((deepest_aggregate + shallowest_aggregate) / 2, span_y + 0.22,
            f"all aggregate estimates: {abs(shallowest_aggregate):.0f}–"
            f"{abs(deepest_aggregate):.0f}% reduction",
            ha="center", va="top", fontsize=BASE_FONT - 2, color=AGGREGATE_GREY, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    ax.set_xlim(*EFFICACY_XLIM)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50])
    ax.set_xlabel("Change in N2O emissions (%)")
    style_axis(ax)

    # y tick labels: group headers (bold) + technologies + aggregate labels (grey italic)
    tick_y, tick_labels, tick_kind = [], [], []
    for header in layout["header_rows"]:
        tick_y.append(header["y"])
        tick_labels.append(header["group"].upper())
        tick_kind.append("header")
    for _, tech in layout["technology_rows"].iterrows():
        tick_y.append(tech["y"])
        tick_labels.append(tech["label"])
        tick_kind.append("tech")
    for i, (_, row) in enumerate(aggregate.iterrows()):
        tick_y.append(layout["aggregate_y"][i])
        tick_labels.append(textwrap.fill(f"{row['label']} — {row['study']}", AGG_LABEL_WRAP))
        tick_kind.append("aggregate")
    ax.set_yticks(tick_y)
    ax.set_yticklabels(tick_labels, linespacing=1.0)
    for tick_label, kind in zip(ax.get_yticklabels(), tick_kind):
        if kind == "header":
            tick_label.set_fontweight("bold")
        elif kind == "aggregate":
            tick_label.set_color("#444444")
            tick_label.set_fontstyle("italic")
            tick_label.set_fontsize(BASE_FONT - 1.5)
    ax.tick_params(axis="y", pad=12)

    # Colour strip at the left edge identifying each group.
    strip_transform = blended_transform_factory(ax.transAxes, ax.transData)
    for group, (first_y, last_y) in layout["group_spans"].items():
        top = first_y - HEADER_PITCH - 0.35
        ax.add_patch(Rectangle((-0.022, top), 0.012, last_y + 0.4 - top,
                               transform=strip_transform, facecolor=GROUP_COLOURS[group],
                               edgecolor="none", clip_on=False))
    agg_top = layout["agg_header_y"] - 0.6
    ax.add_patch(Rectangle((-0.022, agg_top), 0.012,
                           layout["aggregate_y"][-1] + 0.45 - agg_top,
                           transform=strip_transform, facecolor=AGGREGATE_GREY,
                           edgecolor="none", clip_on=False))


# ---------------------------------------------------------------------------
# Panel B — cost
# ---------------------------------------------------------------------------
def draw_panel_b(ax_floor, ax_cost, plotted, layout, record_rows):
    tech_rows = layout["technology_rows"].set_index("technology")
    tech_top = layout["header_rows"][0]["y"] + HEADER_PITCH / 2
    tech_bottom = layout["divider_y"]

    # Background references through the technology block:
    # CDR envelope (light grey) and social cost of N2O (hatched).
    cdr_min = min(band[1] for band in CDR_BANDS)
    cdr_max = max(band[2] for band in CDR_BANDS)
    ax_cost.add_patch(Rectangle((cdr_min, tech_top), cdr_max - cdr_min, tech_bottom - tech_top,
                                facecolor="#BDBDBD", alpha=0.22, edgecolor="none", zorder=0.5))
    ax_cost.add_patch(Rectangle((SOCIAL_COST_BAND[1], tech_top),
                                SOCIAL_COST_BAND[2] - SOCIAL_COST_BAND[1], tech_bottom - tech_top,
                                facecolor="none", hatch="////", edgecolor="#333333",
                                linewidth=0, alpha=0.45, zorder=0.6))

    # Floor strip: x = 0.5 "no cost data", x = 1.5 "$0".
    ax_floor.axvline(1.0, color="#BBBBBB", linewidth=0.8)
    missing_counts, zero_counts = {}, {}
    for _, row in plotted.iterrows():
        y = tech_rows.loc[row["technology"], "y"]
        colour = GROUP_COLOURS[row["colour_group"]]
        record = record_rows[row.name]
        cost_low = row["cost_2026USD_per_tCO2e_low"]
        cost_high = row["cost_2026USD_per_tCO2e_high"]
        if is_blank(cost_low):
            missing_counts[y] = missing_counts.get(y, 0) + 1
            record["cost_display"] = "no cost data (grey dash)"
            record["in_zero_cost_floor"] = False
        elif cost_low == 0:
            zero_counts.setdefault(y, []).append((row["marker_shape"], colour))
            record["cost_display"] = "$0 floor strip"
            record["in_zero_cost_floor"] = True
        else:
            record["in_zero_cost_floor"] = False
            if cost_low == cost_high:
                draw_marker(ax_cost, cost_low, y, row["marker_shape"], colour)
                record["cost_display"] = "single marker"
            else:
                ax_cost.hlines(y, cost_low, cost_high, colors=colour, linewidth=3.2,
                               alpha=0.55, zorder=3)
                for end in (cost_low, cost_high):
                    draw_marker(ax_cost, end, y, row["marker_shape"], colour, size=6.5)
                record["cost_display"] = "range bar"

    for y, count in missing_counts.items():
        ax_floor.plot(0.5, y, marker="_", markersize=11, markeredgewidth=2.2,
                      color=MISSING_COST_GREY, linestyle="none", zorder=3)
        if count > 1:
            ax_floor.text(0.5, y + 0.36, f"×{count}", ha="center", va="center",
                          fontsize=BASE_FONT - 3.5, color="#666666")
    for y, entries in zero_counts.items():
        for shape, colour in entries:
            draw_marker(ax_floor, 1.5, y, shape, colour)
        if len(entries) > 1:
            ax_floor.text(1.5, y + 0.38, f"×{len(entries)}", ha="center", va="center",
                          fontsize=BASE_FONT - 3.5, color="#444444")

    ax_floor.set_xlim(0, 2)
    ax_floor.set_xticks([0.5, 1.5])
    ax_floor.set_xticklabels(["no\ndata", "$0"], fontsize=BASE_FONT - 2)
    ax_floor.grid(alpha=0.15, axis="y")
    ax_floor.tick_params(axis="y", length=0, labelleft=False)
    ax_floor.spines["right"].set_visible(True)
    ax_floor.spines["right"].set_linestyle((0, (2, 2)))

    # Reference lanes in the region below the divider (no technology data there).
    lane_ys = layout["aggregate_y"]
    references = [SOCIAL_COST_BAND] + CDR_BANDS
    for (name, low, high), y in zip(references, lane_ys):
        is_social = name == SOCIAL_COST_BAND[0]
        ax_cost.add_patch(Rectangle(
            (low, y + 0.02), high - low, 0.4,
            facecolor="white" if is_social else "#BDBDBD",
            hatch="////" if is_social else None,
            edgecolor="#333333" if is_social else "#8A8A8A",
            linewidth=0.9, zorder=3))
        ax_cost.text(COST_XLIM[0] * 1.15, y - 0.06, f"{name}  {low:,}–{high:,}", ha="left",
                     va="bottom", fontsize=BASE_FONT - 2.5,
                     fontweight="bold" if is_social else "normal")
    ax_cost.text(COST_XLIM[0] * 1.15, layout["agg_header_y"],
                 "Reference costs (US$/tCO2e)\nhatched = damage avoided\ngrey = CDR price",
                 ha="left", va="center", fontsize=BASE_FONT - 2, fontweight="bold",
                 linespacing=1.1)

    n_rows = len(plotted)
    n_costed = int(plotted["cost_2026USD_per_tCO2e_low"].notna().sum())
    costed_by_tech = plotted.groupby("technology")["cost_2026USD_per_tCO2e_low"].apply(
        lambda s: s.notna().any())
    ax_cost.text(COST_XLIM[0] * 1.15, layout["header_rows"][0]["y"],
                 f"cost data: {n_costed} of {n_rows} estimates,\n"
                 f"{int(costed_by_tech.sum())} of {len(costed_by_tech)} technologies",
                 ha="left", va="center", fontsize=BASE_FONT - 2, style="italic",
                 linespacing=1.05)

    ax_cost.set_xscale("log")
    ax_cost.set_xlim(*COST_XLIM)
    ax_cost.set_xticks([1, 10, 100, 1000, 10000])
    ax_cost.set_xticklabels(["1", "10", "100", "1k", "10k"])
    ax_cost.set_xlabel("Abatement cost (2026 US$\nper tCO2e, log scale)")
    style_axis(ax_cost)
    ax_cost.tick_params(axis="y", labelleft=False)
    ax_cost.spines["left"].set_visible(False)


# ---------------------------------------------------------------------------
# Panel C — source size (two variants)
# ---------------------------------------------------------------------------
def group_centre(layout, group):
    first_y, last_y = layout["group_spans"][group]
    return (first_y + last_y) / 2


def no_tech_centre(layout):
    return (layout["aggregate_y"][0] + layout["aggregate_y"][-1]) / 2


def draw_range_bar(ax, y, low, high, colour, height, label_weight="normal"):
    ax.barh(y, low, height=height, color=colour, edgecolor="none", zorder=3)
    ax.barh(y, high - low, left=low, height=height, color=colour, alpha=0.35,
            edgecolor=colour, linewidth=0.8, zorder=3)
    ax.text(high + 0.05, y, f"{low}–{high}", ha="left", va="center",
            fontsize=BASE_FONT - 1.5, fontweight=label_weight)


def finish_panel_c(ax, layout):
    ax.text(0.03, group_centre(layout, "N2O use"), "N2O use: not resolved\nin this source",
            ha="left", va="center", fontsize=BASE_FONT - 2, style="italic", color="#444444")
    ax.text(0.03, layout["agg_header_y"],
            "Sources with no\nabatement technology\nin this review",
            ha="left", va="center", fontsize=BASE_FONT - 2, fontweight="bold",
            linespacing=1.1)
    ax.text(0.03, layout["aggregate_y"][-1] + 0.5,
            textwrap.fill(NO_TECH_COMPONENTS, 30), ha="left", va="center",
            fontsize=BASE_FONT - 3.5, color="#444444", linespacing=1.05)
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.spines["left"].set_visible(False)


def draw_panel_c_bars(ax, layout):
    bar_height = 1.4
    for group, (low, high) in ZHU_SOURCES.items():
        draw_range_bar(ax, group_centre(layout, group), low, high,
                       GROUP_COLOURS[group], bar_height)
    draw_range_bar(ax, no_tech_centre(layout) - 0.4, *NO_TECH_RANGE, NO_TECH_GREY,
                   bar_height * 1.4, label_weight="bold")
    ax.set_xlim(*SOURCE_XLIM)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("N2O source size\n(Tg N/yr, Zhu et al. 2025)")
    ax.text(SOURCE_XLIM[1], layout["header_rows"][0]["y"], "dark = low end\nlight = range",
            ha="right", va="center", fontsize=BASE_FONT - 2.5, color="#444444",
            linespacing=1.05)
    ax.grid(alpha=0.15, axis="x")
    finish_panel_c(ax, layout)


def draw_panel_c_pies(fig, ax, layout):
    """One pie per band: that band's wedge highlighted; the no-technology wedge
    always dark grey so it is never visually minimised. Wedges use range midpoints;
    the ranges themselves are printed beside each pie."""
    categories = list(ZHU_SOURCES.keys()) + [NO_TECH_LABEL]
    ranges = {**ZHU_SOURCES, NO_TECH_LABEL: NO_TECH_RANGE}
    midpoints = [np.mean(ranges[c]) for c in categories]

    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel("Share of N2O sources\n(Zhu et al. 2025; wedges\n= range midpoints)")
    ax.spines["bottom"].set_visible(False)
    finish_panel_c(ax, layout)

    fig.canvas.draw()  # fix the transforms before placing inset axes
    pie_diameter_data = 2.3
    placements = [(group, group_centre(layout, group)) for group in ZHU_SOURCES]
    placements.append((NO_TECH_LABEL, no_tech_centre(layout) - 0.4))
    to_axes = ax.transData + ax.transAxes.inverted()
    ax_bbox = ax.get_window_extent()
    for highlighted, y_centre in placements:
        (_, y_top_ax) = to_axes.transform((0, y_centre - pie_diameter_data / 2))
        (_, y_bottom_ax) = to_axes.transform((0, y_centre + pie_diameter_data / 2))
        height_ax = abs(y_top_ax - y_bottom_ax)
        width_ax = height_ax * ax_bbox.height / ax_bbox.width
        inset = ax.inset_axes([0.02, min(y_top_ax, y_bottom_ax), width_ax, height_ax])
        colours = []
        for category in categories:
            if category == highlighted:
                colours.append(NO_TECH_GREY if category == NO_TECH_LABEL
                               else GROUP_COLOURS[category])
            elif category == NO_TECH_LABEL:
                colours.append("#8C8C8C")
            else:
                colours.append("#E3E3E3")
        explode = [0.08 if c == highlighted else 0 for c in categories]
        inset.pie(midpoints, colors=colours, explode=explode, startangle=90,
                  counterclock=False,
                  wedgeprops=dict(edgecolor="white", linewidth=1.0))
        inset.set_aspect("equal")
        low, high = ranges[highlighted]
        ax.text(0.04 + width_ax, y_centre, f"{low}–{high}\nTg N/yr", ha="left",
                va="center", fontsize=BASE_FONT - 1.5, linespacing=1.05,
                fontweight="bold" if highlighted == NO_TECH_LABEL else "normal")


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------
def draw_legend(fig, rect):
    legend_ax = fig.add_axes(rect)
    legend_ax.axis("off")

    group_handles = [Patch(facecolor=GROUP_COLOURS[g], label=g) for g in GROUP_ORDER]
    group_handles.append(Patch(facecolor=AGGREGATE_GREY,
                               label="Aggregate estimate (Panel A)"))
    group_handles.append(Patch(facecolor=NO_TECH_GREY,
                               label="No abatement tech. (Panel C)"))

    def shape_handle(shape, label):
        marker, filled = SHAPE_TO_MARKER[shape]
        return Line2D([], [], linestyle="none", marker=marker, markersize=9,
                      markerfacecolor="#333333" if filled else "white",
                      markeredgecolor="white" if filled else "#333333",
                      markeredgewidth=0.8 if filled else 1.7, label=label)

    shape_handles = [
        shape_handle("filled circle", "Meta-analysis (measured)"),
        shape_handle("filled triangle", "Field / lab study (measured)"),
        shape_handle("open square", "Model, assessment, review\n(modelled / asserted)"),
    ]

    ci_handle = Line2D([], [], color="#333333", linewidth=1.8, marker="|",
                       markersize=10, markeredgewidth=1.8,
                       label="95% CI: statistical\nuncertainty of one estimate")
    range_handle = Line2D([], [], color="#333333", linewidth=1.1, alpha=0.55,
                          label="Range: spread across sites,\nregions or rates (not a CI)")
    missing_handle = Line2D([], [], color=MISSING_COST_GREY, marker="_", markersize=11,
                            markeredgewidth=2.2, linestyle="none",
                            label="Estimate with no cost data")
    spread_handles = [ci_handle, range_handle, missing_handle]

    reference_handles = [
        Patch(facecolor="white", hatch="////", edgecolor="#333333",
              label="Social cost of N2O\n(damage avoided)"),
        Patch(facecolor="#BDBDBD", edgecolor="#8A8A8A",
              label="CDR price ranges\n(other ways to buy a tonne)"),
        Patch(facecolor="#BDBDBD", alpha=0.22, edgecolor="none",
              label="CDR envelope, 15–2,500"),
    ]

    columns = [
        (group_handles, "Colour"),
        (shape_handles, "Marker (study type)"),
        (spread_handles, "Lines"),
        (reference_handles, "Cost references (Panel B)"),
    ]
    x_positions = [0.0, 0.24, 0.49, 0.75]
    for (handles, title), x in zip(columns, x_positions):
        legend = legend_ax.legend(handles=handles, title=title, loc="upper left",
                                  bbox_to_anchor=(x, 1.0), frameon=False,
                                  alignment="left", handlelength=1.8,
                                  title_fontproperties={"weight": "bold",
                                                        "size": BASE_FONT - 0.5},
                                  borderaxespad=0, labelspacing=0.45)
        legend_ax.add_artist(legend)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------
def build_figure(plotted, aggregate, layout, panel_c_variant, record_rows):
    fig = plt.figure(figsize=(12, 17))
    outer = GridSpec(1, 3, figure=fig, width_ratios=[5, 3, 2], wspace=0.06,
                     left=0.255, right=0.985, top=0.965, bottom=0.15)
    panel_b_split = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1],
                                            width_ratios=[0.6, 2.4], wspace=0.03)
    ax_a = fig.add_subplot(outer[0])
    ax_floor = fig.add_subplot(panel_b_split[0], sharey=ax_a)
    ax_b = fig.add_subplot(panel_b_split[1], sharey=ax_a)
    ax_c = fig.add_subplot(outer[2], sharey=ax_a)

    ax_a.set_ylim(*layout["ylim"])  # inverted: top group first

    draw_panel_a(ax_a, plotted, aggregate, layout, record_rows)
    draw_panel_b(ax_floor, ax_b, plotted, layout, record_rows)
    add_divider([ax_a, ax_floor, ax_b, ax_c], layout["divider_y"])
    if panel_c_variant == "bars":
        draw_panel_c_bars(ax_c, layout)
    else:
        draw_panel_c_pies(fig, ax_c, layout)

    # Re-apply shared y ticks (panel helpers may touch tick params).
    for ax in (ax_floor, ax_b, ax_c):
        ax.tick_params(axis="y", labelleft=False)

    for ax, letter in ((ax_a, "A"), (ax_floor, "B"), (ax_c, "C")):
        ax.text(0.0, 1.005, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=BASE_FONT + 3, fontweight="bold")

    draw_legend(fig, [0.03, 0.005, 0.95, 0.105])
    return fig


def build_values_table(plotted, aggregate, excluded, layout, record_rows):
    tech_y = layout["technology_rows"].set_index("technology")["y"]
    records = []
    for index, row in plotted.iterrows():
        extra = record_rows[index]
        records.append({
            "block": "technology",
            "y_position": tech_y[row["technology"]],
            "technology_or_label": row["technology"],
            "colour_group": row["colour_group"],
            "study": row["study"],
            "study_counted_as": row["study_counted_as"],
            "study_type": row["study_type"],
            "marker_shape": row["marker_shape"],
            "efficacy_central": row["efficacy_central"],
            "efficacy_low": row["efficacy_low"],
            "efficacy_high": row["efficacy_high"],
            "marker_x_panel_a": row["marker_x"],
            "marker_at_midpoint": row["marker_at_midpoint"],
            "off_scale_panel_a": extra["off_scale_panel_a"],
            "spread_type": row["spread_type"],
            "spread_drawn_as": row["spread_style"],
            "cost_low": row["cost_2026USD_per_tCO2e_low"],
            "cost_high": row["cost_2026USD_per_tCO2e_high"],
            "cost_display": extra["cost_display"],
            "in_zero_cost_floor": extra["in_zero_cost_floor"],
            "denominator": "% change on treated field/plant",
            "plotted": True,
        })
    for i, (_, row) in enumerate(aggregate.iterrows()):
        records.append({
            "block": "aggregate",
            "y_position": layout["aggregate_y"][i],
            "technology_or_label": row["label"],
            "colour_group": "Aggregate (grey)",
            "study": row["study"],
            "study_counted_as": counted_study(row["study"]),
            "study_type": row["study_type"],
            "marker_shape": row["marker_shape"] if not is_blank(row["central"])
            else "none (span only, no central value)",
            "efficacy_central": row["central"],
            "efficacy_low": row["low"],
            "efficacy_high": row["high"],
            "marker_x_panel_a": row["central"],
            "marker_at_midpoint": False,
            "off_scale_panel_a": False,
            "spread_type": row["spread_type"],
            "spread_drawn_as": row["spread_style"],
            "cost_low": np.nan,
            "cost_high": np.nan,
            "cost_display": "not applicable",
            "in_zero_cost_floor": False,
            "denominator": row["denominator"],
            "plotted": True,
        })
    for _, row in excluded.iterrows():
        records.append({
            "block": "excluded (include_in_figure = N)",
            "y_position": np.nan,
            "technology_or_label": row["technology"],
            "colour_group": SECTOR_TO_GROUP.get(row["sector"], f"unmapped ({row['sector']})"),
            "study": row["study"],
            "study_counted_as": counted_study(row["study"]),
            "study_type": row["study_type"],
            "marker_shape": "not plotted",
            "efficacy_central": row["efficacy_central"],
            "efficacy_low": row["efficacy_low"],
            "efficacy_high": row["efficacy_high"],
            "marker_x_panel_a": np.nan,
            "marker_at_midpoint": False,
            "off_scale_panel_a": False,
            "spread_type": row["spread_type"],
            "spread_drawn_as": "not plotted",
            "cost_low": row["cost_2026USD_per_tCO2e_low"],
            "cost_high": row["cost_2026USD_per_tCO2e_high"],
            "cost_display": "not plotted",
            "in_zero_cost_floor": False,
            "denominator": "% change on treated field/plant",
            "plotted": False,
        })
    table = pd.DataFrame(records)
    table["_block_order"] = table["block"].map(
        {"technology": 0, "aggregate": 1}).fillna(2)
    return (table.sort_values(["_block_order", "y_position"], kind="mergesort")
            .drop(columns="_block_order"))


def print_summary(plotted, aggregate, excluded, values_table):
    print(f"Plotted technology rows: {len(plotted)} | aggregate rows: {len(aggregate)} | "
          f"excluded (N): {len(excluded)}")
    summary = plotted.groupby("colour_group").agg(rows=("technology", "size"),
                                                  technologies=("technology", "nunique"))
    print(summary.reindex(GROUP_ORDER).to_string())
    costed = plotted.groupby("technology")["cost_2026USD_per_tCO2e_low"].apply(
        lambda s: s.notna().any())
    print(f"Technologies with no cost data: {int((~costed).sum())} of {len(costed)}")
    floor = values_table[values_table["in_zero_cost_floor"]]
    print("Zero-cost floor strip:")
    for _, row in floor.iterrows():
        print(f"  - {row['technology_or_label']} | {row['study']}")
    off = values_table[values_table["off_scale_panel_a"]]
    for _, row in off.iterrows():
        print(f"Off-scale in Panel A: {row['technology_or_label']} "
              f"({row['study']}) = {row['marker_x_panel_a']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=SCRIPT_DIR,
                        help="Folder for figures and the values CSV (default: script folder)")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    plotted, aggregate, excluded = load_data()
    layout = build_layout(plotted, aggregate)

    values_table = None
    for variant in ("bars", "pies"):
        record_rows = {index: {} for index in plotted.index}
        fig = build_figure(plotted, aggregate, layout, variant, record_rows)
        for extension in ("pdf", "png"):
            out_path = args.outdir / f"review_figure_{variant}.{extension}"
            fig.savefig(out_path, dpi=200)
            print(f"Wrote {out_path}")
        plt.close(fig)
        if values_table is None:
            values_table = build_values_table(plotted, aggregate, excluded,
                                              layout, record_rows)

    values_path = args.outdir / "review_figure_values.csv"
    values_table.to_csv(values_path, index=False)
    print(f"Wrote {values_path}")
    print_summary(plotted, aggregate, excluded, values_table)


if __name__ == "__main__":
    main()
