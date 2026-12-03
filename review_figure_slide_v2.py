#!/usr/bin/env python3
"""
review_figure_slide_v2.py — v2 of the slide figure (review_figure_slide.py is v1,
left unchanged). v2: source-size inset moved to the TOP of the right-hand column with
fat bars, "Mt (share)" labels and blank icon slots instead of sector names; legend
moved below it.

Derived from review_figure.py (the paper figure, left unchanged). This version
carries one idea for a ~30-second slide: abatement that demonstrably works is
cheap and confined to a few industrial point sources; agricultural-scale
abatement is contested and mostly unpriced.

Panel A: efficacy (% change in N2O on the treated field/plant) for 21
         technologies, plus a short grey block of sector/global estimates.
Panel B: abatement cost (2026 US$/tCO2e, log) with a $0 floor strip and two
         reference bands. Rows without cost data are simply not drawn.

Inputs (read-only, resolved next to this script):
    figure_data.csv, aggregate_block.csv
Outputs (in --outdir, default = this script's folder):
    review_figure_slide_v2.{pdf,png}, review_figure_slide_v2_values.csv

Run:  python review_figure_slide_v2.py [--outdir DIR]

Suggested caption notes: the CDR band spans DACCS, BECCS, biochar and enhanced
weathering (State of Carbon Dioxide Removal, 3rd edn, 2026). The social cost of
N2O is US EPA 2023, restated to 2026 USD at AR6 GWP 273.
"""

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ---------------------------------------------------------------------------
# ⚠ PLACEHOLDER — Lauren will supply the IPCC scenario number.
# Leave IPCC_PROJECTION = None until then: the row is skipped with a warning.
# ---------------------------------------------------------------------------
# Values below = Figure 1 Panel A, C4 (n=158 scenarios), t = 2099.5 vs 2025.5, from
# postrun/tierB/n2o.npz (ar6 arm). Each scenario's 2099.5 N2O as % of the C4 median
# 2025.5 level, minus 100: median -39.23, 5th pct -62.62, 95th pct -1.40 (the
# Figure 1 whisker). Reproduce with slide_panel_n2o_pathways.load_data(["C4"]).
IPCC_PROJECTION = -39.2  # % change in N2O, 2025 -> 2100 (median across C4 scenarios)
IPCC_LOW = -62.6         # 5th percentile across C4 scenarios
IPCC_HIGH = -1.4         # 95th percentile across C4 scenarios
IPCC_LABEL = "IPCC C4 (<2°C) Projected Reductions"

# ---------------------------------------------------------------------------
# Source-size inset (legend column, under the legend): five separate bars from a
# common zero, each with a min-max whisker.
# Source: UNEP & FAO (2024), Global Nitrous Oxide Assessment, Table 2.1, 2020
# column (Mt N2O/yr). Hardcoded from the published table -- NOT in figure_data.csv.
# Ranges for groups spanning several table rows are summed component min/max.
# N2O use is not separately resolved in the source, so it has no bar.
# Do NOT reconcile the 11.7 total with the table's 10.6 (which includes the
# net-negative perturbed fluxes) and do not add a negative category.
# ---------------------------------------------------------------------------
SOURCE_SIZE_MT = {                 # TOP to BOTTOM (matches the row order): (mean, min, max)
    "Industrial & energy": (1.8, 1.4, 2.2),
    "Wastewater": (0.5, 0.5, 0.5),           # no range in the source -> no whisker
    "Cropland soils": (3.3, 2.7, 4.1),
    "Livestock & grazing": (2.7, 1.7, 3.5),
    "No abatement technology in this review": (3.4, 2.1, 4.5),
}
NO_TECH_SEGMENT = "No abatement technology in this review"
NO_TECH_GREY = "#9A9A9A"
NO_TECH_TEXT = "#444444"
INSET_HEADING = "N$_2$O Sources"           # bold, panel-title size
INSET_HEADING_UNITS = " (Mt N$_2$O/yr)"     # same size, not bold
# Names as printed left of each bar. The grey one is the only label with no
# counterpart in the main figure; on two lines it is 2.0 in wide and leaves no
# room for the bars, so it wraps onto three.
# The two "&" names also wrap: on one line they push the column to ~3.3 in, which
# squeezes the main panels until their titles collide.
# v2: the four sector bars carry no names -- each gets a blank, fixed-size icon slot
# (factory / wastewater / crop / cow icons are added by hand afterwards). The grey bar
# keeps its words, on two lines above the bar: no icon can say this.
INSET_NO_TECH_LABEL = "No abatement technology\nin this review"
INSET_FOOTNOTES = [
    "UNEP & FAO (2024), Global Nitrous Oxide Assessment, Table 2.1, 2020 column. "
    "Bars are means, whiskers min-max.",
    "Ranges for groups spanning several table rows are summed component min/max, so they "
    "overstate the combined spread.",
    "Excludes perturbed fluxes from climate, CO2 and land-cover change (net -1.0 Mt N2O/yr); "
    "total shown is 11.7, not the table's 10.6.",
    "No abatement technology = aquaculture 0.2 + indirect 2.0 + biomass burning 1.2.",
]
# Footnotes are kept OFF the slide (user decision, 2026-12-01: "definitely do not
# plot the footnotes") -- they live here and in the companion CSV. Set True to draw
# them under the inset at the figure's minimum text size (fails loudly if no room).
SHOW_INSET_FOOTNOTES = False
INSET_COLUMN_IN = 2.86       # right-hand column width (same as v1, so panels are unchanged)
INSET_ICON_SLOT_IN = 0.40    # square blank slot left of each sector bar, for an icon
INSET_SLOT_GAP_IN = 0.10     # slot -> bar
INSET_VALUE_GAP_IN = 0.06    # whisker/bar end -> "Mt (share)" label
INSET_BAR_H_IN = 0.34        # fat bars
INSET_ROW_GAP_IN = 0.14      # clear space between rows
INSET_MIN_SCALE_IN = 1.0     # fail rather than draw bars shorter than this (longest whisker)

SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE_DATA_PATH = SCRIPT_DIR / "figure_data.csv"
AGGREGATE_PATH = SCRIPT_DIR / "aggregate_block.csv"

# ---------------------------------------------------------------------------
# Mappings. Anything not listed here raises — no defaults.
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
# Marker colours: Okabe-Ito, same as the paper figure.
GROUP_COLOURS = {
    "Industrial & energy": "#CC79A7",   # pink (swapped with wastewater for the slide)
    "Wastewater": "#0072B2",            # blue
    "Cropland soils": "#E69F00",
    "Livestock & grazing": "#009E73",
    "N2O use": "#D55E00",
}
AGGREGATE_GREY = "#6E6E6E"
IPCC_COLOUR = "#444444"   # dark grey, same as the other bottom-block labels
MIN_TEXT_CONTRAST = 4.5  # WCAG AA for normal-size text on white

# The 21 technologies on the slide, by group (display order within a group is
# still set by median efficacy, as in the paper figure).
SLIDE_TECHNOLOGIES = {
    "Industrial & energy": [
        "Adipic acid catalytic/thermal decomposition",
        "Nitric acid catalytic abatement",
        "Combustion catalytic reduction",
    ],
    "Wastewater": [
        "WWTP aeration / process control",
        "Partial nitritation-anammox (PN/A)",
    ],
    "Cropland soils": [
        "Nitrification inhibitors (cropland)",
        "Urease inhibitors",
        "Dual inhibitors",
        "Enhanced-efficiency fertilizers (family-level)",
        "Fertilizer rate reduction",
        "Split application / timing",
        "Fertilizer placement / deep banding",
        "Precision agriculture (BUNDLE)",
        "Drip irrigation",
        "Biochar amendment",
        "Organic amendments",
        "Conservation tillage",
        "Legume rotation",
    ],
    "Livestock & grazing": [
        "Nitrification inhibitors (grazing / urine patches)",
        "Manure storage and handling",
    ],
    "N2O use": [
        "Medical N2O reduction / substitution",
    ],
}
DROPPED_TECHNOLOGIES = [
    "Alternate wetting and drying (rice)",
    "Cover crops",
    "Controlled / slow-release fertilizer",
    "Histosol abandonment / rewetting",
]
def sub2(text):
    """Display form with a real subscript: 'N2O' -> 'N$_2$O' (mathtext)."""
    return text.replace("N2O", "N$_2$O")


# Display-only label rewrites (CSV values are not changed).
DISPLAY_LABELS = {
    "Adipic acid catalytic/thermal decomposition": "Adipic acid catalytic decomposition",
    "Medical N2O reduction / substitution": sub2("Medical N2O reduction / substitution"),
    "Enhanced-efficiency fertilizers (family-level)": "Enhanced-efficiency fertilizers",
    "Nitrification inhibitors (grazing / urine patches)": "Nitrification inhibitors (grazing)",
    "Precision agriculture (BUNDLE)": "Precision agriculture",
}

# Two marker shapes: measured (filled circle) vs modelled / asserted (open square).
STUDY_TYPE_TO_SHAPE = {
    "meta-analysis": "filled circle",
    "second-order meta-analysis": "filled circle",
    "field study (single site)": "filled circle",
    "lab/reactor study": "filled circle",
    "lab study + techno-economic analysis": "filled circle",
    "integrated model": "open square",
    "sector assessment": "open square",
    "commentary": "open square",
    "policy and techno-economic analysis": "open square",
    "narrative review": "open square",
}
SHAPE_TO_MARKER = {
    "filled circle": ("o", True),
    "open square": ("s", False),
}
# Every spread is drawn the same way on the slide; these lists only validate.
KNOWN_TECH_SPREAD_TYPES = {"95% CI", "reported range", "typical range", "none"}
KNOWN_AGG_SPREAD_TYPES = {"uncertainty range", "reported range across studies", "none"}
DENOMINATOR_SHORT = {
    "% of global anthropogenic N2O": "% of global N2O",
    "% of a sector or cropland total": "% of sector total",
}

# Bottom block: (label in aggregate_block.csv, study, slide label, expected values)
AGGREGATE_SELECTION = [
    {"csv_label": "Maximum feasible reduction all measures",
     "study": "Winiwarter et al. 2018",
     "slide_label": "Max. Technical Reduction Potential",   # Winiwarter et al. 2018
     "expected": {"central": -26.0, "low": -35.1, "high": -16.8,
                  "denominator": "% of global anthropogenic N2O"}},
    {"csv_label": "Mitigation potential across all assessments",
     "study": "Cui et al. 2024",
     "slide_label": "Max. Cropland Reduction Potential",    # Cui et al. 2024
     "expected": {"central": np.nan, "low": -60.0, "high": -22.0,
                  "denominator": "% of a sector or cropland total"}},
]

# Reference bands ($/tCO2e) — already in CO2e, no conversion applied.
SOCIAL_COST_BAND = ("Social cost of N2O", 167, 414)
CDR_BAND = ("CDR, all methods", 15, 2500)

# Axis limits and layout. Central values span −100…+29.1, but three Grados
# 95% CIs reach +37, +42.3 and +51.1, so the axis runs to +55 (nothing clipped).
EFFICACY_XLIM = (-105, 55)
COST_XLIM = (0.15, 30000)
FIG_SIZE = (13.3, 7.5)
DPI = 200
TECH_ROW_PITCH = 1.0
STRIP_X, STRIP_W = 0.030, 0.018   # group colour strips: left offset / width (axes fraction)
HEADER_PITCH = TECH_ROW_PITCH   # heading -> first row = row -> row
GROUP_GAP = 0.75          # v2: more air between sector groups
BLOCK_GAP = 1.0
AGG_ROW_PITCH = 1.0

LABEL_FONT = 12   # axis and technology labels
SMALL_FONT = 11   # floor for everything else
MIN_FONT = 11
TECH_LABEL_FONT = 11   # technology + bottom-block row labels (smaller, so headings stand out)
HEADER_FONT = 13       # sector group headings + "Sector/Global Estimates"
AGG_HEADING = "Sector/Global Estimates"
TITLE_FONT = 14
PANEL_A_TITLE = "Reduction Potential by Technology"
PANEL_B_TITLE = "Cost of Technology"


plt.rcParams.update({
    "font.family": "DejaVu Sans",   # matches the other slide figures
    "font.size": LABEL_FONT,
    "axes.labelsize": LABEL_FONT,
    "xtick.labelsize": LABEL_FONT,
    "ytick.labelsize": LABEL_FONT,
    "legend.fontsize": SMALL_FONT,
    "pdf.fonttype": 42,
    "mathtext.default": "regular",      # N$_2$O subscripts follow the text's font + weight
    "mathtext.fontset": "dejavusans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Validation — every failure prints the offending row and raises
# ---------------------------------------------------------------------------
def fail(message, row=None):
    if row is not None:
        message = f"{message}\nOffending row:\n{row.to_string()}"
    raise ValueError(message)


def is_blank(value):
    return value is None or (isinstance(value, float) and np.isnan(value))


def validate_technology_rows(plotted):
    for _, row in plotted.iterrows():
        if row["sector"] not in SECTOR_TO_GROUP:
            fail(f"Unmapped sector {row['sector']!r}", row)
        if row["study_type"] not in STUDY_TYPE_TO_SHAPE:
            fail(f"Unmapped study_type {row['study_type']!r}", row)
        if row["spread_type"] not in KNOWN_TECH_SPREAD_TYPES:
            fail(f"Unexpected spread_type {row['spread_type']!r}", row)

        low, high, central = row["efficacy_low"], row["efficacy_high"], row["efficacy_central"]
        if is_blank(low) != is_blank(high):
            fail("Only one of efficacy_low / efficacy_high is present", row)
        has_bounds = not is_blank(low)
        if has_bounds and low > high:
            fail("efficacy_low > efficacy_high", row)
        if (row["spread_type"] == "none") == has_bounds:
            fail("spread_type and presence of low/high disagree", row)
        if is_blank(central) and not has_bounds:
            fail("No efficacy_central and no low/high to take a midpoint from", row)
        if not is_blank(central) and has_bounds and not (low <= central <= high):
            fail("efficacy_central lies outside [efficacy_low, efficacy_high]", row)

        # Nothing may fall outside the efficacy axis — no off-scale handling here.
        for value in (central, low, high):
            if not is_blank(value) and not (EFFICACY_XLIM[0] <= value <= EFFICACY_XLIM[1]):
                fail(f"Efficacy value {value} lies outside the axis {EFFICACY_XLIM}", row)

        cost_low = row["cost_2026USD_per_tCO2e_low"]
        cost_high = row["cost_2026USD_per_tCO2e_high"]
        if is_blank(cost_low) != is_blank(cost_high):
            fail("Only one of the two cost columns is present", row)
        if not is_blank(cost_low):
            if cost_low < 0 or cost_low > cost_high:
                fail("Negative cost or cost low > cost high", row)
            if (cost_low == 0) != (cost_high == 0):
                fail("Cost range straddles zero — cannot be drawn on a log axis", row)
            if cost_low > 0 and not (COST_XLIM[0] <= cost_low and cost_high <= COST_XLIM[1]):
                fail(f"Cost lies outside the axis {COST_XLIM}", row)


def select_technologies(plotted):
    """Keep exactly the 21 slide technologies; fail loudly on any surprise."""
    kept_names = [t for group in SLIDE_TECHNOLOGIES.values() for t in group]
    present = set(plotted["technology"])

    missing = [t for t in kept_names if t not in present]
    if missing:
        fail(f"Slide technologies missing from figure_data.csv: {missing}")
    unexpected = present - set(kept_names) - set(DROPPED_TECHNOLOGIES)
    if unexpected:
        fail(f"Technologies in figure_data.csv that are neither kept nor dropped: "
             f"{sorted(unexpected)}")

    dropped = plotted[plotted["technology"].isin(DROPPED_TECHNOLOGIES)].copy()
    kept = plotted[plotted["technology"].isin(kept_names)].copy()
    still_present = set(kept["technology"]) & set(DROPPED_TECHNOLOGIES)
    if still_present:
        fail(f"Dropped technologies still present after filtering: {sorted(still_present)}")

    # The brief's grouping must agree with the sector -> group mapping.
    for group, names in SLIDE_TECHNOLOGIES.items():
        for name in names:
            groups = set(kept.loc[kept["technology"] == name, "sector"].map(SECTOR_TO_GROUP))
            if groups != {group}:
                fail(f"{name!r} is listed under {group!r} but its sector maps to {groups}")
    return kept, dropped


def select_aggregate_rows(aggregate):
    selected = []
    for spec in AGGREGATE_SELECTION:
        match = aggregate[(aggregate["label"] == spec["csv_label"])
                          & (aggregate["study"] == spec["study"])]
        if len(match) != 1:
            fail(f"Expected exactly one aggregate row {spec['csv_label']!r} / "
                 f"{spec['study']!r}, found {len(match)}")
        row = match.iloc[0]
        if row["spread_type"] not in KNOWN_AGG_SPREAD_TYPES:
            fail(f"Unexpected aggregate spread_type {row['spread_type']!r}", row)
        if row["study_type"] not in STUDY_TYPE_TO_SHAPE:
            fail(f"Unmapped study_type {row['study_type']!r}", row)
        if row["denominator"] not in DENOMINATOR_SHORT:
            fail(f"Unmapped denominator {row['denominator']!r}", row)
        for key, expected in spec["expected"].items():
            actual = row[key]
            same = (is_blank(actual) and is_blank(expected)) or actual == expected
            if not same:
                fail(f"Aggregate value {key} = {actual!r}, brief expects {expected!r}", row)
        if not is_blank(row["central"]) and not (row["low"] <= row["central"] <= row["high"]):
            fail("central lies outside [low, high]", row)
        selected.append({
            "slide_label": spec["slide_label"],
            "study": row["study"],
            "study_type": row["study_type"],
            "marker_shape": (STUDY_TYPE_TO_SHAPE[row["study_type"]]
                             if not is_blank(row["central"]) else "none (span only)"),
            "central": row["central"],
            "low": row["low"],
            "high": row["high"],
            "spread_type": row["spread_type"],
            "denominator": row["denominator"],
            "note": DENOMINATOR_SHORT[row["denominator"]],
            "is_ipcc": False,
        })

    if IPCC_PROJECTION is None:
        warnings.warn("IPCC_PROJECTION is None — bottom-block row 3 (IPCC scenario "
                      "assumption) was SKIPPED. Set IPCC_PROJECTION at "
                      "the top of review_figure_slide_v2.py.", stacklevel=2)
        print("WARNING: IPCC row skipped (IPCC_PROJECTION is None).")
    else:
        if not (EFFICACY_XLIM[0] <= IPCC_LOW <= IPCC_PROJECTION <= IPCC_HIGH <= EFFICACY_XLIM[1]):
            fail(f"IPCC values must satisfy axis-min <= low <= central <= high <= axis-max; got "
                 f"{IPCC_LOW}, {IPCC_PROJECTION}, {IPCC_HIGH} on axis {EFFICACY_XLIM}")
        selected.append({
            "slide_label": IPCC_LABEL,
            "study": "AR6 C4 scenarios, Figure 1 data (postrun/tierB/n2o.npz, ar6 arm)",
            "study_type": "scenario assumption",
            "marker_shape": "filled diamond (scenario assumption)",
            "central": float(IPCC_PROJECTION),
            "low": float(IPCC_LOW),
            "high": float(IPCC_HIGH),
            "spread_type": "5-95% across C4 scenarios",
            "denominator": "scenario assumption, not an estimated potential",
            "note": "scenario assumption",
            "is_ipcc": True,
        })
    return pd.DataFrame(selected)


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
    in_paper = figure_data[figure_data["include_in_figure"] == "Y"].copy()

    validate_technology_rows_for_mapping_only(in_paper)
    kept, dropped = select_technologies(in_paper)
    validate_technology_rows(kept)

    kept["colour_group"] = kept["sector"].map(SECTOR_TO_GROUP)
    kept["marker_shape"] = kept["study_type"].map(STUDY_TYPE_TO_SHAPE)
    kept["study_counted_as"] = kept["study"].map(counted_study)
    kept["marker_x"] = kept["efficacy_central"].fillna(
        (kept["efficacy_low"] + kept["efficacy_high"]) / 2)
    kept["marker_at_midpoint"] = kept["efficacy_central"].isna()

    dropped["colour_group"] = dropped["sector"].map(SECTOR_TO_GROUP)
    dropped["study_counted_as"] = dropped["study"].map(counted_study)

    bottom_rows = select_aggregate_rows(aggregate)
    return kept, dropped, bottom_rows


def validate_technology_rows_for_mapping_only(rows):
    """Sector / study_type checks on every paper row, before the slide filter."""
    for _, row in rows.iterrows():
        if row["sector"] not in SECTOR_TO_GROUP:
            fail(f"Unmapped sector {row['sector']!r}", row)
        if row["study_type"] not in STUDY_TYPE_TO_SHAPE:
            fail(f"Unmapped study_type {row['study_type']!r}", row)


def text_colour_for(hex_colour):
    """Darken a colour (text only) until it reaches MIN_TEXT_CONTRAST on white."""
    def luminance(rgb):
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    rgb = np.array(matplotlib.colors.to_rgb(hex_colour))
    factor = 1.0
    while True:
        candidate = rgb * factor
        contrast = 1.05 / (luminance(candidate) + 0.05)
        if contrast >= MIN_TEXT_CONTRAST:
            return matplotlib.colors.to_hex(candidate), contrast, factor < 1.0
        factor -= 0.01


def build_layout(kept, bottom_rows):
    """Assign y positions (y grows downward; the axis is inverted)."""
    technology_rows, header_rows, group_spans = [], [], {}
    y = 0.0
    for group_index, group in enumerate(GROUP_ORDER):
        if group_index > 0:
            y += GROUP_GAP
        header_rows.append({"group": group, "y": y})
        y += HEADER_PITCH
        in_group = kept[kept["colour_group"] == group]
        medians = (in_group.groupby("technology")["marker_x"].median()
                   .sort_values(kind="mergesort"))
        first_y = y
        for technology in medians.index:
            n_studies = in_group.loc[in_group["technology"] == technology,
                                     "study_counted_as"].nunique()
            display = DISPLAY_LABELS.get(technology, technology)
            technology_rows.append({"technology": technology, "group": group, "y": y,
                                    "label": display,
                                    "n_studies": n_studies})
            y += TECH_ROW_PITCH
        group_spans[group] = (first_y, y - TECH_ROW_PITCH)

    divider_y = y - TECH_ROW_PITCH / 2 + BLOCK_GAP / 2
    y = divider_y + BLOCK_GAP / 2
    agg_header_y = y
    y += HEADER_PITCH
    bottom_y = []
    for _ in range(len(bottom_rows)):
        bottom_y.append(y)
        y += AGG_ROW_PITCH
    return {
        "technology_rows": pd.DataFrame(technology_rows),
        "header_rows": header_rows,
        "group_spans": group_spans,
        "divider_y": divider_y,
        "agg_header_y": agg_header_y,
        "bottom_y": bottom_y,
        "ylim": (y - AGG_ROW_PITCH + 0.6, -0.6),
    }


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_marker(ax, x, y, shape, colour, size=8.5, zorder=4):
    marker, filled = SHAPE_TO_MARKER[shape]
    ax.plot(x, y, linestyle="none", marker=marker, markersize=size,
            markerfacecolor=colour if filled else "white",
            markeredgecolor="white" if filled else colour,
            markeredgewidth=0.8 if filled else 1.8, zorder=zorder)


def draw_spread(ax, low, high, y, colour, alpha=0.7):
    ax.hlines(y, low, high, colors=colour, linewidth=1.6, alpha=alpha, zorder=3)


def style_axis(ax):
    ax.grid(False)          # no gridlines on the slide
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def measure_text_width_inches(fig, texts, fontsize, weight="normal"):
    renderer = fig.canvas.get_renderer()
    widest = 0.0
    for text in texts:
        artist = fig.text(0, 0, text, fontsize=fontsize, fontweight=weight)
        widest = max(widest, artist.get_window_extent(renderer).width / fig.dpi)
        artist.remove()
    return widest


# ---------------------------------------------------------------------------
# Panel A — efficacy
# ---------------------------------------------------------------------------
def draw_panel_a(ax, kept, bottom_rows, layout, text_colours):
    tech_rows = layout["technology_rows"].set_index("technology")
    ax.axvline(0, color="black", linewidth=1.6, zorder=2.5)

    for _, row in kept.iterrows():
        y = tech_rows.loc[row["technology"], "y"]
        colour = GROUP_COLOURS[row["colour_group"]]
        if not is_blank(row["efficacy_low"]):
            draw_spread(ax, row["efficacy_low"], row["efficacy_high"], y, colour)
        draw_marker(ax, row["marker_x"], y, row["marker_shape"], colour)

    # Bottom block: grey; Cui has no central value, so span only.
    for i, (_, row) in enumerate(bottom_rows.iterrows()):
        y = layout["bottom_y"][i]
        if row["is_ipcc"]:
            draw_spread(ax, row["low"], row["high"], y, IPCC_COLOUR, alpha=0.9)
            ax.plot(row["central"], y, linestyle="none", marker="D", markersize=10,
                    markerfacecolor=IPCC_COLOUR, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=5)
        else:
            if not is_blank(row["low"]):
                draw_spread(ax, row["low"], row["high"], y, AGGREGATE_GREY, alpha=0.9)
            if not is_blank(row["central"]):
                draw_marker(ax, row["central"], y, row["marker_shape"], AGGREGATE_GREY)

    ax.set_xlim(*EFFICACY_XLIM)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50])
    ax.set_xlabel(sub2("Change in N2O emissions (%)"))
    style_axis(ax)

    # y tick labels: headers + technologies (group-coloured) + bottom block.
    tick_y, tick_labels, tick_styles = [], [], []
    for header in layout["header_rows"]:
        tick_y.append(header["y"])
        tick_labels.append(sub2(header["group"].upper()))
        tick_styles.append(("header", text_colours[header["group"]]))
    for _, tech in layout["technology_rows"].iterrows():
        tick_y.append(tech["y"])
        tick_labels.append(tech["label"])
        tick_styles.append(("tech", text_colours[tech["group"]]))
    tick_y.append(layout["agg_header_y"])
    tick_labels.append(AGG_HEADING)
    tick_styles.append(("header", "black"))
    for i, (_, row) in enumerate(bottom_rows.iterrows()):
        tick_y.append(layout["bottom_y"][i])
        tick_labels.append(row["slide_label"])
        tick_styles.append(("ipcc" if row["is_ipcc"] else "aggregate", None))
    ax.set_yticks(tick_y)
    ax.set_yticklabels(tick_labels)
    for tick_label, (kind, colour) in zip(ax.get_yticklabels(), tick_styles):
        if kind == "header":
            tick_label.set_fontweight("bold")
            tick_label.set_fontsize(HEADER_FONT)
            tick_label.set_color(colour)
        elif kind == "tech":
            tick_label.set_color(colour)
            tick_label.set_fontsize(TECH_LABEL_FONT)
        elif kind == "aggregate":
            tick_label.set_color("#444444")
            tick_label.set_fontsize(TECH_LABEL_FONT)
        else:  # ipcc
            tick_label.set_color(IPCC_COLOUR)
            tick_label.set_fontsize(TECH_LABEL_FONT)
    ax.tick_params(axis="y", pad=13)

    # Colour strip at the left edge of each group (marker colours).
    strip_transform = blended_transform_factory(ax.transAxes, ax.transData)
    for group, (first_y, last_y) in layout["group_spans"].items():
        top = first_y - HEADER_PITCH - 0.3
        ax.add_patch(Rectangle((-STRIP_X, top), STRIP_W, last_y + 0.4 - top,
                               transform=strip_transform, facecolor=GROUP_COLOURS[group],
                               edgecolor="none", clip_on=False))
    if layout["bottom_y"]:
        top = layout["agg_header_y"] - 0.3
        ax.add_patch(Rectangle((-STRIP_X, top), STRIP_W, layout["bottom_y"][-1] + 0.4 - top,
                               transform=strip_transform, facecolor=AGGREGATE_GREY,
                               edgecolor="none", clip_on=False))


# ---------------------------------------------------------------------------
# Panel B — cost
# ---------------------------------------------------------------------------
def draw_panel_b(ax_floor, ax_cost, kept, layout, record_rows):
    tech_rows = layout["technology_rows"].set_index("technology")
    band_top = layout["ylim"][1]
    band_bottom = layout["divider_y"]

    # Two reference bands, full height of the technology block.
    _, cdr_low, cdr_high = CDR_BAND
    _, sc_low, sc_high = SOCIAL_COST_BAND
    ax_cost.add_patch(Rectangle((cdr_low, band_top), cdr_high - cdr_low, band_bottom - band_top,
                                facecolor="#BDBDBD", alpha=0.3, edgecolor="none", zorder=0.5))
    ax_cost.add_patch(Rectangle((sc_low, band_top), sc_high - sc_low, band_bottom - band_top,
                                facecolor="#FFFFFF", alpha=0.6, hatch="////",
                                edgecolor="#333333", linewidth=0, zorder=0.6))
    # Bands are identified in the legend only (no in-plot labels).

    zero_rows = {}
    for _, row in kept.iterrows():
        y = tech_rows.loc[row["technology"], "y"]
        colour = GROUP_COLOURS[row["colour_group"]]
        record = record_rows[row.name]
        cost_low = row["cost_2026USD_per_tCO2e_low"]
        cost_high = row["cost_2026USD_per_tCO2e_high"]
        if is_blank(cost_low):
            record["cost_display"] = "no cost data (not drawn)"
            record["in_zero_cost_floor"] = False
        elif cost_low == 0:
            zero_rows.setdefault(y, []).append((row["marker_shape"], colour))
            record["cost_display"] = "$0 floor strip"
            record["in_zero_cost_floor"] = True
        else:
            record["in_zero_cost_floor"] = False
            if cost_low == cost_high:
                draw_marker(ax_cost, cost_low, y, row["marker_shape"], colour)
                record["cost_display"] = "single marker"
            else:
                ax_cost.hlines(y, cost_low, cost_high, colors=colour, linewidth=3.5,
                               alpha=0.55, zorder=3)
                for end in (cost_low, cost_high):
                    draw_marker(ax_cost, end, y, row["marker_shape"], colour, size=7)
                record["cost_display"] = "range bar"

    for y, entries in zero_rows.items():
        for shape, colour in entries:
            draw_marker(ax_floor, 0.5, y, shape, colour)

    ax_floor.set_xlim(0, 1)
    ax_floor.set_xticks([0.5])
    ax_floor.set_xticklabels(["$0"], fontsize=LABEL_FONT)
    ax_floor.grid(False)
    ax_floor.tick_params(axis="y", length=0, labelleft=False)

    # Coverage counts, recomputed — printed to the console, not drawn.
    n_costed = int(kept["cost_2026USD_per_tCO2e_low"].notna().sum())
    costed_by_tech = kept.groupby("technology")["cost_2026USD_per_tCO2e_low"].apply(
        lambda s: s.notna().any())

    ax_cost.set_xscale("log")
    ax_cost.set_xlim(*COST_XLIM)
    ax_cost.set_xticks([1, 10, 100, 1000, 10000])
    ax_cost.set_xticklabels(["1", "10", "100", "1k", "10k"])
    ax_cost.set_xlabel("Abatement cost (2026 US$/tCO2e, log)")
    style_axis(ax_cost)
    ax_cost.tick_params(axis="y", labelleft=False)
    ax_cost.spines["left"].set_visible(False)
    return n_costed, int(costed_by_tech.sum()), len(costed_by_tech)


# ---------------------------------------------------------------------------
# Legend — vertical column on the right, outside both panels
# ---------------------------------------------------------------------------
def draw_legend(fig, rect, has_ipcc):
    legend_ax = fig.add_axes(rect)
    legend_ax.axis("off")

    handles = []   # sector colours are named by the coloured group headings

    def shape_handle(shape, label):
        marker, filled = SHAPE_TO_MARKER[shape]
        return Line2D([], [], linestyle="none", marker=marker, markersize=9,
                      markerfacecolor="#333333" if filled else "white",
                      markeredgecolor="white" if filled else "#333333",
                      markeredgewidth=0.8 if filled else 1.8, label=label)

    spacer = Line2D([], [], linestyle="none", label=" ")
    handles += [
        shape_handle("filled circle", "Measured"),
        shape_handle("open square", "Modelled"),
    ]
    if has_ipcc:
        handles.append(Line2D([], [], linestyle="none", marker="D", markersize=9,
                              markerfacecolor=IPCC_COLOUR, markeredgecolor="white",
                              label="Scenario projection"))
    handles += [
        Line2D([], [], color="#333333", linewidth=1.6, alpha=0.7,
               label="Spread reported by study"),
        spacer,
        Patch(facecolor="white", hatch="////", edgecolor="#333333",
              label=sub2("Social cost of N2O")),
        Patch(facecolor="#BDBDBD", alpha=0.45, edgecolor="none",
              label="CDR costs"),
    ]
    legend = legend_ax.legend(handles=handles, loc="upper left", frameon=False,
                              bbox_to_anchor=(0, 1), borderaxespad=0, handlelength=1.6,
                              labelspacing=0.5, fontsize=SMALL_FONT)
    legend_ax.add_artist(legend)
    return legend


# ---------------------------------------------------------------------------
# Source-composition inset — one stacked bar under the legend
# ---------------------------------------------------------------------------
def validate_source_sizes():
    for name, (mean, low, high) in SOURCE_SIZE_MT.items():
        if not (0 <= low <= mean <= high):
            fail(f"SOURCE_SIZE_MT[{name!r}] must satisfy 0 <= min <= mean <= max, "
                 f"got {(mean, low, high)}")
        if name != NO_TECH_SEGMENT and name not in GROUP_COLOURS:
            fail(f"SOURCE_SIZE_MT row {name!r} has no colour group")


def inset_value_text(mean, total):
    return f"{mean:.1f} ({mean / total * 100:.0f}%)"


def inset_geometry(fig):
    """Positions (inches from the inset's left edge) and the bar scale that fills
    the fixed column width."""
    total = sum(m for m, _, _ in SOURCE_SIZE_MT.values())
    value_w = max(measure_text_width_inches(fig, [inset_value_text(m, total)], SMALL_FONT)
                  for m, _, _ in SOURCE_SIZE_MT.values())
    bar_start = INSET_ICON_SLOT_IN + INSET_SLOT_GAP_IN
    scale_in = INSET_COLUMN_IN - 0.05 - bar_start - INSET_VALUE_GAP_IN - value_w
    if scale_in < INSET_MIN_SCALE_IN:
        fail(f"Inset bars would be only {scale_in:.2f} in long in a {INSET_COLUMN_IN} in column "
             "-- not shrinking; widen INSET_COLUMN_IN or shorten the labels.")
    heading_w = (measure_text_width_inches(fig, [INSET_HEADING], TITLE_FONT, weight="bold")
                 + measure_text_width_inches(fig, [INSET_HEADING_UNITS], TITLE_FONT))
    label_w = max(measure_text_width_inches(fig, [ln], SMALL_FONT, weight="bold")
                  for ln in INSET_NO_TECH_LABEL.split("\n"))
    if max(heading_w, label_w) > INSET_COLUMN_IN - 0.05:
        fail("Inset heading or grey label is wider than the right-hand column.")
    return dict(bar_start=bar_start, scale_in=scale_in, total=total)


def inset_required_width_in(fig):
    inset_geometry(fig)            # validates that everything fits the fixed column
    return INSET_COLUMN_IN


def draw_source_inset(fig, heading_baseline_in, left_in, floor_in, text_colours):
    """v2 inset at the top of the right-hand column: five separate fat bars from a
    common zero, min-max whiskers (none where min = max), "Mt (share)" labels, blank
    icon slots for the four sector bars, words for the grey bar. Returns
    (report, inset_bottom_in, icon_slots). Raises instead of shrinking anything."""
    validate_source_sizes()
    inches = fig.dpi_scale_trans
    renderer = fig.canvas.get_renderer()
    line_h_in = SMALL_FONT * 1.2 / 72.0
    geo = inset_geometry(fig)
    x0 = left_in + geo["bar_start"]
    scale_max = max(high for _, _, high in SOURCE_SIZE_MT.values())
    in_per_mt = geo["scale_in"] / scale_max

    fig.text(left_in, heading_baseline_in, INSET_HEADING, transform=inches, ha="left",
             va="baseline", fontsize=TITLE_FONT, fontweight="bold")
    units_x = left_in + measure_text_width_inches(fig, [INSET_HEADING], TITLE_FONT, weight="bold")
    fig.text(units_x, heading_baseline_in, INSET_HEADING_UNITS, transform=inches, ha="left",
             va="baseline", fontsize=TITLE_FONT)
    y = heading_baseline_in - 0.30          # top of the first row

    report, slots = [], []
    for name, (mean, low, high) in SOURCE_SIZE_MT.items():
        is_no_tech = name == NO_TECH_SEGMENT
        fill = NO_TECH_GREY if is_no_tech else GROUP_COLOURS[name]
        ink = NO_TECH_TEXT if is_no_tech else text_colours[name]   # darker shade of the bar
        if is_no_tech:                       # words on the lines above the bar
            fig.text(left_in, y, INSET_NO_TECH_LABEL, transform=inches, ha="left", va="top",
                     fontsize=SMALL_FONT, fontweight="bold", color=ink, linespacing=1.05)
            y -= (INSET_NO_TECH_LABEL.count("\n") + 1) * line_h_in + 0.06
        row_h = max(INSET_BAR_H_IN, INSET_ICON_SLOT_IN if not is_no_tech else 0)
        centre = y - row_h / 2
        if not is_no_tech:                   # blank icon slot (nothing drawn)
            slots.append((name, left_in, centre - INSET_ICON_SLOT_IN / 2,
                          left_in + INSET_ICON_SLOT_IN, centre + INSET_ICON_SLOT_IN / 2))
        fig.add_artist(Rectangle((x0, centre - INSET_BAR_H_IN / 2), mean * in_per_mt,
                                 INSET_BAR_H_IN, transform=inches, facecolor=fill,
                                 edgecolor="none"))
        has_range = high > low
        if has_range:
            cap = INSET_BAR_H_IN * 0.28
            fig.add_artist(Line2D([x0 + low * in_per_mt, x0 + high * in_per_mt],
                                  [centre, centre], transform=inches, color=ink, linewidth=1.5))
            for end in (low, high):
                fig.add_artist(Line2D([x0 + end * in_per_mt] * 2, [centre - cap, centre + cap],
                                      transform=inches, color=ink, linewidth=1.5))
        value_x = x0 + max(mean, high) * in_per_mt + INSET_VALUE_GAP_IN
        fig.text(value_x, centre, inset_value_text(mean, geo["total"]), transform=inches,
                 ha="left", va="center", fontsize=SMALL_FONT, color="black")
        report.append((name, mean, low, high, has_range))
        y -= row_h + INSET_ROW_GAP_IN

    inset_bottom = y + INSET_ROW_GAP_IN
    if SHOW_INSET_FOOTNOTES:
        wrap_w = INSET_COLUMN_IN - 0.05
        y_note = inset_bottom - 0.15
        for note in INSET_FOOTNOTES:
            wrapped = textwrap_to_width(fig, note, wrap_w)
            fig.text(left_in, y_note, wrapped, transform=inches, ha="left", va="top",
                     fontsize=SMALL_FONT, color="#555555", linespacing=1.05)
            y_note -= (wrapped.count("\n") + 1) * line_h_in + 0.04
        inset_bottom = y_note
    if inset_bottom < floor_in:
        fail(f"Source inset runs {floor_in - inset_bottom:.2f} in below the panels' bottom edge.")
    fig.canvas.draw()
    for artist in fig.texts:
        if artist.get_window_extent(renderer).x1 > FIG_SIZE[0] * fig.dpi - 2:
            fail(f"Inset text {artist.get_text()!r} runs off the right edge of the figure.")
    return report, inset_bottom, slots


def textwrap_to_width(fig, text, width_in):
    words, lines, current = text.split(), [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if measure_text_width_inches(fig, [trial], SMALL_FONT) <= width_in or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------
def build_figure(kept, bottom_rows, layout, text_colours, record_rows):
    fig = plt.figure(figsize=FIG_SIZE)

    # Left margin = whatever the longest single-line label needs.
    label_width = max(
        measure_text_width_inches(fig, layout["technology_rows"]["label"], TECH_LABEL_FONT),
        measure_text_width_inches(fig, [sub2(h.upper()) for h in GROUP_ORDER], HEADER_FONT,
                                  weight="bold"),
        measure_text_width_inches(fig, list(bottom_rows.get("slide_label", [])), TECH_LABEL_FONT,
                                  weight="bold" if bottom_rows["is_ipcc"].any() else "normal")
        if len(bottom_rows) else 0.0,
        measure_text_width_inches(fig, [AGG_HEADING], HEADER_FONT, weight="bold"),
    )
    left_in = label_width + 0.35       # tick pad + colour strip
    legend_in = max(2.45, inset_required_width_in(fig) + 0.1)   # widened if the inset needs it
    right_gap_in = 0.25
    top_in, bottom_in = 0.42, 0.64   # v2: trimmed margins -> taller panels
    panels_in = FIG_SIZE[0] - left_in - legend_in - right_gap_in
    gap_in = 0.6      # clear space between the efficacy and cost panels
    floor_in = 0.35
    width_a = (panels_in - gap_in) * 0.6
    width_b_total = (panels_in - gap_in) * 0.4
    width_b = width_b_total - floor_in - 0.04

    def frac_x(inches):
        return inches / FIG_SIZE[0]

    bottom_frac = bottom_in / FIG_SIZE[1]
    height_frac = 1 - (top_in + bottom_in) / FIG_SIZE[1]
    x = left_in
    ax_a = fig.add_axes([frac_x(x), bottom_frac, frac_x(width_a), height_frac])
    x += width_a + gap_in
    ax_floor = fig.add_axes([frac_x(x), bottom_frac, frac_x(floor_in), height_frac], sharey=ax_a)
    x += floor_in + 0.04
    ax_b = fig.add_axes([frac_x(x), bottom_frac, frac_x(width_b), height_frac], sharey=ax_a)
    x += width_b

    ax_a.set_ylim(*layout["ylim"])
    draw_panel_a(ax_a, kept, bottom_rows, layout, text_colours)
    counts = draw_panel_b(ax_floor, ax_b, kept, layout, record_rows)
    for ax in (ax_a, ax_floor, ax_b):
        ax.axhline(layout["divider_y"], color="black", linewidth=1.0, zorder=2)
    for ax in (ax_floor, ax_b):
        ax.tick_params(axis="y", labelleft=False)

    ax_a.set_title(PANEL_A_TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold", pad=8)
    ax_floor.set_title(PANEL_B_TITLE, loc="left", fontsize=TITLE_FONT, fontweight="bold", pad=8)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # loc="left" titles live in _left_title (ax.title is the empty centred slot)
    if ax_a._left_title.get_window_extent(renderer).x1 > \
            ax_floor._left_title.get_window_extent(renderer).x0 - 0.15 * fig.dpi:
        fail("Panel titles overlap -- the right-hand column is too wide for this layout.")

    legend_left = x + right_gap_in
    # v2: inset at the top (heading on the same baseline as the panel titles) ...
    # Read the panel titles' actual baseline after layout, so the inset heading
    # sits on exactly the same line (titles are drawn with va="baseline").
    fig.canvas.draw()
    baselines = [t.get_transform().transform(t.get_position())[1] / fig.dpi
                 for t in (ax_a._left_title, ax_floor._left_title)]
    if abs(baselines[0] - baselines[1]) > 0.5 / fig.dpi:
        fail(f"Panel titles are not on one baseline: {baselines}")
    title_baseline_in = baselines[0]
    inset_report, inset_bottom_in, icon_slots = draw_source_inset(
        fig, title_baseline_in, legend_left, bottom_in, text_colours)
    # ... legend below it.
    legend_top_in = inset_bottom_in - 0.70
    legend = draw_legend(fig, [frac_x(legend_left), bottom_frac, frac_x(legend_in - 0.1),
                               legend_top_in / FIG_SIZE[1] - bottom_frac],
                         bottom_rows["is_ipcc"].any() if len(bottom_rows) else False)
    fig.canvas.draw()
    if legend.get_window_extent(fig.canvas.get_renderer()).y0 < bottom_in * fig.dpi - 1:
        fail("Legend does not fit below the inset -- not shrinking anything.")
    print(f"  right-hand column width: {legend_in:.2f} in")
    for name, mean, low, high, has_range in inset_report:
        whisker = f"whisker {low}-{high}" if has_range else "NO whisker (min = mean = max)"
        print(f"  inset bar {name:<40} mean {mean}  {whisker}")
    for name, sx0, sy0, sx1, sy1 in icon_slots:
        print(f"  icon slot {name:<22} PNG px x {sx0 * DPI:.0f}-{sx1 * DPI:.0f}, "
              f"y {(FIG_SIZE[1] - sy1) * DPI:.0f}-{(FIG_SIZE[1] - sy0) * DPI:.0f} (from top)")
    fig._icon_slots = icon_slots
    return fig, counts, left_in


def smallest_font_in(fig):
    sizes = []
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_text().strip() and text.get_visible():
            sizes.append(text.get_fontsize())
    return min(sizes)


def build_values_table(kept, dropped, bottom_rows, layout, record_rows, icon_slots=()):
    tech_y = layout["technology_rows"].set_index("technology")["y"]
    records = []
    for index, row in kept.iterrows():
        extra = record_rows[index]
        records.append({
            "slide_status": "plotted",
            "block": "technology",
            "y_position": tech_y[row["technology"]],
            "technology_or_label": row["technology"],
            "display_label": DISPLAY_LABELS.get(row["technology"], row["technology"]),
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
            "spread_type": row["spread_type"],
            "spread_drawn_as": "plain line" if row["spread_type"] != "none" else "none",
            "cost_low": row["cost_2026USD_per_tCO2e_low"],
            "cost_high": row["cost_2026USD_per_tCO2e_high"],
            "cost_display": extra["cost_display"],
            "in_zero_cost_floor": extra["in_zero_cost_floor"],
            "denominator": "% change on treated field/plant",
        })
    for i, (_, row) in enumerate(bottom_rows.iterrows()):
        records.append({
            "slide_status": "plotted",
            "block": "bottom (sector/global)",
            "y_position": layout["bottom_y"][i],
            "technology_or_label": row["slide_label"],
            "display_label": row["slide_label"],
            "colour_group": "IPCC (black)" if row["is_ipcc"] else "Aggregate (grey)",
            "study": row["study"],
            "study_counted_as": counted_study(row["study"]),
            "study_type": row["study_type"],
            "marker_shape": row["marker_shape"],
            "efficacy_central": row["central"],
            "efficacy_low": row["low"],
            "efficacy_high": row["high"],
            "marker_x_panel_a": row["central"],
            "marker_at_midpoint": False,
            "spread_type": row["spread_type"],
            "spread_drawn_as": "plain line" if not is_blank(row["low"]) else "none",
            "cost_low": np.nan,
            "cost_high": np.nan,
            "cost_display": "not applicable",
            "in_zero_cost_floor": False,
            "denominator": row["denominator"],
        })
    for _, row in dropped.iterrows():
        records.append({
            "slide_status": "excluded (technology dropped for slide)",
            "block": "technology",
            "y_position": np.nan,
            "technology_or_label": row["technology"],
            "display_label": "",
            "colour_group": row["colour_group"],
            "study": row["study"],
            "study_counted_as": row["study_counted_as"],
            "study_type": row["study_type"],
            "marker_shape": "not plotted",
            "efficacy_central": row["efficacy_central"],
            "efficacy_low": row["efficacy_low"],
            "efficacy_high": row["efficacy_high"],
            "marker_x_panel_a": np.nan,
            "marker_at_midpoint": False,
            "spread_type": row["spread_type"],
            "spread_drawn_as": "not plotted",
            "cost_low": row["cost_2026USD_per_tCO2e_low"],
            "cost_high": row["cost_2026USD_per_tCO2e_high"],
            "cost_display": "not plotted",
            "in_zero_cost_floor": False,
            "denominator": "% change on treated field/plant",
        })
    slot_px = {name: (round(sx0 * DPI), round((FIG_SIZE[1] - sy1) * DPI),
                      round(sx1 * DPI), round((FIG_SIZE[1] - sy0) * DPI))
               for name, sx0, sy0, sx1, sy1 in icon_slots}
    total = sum(m for m, _, _ in SOURCE_SIZE_MT.values())
    for i, (name, (mean, low, high)) in enumerate(SOURCE_SIZE_MT.items()):
        records.append({
            "slide_status": "plotted",
            "block": "inset: source size (UNEP & FAO 2024, Table 2.1, 2020; Mt N2O/yr)",
            "y_position": np.nan,
            "technology_or_label": name,
            "display_label": (INSET_NO_TECH_LABEL.replace("\n", " ")
                              if name == NO_TECH_SEGMENT else "(icon slot)"),
            "colour_group": "grey" if name == NO_TECH_SEGMENT else name,
            "inset_mean_Mt": mean,
            "inset_min_Mt": low,
            "inset_max_Mt": high,
            "inset_whisker_drawn": high > low,
            "inset_share_pct": round(mean / total * 100, 1),
            "icon_slot_png_px_x0_y0_x1_y1": " ".join(map(str, slot_px[name]))
                                            if name in slot_px else "",
            "inset_note": INSET_FOOTNOTES[i] if i < len(INSET_FOOTNOTES) else "",
        })
    table = pd.DataFrame(records)
    table["_order"] = (table["slide_status"] != "plotted").astype(int)
    table.loc[table["block"].str.startswith("inset"), "_order"] = 2
    return table.sort_values(["_order", "y_position"], kind="mergesort").drop(columns="_order")


def main():
    global DPI   # --dpi may override the module default
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=SCRIPT_DIR,
                        help="Folder for the figure and values CSV (default: script folder)")
    parser.add_argument("--dpi", type=int, default=DPI,
                        help=f"PNG resolution (default {DPI}). Same 13.3 x 7.5 in layout, more "
                             "pixels; non-default values get a _<dpi>dpi filename suffix.")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.dpi == DPI else f"_{args.dpi}dpi"
    DPI = args.dpi   # icon-slot pixel positions (printed + CSV) follow the chosen dpi

    kept, dropped, bottom_rows = load_data()
    layout = build_layout(kept, bottom_rows)

    text_colours = {}
    print("Label text colours (contrast on white):")
    for group in GROUP_ORDER:
        colour, contrast, darkened = text_colour_for(GROUP_COLOURS[group])
        text_colours[group] = colour
        note = f"darkened from {GROUP_COLOURS[group]}" if darkened else "unchanged"
        print(f"  {group:<20} {colour}  {contrast:.2f}:1  ({note})")

    record_rows = {index: {} for index in kept.index}
    fig, (n_costed, n_tech_costed, n_tech), left_in = build_figure(
        kept, bottom_rows, layout, text_colours, record_rows)
    smallest = smallest_font_in(fig)
    if smallest < MIN_FONT:
        fail(f"Smallest text is {smallest} pt, below the {MIN_FONT} pt floor")
    for extension in ("pdf", "png"):
        out_path = args.outdir / f"review_figure_slide_v2{suffix}.{extension}"
        fig.savefig(out_path, dpi=DPI)
        print(f"Wrote {out_path}")
    plt.close(fig)

    values = build_values_table(kept, dropped, bottom_rows, layout, record_rows,
                                icon_slots=getattr(fig, "_icon_slots", ()))
    values_path = args.outdir / f"review_figure_slide_v2{suffix}_values.csv"
    values.to_csv(values_path, index=False)
    print(f"Wrote {values_path}")

    summary = kept.groupby("colour_group").agg(rows=("technology", "size"),
                                               technologies=("technology", "nunique"))
    print(summary.reindex(GROUP_ORDER).to_string())
    print(f"Rows with a cost: {n_costed} of {len(kept)} | technologies with any cost: "
          f"{n_tech_costed} of {n_tech}")
    print(f"Bottom-block rows drawn: {len(bottom_rows)} | left margin: {left_in:.2f} in | "
          f"smallest text: {smallest} pt")


if __name__ == "__main__":
    main()
