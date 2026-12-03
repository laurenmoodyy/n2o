"""
figures_from_raw.py -- standalone post-processing figure generator.

Reproduces wholesale_allc6_extension.py's multi-panel figures from the
SAVED raw_output/*.npz arrays instead of a live FaIR run. Written per the
Part B task: does NOT modify wholesale_allc6_extension.py in any way, does
NOT re-run FaIR, and does NOT rewrite the plotting code -- every plotting
function below is lifted verbatim (or with only the minimum change needed
to parameterize by category/data-source) from that script's
`if GENERATE_FIGURES:` block. Sections lifted verbatim are marked
"LIFTED VERBATIM" in a comment; sections that are new (Part C) are marked
"NEW".

FILENAME CONVENTION MISMATCH (report this plainly, per task instructions):
wholesale_allc6_extension.py's own OUTPUT_PREFIX logic
(`_cat_suffix = '' if SCENARIO_CATEGORY == 'C6' else f'{SCENARIO_CATEGORY}_'`)
means a C6 run's raw_output files would be named WITHOUT a category
tag (e.g. ext_calibrated_regular_raw.npz) -- confirmed by
raw_output_other/, an older local run that follows exactly that
convention. But the actual C1-C8 cluster sweep's raw_output/ directory
has an explicit category tag on EVERY category's files, including C6
(ext_calibrated_C6_regular_raw.npz) -- confirmed by direct listing.
So the cluster run was evidently produced by a script whose OUTPUT_PREFIX
logic differs from what's in the current wholesale_allc6_extension.py
(most likely: the cluster copy always includes the category, rather than
special-casing C6 to omit it). This script's loader matches what is
ACTUALLY on disk (category always included), not what the current
source's logic would produce -- otherwise C6 would silently fail to load.

Usage:
    python3 figures_from_raw.py --category C6
    python3 figures_from_raw.py --category C6 --figures main,diff
    python3 figures_from_raw.py --figures envelope --policy regular
    python3 figures_from_raw.py --figures envelope --policy all   # loops ENVELOPE_POLICIES_WITH_CH4N2O
    python3 figures_from_raw.py --figures envelope_fixed          # same 8, shared y-axis, *_fixed_axis.png
    python3 figures_from_raw.py --figures envelope --policy zero_CH4,zero_CH4_N2O  # just the CH4/N2O pair
    python3 figures_from_raw.py --depth-dependence
    python3 figures_from_raw.py --verify --category C6
"""

import argparse
import os

# ------------------------------------------------------------
# LIFTED VERBATIM: headless-backend guard, same rationale/env var as
# wholesale_allc6_extension.py (WAE_INTERACTIVE=1 to opt back into
# interactive plot windows). Must precede `import matplotlib.pyplot`.
# ------------------------------------------------------------
WAE_INTERACTIVE = os.environ.get('WAE_INTERACTIVE', '0') == '1'
if not WAE_INTERACTIVE:
    import matplotlib
    matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as pl
import matplotlib.colors as mcolors
import xml.etree.ElementTree as ET

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)

RAW_OUTPUT_DIR = os.path.join(FOLDERNAME, "raw_output")
OUTPUT_DIR = os.path.join(FOLDERNAME, "figures_from_raw_output")

ALL_POLICIES = [
    'regular', 'zero_CO2', 'zero_fossil_energy', 'only_CO2', 'only_fossil',
    'co2_and_so2', 'zero_CO2_frozen_nonCO2',
]
ALL_CATEGORIES = [f"C{i}" for i in range(1, 9)]

# ------------------------------------------------------------
# NEW (sweep switch): the CH4/N2O isolation sweep (ch4n2o_sweep.py) is a
# SEPARATE duplicate of wholesale_allc6_extension.py with a 3-policy set
# and its own OUTPUT_PREFIX ("ch4n2o_calibrated_{cat}_", vs. the
# production sweep's "ext_calibrated_{cat}_") -- see that file's own
# docstring. Both prefixes only ever use the calibrated ensemble in this
# loader (matching every existing call site here, which already hardcoded
# "ext_calibrated_" rather than parameterizing by ENSEMBLE).
# ------------------------------------------------------------
CH4N2O_POLICIES = ['regular', 'zero_CH4', 'zero_CH4_N2O']
# ------------------------------------------------------------
# NEW (cummins ensemble): cummins_c6_sweep.py is the same duplicate
# pattern as ch4n2o_sweep.py, but flips ENSEMBLE='cummins' (plain Cummins
# et al. 4xCO2 EBM3 configs, 66 members -- NOT the calibrated-constrained
# 841-member ensemble) instead of swapping the policy set. It was only
# ever run for SCENARIO_CATEGORY=C6, so raw_output/ext_cummins_*_raw.npz
# has NO category segment in the filename at all (unlike every other
# sweep here, which always includes one, C6 included -- see the
# module-level 'FILENAME CONVENTION MISMATCH' docstring note). Handled as
# a special case in load_category below rather than trying to force a
# category token into a path that was never written with one.
# ------------------------------------------------------------
CUMMINS_NO_CATEGORY_TOKEN = 'ext_cummins_'
SWEEP_PREFIX = {
    'production': 'ext_calibrated_',
    'ch4n2o': 'ch4n2o_calibrated_',
    'cummins': CUMMINS_NO_CATEGORY_TOKEN,
}
SWEEP_POLICIES = {
    'production': ALL_POLICIES,
    'ch4n2o': CH4N2O_POLICIES,
    'cummins': ALL_POLICIES,  # same 7 production policies, cummins ensemble
}

# ============================================================
# LIFTED VERBATIM from wholesale_allc6_extension.py CONFIGURATION section
# ============================================================
PLOT_END_YEAR = 2200

decadal_periods = [
    (2015, 2025, "'15-'25"),
    (2025, 2035, "'25-'35"),
    (2035, 2045, "'35-'45"),
    (2045, 2055, "'45-'55"),
    (2055, 2065, "'55-'65"),
    (2065, 2075, "'65-'75"),
    (2075, 2085, "'75-'85"),
    (2085, 2095, "'85-'95"),
    (2095, 2105, "'95-'05"),
    (2105, 2130, "2105-30"),
    (2130, 2155, "2130-55"),
    (2155, 2180, "2155-80"),
    (2180, 2205, "2180-05"),
    (2205, 2230, "2205-30"),
    (2230, 2255, "2230-55"),
    (2255, 2280, "2255-80"),
    (2280, 2300, "2280-00"),
]

_SVG_NS = "http://www.w3.org/2000/svg"


# ============================================================
# LIFTED VERBATIM: tag_frame / tag_ticktext / tag_errorbar / darken_color /
# lstsq_decadal_rate / lstsq_rolling_rate / reorganize_svg_layers
# ============================================================
def tag_frame(ax):
    """Tag spines, background patch, and gridlines as 'frame'."""
    for spine in ax.spines.values():
        spine.set_gid("frame")
    ax.patch.set_gid("frame")
    for gl in ax.get_xgridlines() + ax.get_ygridlines():
        gl.set_gid("frame")


def tag_ticktext(ax):
    """Tag tick marks, tick labels, axis labels, and title as 'ticktext'."""
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_gid("ticktext")
    for mark in ax.xaxis.get_ticklines() + ax.yaxis.get_ticklines():
        mark.set_gid("ticktext")
    ax.xaxis.label.set_gid("ticktext")
    ax.yaxis.label.set_gid("ticktext")
    ax.title.set_gid("ticktext")


def tag_errorbar(container, gid):
    """Tag every artist inside an ErrorbarContainer (line/caps/bars)."""
    line, caplines, barlinecols = container.lines
    if line is not None:
        line.set_gid(gid)
    for cap in caplines:
        cap.set_gid(gid)
    for barcol in barlinecols:
        barcol.set_gid(gid)


def darken_color(hex_color, factor=0.55):
    rgb = mcolors.to_rgb(hex_color)
    return tuple(c * factor for c in rgb)


def lstsq_decadal_rate(temp_2d, tb_arr, t_start, t_end):
    """
    Least-squares linear trend of temp_2d over [t_start, t_end] (every
    point in the window, not just the two endpoints), expressed in
    degC/decade. temp_2d: (n_timebounds, n_columns), tb_arr: matching
    1D year array. Returns a length-n_columns array.
    """
    idx_start = int(np.argmin(np.abs(tb_arr - t_start)))
    idx_end = int(np.argmin(np.abs(tb_arr - t_end)))
    years = np.asarray(tb_arr[idx_start:idx_end + 1], dtype=float)
    y = temp_2d[idx_start:idx_end + 1, :]
    x = years - years.mean()
    denom = np.sum(x ** 2)
    if denom == 0 or len(years) < 2:
        return np.zeros(temp_2d.shape[1])
    slope_per_year = (x[:, None] * y).sum(axis=0) / denom
    return slope_per_year * 10.0  # degC/decade


def lstsq_rolling_rate(temp_2d, window):
    """Vectorized rolling least-squares linear trend (see
    wholesale_allc6_extension.py for full docstring)."""
    T = np.asarray(temp_2d)
    npts = window + 1
    x = np.arange(npts, dtype=float)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    weights = x / denom
    windows = np.lib.stride_tricks.sliding_window_view(T, window_shape=npts, axis=0)
    slope_per_year = np.tensordot(windows, weights, axes=([2], [0]))
    return slope_per_year * window


def reorganize_svg_layers(svg_path, layer_order):
    """Regroup a matplotlib SVG into named top-level layers (see
    wholesale_allc6_extension.py for full docstring)."""
    tag_g = f"{{{_SVG_NS}}}g"
    tree = ET.parse(svg_path)
    root = tree.getroot()

    matches = {gid: [] for gid, _ in layer_order}

    def walk(parent):
        for child in list(parent):
            if child.tag == tag_g and child.get("id") in matches:
                matches[child.get("id")].append((parent, child))
                continue
            walk(child)

    walk(root)

    for pairs in matches.values():
        for parent, child in pairs:
            parent.remove(child)

    for gid, layer_name in layer_order:
        layer_g = ET.SubElement(root, tag_g)
        layer_g.set("id", layer_name)
        for _, child in matches[gid]:
            layer_g.append(child)

    tree.write(svg_path, xml_declaration=True, encoding="UTF-8")


# ============================================================
# LIFTED VERBATIM: figure_configs / gas_palette / gases
# ============================================================
figure_configs = [
    {
        "scenario_keys": {
            "Regular":  "regular",
            "Zero CO2": "zero_CO2",
            "Only CO2": "only_CO2",
        },
        "tag":            "co2_policies",
        "title":          "C6 Scenarios — CO2 Policy Counterfactuals",
        "decadal_ylim":   (-0.2, 0.7),
        "decadal_yticks": [-0.2, 0, 0.2, 0.4, 0.6, 0.7],
    },
    {
        "scenario_keys": {
            "Zero Fossil": "zero_fossil_energy",
            "Only Fossil": "only_fossil",
        },
        "tag":            "fossil_policies",
        "title":          "C6 Scenarios — Fossil vs Non-Fossil Decomposition",
        "decadal_ylim":   (-0.3, 1.0),
        "decadal_yticks": [-0.3, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
    {
        "scenario_keys": {
            "Zero CO2":      "zero_CO2",
            "Only CO2":      "only_CO2",
            "CO2 + SO2":     "co2_and_so2",
        },
        "tag":            "co2_so2",
        "title":          "C6 Scenarios — Zero CO2 vs CO2 Only vs CO2 + SO2",
        "decadal_ylim":   (-0.2, 0.7),
        "decadal_yticks": [-0.2, 0, 0.2, 0.4, 0.6, 0.7],
        # No color_overrides: Zero CO2 and Only CO2 now use their default
        # gas_palette entries (red / green) so colors stay consistent with
        # the Regular/Zero CO2/Only CO2 plot -- previously overridden to a
        # teal family here only, which made the same policy read as two
        # different colors across figures.
    },
    {
        "scenario_keys": {
            "Regular":                       "regular",
            "Zero CO2":                       "zero_CO2",
            "Zero CO2, non-CO2 frozen at '25": "zero_CO2_frozen_nonCO2",
        },
        "tag":            "co2_elimination",
        "title":          "C6 Scenarios — CO2 Elimination: Regular vs Zero CO2 vs Zero CO2 (non-CO2 frozen at 2025)",
        "decadal_ylim":   (-0.2, 0.7),
        "decadal_yticks": [-0.2, 0, 0.2, 0.4, 0.6, 0.7],
    },
]

gas_palette = {
    "regular": {
        "CO2": "#08519c", "CH4": "#3182bd", "N2O": "#6baed6", "Sulfur": "#9ecae1", "temp": "#08519c",
    },
    "zero_CO2": {
        "CO2": "#a50f15", "CH4": "#de2d26", "N2O": "#fb6a4a", "Sulfur": "#fc9272", "temp": "#de2d26",
    },
    "only_CO2": {
        "CO2": "#006d2c", "CH4": "#31a354", "N2O": "#74c476", "Sulfur": "#a1d99b", "temp": "#31a354",
    },
    "zero_fossil_energy": {
        "CO2": "#d94801", "CH4": "#f16913", "N2O": "#fd8d3c", "Sulfur": "#fdae6b", "temp": "#d94801",
    },
    "only_fossil": {
        "CO2": "#54278f", "CH4": "#756bb1", "N2O": "#9e9ac8", "Sulfur": "#cbc9e2", "temp": "#54278f",
    },
    "co2_and_so2": {
        "CO2": "#c2185b", "CH4": "#e91e8c", "N2O": "#f06292", "Sulfur": "#f48fb1", "temp": "#c2185b",
    },
    "zero_CO2_frozen_nonCO2": {
        "CO2": "#795548", "CH4": "#a1887f", "N2O": "#bcaaa4", "Sulfur": "#d7ccc8", "temp": "#795548",
    },
}

gases = [
    ("CO2",    "CO$_2$",  None),
    ("CH4",    "CH$_4$",  "ch4"),
    ("N2O",    "N$_2$O",  "n2o"),
    ("Sulfur", "SO$_2$",  "sulfur"),
]

# ============================================================
# NEW (CH4/N2O sweep): figure_configs + palette entries for the 3-policy
# set, so generate_main_figures's existing three-column code (LEFT
# emissions / MIDDLE temperature / RIGHT decadal bars) can serve this
# sweep too, via the figure_configs/prefix/policy_palette override
# parameters added to that function -- no new plotting layout invented.
# 'regular' reuses its existing palette entry unchanged. zero_CH4 and
# zero_CH4_N2O originally reused the zero_CO2 / only_CO2 colour families
# -- changed on request to two genuinely new hues (checked every hex
# already used anywhere in this file first: none of blue/red/green/
# orange/purple/pink/brown/teal below collide with an existing family).
# ============================================================
gas_palette["zero_CH4"] = {
    "CO2":    "#00acc1",  # dark cyan -- user-picked (option B of 4 proposed), not used elsewhere in this file
    "CH4":    "#26c6da",
    "N2O":    "#4dd0e1",
    "Sulfur": "#b2ebf2",
    "temp":   "#00acc1",
}
gas_palette["zero_CH4_N2O"] = {
    "CO2":    "#827717",  # dark olive -- user-picked (option B of 4 proposed), not used elsewhere in this file
    "CH4":    "#9e9d24",
    "N2O":    "#c0ca33",
    "Sulfur": "#e6ee9c",
    "temp":   "#827717",
}

figure_configs_ch4n2o = [
    {
        "scenario_keys": {
            "Regular":         "regular",
            "Zero CH4":        "zero_CH4",
            "Zero CH4+N2O":    "zero_CH4_N2O",
        },
        "tag":            "ch4_n2o_policies",
        # No "C6" hardcoded here (unlike the production figure_configs,
        # which is lifted verbatim from wholesale_allc6_extension.py and
        # left as-is) -- this config is new, not lifted, so there's no
        # reason to carry the same category-mislabeling bug: found it
        # directly (C8's figure literally read "C6 Scenarios ... [C8]").
        # generate_main_figures appends " [{category}]" right after this
        # string, so the category is already identified there.
        "title":          "CH4/N2O Isolation Sweep",
        "decadal_ylim":   (-0.1, 0.7),
        "decadal_yticks": [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    },
]


# ============================================================
# NEW: data loader (the only real "new" piece Part B needed -- everything
# above/below the loader is either lifted verbatim or Part C).
# ============================================================
def load_category(category, raw_dir=RAW_OUTPUT_DIR, policies=None, sweep='production'):
    """
    Load every policy's raw_output/*.npz for one category and assemble
    the same `all_results[policy][key]` structure the live run's
    plotting code consumes -- 2D (timebounds-or-timepoints, columns)
    arrays, where columns = flattened (scenario, config) pairs.

    sweep: 'production' (default -- ext_calibrated_ prefix, 7 policies) or
    'ch4n2o' (ch4n2o_calibrated_ prefix, 3 policies). Default unchanged
    from before this parameter existed -- omitting it (or omitting
    `policies`) reproduces exactly the original behaviour. `policies`,
    if given explicitly, still overrides the sweep's default list (used
    by callers like generate_depth_dependence_figure that only need a
    subset), independent of which sweep's prefix is selected.

    Order of flattening (scenario-major, per axis_order_temperature) is
    NOT the same thing the live run's batch-concatenation order would
    produce necessarily, but every statistic these figures compute
    (median/percentile/mean across all columns, paired per-column
    differences BETWEEN POLICIES using this same file's own column
    order) is invariant to the flattening order as long as it's used
    consistently -- confirmed before relying on this: paired diffs
    compare column i of policy A against column i of policy B, and both
    come from the same reshape of the same (scenario, config) grid, so
    they still refer to the same underlying (scenario, config) pair.
    """
    if policies is None:
        policies = SWEEP_POLICIES[sweep]
    prefix = SWEEP_PREFIX[sweep]

    all_results = {}
    timebounds = timepoints = None
    scenario_ids = config_ids = None

    if sweep == 'cummins' and category != 'C6':
        raise ValueError(
            f"sweep='cummins' was only ever run for category='C6' "
            f"(cummins_c6_sweep.py's name says so, and raw_output/ has no "
            f"other category's ext_cummins_*_raw.npz) -- got category={category!r}."
        )

    for policy in policies:
        if sweep == 'cummins':
            # No category segment in these filenames at all -- see the
            # SWEEP_PREFIX comment above.
            path = os.path.join(raw_dir, f"{prefix}{policy}_raw.npz")
        else:
            path = os.path.join(raw_dir, f"{prefix}{category}_{policy}_raw.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Expected raw output not found: {path}\n"
                f"(This loader assumes every category's files carry an explicit "
                f"category tag, including C6 -- see module docstring "
                f"'FILENAME CONVENTION MISMATCH' if this path looks wrong.)"
            )
        d = np.load(path)

        if timebounds is None:
            timebounds = d["timebounds"].astype(float)
            timepoints = d["timepoints"].astype(float)
            scenario_ids = d["scenario_ids"]
            config_ids = d["config_ids"]
        else:
            # Sanity check: every policy in a category must share the same
            # time axis and scenario/config membership, or downstream
            # paired-difference statistics would silently compare
            # mismatched columns.
            if not np.array_equal(timebounds, d["timebounds"].astype(float)):
                raise ValueError(f"timebounds mismatch: {policy} vs first-loaded policy in {category}")
            if not np.array_equal(scenario_ids, d["scenario_ids"]):
                raise ValueError(f"scenario_ids mismatch: {policy} vs first-loaded policy in {category}")
            if not np.array_equal(config_ids, d["config_ids"]):
                raise ValueError(f"config_ids mismatch: {policy} vs first-loaded policy in {category}")

        n_tb = d["temperature"].shape[0]
        n_tp = d["co2_ffi"].shape[0]
        all_results[policy] = {
            "temp":      d["temperature"].reshape(n_tb, -1).astype(np.float64),
            "co2_ffi":   d["co2_ffi"].reshape(n_tp, -1).astype(np.float64),
            "co2_afolu": d["co2_afolu"].reshape(n_tp, -1).astype(np.float64),
            "ch4":       d["ch4"].reshape(n_tp, -1).astype(np.float64),
            "n2o":       d["n2o"].reshape(n_tp, -1).astype(np.float64),
            "sulfur":    d["sulfur"].reshape(n_tp, -1).astype(np.float64),
        }

    return all_results, timebounds, timepoints, scenario_ids, config_ids


# ============================================================
# LIFTED VERBATIM (parameterized by category/all_results/timebounds/
# timepoints instead of module-level globals): the main 4-figure x
# 2-CI-variant plotting loop -- LEFT/MIDDLE/RIGHT columns.
# ============================================================
def generate_main_figures(all_results, timebounds, timepoints, category, output_dir=OUTPUT_DIR,
                           figure_configs=None, prefix=None, policy_palette=None):
    """
    figure_configs/prefix/policy_palette: optional overrides so this same
    three-column plotting code can serve a different policy set (e.g. the
    CH4/N2O sweep) without duplicating it. Defaults (None) reproduce the
    original behaviour exactly -- module-level `figure_configs`/
    `gas_palette` and the "ext_calibrated_{category}_" prefix.
    """
    os.makedirs(output_dir, exist_ok=True)
    if figure_configs is None:
        figure_configs = globals()["figure_configs"]
    if prefix is None:
        prefix = f"ext_calibrated_{category}_"
    if policy_palette is None:
        policy_palette = gas_palette
    tb_arr = np.asarray(timebounds)

    ref_idx = np.argmin(np.abs(timepoints - 2025.5))
    ref_values = {}
    for gas_key, _, result_key in gases:
        if gas_key == "CO2":
            em_ref = (all_results["regular"]["co2_ffi"] + all_results["regular"]["co2_afolu"])
        else:
            em_ref = all_results["regular"][result_key]
        ref_values[gas_key] = np.median(em_ref, axis=1)[ref_idx]

    t_idx = np.argmin(np.abs(timepoints - 2099.5))
    box_x = {"CO2": 2104, "CH4": 2111, "N2O": 2118, "Sulfur": 2125}
    box_w = 2.0

    for fig_cfg in figure_configs:
        scenario_keys = fig_cfg["scenario_keys"]
        n_rows = len(scenario_keys)

        tp_mask = (timepoints >= 2015) & (timepoints <= 2099.5)
        y_min_all, y_max_all = np.inf, -np.inf
        for scen_key_yc in scenario_keys.values():
            for gas_key_yc, _, result_key_yc in gases:
                if gas_key_yc == "CO2":
                    em_yc = (all_results[scen_key_yc]["co2_ffi"] + all_results[scen_key_yc]["co2_afolu"])
                else:
                    em_yc = all_results[scen_key_yc][result_key_yc]
                ref_yc = ref_values[gas_key_yc]
                if ref_yc == 0:
                    continue
                pct_yc = (em_yc[tp_mask, :] / ref_yc) * 100.0
                y_min_all = min(y_min_all, float(np.percentile(pct_yc, 5)))
                y_max_all = max(y_max_all, float(np.percentile(pct_yc, 95)))
        y_pad = (y_max_all - y_min_all) * 0.08
        y_min_all -= y_pad
        y_max_all += y_pad

        for show_ci in [False, True]:
            ci_tag = "with_CI" if show_ci else "no_CI"
            ci_title = "(with 95% CI across C6 scenarios)" if show_ci else "(median)"

            fig, ax = pl.subplots(
                n_rows, 3,
                figsize=(22, n_rows * 6),
                gridspec_kw={"wspace": 0.5, "hspace": 0.5},
            )
            if n_rows == 1:
                ax = ax[np.newaxis, :]

            # ---------------- LEFT COLUMN — emissions as % of 2025 level ----------------
            for i, (scen_label, scen_key) in enumerate(scenario_keys.items()):
                a = ax[i, 0]
                a.set_box_aspect(1)
                overrides = fig_cfg.get("color_overrides", {})
                palette = overrides.get(scen_key, policy_palette[scen_key])

                vspan = a.axvspan(2015, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
                vspan.set_gid("frame")

                for gas_key, gas_tex, result_key in gases:
                    color = palette[gas_key]
                    ref = ref_values[gas_key]

                    if gas_key == "CO2":
                        em = (all_results[scen_key]["co2_ffi"] + all_results[scen_key]["co2_afolu"])
                    else:
                        em = all_results[scen_key][result_key]

                    if ref == 0:
                        continue

                    pct = (em / ref) * 100.0
                    pct_med = np.median(pct, axis=1)

                    line, = a.plot(timepoints, pct_med, color=color, lw=2, label=gas_tex)
                    line.set_gid("data")

                    if show_ci:
                        fb = a.fill_between(
                            timepoints,
                            np.percentile(pct, 5, axis=1),
                            np.percentile(pct, 95, axis=1),
                            color=color, alpha=0.15, lw=0,
                        )
                        fb.set_gid("data")

                    pct_end = pct[t_idx, :]
                    x = box_x[gas_key]
                    p5_b, p95_b = np.percentile(pct_end, [5, 95])
                    p25_b, p75_b = np.percentile(pct_end, [25, 75])
                    mean_v = np.mean(pct_end)

                    bw_ln1, = a.plot([x, x], [p5_b, p95_b], color=color, lw=2, clip_on=False)
                    bw_fb = a.fill_betweenx([p25_b, p75_b], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
                    bw_ln2, = a.plot([x - box_w, x + box_w], [mean_v, mean_v], color="black", lw=2, clip_on=False)
                    bw_txt = a.text(x, p95_b + 2, gas_tex, ha="center", va="bottom", fontsize=10, color=color, clip_on=False)
                    for artist in (bw_ln1, bw_fb, bw_ln2, bw_txt):
                        artist.set_gid("data")

                hl1 = a.axhline(0, color="lightgrey", lw=0.9, ls="-", zorder=0)
                hl2 = a.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
                vl1 = a.axvline(2026.5, color="k", ls="--", lw=0.8)
                for artist in (hl1, hl2, vl1):
                    artist.set_gid("frame")
                a.set_xlim(2015, 2100)
                a.set_ylim(y_min_all, y_max_all)
                a.set_ylabel(f"{scen_label}\n% of 2025 emissions", fontsize=10)

                if i == 0:
                    a.set_title("Emissions (% of 2025 level)", fontsize=11)
                if i == n_rows - 1:
                    a.set_xlabel("Year")

                tag_frame(a)
                tag_ticktext(a)

            # ---------------- MIDDLE COLUMN — temperature ----------------
            for i, (scen_label, scen_key) in enumerate(scenario_keys.items()):
                a = ax[i, 1]
                a.set_box_aspect(1)
                temp = all_results[scen_key]["temp"]
                overrides = fig_cfg.get("color_overrides", {})
                color = overrides.get(scen_key, policy_palette[scen_key])["temp"]

                pre_mask = timebounds <= 2027
                post_mask = timebounds >= 2027

                p5 = np.percentile(temp, 5, axis=1)
                p16 = np.percentile(temp, 16, axis=1)
                p84 = np.percentile(temp, 84, axis=1)
                p95 = np.percentile(temp, 95, axis=1)
                median_temp = np.median(temp, axis=1)

                temp_fb1 = a.fill_between(timebounds[pre_mask], p5[pre_mask], p95[pre_mask], color="lightgrey", alpha=0.35, lw=0)
                temp_fb2 = a.fill_between(timebounds[pre_mask], p16[pre_mask], p84[pre_mask], color="grey", alpha=0.35, lw=0)
                temp_fb3 = a.fill_between(timebounds[post_mask], p5[post_mask], p95[post_mask], color=color, alpha=0.12, lw=0)
                temp_fb4 = a.fill_between(timebounds[post_mask], p16[post_mask], p84[post_mask], color=color, alpha=0.28, lw=0)
                temp_ln1, = a.plot(timebounds[pre_mask], median_temp[pre_mask], color="grey", lw=2)
                temp_ln2, = a.plot(timebounds[post_mask], median_temp[post_mask], color=color, lw=2)
                for artist in (temp_fb1, temp_fb2, temp_fb3, temp_fb4, temp_ln1, temp_ln2):
                    artist.set_gid("data")

                idx_2100 = np.argmin(np.abs(timebounds - 2100))
                temp_2100 = median_temp[idx_2100]

                temp_sc = a.scatter(2100, temp_2100, color=color, s=40, edgecolor="black", linewidth=0.5, zorder=5)
                temp_txt = a.text(2100, temp_2100, f" 2100:\n {temp_2100:.2f}°C", fontsize=8, ha="left", va="center")
                temp_sc.set_gid("data")
                temp_txt.set_gid("data")

                a.set_xlim(2015, PLOT_END_YEAR)
                a.set_ylim(0, 5)
                temp_hl = a.axhline(0, color="k", lw=0.5, ls=":")
                temp_vl = a.axvline(2026.5, color="k", ls="--", lw=0.8)
                temp_hl.set_gid("frame")
                temp_vl.set_gid("frame")
                a.set_ylabel(f"{scen_label}\nΔGMT (°C)", fontsize=10)

                if i == 0:
                    a.set_title("Temperature", fontsize=11)

                temp_arr = np.asarray(temp)
                ex_mask = (tb_arr >= 2026) & (tb_arr <= PLOT_END_YEAR)
                ex_years = tb_arr[ex_mask]
                ex_temp = temp_arr[ex_mask, :]

                prob_1p5 = np.mean(ex_temp > 1.5, axis=1) * 100
                prob_2p0 = np.mean(ex_temp > 2.0, axis=1) * 100

                axins = a.inset_axes([0.14, 0.63, 0.27, 0.27])
                axins.plot(ex_years, prob_1p5, color=color, lw=1.2, ls="-")
                axins.plot(ex_years, prob_2p0, color=color, lw=1.2, ls="--")

                axins.text(ex_years[-1] + 0.5, prob_1p5[-1], "1.5°C", fontsize=6, va="center", ha="left", color=color, clip_on=False)
                axins.text(ex_years[-1] + 0.5, prob_2p0[-1], "2°C", fontsize=6, va="center", ha="left", color=color, clip_on=False)

                axins.set_xlim(2026, PLOT_END_YEAR)
                axins.set_ylim(0, 100)
                axins.set_xticks([2026, PLOT_END_YEAR])
                axins.set_xticklabels(["2025", str(PLOT_END_YEAR)])
                axins.set_yticks([0, 50, 100])
                axins.axhline(50, color="gray", lw=0.5, ls=":")
                axins.tick_params(labelsize=5.5, pad=1)
                axins.set_ylabel("Exceed. prob. (%)", fontsize=5.5, labelpad=2)
                axins.patch.set_alpha(0.85)
                axins.set_gid("inset")

                if i == n_rows - 1:
                    a.set_xlabel("Year")

                tag_frame(a)
                tag_ticktext(a)

            # ---------------- RIGHT COLUMN — decadal warming bar charts ----------------
            for i, (scen_label, scen_key) in enumerate(scenario_keys.items()):
                a = ax[i, 2]
                a.set_box_aspect(1)
                temp = all_results[scen_key]["temp"]
                overrides = fig_cfg.get("color_overrides", {})
                color = overrides.get(scen_key, policy_palette[scen_key])["temp"]
                dark = darken_color(color)

                medians, err_lo_list, err_hi_list, period_labels = [], [], [], []

                for t_start, t_end, label in decadal_periods:
                    # Part A2: confirmed already lstsq_decadal_rate in the
                    # source (not endpoint differencing) -- no fix needed,
                    # kept as-is.
                    delta_T = lstsq_decadal_rate(temp, tb_arr, t_start, t_end)

                    med = np.median(delta_T)
                    p16 = np.percentile(delta_T, 16)
                    p84 = np.percentile(delta_T, 84)

                    period_labels.append(str(t_end))  # end year only (was e.g. "'15-'25"), per request
                    medians.append(med)
                    err_lo_list.append(med - p16)
                    err_hi_list.append(p84 - med)

                x_pos = np.arange(len(period_labels))

                bar_colors = ["#bdbdbd"] + [color] * (len(medians) - 1)
                bars = a.bar(x_pos, medians, color=bar_colors, alpha=0.85, width=0.6, zorder=3)
                for bar in bars:
                    bar.set_gid("data")

                eb1 = a.errorbar([x_pos[0]], [medians[0]], yerr=[[err_lo_list[0]], [err_hi_list[0]]],
                                  fmt='none', color="#636363", capsize=4, lw=1.5, zorder=4)
                eb2 = a.errorbar(x_pos[1:], medians[1:], yerr=[err_lo_list[1:], err_hi_list[1:]],
                                  fmt='none', color=dark, capsize=4, lw=1.5, zorder=4)
                tag_errorbar(eb1, "data")
                tag_errorbar(eb2, "data")

                dw_lo, dw_hi = fig_cfg["decadal_ylim"]
                dec_hl = a.axhline(0, color='lightgray', lw=0.9, zorder=0)
                dec_hl.set_gid("frame")
                a.set_xticks(x_pos)
                # Only every second bar gets a text label (still every bar
                # gets a tick mark) -- with just an end year per label now,
                # labelling all of them crowded the axis. Bigger font since
                # there's now room.
                shown_labels = [lbl if idx % 2 == 0 else "" for idx, lbl in enumerate(period_labels)]
                a.set_xticklabels(shown_labels, fontsize=10, rotation=0, ha="center")
                a.set_ylim(dw_lo, dw_hi)
                a.set_yticks(fig_cfg["decadal_yticks"])
                a.grid(axis='y', alpha=0.3, zorder=0)
                a.set_ylabel(f"{scen_label}\nΔGMT (°C)", fontsize=10)

                if i == 0:
                    a.set_title("Decadal Warming", fontsize=11)
                if i == n_rows - 1:
                    a.set_xlabel("Period")

                tag_frame(a)
                tag_ticktext(a)

            suptitle = fig.suptitle(
                f"{fig_cfg['title']} [{category}]\n"
                f"Emissions relative to 2025, temperature response, and decadal warming {ci_title}",
                fontsize=13, y=1.01,
            )
            fig.text(
                0.5, -0.01,
                "Emissions frozen at 2099.5 values from 2100 through 2300 (see script docstring). "
                "Bars from 2105 onward use 25-year windows, not 10-year.",
                ha="center", fontsize=8, color="#555555", style="italic",
            )
            suptitle.set_gid("ticktext")

            fname = os.path.join(output_dir, f"{prefix}complete_all{category}_{fig_cfg['tag']}_{ci_tag}.png")
            pl.savefig(fname, dpi=300, bbox_inches="tight")

            svg_fname = os.path.join(output_dir, f"{prefix}complete_all{category}_{fig_cfg['tag']}_{ci_tag}.svg")
            pl.savefig(svg_fname, format="svg", bbox_inches="tight")
            reorganize_svg_layers(svg_fname, layer_order=[
                ("frame", "Frames_Gridlines"),
                ("data", "Bars_Lines"),
                ("inset", "Insets"),
                ("ticktext", "Axis_Ticks_Text"),
            ])
            print(f"  Saved: {svg_fname} (layered: Frames_Gridlines / Bars_Lines / Insets / Axis_Ticks_Text)")

            if WAE_INTERACTIVE:
                pl.show()
            pl.close(fig)
            print(f"  Saved: {fname}")


# ============================================================
# LIFTED VERBATIM: Figures 4 & 5 -- decadal warming difference figures.
# ============================================================
def generate_decadal_diff_figures(all_results, timebounds, category, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    prefix = f"ext_calibrated_{category}_"
    tb_arr_diff = np.asarray(timebounds)

    # ---- Figure 4: CO2+SO2 minus Only CO2 ----
    diff_periods = decadal_periods
    diff_medians, diff_lo, diff_hi, period_labels_d = [], [], [], []
    for t_start, t_end, label in diff_periods:
        dT_only_co2 = lstsq_decadal_rate(all_results["only_CO2"]["temp"], tb_arr_diff, t_start, t_end)
        dT_co2_so2 = lstsq_decadal_rate(all_results["co2_and_so2"]["temp"], tb_arr_diff, t_start, t_end)
        diff = dT_co2_so2 - dT_only_co2
        med, p16, p84 = np.median(diff), np.percentile(diff, 16), np.percentile(diff, 84)
        diff_medians.append(med)
        diff_lo.append(med - p16)
        diff_hi.append(p84 - med)
        period_labels_d.append(label)

    x_d = np.arange(len(period_labels_d))
    bar_colors_d = ["#bdbdbd"] + ["#c2185b"] * (len(diff_medians) - 1)

    fig_d, ax_d = pl.subplots(figsize=(14, 5))
    diff_bars = ax_d.bar(x_d, diff_medians, color=bar_colors_d, alpha=0.85, width=0.6, zorder=3)
    for bar in diff_bars:
        bar.set_gid("data")
    diff_eb1 = ax_d.errorbar([x_d[0]], [diff_medians[0]], yerr=[[diff_lo[0]], [diff_hi[0]]],
                              fmt='none', color="#636363", capsize=4, lw=1.5, zorder=4)
    diff_eb2 = ax_d.errorbar(x_d[1:], diff_medians[1:], yerr=[diff_lo[1:], diff_hi[1:]],
                              fmt='none', color=darken_color("#c2185b"), capsize=4, lw=1.5, zorder=4)
    tag_errorbar(diff_eb1, "data")
    tag_errorbar(diff_eb2, "data")
    diff_hl = ax_d.axhline(0, color='lightgray', lw=0.9, zorder=0)
    diff_hl.set_gid("frame")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(period_labels_d, fontsize=9, rotation=45, ha="right")
    ax_d.set_ylabel("Δ Decadal warming (°C)\n[CO₂+SO₂] − [Only CO₂]", fontsize=10)
    ax_d.set_xlabel("Period", fontsize=10)
    ax_d.set_title(
        f"Difference in decadal warming: CO₂+SO₂ vs Only CO₂ [{category}]\n"
        "(positive = SO₂ adds warming relative to CO₂ alone)", fontsize=12,
    )
    ax_d.grid(axis='y', alpha=0.3, zorder=0)
    tag_frame(ax_d)
    tag_ticktext(ax_d)
    fig_d.text(0.5, -0.03,
               "Emissions frozen at 2099.5 values from 2100 through 2300 (see script docstring). "
               "Bars from 2105 onward use 25-year windows, not 10-year.",
               ha="center", fontsize=8, color="#555555", style="italic")

    _fname_d = os.path.join(output_dir, f"{prefix}complete_all{category}_decadal_diff_co2_so2.png")
    _svg_fname_d = os.path.join(output_dir, f"{prefix}complete_all{category}_decadal_diff_co2_so2.svg")
    pl.tight_layout()
    pl.savefig(_fname_d, dpi=300, bbox_inches="tight")
    pl.savefig(_svg_fname_d, format="svg", bbox_inches="tight")
    reorganize_svg_layers(_svg_fname_d, layer_order=[("frame", "Frames_Gridlines"), ("data", "Bars_Lines"), ("ticktext", "Axis_Ticks_Text")])
    print(f"  Saved: {_svg_fname_d} (layered)")
    if WAE_INTERACTIVE:
        pl.show()
    pl.close(fig_d)
    print(f"  Saved: {_fname_d}")

    # ---- Figure 5: Regular minus Zero CO2 ----
    diff_medians_r, diff_lo_r, diff_hi_r, period_labels_r = [], [], [], []
    for t_start, t_end, label in decadal_periods:
        dT_zero_co2 = lstsq_decadal_rate(all_results["zero_CO2"]["temp"], tb_arr_diff, t_start, t_end)
        dT_regular = lstsq_decadal_rate(all_results["regular"]["temp"], tb_arr_diff, t_start, t_end)
        diff = dT_regular - dT_zero_co2
        med, p16, p84 = np.median(diff), np.percentile(diff, 16), np.percentile(diff, 84)
        diff_medians_r.append(med)
        diff_lo_r.append(med - p16)
        diff_hi_r.append(p84 - med)
        period_labels_r.append(label)

    x_r = np.arange(len(period_labels_r))
    bar_colors_r = ["#bdbdbd"] + ["#08519c"] * (len(diff_medians_r) - 1)

    fig_r, ax_r = pl.subplots(figsize=(14, 5))
    diff_bars_r = ax_r.bar(x_r, diff_medians_r, color=bar_colors_r, alpha=0.85, width=0.6, zorder=3)
    for bar in diff_bars_r:
        bar.set_gid("data")
    diff_eb1_r = ax_r.errorbar([x_r[0]], [diff_medians_r[0]], yerr=[[diff_lo_r[0]], [diff_hi_r[0]]],
                                fmt='none', color="#636363", capsize=4, lw=1.5, zorder=4)
    diff_eb2_r = ax_r.errorbar(x_r[1:], diff_medians_r[1:], yerr=[diff_lo_r[1:], diff_hi_r[1:]],
                                fmt='none', color=darken_color("#08519c"), capsize=4, lw=1.5, zorder=4)
    tag_errorbar(diff_eb1_r, "data")
    tag_errorbar(diff_eb2_r, "data")
    diff_hl_r = ax_r.axhline(0, color='lightgray', lw=0.9, zorder=0)
    diff_hl_r.set_gid("frame")
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(period_labels_r, fontsize=9, rotation=45, ha="right")
    ax_r.set_ylabel("Δ Decadal warming (°C)\n[Regular] − [Zero CO2]", fontsize=10)
    ax_r.set_xlabel("Period", fontsize=10)
    ax_r.set_title(
        f"Difference in decadal warming: Regular vs Zero CO2 [{category}]\n"
        "(paired per scenario+config; positive = CO2 adds warming relative to its removal)", fontsize=12,
    )
    ax_r.grid(axis='y', alpha=0.3, zorder=0)
    tag_frame(ax_r)
    tag_ticktext(ax_r)
    fig_r.text(0.5, -0.03,
               "Emissions frozen at 2099.5 values from 2100 through 2300 (see script docstring). "
               "Bars from 2105 onward use 25-year windows, not 10-year.",
               ha="center", fontsize=8, color="#555555", style="italic")

    _fname_r = os.path.join(output_dir, f"{prefix}complete_all{category}_decadal_diff_regular_zeroco2.png")
    _svg_fname_r = os.path.join(output_dir, f"{prefix}complete_all{category}_decadal_diff_regular_zeroco2.svg")
    pl.tight_layout()
    pl.savefig(_fname_r, dpi=300, bbox_inches="tight")
    pl.savefig(_svg_fname_r, format="svg", bbox_inches="tight")
    reorganize_svg_layers(_svg_fname_r, layer_order=[("frame", "Frames_Gridlines"), ("data", "Bars_Lines"), ("ticktext", "Axis_Ticks_Text")])
    print(f"  Saved: {_svg_fname_r} (layered)")
    if WAE_INTERACTIVE:
        pl.show()
    pl.close(fig_r)
    print(f"  Saved: {_fname_r}")


# ============================================================
# NEW (Part C1): the envelope figure -- median-only, one line per
# category, sequential colour ramp by mitigation depth (C1=deepest -> C8
# =shallowest).
# ============================================================
def generate_envelope_figure(categories=ALL_CATEGORIES, policy="regular",
                              raw_dir=RAW_OUTPUT_DIR, output_dir=OUTPUT_DIR,
                              ylim_em=None, ylim_temp=None, fname_suffix="",
                              prefix=None):
    """
    ylim_em / ylim_temp: optional (lo, hi) tuples. When given, both panels
    use these fixed limits instead of matplotlib's per-figure autoscale --
    for making a set of these figures (e.g. one per policy) visually
    comparable to each other. Default (None) is unchanged autoscale
    behaviour, so existing callers/output are untouched.
    fname_suffix: inserted before ".png", e.g. "_fixed_axis".
    prefix: raw_output filename prefix (e.g. "ext_calibrated_"). Default
    (None) auto-resolves via ENVELOPE_PREFIX_OVERRIDES -- "ch4n2o_calibrated_"
    for zero_CH4/zero_CH4_N2O (those two only exist under the ch4n2o sweep),
    "ext_calibrated_" (unchanged) for every other policy -- so existing
    callers that never passed prefix keep loading exactly the same files.
    """
    os.makedirs(output_dir, exist_ok=True)
    if prefix is None:
        prefix = ENVELOPE_PREFIX_OVERRIDES.get(policy, "ext_calibrated_")
    cmap = pl.get_cmap("viridis")
    colors = {cat: cmap(i / (len(categories) - 1)) for i, cat in enumerate(categories)}

    fig, (ax_em, ax_temp) = pl.subplots(1, 2, figsize=(16, 7))

    for cat in categories:
        path = os.path.join(raw_dir, f"{prefix}{cat}_{policy}_raw.npz")
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found -- skipping {cat} in envelope figure.")
            continue
        d = np.load(path)
        timebounds = d["timebounds"].astype(float)
        timepoints = d["timepoints"].astype(float)
        n_tb = d["temperature"].shape[0]
        n_tp = d["co2_ffi"].shape[0]
        temp = d["temperature"].reshape(n_tb, -1).astype(np.float64)
        co2_total = (d["co2_ffi"].reshape(n_tp, -1) + d["co2_afolu"].reshape(n_tp, -1)).astype(np.float64)

        em_mask = (timepoints >= 2015) & (timepoints <= PLOT_END_YEAR)
        tb_mask = (timebounds >= 2015) & (timebounds <= PLOT_END_YEAR)

        ax_em.plot(timepoints[em_mask], np.median(co2_total[em_mask, :], axis=1),
                   color=colors[cat], lw=2, label=cat)
        ax_temp.plot(timebounds[tb_mask], np.median(temp[tb_mask, :], axis=1),
                     color=colors[cat], lw=2, label=cat)

    ax_em.axhline(0, color='lightgray', lw=0.9, zorder=0)
    ax_em.set_xlabel("Year")
    ax_em.set_ylabel("Total CO$_2$ emissions (GtCO$_2$/yr)")
    ax_em.set_title(f"Panel A: CO$_2$ emissions, {policy} policy")
    ax_em.legend(fontsize=8, ncol=2, title="Category (C1=deepest)")
    if ylim_em is not None:
        ax_em.set_ylim(*ylim_em)

    ax_temp.axhline(0, color='k', lw=0.5, ls=':')
    ax_temp.set_xlabel("Year")
    ax_temp.set_ylabel("ΔGMT (°C)")
    ax_temp.set_title(f"Panel B: Temperature, {policy} policy")
    ax_temp.legend(fontsize=8, ncol=2, title="Category (C1=deepest)")
    if ylim_temp is not None:
        ax_temp.set_ylim(*ylim_temp)

    axis_note = " (fixed axes -- comparable across policies)" if (ylim_em is not None or ylim_temp is not None) else ""
    fig.suptitle(
        f"C1-C8 Scenario Envelope, {policy} policy (median only, no uncertainty bands){axis_note}\n"
        f"2015-{PLOT_END_YEAR}",
        fontsize=13,
    )
    pl.tight_layout()

    fname = os.path.join(output_dir, f"envelope_c1c8_{policy}{fname_suffix}.png")
    pl.savefig(fname, dpi=300, bbox_inches="tight")
    if WAE_INTERACTIVE:
        pl.show()
    pl.close(fig)
    print(f"  Saved: {fname}")


# Policies requested for the envelope figure alongside "regular": the same
# panel-A/panel-B layout as envelope_c1c8_regular.png, one png per policy
# (not a merged one) -- exactly generate_envelope_figure's own output,
# just looped. Excludes 'zero_CO2_frozen_nonCO2' (not asked for here);
# add it to this list if a 7th envelope is ever wanted -- no other change
# needed, generate_envelope_figure is already fully policy-parameterized.
ENVELOPE_POLICIES = [
    "regular", "zero_CO2", "only_CO2", "zero_fossil_energy", "only_fossil", "co2_and_so2",
]

# ------------------------------------------------------------
# NEW (CH4/N2O envelope): zero_CH4 and zero_CH4_N2O (the ch4n2o sweep's two
# non-CO2 counterfactuals -- see CH4N2O_POLICIES above) only exist under the
# ch4n2o_calibrated_ prefix, not ext_calibrated_ (they were never run as
# part of the production sweep). ENVELOPE_PREFIX_OVERRIDES lets
# generate_envelope_figure / compute_global_envelope_ylims pick the right
# file for each policy automatically, so the two can simply be added
# alongside ENVELOPE_POLICIES anywhere a list of envelope policies is built
# (e.g. ENVELOPE_POLICIES_WITH_CH4N2O below) without threading a separate
# prefix argument through every call site.
# ------------------------------------------------------------
CH4N2O_ENVELOPE_POLICIES = ["zero_CH4", "zero_CH4_N2O"]
ENVELOPE_PREFIX_OVERRIDES = {p: "ch4n2o_calibrated_" for p in CH4N2O_ENVELOPE_POLICIES}
ENVELOPE_POLICIES_WITH_CH4N2O = ENVELOPE_POLICIES + CH4N2O_ENVELOPE_POLICIES


def generate_all_envelope_figures(policies=ENVELOPE_POLICIES, categories=ALL_CATEGORIES,
                                   raw_dir=RAW_OUTPUT_DIR, output_dir=OUTPUT_DIR):
    """Thin loop over generate_envelope_figure -- one call per policy, one
    PNG per policy (envelope_c1c8_<policy>.png), same figure as
    envelope_c1c8_regular.png just with a different policy's raw_output
    loaded. No new plotting logic here."""
    for policy in policies:
        print(f"\nGenerating envelope figure (policy={policy})...")
        generate_envelope_figure(categories=categories, policy=policy, raw_dir=raw_dir, output_dir=output_dir)


def compute_global_envelope_ylims(policies=ENVELOPE_POLICIES, categories=ALL_CATEGORIES,
                                   raw_dir=RAW_OUTPUT_DIR, pad_frac=0.05):
    """
    Scan every (policy, category) combination's median CO2-emissions and
    median-temperature lines (exactly what generate_envelope_figure plots
    -- no CI bands in this figure, so only the median line's own range
    matters) over 2015-PLOT_END_YEAR, and return (ylim_em, ylim_temp)
    covering the min/max across ALL of them, with pad_frac headroom on
    each side. Used so every policy's envelope figure can share one
    y-axis and be visually comparable.
    """
    em_min, em_max = np.inf, -np.inf
    temp_min, temp_max = np.inf, -np.inf

    for policy in policies:
        prefix = ENVELOPE_PREFIX_OVERRIDES.get(policy, "ext_calibrated_")
        for cat in categories:
            path = os.path.join(raw_dir, f"{prefix}{cat}_{policy}_raw.npz")
            if not os.path.exists(path):
                continue
            d = np.load(path)
            timebounds = d["timebounds"].astype(float)
            timepoints = d["timepoints"].astype(float)
            n_tb = d["temperature"].shape[0]
            n_tp = d["co2_ffi"].shape[0]
            temp = d["temperature"].reshape(n_tb, -1).astype(np.float64)
            co2_total = (d["co2_ffi"].reshape(n_tp, -1) + d["co2_afolu"].reshape(n_tp, -1)).astype(np.float64)

            em_mask = (timepoints >= 2015) & (timepoints <= PLOT_END_YEAR)
            tb_mask = (timebounds >= 2015) & (timebounds <= PLOT_END_YEAR)

            em_med = np.median(co2_total[em_mask, :], axis=1)
            temp_med = np.median(temp[tb_mask, :], axis=1)

            em_min = min(em_min, float(em_med.min()))
            em_max = max(em_max, float(em_med.max()))
            temp_min = min(temp_min, float(temp_med.min()))
            temp_max = max(temp_max, float(temp_med.max()))

    em_pad = (em_max - em_min) * pad_frac
    temp_pad = (temp_max - temp_min) * pad_frac
    ylim_em = (em_min - em_pad, em_max + em_pad)
    ylim_temp = (temp_min - temp_pad, temp_max + temp_pad)
    print(f"  Global envelope y-limits: emissions={tuple(round(v, 1) for v in ylim_em)} GtCO2/yr, "
          f"temperature={tuple(round(v, 2) for v in ylim_temp)} degC "
          f"(scanned {len(policies)} policies x {len(categories)} categories).")
    return ylim_em, ylim_temp


def generate_all_envelope_figures_fixed_axis(policies=ENVELOPE_POLICIES, categories=ALL_CATEGORIES,
                                              raw_dir=RAW_OUTPUT_DIR, output_dir=OUTPUT_DIR):
    """Same figures as generate_all_envelope_figures(), but every policy
    shares one pair of y-axis limits (computed once, across all policies
    and categories) so the set is directly visually comparable -- saved
    as envelope_c1c8_<policy>_fixed_axis.png, alongside (not replacing)
    the original independently-scaled envelope_c1c8_<policy>.png."""
    ylim_em, ylim_temp = compute_global_envelope_ylims(policies=policies, categories=categories, raw_dir=raw_dir)
    for policy in policies:
        print(f"\nGenerating fixed-axis envelope figure (policy={policy})...")
        generate_envelope_figure(
            categories=categories, policy=policy, raw_dir=raw_dir, output_dir=output_dir,
            ylim_em=ylim_em, ylim_temp=ylim_temp, fname_suffix="_fixed_axis",
        )


# ============================================================
# NEW (Part C2): depth-dependence figure. x-axis: median 2100 total CO2
# emissions per category, Regular policy (a continuous physical measure
# of mitigation depth -- NOT the C1..C8 label itself, since AR6 categories
# aren't a clean depth ordering). y-axis: degC, four paired-difference
# series at 2100, using the SAME "paired per (scenario,config) column,
# temperature at 2100" convention already established in
# ext_calibrated_summary_stats.csv's diff_* rows (confirmed by inspecting
# that file: e.g. diff_regular_minus_zero_CO2 is metric='paired_diff_2100').
# ============================================================
def generate_depth_dependence_figure(categories=ALL_CATEGORIES,
                                      raw_dir=RAW_OUTPUT_DIR, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    depth_x = {}
    series = {
        "CO2 contribution\n(Regular − Zero CO2)":            {},
        "Non-CO2 net contribution\n(Regular − Only CO2)":     {},
        "SO2 cooling alone\n(Only CO2 − CO2+SO2)":            {},
        "7th-arm sign flip\n(Zero CO2 − Zero CO2 frozen)":    {},
    }

    for cat in categories:
        all_results, timebounds, timepoints, _, _ = load_category(
            cat, raw_dir=raw_dir,
            policies=["regular", "zero_CO2", "only_CO2", "co2_and_so2", "zero_CO2_frozen_nonCO2"],
        )
        idx_2100_tp = np.argmin(np.abs(timepoints - 2099.5))
        idx_2100_tb = np.argmin(np.abs(timebounds - 2100))

        co2_2100 = (all_results["regular"]["co2_ffi"][idx_2100_tp, :]
                    + all_results["regular"]["co2_afolu"][idx_2100_tp, :])
        depth_x[cat] = float(np.median(co2_2100))

        def paired_diff_2100(pol_a, pol_b):
            ta = all_results[pol_a]["temp"][idx_2100_tb, :]
            tb = all_results[pol_b]["temp"][idx_2100_tb, :]
            return float(np.median(ta - tb))

        series["CO2 contribution\n(Regular − Zero CO2)"][cat] = paired_diff_2100("regular", "zero_CO2")
        series["Non-CO2 net contribution\n(Regular − Only CO2)"][cat] = paired_diff_2100("regular", "only_CO2")
        series["SO2 cooling alone\n(Only CO2 − CO2+SO2)"][cat] = paired_diff_2100("only_CO2", "co2_and_so2")
        series["7th-arm sign flip\n(Zero CO2 − Zero CO2 frozen)"][cat] = paired_diff_2100("zero_CO2", "zero_CO2_frozen_nonCO2")

    # Sort categories by the physical depth measure (not by C-label order)
    # for the connecting line, since the x-axis is continuous.
    cats_sorted = sorted(categories, key=lambda c: depth_x[c])
    x_vals = [depth_x[c] for c in cats_sorted]

    fig, ax = pl.subplots(figsize=(11, 7))
    colors4 = ["#08519c", "#31a354", "#c2185b", "#795548"]

    crossing_report = None
    for (label, vals), color in zip(series.items(), colors4):
        y_vals = [vals[c] for c in cats_sorted]
        ax.plot(x_vals, y_vals, marker="o", color=color, lw=2, label=label.replace("\n", " "))
        for c, x, y in zip(cats_sorted, x_vals, y_vals):
            ax.annotate(c, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)

        if "7th-arm" in label:
            # Find the zero-crossing between adjacent (sorted-by-depth)
            # points, if any.
            for j in range(len(y_vals) - 1):
                if (y_vals[j] <= 0 <= y_vals[j + 1]) or (y_vals[j] >= 0 >= y_vals[j + 1]):
                    if y_vals[j] == y_vals[j + 1]:
                        continue
                    frac = -y_vals[j] / (y_vals[j + 1] - y_vals[j])
                    x_cross = x_vals[j] + frac * (x_vals[j + 1] - x_vals[j])
                    crossing_report = (cats_sorted[j], cats_sorted[j + 1], x_cross)
                    ax.scatter([x_cross], [0], color="black", zorder=6, s=60, marker="X")
                    ax.annotate(
                        f"crossing:\n{cats_sorted[j]}–{cats_sorted[j+1]}",
                        (x_cross, 0), textcoords="offset points", xytext=(8, -18),
                        fontsize=8, fontweight="bold", color="black",
                    )

    ax.axhline(0, color="lightgray", lw=1.0, zorder=0)
    ax.set_xlabel("Median 2100 total CO$_2$ emissions, Regular policy (GtCO$_2$/yr)\n"
                  "[physical mitigation-depth measure -- NOT the C1..C8 label]")
    ax.set_ylabel("Paired-difference warming at 2100 (°C)\n(median, paired per scenario+config)")
    ax.set_title("Depth-Dependence of the CO2/Non-CO2/SO2/7th-Arm Decomposition")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    pl.tight_layout()
    fname = os.path.join(output_dir, "depth_dependence_c1c8.png")
    pl.savefig(fname, dpi=300, bbox_inches="tight")
    if WAE_INTERACTIVE:
        pl.show()
    pl.close(fig)
    print(f"  Saved: {fname}")

    # ---- console report: monotonicity + crossing point ----
    print("\n" + "=" * 60)
    print("PART C2 REPORT")
    print("=" * 60)
    print(f"Categories sorted by depth measure (median 2100 CO2, Regular, GtCO2/yr):")
    for c in cats_sorted:
        print(f"  {c}: {depth_x[c]:.1f}")

    for label, vals in series.items():
        y_vals = [vals[c] for c in cats_sorted]
        diffs = np.diff(y_vals)
        monotonic = np.all(diffs >= 0) or np.all(diffs <= 0)
        direction = "non-decreasing" if np.all(diffs >= 0) else ("non-increasing" if np.all(diffs <= 0) else "NON-MONOTONIC")
        print(f"\n{label.replace(chr(10), ' ')}:")
        print(f"  values (by increasing depth-measure): {[round(v, 3) for v in y_vals]}")
        print(f"  {'Monotonic' if monotonic else 'NOT monotonic'} ({direction})")

    if crossing_report:
        c_lo, c_hi, x_cross = crossing_report
        print(f"\n7th-arm sign-flip zero crossing: between {c_lo} and {c_hi} "
              f"(interpolated x = {x_cross:.1f} GtCO2/yr median-2100-emissions).")
    else:
        print("\n7th-arm sign-flip series does NOT cross zero across the sampled categories "
              "(report this plainly -- it means the sign flip described in the task prompt "
              "either doesn't occur within C1-C8's range, or occurs at one end / is already "
              "one consistent sign throughout; see the printed values above).")

    return depth_x, series, crossing_report


# ============================================================
# NEW (Part B3): numerical verification against the pre-existing
# ext_calibrated_summary_stats.csv, computed from raw_output/C6 arrays
# using code fully independent of load_category()/generate_main_figures()
# above -- this is the part that actually tests "is the standalone script
# loading/slicing the array correctly," not just "does it match an old
# CSV from a different run" (see report re: date mismatch between this
# CSV, Aug 14, and raw_output/'s C6 files, Aug 18).
# ============================================================
def verify_c6(raw_dir=RAW_OUTPUT_DIR, csv_path=os.path.join(FOLDERNAME, "ext_calibrated_summary_stats.csv")):
    print("\n" + "=" * 60)
    print("PART B3 VERIFICATION (C6)")
    print("=" * 60)

    # ---- Step 1: independent ground-truth computation straight off the npz files ----
    path = os.path.join(raw_dir, "ext_calibrated_C6_regular_raw.npz")
    d = np.load(path)
    tb = d["timebounds"].astype(float)
    n_tb = d["temperature"].shape[0]
    temp_gt = d["temperature"].reshape(n_tb, -1).astype(np.float64)

    gt_stats = {}
    for year in (2100, 2200, 2300):
        idx = np.argmin(np.abs(tb - year))
        col = temp_gt[idx, :]
        gt_stats[year] = {
            "median": float(np.median(col)),
            "p5": float(np.percentile(col, 5)), "p95": float(np.percentile(col, 95)),
            "p16": float(np.percentile(col, 16)), "p84": float(np.percentile(col, 84)),
        }
    ex_mask = (tb >= 2026) & (tb <= 2100)
    p_1p5 = float(np.mean(temp_gt[np.argmin(np.abs(tb - 2100)), :] > 1.5) * 100)
    p_2p0 = float(np.mean(temp_gt[np.argmin(np.abs(tb - 2100)), :] > 2.0) * 100)
    gt_decadal = {}
    for t_start, t_end, label in decadal_periods:
        rate = lstsq_decadal_rate(temp_gt, tb, t_start, t_end)
        gt_decadal[label] = float(np.median(rate))

    # ---- Step 2: same computation via load_category() (what figures_from_raw.py actually uses) ----
    all_results, timebounds2, timepoints2, _, _ = load_category("C6", raw_dir=raw_dir, policies=["regular"])
    temp_loader = all_results["regular"]["temp"]
    loader_stats = {}
    for year in (2100, 2200, 2300):
        idx = np.argmin(np.abs(timebounds2 - year))
        col = temp_loader[idx, :]
        loader_stats[year] = {
            "median": float(np.median(col)),
            "p5": float(np.percentile(col, 5)), "p95": float(np.percentile(col, 95)),
            "p16": float(np.percentile(col, 16)), "p84": float(np.percentile(col, 84)),
        }

    print("\n--- Check 1: load_category() vs independent ground-truth read of the SAME npz ---")
    max_diff_internal = 0.0
    for year in (2100, 2200, 2300):
        for k in ("median", "p5", "p95", "p16", "p84"):
            diff = abs(gt_stats[year][k] - loader_stats[year][k])
            max_diff_internal = max(max_diff_internal, diff)
    print(f"  Max abs diff (loader vs direct npz read, all years/percentiles): {max_diff_internal:.3e}")
    print(f"  {'PASS (<1e-6)' if max_diff_internal < 1e-6 else 'FAIL -- loader mismatch, investigate'}")

    # ---- Step 3: compare against the existing CSV (context, not a loader-correctness test) ----
    if not os.path.exists(csv_path):
        print(f"\n--- Check 2: comparison against {csv_path} ---")
        print("  File not found -- skipping this check.")
        return

    df = pd.read_csv(csv_path)
    print(f"\n--- Check 2: ground-truth (raw_output/, Aug 18 cluster sweep) vs "
          f"{os.path.basename(csv_path)} (Aug 14 local run -- A DIFFERENT RUN, see report) ---")
    max_diff_csv = 0.0
    for year in (2100, 2200, 2300):
        row = df[(df.policy == "Regular") & (df.metric == "temperature") & (df.period == str(year))]
        if row.empty:
            print(f"  {year}: no matching row in CSV, skipping")
            continue
        row = row.iloc[0]
        for k, col in (("median", "median"), ("p5", "p5"), ("p95", "p95"), ("p16", "p16"), ("p84", "p84")):
            diff = abs(gt_stats[year][k] - float(row[col]))
            max_diff_csv = max(max_diff_csv, diff)
            print(f"  {year} {k}: ground_truth={gt_stats[year][k]:.4f}  csv={float(row[col]):.4f}  diff={diff:.4f}")

    print(f"\n  Max abs diff (ground-truth vs CSV): {max_diff_csv:.4f}")
    if max_diff_csv < 1e-6:
        print("  Agrees to floating-point tolerance.")
    else:
        print("  DOES NOT agree to floating-point tolerance. Per the report: this CSV "
              "(raw_output_other/, Aug 14) and raw_output/ext_calibrated_C6_*.npz (Aug 18) "
              "are two DIFFERENT runs, not the same run loaded two ways -- a difference here "
              "is not evidence of a loading bug in this script (Check 1 above already isolates "
              "that question and passed). It means the two runs' outputs genuinely differ, "
              "which is a separate thing worth knowing about, not this script's correctness.")

    print(f"\nDecadal rates (ground-truth, Regular, first 5 periods): "
          f"{[(k, round(v, 4)) for k, v in list(gt_decadal.items())[:5]]}")
    print(f"Exceedance at 2100: P(>1.5C)={p_1p5:.1f}%  P(>2.0C)={p_2p0:.1f}%")


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone figure generator, loads from raw_output/*.npz.")
    parser.add_argument("--category", default="C6", choices=ALL_CATEGORIES, help="Category for main/diff figures.")
    parser.add_argument("--figures", default="main,diff",
                         help="Comma-separated: main,diff,envelope,envelope_fixed,depth (default: main,diff)")
    parser.add_argument("--policy", default="regular",
                         help="Policy for --figures envelope: a single policy name (default: regular), "
                              "a comma-separated list, or 'all' for ENVELOPE_POLICIES_WITH_CH4N2O "
                              "(regular, zero_CO2, only_CO2, zero_fossil_energy, only_fossil, co2_and_so2, "
                              "zero_CH4, zero_CH4_N2O -- the last two auto-load from the ch4n2o sweep's "
                              "raw_output prefix, no --sweep flag needed).")
    parser.add_argument("--raw-dir", default=RAW_OUTPUT_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--verify", action="store_true", help="Run Part B3 numerical verification for C6 and exit.")
    parser.add_argument("--sweep", default="production", choices=["production", "ch4n2o", "cummins"],
                         help="Which sweep's raw_output/ prefix + policy set to load "
                              "(default: production, i.e. ext_calibrated_ / 7 policies -- "
                              "unchanged from before this flag existed). 'main'/'diff' figures "
                              "are production-only (figure_configs hardcodes production policy "
                              "names) and are skipped with a message under --sweep ch4n2o rather "
                              "than crashing; see ch4n2o_figures.py for that sweep's own figures. "
                              "'cummins' (66-member Cummins EBM3 ensemble, vs. the 841-member "
                              "calibrated-constrained ensemble everything else here uses) shares "
                              "the production policy set/figure_configs, but only exists for "
                              "category=C6.")
    args = parser.parse_args()

    if args.verify:
        verify_c6(raw_dir=args.raw_dir)
        raise SystemExit(0)

    requested = set(x.strip() for x in args.figures.split(","))

    # "diff" (Figures 4/5, the standalone decadal-diff comparison charts)
    # hardcodes 'only_CO2'/'co2_and_so2'/'zero_CO2'/'regular' policy keys
    # and isn't part of what Part 3 asked adapted -- still guarded/skipped
    # for non-production sweeps. "main" (the three-column figure) now IS
    # adapted below via figure_configs_ch4n2o / a ch4n2o-specific prefix /
    # policy_palette, so it's no longer blanket-skipped.
    if "diff" in requested and args.sweep != "production":
        print(f"\n'diff' figures (Figures 4/5) hardcode production-sweep policy names and "
              f"were not adapted for --sweep {args.sweep!r}. Skipping rather than crashing.")
        requested -= {"diff"}

    if "main" in requested or "diff" in requested:
        print(f"Loading category {args.category} from {args.raw_dir} (sweep={args.sweep})...")
        all_results, timebounds, timepoints, scenario_ids, config_ids = load_category(
            args.category, raw_dir=args.raw_dir, sweep=args.sweep
        )
        print(f"  Loaded {len(scenario_ids)} scenarios x {len(config_ids)} configs "
              f"x {len(timebounds)} timebounds, {len(SWEEP_POLICIES[args.sweep])} policies.")

    if "main" in requested:
        print(f"\nGenerating main figures for {args.category} (sweep={args.sweep})...")
        if args.sweep == "ch4n2o":
            generate_main_figures(
                all_results, timebounds, timepoints, args.category, output_dir=args.output_dir,
                figure_configs=figure_configs_ch4n2o, prefix=f"ch4n2o_calibrated_{args.category}_",
            )
        elif args.sweep == "cummins":
            # Same policy set/figure_configs as production (default figure_configs
            # and gas_palette both apply unchanged) -- only the output prefix
            # differs, matching the existing ext_cummins_c6_complete_allC6_*
            # filenames already on disk from cummins_c6_sweep.py's own run
            # (lowercase 'c6' baked into the prefix, since this sweep is
            # C6-only -- load_category already enforces that above).
            generate_main_figures(
                all_results, timebounds, timepoints, args.category, output_dir=args.output_dir,
                prefix="ext_cummins_c6_",
            )
        else:
            generate_main_figures(all_results, timebounds, timepoints, args.category, output_dir=args.output_dir)

    if "diff" in requested:
        print(f"\nGenerating decadal-diff figures for {args.category}...")
        generate_decadal_diff_figures(all_results, timebounds, args.category, output_dir=args.output_dir)

    if "envelope" in requested:
        # --policy accepts a single policy name (default), a comma-separated
        # list, or "all" (== ENVELOPE_POLICIES_WITH_CH4N2O: the 6 production
        # policies plus zero_CH4/zero_CH4_N2O) -- one PNG per policy either
        # way, same figure as envelope_c1c8_regular.png. zero_CH4 and
        # zero_CH4_N2O auto-load from the ch4n2o sweep's raw_output prefix
        # (ENVELOPE_PREFIX_OVERRIDES, resolved inside generate_envelope_figure)
        # -- no --sweep flag needed here.
        if args.policy == "all":
            generate_all_envelope_figures(
                policies=ENVELOPE_POLICIES_WITH_CH4N2O, raw_dir=args.raw_dir, output_dir=args.output_dir,
            )
        elif "," in args.policy:
            generate_all_envelope_figures(
                policies=[p.strip() for p in args.policy.split(",")],
                raw_dir=args.raw_dir, output_dir=args.output_dir,
            )
        else:
            print(f"\nGenerating envelope figure (policy={args.policy})...")
            generate_envelope_figure(policy=args.policy, raw_dir=args.raw_dir, output_dir=args.output_dir)

    if "envelope_fixed" in requested:
        # The point of this variant is comparing MULTIPLE policies against
        # one shared axis, so unlike plain "envelope", a bare --policy
        # (its default is the single value "regular") doesn't narrow this
        # down to one policy -- it's treated the same as "all": every
        # policy in ENVELOPE_POLICIES_WITH_CH4N2O (the original six plus
        # zero_CH4/zero_CH4_N2O). Only an explicit comma-separated --policy
        # list narrows the set (and the shared axis is computed across just
        # that narrowed set, not the full eight). Including zero_CH4/
        # zero_CH4_N2O in the default set means the shared y-axis limits are
        # computed across ALL eight policies together, so their
        # _fixed_axis.png files land on the EXACT SAME scale as the other
        # six's -- not a separately-scoped scale just for these two.
        if "," in args.policy:
            policies = [p.strip() for p in args.policy.split(",")]
        else:
            policies = ENVELOPE_POLICIES_WITH_CH4N2O
        generate_all_envelope_figures_fixed_axis(policies=policies, raw_dir=args.raw_dir, output_dir=args.output_dir)

    if "depth" in requested:
        print("\nGenerating depth-dependence figure...")
        generate_depth_dependence_figure(raw_dir=args.raw_dir, output_dir=args.output_dir)
