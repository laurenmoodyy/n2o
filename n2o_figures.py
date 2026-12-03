"""
n2o_figures.py -- two sanity-check figures for the N2O pathway sweep
(N2O_scenario_exploration.py). Does NOT re-run FaIR and does NOT modify
N2O_scenario_exploration.py / wholesale_allc6_extension.py / ch4n2o_sweep.py.

Figure 1 -- AR6 driving-scenario emissions (CO2 [FFI+AFOLU], CH4, N2O, %
of 2025 level), C1/C3/C6, one row of 3 panels. Built from the raw AR6
database via the SAME common_scenarios filtering N2O_scenario_exploration.py
uses to select each category's scenarios -- NOT from sweep output, so this
can (and does, see report) run before the sweep finishes. No policy
divergence here: identical across all five N2O arms before policy_start.

Getting three categories' filtered AR6 dataframes without re-running FaIR:
N2O_scenario_exploration.py resolves SCENARIO_CATEGORY once, at import time,
from an env var/CLI flag, and does all its AR6 loading/filtering as
top-level module code that runs on import -- BEFORE its `if __name__ ==
"__main__":` guard, which is where the actual sweep (FaIR run) lives and
which only fires when the file is run directly, never on import. So
`import N2O_scenario_exploration` loads exactly the filtered
ar6_co2_total/ar6_ch4_total/ar6_n2o_total dataframes this figure needs, and
never touches FaIR (same technique already used elsewhere in this project,
e.g. ch4_n2o_interaction_check.py). Each of the 3 categories needs its own
subprocess (a plain in-process import only ever executes a module's
top-level code once; reload() would work too, but a subprocess also keeps
each category's ~340MB-database-read intermediate state from piling up in
one process across all three loads).

Figure 2 -- the five N2O policy arms (ar6, zero_N2O, ambitious_mitigation,
2026_frozen, increasing), one row per category x 3 columns (N2O emissions
/ temperature / Delta-warming-attributable-to-N2O), from
raw_output/n2o_calibrated_{cat}_{policy}_raw.npz. Only categories with all
5 policy files present get a row; the others are named in the caption and
in a printed message (was: a fixed 3-row grid with a whole row of "sweep
not complete yet" placeholders). Colours/labels/styles come from
figure_style.py so the arms match every other figure; the reference arm
is a thin black dashed line, not a 6th colour. Column 2 carries a
post-2026 zoom inset because at full scale the arms sit within ~0.1 degC
of each other. Y-axis is shared down each column (sharey="col").

Delta-warming column: T_arm(t) - T_ar6(t) computed PER (scenario, config)
COLUMN FIRST (paired difference, using each file's own scenario_ids/
config_ids to confirm the columns really do line up before subtracting),
THEN the median of that per-column distribution is plotted -- NOT
median(T_arm) - median(T_ar6), which is a different (and here wrong)
quantity, exactly as established for the threshold-crossing-delay analysis
elsewhere in this project.
"""
import os
import sys
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs  # shared colours + matplotlib defaults for every figure

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
fs.apply_rcparams()
RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
OUT_DIR = os.path.join(FOLDERNAME, "figures_n2o")
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = ["C1", "C3", "C6"]
# Order matters only for legend / draw order now: reference first, then
# blue -> red by N2O amount (see figure_style.POLICY_ORDER).
POLICIES = ["ar6", "zero_N2O", "ambitious_mitigation", "2026_frozen", "increasing"]
DELTA_POLICIES = ["zero_N2O", "ambitious_mitigation", "2026_frozen", "increasing"]  # ar6 is the baseline, not a 5th line

# Colours, labels and line styles all come from the shared module now, so
# "Zero N2O" is the same blue here as in every other figure. The old neon
# set that used to live here is gone -- see figure_style.py for the why.
POLICY_LABELS = fs.POLICY_LABELS
POLICY_COLOR = fs.POLICY_COLOR
# Figure 1 gas colours are now per-category (fs.gas_shades), not a single
# shared family -- see make_figure1.


# ============================================================
# FIGURE 1 -- AR6 driving-scenario emissions
# ============================================================
def load_ar6_category_gases(category):
    """Subprocess-imports N2O_scenario_exploration.py with WAE_SCENARIO_CATEGORY
    set to `category`; its top-level (pre-__main__) code loads and
    common_scenarios-filters the AR6 dataframes we need. Returns dict with
    'years' (1D) and 'CO2'/'CH4'/'N2O' (each (n_scenarios, n_years), Mt/yr
    or kt/yr as AR6 originally reports -- units cancel out under the %-of-
    2025 normalization applied below, so no conversion is needed here."""
    tmp_path = os.path.join(OUT_DIR, f"_tmp_ar6_{category}.npz")
    code = f"""
import os
os.environ['WAE_SCENARIO_CATEGORY'] = {category!r}
os.environ['WAE_GENERATE_FIGURES'] = '0'
import sys
sys.argv = ['x']
import numpy as np
import N2O_scenario_exploration as m
_meta_cols = ('Model', 'Scenario', 'Region', 'Variable', 'Unit')
year_cols = [c for c in m.ar6_co2_total.columns if c not in _meta_cols]
years = np.array([float(c) for c in year_cols])
np.savez(
    {tmp_path!r},
    years=years,
    co2=m.ar6_co2_total[year_cols].to_numpy(dtype=float),
    ch4=m.ar6_ch4_total[year_cols].to_numpy(dtype=float),
    n2o=m.ar6_n2o_total[year_cols].to_numpy(dtype=float),
)
"""
    print(f"  Loading AR6 {category} data (subprocess import of N2O_scenario_exploration.py, no FaIR run)...")
    result = subprocess.run([sys.executable, "-c", code], cwd=FOLDERNAME, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to load AR6 data for {category}:\n{result.stderr[-4000:]}")
    d = np.load(tmp_path)
    out = {"years": d["years"], "CO2": d["co2"], "CH4": d["ch4"], "N2O": d["n2o"]}
    d.close()
    os.remove(tmp_path)
    return out


# Figure 1 pulls emissions straight from the AR6 database (not the FaIR
# sweep), so any C1-C8 category is available -- the 6-panel variant just
# needs three more subprocess loads (C2/C4/C5).
FIG1_CATEGORIES_6 = ["C1", "C2", "C3", "C4", "C5", "C6"]


def _figure1_load_all(cats=None):
    """Loads each category once (a subprocess import, ~30-60s -- it reads
    the ~340MB AR6 database) so the no-CI and with-CI renders can reuse
    the same data. `cats` defaults to the module CATEGORIES (C1/C3/C6)."""
    cats = list(cats) if cats is not None else CATEGORIES
    all_data = {}
    for cat in cats:
        data = load_ar6_category_gases(cat)
        years = data["years"]
        ref_idx = int(np.argmin(np.abs(years - 2025.5)))
        pct_by_gas = {}
        for gas in ("CO2", "CH4", "N2O"):
            arr = data[gas]  # (n_scenarios, n_years)
            # Same normalization convention as wholesale_allc6_extension.py's
            # LEFT COLUMN emissions panels: a single reference scalar (the
            # across-scenario MEDIAN at ~2025.5), not each scenario normalized
            # to its own value -- so individual scenarios don't all read
            # exactly 100% at 2025, only the ensemble median does.
            ref = np.median(arr[:, ref_idx])
            pct_by_gas[gas] = arr / ref * 100.0
        all_data[cat] = {"years": years, "pct": pct_by_gas, "n_scenarios": data["CO2"].shape[0]}
    return all_data


def _figure1_shared_ylim(all_data):
    """Shared y-axis across all panels -- bounds the 5-95% spread at every
    year, across every category/gas, so the same limits work whether or
    not the CI band is actually drawn. Spans whatever categories are in
    `all_data`."""
    lo, hi = np.inf, -np.inf
    for cat in all_data:
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]
            lo = min(lo, float(np.percentile(pct, 5, axis=0).min()))
            hi = max(hi, float(np.percentile(pct, 95, axis=0).max()))
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


# AR6 WGIII scenario-category definitions (for panel titles).
_CAT_DESC = {
    "C1": "1.5°C at >50%, no/limited overshoot",
    "C2": "1.5°C at >50%, high overshoot",
    "C3": "2°C at >67%",
    "C4": "2°C at >50%",
    "C5": "2.5°C at >50%",
    "C6": "3°C at >50%",
}


def _cat_title(cat):
    return f"{cat}   ({_CAT_DESC[cat]})"


def _n_note(all_data):
    return "  ·  ".join(f"{c} n={all_data[c]['n_scenarios']}" for c in all_data)


def _endpoint_label(ax, x_end, y_end, x_box, y_text, base_label, color, fontsize=8):
    """A dot on a line at its final year (2099.5), plus a two-line label at
    the box-whisker: the series name and its 2100 change vs 2025
    (value - 100, so -30% = a 30% reduction, +54% = a 54% increase)."""
    ax.plot([x_end], [y_end], marker="o", color=color, ms=5, mec="white",
            mew=0.6, zorder=5, clip_on=False)
    ax.text(x_box, y_text, f"{base_label}\n{y_end - 100:+.0f}%", ha="center",
            va="bottom", fontsize=fontsize, fontweight="bold", color=color, clip_on=False)


def make_figure1(all_data, shared_ylim, with_ci, out_name, extra_title="", box_center="mean"):
    print("\n" + "=" * 60)
    print(f"FIGURE 1{' (with CI)' if with_ci else ''}: AR6 driving-scenario emissions (C1/C3/C6)")
    print("=" * 60)
    fig, axes = pl.subplots(1, 3, figsize=(18, 5.5))
    box_x_offset = {"CO2": 4, "CH4": 11, "N2O": 18}  # same offsets used in wholesale_allc6_extension.py's box_x
    box_w = 1.0
    for ax, cat in zip(axes, CATEGORIES):
        years = all_data[cat]["years"]
        end_idx = len(years) - 1  # last available AR6 year (2099.5)

        # Grey out pre-2026.5 (no policy has diverged yet) -- same
        # convention/color as wholesale_allc6_extension.py's own emissions
        # panels (a.axvspan(..., color="lightgrey", alpha=0.35, zorder=0)).
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)

        # Each panel is monochrome in its own IPCC category colour: the
        # three gases are a light->dark ramp of C1 blue / C3 slate / C6
        # amber (CO2 darkest, N2O lightest) instead of every panel reusing
        # one shared blue family.
        shades = fs.gas_shades(cat)
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]  # (n_scenarios, n_years)
            pct_med = np.median(pct, axis=0)
            color = shades[gas]
            ax.plot(years, pct_med, color=color, lw=2, label=fs.GAS_LABEL[gas], zorder=3)

            if with_ci:
                # Continuous 5-95% band across the full time range -- the
                # CI-gated option in wholesale_allc6_extension.py's own
                # emissions panels (show_ci=True), reused as-is for "for
                # funsies" per request, alongside (not instead of) the
                # box-whisker below.
                fb = ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                      color=color, alpha=0.15, lw=0, zorder=2)

            # Box-and-whisker at the right edge (5-95% whisker, 25-75% box,
            # centre line). Centre is the mean by default; box_center="median"
            # (the "_fixed" renders) makes it the median so it lines up with
            # the emissions line's own median endpoint + dot.
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[gas]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], pct_med[end_idx], x, p95 + 2, fs.GAS_LABEL[gas], color)

        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        # Title in the IPCC AR6 category colour -- ties this figure to
        # Figure 2's category rows and to any envelope figure.
        ax.set_title(_cat_title(cat), fontsize=13, fontweight="bold", color=fs.category_ink(cat))
        ax.set_xlabel("Year")
        ax.set_ylabel("% of 2025 emissions" if ax is axes[0] else "")
        ax.set_xlim(2020, years.max())
        ax.set_ylim(*shared_ylim)  # shared across all 3 panels, per request
    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6 driving-scenario emissions{ci_note} -- median across category scenarios, before any policy divergence\n"
                 f"(not sweep output; box-whisker at right = 2099.5 spread{bc_note}; grey = pre-policy_start; "
                 f"{_n_note(all_data)})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def make_figure1_6panel(all_data, shared_ylim, with_ci, out_name, cats=None, box_center="mean",
                         shades_fn=None):
    """Same panel design as make_figure1 (one category per panel, monochrome
    in that category's IPCC colour, gas ramp CO2 dark -> N2O light, right-edge
    box-whiskers labelled by gas), but a 2x3 grid over six categories C1-C6.

    shades_fn: dict-returning function(cat) -> {"CO2":color,"CH4":color,"N2O":color},
    defaulting to fs.gas_shades. Pass fs.gas_shades_n2o_highlight for the
    N2O-only-coloured / CO2+CH4-greyscale variant."""
    cats = list(cats) if cats is not None else FIG1_CATEGORIES_6
    shades_fn = shades_fn or fs.gas_shades
    print("\n" + "=" * 60)
    print(f"FIGURE 1 6-panel{' (with CI)' if with_ci else ''}: AR6 driving emissions, {', '.join(cats)}")
    print("=" * 60)
    ncol = 3
    nrow = int(np.ceil(len(cats) / ncol))
    fig, axes = pl.subplots(nrow, ncol, figsize=(18, 5.5 * nrow), squeeze=False)
    box_x_offset = {"CO2": 4, "CH4": 11, "N2O": 18}
    box_w = 1.0

    for k, cat in enumerate(cats):
        ax = axes[k // ncol][k % ncol]
        years = all_data[cat]["years"]
        end_idx = len(years) - 1
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)

        shades = shades_fn(cat)
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]
            color = shades[gas]
            med = np.median(pct, axis=0)
            ax.plot(years, med, color=color, lw=2, label=fs.GAS_LABEL[gas], zorder=3)
            if with_ci:
                ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                color=color, alpha=0.15, lw=0, zorder=2)
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[gas]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], med[end_idx], x, p95 + 2, fs.GAS_LABEL[gas], color,
                            fontsize=10.5)

        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        ax.set_title(_cat_title(cat), fontsize=13.5, fontweight="bold", color=fs.category_ink(cat), pad=8)
        ax.set_xlim(2020, years.max())
        ax.set_ylim(*shared_ylim)
        if k % ncol == 0:
            ax.set_ylabel("% of 2025 emissions")
        if k // ncol == nrow - 1:
            ax.set_xlabel("Year")

    for k in range(len(cats), nrow * ncol):        # hide any unused cells
        axes[k // ncol][k % ncol].set_visible(False)

    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6 driving-scenario emissions by category{ci_note} -- median across each category's "
                 "scenarios, before any policy divergence\n"
                 f"(not sweep output; box-whisker at right = 2099.5 spread{bc_note}; grey = pre-policy_start; "
                 f"{_n_note(all_data)})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.2)
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def make_figure1_by_gas(all_data, shared_ylim, with_ci, out_name, box_center="mean"):
    """Transpose of make_figure1: one panel per GAS (CO2 / CH4 / N2O),
    three lines per panel coloured by AR6 category (C1/C3/C6), and the
    right-edge box-and-whisker labelled by category instead of by gas.
    Same normalisation (each category's own across-scenario 2025.5 median
    = 100%), same shared y-axis, same pre-policy grey."""
    print("\n" + "=" * 60)
    print(f"FIGURE 1 by gas{' (with CI)' if with_ci else ''}: AR6 driving emissions, lines = C1/C3/C6")
    print("=" * 60)
    gases = ("CO2", "CH4", "N2O")
    fig, axes = pl.subplots(1, 3, figsize=(18, 5.5))
    box_x_offset = {"C1": 4, "C3": 11, "C6": 18}   # stagger the three categories
    box_w = 1.0
    years_max = max(all_data[c]["years"].max() for c in CATEGORIES)

    for ax, gas in zip(axes, gases):
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
        for cat in CATEGORIES:
            years = all_data[cat]["years"]
            end_idx = len(years) - 1
            pct = all_data[cat]["pct"][gas]                       # (n_scenarios, n_years)
            # the mid-tone ("CH4") shade of each category's colour ramp --
            # the one used for CH4 in the by-category Figure 1
            color = fs.gas_shades(cat)["CH4"]
            med = np.median(pct, axis=0)
            ax.plot(years, med, color=color, lw=2, zorder=3,
                    label=f"{cat}  (n={all_data[cat]['n_scenarios']})")

            if with_ci:
                ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                color=color, alpha=0.13, lw=0, zorder=2)

            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], med[end_idx], x, p95 + 2, cat, color)

        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        ax.set_title(fs.GAS_LABEL[gas], fontsize=13, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("% of 2025 emissions" if ax is axes[0] else "")
        ax.set_xlim(2020, years_max)
        ax.set_ylim(*shared_ylim)

    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6 driving-scenario emissions by gas{ci_note} -- median across each category's scenarios, "
                 "before any policy divergence\n"
                 f"(C1/C3/C6 lines, right-edge box-whisker = 2099.5 spread per category{bc_note}; "
                 f"grey = pre-policy_start; {_n_note(all_data)})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


# ============================================================
# FIGURES 5 & 6 -- 2100 mitigation summaries across C1-C6
# (built from the same _figure1_load_all data as Figure 1)
# ============================================================
_CO2_GREY, _CH4_GREY = "#4d4d4d", "#9e9e9e"


def _pct_change_2100(all_data, cat, gas):
    """Per-scenario % change in emissions from 2025.5 to 2099.5 for one
    (category, gas). Negative = a cut; -100 = to zero; < -100 = net-negative."""
    years = all_data[cat]["years"]
    ri = int(np.argmin(np.abs(years - 2025.5)))
    ei = len(years) - 1
    p = all_data[cat]["pct"][gas]                       # (n_scenarios, n_years)
    return (p[:, ei] / p[:, ri] - 1.0) * 100.0


def _change_stats(all_data, cat, gas):
    c = _pct_change_2100(all_data, cat, gas)
    return dict(med=np.median(c), p16=np.percentile(c, 16), p84=np.percentile(c, 84),
                p5=np.percentile(c, 5), p95=np.percentile(c, 95))


def _n2o_line_colour(cat):
    """The mid-tone shade of a category's colour ramp -- same colour the
    by-gas Figure 1 uses for its lines."""
    return fs.gas_shades(cat)["CH4"]


def make_figure5_mitigation_lollipop(all_data, out_name, cats=None):
    """One panel, C1-C6 on x. Per category, three lollipops (median dot +
    16-84 bar + 5-95 whisker) for CO2 (grey), CH4 (light grey) and N2O
    (category colour, prominent + labelled)."""
    cats = list(cats) if cats is not None else FIG1_CATEGORIES_6
    print("\n" + "=" * 60)
    print(f"FIGURE 5: 2100 mitigation lollipop, {', '.join(cats)}")
    print("=" * 60)
    fig, ax = pl.subplots(figsize=(11.5, 5.8))
    gas_dx = {"CO2": -0.22, "CH4": 0.0, "N2O": 0.22}

    for i, cat in enumerate(cats):
        for gas in ("CO2", "CH4", "N2O"):
            s = _change_stats(all_data, cat, gas)
            x = i + gas_dx[gas]
            if gas == "N2O":
                col, ms, lw = _n2o_line_colour(cat), 12, 4.0
            else:
                col, ms, lw = (_CO2_GREY if gas == "CO2" else _CH4_GREY), 6, 3.2
            ax.plot([x, x], [s["p5"], s["p95"]], color=col, lw=1.2, alpha=0.45, zorder=2)
            ax.plot([x, x], [s["p16"], s["p84"]], color=col, lw=lw, alpha=0.9, zorder=3,
                    solid_capstyle="round")
            ax.plot([x], [s["med"]], "o", color=col, ms=ms, mec="white", mew=1.1, zorder=4)
        sN = _change_stats(all_data, cat, "N2O")
        ax.annotate(f"{sN['med']:+.0f}%", (i + gas_dx["N2O"], sN["med"]), xytext=(9, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=9.5, fontweight="bold", color=_n2o_line_colour(cat))

    ax.axhline(0, color="0.3", lw=1.0)
    ax.axhline(-100, color="0.6", lw=0.9, ls=":")
    ax.annotate("net zero", xy=(0, -100), xycoords=("axes fraction", "data"),
                xytext=(4, 0), textcoords="offset points", fontsize=7.5, color="0.5",
                va="center", ha="left")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.tick_params(axis="x", length=0, pad=10)
    for i, c in enumerate(cats):
        lbl = ax.get_xticklabels()[i]
        lbl.set_color(fs.category_ink(c))
        lbl.set_fontweight("bold")
        lbl.set_fontsize(30)
    ax.set_ylabel("Change in emissions, 2025 → 2100  (%)")
    ax.set_xlim(-0.55, len(cats) - 0.35)
    ax.set_ylim(-160, 40)

    handles = [
        Line2D([0], [0], color=_CO2_GREY, lw=3.4, marker="o", ms=6, mec="white", label="CO$_2$"),
        Line2D([0], [0], color=_CH4_GREY, lw=3.4, marker="o", ms=6, mec="white", label="CH$_4$"),
        Line2D([0], [0], color=_n2o_line_colour("C3"), lw=4.0, marker="o", ms=11, mec="white",
               label="N$_2$O (by category)"),
        Line2D([0], [0], color="0.45", lw=3.4, label="16–84%"),
        Line2D([0], [0], color="0.45", lw=1.2, alpha=0.5, label="5–95%"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9,
              bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Emissions change by 2100 in AR6 scenarios, by gas and category\n"
                 "N$_2$O is barely cut (−14 to −37% median) even where CO$_2$ goes net-negative",
                 fontsize=12)
    nn = "  ·  ".join(f"{c} n={all_data[c]['n_scenarios']}" for c in cats)
    fig.text(0.5, 0.005, "Dot = median across each category's scenarios; thick bar = 16–84%, "
             f"thin line = 5–95%. Per-scenario change vs its own 2025 level.  ({nn})",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.07, 1, 0.9])
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


_FIG6_LBL_OFF = {"C1": (-15, 10), "C2": (-16, 9), "C3": (13, 11), "C4": (-16, -7),
                 "C5": (16, 1), "C6": (16, 3)}


def make_figure6_n2o_vs_co2(all_data, out_name, cats=None):
    """Scatter: one point per category, x = median CO2 change, y = median
    N2O change (16-84 bars both ways). Dotted stem + v marker drop each
    point onto the 1:1 line -- where it would sit if N2O were cut as hard
    as its CO2."""
    cats = list(cats) if cats is not None else FIG1_CATEGORIES_6
    print("\n" + "=" * 60)
    print(f"FIGURE 6: N2O vs CO2 2100 reduction scatter, {', '.join(cats)}")
    print("=" * 60)
    fig, ax = pl.subplots(figsize=(7.8, 7.4))
    n2o_meds = [_change_stats(all_data, c, "N2O")["med"] for c in cats]
    ax.axhspan(min(n2o_meds), max(n2o_meds), color="0.86", alpha=0.6, zorder=0)
    ax.axhline(0, color="0.4", lw=0.8)

    for cat in cats:
        sco2 = _change_stats(all_data, cat, "CO2")
        sn2o = _change_stats(all_data, cat, "N2O")
        col = _n2o_line_colour(cat)
        ax.plot([sco2["med"], sco2["med"]], [sn2o["med"], sco2["med"]],
                color="0.7", lw=0.9, ls=(0, (2, 2)), zorder=1)
        ax.plot([sco2["med"]], [sco2["med"]], marker="v", ms=6, color="0.6", zorder=2)
        ax.errorbar(sco2["med"], sn2o["med"],
                    xerr=[[sco2["med"] - sco2["p16"]], [sco2["p84"] - sco2["med"]]],
                    yerr=[[sn2o["med"] - sn2o["p16"]], [sn2o["p84"] - sn2o["med"]]],
                    fmt="o", ms=12, color=col, ecolor=col, elinewidth=1.5, capsize=3,
                    mec="white", mew=1.2, zorder=3)
        ax.annotate(cat, (sco2["med"], sn2o["med"]), xytext=_FIG6_LBL_OFF[cat],
                    textcoords="offset points", fontsize=13, fontweight="bold",
                    color=fs.category_ink(cat), ha="center")

    ax.set_xlim(-150, 6)
    ax.set_ylim(-150, 8)
    ax.plot([-150, 6], [-150, 6], color="0.65", lw=1.1, ls="--", zorder=1)
    ax.annotate("1:1 — if N$_2$O were cut as hard as CO$_2$\n(▼ = each category's CO$_2$ cut)",
                xy=(-120, -120), xytext=(-70, -128), fontsize=8.5, color="0.5", ha="center",
                arrowprops=dict(arrowstyle="->", color="0.6", lw=0.8))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("CO$_2$: change in emissions 2025 → 2100  (%),  category median")
    ax.set_ylabel("N$_2$O: change in emissions 2025 → 2100  (%),  category median")
    fig.suptitle("N$_2$O mitigation does not scale with scenario ambition\n"
                 "CO$_2$ cuts span −47% (C6) to −134% (C2); N$_2$O stays within −14 to −37%",
                 fontsize=12)
    nn = "  ·  ".join(f"{c} n={all_data[c]['n_scenarios']}" for c in cats)
    fig.text(0.5, 0.015, "Point = category median across its scenarios; bars = 16–84%. Grey band "
             f"spans the six N$_2$O medians. Per-scenario change vs its own 2025 level.  ({nn})",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


# ============================================================
# FIGURE 2 -- N2O policy arms
# ============================================================
def load_n2o_sweep_category(category):
    """Returns {policy: {'n2o':(tp,cols), 'temperature':(tb,cols), 'timepoints':.., 'timebounds':..}}
    for one category, or None (printing why) if any of the 5 policies'
    raw_output files aren't there yet -- the sweep hasn't reached/finished
    that category. Also confirms scenario_ids/config_ids match across all
    5 files before treating their columns as paired (they should, since
    all 5 are written by the same run/category/batch loop, but checked
    rather than assumed)."""
    paths = {p: os.path.join(RAW_DIR, f"n2o_calibrated_{category}_{p}_raw.npz") for p in POLICIES}
    missing = [p for p, pa in paths.items() if not os.path.exists(pa)]
    if missing:
        print(f"  {category} raw_output not found for {missing} -- skipping row")
        return None

    data = {}
    scen_ids_ref = cfg_ids_ref = None
    for p in POLICIES:
        d = np.load(paths[p])
        if scen_ids_ref is None:
            scen_ids_ref = d['scenario_ids']
            cfg_ids_ref = d['config_ids']
        else:
            if not np.array_equal(scen_ids_ref, d['scenario_ids']) or not np.array_equal(cfg_ids_ref, d['config_ids']):
                raise ValueError(
                    f"{category}/{p}: scenario_ids/config_ids do not match 'ar6' -- "
                    f"columns would not be paired correctly for the Delta-warming column."
                )
        data[p] = {
            'n2o': d['n2o'].reshape(d['n2o'].shape[0], -1),
            'temperature': d['temperature'].reshape(d['temperature'].shape[0], -1),
            'timepoints': d['timepoints'].astype(float),
            'timebounds': d['timebounds'].astype(float),
        }
    print(f"  {category}: all 5 policy files found ({data['ar6']['n2o'].shape[1]} scenario x config columns)")
    return data


COL_TITLES = ["N$_2$O emissions", "Temperature (median)", "Warming from N$_2$O alone"]
COL_YLABEL = ["Mt N$_2$O yr$^{-1}$", r"$\Delta$GMT (°C)", r"$\Delta$T vs AR6 (°C)"]
X_VIEW = (1990, 2300)  # crop the ~240 yr of identical pre-policy history


def make_figure2():
    print("\n" + "=" * 60)
    print("FIGURE 2: N2O policy arms (category rows x emissions/temperature/Delta-warming)")
    print("=" * 60)

    # ---- load only the categories that have all 5 policy files, and
    # precompute every median line. Rows are built from what's available
    # (was: a fixed 3x3 grid with "sweep not complete yet" placeholders
    # eating a whole row) -- see report. ----
    available, skipped, lines = [], [], {}
    for cat in CATEGORIES:
        data = load_n2o_sweep_category(cat)
        if data is None:
            skipped.append(cat)
            continue
        available.append(cat)
        ar6_temp = data["ar6"]["temperature"]
        lines[cat] = {
            "tp": data["ar6"]["timepoints"],
            "tb": data["ar6"]["timebounds"],
            "em":    {p: np.median(data[p]["n2o"], axis=1) for p in POLICIES},
            "temp":  {p: np.median(data[p]["temperature"], axis=1) for p in POLICIES},
            # ΔT: paired per (scenario, config) column FIRST, then median of
            # that distribution -- NOT median(T_arm) - median(T_ar6). See
            # the module docstring.
            "delta": {p: np.median(data[p]["temperature"] - ar6_temp, axis=1) for p in DELTA_POLICIES},
        }

    out_path = os.path.join(OUT_DIR, "figure2_n2o_policy_arms.png")

    if not available:
        fig, ax = pl.subplots(figsize=(9, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "N2O sweep output not available yet\n"
                          f"(need all 5 policy files for at least one of {CATEGORIES})",
                ha="center", va="center", fontsize=12, color="0.4")
        fig.savefig(out_path)
        pl.close(fig)
        print(f"  Saved placeholder: {out_path}  (0/{len(CATEGORIES)} categories had data)")
        return out_path, 0

    n = len(available)
    # sharey="col": the 3 rows share one y-axis per column automatically
    # (no manual min/max bookkeeping). sharex=True: one x-range for all.
    fig, axes = pl.subplots(n, 3, figsize=(15, 3.4 * n + 1.6),
                            sharex=True, sharey="col", squeeze=False)

    for i, cat in enumerate(available):
        L = lines[cat]
        ax_em, ax_temp, ax_delta = axes[i]
        ink = fs.category_ink(cat)

        # big category letter in the left margin + a coloured left spine,
        # in the official IPCC AR6 category colour -- this is what ties the
        # rows here to Figure 1's titles and to any envelope figure.
        ax_em.annotate(cat, xy=(-0.24, 0.5), xycoords="axes fraction",
                       ha="center", va="center", rotation=90, fontsize=16,
                       fontweight="bold", color=ink, annotation_clip=False)
        wash = fs.category_wash(cat)  # pale tint of this row's category colour
        for ax in (ax_em, ax_temp, ax_delta):
            ax.spines["left"].set_color(ink)
            ax.spines["left"].set_linewidth(3.2)
            fs.mark_policy_start(ax, L["tp"].min(), color=wash)

        # ---- column 1: N2O emissions ----
        for p in POLICIES:
            c, ls, lw = fs.policy_style(p)
            ax_em.plot(L["tp"], L["em"][p], color=c, ls=ls, lw=lw)

        # ---- column 2: temperature (median), with a 2026-2100 zoom inset
        # because the 5 arms sit within ~0.1 °C of each other on a 2-5 °C
        # axis and are unreadable at full scale. Inset goes top-left where
        # the trace is flat (C1/C3); for C6 the trace climbs across the
        # whole panel, so the inset drops to the empty bottom-right. ----
        for p in POLICIES:
            c, ls, lw = fs.policy_style(p)
            ax_temp.plot(L["tb"], L["temp"][p], color=c, ls=ls, lw=lw)
        _inset_pos = {"C6": [0.57, 0.10, 0.40, 0.36]}.get(cat, [0.10, 0.58, 0.38, 0.37])
        axin = ax_temp.inset_axes(_inset_pos)
        m = (L["tb"] >= 2026) & (L["tb"] <= 2100)
        for p in POLICIES:
            c, ls, lw = fs.policy_style(p)
            axin.plot(L["tb"][m], L["temp"][p][m], color=c, ls=ls, lw=lw)
        axin.set_xlim(2026, 2100)
        axin.set_title("2026–2100", fontsize=7, pad=2)
        axin.tick_params(labelsize=6)
        axin.grid(False)

        # ---- column 3: warming attributable to N2O (paired) ----
        for p in DELTA_POLICIES:
            c, ls, lw = fs.policy_style(p)
            ax_delta.plot(L["tb"], L["delta"][p], color=c, ls=ls, lw=lw)
        cref, lsref, lwref = fs.policy_style("ar6")
        ax_delta.axhline(0, color=cref, ls=lsref, lw=lwref)  # the AR6 reference

        # y-label on every row (three different units); column titles on
        # the top row only; "Year" on the bottom row only.
        for j, ax in enumerate(axes[i]):
            ax.set_ylabel(COL_YLABEL[j])
            ax.margins(y=0.10)
        if i == 0:
            for j, ax in enumerate(axes[i]):
                ax.set_title(COL_TITLES[j])
        if i == n - 1:
            for ax in axes[i]:
                ax.set_xlabel("Year")

    axes[0][0].set_xlim(*X_VIEW)  # shared across every panel

    fs.policy_legend(fig, POLICIES, POLICY_LABELS, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("N$_2$O policy arms — emissions, temperature, and the warming "
                 "attributable to the N$_2$O pathway alone", fontsize=13, y=0.995)
    caveat = ("Median across (scenario, config) columns. Right column is the median of the per-column "
              "paired difference T(arm) − T(AR6), not a difference of medians. Y-axis shared down each column.")
    if skipped:
        caveat += f"  Not shown (sweep incomplete): {', '.join(skipped)}."
    fig.text(0.5, 0.955, caveat, ha="center", fontsize=8, color="0.4", style="italic")

    fig.tight_layout(rect=[0.03, 0.05, 1, 0.92])
    fig.savefig(out_path)
    pl.close(fig)
    print(f"  Saved: {out_path}  ({n}/{len(CATEGORIES)} category rows)")
    return out_path, n


if __name__ == "__main__":
    # Load all six categories once; the C1/C3/C6 figures take a subset view.
    _fig1_data6 = _figure1_load_all(FIG1_CATEGORIES_6)
    _fig1_data = {c: _fig1_data6[c] for c in CATEGORIES}
    _fig1_ylim = _figure1_shared_ylim(_fig1_data)
    _fig1_ylim6 = _figure1_shared_ylim(_fig1_data6)

    fig1_path = make_figure1(_fig1_data, _fig1_ylim, with_ci=False, out_name="figure1_ar6_driving_emissions.png")
    fig1_ci_path = make_figure1(_fig1_data, _fig1_ylim, with_ci=True, out_name="figure1_ar6_driving_emissions_with_CI.png")
    fig1g_path = make_figure1_by_gas(_fig1_data, _fig1_ylim, with_ci=False, out_name="figure1_ar6_driving_emissions_by_gas.png")
    fig1g_ci_path = make_figure1_by_gas(_fig1_data, _fig1_ylim, with_ci=True, out_name="figure1_ar6_driving_emissions_by_gas_with_CI.png")
    fig1_6_path = make_figure1_6panel(_fig1_data6, _fig1_ylim6, with_ci=False, out_name="figure1_ar6_driving_emissions_6panel.png")
    fig1_6_ci_path = make_figure1_6panel(_fig1_data6, _fig1_ylim6, with_ci=True, out_name="figure1_ar6_driving_emissions_6panel_with_CI.png")

    # "_fixed": the box-whisker centre line is the MEDIAN (aligned with the
    # emissions line's own median + the endpoint dot) rather than the mean.
    for _wci, _sfx in [(False, ""), (True, "_with_CI")]:
        make_figure1(_fig1_data, _fig1_ylim, with_ci=_wci, box_center="median",
                     out_name=f"figure1_ar6_driving_emissions{_sfx}_fixed.png")
        make_figure1_by_gas(_fig1_data, _fig1_ylim, with_ci=_wci, box_center="median",
                            out_name=f"figure1_ar6_driving_emissions_by_gas{_sfx}_fixed.png")
        make_figure1_6panel(_fig1_data6, _fig1_ylim6, with_ci=_wci, box_center="median",
                            out_name=f"figure1_ar6_driving_emissions_6panel{_sfx}_fixed.png")
        # N2O-highlighted variant: CO2/CH4 rendered in greyscale (same
        # lightness ramp, just desaturated), N2O keeps its category colour --
        # fs.gas_shades_n2o_highlight already existed for this; it just had
        # no caller until now.
        make_figure1_6panel(_fig1_data6, _fig1_ylim6, with_ci=_wci, box_center="median",
                            out_name=f"figure1_ar6_driving_emissions_6panel{_sfx}_fixed_N2Ocoloured.png",
                            shades_fn=fs.gas_shades_n2o_highlight)

    fig5_path = make_figure5_mitigation_lollipop(_fig1_data6, "figure5_n2o_mitigation_lollipop.png")
    fig6_path = make_figure6_n2o_vs_co2(_fig1_data6, "figure6_n2o_vs_co2_reduction.png")

    fig2_path, n_rows = make_figure2()
    print("\n" + "=" * 60)
    print("DONE.")
    print(f"  Figure 1: {fig1_path}")
    print(f"  Figure 1 (with CI): {fig1_ci_path}")
    print(f"  Figure 1 by gas: {fig1g_path}")
    print(f"  Figure 1 by gas (with CI): {fig1g_ci_path}")
    print(f"  Figure 1 6-panel (C1-C6): {fig1_6_path}")
    print(f"  Figure 1 6-panel (with CI): {fig1_6_ci_path}")
    print(f"  Figure 5 (mitigation lollipop): {fig5_path}")
    print(f"  Figure 6 (N2O vs CO2 scatter): {fig6_path}")
    print(f"  Figure 2: {fig2_path}  ({n_rows}/{len(CATEGORIES)} categories had sweep output)")
    print("=" * 60)
