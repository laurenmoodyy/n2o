"""
ch4n2o_figures_part2_recoloured.py -- redo of the "4_all_policy_comparison_zoom"
panel from ch4n2o_figures_part2.py (Part 4), with colors and legend labels
made consistent with the rest of the project instead of the bespoke
CO2-family-blues/non-CO2-family-oranges scheme that script used.

Colors: fr.gas_palette[policy]['temp'] for all 9 policies -- the exact same
colors figures_from_raw.py's own main multi-panel figures use for each
policy (e.g. Zero CO2 red, Only CO2 green, Zero Fossil orange, Only Fossil
purple, CO2+SO2 pink, Zero CH4 cyan, Zero CH4+N2O olive, Regular blue).
gas_palette happens to have exactly 9 entries -- one per policy compared
here -- so no new color was invented, only reused.

Labels: pulled directly from figures_from_raw.py's figure_configs /
figure_configs_ch4n2o scenario_keys (inverted dict), i.e. the literal
label strings already shown on the main multi-panel plots ("Zero CO2",
"Only CO2", "CO2 + SO2", "Zero CH4+N2O", etc.), not the raw policy keys
the original Part 4 legend used ("zero_CO2", "co2_and_so2", ...).

Only the ZOOM (2015-2060) panel is redone, per request, as a NEW file
(does not overwrite 4_all_policy_comparison_zoom.png). Does not touch
ch4n2o_figures_part2.py, does not re-run FaIR -- loads the same
raw_output/*.npz via figures_from_raw.load_category(), same as before.
"""
import os
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl

import figures_from_raw as fr

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
OUT_DIR = os.path.join(FOLDERNAME, "figures_ch4n2o")
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = fr.ALL_CATEGORIES

PRODUCTION_POLICIES_NONREG = ['zero_CO2', 'zero_fossil_energy', 'only_CO2', 'only_fossil', 'co2_and_so2']
CH4N2O_POLICIES_NONREG = ['zero_CH4', 'zero_CH4_N2O']
NONCO2_TARGETING = CH4N2O_POLICIES_NONREG + ['zero_CO2_frozen_nonCO2']
ALL_9_POLICIES_ORDER = ["regular"] + PRODUCTION_POLICIES_NONREG + NONCO2_TARGETING
# 10th, synthetic: "Zero N2O" was never actually run. Approximated exactly
# as in ch4n2o_zero_n2o_approx_figure.py -- temp(Zero N2O) ~=
# temp(Regular) + [temp(Zero CH4+N2O) - temp(Zero CH4)] -- see that
# script's docstring for the method and its caveats (CH4/N2O forcing
# overlap not corrected for).
ALL_10_POLICIES_ORDER = ALL_9_POLICIES_ORDER + ["zero_N2O_approx"]

# ---- colors: straight from gas_palette, same as every main multi-panel figure ----
POLICY_COLOR = {p: fr.gas_palette[p]["temp"] for p in ALL_9_POLICIES_ORDER}
POLICY_COLOR["zero_N2O_approx"] = "#f9a825"  # same amber used in ch4n2o_zero_n2o_approx_figure.py
POLICY_LW = {p: (2.6 if p == "regular" else 1.6) for p in ALL_10_POLICIES_ORDER}

# ---- labels: pulled from the actual scenario_keys used on the main figures ----
LABEL_FOR_POLICY = {}
for cfg in fr.figure_configs + fr.figure_configs_ch4n2o:
    for label, key in cfg["scenario_keys"].items():
        LABEL_FOR_POLICY.setdefault(key, label)
# zero_CO2_frozen_nonCO2's figure_configs label is long ("Zero CO2, non-CO2
# frozen at '25") -- fine for an axis title, too long for a 9-column legend
# row. Shortened here only, kept consistent in spirit with the source label.
LABEL_FOR_POLICY["zero_CO2_frozen_nonCO2"] = "Zero CO2 (non-CO2 frozen '25)"
LABEL_FOR_POLICY["zero_N2O_approx"] = "Zero N2O (approx.)"


def load_all_policies_temp(cat):
    """Load regular once (production copy) + the other 8 policies' temp arrays, median only."""
    out = {}
    prod, tb, _, _, _ = fr.load_category(cat, sweep="production")
    for p in ["regular"] + PRODUCTION_POLICIES_NONREG:
        out[p] = np.median(prod[p]["temp"], axis=1)
    del prod
    ch4n2o, tb2, _, _, _ = fr.load_category(cat, sweep="ch4n2o")
    assert np.array_equal(tb, tb2)
    for p in CH4N2O_POLICIES_NONREG:
        out[p] = np.median(ch4n2o[p]["temp"], axis=1)
    del ch4n2o
    gc.collect()
    return out, tb


print("Loading all 8 categories, both sweeps...")
cat_temps = {}
cat_tb = {}
for cat in CATEGORIES:
    cat_temps[cat], cat_tb[cat] = load_all_policies_temp(cat)
    prod2, tb3, _, _, _ = fr.load_category(cat, sweep="production", policies=["zero_CO2_frozen_nonCO2"])
    cat_temps[cat]["zero_CO2_frozen_nonCO2"] = np.median(prod2["zero_CO2_frozen_nonCO2"]["temp"], axis=1)
    del prod2
    # Synthetic "Zero N2O" (never actually run) -- see ALL_10_POLICIES_ORDER
    # comment above for the method. Combined here on the already-computed
    # per-policy MEDIAN arrays (consistent with this whole script being
    # "median only"), not per-column before medianing.
    cat_temps[cat]["zero_N2O_approx"] = (
        cat_temps[cat]["regular"] + (cat_temps[cat]["zero_CH4_N2O"] - cat_temps[cat]["zero_CH4"])
    )
    gc.collect()
    print(f"  {cat} loaded")

def make_panel_figure(xlo, xhi, suptitle_extra, fname, policies=ALL_9_POLICIES_ORDER, ytop_cap=None):
    """Shared y-axis, bottom fixed at 1.0 degC (same convention as the
    original Part 4 figure), windowed to [xlo, xhi]. ytop_cap: if given,
    the y-axis top is clipped there instead of at the data's own max +
    padding (lines simply run off the top of the panel above that)."""
    window_max = max(cat_temps[cat][p][(cat_tb[cat] >= xlo) & (cat_tb[cat] <= xhi)].max()
                      for cat in CATEGORIES for p in policies)
    y_top = ytop_cap if ytop_cap is not None else window_max + 0.2
    shared_ylim = (1.0, y_top)
    ncol = len(policies)

    fig, axes = pl.subplots(2, 4, figsize=(24, 12))
    for cat, ax in zip(CATEGORIES, axes.flatten()):
        tb = cat_tb[cat]
        m = (tb >= xlo) & (tb <= xhi)
        for p in policies:
            ax.plot(tb[m], cat_temps[cat][p][m], color=POLICY_COLOR[p], lw=POLICY_LW[p], ls='-',
                     label=LABEL_FOR_POLICY[p])
        ax.axvline(2026.5, color='gray', lw=0.6, ls=':')
        ax.axhline(0, color='lightgray', lw=0.6)
        ax.set_title(cat, fontsize=11, fontweight='bold')
        ax.set_xlabel("Year", fontsize=8)
        ax.set_ylabel("ΔGMT (°C)", fontsize=8)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(*shared_ylim)
        ax.grid(alpha=0.2)
    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc='lower center', ncol=ncol, fontsize=17,
                      bbox_to_anchor=(0.5, -0.05), handlelength=3, columnspacing=1.2)
    for line in leg.get_lines():
        line.set_linewidth(4)
    cap_note = f", y-axis capped at {y_top:g}°C" if ytop_cap is not None else ""
    fig.suptitle(f"All-Policy Comparison, Both Sweeps ({suptitle_extra}, median only) -- "
                 f"shared y-axis{cap_note}, recoloured to match main figures", fontsize=14)
    pl.tight_layout(rect=[0, 0.08, 1, 1])
    pl.savefig(os.path.join(OUT_DIR, fname), dpi=200, bbox_inches='tight')
    pl.close(fig)
    print(f"  Saved {fname}")


# ---- zoom: 2015-2060 (unchanged range) ----
make_panel_figure(2015, 2060, "2015-2060 near-term", "4_all_policy_comparison_zoom_recoloured.png")

# ---- full: 2015-2200, NOT 2015-2300 like the original Part 4 "full" figure
# (per request) -- PLOT_END_YEAR (2200) is what every other multi-panel
# figure in this project already windows to (figures_from_raw.py's
# PLOT_END_YEAR), so this also brings Part 4 in line with that convention
# rather than being a one-off choice. ----
make_panel_figure(2015, 2200, "2015-2200, NOT extended to 2300", "4_all_policy_comparison_full_recoloured.png")

# ---- 2100: same recoloured full-run figure, windowed to 2015-2100 ----
make_panel_figure(2015, 2100, "2015-2100", "4_all_policy_comparison_2100_recoloured.png")

# ---- 2100 + Zero N2O (approx.), y-axis capped at 3.5 degC across all
# 8 panels (per request) -- Regular's own trajectory in C7/C8 runs above
# that by 2100, so those two panels will show Regular running off the
# top rather than being squeezed to fit it. ----
make_panel_figure(2015, 2100, "2015-2100, +Zero N2O approx.", "4_all_policy_comparison_2100_with_N2O.png",
                   policies=ALL_10_POLICIES_ORDER, ytop_cap=3.5)

print("\nDone.")
