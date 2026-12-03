"""
ch4n2o_zero_n2o_approx_figure.py -- the standard emissions/temperature/
decadal-warming 3-column figure for Regular, Zero CH4, and an
APPROXIMATE "Zero N2O" policy that was never actually run.

No FaIR re-run: "Zero N2O" is built by combining the three real ch4n2o
sweep policies (regular, zero_CH4, zero_CH4_N2O) already on disk in
raw_output/, per the method the user specified directly:

  temp(Zero N2O) ~= temp(Regular) + [temp(Zero CH4+N2O) - temp(Zero CH4)]

The bracketed term isolates "the effect of removing N2O, on top of an
already-CH4-zeroed world" (both scenarios there have CH4=0, only N2O
differs). Adding that delta to Regular assumes the marginal effect of
removing N2O doesn't depend much on whether CH4 has also been removed --
i.e. that CH4 and N2O forcing are approximately additive/independent.
This is NOT exact: FaIR's CH4/N2O forcing includes a real (Etminan et al.
2016-style) overlap term, so the two removals are not perfectly
separable. ch4_n2o_interaction_check.py, already in this project, checks
this directly (comparing CH4's own forcing between 'zero_CH4' and
'zero_CH4_N2O', which should be identical if there's truly no
interaction) and finds the interaction small relative to N2O's own
direct forcing -- see that script's printed output for the exact ratio.
The user explicitly asked for this approximation ("i know it won't be
exact"), so no attempt is made here to correct for the overlap term.

Emissions for "Zero N2O" are NOT approximated -- they're exact, because
emissions (unlike temperature) combine linearly by construction: CO2
FFI/AFOLU and Sulfur are identical across all three ch4n2o-sweep
policies already (only CH4/N2O ever differ in this sweep), CH4 stays at
its Regular/C6 level (Zero N2O only zeros N2O), and N2O is exactly zero
(same as it already is in the real zero_CH4_N2O run). Only temperature
needs the additive approximation.

Reuses figures_from_raw.py's generate_main_figures verbatim (no
plotting-code changes) via its figure_configs/prefix/policy_palette
override parameters, same mechanism ch4n2o_sweep's own figures use.
"""
import os
import numpy as np

import figures_from_raw as fr

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
CATEGORY = "C6"
OUT_DIR = os.path.join(FOLDERNAME, "figures_ch4n2o")

print(f"Loading ch4n2o sweep, category {CATEGORY}...")
all_results, timebounds, timepoints, scenario_ids, config_ids = fr.load_category(CATEGORY, sweep="ch4n2o")
print(f"  Loaded {len(scenario_ids)} scenarios x {len(config_ids)} configs x {len(timebounds)} timebounds.")

reg = all_results["regular"]
zch4 = all_results["zero_CH4"]
zch4n2o = all_results["zero_CH4_N2O"]

# ---- construct the approximate "Zero N2O" arm ----
n2o_marginal_effect = zch4n2o["temp"] - zch4["temp"]   # "removing N2O" delta, isolated on a CH4=0 background
approx_temp = reg["temp"] + n2o_marginal_effect

all_results["zero_N2O_approx"] = {
    "temp":      approx_temp,
    "co2_ffi":   reg["co2_ffi"],                # identical across this sweep's 3 policies already
    "co2_afolu": reg["co2_afolu"],
    "ch4":       reg["ch4"],                     # Zero N2O keeps CH4 at its Regular/C6 level
    "n2o":       np.zeros_like(reg["n2o"]),      # exactly zero, same as the real zero_CH4_N2O run's N2O
    "sulfur":    reg["sulfur"],
}

print(f"  Median approx. Zero N2O temp at 2100: {np.median(approx_temp[np.argmin(np.abs(timebounds-2100))]):.3f} degC "
      f"(Regular: {np.median(reg['temp'][np.argmin(np.abs(timebounds-2100))]):.3f} degC, "
      f"Zero CH4: {np.median(zch4['temp'][np.argmin(np.abs(timebounds-2100))]):.3f} degC)")

# ---- palette: reuse existing colors for regular/zero_CH4, pick a new
# hue for the synthetic zero_N2O_approx arm (checked against every hue
# already used in gas_palette -- amber/gold doesn't collide with the
# existing blue/red/green/orange/purple/pink/brown/cyan/olive families) ----
policy_palette = dict(fr.gas_palette)
policy_palette["zero_N2O_approx"] = {
    "CO2":    "#f9a825",
    "CH4":    "#fbc02d",
    "N2O":    "#fdd835",
    "Sulfur": "#fff59d",
    "temp":   "#f9a825",
}

figure_configs_zero_n2o = [
    {
        "scenario_keys": {
            "Regular":            "regular",
            "Zero CH4":           "zero_CH4",
            "Zero N2O (approx.)": "zero_N2O_approx",
        },
        "tag":            "ch4_n2o_individual_approx",
        "title":          "CH4/N2O Isolation Sweep -- Individual Gases (N2O approximated)",
        "decadal_ylim":   (-0.1, 0.7),
        "decadal_yticks": [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    },
]

print(f"\nGenerating main figures for {CATEGORY}...")
fr.generate_main_figures(
    all_results, timebounds, timepoints, CATEGORY, output_dir=OUT_DIR,
    figure_configs=figure_configs_zero_n2o, prefix=f"ch4n2o_calibrated_{CATEGORY}_",
    policy_palette=policy_palette,
)
print("\nDone.")
