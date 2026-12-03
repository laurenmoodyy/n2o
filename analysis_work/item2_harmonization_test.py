"""
Item 2 -- is the RCMIP-splice harmonisation correction load-bearing for
anything this analysis reports?

Method: run FaIR twice for the same 4 scenarios x 2 arms (ar6, zero_N2O) --
once WITH the production harmonize_to_rcmip() correction applied to the
2020.5-2025.5 gap-fill emissions, once WITHOUT it (raw AR6 gap values used
as-is). harmonize_to_rcmip() is copied verbatim from N2O_percentile_
exploration.py (a pure, stateless 4-line function) -- nothing in the
protected sweep scripts is imported or modified.

Uses the lighter 'cummins' 66-member EBM3 ensemble (FaIR defaults, no
calibrated species-config overrides) rather than the production 841-member
calibrated ensemble, to keep this a fast, self-contained diagnostic. This
changes ensemble/species-config *identity* but not the emissions-forcing-
temperature *mechanism* being tested -- see the report for what this does
and doesn't validate.

Compares, for t >= 2026.5 (post policy-divergence):
  - paired temperature difference  T[ar6] - T[zero_N2O]   (on vs off)
  - paired forcing difference      F[ar6] - F[zero_N2O]   (on vs off)
and, separately, the ABSOLUTE (single-arm) temperature and CO2 concentration
(on vs off) to show the correction really does move something.
"""
import os
import numpy as np
import pandas as pd

os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
CLIMATE_CSV = "data/4xCO2_cummins_ebm3.csv"

TEST_SCENARIOS = [
    ("AIM/CGE 2.2", "EN_NPi2020_300f", "C1"),
    ("AIM/CGE 2.0", "SSP1-26", "C3"),
    ("AIM/CGE 2.0", "SSP1-45", "C6"),
    ("GCAM 4.2", "SSP3-Baseline", "C8"),
]

POLICY_START = 2026.5
GAP_START, GAP_END = 2020.5, 2025.5
TIME_END = 2100

VARS = {
    "CO2_total": "Emissions|CO2", "CO2_AFOLU": "Emissions|CO2|AFOLU",
    "CH4": "Emissions|CH4", "N2O": "Emissions|N2O", "Sulfur": "Emissions|Sulfur",
    "BC": "Emissions|BC", "OC": "Emissions|OC", "NOx": "Emissions|NOx",
    "CO": "Emissions|CO", "VOC": "Emissions|VOC",
}
DEC_YEARS = np.array([2020., 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100])
DEC_COLS = [str(int(y)) for y in DEC_YEARS]


def harmonize_to_rcmip(gap_series, rcmip_value):
    """Verbatim copy of N2O_percentile_exploration.py's harmonize_to_rcmip
    (pure function, no state) -- see that file for the full rationale."""
    n = gap_series.shape[0]
    weights = np.linspace(1.0, 0.0, n)
    adjustment = rcmip_value - gap_series[0, 0]
    return gap_series + (adjustment * weights)[:, np.newaxis]


# ------------------------------------------------------------ extract raw AR6
want_sc = {(m, s) for m, s, _ in TEST_SCENARIOS}
rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(VARS.values()) & ch.Region.eq("World") & np.array(
        [(a, b) in want_sc for a, b in zip(ch.Model, ch.Scenario)])
    if m.any():
        rows.append(ch.loc[m])
raw = pd.concat(rows, ignore_index=True)


def series_annual(model, scenario, ar6var, target_years):
    r = raw[(raw.Model == model) & (raw.Scenario == scenario) & (raw.Variable == ar6var)]
    vals = r.iloc[0][DEC_COLS].to_numpy(float)
    return np.interp(target_years, DEC_YEARS, vals)


# ------------------------------------------------------------ FaIR setup
f = FAIR(ch4_method="thornhill2021")
f.define_time(1750, TIME_END, 1)

df_climate = pd.read_csv(CLIMATE_CSV)
configs = [f"{r.model}_{r.run}" for r in df_climate.itertuples()]
f.define_configs(configs)

species, properties = read_properties()
f.define_species(species, properties)

f.define_scenarios(["ssp245"])
f.allocate()
print("Filling from RCMIP (baseline ssp245 pass)...")
f.fill_from_rcmip()
# No f.run() here -- baseline_emissions/baseline_forcing are just the
# RCMIP-filled arrays (real historical + SSP245 projection through the run
# end), not a simulation output. species_configs/climate_configs are filled
# once, after the batch reallocation below, immediately before the one
# real f.run() -- filling them here would be wiped out by the second
# f.allocate() call (allocate() re-zeros config-indexed arrays).
baseline_emissions = f.emissions.loc[dict(scenario="ssp245")].copy()
baseline_forcing = f.forcing.loc[dict(scenario="ssp245")].copy()
tp = np.asarray(f.timepoints)
rcmip_anchor_idx = int(np.argmin(np.abs(tp - (GAP_START - 1.0))))
# specie-name mapping FaIR uses internally
SPNAME = {"CO2_total": None, "CO2_AFOLU": "CO2 AFOLU", "CH4": "CH4", "N2O": "N2O",
          "Sulfur": "Sulfur", "BC": "BC", "OC": "OC", "NOx": "NOx", "CO": "CO", "VOC": "VOC"}
rcmip_ref = {}
for k, spname in SPNAME.items():
    if spname is None:
        continue
    rcmip_ref[k] = float(baseline_emissions.sel(specie=spname).isel(
        timepoints=rcmip_anchor_idx, config=0))
# CO2 FFI needed too (for the two-channel split)
rcmip_ref["CO2_FFI"] = float(baseline_emissions.sel(specie="CO2 FFI").isel(
    timepoints=rcmip_anchor_idx, config=0))
print("  RCMIP anchor (2019.5) values:", {k: round(v, 3) for k, v in rcmip_ref.items()})

# ------------------------------------------------------------ build the 16 scenario labels
HARM_CONDITIONS = ["on", "off"]
ARMS = ["ar6", "zero_N2O"]
scen_labels = []
for model, scenario, cat in TEST_SCENARIOS:
    tag = scenario.replace("/", "_").replace(" ", "_")
    for harm in HARM_CONDITIONS:
        for arm in ARMS:
            scen_labels.append((model, scenario, cat, harm, arm, f"{tag}_{harm}_{arm}"))

all_scenario_names = ["ssp245"] + [s[5] for s in scen_labels]
f.define_scenarios(all_scenario_names)
f.allocate()
f.emissions.loc[dict(scenario="ssp245")] = baseline_emissions
f.forcing.loc[dict(scenario="ssp245")] = baseline_forcing
for name in all_scenario_names[1:]:
    f.emissions.loc[dict(scenario=name)] = baseline_emissions
    f.forcing.loc[dict(scenario=name)] = baseline_forcing

target_years = tp  # full 1750.5..2099.5 grid

for model, scenario, cat, harm, arm, name in scen_labels:
    co2_total = series_annual(model, scenario, VARS["CO2_total"], target_years)
    co2_afolu = series_annual(model, scenario, VARS["CO2_AFOLU"], target_years)
    co2_ffi = co2_total - co2_afolu
    ch4 = series_annual(model, scenario, VARS["CH4"], target_years)
    n2o = series_annual(model, scenario, VARS["N2O"], target_years) / 1000.0  # kt -> Mt
    sulfur = series_annual(model, scenario, VARS["Sulfur"], target_years)
    bc = series_annual(model, scenario, VARS["BC"], target_years)
    oc = series_annual(model, scenario, VARS["OC"], target_years)
    nox = series_annual(model, scenario, VARS["NOx"], target_years)
    co = series_annual(model, scenario, VARS["CO"], target_years)
    voc = series_annual(model, scenario, VARS["VOC"], target_years)
    co2_total /= 1000.0; co2_afolu /= 1000.0; co2_ffi /= 1000.0  # Mt -> Gt

    gmask = (target_years >= GAP_START - 1e-6) & (target_years <= GAP_END + 1e-6)
    gap = {
        "CO2_FFI": co2_ffi[gmask][:, None], "CO2_AFOLU": co2_afolu[gmask][:, None],
        "CH4": ch4[gmask][:, None], "N2O": n2o[gmask][:, None], "Sulfur": sulfur[gmask][:, None],
        "BC": bc[gmask][:, None], "OC": oc[gmask][:, None], "NOx": nox[gmask][:, None],
        "CO": co[gmask][:, None], "VOC": voc[gmask][:, None],
    }
    if harm == "on":
        gap = {k: harmonize_to_rcmip(v, rcmip_ref[k]) for k, v in gap.items()}
    # else: raw AR6 gap values, unmodified

    fill(f.emissions, gap["CO2_FFI"], scenario=name, specie="CO2 FFI",
         timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["CO2_AFOLU"], scenario=name, specie="CO2 AFOLU",
         timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["CH4"], scenario=name, specie="CH4",
         timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["N2O"], scenario=name, specie="N2O",
         timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["Sulfur"], scenario=name, specie="Sulfur",
         timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["BC"], scenario=name, specie="BC", timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["OC"], scenario=name, specie="OC", timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["NOx"], scenario=name, specie="NOx", timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["CO"], scenario=name, specie="CO", timepoints=slice(GAP_START, GAP_END))
    fill(f.emissions, gap["VOC"], scenario=name, specie="VOC", timepoints=slice(GAP_START, GAP_END))

    # policy period 2026.5-2099.5: shared species identical across arms
    pmask = (target_years >= POLICY_START - 1e-6) & (target_years <= 2099.5 + 1e-6)
    fill(f.emissions, co2_ffi[pmask][:, None], scenario=name, specie="CO2 FFI",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, co2_afolu[pmask][:, None], scenario=name, specie="CO2 AFOLU",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, ch4[pmask][:, None], scenario=name, specie="CH4",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, sulfur[pmask][:, None], scenario=name, specie="Sulfur",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, bc[pmask][:, None], scenario=name, specie="BC",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, oc[pmask][:, None], scenario=name, specie="OC",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, nox[pmask][:, None], scenario=name, specie="NOx",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, co[pmask][:, None], scenario=name, specie="CO",
         timepoints=slice(POLICY_START, 2099.5))
    fill(f.emissions, voc[pmask][:, None], scenario=name, specie="VOC",
         timepoints=slice(POLICY_START, 2099.5))

    # N2O: the one species that differs across arms
    if arm == "ar6":
        fill(f.emissions, n2o[pmask][:, None], scenario=name, specie="N2O",
             timepoints=slice(POLICY_START, 2099.5))
    else:  # zero_N2O
        fill(f.emissions, 0.0, scenario=name, specie="N2O",
             timepoints=slice(POLICY_START, None))

f.fill_species_configs()
initialise(f.concentration, f.species_configs["baseline_concentration"])
initialise(f.forcing, 0)
initialise(f.temperature, 0)
initialise(f.cumulative_emissions, 0)
initialise(f.airborne_emissions, 0)

seed = 1355763
for config, r in zip(configs, df_climate.itertuples()):
    fill(f.climate_configs["ocean_heat_capacity"], [r.C1, r.C2, r.C3], config=config)
    fill(f.climate_configs["ocean_heat_transfer"], [r.kappa1, r.kappa2, r.kappa3], config=config)
    fill(f.climate_configs["deep_ocean_efficacy"], r.epsilon, config=config)
    fill(f.climate_configs["gamma_autocorrelation"], r.gamma, config=config)
    fill(f.climate_configs["sigma_eta"], r.sigma_eta, config=config)
    fill(f.climate_configs["sigma_xi"], r.sigma_xi, config=config)
    fill(f.climate_configs["stochastic_run"], True, config=config)
    fill(f.climate_configs["use_seed"], True, config=config)
    fill(f.climate_configs["seed"], seed, config=config)
    seed += 399

print("Running FaIR (16 scenario labels x 66 configs)...")
f.run()
print("Complete.")

nan_any = bool(f.temperature.isnull().any())
print("NaN in temperature output:", nan_any)

# ------------------------------------------------------------ analysis
tb = np.asarray(f.timebounds)
tp2 = np.asarray(f.timepoints)

records = []
for model, scenario, cat, harm, arm, name in scen_labels:
    T = f.temperature.sel(scenario=name, layer=0).values  # (timebounds, config)
    Ftot = f.forcing.sel(scenario=name).sum(dim="specie").values  # (timebounds, config)
    CO2c = f.concentration.sel(scenario=name, specie="CO2").values
    records.append(dict(model=model, scenario=scenario, category=cat, harm=harm, arm=arm,
                        name=name, T=T, Ftot=Ftot, CO2c=CO2c))

df = pd.DataFrame(records)

print("\n=== shapes ===")
print("T:", df.iloc[0].T.shape, " tb:", tb.shape)
print("Ftot:", df.iloc[0].Ftot.shape, " tp:", tp2.shape)
print("CO2c:", df.iloc[0].CO2c.shape)

np.save("analysis_work/item2_timebounds.npy", tb)
np.save("analysis_work/item2_timepoints.npy", tp2)
df.to_pickle("analysis_work/item2_results.pkl")
print("\nsaved analysis_work/item2_results.pkl")
