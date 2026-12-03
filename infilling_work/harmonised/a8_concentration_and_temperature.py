"""
STEP A8 -- the one permitted FaIR execution in this migration: 8 real
scenarios (one per category, chosen to be complete outright in BOTH raw
and harmonised space, so nothing here is confounded by infilling), each
run under both the RAW-space recipe (RCMIP history, 2020.5-2025.5 gap-fill
with the fading harmonize_to_rcmip() correction, then the scenario's own
raw-reported trajectory from 2026.5) and the HARMONISED-space recipe
(RCMIP history <2015, harmonised-file values from 2015 with no gap-fill --
the whole point of the migration). Full 841-member calibrated ensemble,
deterministic (stochastic_run=False) so the comparison isolates the forced
signal, matching this session's convention throughout.

F-gases are held IDENTICAL between the raw and harmonised arms (both
inherit the SSP2-4.5 default, exactly as production does today) so that
this comparison isolates the harmonisation effect on CO2/CH4/N2O/aerosols
only -- the F-gas-infilling effect was already quantified separately
(Step A5 cost table / the 0.062 K figure) and conflating the two would
make neither number interpretable.

harmonize_to_rcmip() is copied verbatim from N2O_percentile_exploration.py
(a pure, stateless function, no protected file imported or modified) --
see that file for the full rationale.

(a) Concentration diagnostic: harmonised-path CO2/CH4/N2O at 2019 for the
    C3 scenario, vs observations and vs the raw-space baseline already
    established (CO2 -0.3%, CH4 +2.7%, N2O -2.6%).
(b) Temperature: median 2100 absolute temperature per category, harmonised
    vs raw, paired per (scenario, config) column.
"""
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
CALIB_CONFIGS = "data/calibrated_constrained_parameters_v1.4.0.csv"
SPECIES_PROPERTIES_PATH = "data/species_configs_properties_calibration1.4.1.csv"  # module-level constant, per hard constraint

PICKS = {
    "C1": ("AIM/CGE 2.2", "EN_NPi2020_300f"), "C2": ("AIM/CGE 2.2", "EN_NPi2020_400f"),
    "C3": ("AIM/CGE 2.0", "SSP1-26"), "C4": ("AIM/CGE 2.2", "EN_INDCi2030_1200"),
    "C5": ("AIM/CGE 2.0", "SSP1-34"), "C6": ("AIM/CGE 2.0", "SSP1-45"),
    "C7": ("AIM/CGE 2.0", "SSP1-Baseline"), "C8": ("C-ROADS-5.005", "Reference"),
}
GAP_START, GAP_END, POLICY_START, TIME_END = 2020.5, 2025.5, 2026.5, 2100

VARS = {"CO2_total": "Emissions|CO2", "CO2_AFOLU": "Emissions|CO2|AFOLU",
       "CH4": "Emissions|CH4", "N2O": "Emissions|N2O", "Sulfur": "Emissions|Sulfur",
       "BC": "Emissions|BC", "OC": "Emissions|OC", "NOx": "Emissions|NOx",
       "CO": "Emissions|CO", "VOC": "Emissions|VOC"}
DEC = np.array([2020., 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100])
DEC_COLS = [str(int(y)) for y in DEC]


def harmonize_to_rcmip(gap_series, rcmip_value):
    """Verbatim copy of N2O_percentile_exploration.py's pure function."""
    n = gap_series.shape[0]
    weights = np.linspace(1.0, 0.0, n)
    adjustment = rcmip_value - gap_series[0, 0]
    return gap_series + (adjustment * weights)[:, np.newaxis]


# ------------------------------------------------------------ load raw + harmonised data
want_ms = set(PICKS.values())
raw_rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(VARS.values()) & np.array([(a, b) in want_ms for a, b in zip(ch.Model, ch.Scenario)])
    if m.any():
        raw_rows.append(ch.loc[m])
raw = pd.concat(raw_rows, ignore_index=True)

h = pd.read_csv(HARM)
h["Variable"] = h["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
h_year_cols = sorted([c for c in h.columns if c.isdigit()], key=int)

# ------------------------------------------------------------ FaIR setup
f = FAIR(ch4_method="thornhill2021")
f.define_time(1750, TIME_END, 1)
dfc = pd.read_csv(CALIB_CONFIGS, index_col=0)
configs = list(dfc.index)
f.define_configs(configs)
species, properties = read_properties(filename=SPECIES_PROPERTIES_PATH)
for s in ("CH4", "N2O", "Sulfur", "BC", "OC", "NOx", "CO", "NMVOC"):
    if s in properties:
        properties[s]["input_mode"] = "emissions"
f.define_species(species, properties)

f.define_scenarios(["ssp245"])
f.allocate()
print("Filling from RCMIP...")
f.fill_from_rcmip()
# NOTE: no NOx correction, deliberately -- see methods_text/nox_correction_note.md.
baseline_emissions = f.emissions.loc[dict(scenario="ssp245")].copy()
baseline_forcing = f.forcing.loc[dict(scenario="ssp245")].copy()
tp = np.asarray(f.timepoints)

rcmip_anchor_idx = int(np.argmin(np.abs(tp - (GAP_START - 1.0))))
SPNAME = {"CO2_AFOLU": "CO2 AFOLU", "CH4": "CH4", "N2O": "N2O", "Sulfur": "Sulfur",
         "BC": "BC", "OC": "OC", "NOx": "NOx", "CO": "CO", "VOC": "VOC"}
rcmip_ref = {k: float(baseline_emissions.sel(specie=v).isel(timepoints=rcmip_anchor_idx, config=0))
            for k, v in SPNAME.items()}
rcmip_ref["CO2_FFI"] = float(baseline_emissions.sel(specie="CO2 FFI").isel(
    timepoints=rcmip_anchor_idx, config=0))

labels = []
for cat, (mdl, scn) in PICKS.items():
    for cond in ("raw", "harm"):
        labels.append((cat, mdl, scn, cond, f"{cat}_{cond}"))
all_scenario_names = ["ssp245"] + [x[4] for x in labels]
f.define_scenarios(all_scenario_names)
f.allocate()
f.emissions.loc[dict(scenario="ssp245")] = baseline_emissions
f.forcing.loc[dict(scenario="ssp245")] = baseline_forcing
for name in all_scenario_names[1:]:
    f.emissions.loc[dict(scenario=name)] = baseline_emissions
    f.forcing.loc[dict(scenario=name)] = baseline_forcing

# ------------------------------------------------------------ fill each scenario
def raw_series(var, mdl, scn):
    r = raw[(raw.Model == mdl) & (raw.Scenario == scn) & (raw.Variable == var)]
    vals = r.iloc[0][DEC_COLS].to_numpy(float)
    return np.interp(tp, DEC, vals)

def harm_series(var, mdl, scn):
    r = h[(h.Model == mdl) & (h.Scenario == scn) & (h.Variable == var)]
    vals = r.iloc[0][h_year_cols].to_numpy(float)
    yrs = np.array([float(y) + 0.5 for y in h_year_cols])
    return np.interp(tp, yrs, vals)

pmask = (tp >= POLICY_START - 1e-6) & (tp <= 2099.5 + 1e-6)
gmask = (tp >= GAP_START - 1e-6) & (tp <= GAP_END + 1e-6)
hmask = (tp >= 2015.5 - 1e-6) & (tp <= 2099.5 + 1e-6)

for cat, mdl, scn, cond, name in labels:
    if cond == "raw":
        co2_total = raw_series(VARS["CO2_total"], mdl, scn) / 1000.0
        co2_afolu = raw_series(VARS["CO2_AFOLU"], mdl, scn) / 1000.0
        co2_ffi = co2_total - co2_afolu
        ch4 = raw_series(VARS["CH4"], mdl, scn)
        n2o = raw_series(VARS["N2O"], mdl, scn) / 1000.0
        sulfur = raw_series(VARS["Sulfur"], mdl, scn)
        bc = raw_series(VARS["BC"], mdl, scn)
        oc = raw_series(VARS["OC"], mdl, scn)
        nox = raw_series(VARS["NOx"], mdl, scn)
        co = raw_series(VARS["CO"], mdl, scn)
        voc = raw_series(VARS["VOC"], mdl, scn)

        gap = {"CO2_FFI": co2_ffi[gmask][:, None], "CO2_AFOLU": co2_afolu[gmask][:, None],
              "CH4": ch4[gmask][:, None], "N2O": n2o[gmask][:, None], "Sulfur": sulfur[gmask][:, None],
              "BC": bc[gmask][:, None], "OC": oc[gmask][:, None], "NOx": nox[gmask][:, None],
              "CO": co[gmask][:, None], "VOC": voc[gmask][:, None]}
        gap = {k: harmonize_to_rcmip(v, rcmip_ref[k]) for k, v in gap.items()}
        for sp_key, sp_name in [("CO2_FFI", "CO2 FFI"), ("CO2_AFOLU", "CO2 AFOLU"), ("CH4", "CH4"),
                                ("N2O", "N2O"), ("Sulfur", "Sulfur"), ("BC", "BC"), ("OC", "OC"),
                                ("NOx", "NOx"), ("CO", "CO"), ("VOC", "VOC")]:
            fill(f.emissions, gap[sp_key], scenario=name, specie=sp_name, timepoints=slice(GAP_START, GAP_END))
        for arr, sp_name in [(co2_ffi, "CO2 FFI"), (co2_afolu, "CO2 AFOLU"), (ch4, "CH4"), (n2o, "N2O"),
                             (sulfur, "Sulfur"), (bc, "BC"), (oc, "OC"), (nox, "NOx"), (co, "CO"), (voc, "VOC")]:
            fill(f.emissions, arr[pmask][:, None], scenario=name, specie=sp_name,
                 timepoints=slice(POLICY_START, 2099.5))
    else:  # harmonised: RCMIP history <2015.5 (already the baseline copy), harmonised file 2015.5+
        co2_afolu = harm_series("Emissions|CO2|AFOLU", mdl, scn) / 1000.0
        co2_ffi = harm_series("Emissions|CO2|Energy and Industrial Processes", mdl, scn) / 1000.0
        ch4 = harm_series("Emissions|CH4", mdl, scn)
        n2o = harm_series("Emissions|N2O", mdl, scn) / 1000.0
        sulfur = harm_series("Emissions|Sulfur", mdl, scn)
        bc = harm_series("Emissions|BC", mdl, scn)
        oc = harm_series("Emissions|OC", mdl, scn)
        nox = harm_series("Emissions|NOx", mdl, scn)
        co = harm_series("Emissions|CO", mdl, scn)
        voc = harm_series("Emissions|VOC", mdl, scn)
        for arr, sp_name in [(co2_ffi, "CO2 FFI"), (co2_afolu, "CO2 AFOLU"), (ch4, "CH4"), (n2o, "N2O"),
                             (sulfur, "Sulfur"), (bc, "BC"), (oc, "OC"), (nox, "NOx"), (co, "CO"), (voc, "VOC")]:
            fill(f.emissions, arr[hmask][:, None], scenario=name, specie=sp_name,
                 timepoints=slice(2015.5, 2099.5))

# ------------------------------------------------------------ species + climate configs (real, full ensemble)
f.fill_species_configs(filename=SPECIES_PROPERTIES_PATH)
fill(f.species_configs["iirf_0"], dfc["cc_r0"].values, specie="CO2")
fill(f.species_configs["iirf_airborne"], dfc["cc_rA"].values, specie="CO2")
fill(f.species_configs["iirf_uptake"], dfc["cc_rU"].values, specie="CO2")
fill(f.species_configs["iirf_temperature"], dfc["cc_rT"].values, specie="CO2")
fill(f.species_configs["aci_scale"], dfc["aci_beta"].values)
fill(f.species_configs["aci_shape"], dfc["aci_shape_so2"].values, specie="Sulfur")
fill(f.species_configs["aci_shape"], dfc["aci_shape_bc"].values, specie="BC")
fill(f.species_configs["aci_shape"], dfc["aci_shape_oc"].values, specie="OC")
for sp in ("BC", "OC", "Sulfur", "NOx", "VOC", "NH3", "CH4", "N2O",
          "Equivalent effective stratospheric chlorine"):
    fill(f.species_configs["erfari_radiative_efficiency"], dfc[f"ari_{sp}"].values, specie=sp)
for sp in ("CH4", "N2O", "Equivalent effective stratospheric chlorine", "CO", "VOC", "NOx"):
    fill(f.species_configs["ozone_radiative_efficiency"], dfc[f"o3_{sp}"].values, specie=sp)
_HALO = [s for s in species if s not in (
    "CO2", "CO2 FFI", "CO2 AFOLU", "CH4", "N2O", "Sulfur", "BC", "OC", "NOx", "VOC", "NH3", "CO",
    "Aerosol-radiation interactions", "Aerosol-cloud interactions", "Ozone", "Solar", "Volcanic",
    "Equivalent effective stratospheric chlorine", "Contrails", "Light absorbing particles on snow and ice",
    "Land use", "Stratospheric water vapour", "NOx aviation")]
for sp in ("CH4", "N2O", "Stratospheric water vapour", "Land use",
          "Light absorbing particles on snow and ice", "CO2"):
    fill(f.species_configs["forcing_scale"], dfc[f"fscale_{sp}"].values, specie=sp)
for sp in _HALO:
    fill(f.species_configs["forcing_scale"], dfc["fscale_minorGHG"].values, specie=sp)
fill(f.species_configs["baseline_concentration"], dfc["cc_co2_concentration_1750"].values, specie="CO2")

initialise(f.concentration, f.species_configs["baseline_concentration"])
initialise(f.forcing, 0)
initialise(f.temperature, 0)
initialise(f.cumulative_emissions, 0)
initialise(f.airborne_emissions, 0)
fill(f.climate_configs["ocean_heat_capacity"], dfc.loc[:, "clim_c1":"clim_c3"].values)
fill(f.climate_configs["ocean_heat_transfer"], dfc.loc[:, "clim_kappa1":"clim_kappa3"].values)
fill(f.climate_configs["deep_ocean_efficacy"], dfc["clim_epsilon"].values)
fill(f.climate_configs["gamma_autocorrelation"], dfc["clim_gamma"].values)
fill(f.climate_configs["sigma_eta"], dfc["clim_sigma_eta"].values)
fill(f.climate_configs["sigma_xi"], dfc["clim_sigma_xi"].values)
fill(f.climate_configs["forcing_4co2"], dfc["clim_F_4xCO2"].values)
fill(f.climate_configs["seed"], dfc["seed"].values)
fill(f.climate_configs["stochastic_run"], False)

print(f"Running FaIR ({len(configs)} configs x {len(all_scenario_names)} scenarios)...")
f.run(progress=False)
print("done")
tb = np.asarray(f.timebounds)

# ------------------------------------------------------------ (a) concentration diagnostic
i2019 = int(np.argmin(np.abs(tb - 2019)))
c3_harm = "C3_harm"
print("\n=== (a) CONCENTRATION DIAGNOSTIC (C3 scenario, harmonised path, 2019) ===")
for sp, obs, raw_base in [("CO2", 411.4, -0.3), ("CH4", 1866.0, 2.7), ("N2O", 332.0, -2.6)]:
    v = f.concentration.sel(scenario=c3_harm, specie=sp).isel(timebounds=i2019).values
    med = float(np.median(v))
    print(f"  {sp}: simulated {med:.2f}  observed ~{obs}  diff {100*(med/obs-1):+.2f}%  "
        f"(raw-space baseline was {raw_base:+.1f}%)")

# ------------------------------------------------------------ (b) temperature per category
i2100 = int(np.argmin(np.abs(tb - 2100)))
print("\n=== (b) MEDIAN 2100 TEMPERATURE, harmonised vs raw, per category (paired per config) ===")
print(f"  {'cat':4s} {'raw T2100':>10s} {'harm T2100':>11s} {'median paired diff':>20s} {'p16':>8s} {'p84':>8s}")
rows = []
for cat in PICKS:
    T_raw = f.temperature.sel(scenario=f"{cat}_raw", layer=0).isel(timebounds=i2100).values
    T_harm = f.temperature.sel(scenario=f"{cat}_harm", layer=0).isel(timebounds=i2100).values
    diff = T_harm - T_raw
    rows.append(dict(category=cat, T_raw_median=np.median(T_raw), T_harm_median=np.median(T_harm),
                     diff_median=np.median(diff), diff_p16=np.percentile(diff, 16),
                     diff_p84=np.percentile(diff, 84)))
    print(f"  {cat:4s} {np.median(T_raw):10.4f} {np.median(T_harm):11.4f} "
          f"{np.median(diff):+20.4f} {np.percentile(diff,16):8.4f} {np.percentile(diff,84):8.4f}")
pd.DataFrame(rows).to_csv("infilling_work/harmonised/a8_temperature_comparison.csv", index=False)
print("\nwrote infilling_work/harmonised/a8_temperature_comparison.csv")
