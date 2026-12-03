"""Item 4 (part 1) -- quantify the inherited-F-gas problem: how much does it
matter that every scenario carries SSP2-4.5's F-gas trajectory regardless of
category? Build one real C1 scenario's own CO2/CH4/N2O/aerosols, run it twice
-- once with SSP2-4.5's F-gases (current pipeline behaviour), once with
SSP1-1.9's -- holding everything else identical, and compare temperature and
forcing at 2100."""
import os
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
DEC = np.array([2020., 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100])
DEC_COLS = [str(int(y)) for y in DEC]
POLICY_START = 2026.5

# a real, complete C1 scenario (from the retained set)
MODEL, SCEN, CAT = "AIM/CGE 2.2", "EN_NPi2020_300f", "C1"
VARS = {"CO2_total": "Emissions|CO2", "CO2_AFOLU": "Emissions|CO2|AFOLU",
        "CH4": "Emissions|CH4", "N2O": "Emissions|N2O", "Sulfur": "Emissions|Sulfur",
        "BC": "Emissions|BC", "OC": "Emissions|OC", "NOx": "Emissions|NOx",
        "CO": "Emissions|CO", "VOC": "Emissions|VOC"}

rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = (ch.Model == MODEL) & (ch.Scenario == SCEN) & ch.Variable.isin(VARS.values())
    if m.any():
        rows.append(ch.loc[m])
raw = pd.concat(rows, ignore_index=True)

# ---- FaIR setup: full calibrated ensemble, all 841 configs ----
f = FAIR(ch4_method="thornhill2021")
f.define_time(1750, 2100, 1)
dfc = pd.read_csv("data/calibrated_constrained_parameters_v1.4.0.csv", index_col=0)
configs = list(dfc.index)
f.define_configs(configs)
species, properties = read_properties(filename="data/species_configs_properties_calibration1.4.1.csv")
for s in ("CH4", "N2O", "Sulfur", "BC", "OC", "NOx", "CO", "NMVOC"):
    if s in properties:
        properties[s]["input_mode"] = "emissions"
f.define_species(species, properties)

f.define_scenarios(["ssp119", "ssp245"])
f.allocate()
print("Filling from RCMIP...")
f.fill_from_rcmip()

baseline_119 = f.emissions.loc[dict(scenario="ssp119")].copy()
baseline_245 = f.emissions.loc[dict(scenario="ssp245")].copy()
baseline_119_f = f.forcing.loc[dict(scenario="ssp119")].copy()
baseline_245_f = f.forcing.loc[dict(scenario="ssp245")].copy()

SCEN_LABELS = ["ssp119", "ssp245", "test_with_ssp245_fgas", "test_with_ssp119_fgas"]
f.define_scenarios(SCEN_LABELS)
f.allocate()
f.emissions.loc[dict(scenario="ssp119")] = baseline_119
f.emissions.loc[dict(scenario="ssp245")] = baseline_245
f.forcing.loc[dict(scenario="ssp119")] = baseline_119_f
f.forcing.loc[dict(scenario="ssp245")] = baseline_245_f
f.emissions.loc[dict(scenario="test_with_ssp245_fgas")] = baseline_245
f.emissions.loc[dict(scenario="test_with_ssp119_fgas")] = baseline_119
f.forcing.loc[dict(scenario="test_with_ssp245_fgas")] = baseline_245_f
f.forcing.loc[dict(scenario="test_with_ssp119_fgas")] = baseline_119_f

tp = np.asarray(f.timepoints)


def series_annual(ar6var):
    r = raw[raw.Variable == ar6var]
    vals = r.iloc[0][DEC_COLS].to_numpy(float)
    return np.interp(tp, DEC, vals)


co2_total = series_annual(VARS["CO2_total"]) / 1000.0
co2_afolu = series_annual(VARS["CO2_AFOLU"]) / 1000.0
co2_ffi = co2_total - co2_afolu
ch4 = series_annual(VARS["CH4"])
n2o = series_annual(VARS["N2O"]) / 1000.0
sulfur = series_annual(VARS["Sulfur"])
bc = series_annual(VARS["BC"])
oc = series_annual(VARS["OC"])
nox = series_annual(VARS["NOx"])
co = series_annual(VARS["CO"])
voc = series_annual(VARS["VOC"])

pmask = (tp >= POLICY_START - 1e-6) & (tp <= 2099.5 + 1e-6)
gmask = (tp >= 2020.5 - 1e-6) & (tp <= 2025.5 + 1e-6)

for label in ("test_with_ssp245_fgas", "test_with_ssp119_fgas"):
    for arr, sp in [(co2_ffi, "CO2 FFI"), (co2_afolu, "CO2 AFOLU"), (ch4, "CH4"), (n2o, "N2O"),
                    (sulfur, "Sulfur"), (bc, "BC"), (oc, "OC"), (nox, "NOx"), (co, "CO"), (voc, "VOC")]:
        fill(f.emissions, arr[pmask][:, None], scenario=label, specie=sp,
             timepoints=slice(POLICY_START, 2099.5))
        # also carry the scenario's own values through the pre-policy gap (2020.5-2025.5),
        # unharmonized -- fine for this diagnostic, which only cares about the F-gas difference
        fill(f.emissions, arr[gmask][:, None], scenario=label, specie=sp,
             timepoints=slice(2020.5, 2025.5))

# ---- species configs + climate configs (real, full ensemble) ----
f.fill_species_configs(filename="data/species_configs_properties_calibration1.4.1.csv")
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
fill(f.climate_configs["stochastic_run"], False)   # deterministic: isolate the forced signal

print("Running FaIR (841 configs x 4 scenarios)...")
f.run(progress=False)
print("done")

tb = np.asarray(f.timebounds)
i2100 = int(np.argmin(np.abs(tb - 2100)))
i2050 = int(np.argmin(np.abs(tb - 2050)))

T_245fgas = f.temperature.sel(scenario="test_with_ssp245_fgas", layer=0).values
T_119fgas = f.temperature.sel(scenario="test_with_ssp119_fgas", layer=0).values
F_245fgas = f.forcing.sel(scenario="test_with_ssp245_fgas").sum(dim="specie").values
F_119fgas = f.forcing.sel(scenario="test_with_ssp119_fgas").sum(dim="specie").values

# F-gas-only forcing contribution: sum forcing over the halocarbon species only, ssp245 baseline
fgas_forcing_245 = f.forcing.sel(scenario="test_with_ssp245_fgas", specie=_HALO).sum(dim="specie").values
fgas_forcing_119 = f.forcing.sel(scenario="test_with_ssp119_fgas", specie=_HALO).sum(dim="specie").values

print(f"\n=== F-gas forcing contribution (SSP2-4.5 F-gases, inherited by every scenario today) ===")
print(f"  2050: median {np.median(fgas_forcing_245[i2050,:]):.4f} W/m2")
print(f"  2100: median {np.median(fgas_forcing_245[i2100,:]):.4f} W/m2")
print(f"\n=== if this C1 scenario carried SSP1-1.9's F-gases instead ===")
print(f"  F-gas forcing 2100: ssp245-fgas={np.median(fgas_forcing_245[i2100,:]):.4f}  "
      f"ssp119-fgas={np.median(fgas_forcing_119[i2100,:]):.4f}  "
      f"diff={np.median(fgas_forcing_245[i2100,:])-np.median(fgas_forcing_119[i2100,:]):+.4f} W/m2")
print(f"  total forcing 2100: ssp245-fgas={np.median(F_245fgas[i2100,:]):.4f}  "
      f"ssp119-fgas={np.median(F_119fgas[i2100,:]):.4f}")
print(f"  TEMPERATURE at 2100: ssp245-fgas={np.median(T_245fgas[i2100,:]):.4f} K   "
      f"ssp119-fgas={np.median(T_119fgas[i2100,:]):.4f} K   "
      f"diff={np.median(T_245fgas[i2100,:])-np.median(T_119fgas[i2100,:]):+.4f} K")
print(f"  TEMPERATURE at 2050: ssp245-fgas={np.median(T_245fgas[i2050,:]):.4f} K   "
      f"ssp119-fgas={np.median(T_119fgas[i2050,:]):.4f} K   "
      f"diff={np.median(T_245fgas[i2050,:])-np.median(T_119fgas[i2050,:]):+.4f} K")

np.save("analysis_work/item4b_T_245fgas.npy", T_245fgas)
np.save("analysis_work/item4b_T_119fgas.npy", T_119fgas)
