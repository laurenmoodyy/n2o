"""
CHECK 1 -- does our actual pipeline configuration reproduce fair-calibrate
v1.4's AR6-updated_no-contrails (v1.4.0) constraint-set targets over the
historical period? Historical-period-only FaIR runs, full 841-member
ensemble each, deterministic where noted -- permitted per instructions
(no sweep, no cluster; 4 small historical-only passes, not an ensemble
sweep over scenarios).

Source of truth for what "the calibration's own configuration" is:
its actual source code, read directly from the local fair-calibrate
v1.4.1 checkout at
~/Downloads/fair-calibrate-1.4.1/input/fair-2.1.3/v1.4/AR6-updated_no-contrails/
(sampling/08_make-ssp-emissions-binary.py, sampling/parallel.py,
constraining/01_constrain-gsat-rmse-only.py,
constraining/03_reweight-rmse-posterior-multiple-constraints.py) --
not reconstructed from memory or the paper's prose.

species_configs and climate_configs in this FaIR version have no scenario
dimension (only specie/config), so "as-is vs. NOx-fix-applied" and
"deterministic vs. stochastic" cannot be run as 4 scenarios inside one
FAIR object -- each needs its own model instance. Four small
historical-only passes:
  det_asis      -- our pipeline exactly as it runs today (deterministic,
                    species-properties file as shipped, no override)
  stoch_asis    -- same inputs, but stochastic_run=True with the
                    calibration's own per-member seed (what the published
                    RMSE<0.17K threshold was actually computed under)
  det_noxfix    -- deterministic, but with the calibration's own hardcoded
                    baseline_emissions override applied (CH4/N2O/NOx)
  stoch_noxfix  -- stochastic + the override

This isolates two candidate causes discovered while reading the
calibration source (not the two named in the prompt) before spending
time on the named NOx-series / ssp245-post-2014 checks.
"""
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

CALIB_CONFIGS = "data/calibrated_constrained_parameters_v1.4.0.csv"
SPECIES_PROPERTIES_PATH = "data/species_configs_properties_calibration1.4.1.csv"

dfc = pd.read_csv(CALIB_CONFIGS, index_col=0)
configs = list(dfc.index)
print(f"ensemble size: {len(configs)}")


def build_and_run(stochastic, noxfix, label):
    species, properties = read_properties(filename=SPECIES_PROPERTIES_PATH)
    f = FAIR(ch4_method="thornhill2021")
    f.define_time(1750, 2023, 1)
    f.define_configs(configs)
    f.define_species(species, properties)
    f.define_scenarios(["ssp245"])
    f.allocate()
    f.fill_from_rcmip()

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

    if noxfix:
        fill(f.species_configs["baseline_emissions"], 19.019783117809567, specie="CH4")
        fill(f.species_configs["baseline_emissions"], 0.08602230754, specie="N2O")
        fill(f.species_configs["baseline_emissions"], 19.423526730206152, specie="NOx")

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
    if stochastic:
        fill(f.climate_configs["seed"], dfc["seed"].values)
        fill(f.climate_configs["stochastic_run"], True)
        fill(f.climate_configs["use_seed"], True)
    else:
        fill(f.climate_configs["stochastic_run"], False)

    print(f"running {label} ({len(configs)} configs, 1750-2023, stochastic={stochastic}, noxfix={noxfix})...")
    f.run(progress=False)
    print(f"  {label} done")

    return dict(
        temperature=f.temperature.sel(scenario="ssp245", layer=0).values.copy(),
        concentration_co2=f.concentration.sel(scenario="ssp245", specie="CO2").values.copy(),
        ohc=f.ocean_heat_content_change.sel(scenario="ssp245").values.copy(),
    )


out = {}
for stochastic, noxfix, label in [
    (False, False, "det_asis"), (True, False, "stoch_asis"),
    (False, True, "det_noxfix"), (True, True, "stoch_noxfix"),
]:
    out[label] = build_and_run(stochastic, noxfix, label)

for label, d in out.items():
    np.save(f"infilling_work/harmonised/check1_{label}_temperature.npy", d["temperature"])
    np.save(f"infilling_work/harmonised/check1_{label}_co2.npy", d["concentration_co2"])
    np.save(f"infilling_work/harmonised/check1_{label}_ohc.npy", d["ohc"])
print("\nsaved all pass arrays")
