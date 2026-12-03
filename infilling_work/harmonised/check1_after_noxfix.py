"""
HISTORICAL RECORD, NOT PRODUCTION -- this script originally re-ran Check 1's
four constraint targets WITH the NOx correction applied, to measure what it
closed (see methods_text/nox_correction_note.md for the numbers: 75.5% of
the raw-path CH4 bias, 48.3% of the harmonised-path bias, 29.5% of the
temperature residual). The correction itself was reverted afterward
(AR6's harmonised NOx turned out to be built on the uncorrected RCMIP
convention, so applying the fix only pre-2015 created a new discontinuity
at the 2015 join -- see the same note). The apply_nox_correction() call
below is REMOVED, per that revert decision. With it removed this script is
functionally identical to check1_calibration_reproduction.py's det_asis
pass; kept as-is rather than deleted since its saved *_noxfix_*.npy output
is still the record of the "with correction" experiment.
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

species, properties = read_properties(filename=SPECIES_PROPERTIES_PATH)
f = FAIR(ch4_method="thornhill2021")
f.define_time(1750, 2023, 1)
f.define_configs(configs)
f.define_species(species, properties)
f.define_scenarios(["ssp245"])
f.allocate()
f.fill_from_rcmip()
# NOTE: apply_nox_correction() removed here -- correction reverted, see docstring above.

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
fill(f.climate_configs["stochastic_run"], False)

print("running det_asis_noxfix (841 configs, 1750-2023)...")
f.run(progress=False)
print("done")

np.save("infilling_work/harmonised/check1_det_asis_noxfix_temperature.npy",
       f.temperature.sel(scenario="ssp245", layer=0).values)
np.save("infilling_work/harmonised/check1_det_asis_noxfix_co2.npy",
       f.concentration.sel(scenario="ssp245", specie="CO2").values)
np.save("infilling_work/harmonised/check1_det_asis_noxfix_ohc.npy",
       f.ocean_heat_content_change.sel(scenario="ssp245").values)
print("saved")
