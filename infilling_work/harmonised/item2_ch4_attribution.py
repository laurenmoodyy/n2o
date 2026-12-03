"""
ITEM 2 -- is the CH4 concentration shift (raw +2.7% -> harmonised +4.99%
vs. observations) driven by emissions or by the ozone-precursor-driven
lifetime change? Historical period only (through 2020.5) -- the second and
last permitted FaIR execution in this migration, same scope as A8.

Same C3 scenario as A8 (AIM/CGE 2.0, SSP1-26), three conditions:
  raw    -- as A8's raw path (flat RCMIP/ssp245 background through 2020.5,
            since the raw recipe's gap-fill doesn't start until then)
  harm   -- as A8's harmonised path (scenario's own harmonised data from
            2015.5): CH4, CO, VOC, NOx (and CO2/N2O/Sulfur/BC/OC) all
            harmonised
  hybrid -- harmonised CH4 emissions, RAW-path CO/VOC/NOx (everything else
            held at the harmonised condition, so only the CH4-emissions
            channel and the CO/VOC/NOx-lifetime channel differ from `harm`)

Attribution: (hybrid - raw) isolates the CH4-emissions channel (precursors
held at raw); (harm - hybrid) isolates the precursor/lifetime channel
(CH4 emissions held at harm). The two should sum to (harm - raw), checked
explicitly.
"""
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
CALIB_CONFIGS = "data/calibrated_constrained_parameters_v1.4.0.csv"
SPECIES_PROPERTIES_PATH = "data/species_configs_properties_calibration1.4.1.csv"

MDL, SCN = "AIM/CGE 2.0", "SSP1-26"
GAP_START, GAP_END, POLICY_START, TIME_END = 2020.5, 2025.5, 2026.5, 2021
VARS = {"CO2_total": "Emissions|CO2", "CO2_AFOLU": "Emissions|CO2|AFOLU",
       "CH4": "Emissions|CH4", "N2O": "Emissions|N2O", "Sulfur": "Emissions|Sulfur",
       "BC": "Emissions|BC", "OC": "Emissions|OC", "NOx": "Emissions|NOx",
       "CO": "Emissions|CO", "VOC": "Emissions|VOC"}
DEC = np.array([2020., 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100])
DEC_COLS = [str(int(y)) for y in DEC]


def harmonize_to_rcmip(gap_series, rcmip_value):
    n = gap_series.shape[0]
    weights = np.linspace(1.0, 0.0, n)
    adjustment = rcmip_value - gap_series[0, 0]
    return gap_series + (adjustment * weights)[:, np.newaxis]


raw = pd.read_csv(RAW)
raw = raw[(raw.Model == MDL) & (raw.Scenario == SCN) & raw.Variable.isin(VARS.values())]
h = pd.read_csv(HARM)
h["Variable"] = h["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
h_year_cols = sorted([c for c in h.columns if c.isdigit()], key=int)
h = h[(h.Model == MDL) & (h.Scenario == SCN)]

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

conds = ["raw", "harm", "hybrid"]
f.define_scenarios(["ssp245"] + conds)
f.allocate()
f.emissions.loc[dict(scenario="ssp245")] = baseline_emissions
f.forcing.loc[dict(scenario="ssp245")] = baseline_forcing
for name in conds:
    f.emissions.loc[dict(scenario=name)] = baseline_emissions
    f.forcing.loc[dict(scenario=name)] = baseline_forcing


def raw_series(var):
    r = raw[raw.Variable == var]
    vals = r.iloc[0][DEC_COLS].to_numpy(float)
    return np.interp(tp, DEC, vals)


def harm_series(var):
    r = h[h.Variable == var]
    vals = r.iloc[0][h_year_cols].to_numpy(float)
    yrs = np.array([float(y) + 0.5 for y in h_year_cols])
    return np.interp(tp, yrs, vals)


r_co2_total, r_co2_afolu = raw_series(VARS["CO2_total"]) / 1000.0, raw_series(VARS["CO2_AFOLU"]) / 1000.0
r_co2_ffi = r_co2_total - r_co2_afolu
r_ch4, r_n2o = raw_series(VARS["CH4"]), raw_series(VARS["N2O"]) / 1000.0
r_sulfur, r_bc, r_oc = raw_series(VARS["Sulfur"]), raw_series(VARS["BC"]), raw_series(VARS["OC"])
r_nox, r_co, r_voc = raw_series(VARS["NOx"]), raw_series(VARS["CO"]), raw_series(VARS["VOC"])

h_co2_afolu = harm_series("Emissions|CO2|AFOLU") / 1000.0
h_co2_ffi = harm_series("Emissions|CO2|Energy and Industrial Processes") / 1000.0
h_ch4, h_n2o = harm_series("Emissions|CH4"), harm_series("Emissions|N2O") / 1000.0
h_sulfur, h_bc, h_oc = harm_series("Emissions|Sulfur"), harm_series("Emissions|BC"), harm_series("Emissions|OC")
h_nox, h_co, h_voc = harm_series("Emissions|NOx"), harm_series("Emissions|CO"), harm_series("Emissions|VOC")

gmask = (tp >= GAP_START - 1e-6) & (tp <= GAP_END + 1e-6)
hmask = (tp >= 2015.5 - 1e-6) & (tp <= TIME_END - 0.5 + 1e-6)

# raw condition
gap = {"CO2_FFI": r_co2_ffi[gmask][:, None], "CO2_AFOLU": r_co2_afolu[gmask][:, None],
      "CH4": r_ch4[gmask][:, None], "N2O": r_n2o[gmask][:, None], "Sulfur": r_sulfur[gmask][:, None],
      "BC": r_bc[gmask][:, None], "OC": r_oc[gmask][:, None], "NOx": r_nox[gmask][:, None],
      "CO": r_co[gmask][:, None], "VOC": r_voc[gmask][:, None]}
gap = {k: harmonize_to_rcmip(v, rcmip_ref[k]) for k, v in gap.items()}
for sp_key, sp_name in [("CO2_FFI", "CO2 FFI"), ("CO2_AFOLU", "CO2 AFOLU"), ("CH4", "CH4"),
                        ("N2O", "N2O"), ("Sulfur", "Sulfur"), ("BC", "BC"), ("OC", "OC"),
                        ("NOx", "NOx"), ("CO", "CO"), ("VOC", "VOC")]:
    fill(f.emissions, gap[sp_key], scenario="raw", specie=sp_name, timepoints=slice(GAP_START, GAP_END))
# raw path only needs to be right through the gap window since this is historical-only (ends 2021)

# harm condition: everything harmonised from 2015.5
for arr, sp_name in [(h_co2_ffi, "CO2 FFI"), (h_co2_afolu, "CO2 AFOLU"), (h_ch4, "CH4"), (h_n2o, "N2O"),
                     (h_sulfur, "Sulfur"), (h_bc, "BC"), (h_oc, "OC"), (h_nox, "NOx"),
                     (h_co, "CO"), (h_voc, "VOC")]:
    fill(f.emissions, arr[hmask][:, None], scenario="harm", specie=sp_name, timepoints=slice(2015.5, TIME_END - 0.5))

# hybrid: harmonised CH4 + everything else harmonised EXCEPT CO/VOC/NOx, which are raw-path
# (flat RCMIP background, same as the raw condition would show over this window --
#  raw path has no gap-fill override before 2020.5, so "raw CO/VOC/NOx over 2015.5-2020.5"
#  IS simply the untouched RCMIP/ssp245 baseline already sitting in f.emissions)
for arr, sp_name in [(h_co2_ffi, "CO2 FFI"), (h_co2_afolu, "CO2 AFOLU"), (h_ch4, "CH4"), (h_n2o, "N2O"),
                     (h_sulfur, "Sulfur"), (h_bc, "BC"), (h_oc, "OC")]:
    fill(f.emissions, arr[hmask][:, None], scenario="hybrid", specie=sp_name,
        timepoints=slice(2015.5, TIME_END - 0.5))
# CO/VOC/NOx: leave "hybrid" at its baseline-copied RCMIP/ssp245 value (already there from the
# broadcast above) for 2015.5-2020.5 -- i.e. explicitly DO NOT override them with harmonised data.

# ------------------------------------------------------------ species + climate configs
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

print(f"Running FaIR ({len(configs)} configs x {len(conds)+1} scenarios, historical period only)...")
f.run(progress=False)
print("done")

tb = np.asarray(f.timebounds)
i2015 = int(np.argmin(np.abs(tb - 2015)))
i2019 = int(np.argmin(np.abs(tb - 2019)))

OBS_CH4_2019 = 1866.0  # ppb, as given

print("\n=== CH4 concentration @2019, all three conditions ===")
conc = {c: f.concentration.sel(scenario=c, specie="CH4").isel(timebounds=i2019).values for c in conds}
for c in conds:
    m = np.median(conc[c])
    print(f"  {c:8s}: median {m:.3f} ppb   vs obs {OBS_CH4_2019:.1f}  ({100*(m/OBS_CH4_2019-1):+.2f}%)")

print("\n=== N2O concentration @2019, all three conditions ===")
n2o_conc = {c: f.concentration.sel(scenario=c, specie="N2O").isel(timebounds=i2019).values for c in conds}
for c in conds:
    print(f"  {c:8s}: median {np.median(n2o_conc[c]):.3f} ppb")

print("\n=== CH4 alpha_lifetime (relative to baseline), 2015 vs 2019 ===")
alpha = {c: f.alpha_lifetime.sel(scenario=c, specie="CH4").values for c in conds}
for c in conds:
    print(f"  {c:8s}: 2015={np.median(alpha[c][i2015,:]):.4f}   2019={np.median(alpha[c][i2019,:]):.4f}")

print("\n=== attribution: CH4-emissions channel vs precursor/lifetime channel ===")
d_total = np.median(conc["harm"] - conc["raw"])
d_emis = np.median(conc["hybrid"] - conc["raw"])      # CH4 emissions swapped, precursors held raw
d_precursor = np.median(conc["harm"] - conc["hybrid"])  # precursors swapped, CH4 emissions held harm
print(f"  total (harm - raw) @2019:              {d_total:+.4f} ppb")
print(f"  emissions channel (hybrid - raw):        {d_emis:+.4f} ppb  ({100*d_emis/d_total:.1f}% of total)")
print(f"  precursor/lifetime channel (harm-hybrid):{d_precursor:+.4f} ppb  ({100*d_precursor/d_total:.1f}% of total)")
print(f"  sum check: {d_emis+d_precursor:.4f} vs total {d_total:.4f}")
print(f"  dominant channel: {'EMISSIONS' if abs(d_emis)>abs(d_precursor) else 'PRECURSOR/LIFETIME'}")

pd.DataFrame({
    "condition": conds,
    "CH4_conc_2019": [np.median(conc[c]) for c in conds],
    "CH4_conc_2019_vs_obs_pct": [100*(np.median(conc[c])/OBS_CH4_2019-1) for c in conds],
    "N2O_conc_2019": [np.median(n2o_conc[c]) for c in conds],
    "alpha_lifetime_2015": [np.median(alpha[c][i2015,:]) for c in conds],
    "alpha_lifetime_2019": [np.median(alpha[c][i2019,:]) for c in conds],
}).to_csv("infilling_work/harmonised/item2_ch4_attribution.csv", index=False)
print("\nwrote infilling_work/harmonised/item2_ch4_attribution.csv")
