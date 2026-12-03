"""
ITEM 1b -- is the inherited HFC default (RCMIP/SSP2-4.5, used whenever a
scenario lacks an HFC-aggregate lead) meaningfully pre-Kigali relative to
an available Kigali-consistent alternative? Number only; no change made.

NOT a FaIR sweep: f.fill_from_rcmip() is used purely to read the RCMIP
emissions tables FaIR ships with (a data-loading call, not f.run()). The
concentration/forcing calculation below is a hand-written single-box
linear decay, using the exact formulas FaIR itself uses for these gases
(fair/gas_cycle/forward.py::step_concentration and
fair/forcing/minor.py::calculate_linear_forcing) with the same species
lifetimes / radiative efficiencies / molecular weights from
data/species_configs_properties_calibration1.4.1.csv. This is valid
because HFCs in this calibration are single-box, constant-lifetime gases
(partition_fraction0=1, iirf_uptake=iirf_temperature=iirf_airborne=0 for
all seven -- confirmed by inspection), so the ODE is exactly linear and a
central-estimate (no climate-config ensemble) calculation is sufficient
for a scoping number, not a full run.

Because the two SSP paths share identical historical emissions up to
harmonisation, only the POST-DIVERGENCE difference matters, and because
the ODE is linear, integrating the *difference* in emissions directly
(rather than integrating each path separately and subtracting 2100
concentrations) is equivalent and avoids carrying baseline concentration
/ pre-2015 spin-up at all.
"""
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties

SPECIES_PROPERTIES_PATH = "data/species_configs_properties_calibration1.4.1.csv"
HFC_MAP = {  # harmonised-file species name -> FaIR species name
    "HFC125": "HFC-125", "HFC134a": "HFC-134a", "HFC143a": "HFC-143a",
    "HFC227ea": "HFC-227ea", "HFC23": "HFC-23", "HFC32": "HFC-32", "HFC43-10": "HFC-4310mee",
}

sp_props = pd.read_csv(SPECIES_PROPERTIES_PATH, index_col=0)
all_species, all_properties = read_properties(filename=SPECIES_PROPERTIES_PATH)

f = FAIR(ch4_method="thornhill2021")
f.define_time(1750, 2100, 1)
f.define_scenarios(["ssp245", "ssp126", "ssp119"])
f.define_configs(["central"])
f.define_species(all_species, all_properties)
f.allocate()
f.fill_from_rcmip()          # data load only -- no f.run() anywhere in this script
f.fill_species_configs(filename=SPECIES_PROPERTIES_PATH)

years = f.timepoints
E = {scn: f.emissions.loc[dict(scenario=scn, config="central")] for scn in ["ssp245", "ssp126", "ssp119"]}

print("=== 2100 HFC emissions, RCMIP paths (kt/yr) ===")
for hfc_key, hfc_name in HFC_MAP.items():
    row = [f"{scn}={float(E[scn].sel(specie=hfc_name)[-1]):.3f}" for scn in ["ssp245", "ssp126", "ssp119"]]
    print(f"  {hfc_key:10s} " + "  ".join(row))


def integrate_diff(alt_scn):
    """Linear single-box ODE for (alt - ssp245) concentration, per species,
    then convert to forcing via the same linear-forcing formula FaIR uses.
    Mirrors step_concentration()'s decay_rate/decay_factor exactly, but
    since this is a *difference* run baseline_concentration/baseline_emissions
    cancel and partition_fraction=1 (single box) for every HFC here.
    """
    out = {}
    for hfc_key, hfc_name in HFC_MAP.items():
        lifetime = float(sp_props.loc[hfc_name, "unperturbed_lifetime0"])
        mw = float(sp_props.loc[hfc_name, "molecular_weight"])
        rad_eff = float(sp_props.loc[hfc_name, "greenhouse_gas_radiative_efficiency"])
        mass_atmosphere = 5.1352e18
        molecular_weight_air = 28.97
        conc_per_emission = 1.0 / (mass_atmosphere / 1e18 * mw / molecular_weight_air)

        dE = (E[alt_scn].sel(specie=hfc_name) - E["ssp245"].sel(specie=hfc_name)).to_numpy().ravel()
        decay_rate = 1.0 / lifetime  # timestep = 1 yr, alpha_lifetime = 1 (no state feedback)
        decay_factor = np.exp(-decay_rate)
        gasbox = 0.0
        conc_series = np.zeros(len(dE))
        for t in range(len(dE)):
            gasbox_new = dE[t] * conc_per_emission * (1 - decay_factor) / decay_rate + gasbox * decay_factor
            conc_series[t] = 0.5 * (gasbox + gasbox_new)  # centre-of-timestep, matching FaIR's convention
            gasbox = gasbox_new
        # concentration is in ppt (fair.structure.units) but radiative_efficiency
        # is documented as W m-2 ppb-1 (fair.forcing.ghg docstring) -- caught this
        # unit mismatch myself (1000x too large on first pass) before reporting;
        # divide ppt -> ppb to match rad_eff's units.
        forcing_series = (conc_series / 1000.0) * rad_eff  # forcing_scale=1, tropospheric_adjustment=0 for all seven
        out[hfc_key] = dict(dC_2100=conc_series[-1], dF_2100=forcing_series[-1])
    return out


print("\n=== Delta vs SSP2-4.5 at 2100 (Kigali-consistent alternatives) ===")
results = {}
for alt in ["ssp126", "ssp119"]:
    r = integrate_diff(alt)
    results[alt] = r
    total_dF = sum(v["dF_2100"] for v in r.values())
    print(f"\n-- {alt} minus ssp245 --")
    for hfc_key, v in r.items():
        print(f"  {hfc_key:10s} dC_2100={v['dC_2100']:+.4f} ppt   dF_2100={v['dF_2100']:+.6f} W/m2")
    print(f"  TOTAL HFC forcing difference at 2100: {total_dF:+.5f} W/m2")

pd.DataFrame({alt: {k: v["dF_2100"] for k, v in r.items()} for alt, r in results.items()}).to_csv(
    "infilling_work/harmonised/item1b_kigali_forcing_diff.csv")
print("\nwrote infilling_work/harmonised/item1b_kigali_forcing_diff.csv")
print("\nNO CHANGE MADE -- default remains SSP2-4.5 pending your decision.")
