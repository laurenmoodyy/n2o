"""
STEP A5 (execution) -- infill PFCs + SF6 only. HFCs are NOT infilled: the
cross-validation found individual HFC species poorly predicted by CO2
(median normalised error 17-30% for 5 of 7 species, heavy tails -- p95
normalised error >=0.86 for every one of the 7, meaning the worst 5% of
predictions are off by more than the variable's own scale), and a
correlation/example check confirmed this is real, not a near-zero-actual
relative-error artifact: HFC trajectories are governed largely by
Kigali-Amendment-style phase-down policy, a lever mostly independent of
CO2 mitigation ambition, so a CO2-led relationship genuinely doesn't
capture them. Left inherited (SSP2-4.5 default, the existing behaviour)
rather than infilled badly, per instructions.

THE PIN: unchanged from A4. The pool (has_usable_co2_lead) is not touched
by this file at all -- it only adds PFC/SF6 values on top.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
LEAD = "Emissions|CO2"
PFC = ["Emissions|PFC|CF4", "Emissions|PFC|C2F6", "Emissions|PFC|C6F14"]
SF6 = ["Emissions|SF6"]
INFILL_SPECIES = PFC + SF6
HFC_NOT_INFILLED = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
                   "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32",
                   "Emissions|HFC|HFC43-10"]

h_raw = pd.read_csv(HARM)
h_raw["Variable"] = h_raw["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h_raw.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h_raw.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

a4_inv = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
usable = a4_inv[a4_inv.has_usable_co2_lead].copy()

def complete_mask(var):
    sub = h_raw[h_raw.Variable == var]
    ok = sub[year_cols].notna().all(axis=1)
    return set(zip(sub.loc[ok, "Model"], sub.loc[ok, "Scenario"]))

have = {v: complete_mask(v) for v in [LEAD] + INFILL_SPECIES + HFC_NOT_INFILLED}

def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

# infiller DB (complete-species subset), PFC + SF6 only
db_recs = []
for v in [LEAD] + INFILL_SPECIES:
    sub = h_raw[h_raw.Variable == v]
    ok = sub[year_cols].notna().all(axis=1)
    for _, r in sub.loc[ok].iterrows():
        db_recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
db_df = pd.DataFrame(db_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
DB = pyam.IamDataFrame(db_df)

need = {}
for _, r in usable.iterrows():
    missing = [v for v in INFILL_SPECIES if (r.Model, r.Scenario) not in have[v]]
    if missing:
        need[(r.Model, r.Scenario)] = missing
print(f"scenarios needing >=1 of PFC/SF6 infilled: {len(need)}")

to_fill_recs = []
for (mdl, scn) in need:
    lv = annual_series(LEAD, mdl, scn)
    if lv is not None:
        to_fill_recs.append([mdl, scn, "World", LEAD, UNIT[LEAD]] + list(lv))
to_fill = pyam.IamDataFrame(pd.DataFrame(
    to_fill_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))
req_vars = sorted({v for vs in need.values() for v in vs})
infilled = infill_all_required_variables(
    to_fill.copy(), DB, [LEAD], required_variables_list=req_vars,
    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS, check_data_returned=True)
ts = infilled.timeseries()

prov = []
out_rows = []
for (mdl, scn), missing in need.items():
    for v in missing:
        g = ts[(ts.index.get_level_values("model") == mdl) &
              (ts.index.get_level_values("scenario") == scn) &
              (ts.index.get_level_values("variable") == v)]
        if g.empty:
            prov.append(dict(Model=mdl, Scenario=scn, variable=v, method="FAILED-empty"))
            continue
        vals = g.iloc[0].reindex(OUT_YEARS).to_numpy(float)
        nclip = int((vals < 0).sum())
        vals = np.clip(vals, 0.0, None)
        out_rows.append((mdl, scn, v, UNIT[v], vals))
        prov.append(dict(Model=mdl, Scenario=scn, variable=v, method="qrw", clipped=nclip))

prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/harmonised/a5_provenance.csv", index=False)
print("method breakdown:", prov_df.method.value_counts().to_dict())
print("FAILED:", int(prov_df.method.eq("FAILED-empty").sum()))

recs2 = []
for mdl, scn, v, unit, vals in out_rows:
    d = dict(Model=mdl, Scenario=scn, Region="World",
            Variable="AR6 climate diagnostics|Harmonized|" + v, Unit=unit)
    d.update({str(y): val for y, val in zip(OUT_YEARS, vals)})
    recs2.append(d)
out_cols = ["Model", "Scenario", "Region", "Variable", "Unit"] + [str(y) for y in OUT_YEARS]
out_df = pd.DataFrame(recs2, columns=out_cols)
out_df.to_csv("infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv", index=False)
print(f"wrote infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv ({len(out_df)} rows)")

# ------------------------------------------------------------ what HFCs not being infilled costs
print("\n=== cost of NOT infilling HFCs: how many usable scenarios still lack each HFC species ===")
rows = []
for v in HFC_NOT_INFILLED:
    missing_usable = [k for k in zip(usable.Model, usable.Scenario) if k not in have[v]]
    rows.append(dict(species=v, usable_scenarios=len(usable),
                     have_native=len(usable) - len(missing_usable),
                     missing_falls_back_to_inherited_default=len(missing_usable)))
cost = pd.DataFrame(rows)
cost.to_csv("infilling_work/harmonised/a5_hfc_not_infilled_cost.csv", index=False)
print(cost.to_string(index=False))

# ------------------------------------------------------------ verify the pool is unchanged (the pin check)
inv_before = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
pool_before = set(zip(inv_before[inv_before.has_usable_co2_lead].Model,
                      inv_before[inv_before.has_usable_co2_lead].Scenario))
pool_after = set(zip(usable.Model, usable.Scenario))
print(f"\n=== PIN check: usable pool identical before/after A5? {pool_before == pool_after} "
      f"({len(pool_before)} -> {len(pool_after)}) ===")
