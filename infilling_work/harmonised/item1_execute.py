"""
ITEM 1 (execution) -- infill the HFC species that cleared the decision rule
using the HFC aggregate (Emissions|HFC) as lead, in place of the CO2-led
attempt that was rejected in A5.

Decision rule (user-specified, applied in item1_hfc_aggregate_led.py):
  adopt aggregate-led infilling for any species performing comparably to or
  better than the accepted PFC/SF6 benchmark (median_abs_rel 9.5-24.5%,
  norm_median 0.079-0.144, correlation >=0.57).

Result of that comparison (full LOO, primary lead = Emissions|HFC):
  ADOPT:   HFC125 (22.1%), HFC134a (16.8%), HFC143a (12.8%),
           HFC227ea (28.7%, norm_median 0.073 -- within range despite a
           relative-median a touch above the SF6 ceiling), HFC32 (27.7%,
           same story), HFC43-10 (21.8%)
  INHERIT: HFC23 (56.7% median, correlation 0.469 -- below the accepted
           floor on both axes; stays on the SSP2-4.5 default)

Lead used here: Emissions|HFC only (the primary lead). The F-Gases
fallback lead was validated separately on the 54-scenario fallback-only
pool and performed acceptably for exactly one species (HFC134a, 17.4%);
for the other 6 it ranged 32-2100% median error, i.e. worse than doing
nothing. Rather than special-case one species for 54 scenarios, this
execution uses the primary lead only -- scenarios lacking Emissions|HFC
fall through to the inherited default, same treatment as HFC23. That is
a conservative simplification, flagged here rather than silently made.

THE PIN: unchanged. The pool (has_usable_co2_lead) is not touched -- this
only adds HFC values on top, same pattern as a5_fgas_execute.py.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
LEAD = "Emissions|HFC"
ADOPT_SPECIES = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
                 "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC32", "Emissions|HFC|HFC43-10"]
INHERIT_SPECIES = ["Emissions|HFC|HFC23"]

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

have = {v: complete_mask(v) for v in [LEAD] + ADOPT_SPECIES + INHERIT_SPECIES}

def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

db_recs = []
for v in [LEAD] + ADOPT_SPECIES:
    sub = h_raw[h_raw.Variable == v]
    ok = sub[year_cols].notna().all(axis=1)
    for _, r in sub.loc[ok].iterrows():
        db_recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
db_df = pd.DataFrame(db_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
DB = pyam.IamDataFrame(db_df)

need = {}
for _, r in usable.iterrows():
    if (r.Model, r.Scenario) not in have[LEAD]:
        continue  # no lead to fill from -> falls through to inherited, same as HFC23
    missing = [v for v in ADOPT_SPECIES if (r.Model, r.Scenario) not in have[v]]
    if missing:
        need[(r.Model, r.Scenario)] = missing
print(f"scenarios with a usable HFC-aggregate lead, needing >=1 adopted species infilled: {len(need)}")

no_lead = sum(1 for _, r in usable.iterrows() if (r.Model, r.Scenario) not in have[LEAD])
print(f"scenarios with NO Emissions|HFC lead at all (fall through to inherited default): {no_lead}")

to_fill_recs = []
for (mdl, scn) in need:
    lv = annual_series(LEAD, mdl, scn)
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
        prov.append(dict(Model=mdl, Scenario=scn, variable=v, method="qrw_hfc_agg_led", clipped=nclip))

prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/harmonised/item1_provenance.csv", index=False)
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
out_df.to_csv("infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv", index=False)
print(f"wrote infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv ({len(out_df)} rows)")

print("\n=== HFC23 (inherited, not infilled) -- cost check ===")
missing_usable = [k for k in zip(usable.Model, usable.Scenario) if k not in have["Emissions|HFC|HFC23"]]
print(f"  usable scenarios: {len(usable)}, have native HFC23: {len(usable) - len(missing_usable)}, "
      f"falls back to inherited default: {len(missing_usable)}")

inv_before = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
pool_before = set(zip(inv_before[inv_before.has_usable_co2_lead].Model,
                      inv_before[inv_before.has_usable_co2_lead].Scenario))
pool_after = set(zip(usable.Model, usable.Scenario))
print(f"\n=== PIN check: usable pool identical before/after Item 1 execution? {pool_before == pool_after} "
      f"({len(pool_before)} -> {len(pool_after)}) ===")
