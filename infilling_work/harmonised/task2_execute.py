"""
TASK 2 -- execute the uniform 3-tier HFC hierarchy for all 1183 usable
scenarios x 7 HFC species, superseding item1_execute.py (which only
covered tier 2 for 6 of 7 species and left tier 3 silently on the old
SSP2-4.5-copy default).

Hierarchy, same for every species, no exceptions:
  tier 1 -- reports the species directly            -> use as-is (no infilling)
  tier 2 -- reports Emissions|HFC (the total) only   -> split the total (HFC_agg lead)
  tier 3 -- reports neither                          -> estimate from Emissions|CO2

Decided by:
  Task 2b head-to-head (CO2-led vs SSP2-4.5-copy, scored against real
  reported values on every scenario that has them): CO2-led won on
  median_abs_rel for 6/7 species and on correlation for 7/7 (a copied
  fixed trajectory has ~zero correlation with scenario-varying actuals
  by construction) -- including HFC23, where it had been copied for
  every scenario. Nothing copies from SSP2-4.5 any more.

  Task 2d uniformity rule: no per-species exceptions. This applies tier 2
  (HFC_agg splitting) to HFC23 as well, even though Task 1's 10-fold
  re-validation shows HFC23's aggregate-led split (53.8% median, r=0.53)
  does not independently clear the PFC/SF6 accuracy bar that gated the
  other six species in Item 1. Flagged explicitly in the report this
  came from -- this is a deliberate consistency-over-accuracy trade,
  not an oversight, applying the same reasoning already accepted for
  dropping the F-Gases lead on HFC134a.

The Emissions|F-Gases lead is not used anywhere in this script.
THE PIN: unchanged -- has_usable_co2_lead is not touched, only read.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
LEAD_TIER2 = "Emissions|HFC"
LEAD_TIER3 = "Emissions|CO2"
HFC = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
      "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32", "Emissions|HFC|HFC43-10"]

h_raw = pd.read_csv(HARM)
h_raw["Variable"] = h_raw["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h_raw.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h_raw.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

a4_inv = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
usable = a4_inv[a4_inv.has_usable_co2_lead].copy()
usable_keys = set(zip(usable.Model, usable.Scenario))
print(f"usable pool: {len(usable_keys)}")

def complete_mask(var):
    sub = h_raw[h_raw.Variable == var]
    ok = sub[year_cols].notna().all(axis=1)
    return set(zip(sub.loc[ok, "Model"], sub.loc[ok, "Scenario"]))

have = {v: complete_mask(v) for v in [LEAD_TIER2, LEAD_TIER3] + HFC}

def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

def build_db(lead, species_list):
    recs = []
    for v in [lead] + species_list:
        sub = h_raw[h_raw.Variable == v]
        ok = sub[year_cols].notna().all(axis=1)
        for _, r in sub.loc[ok].iterrows():
            recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
    return pd.DataFrame(recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)

# ------------------------------------------------------------ classify every (scenario, species) into a tier
tiers = {}
tier_counts = {sp: dict(tier1=0, tier2=0, tier3=0) for sp in HFC}
for key in usable_keys:
    for sp in HFC:
        if key in have[sp]:
            t = 1
        elif key in have[LEAD_TIER2]:
            t = 2
        else:
            t = 3
        tiers[(key, sp)] = t
        tier_counts[sp][f"tier{t}"] += 1

print("\n=== tier counts per species ===")
tc = pd.DataFrame(tier_counts).T
tc["total"] = tc.sum(axis=1)
print(tc.to_string())

# ------------------------------------------------------------ tier 2: split the total (HFC_agg lead)
db2 = build_db(LEAD_TIER2, HFC)
DB2 = pyam.IamDataFrame(db2)
need2 = {}
for key in usable_keys:
    missing = [sp for sp in HFC if tiers[(key, sp)] == 2]
    if missing:
        need2[key] = missing
to_fill2_recs = []
for (mdl, scn) in need2:
    lv = annual_series(LEAD_TIER2, mdl, scn)
    to_fill2_recs.append([mdl, scn, "World", LEAD_TIER2, UNIT[LEAD_TIER2]] + list(lv))
to_fill2 = pyam.IamDataFrame(pd.DataFrame(
    to_fill2_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))
req2 = sorted({v for vs in need2.values() for v in vs})
print(f"\ntier 2: {len(need2)} scenarios need >=1 species split from the HFC total, species involved: {req2}")
infilled2 = infill_all_required_variables(
    to_fill2.copy(), DB2, [LEAD_TIER2], required_variables_list=req2,
    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS, check_data_returned=True)
ts2 = infilled2.timeseries()

# ------------------------------------------------------------ tier 3: estimate from CO2
db3 = build_db(LEAD_TIER3, HFC)
DB3 = pyam.IamDataFrame(db3)
need3 = {}
for key in usable_keys:
    missing = [sp for sp in HFC if tiers[(key, sp)] == 3]
    if missing:
        need3[key] = missing
to_fill3_recs = []
for (mdl, scn) in need3:
    lv = annual_series(LEAD_TIER3, mdl, scn)
    to_fill3_recs.append([mdl, scn, "World", LEAD_TIER3, UNIT[LEAD_TIER3]] + list(lv))
to_fill3 = pyam.IamDataFrame(pd.DataFrame(
    to_fill3_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))
req3 = sorted({v for vs in need3.values() for v in vs})
print(f"tier 3: {len(need3)} scenarios need >=1 species estimated from CO2, species involved: {req3}")
infilled3 = infill_all_required_variables(
    to_fill3.copy(), DB3, [LEAD_TIER3], required_variables_list=req3,
    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS, check_data_returned=True)
ts3 = infilled3.timeseries()

# ------------------------------------------------------------ assemble output + provenance
prov = []
out_rows = []
for (need, ts, tier_label) in [(need2, ts2, "tier2_split_from_total"), (need3, ts3, "tier3_co2_led")]:
    for (mdl, scn), missing in need.items():
        for v in missing:
            g = ts[(ts.index.get_level_values("model") == mdl) &
                  (ts.index.get_level_values("scenario") == scn) &
                  (ts.index.get_level_values("variable") == v)]
            if g.empty:
                prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier=tier_label, method="FAILED-empty"))
                continue
            vals = g.iloc[0].reindex(OUT_YEARS).to_numpy(float)
            nclip = int((vals < 0).sum())
            vals = np.clip(vals, 0.0, None)
            out_rows.append((mdl, scn, v, UNIT[v], vals))
            prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier=tier_label, method="qrw", clipped=nclip))

prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/harmonised/task2_provenance.csv", index=False)
print("\nmethod/tier breakdown:")
print(prov_df.groupby("tier").method.value_counts().to_string())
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
print(f"\nwrote infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv ({len(out_df)} rows) "
      f"-- supersedes item1_execute.py's output")

# ------------------------------------------------------------ PIN check
inv_before = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
pool_before = set(zip(inv_before[inv_before.has_usable_co2_lead].Model,
                      inv_before[inv_before.has_usable_co2_lead].Scenario))
pool_after = usable_keys
print(f"\n=== PIN check: usable pool identical before/after Task 2 execution? {pool_before == pool_after} "
      f"({len(pool_before)} -> {len(pool_after)}) ===")

# also save the tier table for Task 4
tc.to_csv("infilling_work/harmonised/task2_tier_counts.csv")
