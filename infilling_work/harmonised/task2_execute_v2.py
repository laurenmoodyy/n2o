"""
TASK 2, tier 2 method change -- switch from plain QuantileRollingWindows
(independent per-species regression, does not conserve the aggregate) to
silicone.multiple_infillers.DecomposeCollectionTimeDepRatio (purpose-built
to apportion a reported aggregate so components sum back to it exactly).

Decision, for the record: QRW's tier-2 errors were smaller per species but
systematically negative (median -15.0% against the scenario's own reported
total, 99.7% of scenario-years off by >1%) -- a one-directional shortfall
that accumulates in total HFC forcing. The decomposer's per-species errors
are larger (HFC23 worst: 53.8% -> 119% median; 5 of 7 species individually
worse) but exactly cancel in the aggregate by construction, which is what
matters for total forcing. Accepted cost, not mitigated: no hybrid, no
rescaling, no HFC23 carve-out -- uniformity holds across all 7 species.

Unit fix required to call the class at all: the harmonised file's
Emissions|HFC is reported in kt HFC134a-equiv/yr, but
DecomposeCollectionTimeDepRatio always builds its internal component-sum
in Mt CO2-equiv/yr and does a strict string check against the aggregate's
own unit -- it does not reconcile two valid-but-different equivalence
conventions itself. Fixed here by converting the reported total to Mt
CO2-equiv/yr before calling it (x1.3, AR5GWP100's GWP100 for HFC134a,
which is the metric_name passed through).

Tier 1 (reports directly) and tier 3 (estimate from CO2, QRW) are
UNCHANGED from task2_execute.py.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables, DecomposeCollectionTimeDepRatio

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
AGG = "Emissions|HFC"
LEAD_TIER3 = "Emissions|CO2"
HFC = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
      "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32", "Emissions|HFC|HFC43-10"]
HFC134A_GWP100_AR5 = 1300.0  # kt HFC134a-equiv/yr -> Mt CO2-equiv/yr conversion factor = GWP/1000 = 1.3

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

have = {v: complete_mask(v) for v in [AGG, LEAD_TIER3] + HFC}

def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

# ------------------------------------------------------------ same tier classification as task2_execute.py
tiers = {}
for key in usable_keys:
    for sp in HFC:
        if key in have[sp]:
            t = 1
        elif key in have[AGG]:
            t = 2
        else:
            t = 3
        tiers[(key, sp)] = t

need2 = {}
need3 = {}
for key in usable_keys:
    m2 = [sp for sp in HFC if tiers[(key, sp)] == 2]
    if m2:
        need2[key] = m2
    m3 = [sp for sp in HFC if tiers[(key, sp)] == 3]
    if m3:
        need3[key] = m3
print(f"tier 2 (split via decomposer): {len(need2)} scenarios")
print(f"tier 3 (CO2-led, unchanged): {len(need3)} scenarios")

# ============================================================ TIER 2 -- DecomposeCollectionTimeDepRatio
# donor db: every scenario in the harmonised file with the aggregate AND all 7 components complete
donor_keys = set.intersection(*[have[sp] for sp in HFC]) & have[AGG]
print(f"tier-2 donor pool (agg + all 7 components complete): {len(donor_keys)}")

def build_db(vars_, keys=None, agg_to_co2=False):
    recs = []
    for v in vars_:
        sub = h_raw[h_raw.Variable == v]
        ok = sub[year_cols].notna().all(axis=1)
        sub = sub.loc[ok]
        if keys is not None:
            sub = sub[sub.apply(lambda r: (r.Model, r.Scenario) in keys, axis=1)]
        for _, r in sub.iterrows():
            vals = list(r[year_cols].astype(float))
            unit = UNIT[v]
            if agg_to_co2 and v == AGG:
                vals = [x * HFC134A_GWP100_AR5 / 1000.0 for x in vals]
                unit = "Mt CO2-equiv/yr"
            recs.append([r.Model, r.Scenario, "World", v, unit] + vals)
    return pd.DataFrame(recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)

donor_df = build_db([AGG] + HFC, donor_keys)
DB2 = pyam.IamDataFrame(donor_df)

to_fill2_df = build_db([AGG], set(need2.keys()), agg_to_co2=True)
to_fill2 = pyam.IamDataFrame(to_fill2_df)

decomposer = DecomposeCollectionTimeDepRatio(DB2)
result2 = decomposer.infill_components(AGG, HFC, to_fill2, metric_name="AR5GWP100")
ts2 = result2.timeseries()
print(f"tier 2: decomposer predicted {ts2.shape[0]} (scenario, species) series "
      f"for {len(need2)} scenarios x 7 species")

# ============================================================ TIER 3 -- unchanged, QRW led by CO2
db3 = build_db([LEAD_TIER3] + HFC)
DB3 = pyam.IamDataFrame(db3)
to_fill3_recs = []
for (mdl, scn) in need3:
    lv = annual_series(LEAD_TIER3, mdl, scn)
    to_fill3_recs.append([mdl, scn, "World", LEAD_TIER3, UNIT[LEAD_TIER3]] + list(lv))
to_fill3 = pyam.IamDataFrame(pd.DataFrame(
    to_fill3_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))
req3 = sorted({v for vs in need3.values() for v in vs})
infilled3 = infill_all_required_variables(
    to_fill3.copy(), DB3, [LEAD_TIER3], required_variables_list=req3,
    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS, check_data_returned=True)
ts3 = infilled3.timeseries()

# ------------------------------------------------------------ assemble output + provenance
prov = []
out_rows = []
for (mdl, scn), missing in need2.items():
    for v in missing:
        g = ts2[(ts2.index.get_level_values("model") == mdl) &
               (ts2.index.get_level_values("scenario") == scn) &
               (ts2.index.get_level_values("variable") == v)]
        if g.empty:
            prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier="tier2_decompose", method="FAILED-empty"))
            continue
        vals = g.iloc[0].reindex(OUT_YEARS).to_numpy(float)
        nclip = int((vals < 0).sum())
        vals = np.clip(vals, 0.0, None)
        out_rows.append((mdl, scn, v, UNIT[v], vals))
        prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier="tier2_decompose", method="decompose_timedepratio", clipped=nclip))

for (mdl, scn), missing in need3.items():
    for v in missing:
        g = ts3[(ts3.index.get_level_values("model") == mdl) &
               (ts3.index.get_level_values("scenario") == scn) &
               (ts3.index.get_level_values("variable") == v)]
        if g.empty:
            prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier="tier3_co2_led", method="FAILED-empty"))
            continue
        vals = g.iloc[0].reindex(OUT_YEARS).to_numpy(float)
        nclip = int((vals < 0).sum())
        vals = np.clip(vals, 0.0, None)
        out_rows.append((mdl, scn, v, UNIT[v], vals))
        prov.append(dict(Model=mdl, Scenario=scn, variable=v, tier="tier3_co2_led", method="qrw", clipped=nclip))

prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/harmonised/task2_provenance_v2.csv", index=False)
print("\nmethod/tier breakdown:")
print(prov_df.groupby("tier").method.value_counts().to_string())
print("FAILED:", int(prov_df.method.eq("FAILED-empty").sum()))

recs_out = []
for mdl, scn, v, unit, vals in out_rows:
    d = dict(Model=mdl, Scenario=scn, Region="World",
            Variable="AR6 climate diagnostics|Harmonized|" + v, Unit=unit)
    d.update({str(y): val for y, val in zip(OUT_YEARS, vals)})
    recs_out.append(d)
out_cols = ["Model", "Scenario", "Region", "Variable", "Unit"] + [str(y) for y in OUT_YEARS]
out_df = pd.DataFrame(recs_out, columns=out_cols)
out_df.to_csv("infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv", index=False)
print(f"\nwrote infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv ({len(out_df)} rows) "
      f"-- supersedes task2_execute.py's QRW-tier-2 output")

# ------------------------------------------------------------ PIN check
inv_before = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
pool_before = set(zip(inv_before[inv_before.has_usable_co2_lead].Model,
                      inv_before[inv_before.has_usable_co2_lead].Scenario))
pool_after = usable_keys
print(f"\n=== PIN check: usable pool identical before/after tier-2 method change? {pool_before == pool_after} "
      f"({len(pool_before)} -> {len(pool_after)}) ===")

# ------------------------------------------------------------ full-population conservation re-verification (all 551 tier-2 scenarios)
weights_ar5 = {
    "Emissions|HFC|HFC125": 2.4384615384615387, "Emissions|HFC|HFC134a": 1.0,
    "Emissions|HFC|HFC143a": 3.6923076923076925, "Emissions|HFC|HFC227ea": 2.576923076923077,
    "Emissions|HFC|HFC23": 9.538461538461538, "Emissions|HFC|HFC32": 0.5207692307692308,
    "Emissions|HFC|HFC43-10": 1.2692307692307692,
}
tot = h_raw[h_raw.Variable == AGG].set_index(["Model", "Scenario"])[year_cols]
direct = {sp: h_raw[h_raw.Variable == sp].set_index(["Model", "Scenario"])[year_cols] for sp in HFC}
inf_lookup = out_df.copy()
inf_lookup["Variable"] = inf_lookup["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
inf_lookup = inf_lookup.set_index(["Model", "Scenario", "Variable"])
str_years = [str(y) for y in OUT_YEARS]

cons_rows = []
for (mdl, scn) in need2:
    total_vals = tot.loc[(mdl, scn)].astype(float)
    species_sum = np.zeros(len(year_cols))
    for sp in HFC:
        key = (mdl, scn)
        if key in have[sp]:
            v = direct[sp].loc[key].astype(float).to_numpy()
        else:
            v = inf_lookup.loc[(mdl, scn, sp)][str_years].astype(float).to_numpy()
        species_sum += v * weights_ar5[sp]
    for i, y in enumerate(OUT_YEARS):
        if y % 10 != 0:
            continue
        rt = total_vals.iloc[i]
        if rt == 0 or np.isnan(rt):
            continue
        cons_rows.append(dict(Model=mdl, Scenario=scn, year=y, species_sum_equiv=species_sum[i],
                              reported_total=rt, rel_diff=(species_sum[i] - rt) / rt))
cons = pd.DataFrame(cons_rows)
cons.to_csv("infilling_work/harmonised/task2_conservation_v2_full551.csv", index=False)
print(f"\n=== conservation re-check, full {len(need2)} tier-2 scenarios ({len(cons)} scenario-years) ===")
print(f"median: {cons.rel_diff.median():.6f}")
print(f"p5: {cons.rel_diff.quantile(.05):.6f}")
print(f"p95: {cons.rel_diff.quantile(.95):.6f}")
print(f"share off by >1%: {(cons.rel_diff.abs() > 0.01).mean():.4f}")
print(f"share off by >0.01%: {(cons.rel_diff.abs() > 0.0001).mean():.4f}")
print(f"max abs: {cons.rel_diff.abs().max():.8f}")
