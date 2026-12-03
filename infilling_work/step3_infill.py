"""
STEP 3 -- infill the missing emissions species for every AR6 scenario the
pipeline's completeness filter currently excludes.

UPDATED 2026-09-15 (AFOLU decision, item 5a): CH4|AFOLU and N2O|AFOLU are
NO LONGER INFILLED. They were 370 of the original 1418 infilled series,
including the species with the worst validation bias (N2O|AFOLU came out
~12% low), and nothing in the N2O-focused sweep scripts reads the
fossil/AFOLU split (see project_ar6_infilling memory). The completeness
filter (s2_identify.py) was updated in lockstep to stop requiring them --
see that file's docstring -- so no scenario recovered under the old filter
becomes unusable under the new one: the pool of scenarios needing
infilling shrank from 357 to 284 (73 scenarios that were ONLY missing
CH4|AFOLU/N2O|AFOLU now pass the filter directly, with zero infilling),
and the other 284 are recovered here exactly as before. 357 = 73 + 284:
every scenario the old pipeline made usable is still usable.

Method (from Step 2, infilling_work/STEP2_VALIDATION.md):
  * infiller database = raw AR6-reported Emissions|* of the 1202 vetted
    scenarios, linearly interpolated across reported decadal milestones
    2020-2100 (the pipeline's own recipe). NOT the AR6-harmonised infiller
    DB (that carries a +10-30% near-term aerosol bias into this pipeline's
    data space).
  * silicone QuantileRollingWindows, default settings.
  * BC / OC / NOx / CO / VOC / Sulfur ..... lead = Emissions|CO2 (total)
  * CO2|AFOLU or CO2|EIP (whichever missing) = CO2 total - reported other
    sub-sector (AR6's own approach; no scenario misses both).

No per-scenario leave-one-out: an excluded scenario cannot leak the very
species it is missing (those rows are absent from the DB), and its lead
rows (CO2/CH4/N2O) are 1 of ~1200 -> <0.1% self-influence on the QRW
median. AR6's own workflow likewise infills against the fixed DB.

Batched: one infill call per lead variable over ALL scenarios that need it.

Outputs
  infilling_work/infilled_emissions_AR6format.csv   (infilled rows only,
      AR6_Scenarios_Database_World_v1.1.csv layout, annual 2020-2100)
  infilling_work/step3_provenance.csv
  infilling_work/step3_recovery_summary.csv
"""
import warnings
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
META = "data/AR6-metadata-vetted.csv"
INVENTORY = "infilling_work/s2_scenario_inventory.csv"

DEC = list(range(2020, 2101, 10))
DECS = [str(y) for y in DEC]
OUT_YEARS = list(range(2020, 2101, 1))
TEMPLATE_YEARS = list(range(1995, 2101))

LEAD_CO2 = "Emissions|CO2"
CO2_AFOLU = "Emissions|CO2|AFOLU"
CO2_EIP = "Emissions|CO2|Energy and Industrial Processes"

# missing-species key -> (AR6 variable, unit, lead, inventory column)
# CH4|AFOLU / N2O|AFOLU removed 2026-09-15 (item 5a) -- see module docstring.
SPEC = {
    "BC":        ("Emissions|BC",        "Mt BC/yr",  LEAD_CO2, "has_BC"),
    "OC":        ("Emissions|OC",        "Mt OC/yr",  LEAD_CO2, "has_OC"),
    "NOx":       ("Emissions|NOx",       "Mt NO2/yr", LEAD_CO2, "has_NOx"),
    "CO":        ("Emissions|CO",        "Mt CO/yr",  LEAD_CO2, "has_CO"),
    "VOC":       ("Emissions|VOC",       "Mt VOC/yr", LEAD_CO2, "has_VOC"),
    "Sulfur":    ("Emissions|Sulfur",    "Mt SO2/yr", LEAD_CO2, "has_Sulfur"),
}
UNIT = {LEAD_CO2: "Mt CO2/yr", CO2_AFOLU: "Mt CO2/yr", CO2_EIP: "Mt CO2/yr",
        **{v[0]: v[1] for v in SPEC.values()}}
DB_VARS = [LEAD_CO2, CO2_AFOLU, CO2_EIP] + [v[0] for v in SPEC.values()]

# ---------------------------------------------------------------- read raw
meta = pd.read_csv(META, low_memory=False)
vetted = set(zip(meta.Model, meta.Scenario))
inv = pd.read_csv(INVENTORY)
excluded = inv[~inv.passes_filter].copy()
excluded_set = set(zip(excluded.Model, excluded.Scenario))
print(f"excluded scenarios to recover: {len(excluded_set)}")

print("reading raw AR6 rows ...", flush=True)
rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(DB_VARS) & ch.Region.eq("World") & [
        (a, b) in vetted for a, b in zip(ch.Model, ch.Scenario)]
    if m.any():
        rows.append(ch.loc[m])
raw = pd.concat(rows, ignore_index=True)
print(f"  {len(raw)} rows")

# decadal -> annual, per (model,scenario,variable)
def build_annual(df):
    out = {}
    v = df[DECS].to_numpy(float)
    ok = ~np.isnan(v).any(axis=1)
    for (mdl, scn, var), good, arr in zip(
        df[["Model", "Scenario", "Variable"]].itertuples(index=False, name=None), ok, v):
        if good:
            out[(mdl, scn, var)] = np.interp(OUT_YEARS, DEC, arr)
    return out

annual = build_annual(raw)
print(f"  {len(annual)} annual (scenario,variable) series")

# ---------------------------------------------------------------- infiller DB (once)
def idf_from_annual(keys):
    recs = []
    for (mdl, scn, var) in keys:
        recs.append([mdl, scn, "World", var, UNIT[var]] + list(annual[(mdl, scn, var)]))
    return pyam.IamDataFrame(pd.DataFrame(
        recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))

db_keys = [k for k in annual if k[2] in DB_VARS]
DB = idf_from_annual(db_keys)
print("infiller DB series per variable:")
for v in DB_VARS:
    print(f"  {v:48s} {sum(1 for k in db_keys if k[2] == v)}")

# ---------------------------------------------------------------- batched infill
prov = []
out_rows = []          # (model, scenario, ar6var, unit, annual_values)

by_lead = {LEAD_CO2: []}
for key, (ar6var, unit, lead, invcol) in SPEC.items():
    by_lead[lead].append((key, ar6var, invcol))

for lead, items in by_lead.items():
    # scenarios that (a) are missing >=1 of these species and (b) have the lead
    need = {}
    for r in excluded.itertuples(index=False):
        m, s = r.Model, r.Scenario
        if (m, s, lead) not in annual:
            continue
        invrow = inv[(inv.Model == m) & (inv.Scenario == s)].iloc[0]
        missing = [ar6var for (key, ar6var, invcol) in items if not bool(invrow[invcol])]
        if missing:
            need[(m, s)] = missing
    if not need:
        continue
    to_fill = idf_from_annual([(m, s, lead) for (m, s) in need])
    req_vars = sorted({v for vs in need.values() for v in vs})
    print(f"\ninfilling {req_vars} for {len(need)} scenarios (lead {lead}) ...", flush=True)
    infilled = infill_all_required_variables(
        to_fill.copy(), DB, [lead], required_variables_list=req_vars,
        cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS,
        check_data_returned=True)
    ts = infilled.timeseries()
    for (m, s), missing in need.items():
        for ar6var in missing:
            g = ts[(ts.index.get_level_values("model") == m) &
                   (ts.index.get_level_values("scenario") == s) &
                   (ts.index.get_level_values("variable") == ar6var)]
            if g.empty:
                prov.append(dict(model=m, scenario=s, category=inv.set_index(["Model","Scenario"]).loc[(m,s),"Category"],
                                 variable=ar6var, method="FAILED-empty", clipped=0, vmin=np.nan, vmax=np.nan))
                continue
            vals = g.iloc[0].reindex(OUT_YEARS).to_numpy(float)
            nclip = int((vals < 0).sum())
            vals = np.clip(vals, 0.0, None)
            out_rows.append((m, s, ar6var, UNIT[ar6var], vals))
            prov.append(dict(model=m, scenario=s,
                             category=inv.set_index(["Model","Scenario"]).loc[(m,s),"Category"],
                             variable=ar6var, method=f"qrw:{lead.split('|')[-1]}",
                             clipped=nclip, vmin=float(vals.min()), vmax=float(vals.max())))

# ---------------------------------------------------------------- CO2 sub-sectors by difference
inv_ix = inv.set_index(["Model", "Scenario"])
for r in excluded.itertuples(index=False):
    m, s, c = r.Model, r.Scenario, r.Category
    invrow = inv_ix.loc[(m, s)]
    tot = annual.get((m, s, LEAD_CO2))
    if not bool(invrow["has_CO2_AFOLU"]):
        eip = annual.get((m, s, CO2_EIP))
        if tot is not None and eip is not None:
            vals = tot - eip
            out_rows.append((m, s, CO2_AFOLU, "Mt CO2/yr", vals))
            prov.append(dict(model=m, scenario=s, category=c, variable=CO2_AFOLU,
                             method="diff:total-EIP", clipped=0,
                             vmin=float(vals.min()), vmax=float(vals.max())))
        else:
            prov.append(dict(model=m, scenario=s, category=c, variable=CO2_AFOLU,
                             method="FAILED-diff", clipped=0, vmin=np.nan, vmax=np.nan))
    if not bool(invrow["has_CO2_Energy and Industrial Processes"]):
        afolu = annual.get((m, s, CO2_AFOLU))
        if tot is not None and afolu is not None:
            vals = tot - afolu
            out_rows.append((m, s, CO2_EIP, "Mt CO2/yr", vals))
            prov.append(dict(model=m, scenario=s, category=c, variable=CO2_EIP,
                             method="diff:total-AFOLU", clipped=0,
                             vmin=float(vals.min()), vmax=float(vals.max())))
        else:
            prov.append(dict(model=m, scenario=s, category=c, variable=CO2_EIP,
                             method="FAILED-diff", clipped=0, vmin=np.nan, vmax=np.nan))

# ---------------------------------------------------------------- write
tmpl_cols = ["Model", "Scenario", "Region", "Variable", "Unit"] + [str(y) for y in TEMPLATE_YEARS]
recs = []
for m, s, var, unit, vals in out_rows:
    d = {c: "" for c in tmpl_cols}
    d.update(Model=m, Scenario=s, Region="World", Variable=var, Unit=unit)
    for y, val in zip(OUT_YEARS, vals):
        d[str(y)] = val
    recs.append(d)
out = pd.DataFrame(recs, columns=tmpl_cols)
out.to_csv("infilling_work/infilled_emissions_AR6format.csv", index=False)
prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/step3_provenance.csv", index=False)

print(f"\nwrote {len(out)} infilled rows -> infilling_work/infilled_emissions_AR6format.csv")
print("\nmethod breakdown:")
print(prov_df.method.str.replace(r':.*', '', regex=True).value_counts().to_string())
fails = prov_df[prov_df.method.str.startswith("FAILED")]
print(f"FAILED: {len(fails)}")
if len(fails):
    print(fails.to_string(index=False))
print("\nnegatives clipped (rows with any):")
print(prov_df[prov_df.clipped > 0].groupby("variable")["clipped"].agg(["size", "sum", "max"]).to_string() or "  none")

# ---------------------------------------------------------------- recovery
# CH4|AFOLU / N2O|AFOLU removed 2026-09-15 (item 5b) -- matches the filter
# in s2_identify.py, so nothing recovered under the old filter goes unrecovered here.
FILTER_VARS = ["Emissions|CO2", CO2_AFOLU, CO2_EIP, "Emissions|BC", "Emissions|OC",
               "Emissions|NOx", "Emissions|CO", "Emissions|VOC"]
COLMAP = {"Emissions|CO2": "has_CO2", CO2_AFOLU: "has_CO2_AFOLU",
          CO2_EIP: "has_CO2_Energy and Industrial Processes",
          "Emissions|BC": "has_BC", "Emissions|OC": "has_OC", "Emissions|NOx": "has_NOx",
          "Emissions|CO": "has_CO", "Emissions|VOC": "has_VOC"}
got = prov_df[~prov_df.method.str.startswith("FAILED")].groupby(["model", "scenario"]).variable.apply(set).to_dict()
rec = []
for r in excluded.itertuples(index=False):
    m, s, c = r.Model, r.Scenario, r.Category
    invrow = inv_ix.loc[(m, s)]
    have = {v for v, col in COLMAP.items() if bool(invrow[col])} | got.get((m, s), set())
    rec.append(dict(Model=m, Scenario=s, Category=c, recovered=all(v in have for v in FILTER_VARS)))
rec = pd.DataFrame(rec)
summ = rec.groupby("Category")["recovered"].agg(recovered="sum", excluded="count")
summ["still_missing"] = summ.excluded - summ.recovered
summ.to_csv("infilling_work/step3_recovery_summary.csv")
print("\n=== RECOVERY by category ===")
print(summ.to_string())
print(f"\nTOTAL recovered: {int(rec.recovered.sum())} / {len(rec)}")
if (~rec.recovered).any():
    print(rec[~rec.recovered].to_string(index=False))
