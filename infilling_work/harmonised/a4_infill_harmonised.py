"""
STEP A4 -- silicone infilling in HARMONISED space.

Same method as the raw-space work (Lamboll et al. 2020, silicone
QuantileRollingWindows, led by Emissions|CO2), but:
  * infiller database = the complete-species subset of the harmonised file
    ITSELF (not a raw-space database) -- this is what AR6 did.
  * scope: core (CO2 EIP, CO2 AFOLU, CH4, N2O) + aerosol/reactive
    (BC, OC, Sulfur, NOx, CO, VOC, NH3) only. F-gases are Step A5, not here.
  * AFOLU decision carried over: CH4|AFOLU / N2O|AFOLU are not infilled and
    not required (there is no such split in the harmonised file at all --
    AR6's own harmonisation only reports CH4/N2O totals, never a fossil/
    land-use split -- so this is moot on this path, not a fresh decision).
  * CO2 sub-sectors: harmonised CO2 = AFOLU + EIP EXACTLY (checked: residual
    2.9e-11, pure float noise -- no Other/Waste bucket the way raw v1.1 has
    for ~28.6% of scenarios). Missing sub-sector = total - the other,
    unconditionally exact here, not an approximation.

THE PIN (species availability never gates inclusion), implemented here:
  `harmonised_completeness()` below does NOT filter on BC/OC/Sulfur/NOx/CO/
  VOC/NH3/CH4/N2O/CO2-subsector availability at all -- every one of those
  gets infilled if missing, never used to exclude a scenario. The only two
  things that CAN leave a scenario unusable on this path are structural,
  not species-availability:
    (a) the scenario is not in the harmonised file at all (AR6 never
        harmonised it -- nothing to infill FROM), or
    (b) the scenario has no usable CO2 lead (neither total CO2 nor both
        sub-sectors) -- the infilling lead itself, not a follower species.
  Both are reported explicitly per category, not silently dropped.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"

LEAD = "Emissions|CO2"
CO2_AFOLU, CO2_EIP = "Emissions|CO2|AFOLU", "Emissions|CO2|Energy and Industrial Processes"
CORE = ["Emissions|CH4", "Emissions|N2O"]                    # CO2 sub-sectors handled by difference
AEROSOL = ["Emissions|BC", "Emissions|OC", "Emissions|Sulfur", "Emissions|NOx",
          "Emissions|CO", "Emissions|VOC", "Emissions|NH3"]
QRW_SPECIES = CORE + AEROSOL           # everything infilled via silicone (not CO2 sub-sectors)
ALL_TARGET_SPECIES = QRW_SPECIES + [CO2_AFOLU, CO2_EIP]

h_raw = pd.read_csv(HARM)
h_raw["Variable"] = h_raw["Variable"].str.replace(
    "AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h_raw.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]

meta = pd.read_csv(META, low_memory=False)
cat_of = meta.set_index(["Model", "Scenario"])["Category"]
vetted = set(cat_of.index)

# ------------------------------------------------------------ completeness (THE PIN)
def complete_mask(var):
    sub = h_raw[h_raw.Variable == var]
    ok = sub[year_cols].notna().all(axis=1)
    return set(zip(sub.loc[ok, "Model"], sub.loc[ok, "Scenario"]))

def colname(v):
    return "has_" + v.replace("Emissions|", "").replace("|", "_").replace(" ", "_")

have = {v: complete_mask(v) for v in [LEAD, CO2_AFOLU, CO2_EIP] + QRW_SPECIES}
has_lead = have[LEAD] | (have[CO2_AFOLU] & have[CO2_EIP])
in_harm_file = set(zip(h_raw.Model, h_raw.Scenario))

recs = []
for (mdl, scn), c in cat_of.items():
    if not (isinstance(c, str) and c.startswith("C")):
        continue
    in_file = (mdl, scn) in in_harm_file
    lead_ok = (mdl, scn) in has_lead
    row = dict(Model=mdl, Scenario=scn, Category=c,
              in_harmonised_file=in_file, has_usable_co2_lead=lead_ok)
    for v in QRW_SPECIES + [CO2_AFOLU, CO2_EIP]:
        row[colname(v)] = (mdl, scn) in have[v]
    recs.append(row)
inv = pd.DataFrame(recs)
inv.to_csv("infilling_work/harmonised/a4_scenario_inventory.csv", index=False)

usable = inv[inv.has_usable_co2_lead].copy()      # PIN: this is the ONLY gate
unusable_not_in_file = inv[~inv.in_harmonised_file]
unusable_no_lead = inv[inv.in_harmonised_file & ~inv.has_usable_co2_lead]
print(f"AR6-vetted C1-C8 scenarios: {len(inv)}")
print(f"  not in harmonised file at all: {len(unusable_not_in_file)}")
print(f"  in file but no usable CO2 lead: {len(unusable_no_lead)}")
print(f"  usable (have a CO2 lead -> everything else gets infilled if missing): {len(usable)}")

complete_outright = usable[[colname(v) for v in QRW_SPECIES] +
                          [colname(CO2_AFOLU), colname(CO2_EIP)]].all(axis=1)
print(f"  of which complete outright (all 11 + both CO2 sub-sectors): {int(complete_outright.sum())}")
print(f"  of which need >=1 species infilled: {int((~complete_outright).sum())}")

# ------------------------------------------------------------ infiller DB (complete-species subset of the file itself)
def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

db_vars = [LEAD, CO2_AFOLU, CO2_EIP] + QRW_SPECIES
db_recs = []
for v in db_vars:
    sub = h_raw[(h_raw.Variable == v)]
    ok = sub[year_cols].notna().all(axis=1)
    unit = sub["Unit"].iloc[0]
    for _, r in sub.loc[ok].iterrows():
        db_recs.append([r.Model, r.Scenario, "World", v, unit] + list(r[year_cols].astype(float)))
db_df = pd.DataFrame(db_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
DB = pyam.IamDataFrame(db_df)
print("\ninfiller DB (harmonised-space, complete-species subset), series per variable:")
for v in db_vars:
    print(f"  {v:48s} {int((db_df.variable==v).sum())}")

UNIT = db_df.drop_duplicates("variable").set_index("variable")["unit"].to_dict()

# ------------------------------------------------------------ batched infill
need = {}
for _, r in usable.iterrows():
    missing = [v for v in QRW_SPECIES if not bool(r[colname(v)])]
    if missing:
        need[(r.Model, r.Scenario)] = missing
print(f"\nscenarios needing >=1 QRW-infilled species: {len(need)}")

to_fill_recs = []
for (mdl, scn) in need:
    lv = annual_series(LEAD, mdl, scn)
    if lv is None:
        # fall back to CO2 total = AFOLU + EIP (exact in this file) for the
        # handful of scenarios that report both sub-sectors but not the total
        af, ei = annual_series(CO2_AFOLU, mdl, scn), annual_series(CO2_EIP, mdl, scn)
        lv = None if (af is None or ei is None) else af + ei
    if lv is None:
        continue
    to_fill_recs.append([mdl, scn, "World", LEAD, UNIT[LEAD]] + list(lv))
to_fill = pyam.IamDataFrame(pd.DataFrame(
    to_fill_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS))
req_vars = sorted({v for vs in need.values() for v in vs})
print(f"infilling {req_vars}\n  for {len(to_fill_recs)} scenarios (lead {LEAD}) ...")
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
        prov.append(dict(Model=mdl, Scenario=scn, variable=v, method="qrw", clipped=nclip,
                         vmin=float(vals.min()), vmax=float(vals.max())))

# CO2 sub-sectors by exact difference (harmonised CO2 = AFOLU + EIP, verified)
for _, r in usable.iterrows():
    mdl, scn = r.Model, r.Scenario
    tot = annual_series(LEAD, mdl, scn)
    afolu = annual_series(CO2_AFOLU, mdl, scn)
    eip = annual_series(CO2_EIP, mdl, scn)
    if not bool(r[colname(CO2_AFOLU)]) and tot is not None and eip is not None:
        vals = tot - eip
        out_rows.append((mdl, scn, CO2_AFOLU, "Mt CO2/yr", vals))
        prov.append(dict(Model=mdl, Scenario=scn, variable=CO2_AFOLU, method="diff:total-EIP (exact)"))
    if not bool(r[colname(CO2_EIP)]) and tot is not None and afolu is not None:
        vals = tot - afolu
        out_rows.append((mdl, scn, CO2_EIP, "Mt CO2/yr", vals))
        prov.append(dict(Model=mdl, Scenario=scn, variable=CO2_EIP, method="diff:total-AFOLU (exact)"))

prov_df = pd.DataFrame(prov)
prov_df.to_csv("infilling_work/harmonised/a4_provenance.csv", index=False)
print(f"\nwrote {len(out_rows)} infilled series")
print(prov_df.method.value_counts().to_string())
fails = prov_df[prov_df.method.str.startswith("FAILED")]
print("FAILED:", len(fails))

# ------------------------------------------------------------ output CSV (harmonised-format AR6 layout)
recs2 = []
for mdl, scn, v, unit, vals in out_rows:
    d = dict(Model=mdl, Scenario=scn, Region="World",
            Variable="AR6 climate diagnostics|Harmonized|" + v, Unit=unit)
    d.update({str(y): val for y, val in zip(OUT_YEARS, vals)})
    recs2.append(d)
out_cols = ["Model", "Scenario", "Region", "Variable", "Unit"] + [str(y) for y in OUT_YEARS]
out_df = pd.DataFrame(recs2, columns=out_cols)
out_df.to_csv("infilling_work/harmonised/infilled_emissions_harmonised.csv", index=False)
print(f"\nwrote infilling_work/harmonised/infilled_emissions_harmonised.csv ({len(out_df)} rows)")

# ------------------------------------------------------------ per-category summary (item-6 analogue)
got = prov_df[~prov_df.method.astype(str).str.startswith("FAILED")].groupby(
    ["Model", "Scenario"]).variable.apply(set).to_dict()
summary_rows = []
for cval in [f"C{i}" for i in range(1, 9)]:
    sub = inv[inv.Category == cval]
    not_in_file = int((~sub.in_harmonised_file).sum())
    no_lead = int((sub.in_harmonised_file & ~sub.has_usable_co2_lead).sum())
    us = sub[sub.has_usable_co2_lead]
    complete = us[[colname(v) for v in QRW_SPECIES] +
                 [colname(CO2_AFOLU), colname(CO2_EIP)]].all(axis=1)
    n_complete = int(complete.sum())
    n_need_infill = len(us) - n_complete
    # how many of the need-infill ones actually got everything they needed
    n_recovered = 0
    for _, r in us[~complete].iterrows():
        need_here = ([v for v in QRW_SPECIES if not bool(r[colname(v)])] +
                    ([CO2_AFOLU] if not bool(r[colname(CO2_AFOLU)]) else []) +
                    ([CO2_EIP] if not bool(r[colname(CO2_EIP)]) else []))
        gotten = got.get((r.Model, r.Scenario), set())
        if all(v in gotten for v in need_here):
            n_recovered += 1
    summary_rows.append(dict(Category=cval, AR6_vetted=len(sub),
                             not_in_harmonised_file=not_in_file, no_usable_CO2_lead=no_lead,
                             complete_outright=n_complete, needed_infilling=n_need_infill,
                             recovered_by_infilling=n_recovered,
                             still_unusable=n_need_infill - n_recovered,
                             total_usable=n_complete + n_recovered))
summ = pd.DataFrame(summary_rows)
summ.loc["TOTAL"] = ["TOTAL"] + summ.iloc[:, 1:].sum().tolist()
summ.to_csv("infilling_work/harmonised/a4_per_category_summary.csv", index=False)
print("\n=== HARMONISED-SPACE per-category summary ===")
print(summ.to_string(index=False))
