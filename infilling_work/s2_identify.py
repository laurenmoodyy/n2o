"""
Scenario completeness inventory -- identifies which vetted AR6 scenarios
report a full species set (the pipeline's completeness filter), tags with
WGIII category, and splits into 'retained' (pass the filter) / 'excluded'
(fail it).

Filter species (must report all, decadal 2020-2100 non-NaN):
  Emissions|CO2, Emissions|CO2|AFOLU,
  Emissions|CO2|Energy and Industrial Processes,
  Emissions|BC, Emissions|OC, Emissions|NOx, Emissions|CO, Emissions|VOC

UPDATED 2026-09-15 (AFOLU decision, item 5): Emissions|CH4|AFOLU and
Emissions|N2O|AFOLU REMOVED from the filter. They were required here even
though nothing in the N2O-focused sweep scripts reads the values (see
project_ar6_infilling memory / item 1 of that check-in) -- keeping them in
the filter meant a scenario missing ONLY those two values was excluded for
no functional reason, and would have silently re-excluded the very
scenarios Step 3 recovers once Step 3 also stops infilling them (item 5a).

Also records CH4/N2O/Sulfur total availability (used downstream but not
gated on here, since every vetted scenario reports them).
"""
import numpy as np
import pandas as pd

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
META = "data/AR6-metadata-vetted.csv"
DEC = [str(y) for y in range(2020, 2101, 10)]  # 2020..2100

FILTER_VARS = [
    "Emissions|CO2",
    "Emissions|CO2|AFOLU",
    "Emissions|CO2|Energy and Industrial Processes",
    "Emissions|BC",
    "Emissions|OC",
    "Emissions|NOx",
    "Emissions|CO",
    "Emissions|VOC",
]
# still recorded (for the inventory / methods-log diagnostics) but NOT
# gating -- CH4|AFOLU/N2O|AFOLU are informational only from here on.
EXTRA_VARS = ["Emissions|CH4", "Emissions|N2O", "Emissions|Sulfur",
             "Emissions|CH4|AFOLU", "Emissions|N2O|AFOLU"]
ALL_VARS = FILTER_VARS + EXTRA_VARS

meta = pd.read_csv(META, low_memory=False)
cat = meta.set_index(["Model", "Scenario"])["Category"]

have = {v: set() for v in ALL_VARS}
rows_seen = 0
for chunk in pd.read_csv(RAW, chunksize=200_000):
    m = chunk["Variable"].isin(ALL_VARS)
    if not m.any():
        continue
    sub = chunk.loc[m]
    dec_present = [c for c in DEC if c in sub.columns]
    ok = sub[dec_present].notna().all(axis=1) & (len(dec_present) == len(DEC))
    for (v, mdl, scn), good in zip(
        sub[["Variable", "Model", "Scenario"]].itertuples(index=False, name=None), ok
    ):
        if good:
            have[v].add((mdl, scn))
    rows_seen += len(chunk)

print("rows scanned:", rows_seen)
for v in ALL_VARS:
    print(f"  {v:52s} complete-decadal scenarios: {len(have[v])}")

complete = set.intersection(*(have[v] for v in FILTER_VARS))
print(f"\nScenarios passing the (updated, AFOLU-free) completeness filter: {len(complete)}")

recs = []
for (mdl, scn) in sorted(cat.index):
    c = cat.loc[(mdl, scn)]
    if not isinstance(c, str) or not c.startswith("C"):
        continue
    passes = (mdl, scn) in complete
    recs.append({
        "Model": mdl, "Scenario": scn, "Category": c,
        "passes_filter": passes,
        "has_CH4_total": (mdl, scn) in have["Emissions|CH4"],
        "has_N2O_total": (mdl, scn) in have["Emissions|N2O"],
        "has_Sulfur": (mdl, scn) in have["Emissions|Sulfur"],
        "has_CH4_AFOLU": (mdl, scn) in have["Emissions|CH4|AFOLU"],
        "has_N2O_AFOLU": (mdl, scn) in have["Emissions|N2O|AFOLU"],
        **{f"has_{v.split('|',1)[1].replace('|','_')}": (mdl, scn) in have[v] for v in FILTER_VARS},
    })
df = pd.DataFrame(recs)
df.to_csv("infilling_work/s2_scenario_inventory.csv", index=False)

print("\nPer-category: passes filter / total vetted")
tab = df.groupby("Category")["passes_filter"].agg(["sum", "count"])
tab["excluded"] = tab["count"] - tab["sum"]
print(tab.rename(columns={"sum": "retained", "count": "vetted"}))

print("\nAmong EXCLUDED scenarios, which filter var is missing (count):")
exc = df[~df.passes_filter]
for v in FILTER_VARS:
    col = f"has_{v.split('|',1)[1].replace('|','_')}"
    print(f"  {v:52s} missing in {int((~exc[col]).sum())} / {len(exc)} excluded")
print("\n(informational only, not gating) missing CH4|AFOLU:", int((~exc.has_CH4_AFOLU).sum()),
      " missing N2O|AFOLU:", int((~exc.has_N2O_AFOLU).sum()))
