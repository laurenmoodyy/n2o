"""
STEP A1 -- emissions source swap: verify the 1750-2015 RCMIP history / 2015+
harmonised-file join is continuous, before building anything on top of it.

No gap-fill, no fading correction on this path: the harmonised file already
agrees with RCMIP at 2015 (that's the whole premise of the migration), so
the join is a straight splice, not a reconciliation. The 2020.5-2025.5
gap-fill / harmonize_to_rcmip() splice logic that the raw-space path needs
stays exactly where it is, in the five protected sweep scripts -- it is
simply never called by this new path. Nothing here touches those files.
"""
import numpy as np
import pandas as pd
from fair import FAIR
from fair.io import read_properties

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"

# ------------------------------------------------------------ load harmonised file
h = pd.read_csv(HARM)
assert h.shape == (23411, 91), f"unexpected shape {h.shape}"
h["sp"] = h.Variable.str.replace("AR6 climate diagnostics|Harmonized|Emissions|", "", regex=False)
year_cols = [c for c in h.columns if c.isdigit()]
assert year_cols[0] == "2015" and year_cols[-1] == "2100" and len(year_cols) == 86

n_scen_all = h[["Model", "Scenario"]].drop_duplicates().shape[0]
print(f"harmonised file: {h.shape[0]} rows, {n_scen_all} scenarios, {h.Variable.nunique()} variables, "
      f"years {year_cols[0]}-{year_cols[-1]}")

# ------------------------------------------------------------ N2O(2015) check
n2o = h[h.sp == "N2O"]
n2o_2015 = n2o["2015"].astype(float)
print(f"\nN2O(2015): all scenarios = {n2o_2015.eq(10900.0).all()}  "
      f"(n={len(n2o_2015)}, mean={n2o_2015.mean():.6f}, std={n2o_2015.std():.9f}, "
      f"min={n2o_2015.min()}, max={n2o_2015.max()})")

# ------------------------------------------------------------ NaN / duplicate check
print("\nNaN check (any NaN in any year column, any row):", h[year_cols].isna().any().any())
dup = h.duplicated(subset=["Model", "Scenario", "Variable"]).sum()
print("duplicate (Model,Scenario,Variable) rows:", dup)

# ------------------------------------------------------------ RCMIP @ 2015 (FaIR's own fill_from_rcmip)
f = FAIR()
f.define_time(1750, 2100, 1)
f.define_configs(["a"])
species, properties = read_properties()
f.define_species(species, properties)
f.define_scenarios(["ssp245"])
f.allocate()
f.fill_from_rcmip()
# NOTE: no NOx correction here, deliberately. See methods_text/nox_correction_note.md --
# AR6's harmonised NOx matches fill_from_rcmip()'s uncorrected value at 2015 to 10
# significant figures, so uncorrected is the internally-consistent choice for this join.
tp = np.asarray(f.timepoints)
i2015 = int(np.argmin(np.abs(tp - 2015.5)))

# FaIR specie name -> AR6 harmonised "sp" name, and any unit conversion needed
# (both files use the same units per species, confirmed in the item-1 check;
# re-verified explicitly below rather than assumed)
FAIR_TO_AR6 = {
    "BC": "BC", "OC": "OC", "Sulfur": "Sulfur", "NOx": "NOx", "CO": "CO", "VOC": "VOC",
    "CH4": "CH4", "N2O": "N2O", "NH3": "NH3", "SF6": "SF6",
    "HFC-125": "HFC|HFC125", "HFC-134a": "HFC|HFC134a", "HFC-143a": "HFC|HFC143a",
    "HFC-227ea": "HFC|HFC227ea", "HFC-23": "HFC|HFC23", "HFC-32": "HFC|HFC32",
    "HFC-4310mee": "HFC|HFC43-10",
    "CF4": "PFC|CF4", "C2F6": "PFC|C2F6", "C6F14": "PFC|C6F14",
}
UNIT_SCALE = {}  # filled in if a mismatch is found

# N2O: RCMIP/FaIR native unit is Mt N2O/yr, AR6 harmonised file reports kt N2O/yr --
# same Mt->kt unit mismatch already handled explicitly for CO2 FFI/AFOLU below.
# Pre-existing bug found and fixed here: this species-level loop had no scale factor
# for N2O even though this project's own record says this was fixed previously --
# it evidently was not saved to this file. Fixed now, unrelated to the NOx work below.
PER_SPECIES_SCALE = {"N2O": 1000.0}

rows = []
for fair_sp, ar6_sp in FAIR_TO_AR6.items():
    scale = PER_SPECIES_SCALE.get(fair_sp, 1.0)
    rc = float(f.emissions.sel(specie=fair_sp).isel(timepoints=i2015, config=0, scenario=0)) * scale
    ar_rows = h[h.sp == ar6_sp]
    if ar_rows.empty:
        rows.append(dict(species=ar6_sp, rcmip=rc, ar6=np.nan, note="not in harmonised file"))
        continue
    ar = float(ar_rows["2015"].median())  # median across scenarios (should be identical for all)
    ar_std = float(ar_rows["2015"].astype(float).std())
    rows.append(dict(species=ar6_sp, rcmip=rc, ar6=ar, ar6_std_across_scenarios=ar_std,
                     abs_diff=rc - ar, rel_diff=(rc / ar - 1) if ar != 0 else np.nan))

# CO2 FFI/AFOLU need explicit unit check: RCMIP internal units are Gt, AR6 file is Mt
for fair_sp, ar6_sp, scale in [("CO2 FFI", "CO2|Energy and Industrial Processes", 1000.0),
                               ("CO2 AFOLU", "CO2|AFOLU", 1000.0)]:
    rc = float(f.emissions.sel(specie=fair_sp).isel(timepoints=i2015, config=0, scenario=0)) * scale
    ar_rows = h[h.sp == ar6_sp]
    ar = float(ar_rows["2015"].median())
    ar_std = float(ar_rows["2015"].astype(float).std())
    rows.append(dict(species=ar6_sp, rcmip=rc, ar6=ar, ar6_std_across_scenarios=ar_std,
                     abs_diff=rc - ar, rel_diff=(rc / ar - 1) if ar != 0 else np.nan))

df = pd.DataFrame(rows)
df.to_csv("infilling_work/harmonised/a1_join_continuity.csv", index=False)
pd.set_option("display.width", 160)
print("\n=== continuity: RCMIP (fill_from_rcmip @ 2015.5) vs AR6 harmonised (2015) ===")
print(df.to_string(index=False))

valid = df.dropna(subset=["abs_diff"])
worst_abs = valid.loc[valid.abs_diff.abs().idxmax()]
worst_rel = valid.dropna(subset=["rel_diff"]).loc[valid.dropna(subset=["rel_diff"]).rel_diff.abs().idxmax()]
print(f"\nlargest ABS discrepancy: {worst_abs.species}  {worst_abs.abs_diff:.6g}")
print(f"largest REL discrepancy: {worst_rel.species}  {100*worst_rel.rel_diff:.6f}%")

# ------------------------------------------------------------ per-category scenario survival
meta = pd.read_csv(META, low_memory=False)
cat = meta.set_index(["Model", "Scenario"])["Category"]
harm_scen = set(zip(h.Model, h.Scenario))
recs = []
for cval in [f"C{i}" for i in range(1, 9)]:
    vetted_this_cat = set(meta.loc[meta.Category == cval, ["Model", "Scenario"]].apply(tuple, axis=1))
    recs.append(dict(Category=cval, AR6_vetted=len(vetted_this_cat),
                     in_harmonised_file=len(vetted_this_cat & harm_scen)))
surv = pd.DataFrame(recs)
surv.loc["TOTAL"] = ["TOTAL", surv.AR6_vetted.sum(), surv.in_harmonised_file.sum()]
surv.to_csv("infilling_work/harmonised/a1_scenario_survival.csv", index=False)
print("\n=== scenario survival in harmonised file, per category, vs 1202 AR6-assessed ===")
print(surv.to_string(index=False))
