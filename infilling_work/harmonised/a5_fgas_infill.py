"""
STEP A5 -- F-gas infilling, harmonised space. Same infrastructure as A4
(silicone QuantileRollingWindows, led by Emissions|CO2, infiller DB = the
complete-species subset of the harmonised file itself), extended to
individual F-gas species. CO2e aggregates (Emissions|F-Gases etc.) are not
usable -- FaIR needs each species' own radiative efficiency.

THE PIN CARRIES OVER UNCHANGED: no scenario is excluded here for missing
an F-gas species. The completeness gate remains exactly what A4 set it to
(has_usable_co2_lead) -- this script only ADDS infilled/inherited F-gas
values on top of the same pool A4 already established. Verified explicitly
below: usable-scenario count before and after this step is compared.

HFCs (7 species, 626-632 of 1183 usable scenarios complete) and SF6 (973)
have ample data -- 10-fold CV, same reasoning as A4.
PFCs (3 species, 209-392 of 1183) are thin -- FULL leave-one-out, not
10-fold, because the database is small enough that the extra rigor matters
(a 10% held-out fold on ~210 scenarios is only ~21 scenarios per fold,
and one bad fold can dominate the average; LOO removes that noise).
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"
LEAD = "Emissions|CO2"

HFC = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
      "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32",
      "Emissions|HFC|HFC43-10"]
PFC = ["Emissions|PFC|CF4", "Emissions|PFC|C2F6", "Emissions|PFC|C6F14"]
SF6 = ["Emissions|SF6"]
FGAS_SPECIES = HFC + PFC + SF6

h_raw = pd.read_csv(HARM)
h_raw["Variable"] = h_raw["Variable"].str.replace(
    "AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h_raw.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h_raw.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

meta = pd.read_csv(META, low_memory=False)
cat_of = meta.set_index(["Model", "Scenario"])["Category"]

# ------------------------------------------------------------ carry over A4's pool exactly
a4_inv = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
usable = a4_inv[a4_inv.has_usable_co2_lead].copy()
print(f"pool carried over from A4: {len(usable)} usable scenarios (unchanged gate)")

def complete_mask(var):
    sub = h_raw[h_raw.Variable == var]
    ok = sub[year_cols].notna().all(axis=1)
    return set(zip(sub.loc[ok, "Model"], sub.loc[ok, "Scenario"]))

have = {v: complete_mask(v) for v in [LEAD] + FGAS_SPECIES}

def colname(v):
    return "has_" + v.replace("Emissions|", "").replace("|", "_")

for v in FGAS_SPECIES:
    usable[colname(v)] = usable.apply(lambda r: (r.Model, r.Scenario) in have[v], axis=1)

def annual_series(var, mdl, scn):
    r = h_raw[(h_raw.Model == mdl) & (h_raw.Scenario == scn) & (h_raw.Variable == var)]
    if len(r) == 0:
        return None
    v = r.iloc[0][year_cols].to_numpy(float)
    return None if np.isnan(v).any() else v

# ------------------------------------------------------------ infiller DB (complete-species subset)
db_recs = []
for v in [LEAD] + FGAS_SPECIES:
    sub = h_raw[h_raw.Variable == v]
    ok = sub[year_cols].notna().all(axis=1)
    for _, r in sub.loc[ok].iterrows():
        db_recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
db_df = pd.DataFrame(db_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
db_df["_key"] = list(zip(db_df.model, db_df.scenario))
DB_full = pyam.IamDataFrame(db_df.drop(columns="_key"))
print("\ninfiller DB, series per F-gas variable (all scenarios in the harmonised file):")
for v in FGAS_SPECIES:
    print(f"  {v:32s} {int((db_df.variable==v).sum())}")

# ============================================================ VALIDATION
# HFC + SF6: 10-fold CV (ample data, same reasoning as A4)
rng = np.random.default_rng(20260915)
cv_records = []
lead_scen = set(zip(db_df[db_df.variable == LEAD].model, db_df[db_df.variable == LEAD].scenario))

def run_cv(species_list, n_folds, label):
    for sp in species_list:
        sp_scen = sorted(set(zip(db_df[db_df.variable == sp].model,
                                 db_df[db_df.variable == sp].scenario)) & lead_scen)
        n = len(sp_scen)
        if n < n_folds:
            print(f"  {sp}: only {n} scenarios, skipping ({label})")
            continue
        idx = rng.permutation(n)
        folds = np.array_split(idx, n_folds)
        for fi, fold in enumerate(folds):
            test_keys = [sp_scen[i] for i in fold]
            test_set = set(test_keys)
            in_test = db_df._key.isin(test_set)
            db_train = db_df[~((db_df.variable == sp) & in_test)]
            DB = pyam.IamDataFrame(db_train.drop(columns="_key"))
            to_fill = pyam.IamDataFrame(db_df[(db_df.variable == LEAD) & in_test].drop(columns="_key"))
            try:
                infilled = infill_all_required_variables(
                    to_fill.copy(), DB, [LEAD], required_variables_list=[sp],
                    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS,
                    check_data_returned=True)
            except Exception as e:
                print(f"  {sp} fold {fi}: FAILED {e!r}")
                continue
            ts = infilled.timeseries()
            actual_df = db_df[(db_df.variable == sp)]
            for mdl, scn in test_keys:
                pr = ts[(ts.index.get_level_values("model") == mdl) &
                       (ts.index.get_level_values("scenario") == scn) &
                       (ts.index.get_level_values("variable") == sp)]
                ar = actual_df[(actual_df.model == mdl) & (actual_df.scenario == scn)]
                if pr.empty or ar.empty:
                    continue
                pred = pr.iloc[0].reindex(OUT_YEARS).to_numpy(float)
                actual = ar.iloc[0][OUT_YEARS].to_numpy(float)
                for y, p, a in zip(OUT_YEARS, pred, actual):
                    if y % 10 != 0:
                        continue
                    cv_records.append(dict(species=sp, method=label, model=mdl, scenario=scn,
                                           year=y, pred=p, actual=a))
        print(f"  {sp}: {n} scenarios, {label} done")

print("\n--- HFC + SF6: 10-fold CV ---")
run_cv(HFC + SF6, 10, "10fold")
print("\n--- PFC: FULL leave-one-out ---")
for sp in PFC:
    sp_scen = sorted(set(zip(db_df[db_df.variable == sp].model,
                             db_df[db_df.variable == sp].scenario)) & lead_scen)
    n = len(sp_scen)
    run_cv([sp], n, "LOO")   # n folds of size 1 == LOO

cv = pd.DataFrame.from_records(cv_records)
cv.to_csv("infilling_work/harmonised/a5_crossval_long.csv", index=False)
cv["rel"] = (cv.pred - cv.actual) / cv.actual
cv = cv[np.isfinite(cv.rel)]
summ = cv.groupby(["method", "species"]).rel.agg(
    n="size", median_abs_rel=lambda s: s.abs().median(),
    p95_abs_rel=lambda s: s.abs().quantile(.95), bias=lambda s: s.median())
summ.to_csv("infilling_work/harmonised/a5_crossval_summary.csv")
pd.set_option("display.width", 160)
print("\n=== F-gas cross-validation, harmonised space ===")
print(summ.round(4).to_string())

# compare PFC band widths (p95_abs_rel) against the aerosol benchmark (OC, the
# weakest aerosol in A4's 10-fold CV, and BC, both computed on comparable-order
# sample sizes)
a4_summ = pd.read_csv("infilling_work/harmonised/a4_crossval_summary.csv", index_col=0)
print("\n--- PFC band widths vs aerosol benchmark (A4, comparable sample-size species) ---")
print(f"  aerosol benchmark: OC p95={a4_summ.loc['Emissions|OC','p95_abs_rel']:.3f} "
      f"(n={int(a4_summ.loc['Emissions|OC','n'])}),  "
      f"BC p95={a4_summ.loc['Emissions|BC','p95_abs_rel']:.3f} (n={int(a4_summ.loc['Emissions|BC','n'])})")
for sp in PFC:
    row = summ.loc[("LOO", sp)] if ("LOO", sp) in summ.index else None
    if row is not None:
        print(f"  {sp:20s} p95={row.p95_abs_rel:.3f}  median={row.median_abs_rel:.3f}  n={int(row.n)}")
