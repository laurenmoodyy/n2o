"""
STEP A4 (validation) -- 10-fold cross-validation of the harmonised-space
infilling, held to the same standard as the raw-space Step 2 leave-one-out.

10-fold instead of full LOO: for a database of ~950-1200 scenarios, LOO
means ~1000 separate QRW fits; 10-fold means 10. Both ask the same
question (does the QRW relationship, fit on everything else, predict a
held-out scenario's value) -- LOO's only edge is a very slightly larger
effective training set per held-out scenario (~999/1000 vs ~9/10 of the
data), which does not meaningfully change a rolling-window quantile
relationship. Not used for any species here: none of BC/OC/Sulfur/NOx/CO/
VOC/NH3/CH4/N2O has a training set small enough (all >=1000 complete
scenarios) for the 10%-held-out-per-fold reduction to matter -- if a
species' complete-scenario count were much smaller (as PFCs will be in
Step A5), full LOO would be worth the extra cost; flagged there, not here.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
LEAD = "Emissions|CO2"
TEST_SPECIES = ["Emissions|BC", "Emissions|OC", "Emissions|Sulfur", "Emissions|NOx",
               "Emissions|CO", "Emissions|VOC", "Emissions|NH3", "Emissions|CH4", "Emissions|N2O"]

h = pd.read_csv(HARM)
h["Variable"] = h["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

db_recs = []
for v in [LEAD] + TEST_SPECIES:
    sub = h[h.Variable == v]
    ok = sub[year_cols].notna().all(axis=1)
    for _, r in sub.loc[ok].iterrows():
        db_recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
db_df = pd.DataFrame(db_recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
db_df["_key"] = list(zip(db_df.model, db_df.scenario))

# scenarios that report BOTH the lead and >=1 test species -- these are the ones a fold can test
lead_scen = set(zip(db_df[db_df.variable == LEAD].model, db_df[db_df.variable == LEAD].scenario))

rng = np.random.default_rng(20260915)
records = []
for sp in TEST_SPECIES:
    sp_df = db_df[db_df.variable == sp]
    sp_scen = sorted(set(zip(sp_df.model, sp_df.scenario)) & lead_scen)
    n = len(sp_scen)
    idx = rng.permutation(n)
    folds = np.array_split(idx, 10)
    for fi, fold in enumerate(folds):
        test_keys = [sp_scen[i] for i in fold]
        test_set = set(test_keys)
        # training DB: this species' rows minus the held-out fold, plus the full lead
        in_test = db_df._key.isin(test_set)
        db_train = db_df[~((db_df.variable == sp) & in_test)]
        DB = pyam.IamDataFrame(db_train.drop(columns="_key"))
        to_fill_rows = db_df[(db_df.variable == LEAD) & in_test]
        to_fill = pyam.IamDataFrame(to_fill_rows.drop(columns="_key"))
        try:
            infilled = infill_all_required_variables(
                to_fill.copy(), DB, [LEAD], required_variables_list=[sp],
                cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS,
                check_data_returned=True)
        except Exception as e:
            print(f"  {sp} fold {fi}: FAILED {e!r}")
            continue
        ts = infilled.timeseries()
        for mdl, scn in test_keys:
            pred_row = ts[(ts.index.get_level_values("model") == mdl) &
                          (ts.index.get_level_values("scenario") == scn) &
                          (ts.index.get_level_values("variable") == sp)]
            actual_row = sp_df[(sp_df.model == mdl) & (sp_df.scenario == scn)]
            if pred_row.empty or actual_row.empty:
                continue
            pred = pred_row.iloc[0].reindex(OUT_YEARS).to_numpy(float)
            actual = actual_row.iloc[0][OUT_YEARS].to_numpy(float)
            for y, p, a in zip(OUT_YEARS, pred, actual):
                if y % 10 != 0:   # decadal subsample for speed/size, matches raw-space reporting grid
                    continue
                records.append(dict(species=sp, model=mdl, scenario=scn, year=y, pred=p, actual=a))
    print(f"{sp}: {n} scenarios, 10 folds done")

long = pd.DataFrame.from_records(records)
long.to_csv("infilling_work/harmonised/a4_crossval_long.csv", index=False)

long["rel"] = (long.pred - long.actual) / long.actual
long = long[np.isfinite(long.rel)]
summ = long.groupby("species").rel.agg(
    n="size", median_abs_rel=lambda s: s.abs().median(),
    p95_abs_rel=lambda s: s.abs().quantile(.95), bias=lambda s: s.median())
summ.to_csv("infilling_work/harmonised/a4_crossval_summary.csv")
pd.set_option("display.width", 160)
print("\n=== 10-fold CV, harmonised space (relative error, pooled 2020-2100 decadal) ===")
print(summ.round(4).to_string())
