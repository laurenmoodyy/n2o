"""
TASK 1 -- one validation method (10-fold CV) for every infilled species, so
every row in the final table is directly comparable. Re-runs only the two
combinations that were NOT already 10-fold (PFC, HFC aggregate-led); core,
aerosols, SF6, and HFC CO2-led were already 10-fold and are pulled in
unchanged from their existing long-format outputs. Same infilling, same
leads, same decisions as before -- this only changes how confidently the
numbers can be compared to each other.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"

h_raw = pd.read_csv(HARM)
h_raw["Variable"] = h_raw["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h_raw.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h_raw.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

PFC = ["Emissions|PFC|CF4", "Emissions|PFC|C2F6", "Emissions|PFC|C6F14"]
HFC = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
      "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32", "Emissions|HFC|HFC43-10"]


def build_db(lead, species_list):
    recs = []
    for v in [lead] + species_list:
        sub = h_raw[h_raw.Variable == v]
        ok = sub[year_cols].notna().all(axis=1)
        for _, r in sub.loc[ok].iterrows():
            recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
    df = pd.DataFrame(recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
    df["_key"] = list(zip(df.model, df.scenario))
    return df


def run_10fold(db_df, lead, species_list, seed):
    rng = np.random.default_rng(seed)
    lead_scen = set(zip(db_df[db_df.variable == lead].model, db_df[db_df.variable == lead].scenario))
    records = []
    for sp in species_list:
        sp_scen = sorted(set(zip(db_df[db_df.variable == sp].model,
                                 db_df[db_df.variable == sp].scenario)) & lead_scen)
        n = len(sp_scen)
        if n < 10:
            print(f"  {sp}: only {n} scenarios, skipping")
            continue
        idx = rng.permutation(n)
        folds = np.array_split(idx, 10)
        for fold in folds:
            test_keys = [sp_scen[i] for i in fold]
            test_set = set(test_keys)
            in_test = db_df._key.isin(test_set)
            db_train = db_df[~((db_df.variable == sp) & in_test)]
            DB = pyam.IamDataFrame(db_train.drop(columns="_key"))
            to_fill = pyam.IamDataFrame(db_df[(db_df.variable == lead) & in_test].drop(columns="_key"))
            try:
                infilled = infill_all_required_variables(
                    to_fill.copy(), DB, [lead], required_variables_list=[sp],
                    cruncher=QuantileRollingWindows, output_timesteps=OUT_YEARS, check_data_returned=True)
            except Exception as e:
                print(f"  {sp} fold FAILED {e!r}")
                continue
            ts = infilled.timeseries()
            actual_df = db_df[db_df.variable == sp]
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
                    records.append(dict(species=sp, lead=lead, model=mdl, scenario=scn, year=y, pred=p, actual=a))
        print(f"  {sp}: {n} scenarios, 10-fold done")
    return records


print("=== re-running PFC under 10-fold (was full LOO) ===")
pfc_db = build_db("Emissions|CO2", PFC)
pfc_records = run_10fold(pfc_db, "Emissions|CO2", PFC, seed=20260916)

print("\n=== re-running HFC aggregate-led under 10-fold (was full LOO) ===")
hfc_db = build_db("Emissions|HFC", HFC)
hfc_records = run_10fold(hfc_db, "Emissions|HFC", HFC, seed=20260916)

new_long = pd.DataFrame.from_records(pfc_records + hfc_records)
new_long.to_csv("infilling_work/harmonised/task1_new_10fold_long.csv", index=False)


def summarise(df, lead_label_col="lead"):
    out = []
    for (lead, sp), g in df.groupby([lead_label_col, "species"]):
        rel = (g.pred - g.actual) / g.actual
        rel = rel[np.isfinite(rel)]
        scale = np.sqrt(np.mean(g.actual ** 2))
        norm = (g.pred - g.actual).abs() / scale
        corr = np.corrcoef(g.pred, g.actual)[0, 1] if len(g) > 2 else np.nan
        out.append(dict(lead=lead, species=sp, n=len(g),
                        median_abs_rel=rel.abs().median(), p95_abs_rel=rel.abs().quantile(.95),
                        norm_median=norm.median(), correlation=corr))
    return pd.DataFrame(out)


# ------------------------------------------------------------ assemble the ONE table
a4_long = pd.read_csv("infilling_work/harmonised/a4_crossval_long.csv")
a4_long["lead"] = "Emissions|CO2"   # A4's core+aerosol species, all CO2-led, already 10-fold

a5_long = pd.read_csv("infilling_work/harmonised/a5_crossval_long.csv")
sf6_long = a5_long[(a5_long.method == "10fold") & (a5_long.species == "Emissions|SF6")].copy()
sf6_long["lead"] = "Emissions|CO2"
hfc_co2led_long = a5_long[(a5_long.method == "10fold") & (a5_long.species.isin(HFC))].copy()
hfc_co2led_long["lead"] = "Emissions|CO2"

all_long = pd.concat([a4_long, sf6_long, new_long], ignore_index=True)
final_table = summarise(all_long)
final_table["status"] = "PRODUCTION (adopted)"
final_table.loc[final_table.species == "Emissions|HFC|HFC23", "status"] = "attempted, INHERITED (fails benchmark)"

# reference-only row: CO2-led HFC attempt that was rejected, shown for context, not part of production
co2led_ref = summarise(hfc_co2led_long)
co2led_ref["status"] = "reference only -- rejected CO2-led attempt"

full = pd.concat([final_table, co2led_ref], ignore_index=True)
full.to_csv("infilling_work/harmonised/task1_consistent_10fold_table.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== TASK 1: single consistent 10-fold table ===")
print(full.round(4).to_string(index=False))

# ------------------------------------------------------------ did any adopt/inherit decision change?
print("\n=== decision check: does the 10-fold PFC/SF6 benchmark still support the same adopt/inherit split? ===")
benchmark_rows = final_table[final_table.species.isin(PFC + ["Emissions|SF6"])]
bench_median_lo = benchmark_rows.median_abs_rel.min()
bench_median_hi = benchmark_rows.median_abs_rel.max()
bench_corr_floor = benchmark_rows.correlation.min()
print(f"PFC/SF6 benchmark under 10-fold: median_abs_rel [{bench_median_lo:.3f}, {bench_median_hi:.3f}], "
      f"correlation floor {bench_corr_floor:.3f}")
print(benchmark_rows[["species", "median_abs_rel", "p95_abs_rel", "norm_median", "correlation"]].round(4).to_string(index=False))

for sp in HFC:
    row = final_table[final_table.species == sp]
    if row.empty:
        continue
    r = row.iloc[0]
    within = (bench_median_lo - 0.05) <= r.median_abs_rel <= (bench_median_hi + 0.05) and r.correlation >= (bench_corr_floor - 0.05)
    prior_decision = "ADOPT" if sp != "Emissions|HFC|HFC23" else "INHERIT"
    new_decision = "ADOPT" if within else "INHERIT"
    changed = "CHANGED" if new_decision != prior_decision else "unchanged"
    print(f"  {sp:28s} median={r.median_abs_rel:.3f} corr={r.correlation:.3f}  "
         f"prior={prior_decision:8s} 10fold-check={new_decision:8s} [{changed}]")
