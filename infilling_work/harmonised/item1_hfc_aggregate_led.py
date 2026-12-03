"""
ITEM 1 -- try aggregate-led HFC infilling (splitting a reported aggregate
into its components) before accepting the CO2-led fallback rate. Full LOO
(not 10-fold): these per-species databases are the same order of size as
the PFCs, where full LOO was judged to matter.

Two leads, used in preference order matching production intent:
  primary:  Emissions|HFC        (the HFC aggregate itself)
  fallback: Emissions|F-Gases    (HFC+PFC+SF6+minor gases combined) for
            scenarios that report F-Gases but not the HFC aggregate

Validated SEPARATELY per lead, on exactly the scenario set that would use
that lead in production (fallback tested only on scenarios that lack the
primary), so the reported numbers are the real expected performance, not
an optimistic mixed pool.
"""
import numpy as np
import pandas as pd
import pyam
from silicone.database_crunchers import QuantileRollingWindows
from silicone.multiple_infillers import infill_all_required_variables

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"
HFC_SPECIES = ["Emissions|HFC|HFC125", "Emissions|HFC|HFC134a", "Emissions|HFC|HFC143a",
              "Emissions|HFC|HFC227ea", "Emissions|HFC|HFC23", "Emissions|HFC|HFC32",
              "Emissions|HFC|HFC43-10"]
LEAD_PRIMARY = "Emissions|HFC"
LEAD_FALLBACK = "Emissions|F-Gases"

h = pd.read_csv(HARM)
h["Variable"] = h["Variable"].str.replace("AR6 climate diagnostics|Harmonized|", "", regex=False)
year_cols = [c for c in h.columns if c.isdigit()]
OUT_YEARS = [int(y) for y in year_cols]
UNIT = h.drop_duplicates("Variable").set_index("Variable")["Unit"].to_dict()

meta = pd.read_csv(META, low_memory=False)
vetted = set(zip(meta.Model, meta.Scenario))

def complete_set(var):
    sub = h[h.Variable == var]
    ok = sub[year_cols].notna().all(axis=1)
    return set(zip(sub.loc[ok, "Model"], sub.loc[ok, "Scenario"])) & vetted

have_hfc_agg = complete_set(LEAD_PRIMARY)
have_fgas_agg = complete_set(LEAD_FALLBACK)
have_indiv = {v: complete_set(v) for v in HFC_SPECIES}

print(f"HFC aggregate (Emissions|HFC), vetted, complete: {len(have_hfc_agg)}")
print(f"F-Gases aggregate (Emissions|F-Gases), vetted, complete: {len(have_fgas_agg)}")
print(f"  (correcting the earlier informal read of '~1094': actual F-Gases count is "
      f"{len(have_fgas_agg)})")
for v in HFC_SPECIES:
    print(f"  {v:28s} individual complete: {len(have_indiv[v])}")

def build_var_df(v):
    sub = h[h.Variable == v]
    ok = sub[year_cols].notna().all(axis=1)
    recs = []
    for _, r in sub.loc[ok].iterrows():
        recs.append([r.Model, r.Scenario, "World", v, UNIT[v]] + list(r[year_cols].astype(float)))
    df = pd.DataFrame(recs, columns=["model", "scenario", "region", "variable", "unit"] + OUT_YEARS)
    df["_key"] = list(zip(df.model, df.scenario))
    return df


# small, per-(lead) frames built once -- keeps every per-fold IamDataFrame
# construction to just the lead + one target species, not all 9 variables
# at once (the earlier version's slowdown: rebuilding a ~5500-row, 9-variable
# frame on every one of ~4000 folds instead of a ~1700-row, 2-variable one)
LEAD_DF = {LEAD_PRIMARY: build_var_df(LEAD_PRIMARY), LEAD_FALLBACK: build_var_df(LEAD_FALLBACK)}
SPECIES_DF = {sp: build_var_df(sp) for sp in HFC_SPECIES}


def full_loo(lead, species, test_pool, label):
    # direct cruncher API (derive_relationship + filler), not
    # infill_all_required_variables: profiled at ~0.27s/fold vs ~0.4s/fold
    # for the wrapper, since the wrapper repeats pyam-level validation this
    # doesn't need when we already know exactly one lead and one target.
    records = []
    test_pool = sorted(test_pool)
    lead_df = LEAD_DF[lead]
    sp_df = SPECIES_DF[species]
    small = pd.concat([lead_df, sp_df], ignore_index=True)
    for key in test_pool:
        in_test = small._key == key
        db_train = small[~((small.variable == species) & in_test)]
        DB = pyam.IamDataFrame(db_train.drop(columns="_key"))
        to_fill = pyam.IamDataFrame(lead_df[lead_df._key == key].drop(columns="_key"))
        try:
            filler = QuantileRollingWindows(DB).derive_relationship(species, [lead])
            result = filler(to_fill)
        except Exception:
            continue
        pred_row = result.timeseries().iloc[0]
        ar = sp_df[sp_df._key == key]
        if ar.empty:
            continue
        pred = pred_row.reindex(OUT_YEARS).to_numpy(float)
        actual = ar.iloc[0][OUT_YEARS].to_numpy(float)
        for y, p, a in zip(OUT_YEARS, pred, actual):
            if y % 10 != 0:
                continue
            records.append(dict(species=species, lead=label, model=key[0], scenario=key[1],
                                year=y, pred=p, actual=a))
    return records


all_records = []
print("\n--- primary lead: Emissions|HFC ---")
for sp in HFC_SPECIES:
    pool = have_indiv[sp] & have_hfc_agg
    recs = full_loo(LEAD_PRIMARY, sp, pool, "HFC_agg")
    all_records += recs
    print(f"  {sp}: {len(pool)} scenarios, LOO done")

print("\n--- fallback lead: Emissions|F-Gases (scenarios lacking HFC aggregate only) ---")
for sp in HFC_SPECIES:
    pool = have_indiv[sp] & have_fgas_agg - have_hfc_agg
    if len(pool) < 5:
        print(f"  {sp}: only {len(pool)} scenarios in the fallback-only pool, skipping")
        continue
    recs = full_loo(LEAD_FALLBACK, sp, pool, "FGas_agg")
    all_records += recs
    print(f"  {sp}: {len(pool)} scenarios, LOO done")

agg = pd.DataFrame.from_records(all_records)
agg.to_csv("infilling_work/harmonised/item1_hfc_aggregate_led_long.csv", index=False)


def summarise(df):
    out = []
    for (lead, sp), g in df.groupby(["lead", "species"]):
        rel = (g.pred - g.actual) / g.actual
        rel = rel[np.isfinite(rel)]
        scale = np.sqrt(np.mean(g.actual ** 2))
        norm = (g.pred - g.actual).abs() / scale
        corr = np.corrcoef(g.pred, g.actual)[0, 1] if len(g) > 2 else np.nan
        out.append(dict(lead=lead, species=sp, n=len(g),
                        median_abs_rel=rel.abs().median(), p95_abs_rel=rel.abs().quantile(.95),
                        bias=rel.median(), norm_median=norm.median(), norm_p95=norm.quantile(.95),
                        correlation=corr))
    return pd.DataFrame(out)


summ = summarise(agg)
summ.to_csv("infilling_work/harmonised/item1_hfc_aggregate_led_summary.csv", index=False)
pd.set_option("display.width", 180)
print("\n=== AGGREGATE-LED results ===")
print(summ.round(4).to_string(index=False))

# CO2-led comparison, from A5's already-saved cross-validation
co2led = pd.read_csv("infilling_work/harmonised/a5_crossval_long.csv")
co2led = co2led[co2led.method == "10fold"]
rows = []
for sp in HFC_SPECIES:
    g = co2led[co2led.species == sp]
    rel = (g.pred - g.actual) / g.actual
    rel = rel[np.isfinite(rel)]
    scale = np.sqrt(np.mean(g.actual ** 2))
    norm = (g.pred - g.actual).abs() / scale
    corr = np.corrcoef(g.pred, g.actual)[0, 1] if len(g) > 2 else np.nan
    rows.append(dict(lead="CO2 (10fold, from A5)", species=sp, n=len(g),
                     median_abs_rel=rel.abs().median(), p95_abs_rel=rel.abs().quantile(.95),
                     bias=rel.median(), norm_median=norm.median(), norm_p95=norm.quantile(.95),
                     correlation=corr))
co2_summ = pd.DataFrame(rows)
print("\n=== CO2-LED (A5, for direct comparison) ===")
print(co2_summ.round(4).to_string(index=False))

both = pd.concat([summ, co2_summ], ignore_index=True)
both.to_csv("infilling_work/harmonised/item1_side_by_side.csv", index=False)

# spot-check the two failure cases
print("\n=== SPOT CHECK: the two CO2-led failure cases, under HFC-aggregate-led ===")
cases = [("C-ROADS-5.005", "Ratchet-1.5-limCDR-noOS", "Emissions|HFC|HFC134a"),
        ("IMAGE 3.2", "SSP5-baseline", "Emissions|HFC|HFC134a")]
for mdl, scn, sp in cases:
    key = (mdl, scn)
    row = agg[(agg.model == mdl) & (agg.scenario == scn) & (agg.species == sp) & (agg.year == 2050)]
    if row.empty:
        print(f"  {mdl} / {scn}: not in the aggregate-led LOO pool for {sp} "
              f"(no {LEAD_PRIMARY} or {LEAD_FALLBACK} reported, or no individual value to validate against)")
    else:
        r = row.iloc[0]
        print(f"  {mdl} / {scn}  ({r.lead}): pred={r.pred:.3f}  actual={r.actual:.3f}  "
              f"(CO2-led was pred=83.98 or 475.97 vs these actuals)")
