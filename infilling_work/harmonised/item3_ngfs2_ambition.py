"""
ITEM 3 -- where do the 19 scenarios missing from the harmonised file sit in
the raw-space N2O ambition distribution? Uses select_n2o_percentile_pathways's
own metric code (integral_metric / build_n2o), not a second implementation.
N2O is always raw-reported (never needed infilling), so the natural
comparison population is every vetted C1-C8 scenario's raw N2O, not
whatever subset happened to be in an old sweep's npz output.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import numpy as np
import pandas as pd
import select_n2o_percentile_pathways as snp
import ar6_interpolation as ari

META = "data/AR6-metadata-vetted.csv"
HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"

meta = pd.read_csv(META, low_memory=False)
meta_c = meta[meta.Category.isin([f"C{i}" for i in range(1, 9)])].copy()

h = pd.read_csv(HARM)
harm_scen = set(zip(h.Model, h.Scenario))
meta_c["in_harmonised_file"] = meta_c.apply(lambda r: (r.Model, r.Scenario) in harm_scen, axis=1)
missing19 = meta_c[~meta_c.in_harmonised_file].copy()
print(f"scenarios missing from harmonised file: {len(missing19)}")

# build the metric for EVERY vetted C1-C8 scenario (the natural raw-space population;
# N2O is never infilled so this needs no infiller-database machinery, just the raw rows)
names = np.array([ari.scenario_id(m, s) for m, s in zip(meta_c.Model, meta_c.Scenario)])
cats = meta_c.Category.to_numpy()
tp = np.arange(1995.5, 2099.5 + 0.5, 1.0)   # matches select_n2o_percentile_pathways' DEFAULT_TARGET_YEARS grid

raw_rows = snp.load_raw_n2o_rows(names)
n2o, n_anch, n_sub = snp.build_n2o(raw_rows, tp)   # corrected AR6 interpolation, same as production
i2026 = int(np.argmin(np.abs(tp - snp.POLICY_START)))
n0 = n2o[i2026]
artifact = n0 < snp.N2O_FLOOR
frac = n2o / n0[None, :]
metrics = snp.integral_metric(frac, tp, snp.WINDOW)

meta_c["name"] = names
meta_c["metric"] = metrics
meta_c["artifact"] = artifact

# percentile position within OWN category (excluding artifacts from the reference distribution,
# matching how the production ranking pool is built)
rows = []
for _, r in missing19.iterrows():
    key = ari.scenario_id(r.Model, r.Scenario)
    cat_pool = meta_c[(meta_c.Category == r.Category) & (~meta_c.artifact)]
    m = meta_c.loc[meta_c.name == key, "metric"]
    if len(m) == 0 or meta_c.loc[meta_c.name == key, "artifact"].iloc[0]:
        rows.append(dict(Model=r.Model, Scenario=r.Scenario, Category=r.Category,
                         metric=np.nan, ambition_percentile=np.nan, note="N2O-artifact scenario, excluded from ranking"))
        continue
    mval = float(m.iloc[0])
    # ambition percentile = 100 - metric percentile (lower metric = more ambition)
    metric_pct = 100.0 * (cat_pool.metric < mval).mean()
    ambition_pct = 100.0 - metric_pct
    rows.append(dict(Model=r.Model, Scenario=r.Scenario, Category=r.Category,
                     metric=mval, ambition_percentile=ambition_pct, n_in_category=len(cat_pool)))

res = pd.DataFrame(rows)
res.to_csv("infilling_work/harmonised/item3_ngfs2_ambition_percentiles.csv", index=False)
pd.set_option("display.width", 160)
print(res.sort_values(["Category", "ambition_percentile"]).to_string(index=False))

valid = res.dropna(subset=["ambition_percentile"])
print(f"\nsummary across all {len(valid)} (of 19): median ambition percentile = "
      f"{valid.ambition_percentile.median():.1f}  "
      f"[{valid.ambition_percentile.min():.1f}, {valid.ambition_percentile.max():.1f}]")
print(f"  fraction in top ambition tercile (>=67th pct): {(valid.ambition_percentile>=66.7).mean():.2f}")
print(f"  fraction in bottom ambition tercile (<=33rd pct): {(valid.ambition_percentile<=33.3).mean():.2f}")

c1 = valid[valid.Category == "C1"]
other = valid[valid.Category != "C1"]
print(f"\nC1 (n={len(c1)}): median ambition percentile = {c1.ambition_percentile.median():.1f}")
print(f"other 12 (n={len(other)}): median ambition percentile = {other.ambition_percentile.median():.1f}")
