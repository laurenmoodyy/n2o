"""
STEP A6 -- re-derive the percentile arms on harmonised N2O, same band
procedure (+/-2pp) as select_n2o_percentile_pathways.py, with the
data/n2o_artifact_exclusions.csv exclusion applied. Harmonised N2O needs no
interpolation (already annual 2015-2100), so this is simpler than the raw-
space path -- no ar6_interpolation anchor-detection needed.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import numpy as np
import pandas as pd
import select_n2o_percentile_pathways as snp

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"

h = pd.read_csv(HARM)
h["sp"] = h.Variable.str.replace("AR6 climate diagnostics|Harmonized|Emissions|", "", regex=False)
year_cols = sorted([c for c in h.columns if c.isdigit()], key=int)
n2o_h = h[h.sp == "N2O"].copy()

meta = pd.read_csv(META, low_memory=False)
cat_of = meta.set_index(["Model", "Scenario"])["Category"]
n2o_h["Category"] = n2o_h.apply(lambda r: cat_of.get((r.Model, r.Scenario)), axis=1)
n2o_h = n2o_h[n2o_h.Category.isin([f"C{i}" for i in range(1, 9)])].reset_index(drop=True)
print(f"harmonised N2O, categorized scenarios: {len(n2o_h)}")

tp = np.array([float(y) + 0.5 for y in year_cols])   # harmonised file is annual calendar years;
                                                       # align to the project's half-year convention
n2o = n2o_h[year_cols].astype(float).to_numpy().T     # (tp, N)
names = np.array([snp.ari.scenario_id(m, s) for m, s in zip(n2o_h.Model, n2o_h.Scenario)])
cats = n2o_h.Category.to_numpy()

i2026 = int(np.argmin(np.abs(tp - snp.POLICY_START)))
i2050 = int(np.argmin(np.abs(tp - 2050.5)))
i2100 = int(np.argmin(np.abs(tp - 2100.5)))
n0 = n2o[i2026]
artifact_by_name = snp.load_artifact_exclusions(names)

# floor still applied (defence in depth, matches raw-space): should add nothing
# beyond the exclusions file since the file already covers the reachable ones
floor_artifact = n0 < snp.N2O_FLOOR
combined_artifact = artifact_by_name | floor_artifact
print(f"artifact exclusions applied: {int(artifact_by_name.sum())} (from file), "
      f"{int(floor_artifact.sum())} (floor, should be same set), "
      f"{int(combined_artifact.sum())} combined")

frac = n2o / n0[None, :]
metrics = snp.integral_metric(frac, tp, snp.WINDOW)
clean_idx = np.where(~combined_artifact)[0]
print(f"clean pool: {len(clean_idx)}")

def do_bands(pool_idx):
    rows = []
    for p in snp.TARGET_AMBITION_PCTILES:
        tgt = np.percentile(metrics[pool_idx], 100 - p)
        mem, lo, hi = snp.band_members(metrics, pool_idx, p)
        mean = snp.band_mean(frac, mem)
        rows.append(dict(pct=p, target=tgt, members=mem, n=len(mem), mean=mean))
    return rows

rows_new = do_bands(clean_idx)

# ---- old arms, for side-by-side: from the existing production CSV ----
old = pd.read_csv("data/n2o_percentile_pathways.csv")
old_years = old["year"].to_numpy(float)

print("\n=== NEW (harmonised-space) percentile arms ===")
for r in rows_new:
    i50 = int(np.argmin(np.abs(tp - 2050.5)))
    i100 = int(np.argmin(np.abs(tp - 2100.5)))
    print(f"  pct{r['pct']:02d}: n={r['n']:3d}  target={r['target']:7.3f}  "
          f"frac(2050.5)={r['mean'][i50]:.4f}  frac(2100.5)={r['mean'][i100]:.4f}")

print("\n=== OLD (raw-space, production) vs NEW (harmonised-space) side by side ===")
print(f"  {'pct':>5s}  {'old f2050':>10s} {'new f2050':>10s} {'d':>8s}   "
      f"{'old f2100':>10s} {'new f2100':>10s} {'d':>8s}")
for k, p in enumerate(snp.TARGET_AMBITION_PCTILES):
    col = f"pct{p:02d}"
    io50 = int(np.argmin(np.abs(old_years - 2050.5)))
    io100 = int(np.argmin(np.abs(old_years - 2100.5)))
    of50, of100 = old[col].iloc[io50], old[col].iloc[io100]
    nf50, nf100 = rows_new[k]["mean"][i2050], rows_new[k]["mean"][i2100]
    print(f"  pct{p:02d}  {of50:10.4f} {nf50:10.4f} {nf50-of50:+8.4f}   "
          f"{of100:10.4f} {nf100:10.4f} {nf100-of100:+8.4f}")

# monotone ordering check
means = np.array([r["mean"] for r in rows_new])
f2100_all = means[:, i2100]
print(f"\nmonotone non-increasing at 2100.5 (ambition rising): {np.all(np.diff(f2100_all) <= 1e-9)}")
band_metrics = snp.integral_metric(means.T, tp, snp.WINDOW)
print(f"band-mean integral metric strictly decreasing: {np.all(np.diff(band_metrics) < 0)}")
print("band metrics:", np.round(band_metrics, 3).tolist())

# how many of the new arms' members are recovered (infilled) scenarios?
# N2O itself is never infilled (always reported in the harmonised file when present),
# so "infilled" here means the SCENARIO needed infilling for OTHER species in A4/A5 --
# i.e. it was not "complete outright".
a4_inv = pd.read_csv("infilling_work/harmonised/a4_scenario_inventory.csv")
complete_set = set()
for _, r in a4_inv.iterrows():
    pass
qrw_cols = [c for c in a4_inv.columns if c.startswith("has_") and c not in
           ("has_usable_co2_lead",)]
complete_outright = a4_inv.set_index(["Model", "Scenario"])[qrw_cols].all(axis=1)
complete_scen = set(complete_outright[complete_outright].index)

print("\n=== fraction of each NEW band's members that needed infilling (A4/A5) ===")
name_to_ms = {snp.ari.scenario_id(m, s): (m, s) for m, s in zip(n2o_h.Model, n2o_h.Scenario)}
for r in rows_new:
    mem_names = [names[j] for j in r["members"]]
    mem_ms = [name_to_ms[n] for n in mem_names]
    n_infilled = sum(1 for ms in mem_ms if ms not in complete_scen)
    print(f"  pct{r['pct']:02d}: {n_infilled}/{len(mem_ms)} needed infilling "
          f"({100*n_infilled/len(mem_ms):.1f}%)")

# write the new CSV (preview)
csv_years = snp.build_csv_years()
out = pd.DataFrame({"year": csv_years})
for k, col in enumerate(snp.PCT_COLS):
    out[col] = snp.scenario_frac_on_years(rows_new[k]["mean"], tp, csv_years)
out.to_csv("infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv",
          index=False, float_format="%.6f")
print("\nwrote infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv (preview only)")
