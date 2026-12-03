"""
STEP A3 -- reconcile the POLES EMF30 N2O unit-error artifact scenarios.
Enumerate all 18 (raw v1.1, N2O max < 100 kt over 2030-2100), identify
exactly which 9 are excluded by the CURRENT pipeline (N2O(2026.5) <
N2O_FLOOR=1.0 Mt/yr, per select_n2o_percentile_pathways.py), explain the
other 9, check harmonised-file coverage, verify shape preservation, and
write the final exclusion list.
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import ar6_interpolation as ari

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
META = "data/AR6-metadata-vetted.csv"
INVENTORY = "infilling_work/s2_scenario_inventory.csv"
N2O_FLOOR = 1.0  # Mt/yr at 2026.5, matches select_n2o_percentile_pathways.py

# ------------------------------------------------------------ enumerate all 18
rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = (ch.Variable == "Emissions|N2O") & ch.Region.eq("World")
    if m.any():
        rows.append(ch.loc[m])
raw_n2o = pd.concat(rows, ignore_index=True)

yrs_2030_2100 = [str(y) for y in range(2030, 2101, 5)] + [str(y) for y in range(2030, 2101, 10)]
yrs_2030_2100 = sorted(set(c for c in raw_n2o.columns if c.isdigit() and 2030 <= int(c) <= 2100), key=int)
maxval = raw_n2o[yrs_2030_2100].astype(float).max(axis=1)
artifact_18 = raw_n2o[maxval < 100].copy()
artifact_18["max_2030_2100_kt"] = maxval[maxval < 100]
print(f"ALL 18 (raw v1.1, N2O max < 100 kt over 2030-2100): n={len(artifact_18)}")
print(artifact_18[["Model", "Scenario", "max_2030_2100_kt"]].to_string(index=False))

# ------------------------------------------------------------ which 9 are currently excluded
meta = pd.read_csv(META, low_memory=False)
cat = meta.set_index(["Model", "Scenario"])["Category"]
tp = np.arange(2020.5, 2100.5 + 0.5, 1.0)
i2026 = int(np.argmin(np.abs(tp - 2026.5)))

exclude_now = []
n2026_vals = {}
for _, r in artifact_18.iterrows():
    key = (r.Model, r.Scenario)
    ycols = ari.year_columns(pd.DataFrame([r]))
    try:
        vals, used = ari.interpolate_row(r, ycols, tp, anchors=None)
    except ValueError:
        n2026_vals[key] = None
        continue
    n0 = vals[i2026] / 1000.0  # kt -> Mt
    n2026_vals[key] = n0
    if n0 < N2O_FLOOR:
        exclude_now.append(key)

print(f"\nOf the 18, currently excluded by N2O_FLOOR check (N2O(2026.5) < {N2O_FLOOR} Mt/yr): {len(exclude_now)}")

# ------------------------------------------------------------ why are the other 9 NOT excluded?
inv = pd.read_csv(INVENTORY)
inv_ix = inv.set_index(["Model", "Scenario"])
print("\n--- per-scenario reconciliation ---")
recs = []
for _, r in artifact_18.iterrows():
    key = (r.Model, r.Scenario)
    n0 = n2026_vals.get(key)
    c = cat.get(key, "not-in-vetted-metadata")
    in_inv = key in inv_ix.index
    passes_filter = bool(inv_ix.loc[key, "passes_filter"]) if in_inv else None
    excluded_by_floor = key in exclude_now
    reason = []
    if not in_inv:
        reason.append("not in AR6-metadata-vetted.csv / not C1-C8 categorized")
    elif excluded_by_floor:
        reason.append(f"N2O(2026.5)={n0:.4f} Mt < floor -> EXCLUDED by current floor check")
    elif n0 is not None and n0 >= N2O_FLOOR:
        reason.append(f"N2O(2026.5)={n0:.4f} Mt >= floor -> NOT caught by the floor check "
                      f"(its interpolated 2026.5 value happens to sit above 1.0 Mt despite "
                      f"max<100kt over 2030-2100 -- the floor check only looks AT 2026.5, "
                      f"this scenario's artifact-low values arrive after that point)")
    else:
        reason.append("interpolation failed (insufficient anchors)")
    recs.append(dict(Model=r.Model, Scenario=r.Scenario, category=c,
                     n2026_5_Mt=n0, in_completeness_inventory=in_inv,
                     passes_completeness_filter=passes_filter,
                     excluded_by_current_floor_check=excluded_by_floor,
                     reason="; ".join(reason)))
    print(f"  {r.Model:22s} {r.Scenario:28s} cat={c!s:5s} N2O(2026.5)={n0!s:>10s} "
          f"excluded_now={excluded_by_floor}  {reason[0]}")

recon = pd.DataFrame(recs)
recon.to_csv("infilling_work/harmonised/a3_artifact_reconciliation.csv", index=False)

# ------------------------------------------------------------ harmonised-file coverage
h = pd.read_csv(HARM)
h_n2o = h[h.Variable == "AR6 climate diagnostics|Harmonized|Emissions|N2O"]
h_scen = set(zip(h_n2o.Model, h_n2o.Scenario))
in_harm = [key for key in zip(artifact_18.Model, artifact_18.Scenario) if key in h_scen]
print(f"\nOf the 18, present in harmonised file's N2O rows: {len(in_harm)}  (expected 10)")
for key in in_harm:
    print("  ", key)

# ------------------------------------------------------------ shape preservation check
print("\n--- shape preservation: harmonised/raw ratio, self-normalised shape ---")
DEC = [str(y) for y in range(2020, 2101, 10)]
shape_rows = []
for key in in_harm:
    mdl, scn = key
    r = raw_n2o[(raw_n2o.Model == mdl) & (raw_n2o.Scenario == scn)].iloc[0]
    hrow = h_n2o[(h_n2o.Model == mdl) & (h_n2o.Scenario == scn)].iloc[0]
    r_dec = r[DEC].astype(float).to_numpy()
    h_dec = hrow[DEC].astype(float).to_numpy()
    ratio = h_dec / r_dec
    shape_r = r_dec / r_dec[0]
    shape_h = h_dec / h_dec[0]
    max_shape_diff = np.max(np.abs(shape_r - shape_h))
    shape_rows.append(dict(Model=mdl, Scenario=scn,
                           ratio_min=ratio.min(), ratio_max=ratio.max(),
                           ratio_mean=ratio.mean(),
                           constant_ratio=(ratio.max() - ratio.min()) < 0.01 * ratio.mean(),
                           max_shape_diff=max_shape_diff))
    print(f"  {mdl:22s} {scn:28s} ratio=[{ratio.min():.2f},{ratio.max():.2f}]  "
          f"max_shape_diff={max_shape_diff:.6f}")
shape_df = pd.DataFrame(shape_rows)
shape_df.to_csv("infilling_work/harmonised/a3_shape_preservation.csv", index=False)
print(f"\nall constant-ratio: {shape_df.constant_ratio.all()}")
print(f"max shape_diff across all: {shape_df.max_shape_diff.max():.6f}")

# ------------------------------------------------------------ write final exclusion file
excl_final = pd.DataFrame([
    dict(Model=r.Model, Scenario=r.Scenario,
        reason="POLES EMF30 N2O unit-error artifact (raw N2O max<100kt over 2030-2100, "
               "~1000x too low); excluded regardless of harmonisation status since the "
               "harmonised-space level is plausible but the shape/ranking is still an "
               "artifact of the same underlying data error")
    for _, r in artifact_18.iterrows()
])
excl_final.to_csv("data/n2o_artifact_exclusions.csv", index=False)
print(f"\nwrote data/n2o_artifact_exclusions.csv  ({len(excl_final)} scenarios)")
