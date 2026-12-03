"""
Item 5 -- regenerate select_n2o_percentile_pathways.py's band-averaged
percentile pathways on the FULL 1202-scenario pool (845 originally-retained
+ 357 recovered-by-infilling), WITHOUT re-running the FaIR sweep.

Reuses select_n2o_percentile_pathways.py's own functions unmodified
(band_members, band_mean, integral_metric, build_n2o, weighted_percentile)
-- imported, not copied -- so the band-selection algorithm is identical to
production. Only the scenario POOL passed into it is expanded; N2O itself
was never infilled (every excluded scenario always reported it), so no
infilled values enter this calculation at all -- it's raw AR6 N2O for all
1202 scenarios, exactly like the original 845.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import numpy as np
import pandas as pd

import select_n2o_percentile_pathways as snp
import ar6_interpolation as ari

# ------------------------------------------------------------ original pool
tp, names_orig, cats_orig, _ = snp.load_pool()
print(f"original (npz) pool: {len(names_orig)} scenarios")

inv = pd.read_csv("infilling_work/s2_scenario_inventory.csv")
retained = inv[inv.passes_filter].copy()
excluded = inv[~inv.passes_filter].copy()
retained["sid"] = [ari.scenario_id(m, s) for m, s in zip(retained.Model, retained.Scenario)]
excluded["sid"] = [ari.scenario_id(m, s) for m, s in zip(excluded.Model, excluded.Scenario)]

# sanity: retained (infilling inventory) should match the npz pool exactly
retained_c1_8 = retained[retained.Category.isin([f"C{i}" for i in range(1, 9)])]
mismatch = set(retained_c1_8.sid) ^ set(names_orig.tolist())
print(f"retained-vs-npz-pool mismatch: {len(mismatch)} scenario(s) "
      f"{'(exact match)' if not mismatch else mismatch}")

# ------------------------------------------------------------ expanded pool
excluded_c1_8 = excluded[excluded.Category.isin([f"C{i}" for i in range(1, 9)])]
new_names = excluded_c1_8.sid.to_numpy()
new_cats = excluded_c1_8.Category.to_numpy()
print(f"recovered-by-infilling scenarios to add: {len(new_names)}")

names_exp = np.concatenate([names_orig, new_names])
cats_exp = np.concatenate([cats_orig, new_cats])
is_recovered = np.concatenate([np.zeros(len(names_orig), bool), np.ones(len(new_names), bool)])
assert len(names_exp) == len(set(names_exp.tolist())), "duplicate scenario id"
print(f"expanded pool: {len(names_exp)} scenarios "
      f"({len(names_orig)} original + {len(new_names)} recovered)")

# ------------------------------------------------------------ raw N2O for the expanded pool
raw_rows = snp.load_raw_n2o_rows(names_exp)
n2o, n_anch, n_sub = snp.build_n2o(raw_rows, tp)   # corrected interpolation, same as production

i2026 = int(np.argmin(np.abs(tp - snp.POLICY_START)))
i2050 = int(np.argmin(np.abs(tp - 2050.5)))
i2100 = int(np.argmin(np.abs(tp - 2100.5)))

n0 = n2o[i2026]
artifact = n0 < snp.N2O_FLOOR
print(f"\nN2O-artifact exclusion (<{snp.N2O_FLOOR} Mt/yr at 2026.5): {int(artifact.sum())} scenario(s)")

frac = n2o / n0[None, :]
metrics = snp.integral_metric(frac, tp, snp.WINDOW)

clean_idx_exp = np.where(~artifact)[0]
clean_idx_orig = np.where((~artifact) & (~is_recovered))[0]
print(f"clean pool: {len(clean_idx_orig)} original -> {len(clean_idx_exp)} expanded "
      f"(+{len(clean_idx_exp) - len(clean_idx_orig)})")


def do_bands(pool_idx, label):
    rows = []
    for p in snp.TARGET_AMBITION_PCTILES:
        tgt = np.percentile(metrics[pool_idx], 100 - p)
        mem, lo, hi = snp.band_members(metrics, pool_idx, p)
        mean = snp.band_mean(frac, mem)
        n_rec = int(is_recovered[mem].sum())
        rows.append(dict(pct=p, target=tgt, members=mem, lo=lo, hi=hi, mean=mean,
                         n=len(mem), n_recovered=n_rec,
                         frac_recovered=n_rec / len(mem)))
    print(f"\n{label} (pool n={len(pool_idx)}):")
    for r in rows:
        print(f"  pct{r['pct']:02d}: n={r['n']:3d}  recovered={r['n_recovered']:3d} "
              f"({100*r['frac_recovered']:5.1f}%)  target={r['target']:7.3f}  "
              f"frac(2050.5)={r['mean'][i2050]:.4f}  frac(2100.5)={r['mean'][i2100]:.4f}")
    return rows


print("\n" + "=" * 78)
print("OLD (845-scenario pool, as currently used by Figure 2)")
print("=" * 78)
rows_old = do_bands(clean_idx_orig, "OLD bands")

print("\n" + "=" * 78)
print("NEW (1202-scenario pool, recovered scenarios included)")
print("=" * 78)
rows_new = do_bands(clean_idx_exp, "NEW bands")

print("\n" + "=" * 78)
print("HOW MUCH THE PATHWAYS MOVED (frac at 2050.5 / 2100.5, new - old)")
print("=" * 78)
print(f"  {'pct':>5s}  {'old f2050':>10s} {'new f2050':>10s} {'d2050':>8s}   "
      f"{'old f2100':>10s} {'new f2100':>10s} {'d2100':>8s}   {'target d':>9s}")
for ro, rn in zip(rows_old, rows_new):
    d2050 = rn["mean"][i2050] - ro["mean"][i2050]
    d2100 = rn["mean"][i2100] - ro["mean"][i2100]
    dtgt = rn["target"] - ro["target"]
    print(f"  pct{ro['pct']:02d}  {ro['mean'][i2050]:10.4f} {rn['mean'][i2050]:10.4f} {d2050:+8.4f}   "
          f"{ro['mean'][i2100]:10.4f} {rn['mean'][i2100]:10.4f} {d2100:+8.4f}   {dtgt:+9.3f}")

print("\n" + "=" * 78)
print("EXTREME BANDS: mostly originally-reported, or infilled?")
print("=" * 78)
for r in rows_new:
    tag = "EXTREME" if r["pct"] in (5, 95) else ""
    print(f"  pct{r['pct']:02d}: {r['n_recovered']}/{r['n']} recovered "
          f"({100*r['frac_recovered']:.1f}%)  {tag}")

# ------------------------------------------------------------ write the new CSV
csv_years = snp.build_csv_years()
out = pd.DataFrame({"year": csv_years})
for k, col in enumerate(snp.PCT_COLS):
    series = snp.scenario_frac_on_years(rows_new[k]["mean"], tp, csv_years)
    out[col] = series
out.to_csv("analysis_work/item5_n2o_percentile_pathways_expanded.csv", index=False, float_format="%.6f")
print("\nwrote analysis_work/item5_n2o_percentile_pathways_expanded.csv "
      "(preview only -- data/n2o_percentile_pathways.csv left untouched)")

# per-category composition of the expanded clean pool (for context)
print("\nexpanded clean-pool composition by category (original / recovered):")
for cat in [f"C{i}" for i in range(1, 9)]:
    m = clean_idx_exp
    n_o = int(np.sum((cats_exp[m] == cat) & (~is_recovered[m])))
    n_r = int(np.sum((cats_exp[m] == cat) & (is_recovered[m])))
    print(f"  {cat}: {n_o:4d} original + {n_r:4d} recovered = {n_o+n_r:4d}")
