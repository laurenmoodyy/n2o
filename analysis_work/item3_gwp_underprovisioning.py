"""
Item 3 -- quantify the GWP100 under-provisioning properly: origin-constrained
ratio (the well-defined analogue of a GWP-style proportionality constant),
compared against the free-intercept regression slope Panel 5 already reports,
plus the plain median ratio. Three-step ladder GWP100 -> CO2-fe -> Q3.

Reads only existing cached outputs (outputs/approachB_q3_per_scenario.csv,
outputs/approachB_per_scenario.csv, outputs/approachB_co2fe_per_scenario.csv)
-- no re-solving.
"""
import numpy as np
import pandas as pd

GWP_N2O = 273.0
GWP_RATIO = GWP_N2O / 1000.0   # 0.273 GtCO2e per Mt N2O/yr

q3 = pd.read_csv("outputs/approachB_q3_per_scenario.csv")
sc = pd.read_csv("outputs/approachB_per_scenario.csv")
cf = pd.read_csv("outputs/approachB_co2fe_per_scenario.csv")

q3ok = q3[q3.Q3_solved].copy()
m = q3ok.merge(sc[["scenario", "n2o_t0_Mt"]], on="scenario", how="left")
m = m[np.isfinite(m.n2o_t0_Mt) & np.isfinite(m.Q3_med) & (m.n2o_t0_Mt > 0)]
print(f"reached-net-zero, Q3-solved scenarios with valid N2O(t0): {len(m)}")


def free_intercept_fit(x, y):
    b1, b0 = np.polyfit(x, y, 1)
    yh = b1 * x + b0
    r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    return b1, b0, r2


def origin_fit(x, y):
    """Least-squares slope through the origin: k minimising sum((y - k*x)^2)."""
    k = np.sum(x * y) / np.sum(x ** 2)
    yh = k * x
    r2 = 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    return k, r2


print("\n=== reproduce Panel 5 (sanity check against reported 0.343, R2=0.908) ===")
b1, b0, r2 = free_intercept_fit(m.n2o_t0_Mt.values, m.Q3_med.values)
print(f"  free-intercept OLS: slope={b1:.4f}  intercept={b0:+.4f} GtCO2/yr  R2={r2:.4f}")

print("\n=== the well-defined version: origin-constrained ===")
k0, r2_0 = origin_fit(m.n2o_t0_Mt.values, m.Q3_med.values)
print(f"  origin-constrained slope (no intercept): {k0:.4f} GtCO2/yr per Mt N2O/yr   R2={r2_0:.4f}")
print(f"  ({100*(k0/GWP_RATIO - 1):+.1f}% vs GWP100's {GWP_RATIO:.3f})")

ratio = m.Q3_med / m.n2o_t0_Mt
print("\n=== plain per-scenario ratio Q3_med / N2O(t0) ===")
print(f"  median = {ratio.median():.4f}   mean = {ratio.mean():.4f}   "
      f"IQR = [{ratio.quantile(.25):.4f}, {ratio.quantile(.75):.4f}]   "
      f"p10-p90 = [{ratio.quantile(.10):.4f}, {ratio.quantile(.90):.4f}]")
print(f"  ({100*(ratio.median()/GWP_RATIO - 1):+.1f}% vs GWP100 at the median)")

print("\n=== why free-intercept slope != median ratio: the intercept ===")
print(f"  free-intercept b0 = {b0:+.4f} GtCO2/yr -- nonzero, so slope = ratio - b0/N2O(t0),")
print(f"  i.e. the two are the same only if b0=0. Sign/size of b0 explains the 26% vs ~21% gap.")

print("\n=== spread across scenarios (origin-fit residual) ===")
resid = m.Q3_med.values - k0 * m.n2o_t0_Mt.values
print(f"  residual SD = {np.std(resid):.4f} GtCO2/yr  "
      f"({100*np.std(resid)/np.mean(m.Q3_med):.1f}% of mean Q3)")

print("\n=== spread across CONFIGS within a scenario (Q3_16-Q3_84 band, as fraction of Q3_med) ===")
frac_band = (m.Q3_84 - m.Q3_16) / m.Q3_med
print(f"  median (Q3_84-Q3_16)/Q3_med across scenarios = {frac_band.median():.3f} "
      f"({100*frac_band.median():.1f}% of the scenario's own Q3_med)")
print(f"  p10-p90 = [{frac_band.quantile(.1):.3f}, {frac_band.quantile(.9):.3f}]")

print("\n=== by category: origin-fit slope, median ratio, n ===")
rows = []
for cat in sorted(m.category.unique()):
    s = m[m.category == cat]
    if len(s) < 3:
        rows.append(dict(category=cat, n=len(s), k0=np.nan, med_ratio=np.nan))
        continue
    k0c, r2c = origin_fit(s.n2o_t0_Mt.values, s.Q3_med.values)
    rows.append(dict(category=cat, n=len(s), k0=k0c, r2=r2c,
                     med_ratio=float((s.Q3_med / s.n2o_t0_Mt).median())))
catdf = pd.DataFrame(rows)
print(catdf.to_string(index=False))

# ------------------------------------------------------------ 3-step ladder
print("\n" + "=" * 78)
print("THREE-STEP LADDER: GWP100 -> CO2-fe -> Q3")
print("=" * 78)
mc = cf.merge(sc[["scenario", "n2o_t0_Mt"]], on="scenario", how="left")
mc = mc[np.isfinite(mc.n2o_t0_Mt) & np.isfinite(mc.co2fe_med) & (mc.n2o_t0_Mt > 0)]
k_cf, r2_cf = origin_fit(mc.n2o_t0_Mt.values, mc.co2fe_med.values)
ratio_cf = (mc.co2fe_med / mc.n2o_t0_Mt).median()
print(f"n(CO2-fe, reached-NZ) = {len(mc)}   n(Q3, reached-NZ+solved) = {len(m)}")
print(f"  GWP100 (metric-based)                       : {GWP_RATIO:.4f} GtCO2e per Mt N2O/yr  (fixed, by definition)")
print(f"  CO2-fe (forcing-matched, linear IRF deconv.) : origin-fit {k_cf:.4f}   median-ratio {ratio_cf:.4f}   R2={r2_cf:.4f}")
print(f"  Q3 (temperature target, full nonlinear model): origin-fit {k0:.4f}   median-ratio {ratio.median():.4f}   R2={r2_0:.4f}")

total_gap_origin = k0 / GWP_RATIO - 1
metric_to_forcing = k_cf / GWP_RATIO - 1
forcing_to_carboncycle = k0 / k_cf - 1
print(f"\ntotal gap (Q3 vs GWP100, origin-fit)         : {100*total_gap_origin:+.1f}%")
print(f"  of which metric-vs-forcing (CO2fe vs GWP100): {100*metric_to_forcing:+.1f}%")
print(f"  of which carbon-cycle feedback (Q3 vs CO2fe): {100*forcing_to_carboncycle:+.1f}%")
# share of the total gap (in ratio units, additive on the k-scale) attributable to each step
step1 = k_cf - GWP_RATIO
step2 = k0 - k_cf
total = k0 - GWP_RATIO
print(f"\nadditive decomposition of the {k0 - GWP_RATIO:.4f} GtCO2/Mt gap:")
print(f"  metric-vs-forcing step (GWP100 -> CO2-fe): {step1:+.4f}  ({100*step1/total:.0f}% of the total gap)")
print(f"  carbon-cycle-feedback step (CO2-fe -> Q3): {step2:+.4f}  ({100*step2/total:.0f}% of the total gap)")
