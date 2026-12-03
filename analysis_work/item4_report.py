"""
Item 4 report -- run once analysis_work/item4_after_*.csv exists.

(a) Does the t0-pin fix change the early trajectory, and does the PLATEAU
    (2100 Q3) move? Before = analysis_work/item4_before/*.pkl (pre-fix
    cache). After = the freshly re-solved cache (post-fix, already written
    in place to outputs/_approachB_cache/{cat}.pkl by item4_rerun_q3.py) +
    analysis_work/item4_after_q3_per_scenario.csv.

(b) Window sensitivity: Q3 by category under three t0 filters (no min,
    t0<=2095, t0<=2090), with surviving scenario counts.
"""
import pickle
import numpy as np
import pandas as pd

CATS = ["C1", "C2", "C3", "C4", "C5"]

# ------------------------------------------------------------ (a) early trajectory + plateau
print("=" * 78)
print("(a) EARLY TRAJECTORY + PLATEAU: before (unpinned) vs after (t0 pinned to 0)")
print("=" * 78)

before_q3 = pd.read_csv("analysis_work/item4_before/approachB_q3_per_scenario.csv")
after_q3 = pd.read_csv("analysis_work/item4_after_q3_per_scenario.csv")

for cat in CATS:
    b = before_q3[(before_q3.category == cat) & before_q3.Q3_solved]
    a = after_q3[(after_q3.category == cat) & after_q3.Q3_solved]
    m = b[["scenario", "Q3_med"]].merge(a[["scenario", "Q3_med"]], on="scenario",
                                        suffixes=("_before", "_after"))
    d = m.Q3_med_after - m.Q3_med_before
    print(f"\n{cat}  (n={len(m)} reached-net-zero, Q3-solved scenarios)")
    print(f"  plateau (Q3 @2100) median:  before={m.Q3_med_before.median():.4f}  "
          f"after={m.Q3_med_after.median():.4f}  "
          f"delta={m.Q3_med_after.median() - m.Q3_med_before.median():+.4f} GtCO2/yr "
          f"({100*(m.Q3_med_after.median()/m.Q3_med_before.median()-1):+.2f}%)")
    print(f"  per-scenario delta: median={d.median():+.4f}  mean={d.mean():+.4f}  "
          f"max|delta|={d.abs().max():.4f}  "
          f"(median |delta| as %% of before: {100*(d.abs()/m.Q3_med_before).median():.2f}%%)")

# early-trajectory shape: pull the actual removal(t0..t0+10) for a couple of
# scenarios per category, before vs after, from the cached pkl blobs (rows
# aren't retained per-scenario in the cache; re-derive from the raw pkl's
# pooled columns isn't possible post-hoc, so this part reports the t0 value
# itself, which IS retained -- Q3_abs is |removal| at the report year only,
# not the full trajectory; the t0 boundary value is what part (a) below
# checks directly via a fresh single-scenario probe, since the full
# trajectory isn't cached).
print("\n(early-trajectory shape at t0 itself: see the direct single-scenario probe below)")

# ------------------------------------------------------------ (b) window sensitivity
print("\n" + "=" * 78)
print("(b) WINDOW SENSITIVITY: Q3 by category under three t0 filters (post-fix data)")
print("=" * 78)

filters = [("no minimum (all reached-NZ)", lambda t0: np.isfinite(t0)),
          ("t0 <= 2095 (>=5 yr window)", lambda t0: t0 <= 2095.5),
          ("t0 <= 2090 (>=10 yr window)", lambda t0: t0 <= 2090.5)]

for label, fn in filters:
    print(f"\n-- {label} --")
    print(f"  {'cat':4s} {'n':>4s} {'Q3 median':>10s} {'Q3 16-84%':>18s}")
    for cat in CATS:
        a = after_q3[(after_q3.category == cat) & after_q3.Q3_solved]
        a = a[fn(a.t0.to_numpy())]
        if len(a) == 0:
            print(f"  {cat:4s} {0:4d}  n/a")
            continue
        print(f"  {cat:4s} {len(a):4d} {a.Q3_med.median():10.4f}  "
              f"[{a.Q3_med.quantile(.16):7.4f}, {a.Q3_med.quantile(.84):7.4f}]")
