"""Direct probe: does removal(t0) actually become ~0 after the pin, and how
far into the trajectory does the change extend? Runs category C1 twice
(smallest category with a full reached-net-zero set, 69 scenarios): once
with the fix (module default, pin_t0=True), once with it forced off, by
temporarily monkeypatching n2o_cdr_offset._gauss_newton_block."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import numpy as np
import pandas as pd

import n2o_cdr_offset as cdr
import n2o_stabilization_burden as sb

CAT = "C1"

results = {}
for label, pin in [("after (pinned)", True), ("before (unpinned)", False)]:
    orig = cdr._gauss_newton_block

    def wrapped(*a, _pin=pin, **k):
        k["pin_t0"] = _pin
        return orig(*a, **k)

    cdr._gauss_newton_block = wrapped
    try:
        rows, B, bdiag = sb.solve_category(CAT, verbose=False, do_q1q2=False, only_reached=True)
    finally:
        cdr._gauss_newton_block = orig
    results[label] = {r["scenario"]: r for r in rows if r["year"] == 2100 and r["reached_netzero"]}
    print(f"{label}: {len(results[label])} reached-net-zero scenarios solved")

names = sorted(results["after (pinned)"].keys(),
              key=lambda n: np.median(results["after (pinned)"][n]["Q3_abs"]))
probe_names = [names[0], names[len(names)//2], names[-1]]   # low/median/high Q3

print("\n" + "=" * 78)
print(f"EARLY TRAJECTORY at t0..t0+10yr, category {CAT}, config-median removal (GtCO2/yr)")
print("=" * 78)
for nm in probe_names:
    rb = results["before (unpinned)"][nm]
    ra = results["after (pinned)"][nm]
    t0 = ra["t0"]
    # Q3_removal_full is (n_timepoints, B) on the report-window timepoint grid
    # starting at whatever tp the solve used; reconstruct the years from t0
    # and the known annual .5 grid.
    full_b = rb["Q3_removal_full"]
    full_a = ra["Q3_removal_full"]
    med_b = np.median(full_b, axis=1)
    med_a = np.median(full_a, axis=1)
    # find index of t0 in the trajectory: Q3_removal_full spans 0..report_year
    # on the FULL tp grid (starts at 1750.5) -- locate t0 by nearest value
    # using the same tp source solve_category used (rb should carry it via
    # the module-level FAIR grid; fall back to assuming annual .5 grid from
    # 1750.5).
    n = len(med_a)
    tp_grid = np.arange(1750.5, 1750.5 + n, 1.0)
    i0 = int(np.argmin(np.abs(tp_grid - t0)))
    print(f"\n  {nm}  (t0={t0}, category-median Q3 rank: "
          f"{'low' if nm==probe_names[0] else 'median' if nm==probe_names[1] else 'high'})")
    print(f"    year:              " + "  ".join(f"{t0+k:7.1f}" for k in range(0, 11)))
    print(f"    before (unpinned): " + "  ".join(f"{med_b[i0+k]:7.3f}" for k in range(0, 11)))
    print(f"    after  (pinned):   " + "  ".join(f"{med_a[i0+k]:7.3f}" for k in range(0, 11)))

print("\n" + "=" * 78)
print("PLATEAU (Q3 @2100) FOR THESE SAME SCENARIOS")
print("=" * 78)
for nm in probe_names:
    b = np.median(results["before (unpinned)"][nm]["Q3_abs"])
    a = np.median(results["after (pinned)"][nm]["Q3_abs"])
    print(f"  {nm}: before={b:.4f}  after={a:.4f}  delta={a-b:+.4f} ({100*(a/b-1):+.2f}%)")
