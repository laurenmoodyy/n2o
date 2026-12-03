"""Re-run the Q3 (Approach B) solve for C1-C5 (the only categories with
reached-net-zero scenarios) using the t0-pinned Gauss-Newton fix in
n2o_cdr_offset._gauss_newton_block (default pin_t0=True as of this session).
Overwrites outputs/_approachB_cache/{cat}.pkl and the derived CSVs -- the
pre-fix versions are backed up in analysis_work/item4_before/.
"""
import os, sys, time
sys.path.insert(0, ".")
os.chdir(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import n2o_stab_approachB as apb

t0 = time.time()
summ, bind, q3scen, co2fe = apb.part_b(["C1", "C2", "C3", "C4", "C5"], force=True)
print(f"\nTOTAL TIME: {time.time()-t0:.0f}s")

summ.to_csv("analysis_work/item4_after_summarise.csv", index=False)
q3scen.to_csv("analysis_work/item4_after_q3_per_scenario.csv", index=False)
if len(co2fe):
    co2fe.to_csv("analysis_work/item4_after_co2fe_per_scenario.csv", index=False)
print("wrote analysis_work/item4_after_{summarise,q3_per_scenario,co2fe_per_scenario}.csv")
print("(outputs/approachB_*.csv left untouched -- those are the pre-fix, all-8-category files;")
print(" outputs/_approachB_cache/{C1..C5}.pkl WAS overwritten with the pin_t0 fix -- pre-fix")
print(" copies are in analysis_work/item4_before/)")
