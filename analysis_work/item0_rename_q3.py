"""One-shot, ordered rename of Q3 -> removal_burden across the three files
that use it. Order matters: longer/more-specific patterns are replaced
before shorter ones they contain, so nothing gets double-mangled."""
import re

FILES = ["n2o_stabilization_burden.py", "n2o_stab_approachB.py", "n2o_stab_timeseries.py"]

# (old, new) in strict longest-first order
MAP = [
    ("Q3_removal_full", "removal_burden_full"),
    ("_worker_validate_q3", "_worker_validate_removal_burden"),
    ("approachB_q3_per_scenario", "approachB_removal_burden_per_scenario"),
    ("timeseries_B_q3_trajectories", "timeseries_B_removal_burden_trajectories"),
    ("n_hard_clip_q3", "n_hard_clip_removal_burden"),
    ("n_below_ref_q3", "n_below_ref_removal_burden"),
    ("_validate_q3", "_validate_removal_burden"),
    ("validate_q3", "validate_removal_burden"),
    ("q3scen_all", "removal_burden_scen_all"),
    ("q3scen", "removal_burden_scen"),
    ("q3ok", "removal_burden_ok"),
    ("q3_cols_all", "removal_burden_cols_all"),
    ("q3_cols_nz", "removal_burden_cols_nz"),
    ("q3_cols_non", "removal_burden_cols_non"),
    ("q3_configmed", "removal_burden_configmed"),
    ("q3_config16", "removal_burden_config16"),
    ("q3_config84", "removal_burden_config84"),
    ("fit_ppm_q3", "fit_ppm_removal_burden"),
    ("fit_q3_med", "fit_removal_burden_med"),
    ("fit_q3_max", "fit_removal_burden_max"),
    ("fit_max_q3", "fit_max_removal_burden"),
    ("fit_med_q3", "fit_med_removal_burden"),
    ("nclip_q3", "nclip_removal_burden"),
    ("nbelow_q3", "nbelow_removal_burden"),
    ("hard_clip_q3", "hard_clip_removal_burden"),
    ("below_ref_q3", "below_ref_removal_burden"),
    ("Q3_abs", "removal_burden_abs"),
    ("Q3_med", "removal_burden_med"),
    ("Q3_16", "removal_burden_16"),
    ("Q3_84", "removal_burden_84"),
    ("Q3_solved", "removal_burden_solved"),
    ("q3_med", "removal_burden_med"),
    ('"Q3"', '"removal_burden"'),
    ("'Q3'", "'removal_burden'"),
]

for fname in FILES:
    with open(fname) as fh:
        text = fh.read()
    before_len = len(text)
    for old, new in MAP:
        text = text.replace(old, new)
    with open(fname, "w") as fh:
        fh.write(text)
    print(f"{fname}: rewritten ({before_len} -> {len(text)} chars)")

print("\nremaining bare Q3/q3 occurrences (for manual review):")
for fname in FILES:
    with open(fname) as fh:
        for i, line in enumerate(fh, 1):
            if re.search(r"[Qq]3", line):
                print(f"  {fname}:{i}: {line.rstrip()}")
