#!/usr/bin/env python
"""
postrun_verify_spotcheck.py -- INDEPENDENT spot-check of Tier B / Tier C
against the raw sweep output. Run standalone on the cluster after
postrun_tier_abc.py finishes.

DELIBERATELY DOES NOT IMPORT postrun_common.py, postrun_tier_abc.py, or
postrun_tier_e.py. If it reused those modules' readers, a bug in how they
index (arm, scenario details 3D array) or parse filenames would be present
on BOTH sides of every comparison here and this script would report a
clean pass on wrong data -- exactly the failure mode this check exists to
catch. Every read below uses np.load directly and re-derives everything
from scratch: which scenario, which config, which percentile. The only
things shared with the rest of this project are (a) reading the same raw
.npz files, which is unavoidable -- that's what's being checked -- and
(b) plain literal constants (channel key names, the CO2_REF-style numbers
are NOT used here at all) copied as plain strings, not imported.

This is the one check that catches a systematic read error -- wrong axis,
an off-by-one scenario index, the wrong file entirely. Every check inside
postrun_tier_abc.py itself tests INTERNAL consistency (ar6 vs itself,
emissions p5==p95, arm counts) and would pass happily even if every
number in Tier B were shifted by one scenario -- only an independently
re-derived comparison against the raw source catches that.
"""
import os
import sys

import numpy as np

WAE_PROJECT_DIR = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(WAE_PROJECT_DIR, "raw_output")
CHANNELS_DIR = os.path.join(RAW_DIR, "_channels")
FORCING_DIR = os.path.join(RAW_DIR, "_forcing_channels")
POSTRUN_DIR = os.path.join(WAE_PROJECT_DIR, "postrun")

PERCENTILE_LEVELS = [5, 16, 50, 84, 95]   # must match postrun_common.PERCENTILE_LEVELS -- written here as a
                                           # plain literal, not imported, so this check doesn't inherit a typo there
TIMEBOUNDS_LEN = 551   # same reasoning: a plain literal, not imported from postrun_common.TIMEBOUNDS_LEN
TIMEPOINTS_LEN = 550
# EMISSIONS_KEYS: same set as postrun_common.EMISSIONS_KEYS, copied as a
# plain literal for the same independence reason -- this script must not
# import anything that could share a bug with what it's checking.
EMISSIONS_KEYS = {"n2o", "ch4", "co2_ffi", "co2_afolu", "sulfur"}


def _log(msg):
    print(msg, flush=True)


def _channel_path(cat, arm, key):
    return os.path.join(CHANNELS_DIR, f"n2opct_harm_calibrated_{cat}_freeze_{arm}_{key}_raw.npz")


def _load_raw(path, required_keys):
    with np.load(path, allow_pickle=False) as d:
        for k in required_keys:
            if k not in d.files:
                raise ValueError(f"{path}: missing key {k!r} (present: {d.files})")
        return {k: d[k] for k in d.files}


def _tier_b_value(variable, global_idx, arm_idx, time_idx):
    path = os.path.join(POSTRUN_DIR, "tierB", f"{variable}.npz")
    with np.load(path, allow_pickle=False) as d:
        return d["data"][global_idx, arm_idx, time_idx, :]


def _tier_c_value(kind, global_idx, arm_idx, time_idx, specie_idx):
    path = os.path.join(POSTRUN_DIR, "tierC", f"{kind}.npz")
    with np.load(path, allow_pickle=False) as d:
        return d["data"][global_idx, arm_idx, time_idx, specie_idx]


def _find_specie_index(species_array, specie_name):
    for i, s in enumerate(species_array):
        if str(s) == specie_name:
            return i
    raise ValueError(f"specie {specie_name!r} not found among {[str(s) for s in species_array]}")


def _global_lookup(scenario_id):
    idx_path = os.path.join(POSTRUN_DIR, "scenario_index.npz")
    with np.load(idx_path, allow_pickle=False) as d:
        sids = [str(s) for s in d["scenario_id"]]
        gidx = d["global_idx"]
    for s, g in zip(sids, gidx):
        if s == scenario_id:
            return int(g)
    raise ValueError(f"scenario_id {scenario_id!r} not found in postrun/scenario_index.npz")


def _arm_index(arm_name):
    idx_path = os.path.join(POSTRUN_DIR, "index.npz")
    with np.load(idx_path, allow_pickle=False) as d:
        arm_names = [str(a) for a in d["arm_names"]]
    return arm_names.index(arm_name)


def _time_index(time_axis_name, year):
    idx_path = os.path.join(POSTRUN_DIR, "index.npz")
    with np.load(idx_path, allow_pickle=False) as d:
        axis = d[time_axis_name]
    return int(np.argmin(np.abs(axis - year))), float(axis[int(np.argmin(np.abs(axis - year)))])


def check_channel_cell(cat, arm, key, scenario_local_idx=0, year=2100.0, is_emissions=False, tier_a_var=None):
    """Loads the raw channel file, picks scenario_local_idx (position
    WITHIN THAT FILE, which for an anchor-dependent arm is automatically
    one of the scenarios that actually reaches the anchor -- there is no
    other kind of scenario in that file), computes the 5 percentiles at
    the nearest year from scratch, and compares against Tier B."""
    path = _channel_path(cat, arm, key)
    raw = _load_raw(path, ["axis_order", "scenario_ids", "config_ids", key])
    axis_order = [str(a) for a in raw["axis_order"]]
    # BUG FOUND running the real jobs (found independently here too, not
    # just in postrun_common.py -- this script deliberately reimplements
    # its own check rather than importing that fix, so it needed catching
    # separately): axis_order[0] is 'timepoints' for emissions keys and
    # 'timebounds' otherwise, not always 'timebounds'. Cross-check against
    # is_emissions (already a parameter here) rather than assuming one
    # fixed layout.
    expected_grid = "timepoints" if is_emissions else "timebounds"
    assert len(axis_order) == 3, f"{path}: axis_order has {len(axis_order)} entries, expected 3: {axis_order}"
    assert axis_order[1:] == ["scenario", "config"], (
        f"{path}: axis_order[1:] = {axis_order[1:]}, expected ['scenario', 'config']")
    assert axis_order[0] in ("timebounds", "timepoints"), (
        f"{path}: axis_order[0] = {axis_order[0]!r}, expected 'timebounds' or 'timepoints'")
    assert axis_order[0] == expected_grid, (
        f"{path}: axis_order declares grid {axis_order[0]!r}, but key={key!r} "
        f"(is_emissions={is_emissions}) is expected to be on {expected_grid!r} -- mislabelled file.")

    time_axis_name = expected_grid
    time_axis = raw.get(time_axis_name)
    if time_axis is None:
        # timepoints isn't stored in every file the same way -- read it
        # from a file that has it (n2o) if this key's own file lacks it.
        alt = _load_raw(_channel_path(cat, arm, "n2o"), ["timepoints"])
        time_axis = alt["timepoints"]
    expected_len = TIMEPOINTS_LEN if time_axis_name == "timepoints" else TIMEBOUNDS_LEN
    assert len(time_axis) == expected_len, (
        f"{path}: its own {time_axis_name!r} array has {len(time_axis)} entries, expected "
        f"{expected_len} -- the file's declared grid and its own data disagree.")
    t_idx = int(np.argmin(np.abs(time_axis.astype(float) - year)))
    actual_year = float(time_axis[t_idx])

    scenario_id = str(raw["scenario_ids"][scenario_local_idx])
    arr = raw[key]   # (n_time, n_scen_in_file, n_cfg)
    # belt and braces alongside axis_order: axis_order could in principle
    # be right while the array itself is some other shape.
    expected_shape = (len(time_axis), len(raw["scenario_ids"]), len(raw["config_ids"]))
    assert arr.shape == expected_shape, (
        f"{path}: {key!r} array has shape {arr.shape}, expected {expected_shape}")
    column = arr[t_idx, scenario_local_idx, :].astype(np.float64)   # (n_cfg,)
    raw_pct = np.percentile(column, PERCENTILE_LEVELS)

    global_idx = _global_lookup(scenario_id)
    arm_idx = _arm_index(arm)
    tb_time_idx, tb_actual_year = _time_index(time_axis_name, year)
    assert abs(tb_actual_year - actual_year) < 1e-6, (
        f"time-axis lookup disagreement: raw file nearest-year={actual_year}, "
        f"postrun/index.npz nearest-year={tb_actual_year} -- these should be identical grids")
    tb_value = _tier_b_value(key if key != "temperature" else "temperature", global_idx, arm_idx, tb_time_idx)

    ok = np.allclose(raw_pct, tb_value, rtol=1e-4, atol=1e-4)
    return dict(check=f"Tier B channel: {cat}/{arm}/{key} scenario={scenario_id} year={actual_year}",
               raw_percentiles=raw_pct.tolist(), tier_b_percentiles=tb_value.tolist(),
               max_abs_diff=float(np.max(np.abs(raw_pct - tb_value))), ok=bool(ok),
               n_configs=column.shape[0])


def check_forcing_cell(cat, arm, specie_name, scenario_local_idx=0, year=2100.0):
    """Same idea for a _forcing_channels/ file -- specie_name is matched
    from inside the file (never parsed from a filename, same discipline
    the real pipeline uses), and the comparison is against Tier C's
    median-only array (not Tier B percentiles -- Tier C stores median
    only, by design, to keep its size down)."""
    prefix = f"n2opct_harm_calibrated_{cat}_freeze_{arm}_forcing_"
    candidates = [f for f in os.listdir(FORCING_DIR) if f.startswith(prefix) and f.endswith("_raw.npz")]
    match_path = None
    for fname in candidates:
        with np.load(os.path.join(FORCING_DIR, fname), allow_pickle=False) as d:
            if str(np.asarray(d["specie_name"]).reshape(-1)[0]) == specie_name:
                match_path = os.path.join(FORCING_DIR, fname)
                break
    if match_path is None:
        raise FileNotFoundError(f"no forcing file for {cat}/{arm}/specie={specie_name!r} among {len(candidates)} candidates")

    # FORCING FILES HAVE NO axis_order ARRAY -- confirmed from the original
    # inspection (exactly forcing, specie_name, scenario_ids, config_ids,
    # timebounds). Do not ask _load_raw to require it. Validated by SHAPE
    # instead, which is stronger than a declared string: forcing.shape
    # must equal (len(timebounds), len(scenario_ids), len(config_ids)).
    raw = _load_raw(match_path, ["scenario_ids", "config_ids", "forcing", "timebounds", "specie_name"])
    assert "timepoints" not in raw, f"{match_path}: unexpectedly carries a timepoints array"
    assert len(raw["timebounds"]) == TIMEBOUNDS_LEN, (
        f"{match_path}: its own timebounds array has {len(raw['timebounds'])} entries, "
        f"expected {TIMEBOUNDS_LEN}.")
    expected_shape = (len(raw["timebounds"]), len(raw["scenario_ids"]), len(raw["config_ids"]))
    assert raw["forcing"].shape == expected_shape, (
        f"{match_path}: 'forcing' array has shape {raw['forcing'].shape}, expected {expected_shape} "
        f"(= len(timebounds), len(scenario_ids), len(config_ids))."
    )
    t_idx = int(np.argmin(np.abs(raw["timebounds"].astype(float) - year)))
    actual_year = float(raw["timebounds"][t_idx])

    scenario_id = str(raw["scenario_ids"][scenario_local_idx])
    column = raw["forcing"][t_idx, scenario_local_idx, :].astype(np.float64)
    raw_median = float(np.nanmedian(column))

    global_idx = _global_lookup(scenario_id)
    arm_idx = _arm_index(arm)
    tb_time_idx, tb_actual_year = _time_index("timebounds", year)
    assert abs(tb_actual_year - actual_year) < 1e-6

    species_path = os.path.join(POSTRUN_DIR, "tierC", "median.npz")
    with np.load(species_path, allow_pickle=False) as d:
        species_arr = d["species"]
    sp_idx = _find_specie_index(species_arr, specie_name)
    tc_value = float(_tier_c_value("median", global_idx, arm_idx, tb_time_idx, sp_idx))

    ok = np.isclose(raw_median, tc_value, rtol=1e-4, atol=1e-4, equal_nan=True)
    return dict(check=f"Tier C forcing: {cat}/{arm}/specie={specie_name} scenario={scenario_id} year={actual_year}",
               raw_median=raw_median, tier_c_median=tc_value,
               abs_diff=(abs(raw_median - tc_value) if not (np.isnan(raw_median) and np.isnan(tc_value)) else 0.0),
               ok=bool(ok))


def main():
    results = []
    errors = []

    # 1. timebounds variable, always-defined arm, ar6
    try:
        results.append(check_channel_cell("C1", "ar6", "temperature", scenario_local_idx=0, year=2100.0))
    except Exception as e:
        errors.append(("C1/ar6/temperature", repr(e)))

    # 2. emissions variable (timepoints grid), always-defined arm
    try:
        results.append(check_channel_cell("C3", "ar6", "n2o", scenario_local_idx=0, year=2050.0, is_emissions=True))
    except Exception as e:
        errors.append(("C3/ar6/n2o", repr(e)))

    # 3. anchor-dependent arm -- scenario_local_idx=0 is, by construction,
    #    one of the scenarios that actually reaches this anchor (the file
    #    contains no others).
    try:
        results.append(check_channel_cell("C1", "zeroN2O_nzco2", "temperature", scenario_local_idx=0, year=2150.0))
    except Exception as e:
        errors.append(("C1/zeroN2O_nzco2/temperature", repr(e)))

    # 4. a different category + a grid arm, concentration variable (timebounds)
    try:
        results.append(check_channel_cell("C4", "grid_2026_50", "concentration_co2", scenario_local_idx=1, year=2200.0))
    except Exception as e:
        errors.append(("C4/grid_2026_50/concentration_co2", repr(e)))

    # 5. forcing channel -- direct N2O species, ar6
    try:
        results.append(check_forcing_cell("C1", "ar6", "N2O", scenario_local_idx=0, year=2100.0))
    except Exception as e:
        errors.append(("C1/ar6/forcing/N2O", repr(e)))

    # 6. forcing channel on an anchor-dependent arm, different category
    try:
        results.append(check_forcing_cell("C3", "zeroN2O_nzghg", "N2O", scenario_local_idx=0, year=2200.0))
    except Exception as e:
        errors.append(("C3/zeroN2O_nzghg/forcing/N2O", repr(e)))

    # 7. a reduced-arm (15-arm) category, plain always-defined arm
    try:
        results.append(check_channel_cell("C7", "pct50", "temperature", scenario_local_idx=0, year=2100.0))
    except Exception as e:
        errors.append(("C7/pct50/temperature", repr(e)))

    _log("=" * 78)
    _log("postrun_verify_spotcheck.py -- independent spot-check results")
    _log("=" * 78)
    n_pass = 0
    lines_md = ["| cell | raw | tier B/C | max abs diff | result |", "|---|---|---|---|---|"]
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        n_pass += int(r["ok"])
        if "raw_percentiles" in r:
            _log(f"[{status}] {r['check']}")
            _log(f"    raw (from-scratch) percentiles p5/16/50/84/95: {r['raw_percentiles']}")
            _log(f"    Tier B stored percentiles:                     {r['tier_b_percentiles']}")
            _log(f"    max abs diff: {r['max_abs_diff']:.6g}   n_configs={r['n_configs']}")
            lines_md.append(f"| {r['check']} | {r['raw_percentiles']} | {r['tier_b_percentiles']} | {r['max_abs_diff']:.6g} | {status} |")
        else:
            _log(f"[{status}] {r['check']}")
            _log(f"    raw (from-scratch) median: {r['raw_median']:.6g}")
            _log(f"    Tier C stored median:      {r['tier_c_median']:.6g}")
            _log(f"    abs diff: {r['abs_diff']:.6g}")
            lines_md.append(f"| {r['check']} | {r['raw_median']:.6g} | {r['tier_c_median']:.6g} | {r['abs_diff']:.6g} | {status} |")
    for cell, err in errors:
        _log(f"[ERROR] {cell}: {err}")
        lines_md.append(f"| {cell} | ERROR | {err} | | ERROR |")

    _log("")
    _log(f"TOTAL: {n_pass}/{len(results)} passed, {len(errors)} errored out of {len(results) + len(errors)} cells checked")

    # append to RESULTS.md WITHOUT importing postrun_common -- plain file append, atomic via temp+replace
    results_md = os.path.join(POSTRUN_DIR, "RESULTS.md")
    import tempfile
    import datetime
    header = f"\n## Independent spot-check (postrun_verify_spotcheck.py)\n_{datetime.datetime.now().isoformat(timespec='seconds')}_\n\n"
    body = header + f"{n_pass}/{len(results)} passed, {len(errors)} errored.\n\n" + "\n".join(lines_md) + "\n"
    existing = ""
    if os.path.exists(results_md):
        with open(results_md) as f:
            existing = f.read()
    fd, tmp = tempfile.mkstemp(dir=POSTRUN_DIR, prefix=".tmp_", suffix=".RESULTS.md.partial")
    os.close(fd)
    with open(tmp, "w") as f:
        f.write(existing + body)
    os.replace(tmp, results_md)

    if errors or n_pass < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
