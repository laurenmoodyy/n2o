#!/usr/bin/env python
"""
postrun_tier_abc.py -- Tiers A (scalars, full config axis), B (everything,
config percentiles) and C (forcing channels) of the postrun intermediate
build. CLUSTER-ONLY -- run via run_postrun_tiers_abc.sbatch. Reads only
raw_output/_channels/ and raw_output/_forcing_channels/ under
WAE_PROJECT_DIR; writes only under postrun/.

Resumable per category: each category's contribution to every Tier A/B/C
array is checkpointed (postrun_common.checkpoint_done/_mark) only after
that category's slice of every output array has been written to disk
(atomically). A category that was interrupted mid-way is simply redone in
full on the next run -- cheap, since a single category's load+percentile
pass is a small fraction of the whole run (see the pilot-timing note in
the sbatch header).

Tier E (the Gauss-Newton removal solve and the exchange rate) is a
SEPARATE script/job (postrun_tier_e.py) -- this script leaves
removal_burden / exchange-rate fields as NaN placeholders in the Tier A/B
arrays it owns; postrun_tier_e.py fills its own dedicated files
(postrun/tierA/removal_burden_*.npz, postrun/tierB/removal_burden.npz).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

import postrun_common as pc

# ============================================================
# Global scenario index / metadata -- built once, cached.
# ============================================================
def get_scenario_index():
    idx_path = os.path.join(pc.OUT_DIR, "scenario_index.npz")
    if pc.npz_is_valid(idx_path, required_keys=["category", "scenario_id", "model", "scenario", "global_idx"]):
        with np.load(idx_path, allow_pickle=False) as d:
            return pd.DataFrame({k: d[k] for k in d.files})
    pc.log("Building global scenario index from every category's ar6 channel file...")
    idx = pc.build_global_scenario_index()
    pc.atomic_savez(idx_path, **{c: idx[c].values for c in idx.columns})
    pc.log(f"  {len(idx)} scenarios total across {idx.category.nunique()} categories")
    return idx


def get_scenario_metadata(scenario_index):
    meta_path = os.path.join(pc.OUT_DIR, "scenario_metadata.csv")
    if os.path.exists(meta_path):
        try:
            return pd.read_csv(meta_path)
        except Exception as e:
            pc.log(f"  scenario_metadata.csv unreadable ({e!r}), rebuilding")
    pc.log("Building scenario metadata (anchors + was_infilled per core species)...")
    meta = pc.build_scenario_metadata(scenario_index)
    _dir = os.path.dirname(meta_path)
    fd_path = meta_path + ".tmp"
    meta.to_csv(fd_path, index=False)
    os.replace(fd_path, meta_path)
    return meta


# ============================================================
# TIER B variable list. Each entry: output name, source ('channel' or
# 'forcing'), and for 'forcing' sources the specie_name to match.
# ============================================================
TIER_B_CHANNEL_VARS = list(pc.CHANNEL_KEYS)  # temperature, forcing_total, n2o, ch4, co2_ffi, co2_afolu, sulfur, concentration_n2o, concentration_co2
TIER_B_FORCING_VARS = {"forcing_N2O": "N2O", "forcing_CO2": "CO2"}  # direct-channel species needed for the paired-Δforcing trio

TIER_B_PAIRED_VARS = ["paired_dT", "paired_dforcing_N2O", "paired_dforcing_CO2", "paired_dforcing_total"]


def _global_shape(n_time):
    return (len(pc.CATEGORIES) and None, pc.N_ARMS, n_time, 5)  # placeholder; real shape built with n_scenarios


class TierBAccumulator:
    """One (n_scenarios_global, n_arms, n_time, 5) float32 array per
    variable, NaN-initialised, filled in category-by-category. `n_time`
    differs by grid (551 timebounds vs 550 timepoints) -- tracked per
    variable via pc.EMISSIONS_KEYS."""

    def __init__(self, n_scenarios, timebounds, timepoints):
        self.n_scenarios = n_scenarios
        self.timebounds = timebounds
        self.timepoints = timepoints
        self.arrays = {}
        self.grid_of = {}
        names = TIER_B_CHANNEL_VARS + list(TIER_B_FORCING_VARS.keys()) + TIER_B_PAIRED_VARS
        for name in names:
            is_emissions = name in pc.EMISSIONS_KEYS
            n_time = len(timepoints) if is_emissions else len(timebounds)
            self.grid_of[name] = "timepoints" if is_emissions else "timebounds"
            path = os.path.join(pc.OUT_DIR, "tierB", f"{name}.npz")
            if pc.npz_is_valid(path, required_keys=["data"]):
                with np.load(path, allow_pickle=False) as d:
                    arr = d["data"]
                if arr.shape == (n_scenarios, pc.N_ARMS, n_time, 5):
                    self.arrays[name] = arr.astype(np.float32)
                    continue
                pc.log(f"  tierB/{name}.npz has shape {arr.shape}, expected "
                       f"{(n_scenarios, pc.N_ARMS, n_time, 5)} -- rebuilding fresh.")
            self.arrays[name] = np.full((n_scenarios, pc.N_ARMS, n_time, 5), np.nan, dtype=np.float32)

    def save_all(self):
        os.makedirs(os.path.join(pc.OUT_DIR, "tierB"), exist_ok=True)
        for name, arr in self.arrays.items():
            path = os.path.join(pc.OUT_DIR, "tierB", f"{name}.npz")
            pc.atomic_savez(path, data=arr, grid=np.array([self.grid_of[name]]))


class TierAAccumulator:
    """Per-quantity (n_scenarios, n_arms, n_eval_years, n_configs) or
    (n_scenarios, n_arms, n_configs) arrays -- configs kept individually
    addressable throughout (no percentile collapse), per the brief."""

    PER_YEAR_VARS = ["paired_dT", "paired_dforcing_N2O", "paired_dforcing_CO2", "paired_dforcing_total",
                     "temperature", "forcing_CO2", "forcing_N2O", "forcing_total",
                     "concentration_co2", "concentration_n2o"]
    SCALAR_VARS = ["peak_warming", "peak_warming_year",
                  "cum_n2o_abated_Mt", "cum_n2o_abated_Mtyr"]

    def __init__(self, n_scenarios, n_configs):
        self.n_scenarios = n_scenarios
        self.n_configs = n_configs
        self.arrays = {}
        for name in self.PER_YEAR_VARS:
            path = os.path.join(pc.OUT_DIR, "tierA", f"{name}.npz")
            shape = (n_scenarios, pc.N_ARMS, len(pc.EVAL_YEARS_A), n_configs)
            self.arrays[name] = self._load_or_init(path, shape)
        for name in self.SCALAR_VARS:
            path = os.path.join(pc.OUT_DIR, "tierA", f"{name}.npz")
            shape = (n_scenarios, pc.N_ARMS, n_configs)
            self.arrays[name] = self._load_or_init(path, shape)

    @staticmethod
    def _load_or_init(path, shape):
        if pc.npz_is_valid(path, required_keys=["data"]):
            with np.load(path, allow_pickle=False) as d:
                arr = d["data"]
            if arr.shape == shape:
                return arr.astype(np.float32)
        return np.full(shape, np.nan, dtype=np.float32)

    def save_all(self):
        os.makedirs(os.path.join(pc.OUT_DIR, "tierA"), exist_ok=True)
        for name, arr in self.arrays.items():
            path = os.path.join(pc.OUT_DIR, "tierA", f"{name}.npz")
            extra = {}
            if name in self.PER_YEAR_VARS:
                extra["eval_years"] = np.asarray(pc.EVAL_YEARS_A)
            pc.atomic_savez(path, data=arr, **extra)


# ============================================================
# TIER C accumulator: forcing channels, median-only paired-Δ, per (cat, arm, year).
# ============================================================
class TierCAccumulator:
    """BUG FOUND auditing resumability (2026-09-22): unlike TierAAccumulator/
    TierBAccumulator, this used to only load existing on-disk state LAZILY,
    inside ensure_species() -- which only runs when a category is actually
    PROCESSED. On a resumed run where every category in --categories is
    already checkpointed, ensure_species() never fires at all, leaving
    species/median_arr/paired_arr as None for the WHOLE run -- and main()'s
    final verification step (_check_forcing_sum) reads tc_acc.median_arr
    unconditionally, which would crash (TypeError: 'NoneType' object is
    not subscriptable) on exactly that path. Fixed to load eagerly in
    __init__, matching Tier A/B's own pattern, via _try_eager_load below.

    species_all_nan is now PERSISTED (as a boolean array parallel to
    species) rather than re-derived from the reloaded arrays -- re-deriving
    it by checking "is this specie's slice entirely NaN across the full
    reloaded array" would be WRONG: categories not yet processed are
    NaN-by-construction in every array this accumulator owns, which would
    make any real (non-all-NaN) specie look all-NaN for as long as any
    category remains unprocessed. The saved flag reflects only what has
    actually been checked so far, exactly reproducing the AND-reduction
    ensure_species()/the per-category fill loop already perform.
    """
    def __init__(self, n_scenarios, timebounds):
        self.n_scenarios = n_scenarios
        self.timebounds = timebounds
        self.n_time = len(timebounds)
        self.species = None          # filled once, from the first category processed OR reloaded from disk
        self.species_all_nan = {}    # specie_name -> bool, determined empirically, persisted (see above)
        self.median_arr = None       # (n_scenarios, n_arms, n_time, n_species) -- per-column median only
        self.paired_arr = None       # (n_scenarios, n_arms, n_time, n_species) -- paired Δ vs ar6, median only
        self._try_eager_load()

    def _try_eager_load(self):
        median_path = os.path.join(pc.OUT_DIR, "tierC", "median.npz")
        paired_path = os.path.join(pc.OUT_DIR, "tierC", "paired_dforcing.npz")
        if not (pc.npz_is_valid(median_path, required_keys=["data", "species"])
               and pc.npz_is_valid(paired_path, required_keys=["data", "species"])):
            return  # genuinely nothing to resume -- ensure_species() allocates fresh on the first category processed
        with np.load(median_path, allow_pickle=False) as d:
            species = [str(s) for s in d["species"]]
            median_arr = d["data"]
            all_nan_arr = d["species_all_nan"] if "species_all_nan" in d.files else None
        with np.load(paired_path, allow_pickle=False) as d:
            species_p = [str(s) for s in d["species"]]
            paired_arr = d["data"]
        if species != species_p:
            pc.log("  tierC/median.npz and paired_dforcing.npz species lists disagree -- ignoring cached state, rebuilding fresh.")
            return
        expected_shape = (self.n_scenarios, pc.N_ARMS, self.n_time, len(species))
        if median_arr.shape != expected_shape or paired_arr.shape != expected_shape:
            pc.log(f"  tierC/*.npz shape {median_arr.shape} != expected {expected_shape} -- rebuilding fresh.")
            return
        self.species = species
        self.median_arr = median_arr.astype(np.float32)
        self.paired_arr = paired_arr.astype(np.float32)
        if all_nan_arr is not None:
            self.species_all_nan = {sp: bool(v) for sp, v in zip(species, all_nan_arr)}
        # else: older files written before species_all_nan was persisted --
        # left empty; the all-NaN report will only reflect categories
        # (re-)processed in this run, same as before this fix, until every
        # category has been processed at least once under the new code.
        pc.log(f"  tierC: reloaded existing state for {len(species)} species from disk (resume).")

    def ensure_species(self, species_list):
        if self.species is None:
            self.species = list(species_list)
            shape = (self.n_scenarios, pc.N_ARMS, self.n_time, len(self.species))
            self.median_arr = np.full(shape, np.nan, dtype=np.float32)
            self.paired_arr = np.full(shape, np.nan, dtype=np.float32)
        else:
            assert list(species_list) == self.species, "forcing species list changed between categories"

    def save_all(self):
        os.makedirs(os.path.join(pc.OUT_DIR, "tierC"), exist_ok=True)
        all_nan_arr = np.asarray([self.species_all_nan.get(sp, True) for sp in self.species])
        pc.atomic_savez(os.path.join(pc.OUT_DIR, "tierC", "median.npz"),
                        data=self.median_arr, species=np.asarray(self.species),
                        species_all_nan=all_nan_arr)
        pc.atomic_savez(os.path.join(pc.OUT_DIR, "tierC", "paired_dforcing.npz"),
                        data=self.paired_arr, species=np.asarray(self.species),
                        species_all_nan=all_nan_arr)


# ============================================================
# Per-category processing
# ============================================================
def process_category(cat, scenario_index, tb_acc, ta_acc, tc_acc, check_state):
    pc.log(f"=== {cat} ===")
    sub = scenario_index[scenario_index.category == cat]
    sid_to_gidx = dict(zip(sub.scenario_id, sub.global_idx))

    # ---- completeness check ----
    chan_files, chan_unparsed = pc.list_channel_files(cat)
    forc_files, forc_unparsed = pc.list_forcing_files(cat)
    n_chan = len(chan_files)
    n_forc = sum(len(v) for v in forc_files.values())
    exp_chan = pc.EXPECTED_CHANNELS_COUNT[cat]
    exp_forc = pc.EXPECTED_FORCING_COUNT[cat]
    ok_counts = (n_chan == exp_chan) and (n_forc == exp_forc) and not chan_unparsed and not forc_unparsed
    check_state.setdefault("completeness", []).append(dict(
        category=cat, n_channels=n_chan, expected_channels=exp_chan,
        n_forcing=n_forc, expected_forcing=exp_forc,
        n_unparsed_channel=len(chan_unparsed), n_unparsed_forcing=len(forc_unparsed), ok=ok_counts,
    ))
    if not ok_counts:
        msg = (f"{cat}: FILE COUNT MISMATCH -- channels {n_chan}/{exp_chan}, forcing {n_forc}/{exp_forc}, "
              f"unparsed channel={len(chan_unparsed)} forcing={len(forc_unparsed)}. STOPPING per the brief "
              f"('If your counts disagree, stop and report').")
        pc.log("  " + msg)
        pc.results_md_append(f"Completeness -- {cat} FAILED", [msg,
            f"unparsed channel filenames: {chan_unparsed[:20]}",
            f"unparsed forcing filenames: {forc_unparsed[:20]}"])
        raise SystemExit(1)
    pc.log(f"  completeness OK: {n_chan}/{exp_chan} channels, {n_forc}/{exp_forc} forcing")

    arms_here = pc.ALL_ARM_NAMES if cat in pc.FULL_ARM_CATEGORIES else pc.ALWAYS_ARM_NAMES
    n_arm_check = len(arms_here)
    check_state.setdefault("arm_counts", []).append(dict(
        category=cat, n_arms=n_arm_check, expected=23 if cat in pc.FULL_ARM_CATEGORIES else 15,
        ok=(n_arm_check == (23 if cat in pc.FULL_ARM_CATEGORIES else 15))))

    # ---- load ar6 reference once (needed for every paired diff) ----
    ar6_chan = {}
    for key in pc.CHANNEL_KEYS:
        p = chan_files.get(("ar6", key))
        assert p is not None, f"{cat}: missing ar6/{key} channel file"
        ar6_chan[key] = pc.read_channel_file(p, key=key)
    tb = ar6_chan["temperature"]["timebounds"].astype(np.float32)
    tp = ar6_chan["n2o"]["timepoints"].astype(np.float32)
    config_ids = ar6_chan["temperature"]["config_ids"]
    n_cfg = len(config_ids)

    ar6_forcing = {}   # specie_name -> array dict, only for N2O and CO2 (needed for paired Δforcing)
    for arm_f, paths in forc_files.items():
        if arm_f != "ar6":
            continue
        for p in paths:
            d = pc.read_forcing_file(p)
            if d["specie_name"] in TIER_B_FORCING_VARS.values():
                ar6_forcing[d["specie_name"]] = d

    for sp in TIER_B_FORCING_VARS.values():
        assert sp in ar6_forcing, f"{cat}: ar6 forcing channel for {sp!r} not found among {len(forc_files.get('ar6', []))} files"

    # ---- Emissions sanity gate: p5==p95 exactly (config-invariant) ----
    for key in ("n2o", "ch4", "co2_ffi", "co2_afolu", "sulfur"):
        pct = pc.config_percentiles(ar6_chan[key][key])
        dev = float(np.nanmax(np.abs(pct[..., 0] - pct[..., -1])))
        check_state.setdefault("emissions_p5_eq_p95", []).append(dict(category=cat, key=key, max_abs_dev=dev, ok=(dev == 0.0)))
        if dev != 0.0:
            pc.log(f"  WARNING: {cat}/ar6/{key} p5 != p95 (max |dev| = {dev:.3e}) -- possible axis transposition.")

    # ---- per-arm loop ----
    gidx_here = sub.global_idx.values
    sids_here = sub.scenario_id.values

    for arm in pc.ALL_ARM_NAMES:
        defined = arm in arms_here
        # (arm, key) may still be individually absent even for a "full-arm"
        # category if NO scenario in this category reached that arm's
        # anchor (rare but possible for a small category) -- handled by
        # just checking file presence per (arm, key), not by category-level
        # arm-count alone.
        for key in pc.CHANNEL_KEYS:
            p = chan_files.get((arm, key))
            if p is None:
                continue  # NaN stays -- either not this category's arm set, or genuinely no contributor
            d = pc.read_channel_file(p, key=key)
            # NOTE: no assert_same_columns here -- this file's own scenario
            # set may legitimately be a subset of ar6's (anchor arms), and
            # this is a plain percentile-and-place step, not a pairing, so
            # there is nothing to align against. Each scenario is placed by
            # its own scenario_id via sid_to_gidx below.
            pct = pc.config_percentiles(d[key])                       # (n_time, n_scen_in_file, 5)
            file_sids = [str(s) for s in d["scenario_ids"]]
            for local_i, sid in enumerate(file_sids):
                gi = sid_to_gidx.get(sid)
                if gi is None:
                    continue
                tb_acc.arrays[key][gi, pc.ARM_INDEX[arm]] = pct[:, local_i, :]
            # Tier A scalars from the same array, full config axis (not percentiled)
            _fill_tier_a_per_year(ta_acc, key, arm, d, ar6_chan[key] if key in ("temperature",) else None,
                                  sid_to_gidx, tb if key not in pc.EMISSIONS_KEYS else tp)

        # forcing_N2O / forcing_CO2 -- from _forcing_channels/, matched by specie_name
        for out_name, sp in TIER_B_FORCING_VARS.items():
            match = None
            for p in forc_files.get(arm, []):
                d = pc.read_forcing_file(p)
                if d["specie_name"] == sp:
                    match = d
                    break
            if match is None:
                continue
            # Plain percentile-and-place, not a pairing -- this arm's own
            # scenario set may be a subset of ar6's; each scenario is
            # placed by its own id below, so no cross-arm alignment needed.
            pct = pc.config_percentiles(match["forcing"])
            file_sids = [str(s) for s in match["scenario_ids"]]
            for local_i, sid in enumerate(file_sids):
                gi = sid_to_gidx.get(sid)
                if gi is None:
                    continue
                tb_acc.arrays[out_name][gi, pc.ARM_INDEX[arm]] = pct[:, local_i, :]

        # ---- paired differences (temperature, forcing_N2O, forcing_CO2, forcing_total) ----
        if arm == "ar6":
            # paired ΔT for ar6 vs itself must be exactly zero -- verification check 1
            d_self = paired_diff(ar6_chan["temperature"]["temperature"], ar6_chan["temperature"]["temperature"])
            check_state.setdefault("ar6_self_paired_zero", []).append(dict(
                category=cat, max_abs=float(np.nanmax(np.abs(d_self))), ok=bool(np.nanmax(np.abs(d_self)) == 0.0)))
        _fill_paired(tb_acc, ta_acc, "paired_dT", "temperature", arm, chan_files, ar6_chan["temperature"],
                    sid_to_gidx, tb, is_channel=True, key="temperature")
        _fill_paired(tb_acc, ta_acc, "paired_dforcing_total", "forcing_total", arm, chan_files, ar6_chan["forcing_total"],
                    sid_to_gidx, tb, is_channel=True, key="forcing_total")
        for out_name, sp in (("paired_dforcing_N2O", "N2O"), ("paired_dforcing_CO2", "CO2")):
            _fill_paired_forcing(tb_acc, ta_acc, out_name, sp, arm, forc_files, ar6_forcing[sp], sid_to_gidx, tb)

    # ---- Tier C: all forcing channels (median only) ----
    _process_tier_c(cat, arms_here, forc_files, ar6_forcing.get("N2O"), sid_to_gidx, tb, tc_acc, check_state)

    pc.log(f"  {cat} done.")


def paired_diff(a, b):
    return pc.paired_diff(a, b)


def _fill_tier_a_per_year(ta_acc, key, arm, d, _unused, sid_to_gidx, time_axis):
    var = {"temperature": "temperature", "forcing_total": "forcing_total",
          "concentration_co2": "concentration_co2", "concentration_n2o": "concentration_n2o"}.get(key)
    if var is None:
        return
    arr = d[key]  # (n_time, n_scen_in_file, n_cfg)
    file_sids = [str(s) for s in d["scenario_ids"]]
    year_idx = [int(np.argmin(np.abs(time_axis - y))) for y in pc.EVAL_YEARS_A]
    for local_i, sid in enumerate(file_sids):
        gi = sid_to_gidx.get(sid)
        if gi is None:
            continue
        ta_acc.arrays[var][gi, pc.ARM_INDEX[arm], :, :] = arr[year_idx, local_i, :]


def _fill_paired(tb_acc, ta_acc, out_name, chan_key, arm, chan_files, ar6_d, sid_to_gidx, tb, is_channel, key):
    if arm == "ar6":
        d = ar6_d
        diff = pc.paired_diff(d[key], ar6_d[key])   # exactly zero -- the verification check elsewhere confirms this
        file_sids = [str(s) for s in d["scenario_ids"]]
    else:
        p = chan_files.get((arm, key))
        if p is None:
            return
        d = pc.read_channel_file(p, key=key)
        # ALIGNED by scenario_id, not positional -- this arm's file may be
        # a strict subset of ar6's scenarios (anchor arms). See
        # postrun_common.paired_diff_aligned's docstring for why raw
        # elementwise subtraction here would silently pair mismatched
        # scenarios once the counts differ.
        diff, file_sids = pc.paired_diff_aligned(d, ar6_d, key, key, f"{arm}/{key}", f"ar6/{key}")
    pct = pc.config_percentiles(diff.astype(np.float32))
    year_idx = [int(np.argmin(np.abs(tb - y))) for y in pc.EVAL_YEARS_A]
    for local_i, sid in enumerate(file_sids):
        gi = sid_to_gidx.get(sid)
        if gi is None:
            continue
        tb_acc.arrays[out_name][gi, pc.ARM_INDEX[arm]] = pct[:, local_i, :]
        ta_acc.arrays[out_name][gi, pc.ARM_INDEX[arm], :, :] = diff[year_idx, local_i, :].astype(np.float32)


def _fill_paired_forcing(tb_acc, ta_acc, out_name, sp, arm, forc_files, ar6_d, sid_to_gidx, tb):
    if arm == "ar6":
        match = ar6_d
    else:
        match = None
        for p in forc_files.get(arm, []):
            d = pc.read_forcing_file(p)
            if d["specie_name"] == sp:
                match = d
                break
        if match is None:
            return
    diff, file_sids = pc.paired_diff_aligned(match, ar6_d, "forcing", "forcing",
                                             f"{arm}/forcing/{sp}", f"ar6/forcing/{sp}")
    pct = pc.config_percentiles(diff.astype(np.float32))
    year_idx = [int(np.argmin(np.abs(tb - y))) for y in pc.EVAL_YEARS_A]
    for local_i, sid in enumerate(file_sids):
        gi = sid_to_gidx.get(sid)
        if gi is None:
            continue
        tb_acc.arrays[out_name][gi, pc.ARM_INDEX[arm]] = pct[:, local_i, :]
        ta_acc.arrays[out_name][gi, pc.ARM_INDEX[arm], :, :] = diff[year_idx, local_i, :].astype(np.float32)


def _process_tier_c(cat, arms_here, forc_files, ar6_n2o_forcing, sid_to_gidx, tb, tc_acc, check_state):
    import warnings
    # Determine species list + all-NaN status from the ar6 arm's files (ar6
    # is present in every category and has every one of the 61 species).
    ar6_species = {}
    for p in forc_files.get("ar6", []):
        d = pc.read_forcing_file(p)
        ar6_species[d["specie_name"]] = d
    species_sorted = sorted(ar6_species.keys())
    tc_acc.ensure_species(species_sorted)

    for sp in species_sorted:
        d = ar6_species[sp]
        all_nan = bool(np.all(np.isnan(d["forcing"])))
        prev = tc_acc.species_all_nan.get(sp)
        tc_acc.species_all_nan[sp] = all_nan if prev is None else (prev and all_nan)

    for arm in arms_here:
        by_sp = {}
        for p in forc_files.get(arm, []):
            d = pc.read_forcing_file(p)
            by_sp[d["specie_name"]] = d
        for sp_i, sp in enumerate(species_sorted):
            d = by_sp.get(sp)
            if d is None:
                continue
            file_sids = [str(s) for s in d["scenario_ids"]]
            # All-NaN species are expected (that's how they're detected
            # above) -- suppress numpy's "All-NaN slice" RuntimeWarning for
            # those rather than letting it flood the log across 41 species
            # x 8 categories x up to 23 arms.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med = np.nanmedian(d["forcing"].astype(np.float64), axis=2).astype(np.float32)  # (n_time, n_scen)
            for local_i, sid in enumerate(file_sids):
                gi = sid_to_gidx.get(sid)
                if gi is None:
                    continue
                tc_acc.median_arr[gi, pc.ARM_INDEX[arm], :, sp_i] = med[:, local_i]
            if arm != "ar6" and sp in ar6_species:
                ar6_d = ar6_species[sp]
                # ALIGNED by scenario_id -- same reasoning as _fill_paired:
                # an anchor arm's forcing file may carry fewer scenarios
                # than ar6's.
                diff, diff_sids = pc.paired_diff_aligned(d, ar6_d, "forcing", "forcing",
                                                         f"{arm}/forcing/{sp}", f"ar6/forcing/{sp}")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    dmed = np.nanmedian(diff, axis=2).astype(np.float32)
                for local_i, sid in enumerate(diff_sids):
                    gi = sid_to_gidx.get(sid)
                    if gi is None:
                        continue
                    tc_acc.paired_arr[gi, pc.ARM_INDEX[arm], :, sp_i] = dmed[:, local_i]


# ============================================================
# Verification checks 4, 5, 6 (2 is emissions p5==p95, done per-category
# above; 1 is ar6-self-paired, done per-category above; 3 and 7 are
# spot-check / Tier-E-only, handled at the end / in Tier E respectively).
# ============================================================
def _check_anchor_nan(scenario_index, meta, tb_acc):
    """Check 5: anchor-dependent arms are NaN (not zero, not ar6-identical)
    for scenarios lacking that anchor. Spot-checked on temperature, one
    arm per anchor family, across every scenario known not to have it."""
    rows = []
    for arm, anchor_col in (("zeroN2O_nzco2", "reached_nzco2"), ("zeroN2O_nzghg", "reached_nzghg")):
        if arm not in pc.ARM_INDEX:
            continue
        ai = pc.ARM_INDEX[arm]
        lacking = meta[~meta[anchor_col]]
        gi = scenario_index.set_index("scenario_id").loc[lacking.scenario_id.values, "global_idx"].values
        if len(gi) == 0:
            continue
        vals = tb_acc.arrays["temperature"][gi, ai]
        is_nan = np.all(np.isnan(vals))
        ar6_vals = tb_acc.arrays["temperature"][gi, pc.ARM_INDEX["ar6"]]
        # not-ar6-identical is only meaningful where ar6 itself isn't also NaN
        rows.append(dict(arm=arm, n_scenarios_lacking_anchor=len(gi),
                         all_nan=bool(is_nan), ok=bool(is_nan)))
    return rows


def _check_forcing_sum(cat, tb_acc, tc_acc, scenario_index):
    """Check 6: sum of (non-NaN) forcing channels ~= forcing_total, float32
    tolerance. Spot-checked on ar6, this category, median trace."""
    sub = scenario_index[scenario_index.category == cat]
    gi = sub.global_idx.values
    ai = pc.ARM_INDEX["ar6"]
    total = tb_acc.arrays["forcing_total"][gi, ai, :, 2]  # p50 slice
    channel_sum = np.nansum(tc_acc.median_arr[gi, ai, :, :], axis=-1)
    # only compare where total isn't NaN
    m = ~np.isnan(total)
    if not np.any(m):
        return dict(category=cat, max_abs_dev=None, ok=None)
    dev = float(np.nanmax(np.abs(total[m] - channel_sum[m])))
    return dict(category=cat, max_abs_dev=dev, ok=bool(dev < 0.05))  # 0.05 W/m2: float32 + per-channel median-of-nonlinear-sum tolerance


# ============================================================
# main
# ============================================================
def main_percat(category):
    """URGENT MEMORY FIX (2026-09-22): one array task, one category, one
    output directory. The three accumulators used to be sized to the FULL
    1174-scenario pool regardless of which category was running (a
    constant ~17.18 GB baseline from before category 1 even started --
    see the prior report) -- that's what made the sequential run's peak
    memory pool-wide rather than category-wide, and C3 (the largest
    category) is where it crossed 64 GB.

    Fix: size every accumulator to THIS category's own scenario count,
    not the pool, and write to postrun/_percat/{category}/ instead of the
    shared postrun/ tree -- no shared writes between array tasks. This
    reuses process_category() and every helper it calls COMPLETELY
    UNCHANGED: they only ever treat the scenario_index DataFrame's
    'global_idx' column as an opaque row-position key into the
    accumulator arrays, never assuming it spans 0..1173 -- so handing them
    a LOCAL index (0..n_cat-1, built by re-numbering just this category's
    rows) makes every array-write land correctly in a category-sized
    array with zero changes to that code. Redirecting pc.OUT_DIR (and
    pc.RESULTS_MD) before constructing the accumulators works the same
    way -- every accumulator class and atomic_savez/results_md_append
    read pc.OUT_DIR/pc.RESULTS_MD dynamically at call time, not at import
    time, so reassigning the module attribute here is enough; none of
    that code needed touching either.

    Does NOT call checkpoint_done/checkpoint_mark at all -- per the brief,
    this always (re)computes the category fully, never skips based on a
    pre-existing checkpoint from the old sequential design (or from a
    prior attempt at this same category).

    Does NOT run the pool-wide verification checks (anchor-NaN, forcing-
    sum) -- those need the FULL merged pool to mean anything and now live
    in postrun_merge_percat.py, run once, after all 8 categories exist.
    """
    pc.log(f"postrun_tier_abc.py --category {category} starting (per-category mode)")
    pc.log(f"WAE_PROJECT_DIR={pc.WAE_PROJECT_DIR}")
    assert category in pc.CATEGORIES, f"unknown category {category!r}"

    # Pool-wide index/metadata: load AS-IS, never rebuilt here (per the
    # brief -- these are still valid from the earlier successful run).
    idx_path = os.path.join(pc.OUT_DIR, "scenario_index.npz")
    assert pc.npz_is_valid(idx_path, required_keys=["category", "scenario_id", "model", "scenario", "global_idx"]), (
        f"{idx_path} missing or invalid -- per-category mode expects the pool-wide "
        f"scenario_index.npz to already exist (it is NOT rebuilt here)."
    )
    with np.load(idx_path, allow_pickle=False) as d:
        scenario_index_full = pd.DataFrame({k: d[k] for k in d.files})
    meta_path = os.path.join(pc.OUT_DIR, "scenario_metadata.csv")
    assert os.path.exists(meta_path), f"{meta_path} missing -- expected to already exist (not rebuilt here)."
    meta = pd.read_csv(meta_path)  # loaded for parity with the old path; not used further in per-category mode

    # Time axes + config axis: probe THIS category's own ar6 files (same
    # grid everywhere in the sweep, but no reason to depend on a different
    # category's files being present).
    probe_path = os.path.join(pc.CHANNELS_DIR, f"{pc.FILE_PREFIX_TMPL.format(cat=category)}ar6_temperature_raw.npz")
    probe = pc.read_channel_file(probe_path, key="temperature")
    timebounds = probe["timebounds"].astype(np.float32)
    tp_probe_path = os.path.join(pc.CHANNELS_DIR, f"{pc.FILE_PREFIX_TMPL.format(cat=category)}ar6_n2o_raw.npz")
    timepoints = pc.read_channel_file(tp_probe_path, key="n2o")["timepoints"].astype(np.float32)
    n_cfg = len(probe["config_ids"])

    # LOCAL scenario index: this category's own rows, sorted by their REAL
    # global_idx (for a deterministic order the merge step can reproduce
    # exactly), then renumbered 0..n_cat-1. postrun_merge_percat.py
    # rebuilds this exact same sort+renumber to know where each row goes
    # back in the full pool.
    sub = (scenario_index_full[scenario_index_full.category == category]
          .sort_values("global_idx").reset_index(drop=True))
    n_cat = len(sub)
    local_index = sub.assign(global_idx=np.arange(n_cat))
    pc.log(f"{category}: {n_cat} scenarios (of {len(scenario_index_full)} pool-wide), local indices 0..{n_cat - 1}")

    # Redirect every output path at this task's OWN directory. No other
    # array task ever reads or writes here.
    percat_dir = os.path.join(pc.OUT_DIR, "_percat", category)
    os.makedirs(percat_dir, exist_ok=True)
    pc.OUT_DIR = percat_dir
    pc.RESULTS_MD = os.path.join(percat_dir, f"RESULTS_{category}.md")

    tb_acc = TierBAccumulator(n_cat, timebounds, timepoints)
    ta_acc = TierAAccumulator(n_cat, n_cfg)
    tc_acc = TierCAccumulator(n_cat, timebounds)

    check_state = {}
    process_category(category, local_index, tb_acc, ta_acc, tc_acc, check_state)
    tb_acc.save_all()
    ta_acc.save_all()
    tc_acc.save_all()

    all_nan_species = sorted(sp for sp, v in tc_acc.species_all_nan.items() if v)
    kept_species = sorted(sp for sp, v in tc_acc.species_all_nan.items() if not v)
    lines = ["| check | result |", "|---|---|"]
    comp_ok = all(r["ok"] for r in check_state.get("completeness", []))
    lines.append(f"| Completeness (file counts) | {'PASS' if comp_ok else 'FAIL'} |")
    self0 = check_state.get("ar6_self_paired_zero", [])
    self0_ok = all(r["ok"] for r in self0)
    lines.append(f"| paired ΔT(ar6, ar6) == 0 | {'PASS' if self0_ok else 'FAIL'} "
                f"(max abs: {max((r['max_abs'] for r in self0), default=float('nan')):.3g}) |")
    em = check_state.get("emissions_p5_eq_p95", [])
    em_ok = all(r["ok"] for r in em)
    lines.append(f"| emissions p5==p95 | {'PASS' if em_ok else 'FAIL'} "
                f"(worst |dev|: {max((r['max_abs_dev'] for r in em), default=float('nan')):.3g}) |")
    arm_ok = all(r["ok"] for r in check_state.get("arm_counts", []))
    lines.append(f"| arm count (23 for C1-C5, 15 for C6-C8) | {'PASS' if arm_ok else 'FAIL'} |")
    lines.append(f"all-NaN forcing species seen in {category}: {len(all_nan_species)} "
                f"({', '.join(all_nan_species) if all_nan_species else 'none'})")
    lines.append(f"real (non-NaN) forcing species seen in {category}: {len(kept_species)}")
    lines.append("")
    lines.append("Pool-wide checks (anchor-NaN, forcing-sum, arm-count-vs-pool) run once in "
                 "postrun_merge_percat.py after every category exists -- not meaningful per-category.")
    pc.results_md_append(f"Tier A/B/C -- {category}", lines)

    pc.log(f"{category} complete. Wrote {percat_dir}/tierA, tierB, tierC, "
          f"and {pc.RESULTS_MD}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="*", default=pc.CATEGORIES,
                    help="OLD sequential mode -- pool-wide accumulators, one process, resumable "
                         "via checkpoints. Superseded by --category for the array-job path; kept "
                         "unmodified for anyone still using it directly.")
    ap.add_argument("--category", default=None,
                    help="NEW per-category mode for the array job (run_postrun_tiers_abc.sbatch): "
                         "processes exactly this one category, accumulators sized to its own "
                         "scenario count only, writes to postrun/_percat/{category}/. Never "
                         "touches postrun/tierA|tierB|tierC/ directly -- see "
                         "postrun_merge_percat.py.")
    args = ap.parse_args()

    if args.category is not None:
        main_percat(args.category)
        return

    pc.log("postrun_tier_abc.py starting")
    pc.log(f"WAE_PROJECT_DIR={pc.WAE_PROJECT_DIR}")

    scenario_index = get_scenario_index()
    meta = get_scenario_metadata(scenario_index)
    n_scenarios = len(scenario_index)

    # canonical time axes + config axis: from C1's ar6/temperature file (or
    # the first requested category if C1 isn't in this run).
    probe_cat = args.categories[0]
    probe_path = os.path.join(pc.CHANNELS_DIR, f"{pc.FILE_PREFIX_TMPL.format(cat=probe_cat)}ar6_temperature_raw.npz")
    probe = pc.read_channel_file(probe_path, key="temperature")
    timebounds = probe["timebounds"].astype(np.float32)
    timepoints_probe_path = os.path.join(pc.CHANNELS_DIR, f"{pc.FILE_PREFIX_TMPL.format(cat=probe_cat)}ar6_n2o_raw.npz")
    timepoints = pc.read_channel_file(timepoints_probe_path, key="n2o")["timepoints"].astype(np.float32)
    n_cfg = len(probe["config_ids"])
    pc.log(f"time axes: {len(timebounds)} timebounds, {len(timepoints)} timepoints; {n_cfg} configs")

    # Single small self-describing index file -- scenario_ids, arm_names,
    # both time grids, config_ids (kept as strings, never coerced to int),
    # percentile_labels. postrun_load.py reads this to interpret every
    # other array in postrun/ without guessing shapes.
    pc.atomic_savez(
        os.path.join(pc.OUT_DIR, "index.npz"),
        scenario_ids=scenario_index.scenario_id.values,
        arm_names=np.asarray(pc.ALL_ARM_NAMES),
        timebounds=timebounds, timepoints=timepoints,
        config_ids=probe["config_ids"],
        percentile_labels=np.asarray(pc.PERCENTILE_LABELS),
        eval_years_a=np.asarray(pc.EVAL_YEARS_A),
    )

    tb_acc = TierBAccumulator(n_scenarios, timebounds, timepoints)
    ta_acc = TierAAccumulator(n_scenarios, n_cfg)
    tc_acc = TierCAccumulator(n_scenarios, timebounds)

    check_state = {}
    for cat in args.categories:
        if pc.checkpoint_done("tierABC", cat):
            pc.log(f"{cat}: SKIPPED (checkpoint present, validated)")
            continue
        process_category(cat, scenario_index, tb_acc, ta_acc, tc_acc, check_state)
        tb_acc.save_all()
        ta_acc.save_all()
        tc_acc.save_all()
        pc.checkpoint_mark("tierABC", cat)
        pc.results_md_append(f"Category {cat} complete", [
            f"Tier A/B/C written and checkpointed for {cat}.",
        ])

    # ---- final verification checks that need the full accumulator ----
    anchor_rows = _check_anchor_nan(scenario_index, meta, tb_acc)
    forcing_sum_rows = [_check_forcing_sum(cat, tb_acc, tc_acc, scenario_index) for cat in args.categories]

    all_nan_species = sorted(sp for sp, v in tc_acc.species_all_nan.items() if v)
    kept_species = sorted(sp for sp, v in tc_acc.species_all_nan.items() if not v)

    lines = ["| check | result |", "|---|---|"]
    comp_ok = all(r["ok"] for r in check_state.get("completeness", []))
    lines.append(f"| Completeness (file counts) | {'PASS' if comp_ok else 'FAIL'} -- see per-category detail above |")
    self0 = check_state.get("ar6_self_paired_zero", [])
    self0_ok = all(r["ok"] for r in self0)
    lines.append(f"| 1. paired ΔT(ar6, ar6) == 0 everywhere | {'PASS' if self0_ok else 'FAIL'} "
                f"(max abs over categories: {max((r['max_abs'] for r in self0), default=float('nan')):.3g}) |")
    em = check_state.get("emissions_p5_eq_p95", [])
    em_ok = all(r["ok"] for r in em)
    lines.append(f"| 2. emissions p5==p95 (5 species) | {'PASS' if em_ok else 'FAIL'} "
                f"(worst |dev|: {max((r['max_abs_dev'] for r in em), default=float('nan')):.3g}) |")
    lines.append("| 3. Tier B p50 spot-check vs raw median | see postrun_tier_abc_spotcheck output (run separately per instructions) |")
    arm_ok = all(r["ok"] for r in check_state.get("arm_counts", []))
    lines.append(f"| 4. arm counts per category (23/15) | {'PASS' if arm_ok else 'FAIL'} |")
    anchor_ok = all(r["ok"] for r in anchor_rows)
    lines.append(f"| 5. anchor-dependent arms NaN for non-reaching scenarios | {'PASS' if anchor_ok else 'FAIL'} -- {anchor_rows} |")
    fsum_ok = all(r["ok"] for r in forcing_sum_rows if r["ok"] is not None)
    lines.append(f"| 6. forcing channels sum to forcing_total | {'PASS' if fsum_ok else 'FAIL'} -- {forcing_sum_rows} |")
    lines.append("| 7. exchange rate @100% == removal_burden | Tier E only -- see postrun_tier_e.py's RESULTS.md section |")
    lines.append("")
    lines.append(f"All-NaN forcing species ({len(all_nan_species)}): {', '.join(all_nan_species)}")
    lines.append(f"Kept forcing species ({len(kept_species)}): {', '.join(kept_species)}")

    pc.results_md_append("Tier A/B/C verification checks", lines)
    pc.log("Tier A/B/C complete.")


if __name__ == "__main__":
    main()
