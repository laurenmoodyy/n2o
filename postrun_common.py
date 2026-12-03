"""
postrun_common.py -- shared loading, validation, and atomic-write utilities
for the postrun/ intermediate-file build (Tiers A/B/C/E). CLUSTER-ONLY:
raw_output/ lives under WAE_PROJECT_DIR on the cluster and is never
available locally -- this module is written to run there; nothing in it
assumes local access, and it is never imported by anything that runs
off-cluster.

Read-only against raw_output/ and against every existing project script it
imports (n2o_arms.py, harmonised_lookup.py, ar6_interpolation.py,
select_n2o_percentile_pathways.py). New logic only; nothing here edits any
of those.
"""
import os
import glob
import tempfile
import datetime as _dt

import numpy as np
import pandas as pd

import n2o_arms
import harmonised_lookup as hlk
import ar6_interpolation as ari
import select_n2o_percentile_pathways as snp   # canonical artifact-exclusion loader

# ============================================================
# PATHS
# ============================================================
WAE_PROJECT_DIR = os.environ.get('WAE_PROJECT_DIR', os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(WAE_PROJECT_DIR, "raw_output")
CHANNELS_DIR = os.path.join(RAW_DIR, "_channels")
FORCING_DIR = os.path.join(RAW_DIR, "_forcing_channels")
OUT_DIR = os.path.join(WAE_PROJECT_DIR, "postrun")
RESULTS_MD = os.path.join(OUT_DIR, "RESULTS.md")
MANIFEST_MD = os.path.join(OUT_DIR, "MANIFEST.md")
CHECKPOINT_DIR = os.path.join(OUT_DIR, "_checkpoints")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ============================================================
# CATEGORIES / ARMS / KEYS -- from the sweep's own naming, reused not
# re-derived (n2o_arms.ALL_ARM_NAMES is the single source of truth for the
# 23-arm order, exactly as N2O_big_cluster_run.py / n2o_arms.py define it).
# ============================================================
CATEGORIES = [f"C{i}" for i in range(1, 9)]
FULL_ARM_CATEGORIES = {"C1", "C2", "C3", "C4", "C5"}     # 23 arms
REDUCED_ARM_CATEGORIES = {"C6", "C7", "C8"}               # 15 arms -- neither anchor ever reached

ALL_ARM_NAMES = list(n2o_arms.ALL_ARM_NAMES)
assert len(ALL_ARM_NAMES) == 23, f"expected 23 arms from n2o_arms.py, got {len(ALL_ARM_NAMES)}"
N_ARMS = len(ALL_ARM_NAMES)
ARM_INDEX = {a: i for i, a in enumerate(ALL_ARM_NAMES)}

# The 8 anchor-dependent arm names (1-indexed positions in n2o_arms.ANCHOR_ARMS),
# split by which anchor they depend on -- needed for the C6-C8 completeness
# check (135 = 15 always-defined x 9 keys) and for Tier A/B's NaN handling.
_arm_list = n2o_arms.arm_list()  # [(idx, name, family), ...]
ANCHOR_ARM_NAMES = {name for idx, name, _fam in _arm_list if idx in n2o_arms.ANCHOR_ARMS}
ALWAYS_ARM_NAMES = [a for a in ALL_ARM_NAMES if a not in ANCHOR_ARM_NAMES]
NZCO2_ARM_NAMES = {name for idx, name, fam in _arm_list
                   if idx in n2o_arms.ANCHOR_ARMS and ("nzco2" in name)}
NZGHG_ARM_NAMES = {name for idx, name, fam in _arm_list
                   if idx in n2o_arms.ANCHOR_ARMS and ("nzghg" in name)}
assert len(ALWAYS_ARM_NAMES) == 15 and len(ANCHOR_ARM_NAMES) == 8
assert NZCO2_ARM_NAMES | NZGHG_ARM_NAMES == ANCHOR_ARM_NAMES
assert len(NZCO2_ARM_NAMES) == 4 and len(NZGHG_ARM_NAMES) == 4

GRID_ARM_NAMES = [a for a in ALL_ARM_NAMES if a.startswith("grid_")]          # 11: 5 x _2026, 3 nzco2, 3 nzghg
PCT_ARM_NAMES = [a for a in ALL_ARM_NAMES if a.startswith("pct")]             # 7
ZERO_ARM_NAMES = [a for a in ALL_ARM_NAMES if a.startswith("zeroN2O")]        # 3

# GRID_XS: fractional abatement per grid suffix, from n2o_arms.py's own
# table (own N2O x X where X=0.75/0.50/0.25/1.25/1.50) -- reused, not
# re-derived, so "abatement fraction" always means what n2o_arms.py means.
# Expressed here as "% abated relative to ar6" (25/50/75/-25/-50), matching
# the arm-name suffix convention directly.
GRID_ABATEMENT_PCT = {"25": 25.0, "50": 50.0, "75": 75.0, "minus25": -25.0, "minus50": -50.0}

CHANNEL_KEYS = ["ch4", "co2_afolu", "co2_ffi", "concentration_co2", "concentration_n2o",
                "forcing_total", "n2o", "sulfur", "temperature"]
assert len(CHANNEL_KEYS) == 9
EMISSIONS_KEYS = {"n2o", "ch4", "co2_ffi", "co2_afolu", "sulfur"}   # timepoints (550) grid
TIMEBOUNDS_KEYS = set(CHANNEL_KEYS) - EMISSIONS_KEYS                 # timebounds (551) grid
assert len(EMISSIONS_KEYS) == 5 and len(TIMEBOUNDS_KEYS) == 4

FILE_PREFIX_TMPL = "n2opct_harm_calibrated_{cat}_freeze_"

# Expected file counts, TRAP 1 SAFE: always built from the literal
# f"n2opct_harm_calibrated_{cat}_freeze_" prefix -- never a bare `cat`
# substring search (which is what makes "C6" match "C6F14").
EXPECTED_CHANNELS_COUNT = {cat: (207 if cat in FULL_ARM_CATEGORIES else 135) for cat in CATEGORIES}
EXPECTED_FORCING_COUNT = {cat: (1403 if cat in FULL_ARM_CATEGORIES else 915) for cat in CATEGORIES}

EVAL_YEARS_A = [2050, 2075, 2100, 2150, 2200, 2250, 2300]
PERCENTILE_LEVELS = [5, 16, 50, 84, 95]
PERCENTILE_LABELS = ["p5", "p16", "p50", "p84", "p95"]

# Canonical grid lengths (1750-2300 annual): 551 timebounds (year-end
# points), 550 timepoints (mid-year, offset by half a year). Used to
# cross-check a file's OWN time-axis array length against what its
# declared grid name should mean -- not just trusted.
TIMEBOUNDS_LEN = 551
TIMEPOINTS_LEN = 550


# ============================================================
# LOGGING
# ============================================================
def log(msg):
    print(f"[{_dt.datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)


# ============================================================
# ATOMIC WRITE + VALIDATED RESUME
# (Same pattern already proven this project: mkstemp in the SAME
# directory, suffix MUST end in exactly '.npz' -- np.savez_compressed
# silently appends '.npz' to any path that doesn't already end with it,
# which would otherwise write the real data to a second, orphaned path
# while os.replace() moves an empty file into place. Caught by testing
# this exact pattern end-to-end, not by inspection.)
# ============================================================
def npz_is_valid(path, required_keys=None):
    """True iff `path` exists, opens as a real .npz, and (if given)
    contains every name in `required_keys`. Any exception -> treat as
    ABSENT, never as done. This is the resume check; os.path.exists()
    alone is never used for "is this finished" anywhere in this pipeline
    -- a truncated file from a killed job must trigger a recompute, not a
    silent skip (this has already cost 12.5 hours once in this project)."""
    if not os.path.exists(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            if required_keys is not None:
                missing = [k for k in required_keys if k not in d.files]
                if missing:
                    return False
            else:
                _ = d.files  # force real central-directory decompression
        return True
    except Exception as e:
        log(f"  VALIDATION: {path} failed to open/read ({e!r}) -- treating as ABSENT, will (re)compute.")
        return False


def _despickle_strings(arr):
    """object-dtype numpy arrays (e.g. from pandas Series.values on a
    string column) serialize fine via np.savez_compressed (it pickles
    them), but every reader in this whole pipeline -- including this
    project's own established convention -- uses allow_pickle=False, which
    then fails to read them back. Caught by the spot-check script's own
    local test crashing on a SECOND (resumed) call to get_scenario_index(),
    which is exactly the resumability path this project cares most about
    getting right. Cast any object-dtype array of str to a proper
    fixed-width unicode array here, once, so every atomic_savez call site
    is protected without having to remember this everywhere it writes a
    string column."""
    a = np.asarray(arr)
    if a.dtype == object:
        return np.asarray([str(x) for x in a.tolist()])
    return a


def atomic_savez(path, **kwargs):
    """np.savez_compressed(path, **kwargs) via temp file + os.replace() --
    an interrupted write leaves the orphaned .tmp behind (harmless, never
    matched by any *_raw.npz-style glob and never treated as valid by
    npz_is_valid), never a truncated file at `path` itself. Every array is
    passed through _despickle_strings first (see its docstring) -- object-
    dtype string arrays would otherwise round-trip through
    np.savez_compressed/np.load(allow_pickle=True) but break every
    allow_pickle=False reader in this project, including on a RESUMED run
    reading back its own previous output."""
    _dir = os.path.dirname(path) or "."
    os.makedirs(_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=_dir, prefix=".tmp_", suffix=".partial.npz")
    os.close(fd)
    kwargs = {k: _despickle_strings(v) for k, v in kwargs.items()}
    try:
        np.savez_compressed(tmp, **kwargs)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def checkpoint_path(stage, *parts):
    return os.path.join(CHECKPOINT_DIR, f"{stage}__{'_'.join(str(p) for p in parts)}.done")


def checkpoint_done(stage, *parts):
    return npz_is_valid(checkpoint_path(stage, *parts))


def checkpoint_mark(stage, *parts, **meta):
    atomic_savez(checkpoint_path(stage, *parts),
                 done=np.array([True]),
                 ts=np.array([_dt.datetime.now().isoformat()]),
                 **{k: np.asarray(v) for k, v in meta.items()})


# ============================================================
# FILENAME PARSING -- TRAP 2 SAFE: longest-match against the KNOWN arm and
# key lists, never a positional underscore split. Arm names are tried
# longest-first; none of the 23 is a proper prefix of another once the
# match requires either an exact match or a trailing '_' boundary, so this
# is unambiguous -- but the longest-first ordering is kept regardless,
# exactly per the brief ("longest match wins"), not because it was proven
# unnecessary.
# ============================================================
_ARMS_LONGEST_FIRST = sorted(ALL_ARM_NAMES, key=len, reverse=True)
_KEYS_LONGEST_FIRST = sorted(CHANNEL_KEYS, key=len, reverse=True)


def parse_channel_filename(fname, cat):
    """'{prefix}{arm}_{key}_raw.npz' -> (arm, key), or None if it doesn't
    parse against the known lists at all (caller should treat that as a
    hard failure, not a skip)."""
    prefix = FILE_PREFIX_TMPL.format(cat=cat)
    if not (fname.startswith(prefix) and fname.endswith("_raw.npz")):
        return None
    rest = fname[len(prefix):-len("_raw.npz")]
    for arm in _ARMS_LONGEST_FIRST:
        if rest == arm:
            return None  # no key portion -- malformed, not a valid channel file
        if rest.startswith(arm + "_"):
            key_part = rest[len(arm) + 1:]
            for key in _KEYS_LONGEST_FIRST:
                if key_part == key:
                    return arm, key
            return None  # arm matched but trailing text isn't a known key
    return None


def parse_forcing_filename_arm(fname, cat):
    """'{prefix}{arm}_forcing_{species-with-spaces-as-underscores}_raw.npz'
    -> arm name. The species portion is NEVER parsed here -- read
    specie_name from inside the file (see load_forcing_file); this
    function only recovers which arm the file belongs to, which is enough
    to route it, and sidesteps Trap 2 entirely for this directory."""
    prefix = FILE_PREFIX_TMPL.format(cat=cat)
    if not (fname.startswith(prefix) and fname.endswith("_raw.npz")):
        return None
    rest = fname[len(prefix):-len("_raw.npz")]
    for arm in _ARMS_LONGEST_FIRST:
        if rest.startswith(arm + "_forcing_"):
            return arm
    return None


def list_channel_files(cat):
    """(arm, key) -> filename, for every parseable file in _channels/ for
    this category. Built from glob(f"{prefix}*_raw.npz") -- the literal
    f"n2opct_harm_calibrated_{cat}_freeze_" prefix is baked into the glob
    itself, so this can never pick up a different category's or a
    forcing-species false match (Trap 1 is about grep-ing a bare category
    string; a glob anchored on the full prefix has no such substring-match
    surface at all)."""
    prefix = FILE_PREFIX_TMPL.format(cat=cat)
    paths = sorted(glob.glob(os.path.join(CHANNELS_DIR, f"{prefix}*_raw.npz")))
    out = {}
    unparsed = []
    for p in paths:
        fname = os.path.basename(p)
        parsed = parse_channel_filename(fname, cat)
        if parsed is None:
            unparsed.append(fname)
            continue
        out[parsed] = p
    return out, unparsed


def list_forcing_files(cat):
    """arm -> [filenames], for every parseable file in _forcing_channels/
    for this category. Same trap-1-safe prefix-anchored glob."""
    prefix = FILE_PREFIX_TMPL.format(cat=cat)
    paths = sorted(glob.glob(os.path.join(FORCING_DIR, f"{prefix}*_raw.npz")))
    out = {}
    unparsed = []
    for p in paths:
        fname = os.path.basename(p)
        arm = parse_forcing_filename_arm(fname, cat)
        if arm is None:
            unparsed.append(fname)
            continue
        out.setdefault(arm, []).append(p)
    return out, unparsed


# ============================================================
# FILE READERS -- axis_order asserted on EVERY read, per the brief ("it is
# stored precisely so it can be checked" -- never trusted).
#
# BUG FOUND running the real jobs (2026-09-xx): the original check asserted
# axis_order == ('timebounds','scenario','config') UNCONDITIONALLY, which
# is wrong for emissions files -- they legitimately carry
# ('timepoints','scenario','config'), and both jobs correctly failed that
# assertion on the first emissions file they touched. The assertion was
# right to fail loudly; it was just checking the wrong thing (a single
# fixed layout, assumed from a temperature file, rather than "does this
# file's own declared grid match what THIS key/channel is supposed to
# use"). Rebuilt below to check the latter -- strictly, not just loosened.
# ============================================================
def _assert_axis_order(d, path, expected_grid):
    """STRICT axis_order validation. Not "is the layout what I assumed"
    (the old, too-narrow version) but "does this file's own declared grid
    agree with what this key/channel is supposed to use" -- which is the
    thing actually worth checking, and would catch a genuinely
    mislabelled file rather than just an unexpected-but-valid one.

    expected_grid: 'timebounds' or 'timepoints' -- REQUIRED, not inferred,
    so every caller has to say what it expects for the specific key/
    channel it's reading (EMISSIONS_KEYS -> 'timepoints', every other
    channel key AND every forcing file -> 'timebounds'; forcing files
    have no timepoints array at all, so 'timebounds' is the only valid
    answer for them, never inferred as an exception).

    Checks, in order:
      1. axis_order has exactly 3 entries, and [1:] == ('scenario','config')
         -- always, regardless of grid.
      2. axis_order[0] is one of the two valid grid names at all.
      3. axis_order[0] equals expected_grid exactly -- a mismatch here
         means a mislabelled file, not a tolerable variant.
      4. every time-axis array actually present in the file (channel files
         carry both timebounds and timepoints; forcing files carry only
         timebounds) has the canonical length for ITS OWN name -- catches
         e.g. a file that declares 'timepoints' but whose own timepoints
         array actually has 551 entries.
    """
    ao = [str(x) for x in d["axis_order"]]
    assert len(ao) == 3, f"{path}: axis_order has {len(ao)} entries, expected 3: {ao}"
    assert tuple(ao[1:]) == ("scenario", "config"), (
        f"{path}: axis_order[1:] = {ao[1:]}, expected ('scenario', 'config')")
    assert ao[0] in ("timebounds", "timepoints"), (
        f"{path}: axis_order[0] = {ao[0]!r}, expected 'timebounds' or 'timepoints'")
    assert ao[0] == expected_grid, (
        f"{path}: axis_order declares grid {ao[0]!r}, but this key/channel is expected to be "
        f"on {expected_grid!r} -- this is reported as a MISLABELLED FILE, not shrugged off as "
        f"an unexpected-but-valid layout. Refusing to trust it."
    )
    for grid_name, expected_len in (("timebounds", TIMEBOUNDS_LEN), ("timepoints", TIMEPOINTS_LEN)):
        if grid_name in d.files:
            actual_len = len(d[grid_name])
            assert actual_len == expected_len, (
                f"{path}: its own {grid_name!r} array has {actual_len} entries, expected "
                f"{expected_len} -- the file's declared grid and its own data disagree."
            )


def read_channel_file(path, key):
    """Returns a plain dict (materialized -- the file handle is closed
    before returning). Keys include the channel-name array itself (e.g.
    'temperature'), scenario_ids, config_ids, timebounds, timepoints,
    axis_order.

    `key` is REQUIRED: the channel name this file is expected to hold
    (e.g. 'temperature', 'n2o') -- used to strictly cross-check
    axis_order against EMISSIONS_KEYS/TIMEBOUNDS_KEYS (see
    _assert_axis_order's docstring). Every call site already knows which
    key it's asking for; making this explicit rather than optional is
    what closes the gap the too-narrow original assertion left open.

    ALSO checks the data array's actual .shape against
    (len(time_axis), len(scenario_ids), len(config_ids)) -- belt and
    braces alongside the axis_order check: axis_order could in principle
    be correct while the array itself is some other shape (a stale/partial
    write, say), and that would sail past a string-only check."""
    expected_grid = "timepoints" if key in EMISSIONS_KEYS else "timebounds"
    with np.load(path, allow_pickle=False) as d:
        _assert_axis_order(d, path, expected_grid)
        out = {k: d[k] for k in d.files}
    expected_shape = (len(out[expected_grid]), len(out["scenario_ids"]), len(out["config_ids"]))
    assert out[key].shape == expected_shape, (
        f"{path}: {key!r} array has shape {out[key].shape}, expected {expected_shape} "
        f"(= len({expected_grid}), len(scenario_ids), len(config_ids)) -- axis_order and the "
        f"actual array shape disagree."
    )
    return out


def read_forcing_file(path):
    """Returns a plain dict; the data array is always under 'forcing', the
    species identity is 'specie_name' (read from inside the file, never
    parsed from the filename -- the species string contains spaces the
    filename renders as underscores, and this reading strategy sidesteps
    that entirely).

    FORCING FILES HAVE NO axis_order ARRAY AT ALL -- confirmed from the
    original inspection (a forcing file is exactly forcing, specie_name,
    scenario_ids, config_ids, timebounds; the earlier axis_order-based
    check here was asking for something that was never part of the spec,
    and correctly refused to trust a file missing it -- the spec was
    wrong, not the assertion). Validated by SHAPE instead, which is a
    STRONGER check than a declared string anyway: forcing.shape must
    equal (len(timebounds), len(scenario_ids), len(config_ids)), verifying
    the actual dimensions agree with the label arrays rather than trusting
    a label. The 'no timepoints array present' check stays -- forcing
    files are documented to be timebounds-only."""
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    assert "forcing" in out, f"{path}: missing 'forcing' array"
    assert "specie_name" in out, f"{path}: missing 'specie_name'"
    assert "scenario_ids" in out and "config_ids" in out and "timebounds" in out, (
        f"{path}: missing one of scenario_ids/config_ids/timebounds")
    assert "timepoints" not in out, (
        f"{path}: forcing file unexpectedly carries a 'timepoints' array -- "
        f"forcing channels are documented to be timebounds-only.")
    expected_shape = (len(out["timebounds"]), len(out["scenario_ids"]), len(out["config_ids"]))
    assert out["forcing"].shape == expected_shape, (
        f"{path}: 'forcing' array has shape {out['forcing'].shape}, expected {expected_shape} "
        f"(= len(timebounds), len(scenario_ids), len(config_ids))."
    )
    out["specie_name"] = str(np.asarray(out["specie_name"]).reshape(-1)[0])
    return out


# ============================================================
# GLOBAL SCENARIO INDEX -- one fixed (category, scenario) ordering shared
# by every Tier A/B/C array, built once from each category's 'ar6' channel
# file (ar6 is the one arm guaranteed present for every scenario that ran
# at all, in every category). Scenario identity is the sweep's own munged
# id (ari.scenario_id(Model, Scenario)); Model/Scenario are recovered by
# matching against harmonised_lookup.load_pool(cat), which is exactly the
# same usable, artifact-excluded pool the sweep itself iterated.
# ============================================================
def build_global_scenario_index():
    """Returns a DataFrame: category, scenario_id, model, scenario,
    global_idx (0..N-1, category-major, scenario_ids-file order within
    category) -- the fixed row ordering EVERY Tier A/B/C array uses on its
    scenario axis."""
    rows = []
    gi = 0
    for cat in CATEGORIES:
        ar6_path = os.path.join(CHANNELS_DIR, f"{FILE_PREFIX_TMPL.format(cat=cat)}ar6_temperature_raw.npz")
        d = read_channel_file(ar6_path, key="temperature")
        sids = [str(s) for s in d["scenario_ids"]]
        pool = hlk.load_pool(cat)   # Model/Scenario, usable + artifact-excluded -- same pool the sweep ran
        id_to_ms = {}
        for _, r in pool.iterrows():
            id_to_ms[ari.scenario_id(r.Model, r.Scenario)] = (r.Model, r.Scenario)
        for sid in sids:
            if sid not in id_to_ms:
                raise RuntimeError(
                    f"{cat}: scenario_id {sid!r} from the ar6 channel file has no match in "
                    f"harmonised_lookup.load_pool({cat!r}) -- the sweep's scenario_id() munge "
                    f"and this loader's disagree, or the usable pool has drifted since the sweep ran."
                )
            model, scenario = id_to_ms[sid]
            rows.append(dict(category=cat, scenario_id=sid, model=model, scenario=scenario,
                             global_idx=gi))
            gi += 1
    idx = pd.DataFrame(rows)
    assert idx.global_idx.is_unique
    assert idx.scenario_id.is_unique, "duplicate scenario_id across categories -- unexpected"
    return idx


def build_scenario_metadata(scenario_index):
    """One row per scenario_id: category, model, scenario, scenario_id,
    reached_nzco2, reached_nzghg, t0_nzco2, t0_nzghg, and
    was_infilled_{species} for each of the 5 core emissions species.
    Anchors reused directly from harmonised_lookup (never re-derived);
    was_infilled reuses harmonised_lookup's own tier-priority lookup
    machinery (which infilled frame -- if any -- actually has a row for
    this (model, scenario, species)), without duplicating its logic."""
    rows = []
    hlk._load_db()  # populate hlk._harm_db once, outside the per-row loop
    for _, r in scenario_index.iterrows():
        nzco2 = hlk.get_netzero_co2_year(r.model, r.scenario)
        nzghg = hlk.get_netzero_ghg_year(r.model, r.scenario)
        row = dict(category=r.category, model=r.model, scenario=r.scenario,
                  scenario_id=r.scenario_id,
                  reached_nzco2=nzco2 is not None, reached_nzghg=nzghg is not None,
                  t0_nzco2=nzco2, t0_nzghg=nzghg)
        for fair_sp, key in (("N2O", "n2o"), ("CH4", "ch4"), ("CO2 FFI", "co2_ffi"),
                             ("CO2 AFOLU", "co2_afolu"), ("Sulfur", "sulfur")):
            sp, _unit, _factor = hlk.SPECIES_MAP[fair_sp]
            inf_df = hlk._infilled_frame_for(sp)
            was_inf = (inf_df is not None) and ((r.model, r.scenario, sp) in inf_df.index)
            row[f"was_infilled_{key}"] = bool(was_inf)
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# PERCENTILES + PAIRED DIFFERENCES
# ============================================================
def config_percentiles(arr):
    """arr: (time, scenario, config) -> (time, scenario, 5), percentiles
    over the config axis (axis=2), order matching PERCENTILE_LABELS
    (p5,p16,p50,p84,p95). float64 internally, cast to float32 on return
    (matches this project's established storage precision)."""
    out = np.percentile(arr.astype(np.float64), PERCENTILE_LEVELS, axis=2)   # (5, time, scenario)
    return np.moveaxis(out, 0, -1).astype(np.float32)                        # (time, scenario, 5)


def paired_diff(arr_a, arr_b):
    """arr_a - arr_b, PAIRED per (scenario, config) column, elementwise,
    BEFORE any summarising -- the exact rule n2o_percentile_figure.py's
    paired_dT() establishes and n2o_figures.py / n2o_stab_timeseries.py
    all depend on. median(a)-median(b) is never computed anywhere in this
    pipeline; only this."""
    assert arr_a.shape == arr_b.shape, f"paired_diff: shape mismatch {arr_a.shape} vs {arr_b.shape}"
    return (arr_a.astype(np.float64) - arr_b.astype(np.float64))


def assert_same_columns(d_a, d_b, path_a, path_b):
    """STRICT equality of scenario_ids AND config_ids, in order. Only valid
    between two files guaranteed to carry the exact same scenario set --
    e.g. two different KEYS for the same arm (temperature vs n2o for
    'ar6'), never between an anchor-dependent arm and ar6 (an anchor arm
    legitimately has a SUBSET of ar6's scenarios -- use align_indices /
    paired_diff_aligned for that case instead, never this)."""
    sa = [str(s) for s in d_a["scenario_ids"]]
    sb = [str(s) for s in d_b["scenario_ids"]]
    assert sa == sb, f"{path_a} vs {path_b}: scenario_ids differ -- pairing would be wrong"
    ca = [str(c) for c in d_a["config_ids"]]
    cb = [str(c) for c in d_b["config_ids"]]
    assert ca == cb, f"{path_a} vs {path_b}: config_ids differ -- pairing would be wrong"


def align_indices(sids_sub, sids_full):
    """sids_sub's elements must ALL be present in sids_full (asserted) --
    returns indices into sids_full, in sids_sub's own order, so
    sids_full[idx] == sids_sub elementwise.

    Needed because anchor-dependent arms carry a SUBSET of ar6's
    scenarios, not the same set in the same order (a scenario that never
    reaches that arm's anchor simply has no column in that arm's file at
    all -- see the channel-wise consolidation's per-scenario skip logic in
    N2O_big_cluster_run.py). Pairing an arm against ar6 by raw position
    would silently difference mismatched scenarios whenever the arm has
    fewer columns than ar6 -- the exact bug class this project's Fix 4
    caught in the sweep's own STEP5/6 report code. Always align by
    scenario_id; never assume positional correspondence."""
    pos = {s: i for i, s in enumerate(sids_full)}
    missing = [s for s in sids_sub if s not in pos]
    if missing:
        raise ValueError(f"{len(missing)} scenario(s) in the subset have no match in the "
                         f"reference set (e.g. {missing[:5]}) -- ar6 should be a superset of "
                         f"every other arm's scenarios; this indicates real data corruption "
                         f"or a scenario-id mismatch, not a normal anchor-coverage gap.")
    return np.asarray([pos[s] for s in sids_sub], dtype=int)


def paired_diff_aligned(d_arm, d_ref, key_arm, key_ref, path_arm="", path_ref=""):
    """(arm - ref), aligned by scenario_id -- the ARM's own scenario order
    is preserved (that's what the caller places into the global array by),
    the REF (almost always ar6) is reindexed to match. config_ids must
    match exactly (hard assert; always true -- same 841-member ensemble
    everywhere in this sweep). Returns (diff, arm_scenario_ids_in_order)."""
    ca = [str(c) for c in d_arm["config_ids"]]
    cb = [str(c) for c in d_ref["config_ids"]]
    assert ca == cb, f"{path_arm} vs {path_ref}: config_ids differ -- pairing would be wrong"
    sa = [str(s) for s in d_arm["scenario_ids"]]
    sb = [str(s) for s in d_ref["scenario_ids"]]
    idx = align_indices(sa, sb)
    ref_aligned = d_ref[key_ref][:, idx, :]
    diff = paired_diff(d_arm[key_arm], ref_aligned)
    return diff, sa


# ============================================================
# RESULTS.md -- incremental writer, so a resumed/partial job still leaves
# something readable (per the brief).
# ============================================================
def results_md_append(section_title, body_lines):
    """Appends one section to postrun/RESULTS.md, creating it with a
    header on first use. Atomic (read-modify-write via a temp file +
    os.replace), so a concurrent read never sees a half-written file."""
    header = "# postrun RESULTS\n\nGenerated incrementally; each section is appended as its tier completes.\n"
    existing = ""
    if os.path.exists(RESULTS_MD):
        with open(RESULTS_MD, "r") as f:
            existing = f.read()
    else:
        existing = header
    stamp = _dt.datetime.now().isoformat(timespec="seconds")
    section = f"\n## {section_title}\n_{stamp}_\n\n" + "\n".join(body_lines) + "\n"
    new_content = existing + section
    _dir = os.path.dirname(RESULTS_MD) or "."
    fd, tmp = tempfile.mkstemp(dir=_dir, prefix=".tmp_", suffix=".RESULTS.md.partial")
    os.close(fd)
    with open(tmp, "w") as f:
        f.write(new_content)
    os.replace(tmp, RESULTS_MD)
