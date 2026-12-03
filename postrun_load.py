"""
postrun_load.py -- thin loader turning the postrun/ .npz array intermediates
back into the long-form DataFrame shape the existing figure scripts expect
(category, arm, scenario, year, variable, p5, p16, p50, p84, p95).

NOT cluster-only: this is the module that runs on a laptop after
`rsync`-ing postrun/ down (see MANIFEST.md's rsync command). It never
touches raw_output/.

Storage stays array-shaped (see postrun_common.py / postrun_tier_abc.py);
long-form is only ever materialised here, on demand, for whatever slice a
figure script actually needs -- turning the WHOLE of Tier B into long-form
CSV would be the ~12 GB / 147M-row mistake the storage-format brief
explicitly ruled out.
"""
import os

import numpy as np
import pandas as pd

POSTRUN_DIR = os.environ.get("POSTRUN_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "postrun"))
PERCENTILE_LABELS = ["p5", "p16", "p50", "p84", "p95"]


def _load_npz(path, required_keys=("data",)):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- did you rsync postrun/ down? See MANIFEST.md.")
    with np.load(path, allow_pickle=False) as d:
        missing = [k for k in required_keys if k not in d.files]
        if missing:
            raise ValueError(f"{path}: missing expected keys {missing} (present: {d.files})")
        return {k: d[k] for k in d.files}


def scenario_index():
    return pd.DataFrame(dict(np.load(os.path.join(POSTRUN_DIR, "scenario_index.npz"), allow_pickle=False)))


def scenario_metadata():
    return pd.read_csv(os.path.join(POSTRUN_DIR, "scenario_metadata.csv"))


ARM_NAMES = None  # populated lazily from n2o_arms if importable, else from a Tier B index file


def _arm_names():
    global ARM_NAMES
    if ARM_NAMES is None:
        try:
            import n2o_arms
            ARM_NAMES = list(n2o_arms.ALL_ARM_NAMES)
        except ImportError:
            raise RuntimeError("n2o_arms.py not importable and no cached arm-name list found -- "
                               "pass arm_names= explicitly, or copy n2o_arms.py down alongside postrun/.")
    return ARM_NAMES


# ============================================================
# TIER B
# ============================================================
def load_tier_b_raw(variable):
    """Returns (data (n_scenarios, n_arms, n_time, 5) float32, grid
    ('timebounds'|'timepoints'))."""
    d = _load_npz(os.path.join(POSTRUN_DIR, "tierB", f"{variable}.npz"), required_keys=("data", "grid"))
    return d["data"], str(d["grid"][0])


def tier_b_long(variables, categories=None, arms=None, years=None, scenarios=None):
    """Long-form DataFrame: category, arm, scenario, scenario_id, year,
    variable, p5, p16, p50, p84, p95 -- exactly the shape
    n2o_figures.py/n2o_percentile_figure.py/n2o_stab_timeseries.py expect.
    Filter with categories/arms/years/scenarios BEFORE calling where
    possible -- this materialises whatever slice you ask for into a
    DataFrame, which is cheap for one category or one variable and NOT
    something you want to do for the entire array at once."""
    if isinstance(variables, str):
        variables = [variables]
    sidx = scenario_index()
    if categories is not None:
        sidx = sidx[sidx.category.isin(categories)]
    if scenarios is not None:
        sidx = sidx[sidx.scenario.isin(scenarios)]
    gidx = sidx.global_idx.values
    arm_names = arms if arms is not None else _arm_names()
    all_arm_names = _arm_names()
    arm_pos = [all_arm_names.index(a) for a in arm_names]

    # timebounds/timepoints values: read once from the index file
    idxfile = _load_npz(os.path.join(POSTRUN_DIR, "index.npz"),
                        required_keys=("timebounds", "timepoints"))
    tb, tp = idxfile["timebounds"], idxfile["timepoints"]

    frames = []
    for var in variables:
        data, grid = load_tier_b_raw(var)
        time_axis = tb if grid == "timebounds" else tp
        year_mask = np.ones(len(time_axis), dtype=bool) if years is None else np.isin(np.round(time_axis, 1),
                                                                                       np.round(np.asarray(years, dtype=float), 1))
        sub = data[np.ix_(gidx, arm_pos, np.where(year_mask)[0])]   # (n_scen_sel, n_arm_sel, n_year_sel, 5)
        years_here = time_axis[year_mask]
        for si, (_, srow) in enumerate(sidx.iterrows()):
            for ai, arm in enumerate(arm_names):
                block = sub[si, ai]   # (n_year_sel, 5)
                for yi, yr in enumerate(years_here):
                    vals = block[yi]
                    if np.all(np.isnan(vals)):
                        continue
                    frames.append(dict(category=srow.category, arm=arm, scenario=srow.scenario,
                                       scenario_id=srow.scenario_id, year=float(yr), variable=var,
                                       p5=vals[0], p16=vals[1], p50=vals[2], p84=vals[3], p95=vals[4]))
    return pd.DataFrame(frames)


# ============================================================
# TIER A
# ============================================================
def load_tier_a_raw(variable):
    d = _load_npz(os.path.join(POSTRUN_DIR, "tierA", f"{variable}.npz"), required_keys=("data",))
    return d["data"], (d["eval_years"] if "eval_years" in d else None)


def tier_a_long(variables, categories=None, arms=None):
    """category, arm, scenario, scenario_id, [year], config_id, variable, value."""
    if isinstance(variables, str):
        variables = [variables]
    sidx = scenario_index()
    if categories is not None:
        sidx = sidx[sidx.category.isin(categories)]
    gidx = sidx.global_idx.values
    all_arm_names = _arm_names()
    arm_names = arms if arms is not None else all_arm_names
    arm_pos = [all_arm_names.index(a) for a in arm_names]
    cfg_ids = _load_npz(os.path.join(POSTRUN_DIR, "index.npz"), required_keys=("config_ids",))["config_ids"]

    frames = []
    for var in variables:
        data, eval_years = load_tier_a_raw(var)
        has_years = data.ndim == 4
        for si, (_, srow) in enumerate(sidx.iterrows()):
            gi = srow.global_idx
            for ai, arm in enumerate(arm_names):
                api = arm_pos[ai]
                if has_years:
                    for yi, yr in enumerate(eval_years):
                        vals = data[gi, api, yi]
                        if np.all(np.isnan(vals)):
                            continue
                        for ci, cfg in enumerate(cfg_ids):
                            frames.append(dict(category=srow.category, arm=arm, scenario=srow.scenario,
                                               scenario_id=srow.scenario_id, year=float(yr), config_id=str(cfg),
                                               variable=var, value=float(vals[ci])))
                else:
                    vals = data[gi, api]
                    if np.all(np.isnan(vals)):
                        continue
                    for ci, cfg in enumerate(cfg_ids):
                        frames.append(dict(category=srow.category, arm=arm, scenario=srow.scenario,
                                           scenario_id=srow.scenario_id, config_id=str(cfg),
                                           variable=var, value=float(vals[ci])))
    return pd.DataFrame(frames)


# ============================================================
# TIER C
# ============================================================
def tier_c_long(kind, categories=None, arms=None, species=None):
    """kind: 'median' or 'paired_dforcing'. Same long-form shape as Tier B
    but with a `specie` column instead of `variable`."""
    d = _load_npz(os.path.join(POSTRUN_DIR, "tierC", f"{kind}.npz"), required_keys=("data", "species"))
    data, all_species = d["data"], [str(s) for s in d["species"]]
    sp_pos = list(range(len(all_species))) if species is None else [all_species.index(s) for s in species]
    sidx = scenario_index()
    if categories is not None:
        sidx = sidx[sidx.category.isin(categories)]
    gidx = sidx.global_idx.values
    all_arm_names = _arm_names()
    arm_names = arms if arms is not None else all_arm_names
    arm_pos = [all_arm_names.index(a) for a in arm_names]
    idxfile = _load_npz(os.path.join(POSTRUN_DIR, "index.npz"), required_keys=("timebounds",))
    tb = idxfile["timebounds"]

    frames = []
    sub = data[np.ix_(gidx, arm_pos, np.arange(data.shape[2]), sp_pos)]
    for si, (_, srow) in enumerate(sidx.iterrows()):
        for ai, arm in enumerate(arm_names):
            for spi, sp in enumerate([all_species[i] for i in sp_pos]):
                col = sub[si, ai, :, spi]
                if np.all(np.isnan(col)):
                    continue
                for yi, yr in enumerate(tb):
                    if np.isnan(col[yi]):
                        continue
                    frames.append(dict(category=srow.category, arm=arm, scenario=srow.scenario,
                                       scenario_id=srow.scenario_id, year=float(yr), specie=sp,
                                       value=float(col[yi])))
    return pd.DataFrame(frames)
