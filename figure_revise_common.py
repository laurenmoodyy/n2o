"""
figure_revise_common.py -- shared plumbing for figure1_revise.py /
figure2_revise.py / figure3_revise.py (the 2026-09-24 figure-revision
brief). Not a new analysis method: every function here is a thin wrapper
around postrun_load.py / figure_style.py / figure_style_arms.py, or a
verbatim copy of a loader already used by figure_6_substitution.py /
figure_7_forcing_matched.py (both read-only imported, never modified).

Read-only against postrun/. No hardcoded /Users/... path, no os.chdir at
import (postrun_load.py itself resolves POSTRUN_DIR relative to its own
file, or from the POSTRUN_DIR env var).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats as _stats

import figure_style as fs
import figure_style_arms as fsa
import postrun_load as pl_data

POSTRUN_DIR = pl_data.POSTRUN_DIR
N_SCENARIOS_EXPECTED = 1174

GWP100_N2O = 273.0
GWP100_CH4 = 28.4   # 0.5*(29.8 fossil + 27.0 non-fossil), AR6 WG1 Table 7.15 -- matches
                     # detect_netzero_ghg.py / figure_3_stab_timeseries.py / figure_7_forcing_matched.py


# ============================================================
# index / scenario metadata
# ============================================================
def load_index():
    return np.load(os.path.join(POSTRUN_DIR, "index.npz"), allow_pickle=False)


def scenario_index():
    sidx = pl_data.scenario_index()
    assert len(sidx) == N_SCENARIOS_EXPECTED, (
        f"scenario_index.npz has {len(sidx)} scenarios, expected {N_SCENARIOS_EXPECTED}")
    return sidx


def scenario_metadata():
    meta = pl_data.scenario_metadata()
    assert len(meta) == N_SCENARIOS_EXPECTED, (
        f"scenario_metadata.csv has {len(meta)} rows, expected {N_SCENARIOS_EXPECTED}")
    return meta


def arm_names():
    return pl_data._arm_names()


# ============================================================
# Tier B -- config-invariant p50 column for one arm/variable
# ============================================================
def tier_b_arm_p50(var, arm, arm_list=None):
    """(values (1174, n_time), time_axis, grid) for one Tier B variable/arm,
    asserting config-invariance across the 5 stored percentiles (p5==p16==
    p50==p84==p95) -- this project's own established check, not skipped."""
    arm_list = arm_list if arm_list is not None else arm_names()
    data, grid = pl_data.load_tier_b_raw(var)
    assert data.shape[0] == N_SCENARIOS_EXPECTED, f"tierB/{var}.npz scenario axis is {data.shape[0]}"
    ai = arm_list.index(arm)
    block = data[:, ai, :, :].astype(np.float64)
    p50 = block[:, :, 2]
    others = block[:, :, [0, 1, 3, 4]]
    dev = float(np.nanmax(np.abs(others - p50[:, :, None]))) if np.isfinite(p50).any() else 0.0
    assert dev == 0.0 or np.isnan(dev), (
        f"tierB/{var}.npz arm={arm!r}: NOT config-invariant (max |dev|={dev:.3e}) -- "
        f"the p50-column shortcut is invalid here.")
    idxfile = load_index()
    time_axis = idxfile["timebounds"].astype(float) if grid == "timebounds" else idxfile["timepoints"].astype(float)
    return p50, time_axis, grid


# ============================================================
# Tier E -- per-category, per-arm removal-burden files
# (verbatim logic from figure_6_substitution._load_tier_e /
# _join_by_scenario_id -- reused, not re-derived)
# ============================================================
def load_tier_e(cat, arm):
    path = os.path.join(POSTRUN_DIR, "tierE", cat, f"{arm}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected for category {cat!r}, arm {arm!r}")
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        return {k: d[k] for k in d.files}


def join_by_scenario_id(res_a, res_b):
    sid_a = [str(s) for s in res_a["scenario_ids"]]
    sid_b = [str(s) for s in res_b["scenario_ids"]]
    pos_b = {s: i for i, s in enumerate(sid_b)}
    common = [s for s in sid_a if s in pos_b]
    rows_a = np.array([sid_a.index(s) for s in common])
    rows_b = np.array([pos_b[s] for s in common])
    return rows_a, rows_b, common


# ============================================================
# saving helpers -- every variant writes PDF + PNG + a numbers file
# ============================================================
def save_fig(fig, outdir, name, dpi=170):
    os.makedirs(outdir, exist_ok=True)
    p_pdf = os.path.join(outdir, f"{name}.pdf")
    p_png = os.path.join(outdir, f"{name}.png")
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=dpi, bbox_inches="tight")
    print(f"  saved {p_pdf}\n       {p_png}")
    return p_pdf, p_png


def write_numbers(outdir, name, lines):
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"{name}_numbers.txt")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {p}")
    return p


# ============================================================
# a standard OLS fit with a t-based 95% CI on the slope -- same
# implementation figure_2_percentile.py / n2o_percentile_figure.py use
# ============================================================
def ols_fit(predictor, response):
    p = np.asarray(predictor, float)
    r = np.asarray(response, float)
    n = len(p)
    sl, ic = np.polyfit(p, r, 1)
    rh = sl * p + ic
    ss_res = float(((r - rh) ** 2).sum())
    ss_tot = float(((r - r.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    se = np.sqrt(ss_res / (n - 2) / ((p - p.mean()) ** 2).sum())
    tcrit = _stats.t.ppf(0.975, n - 2)
    return dict(slope=sl, intercept=ic, r2=r2, se=se, lo=sl - tcrit * se, hi=sl + tcrit * se, n=n)


# ============================================================
# gaussian_kde helper (Figure 1 Panel B fried-egg / kde variants) --
# scipy.stats.gaussian_kde, Scott's rule (its default bw_method), a
# standard estimator, not hand-rolled.
# ============================================================
def kde_grid(x, y, xlim, ylim, n=140, bw_method=None):
    """2D gaussian_kde density on a regular grid. bw_method=None -> scipy's
    default Scott's rule, bandwidth factor n_eff**(-1/(d+4)) with d=2."""
    xs = np.linspace(*xlim, n)
    ys = np.linspace(*ylim, n)
    XX, YY = np.meshgrid(xs, ys)
    positions = np.vstack([XX.ravel(), YY.ravel()])
    values = np.vstack([x, y])
    kernel = _stats.gaussian_kde(values, bw_method=bw_method)
    ZZ = kernel(positions).reshape(XX.shape)
    return XX, YY, ZZ, kernel


def hdi_thresholds(ZZ, xlim, ylim, levels=(0.5, 0.9)):
    """Density thresholds for highest-density-region contours (the standard
    "50%/90% credible region" convention -- corner.py/seaborn kdeplot use
    the same construction): sort the grid's density values descending,
    accumulate probability MASS (density x cell area) until it reaches each
    requested fraction of the total. Returns one threshold per level, in
    the SAME order as `levels` (so levels=(0.5,0.9) -> [thresh_50, thresh_90],
    with thresh_50 > thresh_90 since a smaller/denser core reaches 50% of
    the mass before the wider 90% region does)."""
    dx = (xlim[1] - xlim[0]) / (ZZ.shape[1] - 1)
    dy = (ylim[1] - ylim[0]) / (ZZ.shape[0] - 1)
    cell_area = dx * dy
    flat = np.sort(ZZ.ravel())[::-1]
    cum = np.cumsum(flat) * cell_area
    total = cum[-1]
    out = []
    for lev in levels:
        idx = min(int(np.searchsorted(cum, lev * total)), len(flat) - 1)
        out.append(float(flat[idx]))
    return out
