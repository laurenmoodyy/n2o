"""
select_n2o_percentile_pathways.py  --  PART 1 of the percentile-pathway
replacement for the invented ambitious_mitigation / increasing N2O arms.

Post-processing only. No FaIR. Takes the scenario POOL from the saved
ar6-arm sweep output (raw_output/n2o_calibrated_{cat}_ar6_raw.npz, C1..C8 --
i.e. the complete-species subset), but rebuilds each scenario's N2O series
from the raw AR6 database using the CORRECTED interpolation in
ar6_interpolation.py. It then ranks every scenario by how much N2O
mitigation effort its trajectory represents and, for each of 7 target
percentiles of ambition, averages the normalised trajectories of every
scenario in a +/-2 ambition-percentile-point BAND around that target.
Writes data/n2o_percentile_pathways.csv in the same format as
data/n2o_pathways_fair.csv so the new sweep (Part 2) can reuse the CSV
reader unchanged.

--------------------------------------------------------------------------
BAND-AVERAGING (changed 2026-09-03; replaces single-nearest-scenario)
--------------------------------------------------------------------------
Each pctXX column is the MEAN normalised trajectory of all pool scenarios
whose ambition percentile lies within +/-BAND_HALFWIDTH_PCT of the target,
not the single scenario nearest the target.

The reason is a property of the ranking metric itself. The metric is an
integral, so it constrains a trajectory's CUMULATIVE burden but says
nothing about the TIMING of the reductions -- scenarios inside a band are
metric-equivalent by construction while differing in when the cuts land.
That freedom is not small: at the 90th ambition percentile the four
scenarios nearest the target sit within 0.154 metric units of each other
(on gaps of 3.6-9.4 units between adjacent targets) yet reach 2100 at
frac = 0.478, 0.546, 0.549 and 0.653. Picking one of them makes the arm's
2100 level an arbitrary draw from that spread. Averaging over the band
marginalises out exactly the dimension the metric deliberately leaves
free, and returns the typical timing at that ambition level.

The cost, stated plainly: a band mean is a synthetic trajectory, not a
real scenario any IAM produced. It is representative of its band's
ambition, not attributable to a model.

Each member is 1.0 at 2026.5 by construction, so the mean must be too --
asserted, not assumed. Post-2100 each member is frozen at its own 2100
value; freezing the mean and averaging the frozen members are therefore
the same operation, which the script verifies numerically rather than
taking on faith.

--------------------------------------------------------------------------
INTERPOLATION (changed 2026-09-03 -- see ar6_interpolation.py)
--------------------------------------------------------------------------
The npz emissions were built by the sweep's `_interpolate_like_pipeline`,
which anchors ONLY on decades (2020, 2030, ... 2100) and silently discards
the reported 2025/2035/2045/2055 columns. That biases the N2O(2026.5)
normalisation anchor by up to 16% (55 of 836 scenarios by >5%) and moves
the ambition metric by up to 11.6 units on a scale whose percentile
spacing is 3-6 units. This script therefore does NOT rank on the npz
emissions; it re-interpolates from the raw database across every reported
year column at/after 2020. Pre-2020 points stay excluded (that exclusion
has a documented rationale). The legacy decade series is still built, for
an explicit A/B report.

--------------------------------------------------------------------------
RANKING METRIC
--------------------------------------------------------------------------
    metric(s) = integral over 2026.5 -> 2100.5 of  N2O_s(t) / N2O_s(2026.5)

i.e. the trajectory normalised to the scenario's OWN policy-start value,
then integrated.

  * Normalising by the scenario's own 2026.5 value measures mitigation
    *effort* (the same fractional object that gets grafted onto each
    sweep scenario in Part 2) rather than absolute N2O level.
  * Integrating, rather than taking the 2100 endpoint, distinguishes an
    early, sustained cut from a late crash. That matters: N2O's ~109-116
    yr atmospheric lifetime means accumulated burden -- hence the timing
    of the cut, not just its 2100 depth -- is what drives forcing.
  * The 2020.5-2025.5 harmonisation correction fades to exactly zero by
    2025.5, so inside the 2026.5+ ranking window the harmonised and
    native scenario values are identical -- harmonisation is irrelevant
    here.

SIGN CONVENTION (asserted in code, not just commented):
    lower metric  ==  N2O falls faster/further  ==  MORE mitigation ambition
so the 95th percentile of *ambition* is the 5th percentile of the *metric*.
The script asserts that the selected pct95 pathway's 2100.5 fractional
value is BELOW the selected pct05 pathway's, and aborts if not.

--------------------------------------------------------------------------
DATA-QUALITY EXCLUSION (reported, distinct from the common_scenarios filter)
--------------------------------------------------------------------------
9 (of this pool's members; 18 total across the full POLES EMF30 set, see
infilling_work/harmonised/a3_artifact_reconciliation.py for the other 9,
which never reach this pool at all -- they carry no AR6 WGIII category)
POLES/EMF30 scenarios report N2O ~= 0.0097 Mt/yr from 2026.5 onward --
three orders of magnitude below the ~10 Mt N/yr plausible floor for global
anthropogenic N2O, and below their own 2015 value of ~10.9. Normalising a
~0 trajectory by a ~0 anchor is meaningless. These are dropped from the
ranking pool via load_artifact_exclusions(), which reads the fixed list in
data/n2o_artifact_exclusions.csv. ORIGINALLY (until 2026-09-15) this was an
explicit N2O(2026.5) > N2O_FLOOR magnitude check; switched to a fixed list
because that check stops finding anything once emissions are harmonised
(harmonisation makes the level plausible; the data error and the ranking it
produces are unchanged) -- see the same reconciliation doc. This is NOT the
common_scenarios filter (they have complete data for every other species);
it is a documented N2O-artifact exclusion. The report also shows the
ranking WITH them included so the effect is visible.
"""
import os
import hashlib

import numpy as np
import pandas as pd

import ar6_interpolation as ari

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))   # np>=2.0 renamed trapz


# CLUSTER FIX (found tracing N2O_big_cluster_run.py's import graph for
# CLUSTER_UPLOAD_LIST.md): this used to hardcode FOLDERNAME to the local Mac
# path and chdir() into it unconditionally at import time. N2O_big_cluster_
# run.py imports this module at its own top level (`import
# select_n2o_percentile_pathways as snp`), BEFORE that script's own
# WAE_PROJECT_DIR-based chdir runs -- so on the cluster this chdir() would
# have fired first, against a path that doesn't exist there
# (/Users/laurenmoody/... isn't present on serc), raising FileNotFoundError
# at import time, before a single FaIR call or file check runs. It never
# showed up locally only because the hardcoded path happens to BE this
# machine's real path, so the chdir was a silent no-op here. Same
# WAE_PROJECT_DIR-override convention as N2O_big_cluster_run.py itself now.
FOLDERNAME = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
os.chdir(FOLDERNAME)
RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
RAW_AR6 = os.path.join(FOLDERNAME, "data", "AR6_Scenarios_Database_World_v1.1.csv")
N2O_VAR = "Emissions|N2O"
OUT_CSV = os.path.join(FOLDERNAME, "data", "n2o_percentile_pathways.csv")
REF_CSV = os.path.join(FOLDERNAME, "data", "n2o_pathways_fair.csv")

CATEGORIES = [f"C{i}" for i in range(1, 9)]
WINDOW = (2026.5, 2100.5)                 # ranking-integral window
POLICY_START = 2026.5
TARGET_AMBITION_PCTILES = [5, 10, 25, 50, 75, 90, 95]      # -> pct05 .. pct95
PCT_COLS = [f"pct{p:02d}" for p in TARGET_AMBITION_PCTILES]
N2O_FLOOR = 1.0                           # Mt N2O/yr at 2026.5; < this = artifact.
                                          # Kept as documentation of the ORIGINAL derivation
                                          # (and for anyone re-deriving from scratch) -- the
                                          # actual exclusion list is no longer computed from
                                          # this threshold at runtime, see ARTIFACT_EXCLUSIONS_CSV.
ARTIFACT_EXCLUSIONS_CSV = os.path.join(FOLDERNAME, "data", "n2o_artifact_exclusions.csv")
BAND_HALFWIDTH_PCT = 2.0                  # +/- ambition-percentile points defining each band
BAND_SPREAD_WARN_FRAC = 0.30              # warn if within-band metric spread exceeds this
                                          # fraction of the nearest adjacent-target gap


def load_artifact_exclusions(names=None):
    """The single source of truth for which scenarios are excluded as N2O
    unit-error artifacts (currently: the 18 POLES EMF30 scenarios with raw
    N2O max<100kt over 2030-2100 -- see infilling_work/harmonised/
    a3_artifact_reconciliation.py). Reads data/n2o_artifact_exclusions.csv
    rather than re-deriving by threshold, so harmonised-space callers (where
    an N2O_FLOOR-style magnitude test would find nothing, since harmonisation
    makes the level plausible while leaving the underlying data error and
    the ranking untouched) get the same exclusions as raw-space callers.

    Returns a boolean array aligned to `names` if given, else the raw
    (Model, Scenario) set."""
    excl = pd.read_csv(ARTIFACT_EXCLUSIONS_CSV)
    excl_set = set(zip(excl.Model, excl.Scenario))
    if names is None:
        return excl_set
    # names here are the project's scenario_id() munge (e.g. "POLES_EMF30_EMF30_Baseline"),
    # not raw (Model, Scenario) tuples -- match on that representation.
    excl_ids = {ari.scenario_id(m, s) for m, s in excl_set}
    return np.array([n in excl_ids for n in names])


# ======================================================================
def load_pool():
    """Scenario POOL + the legacy decade-anchored N2O from the sweep output.

    Returns (tp, names, cats, n2o_legacy) where n2o_legacy is
    (n_timepoints, n_scenarios) Mt N2O/yr, config axis collapsed AFTER
    asserting it is exactly constant. The pool is the complete-species
    subset the sweep actually ran -- no scenarios are added or removed here.
    n2o_legacy is used ONLY for the A/B comparison against the corrected
    series; the ranking runs on the corrected series."""
    tp = None
    names, cats, cols = [], [], []
    for cat in CATEGORIES:
        d = np.load(os.path.join(RAW_DIR, f"n2o_calibrated_{cat}_ar6_raw.npz"), allow_pickle=True)
        this_tp = d["timepoints"].astype(float)
        if tp is None:
            tp = this_tp
        else:
            assert np.array_equal(tp, this_tp), f"{cat}: timepoint grid differs"
        n2o = d["n2o"].astype(np.float64)                 # (tp, scen, cfg)
        cfg_dev = float(np.max(np.abs(n2o - n2o[:, :, :1])))
        assert cfg_dev == 0.0, (
            f"{cat}: N2O emissions vary across configs by {cfg_dev:.3e} -- "
            "emissions must be identical across the climate ensemble; something is wrong upstream.")
        n2o = n2o[:, :, 0]                                # (tp, scen)
        sids = [str(s) for s in d["scenario_ids"]]
        names += sids
        cats += [cat] * len(sids)
        cols.append(n2o)
    n2o_all = np.concatenate(cols, axis=1)               # (tp, N)
    assert len(names) == len(set(names)), "duplicate scenario across categories"
    return tp, np.array(names), np.array(cats), n2o_all


def load_raw_n2o_rows(names):
    """The raw AR6 World Emissions|N2O row for each pooled scenario, indexed
    by the project's scenario-id munge. Asserts every pooled scenario matched."""
    chunks = []
    for ch in pd.read_csv(RAW_AR6, chunksize=200_000):
        m = (ch["Variable"] == N2O_VAR) & ch["Region"].eq("World")
        if m.any():
            chunks.append(ch.loc[m])
    raw = pd.concat(chunks, ignore_index=True)
    raw = raw.assign(_sid=[ari.scenario_id(m, s)
                           for m, s in zip(raw["Model"], raw["Scenario"])])
    raw = raw.drop_duplicates("_sid").set_index("_sid")
    missing = [n for n in names if n not in raw.index]
    assert not missing, (
        f"{len(missing)} pooled scenario(s) have no raw AR6 {N2O_VAR} row: {missing[:5]}")
    return raw.loc[list(names)]


def build_n2o(raw_rows, tp, anchors=None, freeze=True):
    """(n_timepoints, n_scenarios) Mt N2O/yr on the sweep's timepoint grid.

    anchors=None -> corrected: every reported year column at/after 2020 that
    the row actually has. anchors=LEGACY_DECADE_ANCHORS -> the old behaviour.
    Units: AR6 reports kt N2O/yr, the sweep works in Mt -> /1000.
    Post-2099.5 is frozen, matching the sweep's post-2100 convention."""
    ycols = ari.year_columns(raw_rows)
    out = np.empty((len(tp), len(raw_rows)))
    n_anchors, n_sub = [], []
    for j in range(len(raw_rows)):
        vals, used = ari.interpolate_row(raw_rows.iloc[j], ycols, tp, anchors=anchors)
        vals = vals / 1000.0
        out[:, j] = ari.freeze_after(vals, tp, freeze_year=2099.5) if freeze else vals
        n_anchors.append(len(used))
        n_sub.append(int(np.sum(used % 10 != 0)))
    return out, np.array(n_anchors), np.array(n_sub)


def integral_metric(frac, tp, window):
    """integral of `frac` over `window`, dt = 1 (annual .5 timepoints).
    frac: (n_timepoints,) or (n_timepoints, n_scenarios)."""
    m = (tp >= window[0] - 1e-6) & (tp <= window[1] + 1e-6)
    return _trapz(frac[m], tp[m], axis=0)


def weighted_percentile(values, weights, q):
    """q in [0, 100]. Linear-interpolated weighted percentile."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= np.sum(w)
    return np.interp(q / 100.0, cw, v)


def select_nearest(metrics, pool_idx, target_metric):
    """index (into the full array) of the pool scenario whose metric is
    closest to target_metric."""
    sub = pool_idx[np.argmin(np.abs(metrics[pool_idx] - target_metric))]
    return int(sub)


# ======================================================================
def band_members(metrics, pool_idx, ambition_pct, halfwidth=BAND_HALFWIDTH_PCT):
    """Pool indices whose ambition percentile is within +/-halfwidth of
    `ambition_pct`. Ambition percentile p == metric percentile (100 - p),
    so the band is symmetric in either coordinate. Returns (idx, lo, hi)
    where lo/hi are the metric-value edges of the band."""
    lo = np.percentile(metrics[pool_idx], 100 - ambition_pct - halfwidth)
    hi = np.percentile(metrics[pool_idx], 100 - ambition_pct + halfwidth)
    sel = pool_idx[(metrics[pool_idx] >= lo) & (metrics[pool_idx] <= hi)]
    assert len(sel) > 0, f"empty band at ambition pct {ambition_pct}"
    return sel, float(lo), float(hi)


def band_mean(frac, members, weights=None):
    """Mean normalised trajectory over `members`. weights=None -> unweighted
    (the default; matches the unweighted pooling used for the ranking)."""
    if weights is None:
        return frac[:, members].mean(axis=1)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return frac[:, members] @ w


def _shape_flags(frac_win):
    """(roughness, nonmono) for one normalised trajectory over the window.
    roughness = std of the 2nd difference (catches kinks / steps / spikes).
    nonmono   = total-variation excess = sum|diff| - |net change|; zero for
                any monotone path (rising OR falling), positive only for
                genuine reversals (a dip-then-rebound, a hump)."""
    d = np.diff(frac_win)
    roughness = float(np.std(np.diff(frac_win, 2)))
    nonmono = float(np.sum(np.abs(d)) - abs(frac_win[-1] - frac_win[0]))
    return roughness, nonmono


def neighbourhood_check(frac, tp, metrics, pool_idx, sel_idx, ambition_pct):
    """Is the selected scenario's trajectory SHAPE idiosyncratic relative to
    scenarios within +/- NEIGH_HALFWIDTH_PCT ambition-percentile points? A
    front-loaded vs back-loaded monotone decline is fine (the integral
    metric treats them as equally ambitious); only kinks / artifacts / big
    rebounds are flagged. Returns (final_idx, note); final_idx may be a
    metric-nearest substitute with a clean shape."""
    lo = np.percentile(metrics[pool_idx], 100 - ambition_pct - NEIGH_HALFWIDTH_PCT)
    hi = np.percentile(metrics[pool_idx], 100 - ambition_pct + NEIGH_HALFWIDTH_PCT)
    neigh = pool_idx[(metrics[pool_idx] >= lo) & (metrics[pool_idx] <= hi)]
    if sel_idx not in neigh:
        neigh = np.append(neigh, sel_idx)
    m = (tp >= WINDOW[0] - 1e-6) & (tp <= WINDOW[1] + 1e-6)
    flags = {int(j): _shape_flags(frac[m, j]) for j in neigh}
    rough_med = float(np.median([f[0] for f in flags.values()]))
    nm_med = float(np.median([f[1] for f in flags.values()]))
    rough_thr = ROUGHNESS_OUTLIER_FACTOR * max(rough_med, 1e-6)
    nm_thr = max(NONMONO_OUTLIER_FACTOR * nm_med, NONMONO_FLOOR)

    def clean(j):
        r, nm = flags[int(j)]
        return r <= rough_thr and nm <= nm_thr

    s_rough, s_nm = flags[int(sel_idx)]
    if clean(sel_idx):
        return sel_idx, (f"representative (roughness {s_rough:.4f} / nbhd med {rough_med:.4f}; "
                         f"non-monotonicity {s_nm:.3f} / nbhd med {nm_med:.3f}; n={len(neigh)})")
    cand = sorted((int(j) for j in neigh if clean(j)),
                  key=lambda j: abs(metrics[j] - metrics[sel_idx]))
    reason = (f"roughness {s_rough:.4f} > {rough_thr:.4f}" if s_rough > rough_thr
              else f"non-monotonicity {s_nm:.3f} > {nm_thr:.3f}")
    if not cand:
        return sel_idx, f"NO clean substitute; kept original ({reason})"
    return cand[0], f"SUBSTITUTED ({reason}); replaced with nearest clean-shape neighbour"


# ======================================================================
def runner_ups(metrics, pool_idx, target_metric, n=4):
    """The n pool scenarios closest to target_metric, nearest first.
    Returns list of (idx, metric, |metric - target|)."""
    d = np.abs(metrics[pool_idx] - target_metric)
    order = np.argsort(d)[:n]
    return [(int(pool_idx[k]), float(metrics[pool_idx[k]]), float(d[k])) for k in order]


def build_csv_years():
    ref = pd.read_csv(REF_CSV)
    yrs = ref["year"].to_numpy(float)
    assert abs(yrs[0] - 2026.5) < 1e-6 and abs(yrs[-1] - 2304.5) < 1e-6, "ref CSV year span changed"
    assert np.allclose(np.diff(yrs), 1.0), "ref CSV not annual"
    return yrs


def scenario_frac_on_years(frac_col, tp, csv_years):
    """frac_col: (n_timepoints,) normalised trajectory for one scenario.
    Map onto csv_years (2026.5..2304.5): use the npz value where available
    (which is already post-2100-frozen), then freeze the last value out to
    2304.5."""
    out = np.empty(len(csv_years))
    tp_last = tp[-1]
    frac_last = frac_col[-1]
    for k, y in enumerate(csv_years):
        if y <= tp_last + 1e-6:
            out[k] = frac_col[int(np.argmin(np.abs(tp - y)))]
        else:
            out[k] = frac_last
    return out


# ======================================================================
def main():
    print("=" * 78)
    print("select_n2o_percentile_pathways.py  --  PART 1")
    print("=" * 78)

    tp, names, cats, n2o_npz = load_pool()
    i2026 = int(np.argmin(np.abs(tp - POLICY_START)))
    i2050 = int(np.argmin(np.abs(tp - 2050.5)))
    i2100 = int(np.argmin(np.abs(tp - 2100.5)))
    N = len(names)
    print(f"\nPooled scenarios (complete-species sweep subset), by category:")
    for cat in CATEGORIES:
        print(f"  {cat}: {int(np.sum(cats == cat)):4d}")
    print(f"  TOTAL: {N}")

    # ---- rebuild N2O with corrected anchors; keep legacy for A/B ----
    print(f"\nRe-interpolating {N2O_VAR} from the raw AR6 database "
          f"(ar6_interpolation.py, anchors >= {ari.MIN_ANCHOR_YEAR:.0f}, per-row detected)...")
    raw_rows = load_raw_n2o_rows(names)
    n2o, n_anch, n_sub = build_n2o(raw_rows, tp)                       # corrected
    n2o_leg, _, _ = build_n2o(raw_rows, tp, anchors=ari.LEGACY_DECADE_ANCHORS)
    print(f"  anchors used per scenario: min {n_anch.min()}, median {int(np.median(n_anch))}, "
          f"max {n_anch.max()}  (legacy used 9 for every scenario)")
    print(f"  scenarios with sub-decadal anchors: {int(np.sum(n_sub > 0))}/{N}; "
          f"median sub-decadal anchors where present: "
          f"{int(np.median(n_sub[n_sub > 0])) if np.any(n_sub > 0) else 0}")

    # The legacy rebuild must reproduce the sweep's own npz emissions -- this
    # verifies scenario matching, units (kt->Mt) and the freeze convention
    # before any of the corrected numbers are trusted.
    # Only over POLICY_START..2099.5: before policy start the npz carries
    # RCMIP history and the 2020.5-2025.5 harmonised gap-fill, which are not
    # the scenario's interpolated series and must not be compared here.
    w = (tp >= POLICY_START - 1e-9) & (tp <= 2099.5 + 1e-9)
    scale = np.maximum(np.abs(n2o_npz[w]).max(axis=0), 1e-9)      # per-scenario scale
    dev = np.abs(n2o_leg[w] - n2o_npz[w]) / scale[None, :]
    rel = float(dev.max())
    print(f"  cross-check: legacy rebuild vs sweep npz over {POLICY_START}-2099.5, "
          f"max deviation {rel:.2e} of each scenario's own peak  "
          f"{'OK' if rel < 1e-5 else 'MISMATCH'}")
    assert rel < 1e-5, "legacy rebuild does not reproduce the npz -- matching/units are wrong"

    n0 = n2o[i2026]
    artifact = load_artifact_exclusions(names)
    print(f"\nN2O-artifact exclusion (data/n2o_artifact_exclusions.csv, not re-derived by "
          f"threshold -- see load_artifact_exclusions()) -- {int(np.sum(artifact))} scenario(s):")
    for j in np.where(artifact)[0]:
        print(f"  {cats[j]}  {names[j]:<45s}  N2O(2026.5)={n0[j]:.4f}  "
              f"N2O(2015.5)={n2o[i2026 - 11, j]:.3f}  N2O(2099.5)={n2o[i2100 - 1, j]:.4f}")

    frac = n2o / n0[None, :]                              # (tp, N), 1.0 at 2026.5 by construction
    assert np.allclose(frac[i2026], 1.0), "normalisation broke"
    metrics = integral_metric(frac, tp, WINDOW)           # (N,)

    clean_idx = np.where(~artifact)[0]
    all_idx = np.arange(N)

    # ---- A/B: what the interpolation fix actually changed ----
    n0_leg = n2o_leg[i2026]
    frac_leg = n2o_leg / n0_leg[None, :]
    metrics_leg = integral_metric(frac_leg, tp, WINDOW)
    c = clean_idx
    d_anchor = 100.0 * (n0[c] / n0_leg[c] - 1.0)
    d_metric = metrics[c] - metrics_leg[c]
    print("\nInterpolation fix -- corrected vs legacy decade anchors "
          f"(clean pool n={len(c)}):")
    print(f"  N2O(2026.5) anchor shift %:  median {np.median(d_anchor):+.3f}  "
          f"P5 {np.percentile(d_anchor, 5):+.3f}  P95 {np.percentile(d_anchor, 95):+.3f}  "
          f"worst {d_anchor[np.argmax(np.abs(d_anchor))]:+.3f}   "
          f"(|shift|>5%: {int(np.sum(np.abs(d_anchor) > 5))} scenarios)")
    print(f"  ambition-metric shift:       median {np.median(d_metric):+.3f}  "
          f"P5 {np.percentile(d_metric, 5):+.3f}  P95 {np.percentile(d_metric, 95):+.3f}  "
          f"worst {d_metric[np.argmax(np.abs(d_metric))]:+.3f}   "
          f"(|shift|>1 unit: {int(np.sum(np.abs(d_metric) > 1))} scenarios)")
    rk = lambda v: np.argsort(np.argsort(v))
    pr_new = 100.0 * (rk(metrics[c]) + 0.5) / len(c)
    pr_old = 100.0 * (rk(metrics_leg[c]) + 0.5) / len(c)
    print(f"  ambition-percentile moves >5 pts: {int(np.sum(np.abs(pr_new - pr_old) > 5))}; "
          f">10 pts: {int(np.sum(np.abs(pr_new - pr_old) > 10))}")

    # ---- per-category metric distribution (descriptive supplement) ----
    print("\nMetric distribution by C category (integral of normalised N2O, 2026.5-2100.5;")
    print("window length 74.0 = flat/no-mitigation; lower = more mitigation):")
    print(f"  {'cat':4s} {'n':>4s}  {'median':>8s} {'IQR (25-75)':>18s} {'range (min-max)':>20s}")
    for cat in CATEGORIES:
        mm = metrics[(cats == cat) & (~artifact)]
        print(f"  {cat:4s} {len(mm):4d}  {np.median(mm):8.2f}  "
              f"[{np.percentile(mm, 25):7.2f}, {np.percentile(mm, 75):7.2f}]  "
              f"[{mm.min():8.2f}, {mm.max():8.2f}]")

    # ---- band construction (clean pool + all-scenarios pool for comparison) ----
    def do_bands(pool_idx, label):
        rows = []
        for p in TARGET_AMBITION_PCTILES:
            tgt = np.percentile(metrics[pool_idx], 100 - p)
            mem, lo, hi = band_members(metrics, pool_idx, p)
            mean = band_mean(frac, mem)
            rows.append(dict(pct=p, target=tgt, members=mem, lo=lo, hi=hi, mean=mean,
                             spread=float(metrics[mem].max() - metrics[mem].min())))
        print(f"\nBand means ({label}, pool n={len(pool_idx)}, "
              f"+/-{BAND_HALFWIDTH_PCT:g} ambition-percentile points):")
        for r in rows:
            print(f"  pct{r['pct']:02d} (ambition {r['pct']}th):  n={len(r['members'])} members  "
                  f"target metric={r['target']:.3f}  band=[{r['lo']:.3f}, {r['hi']:.3f}]  "
                  f"spread={r['spread']:.3f}")
            print(f"        frac(2050.5)={r['mean'][i2050]:.4f}  "
                  f"frac(2100.5)={r['mean'][i2100]:.4f}")
        return rows

    rows_clean = do_bands(clean_idx, "artifacts excluded")
    rows_all = do_bands(all_idx, "artifacts INCLUDED")

    # ---- band membership listing ----
    print("\n" + "-" * 78)
    print("BAND MEMBERSHIP (artifacts excluded)")
    print("-" * 78)
    for r in rows_clean:
        print(f"\n  pct{r['pct']:02d}  --  {len(r['members'])} members, "
              f"metric {metrics[r['members']].min():.3f}-{metrics[r['members']].max():.3f}")
        for j in r["members"][np.argsort(metrics[r["members"]])]:
            print(f"      {metrics[j]:7.3f}  f2100 {frac[i2100, j]:.3f}  "
                  f"{cats[j]}  {names[j]}")

    # ---- band-width justification: spread vs adjacent-target spacing ----
    print("\n" + "-" * 78)
    print(f"BAND WIDTH JUSTIFICATION -- is +/-{BAND_HALFWIDTH_PCT:g}pp narrow relative to the")
    print("gaps between adjacent targets? A band whose internal metric spread is a")
    print("large fraction of the nearest gap would blur neighbouring percentiles")
    print("together; a small fraction means the bands stay well separated.")
    print("-" * 78)
    targets = np.array([r["target"] for r in rows_clean])
    gaps = np.abs(np.diff(targets))
    pct_gaps = np.diff(TARGET_AMBITION_PCTILES)
    print("adjacent-target spacing (metric units): " + ", ".join(f"{g:.2f}" for g in gaps))
    print("adjacent-target spacing (percentile pts): "
          + ", ".join(f"{g:d}" for g in pct_gaps))
    print(f"\n  {'pct':>5s} {'n':>4s} {'spread':>8s} {'near gap':>9s} {'ratio':>7s} "
          f"{'pp gap':>7s} {'expect':>7s}")
    wide = []
    for k, r in enumerate(rows_clean):
        cand = []
        if k > 0:
            cand.append((gaps[k - 1], pct_gaps[k - 1]))
        if k < len(gaps):
            cand.append((gaps[k], pct_gaps[k]))
        near, near_pp = min(cand, key=lambda t: t[0])
        ratio = r["spread"] / near
        # If the metric were locally linear in percentile, a band of full width
        # 2*halfwidth pp against a gap of near_pp pp would give exactly this:
        expect = (2 * BAND_HALFWIDTH_PCT) / near_pp
        flag = ""
        if ratio > BAND_SPREAD_WARN_FRAC:
            wide.append((PCT_COLS[k], ratio, expect, int(near_pp)))
            flag = "  <- WIDE"
        print(f"  pct{r['pct']:02d} {len(r['members']):4d} {r['spread']:8.3f} "
              f"{near:9.3f} {ratio:7.3f} {int(near_pp):7d} {expect:7.3f}{flag}")

    # The ratio test above is partly structural: where two targets sit only
    # 5 percentile points apart, a +/-2pp band is 4pp wide, so the ratio is
    # ~0.8 before any distributional effect. The test that actually matters
    # for "do neighbouring percentiles blur together" is whether adjacent
    # bands share members.
    print("\n  adjacent-band membership overlap (the real blur test):")
    any_overlap = False
    for k in range(len(rows_clean) - 1):
        a = set(rows_clean[k]["members"].tolist())
        b = set(rows_clean[k + 1]["members"].tolist())
        n_ov = len(a & b)
        any_overlap |= n_ov > 0
        print(f"    pct{rows_clean[k]['pct']:02d} vs pct{rows_clean[k+1]['pct']:02d}: "
              f"{n_ov} shared member(s) of {len(a)}/{len(b)}"
              + ("  <- OVERLAP" if n_ov else ""))

    if wide:
        print(f"\n  {len(wide)} band(s) exceed the {BAND_SPREAD_WARN_FRAC:.0%} spread/gap "
              f"threshold: "
              + ", ".join(f"{c} ({r:.0%}, structural floor {e:.0%})" for c, r, e, _ in wide))
        print("  Two distinct causes, worth separating:")
        print("   * pct05/pct10 and pct90/pct95 are only 5 percentile points apart, so a")
        print("     +/-2pp (4pp-wide) band is 80% of the gap BEFORE any distributional")
        print("     effect -- the structural floor column. No band width above ~0.75pp can")
        print("     pass the 30% test at those four targets.")
        print("   * the metric distribution is stretched in both tails, so a fixed")
        print("     percentile width spans more metric units there (pct90's band covers")
        print("     2.65 units across 4pp while the pct75->pct90 gap covers 3.60 across")
        print("     15pp).")
        if not any_overlap:
            print("  Decisive point: no two adjacent bands share a single member, so the")
            print("  seven means are built from disjoint scenario sets and the percentiles")
            print("  are not blurred together despite the ratio. The resulting band means")
            print("  are also strictly ordered in the metric (asserted below).")
            print(f"  => +/-{BAND_HALFWIDTH_PCT:g}pp is KEPT.")
            print("  If a narrower window is wanted anyway (measured, not estimated):")
            print("    +/-1.5pp -> 25-26 members per band;  +/-1.0pp -> 16-17;"
                  "  +/-0.75pp -> 12-13.")
            print("  Fewer members means each mean averages over less of the timing")
            print("  freedom, moving back toward the knife-edge arbitrariness that")
            print("  band-averaging exists to remove. Not applied.")
        else:
            print("  Adjacent bands DO share members -- the percentiles are genuinely")
            print(f"  blurred. Recommend narrowing BAND_HALFWIDTH_PCT below "
                  f"{BAND_HALFWIDTH_PCT:g}pp until the overlap is empty.")
    else:
        print(f"\n  OK: every band's internal metric spread is under "
              f"{BAND_SPREAD_WARN_FRAC:.0%} of the nearest")
        print("  adjacent-target gap -- the bands are narrow relative to the spacing and")
        print(f"  +/-{BAND_HALFWIDTH_PCT:g}pp does not blur neighbouring percentiles together.")

    # ---- what band-averaging bought: member f2100 spread vs the mean ----
    print("\nWithin-band frac(2100.5) spread (the timing freedom being averaged out):")
    for k, r in enumerate(rows_clean):
        fm = frac[i2100, r["members"]]
        print(f"  pct{r['pct']:02d}  members span {fm.min():.3f}-{fm.max():.3f} "
              f"(spread {fm.max() - fm.min():.3f})  ->  band mean {r['mean'][i2100]:.3f}")

    # ---- checkpoint table (eyeball the shapes) ----
    chk_years = [2030.5, 2040.5, 2050.5, 2060.5, 2075.5, 2090.5, 2100.5]
    chk_idx = [int(np.argmin(np.abs(tp - y))) for y in chk_years]
    print("\nBand-mean pathways (artifacts excluded) -- fractional N2O at checkpoints:")
    print("   " + "  ".join(f"{c:>5s}" for c in ["pct"] + [f"{int(y)}" for y in chk_years]))
    for r in rows_clean:
        print(f"   {'pct%02d' % r['pct']:>5s}  "
              + "  ".join(f"{r['mean'][k]:5.3f}" for k in chk_idx))

    moved = [PCT_COLS[k] for k in range(len(PCT_COLS))
             if abs(rows_clean[k]["mean"][i2100] - rows_all[k]["mean"][i2100]) > 1e-6]
    print(f"\nArtifact effect on band means (frac(2100.5) differs): "
          f"{'no change' if not moved else 'CHANGED at ' + ', '.join(moved)}")

    # ---- normalisation, freeze-commutation, sign and ordering assertions ----
    means = np.array([r["mean"] for r in rows_clean])          # (7, tp)
    print(f"\nAssertion checks (band means):")

    # every member is exactly 1.0 at 2026.5, so the mean must be
    at2026 = means[:, i2026]
    assert np.allclose(at2026, 1.0, rtol=0, atol=1e-12), (
        f"band mean not 1.0 at 2026.5: {at2026}")
    print(f"  OK: every band mean == 1.0 at 2026.5 "
          f"(max |dev| {np.max(np.abs(at2026 - 1.0)):.2e})")

    # mean-then-freeze vs freeze-then-mean must be identical
    n2o_nofreeze, _, _ = build_n2o(raw_rows, tp, freeze=False)
    frac_nofreeze = n2o_nofreeze / n2o_nofreeze[i2026][None, :]
    worst_commute = 0.0
    for r in rows_clean:
        freeze_then_mean = band_mean(frac, r["members"])                 # members frozen first
        mean_then_freeze = ari.freeze_after(band_mean(frac_nofreeze, r["members"]),
                                            tp, freeze_year=2099.5)
        worst_commute = max(worst_commute,
                            float(np.max(np.abs(freeze_then_mean - mean_then_freeze))))
    assert worst_commute < 1e-12, (
        f"freeze and mean do not commute (max |diff| {worst_commute:.3e})")
    print(f"  OK: freeze-then-mean == mean-then-freeze "
          f"(max |diff| {worst_commute:.2e}) -- freezing is per-member linear, so it commutes")

    f2100 = means[:, i2100]
    print(f"  frac(2100.5) by ambition pct: "
          + ", ".join(f"pct{p:02d}={v:.3f}" for p, v in zip(TARGET_AMBITION_PCTILES, f2100)))
    assert f2100[-1] < f2100[0], (
        f"SIGN CONVENTION INVERTED: pct95 frac(2100.5)={f2100[-1]:.3f} is NOT below "
        f"pct05 frac(2100.5)={f2100[0]:.3f}. Abort.")
    print("  OK: pct95 frac(2100.5) < pct05 frac(2100.5)  (sign convention correct)")
    if not np.all(np.diff(f2100) <= 1e-9):
        bad = [PCT_COLS[k] for k in range(len(f2100) - 1) if f2100[k + 1] > f2100[k] + 1e-9]
        print(f"  NOTE: frac(2100.5) still not monotone across the 7 band means "
              f"(rises at {bad}).")
    else:
        print("  OK: frac(2100.5) MONOTONE non-increasing across the 7 band means")

    # the metric ordering is the one Part 2 must assert on
    band_metrics = integral_metric(means.T, tp, WINDOW)
    print(f"  band-mean integral metric: "
          + ", ".join(f"pct{p:02d}={v:.2f}" for p, v in zip(TARGET_AMBITION_PCTILES, band_metrics)))
    assert np.all(np.diff(band_metrics) < 0), (
        f"band-mean metrics not strictly decreasing with ambition: {band_metrics}")
    print("  OK: integral metric strictly decreasing with ambition percentile")
    print("      -> Part 2's ordering assertion must use THIS, not the 2100 endpoint.")

    # ---- equal-weight (per-category) robustness, recomputed for band means ----
    w = np.zeros(N)
    for cat in CATEGORIES:
        mask = (cats == cat) & (~artifact)
        w[mask] = 1.0 / np.sum(mask) / len(CATEGORIES)
    print("\nEqual-category-weight robustness, recomputed for BAND MEANS:")
    print("  band edges from weighted percentiles; members averaged with the same")
    print("  per-category weights (AR6 is unbalanced -- C3 alone is 213 scenarios).")
    print(f"  {'pct':>5s} {'tgt(scen-wt)':>13s} {'tgt(eq-wt)':>11s} {'d':>7s}   "
          f"{'n(sw)':>6s} {'n(ew)':>6s}   {'f2100(sw)':>10s} {'f2100(ew)':>10s} {'d':>7s}")
    ew_big = []
    for k, p in enumerate(TARGET_AMBITION_PCTILES):
        tgt_sw = rows_clean[k]["target"]
        tgt_ew = weighted_percentile(metrics[clean_idx], w[clean_idx], 100 - p)
        lo_ew = weighted_percentile(metrics[clean_idx], w[clean_idx], 100 - p - BAND_HALFWIDTH_PCT)
        hi_ew = weighted_percentile(metrics[clean_idx], w[clean_idx], 100 - p + BAND_HALFWIDTH_PCT)
        mem_ew = clean_idx[(metrics[clean_idx] >= lo_ew) & (metrics[clean_idx] <= hi_ew)]
        mean_ew = band_mean(frac, mem_ew, weights=w[mem_ew])
        f_sw = rows_clean[k]["mean"][i2100]
        f_ew = float(mean_ew[i2100])
        if abs(f_sw - f_ew) > 0.05:
            ew_big.append(PCT_COLS[k])
        print(f"  pct{p:02d} {tgt_sw:13.2f} {tgt_ew:11.2f} {tgt_ew - tgt_sw:+7.2f}   "
              f"{len(rows_clean[k]['members']):6d} {len(mem_ew):6d}   "
              f"{f_sw:10.3f} {f_ew:10.3f} {f_ew - f_sw:+7.3f}")
    print(f"  => 2100 fraction moves by >0.05 at: "
          f"{', '.join(ew_big) if ew_big else 'none -- band means robust to the weighting choice'}")

    # ---- write CSV (from the clean band means) ----
    csv_years = build_csv_years()
    out = pd.DataFrame({"year": csv_years})
    for k, col in enumerate(PCT_COLS):
        series = scenario_frac_on_years(rows_clean[k]["mean"], tp, csv_years)
        assert abs(series[0] - 1.0) < 1e-12, f"{col}: not 1.0 at 2026.5"
        out[col] = series
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")
    print(f"\nWrote {OUT_CSV}")
    print(f"  columns: {list(out.columns)}   rows: {len(out)}   "
          f"year {out['year'].iloc[0]} -> {out['year'].iloc[-1]}")
    print("  frac at 2026.5 / 2050.5 / 2100.5 / 2300.5:")
    for col in PCT_COLS:
        v = out[col].to_numpy()
        y = out["year"].to_numpy()
        g = lambda yr: v[int(np.argmin(np.abs(y - yr)))]
        print(f"    {col}: {g(2026.5):.4f} / {g(2050.5):.4f} / {g(2100.5):.4f} / {g(2300.5):.4f}")

    # format parity with the reference CSV
    ref = pd.read_csv(REF_CSV)
    print(f"\nFormat parity vs {os.path.basename(REF_CSV)}: "
          f"year col matches: {np.allclose(ref['year'], out['year'])}; "
          f"rows {len(ref)} vs {len(out)}")

    # how the empirical range compares to the dropped invented arms
    ry = ref["year"].to_numpy(float)
    amb = ref["ambitious_feasible"].to_numpy(float)
    rec = ref["recent_trend"].to_numpy(float)
    g = lambda arr, yr: arr[int(np.argmin(np.abs(ry - yr)))]
    amb_2100 = g(amb, 2100.5) / g(amb, 2026.5)
    rec_2100 = g(rec, 2100.5) / g(rec, 2026.5)
    kc = int(np.argmin(np.abs(out["year"].to_numpy(float) - 2100.5)))
    print(f"\nEmpirical percentile range vs the dropped invented arms (fractional N2O at 2100.5):")
    print(f"  empirical  pct05 {out['pct05'].iloc[kc]:.3f} ... pct95 {out['pct95'].iloc[kc]:.3f}")
    print(f"  invented   ambitious_feasible {amb_2100:.3f}   recent_trend/increasing {rec_2100:.3f}")

    print("\n" + "=" * 78)
    print("PART 1 DONE -- eyeball the selected pathways above before Part 2.")
    print("=" * 78)


if __name__ == "__main__":
    main()
