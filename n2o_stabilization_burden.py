"""
n2o_stabilization_burden.py -- STEP 3: how much CO2 removal residual N2O forces,
and what share of the stabilization burden it carries.

Three quantities, all anchored at each scenario's own net-zero-GHG year t0,
all computed PAIRED per (scenario, config) column and only then summarised --
never a difference of medians.

  Q1              R_additional    CO2 removal needed ON TOP of what the
                                   scenario already does, to hold
                                   temperature at or below T* = T(t0).
                                                              [GtCO2/yr]
  Q2              N2O's share     the same solve with residual N2O
                   of Q1          zeroed at t0; the difference is the
                                   part of the stabilization burden
                                   attributable to N2O.              [%]
  removal_burden   N2O-attributable CO2 removal per year required to
                   deployed         cancel the warming caused by a
                   removal          scenario's residual N2O emissions:
                                   of the removal the scenario ALREADY
                                   deploys, how much is doing N2O's work
                                   -- same counterfactual, but targeting
                                   the scenario's own temperature path
                                   rather than a flat line.  [GtCO2/yr]

INTERIM SCOPE -- 2100 ONLY
    The sweep this reads was run with NEGATIVE_CO2_POST2100='clip_all', which
    zeroes net-negative CO2 from 2100.5 rather than freezing it. Post-2100
    horizons would therefore measure "the scenario's own removal switched off
    at 2100", not "N2O accumulating". 2150/2200 are deliberately NOT reported.
    t0 sits mostly 2073-2093, so the post-net-zero window here is only ~10-30
    years against N2O's ~110-yr lifetime: expect modest magnitudes that will
    grow substantially once the full-freeze run opens up longer horizons.

--------------------------------------------------------------------------
HOW THE TEMPERATURE TARGET BECOMES A REMOVAL -- AND WHY Q1/Q2 AND REMOVAL BURDEN DIFFER
--------------------------------------------------------------------------
Q1/Q2 target a CONSTANT temperature (T1 = T* for t > t0). For a constant
target the EBM inversion collapses to a forward integration -- no
deconvolution, no regularisation, no noise amplification. Pinning dT1/dt = 0
in the surface layer equation

    C1 dT1/dt = F - kappa1*T1 - epsilon*kappa2*(T1 - T2)

and rearranging gives the required forcing directly:

    F(t) = kappa1*T* + epsilon*kappa2*(T* - T2(t))

with layers 2 and 3 marched forward normally. That is the whole inversion.

Removal burden needs NO EBM inversion at all. It matches one world's temperature to
another's rather than to an absolute level. The EBM is deterministic: same
parameters, same state at t0, same forcing after t0 => same temperature after
t0. So targeting F_counterfactual = F_factual delivers equal temperature
without ever needing to know what that temperature is. VERIFIED, not assumed
-- see EBM_STATE_MATCH below.

DETERMINISTIC TARGET
    The sweep ran stochastic_run=True. The target EBM integration here is run
    WITHOUT the stochastic term: CDR cannot and should not chase internal
    variability -- 0.1 K of wobble is 200-400 GtCO2, and removal acts over
    decades, not years. This is the same principle as the local-quadratic T*,
    applied to the whole target path rather than just its anchor. For removal burden the
    noise largely cancels anyway, since both arms share config and seed.

THE MEINSHAUSEN N2O COUPLING DOES **NOT** CANCEL HERE
    F_CO2 = (alpha_p + c1*sqrt(N2O)) * ln(C/C0) * scale
    In n2o_cdr_offset.py the concurrent-N2O term cancels because its CDR arm
    keeps the ar6 N2O pathway (that file's header says so explicitly). Here
    N2O is precisely what differs between the two worlds, so it does NOT
    cancel: CO2 forcing must be evaluated against EACH WORLD'S OWN N2O
    concentration. That cancellation assumption is deliberately not inherited.
    (The ADDITIVE ghg_forcing_offset does still cancel -- it is built from
    BASELINE concentrations, so it is a per-config constant in both worlds.)

CONFIG 590715 IS EXCLUDED -- AND WHY THAT IS *NOT* A DATA-QUALITY PROBLEM
    One config of 841 is not bit-identical between the two runs before t0
    (max |dT| 0.48 K, in all 69 C1 scenarios). It diverges from 1750 --
    BEFORE any emissions difference exists -- so it is not the N2O cut. It is
    a stochastic realisation that differs between two separate FaIR
    invocations.

    WHAT THIS DOES AND DOES NOT AFFECT. It can only bite when comparing arms
    that were run in DIFFERENT FaIR calls. The percentile sweep runs all ten
    arms inside ONE call per scenario, so every within-sweep comparison --
    Figure 2, the CDR work in n2o_cdr_offset.py, the percentile arms against
    each other -- is unaffected. This surfaced here solely because the
    counterfactual arm was, by design, run separately from ar6 to avoid
    regenerating the completed n2opct_ output. It is a property of the
    comparison, not of the ensemble member: nothing is wrong with config
    590715's climate parameters and it should NOT be dropped from other work.

    STRUCTURAL FIX, NOT A WORKAROUND. In the planned full re-run (the one that
    switches NEGATIVE_CO2_POST2100 to a full freeze) the counterfactual goes in
    as an ELEVENTH arm alongside the other ten, inside the same FaIR call. The
    divergence then cannot occur, and this exclusion becomes unnecessary --
    delete EXCLUDED_CONFIG_IDS at that point rather than carrying it forward.

    WHAT IS ACTUALLY DIFFERENT ABOUT IT (checked, since a stiff config would
    misbehave silently once it is inside the same call and can no longer
    announce itself this way):
      * NOT numerically stiff. Its discrete EBM eigenvalue ratio is 5.06 --
        the 4th percentile of the ensemble, i.e. among the BEST-conditioned
        members (ensemble median 1.4e3, max 3.7e7). max|eigenvalue| 0.9977 < 1,
        stable. Ten of eleven clim_* parameters sit between the 5th and 96th
        percentile.
      * ONE near-extreme parameter: clim_sigma_eta = 0.0517, the SECOND
        smallest of 841 (ensemble median 0.89, 5-95% 0.32-1.89) -- ~17x below
        median. sigma_eta is the stochastic forcing amplitude, which is
        suggestive given the divergence is in the stochastic realisation.
      * BUT that association does not survive scrutiny: the config with the
        SMALLEST sigma_eta (0.0168) does NOT diverge. So a small sigma_eta is
        not sufficient, and no confirmed mechanism is claimed here. Row
        position 308 -> seed 1355763 + 399*308 = 1478655.
    Bottom line: not stiff, so no reason to expect it to misbehave once it is
    inside a single call; the exclusion is specific to this cross-call pairing.


--------------------------------------------------------------------------
!! KNOWN ISSUE -- THE Q1/Q2 SOLVE IS NOT YET TRUSTWORTHY (2026-09-09) !!
--------------------------------------------------------------------------
The verification layer below PASSES (EBM self-check exact to 0.0; removal burden
shared-state premise verified; round-trip gate passes on trend and sigma).
Removal burden also looks healthy: its Gauss-Newton fit residual is ~3.9 ppm.

Q1/Q2 are NOT converged and their numbers must not be reported:
  * Gauss-Newton fit residual reaches ~183 ppm against a 0.03 ppm tolerance
    (cdr.GN_TOL_PPM), including on columns flagged as binding.
  * The resulting median R_additional comes out NEGATIVE (-0.67 GtCO2/yr),
    which is impossible for a binding column -- removal is >= 0 by definition.
  * The binding criterion is also suspect: the local-quadratic T* evaluates
    ABOVE the saved point value at t0 (2.025 vs 1.950 K for the first C1
    scenario), so the target sits above the actual temperature and the
    constraint should NOT bind there -- yet the mask reports ~91% binding.
    The dF-sign diagnostic and the T-vs-T* mask disagree, so at least one of
    them is wrong.

Separately and NOT a regression: the exact nonlinear carbon-cycle forward
reproduces the saved concentration to ~3.1 ppm, not the ~1e-13 quoted in
n2o_cdr_offset.py. That quote refers to its live-FaIR self-check with FaIR's
internal raw temperature; when driven from the SAVED 1850-1900 anomaly the
same file documents a 0.6-0.7% alpha error, which is what ~3.1 ppm is. It is
identical (3.138 vs 3.124 ppm) on the OLD n2o_calibrated_ files that
n2o_cdr_offset.py was validated against, so it predates this work. It sets a
floor on achievable accuracy but does not explain a 183 ppm failure.

NEXT STEPS: reconcile the two binding criteria, then re-check GN convergence
on a single known-binding column before trusting any aggregate.
--------------------------------------------------------------------------
"""
import os
import numpy as np
import pandas as pd

import n2o_cdr_offset as cdr          # reuse the verified carbon-cycle inversion

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
OUT_DIR = os.path.join(FOLDERNAME, "outputs")
T0_CSV = os.path.join(FOLDERNAME, "data", "n2o_netzero_t0.csv")
CALIB_CSV = cdr.CALIB_CSV

AR6_PREFIX = "n2opct_calibrated_{cat}_ar6_raw.npz"
CF_PREFIX = "n2onz_calibrated_{cat}_netzero_zeroN2O_raw.npz"
CATEGORIES = [f"C{i}" for i in range(1, 9)]

REPORT_YEARS = [2100]                 # interim: 2100 only, see docstring
TSTAR_HALFWIDTH = 10                  # local quadratic over t0 +/- 10 yr
EXCLUDED_CONFIG_IDS = [590715]        # see docstring
PPM_FLOOR_FLAG = cdr.CO2_REF          # 277.15: forcing formula switches branch
PPM_HARD_CLIP = 150.0                 # cdr.invert_co2_forcing's Newton clip

# Gauss-Newton convergence tolerance, in ppm.
# cdr.GN_TOL_PPM is 0.03 ppm, but the exact nonlinear carbon-cycle forward
# reproduces the SAVED concentrations only to ~3.1 ppm when driven from the
# 1850-1900 anomaly rather than FaIR's internal raw temperature (a documented
# 0.6-0.7% alpha error in n2o_cdr_offset.py; measured identically, 3.138 vs
# 3.124 ppm, on the older n2o_calibrated_ files that file was validated
# against). Asking the solver to converge ~100x tighter than the model's own
# accuracy is asking it to chase structure that is not there.
# 1.0 ppm is used instead: ~3x inside the model floor, so the solve is not the
# limiting error, but not so tight that it iterates on noise below the model's
# resolution. 1 ppm ~ 7.8 GtCO2 airborne, so residuals are also reported in
# GtCO2-equivalent terms rather than ppm alone.
GN_TOL_PPM = 1.0

# Materiality threshold for "temperature exceeds T*", in K.
# The +/-10 yr local-quadratic smoother removes most but not all of the
# stochastic variability, leaving ~0.01 K of residual wobble. Judging binding
# at a zero threshold counts that residue as a real overshoot: it reported 89%
# of columns binding while the dF-sign diagnostic said 32%, and the smoothed
# ensemble-mean temperature demonstrably PEAKS AT t0 with a median overshoot of
# just +0.012 K. 0.05 K is used instead -- above the smoother's residual noise,
# well below the 0.1-0.3 K excursions that represent genuine post-t0 warming in
# the high-ECS tail. Removal cannot chase 0.01 K anyway: 0.1 K is 200-400 GtCO2.
BIND_THRESHOLD_K = 0.05
CARBON_FORWARD_FLOOR_PPM = 3.1
PPM_TO_GTCO2 = 1.0 / cdr.CPE_CO2      # ~7.8 GtCO2 airborne per ppm


def savgol_quadratic(t, y, half=TSTAR_HALFWIDTH):
    """Local quadratic smoother -- the SAME estimator as local_quadratic_at,
    applied at every point instead of only at t0.

    Needed because binding must be judged on the FORCED trend, not on the
    stochastic realisation: comparing a noisy T against a smoothed T* lets
    random +/-0.1 K excursions read as binding. y may be (nT,) or (nT, B).
    Edges fall back to the nearest interior fit.
    """
    y = np.asarray(y, dtype=float)
    n = len(t)
    out = np.empty_like(y)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo < 3:
            out[i] = y[i]
            continue
        tt = t[lo:hi] - t[i]
        A = np.vstack([np.ones_like(tt), tt, tt ** 2]).T
        coef, *_ = np.linalg.lstsq(A, y[lo:hi], rcond=None)
        out[i] = coef[0]
    return out


# ======================================================================
# EBM
# ======================================================================
def ebm_matrices(row):
    """Exact FaIR discrete-time EBM operator for one config.

    Uses fair.energy_balance_model.EnergyBalanceModel so the discretisation
    is FaIR's own, not a re-derivation. Returns (Ad, bd) with state
    x = [forcing-autocorrelation, T1, T2, T3] and
        x_{t+1} = Ad @ x_t + bd * F_t     (deterministic; no stochastic term)
    """
    from fair.energy_balance_model import EnergyBalanceModel
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[row["clim_c1"], row["clim_c2"], row["clim_c3"]],
        ocean_heat_transfer=[row["clim_kappa1"], row["clim_kappa2"], row["clim_kappa3"]],
        deep_ocean_efficacy=row["clim_epsilon"],
        gamma_autocorrelation=row["clim_gamma"],
        sigma_eta=row["clim_sigma_eta"],
        sigma_xi=row["clim_sigma_xi"],
        forcing_4co2=row["clim_F_4xCO2"],
        stochastic_run=False,
        seed=None,
        timestep=1,
        n_timesteps=1,
    )
    return np.asarray(ebm.eb_matrix_d), np.asarray(ebm.forcing_vector_d)


def ebm_forward(F, Ad, bd):
    """Deterministic EBM integration. F (nT,) forcing on timebounds.
    Returns x (nT, 4): [gamma-state, T1, T2, T3]."""
    n = len(F)
    x = np.zeros((n, 4))
    for i in range(1, n):
        x[i] = Ad @ x[i - 1] + bd * F[i - 1]
    return x


def ebm_forward_batch(F, Ad, bd):
    """Vectorised over configs. F (nT, B); Ad (B,4,4); bd (B,4).
    Returns x (nT, B, 4)."""
    nT, B = F.shape
    x = np.zeros((nT, B, 4))
    for i in range(1, nT):
        x[i] = np.einsum("bij,bj->bi", Ad, x[i - 1]) + bd * F[i - 1][:, None]
    return x


def required_forcing_constant_T(Tstar, x_t0, Ad, bd, n_steps, row):
    """Forcing path that HOLDS T1 at Tstar, by forward integration.

    Pinning dT1/dt = 0 in  C1 dT1/dt = F - kappa1*T1 - eps*kappa2*(T1 - T2)
    gives   F(t) = kappa1*Tstar + eps*kappa2*(Tstar - T2(t)),
    with layers 2 and 3 marched forward normally. No inversion, no
    regularisation.

    x_t0 : (4,) state at t0.  Returns F (n_steps,) and the T2/T3 paths.
    """
    k1 = row["clim_kappa1"]
    k2 = row["clim_kappa2"]
    k3 = row["clim_kappa3"]
    c2 = row["clim_c2"]
    c3 = row["clim_c3"]
    eps = row["clim_epsilon"]

    T2 = np.empty(n_steps)
    T3 = np.empty(n_steps)
    F = np.empty(n_steps)
    t2, t3 = x_t0[2], x_t0[3]
    for i in range(n_steps):
        T2[i], T3[i] = t2, t3
        F[i] = k1 * Tstar + eps * k2 * (Tstar - t2)
        # layers 2 and 3 march forward normally, with T1 pinned at Tstar
        dt2 = (k2 * (Tstar - t2) - k3 * (t2 - t3)) / c2
        dt3 = (k3 * (t2 - t3)) / c3
        t2, t3 = t2 + dt2, t3 + dt3
    return F, T2, T3


def local_quadratic_at(t, y, t0, half=TSTAR_HALFWIDTH):
    """Value at t0 of a quadratic least-squares fit over t0 +/- half.

    Not a plain centred mean: the sweep is stochastic so a single-year value
    is partly noise, but a flat mean undershoots at a turning point and t0
    often sits near peak warming where curvature is largest. Window matches
    AR6's 20-year averaging convention for warming levels.
    y may be (nT,) or (nT, B) -- fitted column-wise.
    """
    m = (t >= t0 - half) & (t <= t0 + half)
    tt = t[m] - t0
    A = np.vstack([np.ones_like(tt), tt, tt ** 2]).T
    coef, *_ = np.linalg.lstsq(A, np.asarray(y)[m], rcond=None)
    return coef[0]          # value at tt = 0, i.e. at t0


# ======================================================================
def load_pair(cat):
    ar = np.load(os.path.join(RAW_DIR, AR6_PREFIX.format(cat=cat)), allow_pickle=True)
    cf = np.load(os.path.join(RAW_DIR, CF_PREFIX.format(cat=cat)), allow_pickle=True)
    assert list(ar["config_ids"]) == list(cf["config_ids"]), f"{cat}: config order differs"
    assert np.array_equal(ar["timebounds"], cf["timebounds"]), f"{cat}: timebounds differ"
    return ar, cf


def config_mask(config_ids):
    """Drop EXCLUDED_CONFIG_IDS (see docstring)."""
    ids = np.asarray([int(c) for c in config_ids])
    keep = ~np.isin(ids, EXCLUDED_CONFIG_IDS)
    return keep, ids


# ======================================================================
# GATE: the EBM implementation and parameters are right
# ======================================================================
def ebm_roundtrip_gate(cat, n_configs=24, verbose=True):
    """Integrate the deterministic EBM forward from SAVED forcing_total and
    compare with SAVED layer-0 temperature.

    Only layer 0 is saved by the sweep, so the deep layers have to be
    recovered this way -- and that same integration is the gate. The sweep
    ran stochastic_run=True while this integration is deterministic, so the
    residual is NOT expected to be zero: it is expected to be the internal
    variability, i.e. zero-mean, trendless, and of order the configs' own
    sigma. A parameter or discretisation error would instead show up as a
    growing or biased residual, which is what this checks.
    """
    ar, _ = load_pair(cat)
    tb = ar["timebounds"].astype(float)
    keep, ids = config_mask(ar["config_ids"])
    dfc = pd.read_csv(CALIB_CSV, index_col=0)
    sel = np.linspace(0, keep.sum() - 1, n_configs).astype(int)
    cidx = np.where(keep)[0][sel]
    js = 0                                     # first scenario suffices
    rows = []
    for c in cidx:
        row = dfc.loc[int(ids[c])]
        Ad, bd = ebm_matrices(row)
        F = ar["forcing_total"][:, js, c].astype(float)
        x = ebm_forward(F, Ad, bd)
        Tdet = x[:, 1]
        Tsav = ar["temperature"][:, js, c].astype(float)
        m = tb >= 1850
        resid = Tsav[m] - Tdet[m]
        # trend of the residual over the full period, degC/century
        p = np.polyfit(tb[m] - tb[m].mean(), resid, 1)[0] * 100.0
        rows.append(dict(config=int(ids[c]), mean=resid.mean(), sd=resid.std(),
                         trend=p, sigma_eta=row["clim_sigma_eta"],
                         sigma_xi=row["clim_sigma_xi"],
                         maxabs=np.abs(resid).max()))
    r = pd.DataFrame(rows)
    # The sweep is stochastic and the EBM integrates that noise, so the
    # residual is a RED (integrated) process. A red residual has no reason to
    # have a small time-mean -- it wanders -- so testing its mean tests the
    # random walk, not the model. What a parameter or discretisation error
    # would produce is systematic DRIFT, and what internal variability should
    # produce is a magnitude consistent with each config's own sigma. Those
    # are the two things tested.
    sigma_scale = r["sd"] / np.sqrt(r["sigma_eta"] ** 2 + r["sigma_xi"] ** 2)
    ok = (np.abs(r["trend"]).max() < 0.05) and (sigma_scale.max() < 1.0)
    if verbose:
        print(f"\n  EBM round-trip gate ({cat}, {n_configs} configs, deterministic vs saved):")
        print(f"    residual mean   : median {r['mean'].median():+.4f} K, "
              f"max |.| {np.abs(r['mean']).max():.4f}")
        print(f"    residual sd     : median {r['sd'].median():.4f} K "
              f"(internal variability, expected non-zero)")
        print(f"    residual trend  : max |.| {np.abs(r['trend']).max():.4f} K/century "
              f"(< 0.05 required -- a parameter error would drift)")
        print(f"    residual sd / config sigma: max {sigma_scale.max():.3f} "
              f"(< 1.0 required -- residual must not exceed internal variability)")
        print(f"    NOTE residual mean is NOT tested: the residual is an integrated")
        print(f"         (red) noise process, so its time-mean is a random walk.")
        print(f"    GATE {'PASSED' if ok else 'FAILED'}")
    return ok, r


def ebm_selfcheck():
    """My stepping == FaIR's own EBM.run(), exactly, on a deterministic run.
    Pure code check, independent of any saved output."""
    from fair.energy_balance_model import EnergyBalanceModel
    dfc = pd.read_csv(CALIB_CSV, index_col=0)
    row = dfc.iloc[0]
    n = 300
    F = 2.0 * (1.0 - np.exp(-np.arange(n) / 60.0))
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[row["clim_c1"], row["clim_c2"], row["clim_c3"]],
        ocean_heat_transfer=[row["clim_kappa1"], row["clim_kappa2"], row["clim_kappa3"]],
        deep_ocean_efficacy=row["clim_epsilon"],
        gamma_autocorrelation=row["clim_gamma"],
        sigma_eta=row["clim_sigma_eta"], sigma_xi=row["clim_sigma_xi"],
        forcing_4co2=row["clim_F_4xCO2"],
        stochastic_run=False, seed=None, timestep=1, n_timesteps=n,
    )
    ebm.add_forcing(F, timestep=1)
    ebm.run()
    mine = ebm_forward(F, np.asarray(ebm.eb_matrix_d), np.asarray(ebm.forcing_vector_d))
    d = float(np.max(np.abs(mine[:, 1] - np.asarray(ebm.temperature)[:, 0])))
    print(f"  EBM self-check (my stepping vs FaIR EnergyBalanceModel.run): "
          f"max |dT| {d:.3e} K  {'OK' if d < 1e-10 else 'FAIL'}")
    return d < 1e-10


def ebm_state_match_check(cat, verbose=True):
    """Removal burden's premise: the two arms share EBM state at t0, so matching forcing
    matches temperature without inverting anything. Verified, not assumed."""
    ar, cf = load_pair(cat)
    tb = ar["timebounds"].astype(float)
    t0df = pd.read_csv(T0_CSV).set_index("scenario")
    cf_ids = [str(s) for s in cf["scenario_ids"]]
    pos = {str(s): i for i, s in enumerate(ar["scenario_ids"])}
    keep, ids = config_mask(ar["config_ids"])
    worst = 0.0
    for k, name in enumerate(cf_ids):
        j = pos[name]
        t0 = float(t0df.loc[name, "t0_sustained"])
        m = tb < t0 - 1e-9
        worst = max(worst, float(np.max(np.abs(
            cf["temperature"][m][:, k, keep] - ar["temperature"][m][:, j, keep]))))
    # The saved arrays are float32, so "identical" can only mean identical to
    # float32 storage precision: eps * |T| ~ 1.2e-7 * 2 K ~ 2.4e-7 K. Demanding
    # exactly 0.0 tests the storage format, not the physics.
    tol = 4.0 * np.finfo(np.float32).eps * 2.0
    ok = worst <= tol
    if verbose:
        print(f"  removal burden shared-state check ({cat}, {int(keep.sum())} configs, "
              f"{len(cf_ids)} scenarios): max |dT| pre-t0 = {worst:.3e} K "
              f"(tol {tol:.1e}, float32 storage)  "
              f"{'OK -> premise holds' if ok else 'FAIL'}")
    return ok, worst



# ======================================================================
# THE SOLVE
# ======================================================================
def _co2_forcing(conc_co2, conc_n2o, scale):
    """Meinshausen CO2 ERF evaluated against THIS WORLD'S OWN N2O (see
    docstring: the concurrent-N2O coupling term does not cancel here)."""
    return cdr.meinshausen_co2_erf(conc_co2, conc_n2o, scale)


def solve_category(cat, report_years=REPORT_YEARS, verbose=True, do_q1q2=True,
                   only_reached=False, truncate_at_report=True):
    """Q1/Q2/removal burden for one category, paired per (scenario, config) column.

    truncate_at_report=True (INTERIM DEFAULT) ends BOTH the removal control-
    point basis AND the Gauss-Newton fitting/residual window at
    max(report_years)+0.5 (i.e. 2100.5). We only report 2100, and removal
    placed after 2100 cannot change the 2100 answer, so letting the
    2100-2300 concentration mismatch and its knots participate in the solve
    is pure contamination (it also drags the smoothness prior). Set this
    False for the freeze re-run when 2150/2200 are reported -- the basis and
    window then run to the end of the horizon again.

    do_q1q2=False skips the Q1/Q2 Gauss-Newton carbon-cycle solves (the
    flat-temperature-target "Approach A" that the docstring's KNOWN ISSUE
    block flags as not converged and not to be reported). The binding
    diagnostic and the Q1/Q2 forcing->ppm inversion still run (cheap); only
    the expensive per-column GN carbon-cycle solve is skipped, so the row's
    R_additional / R_cf / share_pct come back as zeros/NaN. Removal burden (Approach B)
    is unaffected. This roughly thirds the runtime.

    only_reached=True additionally skips the removal burden GN solve for scenarios whose
    t0 is the non-net-zero FALLBACK (2099.5). Reporting removal burden at the 2100
    horizon needs a real pre-2100 post-t0 window; with t0 pinned at 2099.5
    the removal-basis solve spans 2099.5-2300 and the 2100 knot value is a
    regularisation artifact of the 200-yr trajectory fit (empirically:
    Removal burden ~ 2-12 GtCO2/yr while paired dT(2100) ~ 0.001 K; C7/C8 also diverge
    outright, GN fit residual up to ~1.8e4 ppm). Those rows come back with
    removal_burden_abs = 0 and reached_netzero = False; the binding diagnostic is still
    recorded for every scenario.
    """
    tags_gn = ("Q1", "Q2", "removal_burden") if do_q1q2 else ("removal_burden",)
    ar, cf = load_pair(cat)
    tb = ar["timebounds"].astype(float)
    tp = ar["timepoints"].astype(float)
    keep, ids = config_mask(ar["config_ids"])
    cfg_ids = ids[keep]
    dfc = pd.read_csv(CALIB_CSV, index_col=0).loc[[int(c) for c in cfg_ids]]
    P_all = cdr.carbon_params(dfc)
    scale_co2 = dfc["fscale_CO2"].values.astype(float) * cdr.TROP_ADJ_CO2
    Ad_all = np.stack([ebm_matrices(dfc.iloc[i])[0] for i in range(len(dfc))])
    bd_all = np.stack([ebm_matrices(dfc.iloc[i])[1] for i in range(len(dfc))])

    t0df = pd.read_csv(T0_CSV).set_index("scenario")
    cf_names = [str(x) for x in cf["scenario_ids"]]
    pos = {str(x): i for i, x in enumerate(ar["scenario_ids"])}
    B = int(keep.sum())

    # interim-window truncation: last timepoint / timebound the solve is
    # allowed to see (see truncate_at_report in the docstring).
    yr_end = max(report_years)
    if truncate_at_report:
        i1_tp_win = int(np.argmin(np.abs(tp - (yr_end + 0.5))))
        i1_tb_win = int(np.argmin(np.abs(tb - (yr_end + 0.5))))
    else:
        i1_tp_win, i1_tb_win = len(tp) - 1, len(tb) - 1

    # 1850-1900 baseline for the iirf temperature term, matching n2o_cdr_offset
    base_m = (tb >= 1850) & (tb <= 1900)

    rows = []
    binding_diag = []
    for k, name in enumerate(cf_names):
        j = pos[name]
        t0 = float(t0df.loc[name, "t0_sustained"])
        reached = bool(t0df.loc[name, "reached_netzero"])
        i0_tb = int(np.argmin(np.abs(tb - t0)))
        i0_tp = int(np.argmin(np.abs(tp - t0)))

        T_ar = ar["temperature"][:, j, keep].astype(float)
        T_cf = cf["temperature"][:, k, keep].astype(float)
        F_ar = ar["forcing_total"][:, j, keep].astype(float)
        F_cf = cf["forcing_total"][:, k, keep].astype(float)
        C_ar = ar["concentration_CO2"][:, j, keep].astype(float)
        C_cf = cf["concentration_CO2"][:, k, keep].astype(float)
        N_ar = ar["concentration_N2O"][:, j, keep].astype(float)
        N_cf = cf["concentration_N2O"][:, k, keep].astype(float)
        E = (ar["co2_ffi"][:, j, keep] + ar["co2_afolu"][:, j, keep]).astype(float)

        base = T_ar[base_m].mean(axis=0)
        Tstar = local_quadratic_at(tb, T_ar, t0) - base      # anomaly, (B,)

        n_post = len(tb) - i0_tb
        # deep-layer state at t0, from the deterministic round-trip integration
        x_ar = ebm_forward_batch(F_ar, Ad_all, bd_all)       # (nTb, B, 4)

        # ---- required forcing to hold T1 at Tstar, per config ----
        F_req = np.empty((n_post, B))
        for b in range(B):
            r = dfc.iloc[b]
            F_req[:, b], _, _ = required_forcing_constant_T(
                Tstar[b] + base[b], x_ar[i0_tb, b], Ad_all[b], bd_all[b], n_post, r)

        # ---- WHERE DOES THE CONSTRAINT ACTUALLY BIND? ----
        # "at or below T*": where temperature would stay at or under T*
        # without intervention, R_additional is ZERO, not negative, and the
        # solver must NOT be run -- asking "what removal reaches T*" when the
        # world is already heading below T* is an ill-posed target. It returns
        # negative removal and Gauss-Newton diverges on it.
        #
        # Binding is judged on the FORCED TREND, not the stochastic
        # realisation. An earlier version compared the raw saved T against the
        # smoothed T*, which let +/-0.1 K internal variability read as
        # binding; it reported ~91% binding while the dF-sign diagnostic said
        # the constraint did not bind at all. Both quantities are now smoothed
        # with the same local-quadratic estimator used for T* itself, and the
        # two criteria are cross-checked against each other per column.
        yr_max = max(report_years)
        i_yr_tb = int(np.argmin(np.abs(tb - (yr_max + 0.5))))
        win = slice(i0_tb, i_yr_tb + 1)

        T_ar_anom = T_ar - base[None, :]
        T_smooth = savgol_quadratic(tb, T_ar_anom)
        binds_T = (T_smooth[win] > Tstar[None, :] + BIND_THRESHOLD_K).any(axis=0)

        # dF-sign criterion: dF < 0 means forcing must FALL, i.e. the world is
        # above T* and the constraint binds. F_req is already smooth (built
        # from T* through the deterministic EBM), so only the actual forcing
        # needs smoothing for a like-for-like comparison.
        F_ar_smooth = savgol_quadratic(tb, F_ar)
        dF_smooth = F_req[: i_yr_tb + 1 - i0_tb] - F_ar_smooth[win]
        binds_dF = (dF_smooth < 0.0).any(axis=0)

        binds = binds_T & binds_dF          # agree-to-bind; disagreements reported
        overshoot = (T_smooth[win] - Tstar[None, :]).max(axis=0)
        n_disagree = int((binds_T != binds_dF).sum())

        binding_diag.append(dict(scenario=name, reached=reached, B=B,
                                 n_bind_T=int(binds_T.sum()),
                                 n_bind_dF=int(binds_dF.sum()),
                                 n_bind=int(binds.sum()), n_disagree=n_disagree,
                                 overshoot_med=float(np.median(overshoot)),
                                 overshoot_p90=float(np.percentile(overshoot, 90))))

        out = {}
        for tag, (Ffac, Cw, Nw, Ttarget_is_flat) in {
            "Q1": (F_ar, C_ar, N_ar, True),
            "Q2": (F_cf, C_cf, N_cf, True),
            "removal_burden": (F_cf, C_cf, N_cf, False),
        }.items():
            if Ttarget_is_flat:
                dF = F_req - Ffac[i0_tb:]                   # <0 where forcing must fall
            else:
                dF = F_ar[i0_tb:] - F_cf[i0_tb:]            # removal burden: match ar6's forcing
            f_now = _co2_forcing(Cw[i0_tb:], Nw[i0_tb:], scale_co2[None, :])
            target_erf = f_now + dF
            C_target = np.array(Cw, copy=True)
            guess = np.clip(Cw[i0_tb:], 160.0, 5000.0)
            Ct, resid = cdr.invert_co2_forcing(target_erf, Nw[i0_tb:],
                                               scale_co2[None, :], guess)
            C_target[i0_tb:] = Ct
            Ct_win = Ct[: i1_tb_win - i0_tb + 1]          # only within the report window
            out[tag] = dict(C_target=C_target, dF=dF, newton_resid=resid,
                            n_below_ref=int((Ct_win < PPM_FLOOR_FLAG).any(axis=0).sum()),
                            n_hard_clip=int((Ct_win <= PPM_HARD_CLIP + 1e-9).any(axis=0).sum()))

        # ---- carbon-cycle solve, iirf temperature term pinned at T* ----
        T_for_cc = np.repeat(base[None, :], len(tp), axis=0) * 0.0
        T_anom = 0.5 * (T_ar[:-1] + T_ar[1:]) - base[None, :]
        T_for_cc[:i0_tp] = T_anom[:i0_tp]
        T_for_cc[i0_tp:] = Tstar[None, :]        # held at T*, not the drifting T

        patt_years = tp[i0_tp:i1_tp_win + 1]             # t0 .. report year only
        Bm, knots = cdr.hat_basis(patt_years)
        Dk = cdr._second_difference_matrix(Bm.shape[1])
        DktDk = Dk.T @ Dk
        patt = np.zeros((i1_tp_win + 1, Bm.shape[1]))    # timepoints 0 .. report year
        patt[i0_tp:] = Bm

        for tag in ("Q1", "Q2", "removal_burden"):
            if tag not in tags_gn or (only_reached and not reached):
                out[tag]["removal"] = np.zeros((len(tp), B))
                out[tag]["fit_ppm"] = np.zeros(B)
                out[tag]["solved_cols"] = np.arange(0)
                continue
            # Q1/Q2 solve only the binding columns; removal burden always solves (it
            # matches one world to another, so it is never "non-binding").
            cols = np.where(binds)[0] if tag in ("Q1", "Q2") else np.arange(B)
            if len(cols) == 0:
                # non-binding everywhere: R_additional is 0 by definition and
                # the solver is deliberately not run (see the binding block).
                out[tag]["removal"] = np.zeros((len(tp), B))
                out[tag]["fit_ppm"] = np.zeros(B)
                out[tag]["solved_cols"] = cols
                continue
            Ct = out[tag]["C_target"]
            rem = np.zeros((len(tp), B))
            fit = np.zeros(B)
            for lo in range(0, len(cols), cdr.CONFIG_CHUNK):
                cc = cols[lo:lo + cdr.CONFIG_CHUNK]
                Pb = {kk: vv[cc] for kk, vv in P_all.items()}
                _saved_tol = cdr.GN_TOL_PPM
                cdr.GN_TOL_PPM = GN_TOL_PPM   # see GN_TOL_PPM above: 0.03 ppm
                try:                          # is far inside the model's own floor
                    # Arrays truncated to the report window: E/T to timepoint
                    # i1_tp_win, C_target to timebound i1_tp_win+1. _gauss_newton_block
                    # reads nT from E_blk, so this ends both its residual window
                    # and its removal update at the report year -- nothing after
                    # 2100 enters the solve.
                    r, f, _, _ = cdr._gauss_newton_block(
                        E[:i1_tp_win + 1, cc], T_for_cc[:i1_tp_win + 1, cc],
                        Ct[:i1_tp_win + 2, cc], Pb,
                        i0_tp, patt, Bm, DktDk, cdr.TIKHONOV_MU)
                finally:
                    cdr.GN_TOL_PPM = _saved_tol
                rem[:i1_tp_win + 1, cc] = r
                fit[cc] = f
            out[tag]["removal"] = rem
            out[tag]["fit_ppm"] = fit
            out[tag]["solved_cols"] = cols

        for yr in report_years:
            iy = int(np.argmin(np.abs(tp - (yr + 0.5))))
            # "at or below": the constraint binds only where forcing must FALL
            bind = binds
            r1 = np.where(bind, -out["Q1"]["removal"][iy], 0.0)   # GtCO2/yr, >=0
            r2 = np.where(bind, -out["Q2"]["removal"][iy], 0.0)
            r3 = np.abs(out["removal_burden"]["removal"][iy])
            with np.errstate(divide="ignore", invalid="ignore"):
                share = np.where(r1 > 1e-9, 100.0 * (r1 - r2) / r1, np.nan)
            rows.append(dict(
                category=cat, scenario=name, year=yr, reached_netzero=reached, t0=t0,
                R_additional=r1, R_cf=r2, share_pct=share, removal_burden_abs=r3, binding=bind,
                removal_burden_full=out["removal_burden"]["removal"],
                fit_ppm=(out["Q1"]["fit_ppm"][out["Q1"]["solved_cols"]]
                         if len(out["Q1"]["solved_cols"]) else np.zeros(1)),
                fit_ppm_removal_burden=out["removal_burden"]["fit_ppm"],
                n_below_ref=out["Q1"]["n_below_ref"] + out["Q2"]["n_below_ref"],
                n_hard_clip=out["Q1"]["n_hard_clip"] + out["Q2"]["n_hard_clip"],
                # removal burden (Approach B) has its own ppm-target inversion, so its
                # sub-277 / 150-clip flags are separate from Q1/Q2's above.
                n_below_ref_removal_burden=out["removal_burden"]["n_below_ref"],
                n_hard_clip_removal_burden=out["removal_burden"]["n_hard_clip"],
            ))
        if verbose and k % 20 == 0:
            print(f"    {cat} {k + 1}/{len(cf_names)} solved", flush=True)
    return rows, B, pd.DataFrame(binding_diag)


def summarise(rows, B):
    """Median and 16-84% of the PAIRED per-column values (never a difference
    of medians -- the differencing happened per column inside solve_category)."""
    recs = []
    for grp_name, sel in (("all", lambda r: True),
                          ("net-zero", lambda r: r["reached_netzero"]),
                          ("non-net-zero", lambda r: not r["reached_netzero"])):
        sub = [r for r in rows if sel(r)]
        if not sub:
            continue
        for yr in sorted({r["year"] for r in sub}):
            ss = [r for r in sub if r["year"] == yr]
            r1 = np.concatenate([r["R_additional"] for r in ss])
            r3 = np.concatenate([r["removal_burden_abs"] for r in ss])
            sh = np.concatenate([r["share_pct"] for r in ss])
            sh = sh[np.isfinite(sh)]
            bind = np.concatenate([r["binding"] for r in ss])
            recs.append(dict(group=grp_name, year=yr, n_scen=len(ss), n_col=len(r1),
                             bind_frac=100.0 * bind.mean(),
                             R_med=np.median(r1), R_16=np.percentile(r1, 16),
                             R_84=np.percentile(r1, 84),
                             share_med=np.median(sh) if sh.size else np.nan,
                             share_16=np.percentile(sh, 16) if sh.size else np.nan,
                             share_84=np.percentile(sh, 84) if sh.size else np.nan,
                             removal_burden_med=np.median(r3), removal_burden_16=np.percentile(r3, 16),
                             removal_burden_84=np.percentile(r3, 84),
                             below_ref=sum(r["n_below_ref"] for r in ss),
                             hard_clip=sum(r["n_hard_clip"] for r in ss),
                             below_ref_removal_burden=sum(r.get("n_below_ref_removal_burden", 0) for r in ss),
                             hard_clip_removal_burden=sum(r.get("n_hard_clip_removal_burden", 0) for r in ss),
                             fit_max=max(float(np.max(r["fit_ppm"])) for r in ss),
                             fit_max_removal_burden=max(float(np.max(r["fit_ppm_removal_burden"])) for r in ss),
                             fit_med_removal_burden=float(np.median(np.concatenate(
                                 [np.ravel(r["fit_ppm_removal_burden"]) for r in ss])))))
    return pd.DataFrame(recs)



# ======================================================================
# FORWARD-FaIR VALIDATION GATE for REMOVAL BURDEN
# ======================================================================
# Same pattern as n2o_cdr_offset.py: spawn a fresh process, import the sweep
# module for the category, restrict it to one scenario + a config subset
# spanning ECS, INJECT the derived removal into the CO2 FFI channel, run real
# FaIR, and check the resulting temperature against the target.
#
# For removal burden the target is the ar6 arm's own temperature path: the counterfactual
# world (N2O zeroed at t0) plus the derived CO2 adjustment should reproduce
# the factual temperature. Everything up to here is an internal solve against
# a linearised operator; this is the only step that asks real FaIR whether the
# answer is right.
HANDOFF_DIR = os.path.join(FOLDERNAME, "raw_output", "_validate_removal_burden")


def stratified_by_ecs(config_ids, n):
    """Config subset spanning the ensemble's ECS range, low to high.
    ECS is not a calibration column, so it is derived from the EBM's own
    emergent parameters rather than approximated by F_4xCO2/kappa1."""
    from fair.energy_balance_model import EnergyBalanceModel
    dfc = pd.read_csv(CALIB_CSV, index_col=0).loc[[int(c) for c in config_ids]]
    ecs = []
    for i in range(len(dfc)):
        r = dfc.iloc[i]
        e = EnergyBalanceModel(
            ocean_heat_capacity=[r["clim_c1"], r["clim_c2"], r["clim_c3"]],
            ocean_heat_transfer=[r["clim_kappa1"], r["clim_kappa2"], r["clim_kappa3"]],
            deep_ocean_efficacy=r["clim_epsilon"], gamma_autocorrelation=r["clim_gamma"],
            sigma_eta=r["clim_sigma_eta"], sigma_xi=r["clim_sigma_xi"],
            forcing_4co2=r["clim_F_4xCO2"], stochastic_run=False, seed=None,
            timestep=1, n_timesteps=1)
        e.emergent_parameters()
        ecs.append(float(e.ecs))
    ecs = np.asarray(ecs)
    order = np.argsort(ecs)
    pick = order[np.linspace(0, len(order) - 1, n).astype(int)]
    return np.asarray([int(c) for c in np.asarray(config_ids)[pick]]), ecs[pick]


def _worker_validate_removal_burden(io_path):
    """Runs in a fresh process. Injects the removal burden into CO2 FFI of the
    counterfactual arm and returns the resulting temperature."""
    import sys, gc
    io = dict(np.load(io_path, allow_pickle=True))
    os.environ["WAE_SCENARIO_CATEGORY"] = str(io["category"])
    os.environ["WAE_GENERATE_FIGURES"] = "0"
    sys.argv = ["n2o_stab_worker"]
    import N2O_netzero_counterfactual as m

    want = str(io["scenario_name"])
    sub = [int(c) for c in io["config_ids"]]
    removal = io["removal_ffi"].astype(float)          # (nTp, n_sub)
    m.df_calibrated = m.df_calibrated.loc[sub]
    si = list(m.c6_scenario_names).index(want)

    captured = {}
    _orig = m.FAIR.run

    def _run(self, *a, **k):
        for sname in self.scenarios:
            if sname.endswith(f"_{m.NETZERO_CF_POLICY}"):
                cur = self.emissions.loc[dict(scenario=sname, specie="CO2 FFI")].values
                self.emissions.loc[dict(scenario=sname, specie="CO2 FFI")] = cur + removal
        r = _orig(self, progress=False)
        captured["f"] = self
        return r

    m.FAIR.run = _run
    results, timebounds, timepoints, cfgs = m.process_c6_batch(si, si + 1, time_end=2300)
    m.FAIR.run = _orig
    out = dict(
        timebounds=np.asarray(timebounds, np.float32),
        config_ids=np.asarray([str(c) for c in sub]),
        temperature_anom=np.asarray(results[m.NETZERO_CF_POLICY]["temp"], np.float32),
    )
    captured["f"] = None
    del results
    gc.collect()
    np.savez_compressed(io_path.replace(".in.npz", ".out.npz"), **out)


def validate_removal_burden(cat="C1", n_scen=2, n_cfg=12, verbose=True):
    """Gate: does the derived removal burden actually reproduce the ar6 temperature
    when run through real FaIR?"""
    import subprocess, sys
    os.makedirs(HANDOFF_DIR, exist_ok=True)
    ar, cf = load_pair(cat)
    tb = ar["timebounds"].astype(float)
    keep, ids = config_mask(ar["config_ids"])
    t0df = pd.read_csv(T0_CSV).set_index("scenario")
    names = [str(x) for x in cf["scenario_ids"]][:n_scen]
    sub_ids, sub_ecs = stratified_by_ecs(ids[keep], n_cfg)
    if verbose:
        print(f"\n  removal burden FORWARD-FaIR VALIDATION ({cat}, {n_scen} scenarios, "

              f"{n_cfg} configs, ECS {sub_ecs.min():.2f}-{sub_ecs.max():.2f} K)")

    rows, full = [], solve_category(cat, verbose=False)
    allrows = full[0]
    for name in names:
        rec = [r for r in allrows if r["scenario"] == name][0]
        keep_idx = np.where(keep)[0]
        colpos = [int(np.where(ids[keep] == c)[0][0]) for c in sub_ids]
        rem = rec["removal_burden_full"][:, colpos] if "removal_burden_full" in rec else None
        if rem is None:
            print("    (removal not carried on the row; re-run solve_category with keep_removal=True)")
            return None
        io = os.path.join(HANDOFF_DIR, f"removal_burden_{cat}_{name}.in.npz")
        np.savez_compressed(io, category=cat, scenario_name=name,
                            config_ids=np.asarray(sub_ids), removal_ffi=rem)
        subprocess.run([sys.executable, "-c",
                        "import n2o_stabilization_burden as m,sys;"
                        f"m._worker_validate_removal_burden(r'{io}')"], check=True)
        o = dict(np.load(io.replace(".in.npz", ".out.npz"), allow_pickle=True))
        Tgot = o["temperature_anom"].astype(float)
        j = {str(x): i for i, x in enumerate(ar["scenario_ids"])}[name]
        Tar = ar["temperature"][:, j, :][:, [np.where(ids == c)[0][0] for c in sub_ids]].astype(float)
        bm = (tb >= 1850) & (tb <= 1900)
        Ttar = Tar - Tar[bm].mean(axis=0)[None, :]
        t0 = float(t0df.loc[name, "t0_sustained"])
        w = (tb >= t0) & (tb <= 2100.5)
        resid = np.abs(Tgot[w] - Ttar[w])
        rows.append(dict(scenario=name, t0=t0,
                         med=float(np.median(resid)), p95=float(np.percentile(resid, 95)),
                         mx=float(resid.max()),
                         pk=float(np.median(np.abs(Ttar[w] - Ttar[w][0])).max() or 1.0)))
        if verbose:
            print(f"    {name[:44]:<44} |dT| median {rows[-1]['med']:.4f} K, "
                  f"95th {rows[-1]['p95']:.4f}, max {rows[-1]['mx']:.4f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 78)
    print("n2o_stabilization_burden.py -- verification layer")
    print("=" * 78)
    ebm_selfcheck()
    ebm_state_match_check("C1")
    ebm_roundtrip_gate("C1")
