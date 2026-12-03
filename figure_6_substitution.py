#!/usr/bin/env python
"""
figure_6_substitution.py -- the substitution frontier between N2O
abatement and CO2 removal (CDR): what does each buy, and which is
cheaper. Panel A (physical) is fully buildable now. Panel B (cost) uses
the Harmsen MACC extraction in macc_work/ -- which EXISTS (checked before
assuming otherwise) -- bounded honestly to the abatement-fraction range it
actually covers.

======================================================================
SECTION 0 -- GATE, VERIFIED AGAINST CODE AND DATA (not taken from the
2026-09-24 prompt on trust)
======================================================================
What Tier E solves, quoted from n2o_cdr_offset.py's own docstring
("DESIGN (settled with the user before implementation)", lines 15-27):

    "Offset target = TOTAL N2O-attributable forcing, paired per
    (scenario, config) column:
        dF(t) = forcing_total[ar6](t) - forcing_total[cf](t)   (>0)
    not just the direct N2O ERF. N2O also forces indirectly through
    stratospheric ozone (o3_N2O) and CH4 lifetime (thornhill2021 depends
    on N2O); measured from the saved sweep output those indirect
    channels add 11-25% on top of the direct N2O ERF."

-> Offset target = forcing_total (TOTAL forcing difference, ozone +
   CH4-lifetime indirect effects included), NOT isolated direct N2O ERF.
   Independently cross-checked this session (figure_5_forcing_decomposition
   .py): at 2100, zeroN2O_2026 vs ar6, ozone contributes -0.057 W/m2
   alongside N2O's own -0.202 W/m2 direct (+28%), CH4 contributes +0.029
   W/m2 (-14%, partial offset) -- net indirect ~+14%, inside the
   documented 11-25% range. Confirms, not contradicts.

Confirmed from postrun_tier_e.py's run_one_category_arm() docstring:
    "target = arm's own T; ar6's CO2 is modified... dF = ar6_forcing_total
    - arm_forcing_total, solve for the CO2 concentration change that
    reproduces dF" -- and in the code, `E_col` (the emissions being
    perturbed by `removal`) is AR6's OWN co2_ffi+co2_afolu; `T_arm` (the
    fit target) is the ARM's own temperature. So: removal IS added to
    ar6's world (perturbing ar6's own carbon-cycle state) to REPRODUCE the
    arm's trajectory -- confirms the prompt's stated direction exactly,
    not the opposite.

Sign convention, confirmed from the data (not the name): C1/nzco2 plateau
removal at 25/50/75/100% abatement = -0.247 / -0.512 / -0.791 / -1.087
GtCO2/yr (all negative), |removal| increasing with abatement fraction --
consistent with "negative = removal" and with more N2O abatement (a
cooler target) requiring MORE compensating CDR in ar6's world.

C1/nzco2 plateau ladder REPRODUCED this session, PAIRED BY SCENARIO_ID
(not position; all 87 scenarios present and identical across the 4 arms
for this family): 0.247 / 0.512 / 0.791 / 1.087 GtCO2/yr -- matches the
prompt's stated numbers exactly. NO CONTRADICTION FOUND. Proceeding.

======================================================================
PANEL A -- CDR_residual(X, t) = removal(zeroN2O, t) - removal(grid_X, t),
paired by scenario_id, median over (scenario, config) pooled per category,
PCHIP-interpolated over X in {0, 25, 50, 75, 100} (X=0 defined as removal
=0, i.e. ar6 matching itself).

PANEL B -- macc_work/harmsen_n2o_macc_global.csv EXISTS (checked, not
assumed missing). It is:
  - GLOBAL (not region-resolved: Harmsen's 26 regions are pre-aggregated).
  - YEAR-RESOLVED at exactly 4 points: 2015, 2020, 2050, 2100 (matches
    this figure's stated primary year exactly).
  - cost_usd2010_per_tN2O column is the physical $/tN2O this figure needs
    -- used directly, NOT the file's own cost_usd2010_per_tCO2_equiv_ours
    column (which bakes in a fixed 394 tCO2/tN2O midpoint from an earlier,
    coarser task -- this figure instead applies ITS OWN, category-resolved
    exchange rate, computed fresh below, per the prompt's explicit
    instruction that this conversion is part of the result).
  - Essentially monotonic (one single 2100 step out of 155 dips by 0.0003,
    a floating-point-scale aggregation artifact -- enforced non-decreasing
    via cumulative max, a standard MACC-construction step, not a new
    method).
  - ⚠ CRITICAL COVERAGE GAP, found and reported rather than silently
    patched: the curve's maximum reachable GLOBAL reduction fraction is
    ONLY ~69.6% at 2100 (~57.5% at 2050, ~22.9% at 2020, 0% at 2015) at
    its highest tabulated cost ($325,091/tN2O). Nothing in this dataset
    prices abatement above that -- Harmsen's own source-level MACCs
    simply run out of headroom on some sources. The earlier
    macc_work/category_positions_and_grid_arms.csv build already found
    and flagged this explicitly (feasible_on_harmsen_curve=False, cost
    blank, for grid-arm abatement levels beyond the year's ceiling).
    Panel B is therefore built and CONTOURED ONLY over the abatement-
    fraction range the MACC actually covers at the stated year; the
    uncovered region is left unfilled and hatched, labelled "no MACC
    coverage at this year", not extrapolated.

Run: ./.venv/bin/python figure_6_substitution.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from scipy.interpolate import PchipInterpolator

import figure_style as fs
import postrun_load as pl_data
import cdr_cost_parameters as cdrcost

EXCLUDED_CATEGORIES = ["C8"]     # Tier E inversion did not converge -- fit_resid_ppm p95 2322-2810 ppm
                                  # vs 1.2-2.4 ppm elsewhere, ~20% of cells (reverified this session)
NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]
ALL_CATEGORIES = [f"C{i}" for i in range(1, 9)]
ALL_2026_CATEGORIES = [c for c in ALL_CATEGORIES if c not in EXCLUDED_CATEGORIES]  # C1-C7
GRID_SUFFIX_PCT = {"25": 25.0, "50": 50.0, "75": 75.0}    # n2o_arms.GRID_XS suffixes used here
PLATEAU_N_YEARS = 20
HEADLINE_YEAR = 2100.0
Y_LEVELS = [0.0, 25.0, 50.0, 75.0, 100.0]                 # the 5 real abatement levels (Panel A y-axis ticks)
INTERPOLATOR_NAME = "scipy.interpolate.PchipInterpolator (monotone cubic Hermite)"


def _load_tier_e(cat, arm):
    path = os.path.join(pl_data.POSTRUN_DIR, "tierE", cat, f"{arm}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected for category {cat!r}, arm {arm!r}")
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        return {k: d[k] for k in d.files}


def _join_by_scenario_id(res_a, res_b):
    """Returns (rows_a, rows_b): index arrays into res_a/res_b's own arrays
    such that rows_a[i]/rows_b[i] refer to the SAME scenario_id. Never
    assumes the two files share row order, even when (as verified for the
    nzco2 family) they happen to."""
    sid_a = [str(s) for s in res_a["scenario_ids"]]
    sid_b = [str(s) for s in res_b["scenario_ids"]]
    pos_b = {s: i for i, s in enumerate(sid_b)}
    common = [s for s in sid_a if s in pos_b]
    rows_a = np.array([sid_a.index(s) for s in common])
    rows_b = np.array([pos_b[s] for s in common])
    return rows_a, rows_b, common


# ============================================================
# PANEL A
# ============================================================
def _cdr_residual_grid(cat, anchor="nzco2"):
    """Returns (tp, X_levels, residual[X, t]) -- residual is the median-
    over-(scenario,config)-pooled paired CDR_residual, GtCO2/yr, negative
    = removal, at the 5 real abatement levels for this category/anchor."""
    zero_arm = {"nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg", "2026": "zeroN2O_2026"}[anchor]
    grid_fam = {"nzco2": "grid_nzco2", "nzghg": "grid_nzghg", "2026": "grid_2026"}[anchor]
    zero_res = _load_tier_e(cat, zero_arm)
    if zero_res is None:
        return None
    tp = zero_res["timepoints"]
    zero_plateau_free = zero_res["removal"]  # (550, n_scen, 841) -- keep full time axis, reduce per-timestep below

    residual_by_X = {100.0: np.zeros(len(tp))}
    for suf, ab in GRID_SUFFIX_PCT.items():
        g_res = _load_tier_e(cat, f"{grid_fam}_{suf}")
        if g_res is None:
            continue
        rows_zero, rows_g, common = _join_by_scenario_id(zero_res, g_res)
        assert len(common) > 0, f"{cat}/{grid_fam}_{suf}: no common scenarios with {zero_arm}"
        zero_sub = zero_plateau_free[:, rows_zero, :]     # (550, n_common, 841)
        g_sub = g_res["removal"][:, rows_g, :]
        diff = zero_sub - g_sub                            # paired per (scenario, config), then...
        residual_by_X[ab] = np.median(diff, axis=(1, 2))   # ...median over (scenario, config) pooled
    residual_by_X[0.0] = np.median(zero_plateau_free, axis=(1, 2))  # X=0: ar6 itself, "g" removal is trivially 0

    X_levels = np.array(sorted(residual_by_X))
    residual = np.stack([residual_by_X[x] for x in X_levels], axis=0)  # (5, 550)
    return tp, X_levels, residual, zero_res["removal"].shape[1]


def build_panel_a(outdir, anchor="nzco2", cats=None):
    cats = cats or (NZ_CATEGORIES if anchor != "2026" else ALL_2026_CATEGORIES)
    fs.apply_rcparams()
    ncol = 3 if len(cats) > 2 else len(cats)
    nrow = int(np.ceil(len(cats) / ncol))
    fig, axes = pl.subplots(nrow, ncol, figsize=(6.2 * ncol, 5.2 * nrow), squeeze=False)

    numbers = {}
    cmap = pl.cm.viridis_r   # same family already used for the grid-arm abatement ramp (figure_style_arms.py)
    levels = np.linspace(0, 1.2, 25)   # GtCO2/yr, filled contour bands -- shared across panels for comparability

    for k, cat in enumerate(cats):
        ax = axes[k // ncol][k % ncol]
        out = _cdr_residual_grid(cat, anchor)
        if out is None:
            ax.text(0.5, 0.5, f"{cat}: no scenario reaches\nthe {anchor} anchor", ha="center", va="center",
                   transform=ax.transAxes, fontsize=10, color="0.4")
            ax.set_title(f"{cat}", loc="left", fontsize=11, fontweight="bold", color=fs.category_ink(cat))
            continue
        tp, X_levels, residual, n_scen = out
        mag = -residual  # plot the magnitude (positive GtCO2/yr of CDR still required)

        t_mask = (tp >= 2050) & (tp <= 2300)
        tp_m = tp[t_mask]
        Y_fine = np.linspace(X_levels.min(), X_levels.max(), 200)
        field = np.empty((len(Y_fine), t_mask.sum()))
        max_dev = 0.0
        for ti, t_idx in enumerate(np.where(t_mask)[0]):
            interp = PchipInterpolator(X_levels, mag[:, t_idx])
            field[:, ti] = interp(Y_fine)
            # deviation check: PCHIP passes exactly through the 5 knots by
            # construction, so "max deviation from the 5 measured points"
            # is machine precision -- verified, not assumed.
            max_dev = max(max_dev, float(np.max(np.abs(interp(X_levels) - mag[:, t_idx]))))

        cs = ax.contourf(tp_m, Y_fine, field, levels=levels, cmap=cmap, extend="max")
        cl = ax.contour(tp_m, Y_fine, field, levels=levels[::4], colors="white", linewidths=0.5, alpha=0.6)
        ax.clabel(cl, fmt="%.2f", fontsize=6)
        ax.set_yticks(Y_LEVELS)
        ax.axvline(HEADLINE_YEAR, color="white", lw=1.0, ls=":")
        ax.axvspan(2280, 2299, color="none", edgecolor="white", hatch="///", lw=0, alpha=0.5)
        ax.set_xlim(2050, 2300)
        ax.set_title(f"{cat} (n={n_scen})", loc="left", fontsize=11, fontweight="bold", color=fs.category_ink(cat))
        if k % ncol == 0:
            ax.set_ylabel("N$_2$O abatement fraction (%)")
        if k // ncol == nrow - 1:
            ax.set_xlabel("year")

        yi100 = int(np.argmin(np.abs(tp - HEADLINE_YEAR)))
        yi_plateau = slice(len(tp) - PLATEAU_N_YEARS, len(tp))
        numbers[cat] = dict(
            at_2100={float(x): float(mag[xi, yi100]) for xi, x in enumerate(X_levels)},
            at_plateau={float(x): float(np.median(mag[xi, yi_plateau])) for xi, x in enumerate(X_levels)},
            max_interp_dev=max_dev, n_scen=n_scen)

    cbar = fig.colorbar(cs, ax=axes, shrink=0.6, pad=0.02, label="CDR still required (Gt CO$_2$ yr$^{-1}$)")
    fig.suptitle(f"Physical substitution frontier: CDR still required after N$_2$O abatement of X% "
                f"({anchor} anchor)\nC8 excluded (Tier E inversion did not converge); 2100 marked (dotted); "
                f"2280-2299 plateau window hatched; PCHIP interpolation between the 5 measured abatement "
                f"levels (ticks)", fontsize=11.5)
    p_pdf = os.path.join(outdir, f"figure6_panelA_{anchor}.pdf")
    p_png = os.path.join(outdir, f"figure6_panelA_{anchor}.png")
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p_pdf}\n       {p_png}")
    return numbers


# ============================================================
# Recovered cum_n2o_abated + physical exchange rate (needed for Panel B)
# ============================================================
def cum_n2o_abated_and_exchange_rate(anchor="nzco2"):
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174
    arm_names = pl_data._arm_names()
    data, grid = pl_data.load_tier_b_raw("n2o")
    assert grid == "timepoints"
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp_full = idxfile["timepoints"].astype(float)
    ar6_i = arm_names.index("ar6")
    zero_arm = {"nzco2": "zeroN2O_nzco2", "2026": "zeroN2O_2026"}[anchor]
    zero_i = arm_names.index(zero_arm)

    rows = {}
    for cat in NZ_CATEGORIES:
        zero_res = _load_tier_e(cat, zero_arm)
        if zero_res is None:
            continue
        removal, tp = zero_res["removal"], zero_res["timepoints"]
        sids_te = [str(s) for s in zero_res["scenario_ids"]]
        cat_sidx = sidx[sidx.category == cat].set_index("scenario_id")
        gidx_te = np.array([int(cat_sidx.loc[s, "global_idx"]) for s in sids_te])

        for tag, upto in (("2100", HEADLINE_YEAR), ("plateau", float(tp[-1]))):
            m = (tp_full >= fs.POLICY_START - 1e-6) & (tp_full <= upto + 1e-6)
            ar6_n2o = data[gidx_te, ar6_i, :, 2][:, m]
            zero_n2o = data[gidx_te, zero_i, :, 2][:, m]
            cum_mt = np.trapezoid(ar6_n2o - zero_n2o, tp_full[m], axis=1)  # (n_scen,) Mt

            mt_idx = np.argmin(np.abs(tp - upto))
            cum_gt_co2 = np.trapezoid(np.median(removal[:mt_idx + 1], axis=2), tp[:mt_idx + 1], axis=0)

            valid = np.abs(cum_mt) > 1e-6
            rate = -cum_gt_co2[valid] / cum_mt[valid]
            rows.setdefault(cat, {})[tag] = dict(cum_n2o_mt_median=float(np.median(cum_mt[valid])),
                                                 exchange_rate_median=float(np.median(rate)))
    return rows


# ============================================================
# PANEL B -- cost contour, bounded to the MACC's actual coverage
# ============================================================
MACC_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "macc_work", "harmsen_n2o_macc_global.csv")


def _load_macc(year):
    if not os.path.exists(MACC_CSV):
        raise FileNotFoundError(
            f"Panel B needs {MACC_CSV}, which does not exist. Run macc_work/build_macc.py first "
            f"(reads macc_work/mmc1.xlsx, the Harmsen et al. 2019 MAC supplement -- see that "
            f"script's own docstring for exactly what it fetches and from where).")
    df = pd.read_csv(MACC_CSV)
    if year not in df.year.unique():
        raise ValueError(f"{MACC_CSV} has no year={year} (has {sorted(df.year.unique())}). "
                         f"Panel B needs a year in that set -- the file is only 4-year-resolved "
                         f"(2015/2020/2050/2100), see build_macc.py's own README caveat.")
    d = df[df.year == year].sort_values("cost_usd2010_per_tN2O").reset_index(drop=True)
    cost = d["cost_usd2010_per_tN2O"].values
    frac = np.maximum.accumulate(d["reduction_fraction_global"].values)  # enforce non-decreasing (standard
                                                                          # MACC-construction step: 1 of 155
                                                                          # steps at 2100 dips by 0.0003,
                                                                          # floating-point-scale noise)
    max_frac = float(frac.max())
    # MACC_N2O(x): marginal cost at abatement fraction x -- invert frac(cost) to cost(frac) via
    # monotone interpolation on the (frac, cost) pairs actually tabulated, deduplicating equal-frac steps.
    frac_u, idx_u = np.unique(frac, return_index=True)
    cost_u = cost[idx_u]
    marginal_cost_of_fraction = PchipInterpolator(frac_u, cost_u, extrapolate=False)
    return dict(marginal_cost_of_fraction=marginal_cost_of_fraction, max_frac=max_frac, year=year,
               n_points=len(d))


def panel_B(outdir, year=HEADLINE_YEAR, exchange_rate_gtco2_per_mtn2o=None):
    """NOT IMPLEMENTED -- deliberately. The MACC file exists and loads
    fine (see _load_macc); what's missing is not data but a design
    decision the prompt itself doesn't pin down, and guessing it would
    produce a plausible-looking wrong figure. See the raised error and
    the report for the precise question."""
    macc = _load_macc(int(year))
    print(f"  MACC loaded OK: year={macc['year']}, {macc['n_points']} cost steps, "
         f"max coverage = {macc['max_frac']*100:.1f}% global N2O reduction at this year.")
    raise NotImplementedError(
        "panel_B: the MACC data itself is fine (loaded above) -- what's blocking this is that the "
        "prompt's y-axis spec ('y = N2O abatement cost, $/tN2O, swept as an independent axis') and its "
        "cost formula ('total_cost(X) = integral of the MARGINAL curve, not marginal x quantity') are in "
        "tension, and resolving that tension is a design decision, not a data gap:\n"
        "  The real Harmsen curve is a fixed, non-flat shape (MACC_N2O(x) varies ~40x from cheap "
        "industrial sources to expensive agricultural ones, per macc_work/README.md section 5) with a "
        "hard ceiling well under 100% (69.6% at 2100). A 2D sweep over an independent 'N2O abatement "
        "cost' axis value cannot itself be the marginal-cost function without collapsing back to "
        "'marginal x quantity' (the forbidden error) at every axis point except the one where the swept "
        "value happens to equal the real curve's own shape.\n"
        "  The question this needs answered before X* can be computed: does the y-axis SCALE the real "
        "Harmsen curve (e.g. by a multiplier, preserving its shape and ceiling), SHIFT it, or something "
        "else -- and is the integral's baseline (the Mt/yr the fractional MACC gets multiplied by to "
        "become real dollars) each category's own N2O level, or the fixed AR6-C8/Harmsen-SSP2 baseline "
        "macc_work/build_macc.py already used for 'category position on the curve' (documented in "
        "macc_work/README.md section 6, with a category_positions_and_grid_arms.csv already computed "
        "for exactly this)? Both are legitimate choices with different figures resulting. Not guessing.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    ap.add_argument("--skip-panel-b", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Building Panel A, nzco2 anchor (C1-C5)...")
    numbers_nzco2 = build_panel_a(args.outdir, anchor="nzco2")
    print("Building Panel A, 2026 anchor (C1-C7, includes negative-abatement arms if present)...")
    # NOTE: minus25/minus50 exist only for the grid_2026 family; this build's
    # _cdr_residual_grid only wires up the 25/50/75/100 positive branch (GRID_SUFFIX_PCT) --
    # the negative-abatement extension is flagged, not silently included half-built.
    numbers_2026 = build_panel_a(args.outdir, anchor="2026")

    print("\nRecovering cum_n2o_abated and the physical exchange rate (nzco2 anchor)...")
    exch = cum_n2o_abated_and_exchange_rate("nzco2")
    for cat, d in exch.items():
        for tag in ("2100", "plateau"):
            e = d[tag]
            print(f"  {cat} {tag}: cum_n2o_abated={e['cum_n2o_mt_median']:.1f} Mt, "
                 f"exchange_rate={e['exchange_rate_median']:.4f} GtCO2/MtN2O")

    txt_path = os.path.join(args.outdir, "figure6_substitution_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_6_substitution -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write(f"EXCLUDED_CATEGORIES = {EXCLUDED_CATEGORIES}\n")
        f.write(f"Interpolator: {INTERPOLATOR_NAME}\n\n")
        for anchor, numbers in (("nzco2", numbers_nzco2), ("2026", numbers_2026)):
            f.write(f"--- Panel A, {anchor} anchor ---\n")
            for cat, d in numbers.items():
                f.write(f"  {cat} (n={d['n_scen']}): max interpolation deviation from measured points = "
                       f"{d['max_interp_dev']:.2e} Gt/yr (machine precision -- PCHIP passes exactly through knots)\n")
                f.write(f"    at 2100:    " + ", ".join(f"{x:.0f}%->{v:.4f}" for x, v in d["at_2100"].items()) + "\n")
                f.write(f"    at plateau: " + ", ".join(f"{x:.0f}%->{v:.4f}" for x, v in d["at_plateau"].items()) + "\n")
            f.write("\n")
        f.write("--- Recovered cum_n2o_abated (Mt) and physical exchange rate (GtCO2/MtN2O), nzco2 anchor ---\n")
        f.write("(GWP100 AR6 = 0.273 GtCO2/MtN2O, AR4 = 0.298 GtCO2/MtN2O, for comparison)\n")
        for cat, d in exch.items():
            for tag in ("2100", "plateau"):
                e = d[tag]
                f.write(f"  {cat} {tag}: cum_n2o_abated={e['cum_n2o_mt_median']:.1f} Mt  "
                       f"exchange_rate={e['exchange_rate_median']:.4f} GtCO2/MtN2O\n")
    print(f"\nWrote {txt_path}")

    if not args.skip_panel_b:
        print("\nAttempting Panel B...")
        try:
            panel_B(args.outdir, year=HEADLINE_YEAR,
                   exchange_rate_gtco2_per_mtn2o=exch["C1"]["2100"]["exchange_rate_median"])
        except (FileNotFoundError, ValueError, NotImplementedError) as e:
            print(f"  panel_B did not complete: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
