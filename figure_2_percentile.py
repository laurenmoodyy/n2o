#!/usr/bin/env python
"""
figure_2_percentile.py -- reproduces n2o_percentile_figure.py's build() /
panel_A / panel_B / panel_C / _fit, UNCHANGED in design, sourced from
postrun/ instead of raw_output/*.npz.

Changes the new data forces (per the 2026-09-23 brief):
  - Arm rename: zero_N2O -> zeroN2O_2026 (figure_style_arms.REF_STYLE).
  - Source: Tier A/B via postrun_load.py, not raw_output/*.npz.
  - Artifact exclusions are already applied upstream (the pool is 1174
    post-exclusion) -- NOT re-applied here, and the assertion is
    `len(scenario_index)==1174`, not `tot_d==9`.
  - The band definition (Panel B) has to change. Tier B stores 5
    percentiles OVER CONFIGS, PER SCENARIO -- the original's pooled
    (scenario x config) 16-84% distribution is NOT recoverable from Tier
    B; only Tier A (full config axis, 7 eval years) has it. So:
      * Panel B's LINE (median dT per year) = across-scenarios percentile
        of Tier B's own per-scenario p50 column ("across scenarios,
        config median") -- available at annual resolution.
      * Panel B's BAND (pct05/pct95 only) = the SAME across-scenarios
        quantity, at 16/84%.
      * Both are validated against Tier A's TRUE pooled (scenario x
        config) value at 2100, and the discrepancy is reported explicitly
        -- not assumed negligible.
  - Panel C is UNAFFECTED in spirit but is built from Tier A, not Tier B:
    Tier A carries the FULL config axis at 2100 (one of its 7 eval
    years), so T(pct05)-T(pct95) and T(ar6)-T(zeroN2O_2026) can be paired
    PER CONFIG first, then reduced to one point per scenario via the
    config median -- exactly the original's own method. Tier B cannot do
    this for a non-ar6 pair (pct05 vs pct95): its paired_dT is stored only
    against ar6, and subtracting two already-config-reduced Tier B columns
    (median(pct05,vs ar6) - median(pct95,vs ar6)) is NOT algebraically
    the same as median(T_pct05 - T_pct95) -- the exact "difference of
    medians" trap this project has already been burned by once. Panel C
    therefore reads Tier A, which has the config resolution to do this
    correctly for any arm pair, not just vs ar6.
  - Panel B's ref="pct50" variant hits the SAME problem as Panel C's
    mode='range': Tier B's paired_dT is only ever paired against ar6, so
    a continuous ref=pct50 line cannot be built from it without the exact
    median-of-medians trap. Implemented instead as a DISCRETE overlay at
    Tier A's 7 eval years (true per-config pairing against pct50), clearly
    marked as such -- not silently approximated as a continuous line.

Run: ./.venv/bin/python figure_2_percentile.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import figure_style_arms as fsa
import postrun_load as pl_data

PCT = fsa.PCT
REFS = ["ar6", "zeroN2O_2026"]
ALL_ARMS = REFS + ["2026_frozen"] + PCT

PLOT_END_YEAR = 2200
HIST_START = 2015
POLICY_START = fs.POLICY_START
HEADLINE_YEAR = 2100.0


# ============================================================
# Data loading
# ============================================================
def load_all():
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174, f"scenario_index.npz has {len(sidx)} scenarios, expected 1174 (merged pool)"
    arm_names = pl_data._arm_names()
    for a in ALL_ARMS:
        assert a in arm_names, f"{a!r} not in arm_names -- postrun/index.npz malformed or arm renamed again"

    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tb_full, tp_full = idxfile["timebounds"].astype(float), idxfile["timepoints"].astype(float)
    tb_m = (tb_full >= HIST_START - 1.0) & (tb_full <= PLOT_END_YEAR + 1.0)
    tp_m = (tp_full >= HIST_START - 1.0) & (tp_full <= PLOT_END_YEAR + 1.0)
    tb, tp = tb_full[tb_m], tp_full[tp_m]

    n2o_b = {}   # arm -> (1174, n_tp) p50 column, config-invariant
    dT_b = {}    # arm -> (1174, n_tb) paired_dT p50 column (vs ar6; ar6 itself all-zero)
    dT_b_1684 = {}  # arm -> (lo16, hi84) across-scenario, at every tb (computed lazily in panel_B)
    data_n2o, grid_n2o = pl_data.load_tier_b_raw("n2o")
    assert data_n2o.shape[0] == 1174 and grid_n2o == "timepoints"
    data_dT, grid_dT = pl_data.load_tier_b_raw("paired_dT")
    assert data_dT.shape[0] == 1174 and grid_dT == "timebounds"
    for a in ALL_ARMS:
        ai = arm_names.index(a)
        block = data_n2o[:, ai, :, :][:, tp_m, :]
        p50 = block[:, :, 2]
        others = block[:, :, [0, 1, 3, 4]]
        dev = float(np.nanmax(np.abs(others - p50[:, :, None])))
        assert dev == 0.0, f"tierB/n2o.npz arm={a!r}: NOT config-invariant (max |dev|={dev:.3e})"
        n2o_b[a] = p50
        dTblock = data_dT[:, ai, :, :][:, tb_m, :]
        dT_b[a] = dTblock[:, :, 2]

    # Tier A: full config axis, 7 eval years (2050,2075,2100,2150,2200,2250,2300).
    data_ta, eval_years = pl_data.load_tier_a_raw("temperature")
    assert data_ta.shape[0] == 1174 and eval_years is not None
    assert HEADLINE_YEAR in eval_years, f"Tier A eval years {list(eval_years)} do not include {HEADLINE_YEAR}"
    yi_a = int(np.where(eval_years == HEADLINE_YEAR)[0][0])
    temp_a_2100 = {a: data_ta[:, arm_names.index(a), yi_a, :] for a in ALL_ARMS}  # (1174, 841) full config

    return dict(sidx=sidx, tb=tb, tp=tp, n2o=n2o_b, dT=dT_b, arm_names=arm_names,
               temp_a_2100=temp_a_2100, n_scen=1174, n_cfg=data_ta.shape[-1])


# ============================================================
# Panel A -- unchanged design
# ============================================================
def panel_A(ax, D):
    tp = D["tp"]
    i0 = int(np.argmin(np.abs(tp - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    base = D["n2o"]["ar6"][:, i0][:, None]     # per-scenario ar6 2026.5 level -- SAME denominator for every arm
    for a in ALL_ARMS:
        e = D["n2o"][a]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = 100.0 * e / base
        y = np.nanmedian(frac, axis=0)[m]
        style = fsa.ARM_STYLE[a]
        if a in REFS:
            ax.plot(tp[m], y, color=style["color"], ls=style["ls"], lw=style["lw"], zorder=5)
        elif a == "2026_frozen":
            ax.plot(tp[m], y, color=style["color"], ls=style["ls"], lw=style["lw"], zorder=4)
        else:
            ax.plot(tp[m], y, color=style["color"], lw=1.9, zorder=3)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("N$_2$O emissions, % of scenario's 2026.5 level")
    ax.set_title("A.  N$_2$O pathways (all categories pooled)", loc="left", fontsize=10)


# ============================================================
# Panel B -- across-scenarios (Tier B) line/band, ref=ar6 exact;
# ref=pct50 as a discrete Tier-A overlay (7 eval years, true per-config
# pairing). Returns the 2100 band-discrepancy numbers for the report.
# ============================================================
def panel_B(ax, D, ref, with_bands=False):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    discrepancy = {}

    if ref == "ar6":
        arms = [a for a in PCT] + ["zeroN2O_2026"]
        for a in arms:
            med = D["dT"][a]  # (1174, n_tb) -- per-scenario config-median dT vs ar6
            line = np.nanmedian(med, axis=0)[m]
            style = fsa.ARM_STYLE[a]
            if a in REFS or a == "zeroN2O_2026":
                ax.plot(tb[m], line, color=style["color"], ls=style["ls"], lw=style["lw"], zorder=5)
            else:
                ax.plot(tb[m], line, color=style["color"], lw=1.9, zorder=3)
                if with_bands and a in ("pct05", "pct95"):
                    lo = np.nanpercentile(med, 16, axis=0)[m]
                    hi = np.nanpercentile(med, 84, axis=0)[m]
                    ax.fill_between(tb[m], lo, hi, color=style["color"], alpha=0.18, lw=0, zorder=2)

        # ---- band discrepancy: across-scenarios (Tier B) vs pooled (Tier A), at 2100 ----
        i2100_tb = int(np.argmin(np.abs(tb - HEADLINE_YEAR)))
        for a in ("pct05", "pct95"):
            across_scen = D["dT"][a][:, i2100_tb]  # (1174,) per-scenario config-median
            med_b = float(np.nanmedian(across_scen))
            lo_b = float(np.nanpercentile(across_scen, 16))
            hi_b = float(np.nanpercentile(across_scen, 84))
            pooled = (D["temp_a_2100"][a] - D["temp_a_2100"]["ar6"]).astype(np.float64)  # (1174, 841), paired per config
            flat = pooled.flatten()
            flat = flat[np.isfinite(flat)]
            med_a = float(np.median(flat))
            lo_a = float(np.percentile(flat, 16))
            hi_a = float(np.percentile(flat, 84))
            discrepancy[a] = dict(across_scenarios=dict(median=med_b, p16=lo_b, p84=hi_b),
                                  pooled=dict(median=med_a, p16=lo_a, p84=hi_a),
                                  median_diff=med_b - med_a, p16_diff=lo_b - lo_a, p84_diff=hi_b - hi_a)
    else:
        # ref="pct50": Tier B cannot support a continuous non-ar6-paired
        # line (see module docstring). Plot the ar6/zeroN2O_2026
        # reference lines re-paired via Tier B (still valid, since both
        # ARE vs ar6: T(a)-T(pct50) = paired_dT[a] - paired_dT[pct50] is
        # only exact if done PER CONFIG, not per already-reduced column --
        # so even ar6/zeroN2O_2026 here use the Tier-A discrete points,
        # not a continuous Tier-B line, to avoid quietly mixing the two
        # regimes in one panel) plus discrete Tier-A markers, at the 7
        # eval years, exact per-config pairing against pct50.
        eval_years = pl_data.load_tier_a_raw("temperature")[1]
        keep = eval_years <= PLOT_END_YEAR
        years_a = eval_years[keep]
        data_ta_full, _ = pl_data.load_tier_a_raw("temperature")
        arm_names = D["arm_names"]
        pct50_cfg = data_ta_full[:, arm_names.index("pct50"), :, :][:, keep, :]  # (1174, n_year, 841)
        for a in [x for x in PCT if x != "pct50"] + REFS:
            arm_cfg = data_ta_full[:, arm_names.index(a), :, :][:, keep, :]
            paired = (arm_cfg - pct50_cfg).astype(np.float64)  # per-config, exact
            med = np.nanmedian(paired, axis=2)  # (1174, n_year) -- config-median per scenario
            line = np.nanmedian(med, axis=0)    # across scenarios
            style = fsa.ARM_STYLE[a]
            color = style["color"]
            ax.plot(years_a, line, color=color, marker="D", ms=4, lw=1.2,
                   linestyle=(0, (1, 1)), zorder=5 if a in REFS else 3)
        ax.text(0.03, 0.90, "ref=pct50: discrete Tier A points (7 eval years, true\nper-config pairing) -- "
               "not a continuous Tier B line, see caption", transform=ax.transAxes,
               va="top", ha="left", fontsize=6.5, color="0.4", style="italic")

    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(0.0, color="0.35", lw=0.9, zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel(f"$\\Delta$T vs {ref}  (K)")
    if with_bands and ref == "ar6":
        ax.text(0.03, 0.97, "shaded: 16-84% ACROSS SCENARIOS (config median),\npct05 & pct95 only -- "
               "see caption for the pooled comparison", transform=ax.transAxes, va="top", ha="left",
               fontsize=7, color="0.4")
    ax.set_title(f"B.  Warming attributable to the N$_2$O pathway  (vs {ref})", loc="left", fontsize=10)
    return discrepancy


# ============================================================
# Panel C -- Tier A (full config axis @ 2100), exact per-config pairing
# for any arm pair, not just vs ar6.
# ============================================================
def _fit(predictor, response):
    p = np.asarray(predictor, float)
    r = np.asarray(response, float)
    n = len(p)
    sl, ic = np.polyfit(p, r, 1)
    rh = sl * p + ic
    ss_res = float(((r - rh) ** 2).sum())
    ss_tot = float(((r - r.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    se = np.sqrt(ss_res / (n - 2) / ((p - p.mean()) ** 2).sum())
    try:
        from scipy import stats
        tcrit = stats.t.ppf(0.975, n - 2)
    except Exception:
        tcrit = 1.96
    return dict(slope=sl, intercept=ic, r2=r2, se=se, lo=sl - tcrit * se, hi=sl + tcrit * se, n=n)


def panel_C(ax, D, mode):
    a, b = ("pct05", "pct95") if mode == "range" else ("ar6", "zeroN2O_2026")
    dT = (D["temp_a_2100"][a] - D["temp_a_2100"][b]).astype(np.float64)  # (1174, 841), paired per config
    x = np.nanmedian(dT, axis=1)
    y = np.nanmedian(D["temp_a_2100"]["ar6"].astype(np.float64), axis=1)
    sidx = D["sidx"]
    for cat in fs.AR6_CATEGORY_COLOR:
        s = (sidx.category == cat).values
        if not s.any() or not np.any(np.isfinite(x[s])):
            continue
        ax.scatter(x[s], y[s], s=17, color=fs.AR6_CATEGORY_COLOR[cat],
                  edgecolor="white", linewidth=0.3, label=cat, zorder=3)
    finite = np.isfinite(x) & np.isfinite(y)
    f = _fit(y[finite], x[finite])
    yy = np.linspace(y[finite].min(), y[finite].max(), 50)
    ax.plot(f["slope"] * yy + f["intercept"], yy, color="0.2", lw=1.6, zorder=4)
    ax.axvline(float(np.nanmean(x)), color="0.6", ls=":", lw=1.0, zorder=2)
    pair = "pct05 − pct95" if mode == "range" else "ar6 − zeroN2O_2026"
    ax.set_xlabel(f"N$_2$O Contribution to Warming in 2100 (K)  ({pair})")
    ax.set_ylabel("scenario's own 2100 warming, ar6 arm (K)")
    ax.set_title("C.  N$_2$O effect vs. background scenario", loc="left", fontsize=10)
    ax.text(0.03, 0.97,
           f"slope = {f['slope']:+.4f} K/K     $R^2$ = {f['r2']:.3f}     n = {f['n']}",
           transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
           bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))
    return f, x, y


# ============================================================
def build(D, ref_B, mode_C, with_bands, outdir, out_name):
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 3, figsize=(19.5, 5.6))
    panel_A(axes[0], D)
    discrepancy = panel_B(axes[1], D, ref_B, with_bands=with_bands)
    f, x, y = panel_C(axes[2], D, mode_C)

    h = [Line2D([0], [0], color=fsa.ARM_STYLE[p]["color"], lw=2.2, label=p) for p in PCT]
    h += [Line2D([0], [0], color=fsa.ARM_STYLE["ar6"]["color"], ls=fsa.ARM_STYLE["ar6"]["ls"],
                lw=fsa.ARM_STYLE["ar6"]["lw"], label="ar6 (unmodified)"),
         Line2D([0], [0], color=fsa.ARM_STYLE["zeroN2O_2026"]["color"], ls=fsa.ARM_STYLE["zeroN2O_2026"]["ls"],
                lw=fsa.ARM_STYLE["zeroN2O_2026"]["lw"], label="zero N$_2$O (bound)"),
         Line2D([0], [0], color=fsa.ARM_STYLE["2026_frozen"]["color"], ls=fsa.ARM_STYLE["2026_frozen"]["ls"],
                lw=fsa.ARM_STYLE["2026_frozen"]["lw"], label="2026 frozen")]
    # ncol=3 (4 rows for these 10 entries) clips the last row against the
    # axes edge -- same call the original uses, so it likely did the same
    # thing there; widened to ncol=5 (2 rows) here so nothing is cropped.
    axes[0].legend(handles=h, fontsize=7.5, frameon=False, ncol=5, loc="lower center",
                  bbox_to_anchor=(0.5, 0.01), columnspacing=1.0, labelspacing=0.3, handlelength=1.5)
    axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2,
                  title="AR6 category", title_fontsize=8, columnspacing=0.9, labelspacing=0.3, handlelength=1.2)
    fig.suptitle("Empirical N$_2$O percentile pathways: emissions, attributable warming, "
                "and dependence on the background scenario", fontsize=13, y=0.99)
    fig.text(0.5, 0.015,
             f"{D['n_scen']} AR6 scenarios (C1-C8, post-exclusion pool) x {D['n_cfg']} climate configs. "
             f"Every $\\Delta$T is paired per (scenario, config) column, then summarised. "
             f"Panel C: one point per scenario, median across configs (Tier A, 2100 eval year).",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    p = os.path.join(outdir, out_name)
    fig.savefig(p, dpi=140)
    pl.close(fig)
    print(f"  saved {p}")
    return f, x, y, discrepancy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Loading Tier A/B data...")
    D = load_all()
    print(f"  pool: {D['n_scen']} scenarios x {D['n_cfg']} configs")

    print("\nBuilding variant sweep: ref in {ar6, pct50} x bands in {off, on} x mode_C in {range, total}...")
    results = {}
    band_discrepancy_report = None
    for ref_B, tag_B in (("ar6", "refar6"), ("pct50", "refpct50")):
        for bands, tag_b in ((False, ""), (True, "_bands")):
            for mode_C, tag_C in (("range", "rangeX"), ("total", "totalX")):
                f, x, y, disc = build(D, ref_B, mode_C, bands, args.outdir,
                                      f"n2o_percentile_3panel_{tag_B}_{tag_C}{tag_b}.png")
                results[(ref_B, mode_C, bands)] = f
                if ref_B == "ar6" and bands and band_discrepancy_report is None:
                    band_discrepancy_report = disc

    print("\nPanel-C regressions (N2O-attributable dT ON background 2100 warming):")
    seen = set()
    for (ref_B, mode_C, bands), f in results.items():
        if bands or mode_C in seen:
            continue
        seen.add(mode_C)
        print(f"  x={mode_C:<6} slope={f['slope']:+.5f} K/K  95% CI [{f['lo']:+.5f}, {f['hi']:+.5f}]  "
             f"R2={f['r2']:.4f}  n={f['n']}")

    print("\nPanel B band discrepancy at 2100 (across-scenarios [Tier B] vs pooled [Tier A]):")
    for arm, d in band_discrepancy_report.items():
        print(f"  {arm}: across-scenarios median={d['across_scenarios']['median']:+.4f} K, "
             f"pooled median={d['pooled']['median']:+.4f} K, diff={d['median_diff']:+.4f} K")
        print(f"         across-scenarios [16,84]=[{d['across_scenarios']['p16']:+.4f},{d['across_scenarios']['p84']:+.4f}] K, "
             f"pooled [16,84]=[{d['pooled']['p16']:+.4f},{d['pooled']['p84']:+.4f}] K")

    txt_path = os.path.join(args.outdir, "figure_2_percentile_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_2_percentile -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write(f"Pool: {D['n_scen']} scenarios x {D['n_cfg']} configs (post-exclusion, merged).\n")
        f.write(f"Evaluation windows: Panel A/B continuous {HIST_START}-{PLOT_END_YEAR}; "
               f"Panel B band-discrepancy and Panel C both at {int(HEADLINE_YEAR)} "
               f"(Tier A eval year).\n\n")
        f.write("Panel B band discrepancy at 2100, pct05/pct95 vs ar6:\n")
        for arm, d in band_discrepancy_report.items():
            f.write(f"  {arm}: across-scenarios(TierB) median={d['across_scenarios']['median']:+.4f} K "
                   f"[16={d['across_scenarios']['p16']:+.4f}, 84={d['across_scenarios']['p84']:+.4f}]\n")
            f.write(f"        pooled(TierA)         median={d['pooled']['median']:+.4f} K "
                   f"[16={d['pooled']['p16']:+.4f}, 84={d['pooled']['p84']:+.4f}]\n")
            f.write(f"        difference: median={d['median_diff']:+.4f} K, "
                   f"p16={d['p16_diff']:+.4f} K, p84={d['p84_diff']:+.4f} K\n\n")
        f.write("Panel-C regressions:\n")
        for (ref_B, mode_C, bands), fit in results.items():
            if bands or ref_B != "ar6":
                continue
            f.write(f"  mode={mode_C}: slope={fit['slope']:+.5f} K/K  95% CI [{fit['lo']:+.5f}, {fit['hi']:+.5f}]  "
                   f"R2={fit['r2']:.4f}  n={fit['n']}\n")
    print(f"\nWrote {txt_path}")


if __name__ == "__main__":
    main()
