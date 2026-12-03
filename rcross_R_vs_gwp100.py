#!/usr/bin/env python
"""
rcross_R_vs_gwp100.py -- Task 1: the year R crosses GWP100.

R(t) [tCO2/tN2O] = 1000 x removal[GtCO2/yr] / N2O_abated[MtN2O/yr]
  removal:     postrun/tierE/{CAT}/zeroN2O_{anchor}.npz (timepoints)
  N2O abated:  Tier B n2o[ar6] - n2o[zeroN2O_{anchor}] (config-invariant, exact)
Built with costcomp_common.pooled_R_by_year (same construction as
figure_7_forcing_matched.compute_R; joined by scenario_id, count asserted;
unit chain checked on the arrays). Evaluated every timepoint 2027.5..2299.5
("year Y" = timepoint Y+0.5, the annual flow in year Y).

Central value: median POOLED over (scenario x config) -- per category, and
pooled across C1-C5. C8 is excluded (Tier E inversion did not converge).
C6/C7 have no net-zero-anchored scenarios (marker files with key 'empty').

Crossing years: every sign change of R(t) - g for g in {273 (AR6), 298 (AR4)},
located by linear interpolation between adjacent annual values (standard
root bracketing). Post-2100 values describe a freeze-forward
constant-emissions counterfactual, not a projection -- flagged on output.

Outputs: rcross_R_vs_gwp100.{pdf,png}, rcross_R_timeseries.csv, rcross_numbers.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import figure_style as fs
import costcomp_common as cc

GWP100 = {"AR6": cc.GWP100_AR6_N2O, "AR4": cc.GWP100_AR4_N2O}   # 273, 298
YEARS = list(range(2027, 2300))
FREEZE_FROM = 2100.0                    # emissions freeze-forward after 2100 (project convention)
ANCHOR_CATS = {"2026": cc.ALL_2026_CATEGORIES, "nzco2": cc.NZ_CATEGORIES}   # C8 excluded from removal
ANCHOR_LABEL = {"2026": "2026 anchor", "nzco2": "net-zero-CO$_2$ anchor"}
ANCHOR_COLOR = {"2026": "#0072B2", "nzco2": "#D55E00"}
NEAR_FRAC = 0.10                        # "within +/-10% of 273"
MIN_ACTIVE_SHARE = 0.5                  # draw the pooled line solid once half the anchored scenarios are active


def crossings(years, values, level):
    """All sign changes of values - level, linearly interpolated. Returns
    list of (year, 'down'|'up')."""
    y = np.asarray(years, float)
    d = np.asarray(values, float) - level
    out = []
    for i in range(len(d) - 1):
        if not (np.isfinite(d[i]) and np.isfinite(d[i + 1])):
            continue
        if d[i] == 0:
            out.append((y[i], "touch"))
        elif d[i] * d[i + 1] < 0:
            t = y[i] + d[i] / (d[i] - d[i + 1]) * (y[i + 1] - y[i])
            out.append((float(t), "down" if d[i] > 0 else "up"))
    return out


def describe(cr):
    if not cr:
        return "none in 2027-2299"
    s = ", ".join(f"{t:.1f}{'' if k == 'down' else ' (' + k + ')'}{' [frozen span]' if t > FREEZE_FROM else ''}"
                  for t, k in cr)
    final = [t for t, k in cr if k == "down"]
    return s + (f"  -> final downward crossing {final[-1]:.1f}" if final else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_rcross"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)

    rows, series = [], {}
    for anchor, cats in ANCHOR_CATS.items():
        print(f"R(t), {anchor} anchor, categories {cats} ...")
        res = cc.pooled_R_by_year(cats, anchor, YEARS, by_category=True, keep_samples=False)
        empty = [c for c in cats if all(res[y] is None or c not in res[y]["by_category"] for y in YEARS)]
        if empty:
            raise ValueError(f"{anchor}: no R at any year for {empty} -- expected data in tierE/{{CAT}}/{cc.ZERO_ARM[anchor]}.npz")
        pooled_cats = [c for c in cats if c in cc.NZ_CATEGORIES]
        # pooled C1-C5 is a separate pool (the 2026 family also carries C6/C7)
        res_pool = res if pooled_cats == cats else cc.pooled_R_by_year(pooled_cats, anchor, YEARS, keep_samples=False)
        for y in YEARS:
            r, rp = res[y], res_pool[y]
            for cat in cats:
                bc = r["by_category"].get(cat) if r else None
                rows.append(dict(anchor=anchor, group=cat, year=y, **(bc or dict(n_scenarios=0, p16=np.nan, p50=np.nan, p84=np.nan))))
            rows.append(dict(anchor=anchor, group="C1-C5 pooled", year=y, n_scenarios=rp["n_scenarios"] if rp else 0,
                             p16=rp["p16"] if rp else np.nan, p50=rp["p50"] if rp else np.nan,
                             p84=rp["p84"] if rp else np.nan,
                             median_of_scenario_medians=rp["median_of_scenario_medians"] if rp else np.nan))
    ts = pd.DataFrame(rows)
    ts.to_csv(os.path.join(outdir, "rcross_R_timeseries.csv"), index=False)

    # ---- crossings + near-273 dwell ----
    lines = ["rcross -- year R crosses GWP100 (273 AR6, 298 AR4)",
             "R pooled over (scenario x config); C8 excluded (Tier E non-convergence). 'year Y' = timepoint Y+0.5.",
             f"Emissions are freeze-forward after {FREEZE_FROM:.0f}: crossings marked [frozen span] are in a "
             "constant-emissions counterfactual, not a projection.",
             "R is a sustained-flow rate, GWP100 a pulse metric: the crossing is informative, not an equivalence test.", ""]
    cr_rows = []
    for anchor in ANCHOR_CATS:
        lines.append(f"=== {ANCHOR_LABEL[anchor].replace('$_2$', '2')}")
        for group in ["C1-C5 pooled"] + ANCHOR_CATS[anchor]:
            d = ts[(ts.anchor == anchor) & (ts.group == group)].sort_values("year")
            near = d[np.abs(d.p50 / GWP100["AR6"] - 1) <= NEAR_FRAC]
            first_valid = d.dropna(subset=["p50"]).year.min()
            lines.append(f"  {group:13s} R(2050)={d[d.year == 2050].p50.iloc[0]:6.1f}  R(2100)={d[d.year == 2100].p50.iloc[0]:6.1f}  "
                         f"R(2299)={d[d.year == 2299].p50.iloc[0]:6.1f}  (first defined {first_valid})")
            for name, g in GWP100.items():
                cr = crossings(d.year, d.p50, g)
                lines.append(f"      crosses {g:.0f} ({name}): {describe(cr)}")
                for t, k in cr:
                    cr_rows.append(dict(anchor=anchor, group=group, level=g, year=t, direction=k, frozen=t > FREEZE_FROM))
            # dwell: years within +/-10% of 273, and their span
            if len(near):
                lines.append(f"      within +/-10% of 273 ({GWP100['AR6'] * (1 - NEAR_FRAC):.0f}-{GWP100['AR6'] * (1 + NEAR_FRAC):.0f}): "
                             f"{len(near)} years, {near.year.min()}-{near.year.max()}"
                             f"{' (not contiguous)' if near.year.max() - near.year.min() + 1 != len(near) else ''}")
            else:
                lines.append("      within +/-10% of 273: 0 years")
            # p16-p84 crossing window for the pooled series: when the band straddles 273
            if group == "C1-C5 pooled":
                straddle = d[(d.p16 <= GWP100["AR6"]) & (d.p84 >= GWP100["AR6"])]
                if len(straddle):
                    lines.append(f"      pooled 16-84% band contains 273: {straddle.year.min()}-{straddle.year.max()} ({len(straddle)} yr)")
                diff = (d.median_of_scenario_medians / d.p50 - 1).abs()
                settled = d.year[d.n_scenarios >= MIN_ACTIVE_SHARE * d.n_scenarios.max()].min()
                lines.append(f"      pooled vs median-of-scenario-medians: max {diff.max():.1%} difference overall, "
                             f"{diff[d.year >= settled].max():.1%} once >= {MIN_ACTIVE_SHARE:.0%} of scenarios are active "
                             f"(from {settled}; n active max {d.n_scenarios.max()})")
        lines.append("")
    pd.DataFrame(cr_rows).to_csv(os.path.join(outdir, "rcross_crossings.csv"), index=False)
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "rcross_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)

    # ---- figure ----
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(9.5, 5.6))
    ax.axvspan(FREEZE_FROM, YEARS[-1] + 1, color="0.5", alpha=0.08, lw=0)
    ax.text(FREEZE_FROM + 3, 30, "emissions frozen after 2100\n(constant-emissions counterfactual)", fontsize=7.5, color="0.4")
    for anchor in ANCHOR_CATS:
        col = ANCHOR_COLOR[anchor]
        d = ts[(ts.anchor == anchor) & (ts.group == "C1-C5 pooled")].sort_values("year")
        cats5 = [c for c in ANCHOR_CATS[anchor] if c in cc.NZ_CATEGORIES]
        sub5 = ts[(ts.anchor == anchor) & ts.group.isin(cats5)]
        wide = sub5.pivot(index="year", columns="group", values="p50")
        n_act = sub5.pivot(index="year", columns="group", values="n_scenarios")
        wide = wide.where(n_act >= MIN_ACTIVE_SHARE * n_act.max())   # each category only once half its scenarios run
        # calendar-year pooling mixes scenarios that started at different times; until at least
        # half of the anchored scenarios are active the pool is a handful of start-up transients
        active = d.n_scenarios >= MIN_ACTIVE_SHARE * d.n_scenarios.max()
        settled = d.year[active].min()
        w = wide.loc[wide.index >= settled]
        ax.fill_between(w.index, w.min(axis=1), w.max(axis=1), color=col, alpha=0.18, lw=0)
        early, late = d[d.year <= settled], d[d.year >= settled]
        ax.plot(early.year, early.p50, color=col, lw=0.8, ls=":", alpha=0.7)
        ax.plot(late.year, late.p50, color=col, lw=2.0,
                label=f"{ANCHOR_LABEL[anchor]}, C1-C5 pooled median (solid from {settled}, >= {MIN_ACTIVE_SHARE:.0%} of scenarios active)")
        for g, mk in ((GWP100["AR6"], "o"), (GWP100["AR4"], "s")):
            downs = [t for t, k in crossings(d.year, d.p50, g) if k == "down"]
            if downs:
                t = downs[-1]
                ax.plot([t], [g], mk, color=col, ms=6.5, mec="white", mew=1.0, zorder=5)
                ax.annotate(f"{t:.0f}", (t, g), xytext=(4, 6 if g == GWP100["AR4"] else -12), textcoords="offset points",
                            fontsize=7.5, color=fs.darken(col))
    for name, g, ls in (("AR6", GWP100["AR6"], "--"), ("AR4", GWP100["AR4"], ":")):
        ax.axhline(g, color="0.2", lw=1.0, ls=ls)
        ax.text(2296, g + (6 if name == "AR4" else -16), f"GWP100 ({name}) = {g:.0f}", fontsize=7.5, color="0.25", ha="right")
    ax.set_xlim(YEARS[0], YEARS[-1] + 1)
    ax.set_ylim(0, 650)
    ax.set_xlabel("Year")
    ax.set_ylabel("R  (t CO$_2$ removed per t N$_2$O abated)")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(alpha=0.15)
    ax.set_title("Forcing-matched exchange rate R against GWP100", loc="left")
    fig.text(0.01, -0.1,
             "R = sustained removal rate matching the forcing of sustained N$_2$O abatement (zeroN$_2$O arms), median pooled "
             "over (scenario x 841 configs); band = range of C1-C5 category medians.\nMarkers: final downward crossings of 273 "
             "(circle) and 298 (square). R is a sustained-flow rate and GWP100 a pulse metric: the crossing is informative "
             "about\nwhen GWP100 happens to give the same exchange, not an equivalence test. R is path-dependent -- it depends "
             "on how long removal has run -- so the two anchors differ.", fontsize=7.3, color="0.35")
    fig.savefig(os.path.join(outdir, "rcross_R_vs_gwp100.pdf"), dpi=130)
    fig.savefig(os.path.join(outdir, "rcross_R_vs_gwp100.png"), dpi=130)
    pl.close(fig)


if __name__ == "__main__":
    main()
