#!/usr/bin/env python
"""
costcomp_part_b.py -- Part B: x*(P_CDR), the coverage at which the marginal
N2O abatement cost equals the cost of the removal that substitutes for it.

    break_even [$/tN2O] = R [tCO2/tN2O] x P_CDR [$/tCO2]
    x*                  = coverage where MC(x) = break_even     (marginal on both sides)

R: forcing-matched exchange rate, pooled over (scenario x config) across
C1-C5 (project convention), year-matched to the MACC. Two anchors:
  2026  -- abatement from 2026.5; R defined at every year, so this is the
           year-matched comparison at 2050 AND 2100 (primary).
  nzco2 -- abatement from net-zero CO2 (the anchor behind "R ~ 400 at 2100");
           mostly undefined at 2050 because abatement has not started yet.
MACC: Harmsen 2019 SSP2-compatible sheets, tabulated every 5 years
(2030..2100), so x*(t) is read directly from the data, not interpolated in time.

x* is monotone in R, so the percentiles of x* over the R distribution are
exactly x* at the percentiles of R -- no resampling needed.

Edge cases reported, not hidden:
  break_even >= MC at ceiling  -> "ceiling": abatement cheaper to the physical
                                   limit (curve not extrapolated)
  break_even <  first priced MC -> only the $0 block is cheaper than removal

Outputs: costcomp_B_xstar.{pdf,png}, costcomp_B_xstar_time.{pdf,png},
         costcomp_B_xstar_markers.csv, costcomp_B_xstar_curve.csv,
         costcomp_B_numbers.txt

Run: ./.venv/bin/python costcomp_part_b.py [--outdir DIR]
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
import cdr_cost_parameters as cdrcost

HEADLINE_YEARS = (2050, 2100)
TIME_YEARS = tuple(range(2030, 2101, 5))
YEAR_COLOR = {2050: "#56B4E9", 2100: "#0072B2"}
MARKER_COLOR = ["#D55E00", "#E69F00", "#009E73", "#CC79A7"]   # Okabe-Ito
# Year-matched DACCS range at 2050 [Belfer] -- the only projection year in
# cdr_cost_parameters.py that coincides with a MACC year. No 2100 value exists
# there, and none is invented: at 2100 the reader reads the curve.
DACCS_2050 = {k: cdrcost.DACCS[f"2050_{k}"] for k in ("low", "central", "high")}


def xstar(macc, break_even):
    """Coverage where MC = break_even, plus a status flag per element."""
    be = np.atleast_1d(np.asarray(break_even, float))
    x = macc.coverage_at(be)
    status = np.where(be >= macc.cost_max, "ceiling",
                      np.where(be < macc.cost[1], "zero_cost_block_only", "interior"))
    return x, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_costcomp"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)

    p_cdr = np.logspace(np.log10(cdrcost.CDR_COST_AXIS["min"]), np.log10(cdrcost.CDR_COST_AXIS["max"]),
                        cdrcost.CDR_COST_AXIS["n_points"])
    markers = list(cdrcost.CDR_COST_MARKERS)

    print("loading R (2026 anchor, every 5 yr; nzco2 anchor 2050/2100) ...")
    R = {"2026": cc.pooled_R_by_year(cc.NZ_CATEGORIES, "2026", TIME_YEARS),
         "nzco2": cc.pooled_R_by_year(cc.NZ_CATEGORIES, "nzco2", HEADLINE_YEARS)}
    maccs = {y: cc.Macc(y) for y in TIME_YEARS}

    lines = ["costcomp Part B -- x*(P_CDR)",
             f"MACC: Harmsen 2019 SSP2 sheets; costs {cc.TARGET_USD_YEAR} USD/tN2O (GDPDEF x{cc.USD2010_TO_USD2024:.4f}).",
             "CDR prices: cdr_cost_parameters.py, taken as current-dollar (~2024) -- no deflation applied to them.",
             "R pooled over (scenario x config), C1-C5. Unit chain R x P = $/tN2O verified on the Tier E arrays.", "",
             "R [tCO2/tN2O]:  anchor year  pooled p50  [p16, p84]  [p5, p95]  (median of per-scenario medians; n_scen; n_dropped)"]
    for anchor, by_year in R.items():
        for y in (HEADLINE_YEARS if anchor == "nzco2" else TIME_YEARS):
            r = by_year[y]
            if r is None:
                lines.append(f"  {anchor:5s} {y}: undefined (abatement not started in any scenario)")
                continue
            lines.append(f"  {anchor:5s} {y}: {r['p50']:6.1f}  [{r['p16']:.1f}, {r['p84']:.1f}]  [{r['p5']:.1f}, {r['p95']:.1f}]"
                         f"  ({r['median_of_scenario_medians']:.1f}; {r['n_scenarios']}; {r['n_dropped']})")
    lines.append("")

    # ---- marker table, headline years ----
    rows = []
    # nzco2 at 2050 is excluded, not just thin: abatement has started in only a
    # few scenarios, a year or two before 2050, so R there is a start-up transient.
    cases = [("2026", 2050), ("2026", 2100), ("nzco2", 2100)]
    for anchor, y in cases:
        r = R[anchor][y]
        if r is None or r["n_scenarios"] < 10:
            lines.append(f"[{anchor} {y}] skipped: R defined for {0 if r is None else r['n_scenarios']} scenarios only")
            continue
        price_list = [(lbl, p, src) for lbl, p, src in markers]
        if y == 2050:
            price_list += [(f"DACCS 2050 {k} (year-matched)", v, "Belfer") for k, v in DACCS_2050.items()]
        for lbl, p, src in price_list:
            row = dict(anchor=anchor, year=y, marker=lbl, P_CDR=p, source=src)
            for q in ("p5", "p16", "p50", "p84", "p95"):
                be = r[q] * p
                x, st = xstar(maccs[y], be)
                row[f"breakeven_{q}"] = be
                row[f"xstar_{q}"] = float(x[0])
                row[f"status_{q}"] = str(st[0])
            row["ceiling"] = maccs[y].ceiling
            rows.append(row)
    mk = pd.DataFrame(rows)
    mk.to_csv(os.path.join(outdir, "costcomp_B_xstar_markers.csv"), index=False)
    lines.append("x* at each CDR marker:  break-even $/tN2O (p50)  ->  x* p50 [p16, p84] [p5, p95]  (ceiling)")
    for _, r in mk.iterrows():
        flag = "" if r.status_p50 == "interior" else f"  <-- {r.status_p50}"
        lines.append(f"  {r.anchor:5s} {r.year}  {r.marker:34s} ${r.P_CDR:5.0f}:  ${r.breakeven_p50:>9,.0f}  ->  "
                     f"{r.xstar_p50:5.1%} [{r.xstar_p16:5.1%}, {r.xstar_p84:5.1%}] [{r.xstar_p5:5.1%}, {r.xstar_p95:5.1%}]"
                     f"  ({r.ceiling:.1%}){flag}")
    lines.append("")

    # ---- full curve + figure ----
    curve_rows = []
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(8.6, 5.8))
    for anchor, y, ls in (("2026", 2050, "-"), ("2026", 2100, "-"), ("nzco2", 2100, "--")):
        r = R[anchor][y]
        xs = {q: xstar(maccs[y], r[q] * p_cdr)[0] for q in ("p5", "p16", "p50", "p84", "p95")}
        for i, p in enumerate(p_cdr):
            curve_rows.append(dict(anchor=anchor, year=y, P_CDR=p, **{f"xstar_{q}": xs[q][i] * 100 for q in xs}))
        col = YEAR_COLOR[y]
        if ls == "-":
            ax.fill_between(p_cdr, xs["p5"] * 100, xs["p95"] * 100, color=col, alpha=0.12, lw=0)
            ax.fill_between(p_cdr, xs["p16"] * 100, xs["p84"] * 100, color=col, alpha=0.25, lw=0)
        ax.plot(p_cdr, xs["p50"] * 100, color=col if ls == "-" else fs.darken(col), ls=ls, lw=2.0,
                label=f"{y}, {'2026' if anchor == '2026' else 'net-zero-CO$_2$'} anchor  (R$_{{50}}$={r['p50']:.0f})")
    for y in HEADLINE_YEARS:
        ax.axhline(maccs[y].ceiling * 100, color=YEAR_COLOR[y], lw=0.9, ls=":")
        ax.text(cdrcost.CDR_COST_AXIS["min"] * 1.03, maccs[y].ceiling * 100 + 0.5, f"MACC ceiling {y}: {maccs[y].ceiling:.1%}",
                fontsize=7.5, color=fs.darken(YEAR_COLOR[y]))
    ax.axvspan(DACCS_2050["low"], DACCS_2050["high"], color=YEAR_COLOR[2050], alpha=0.06, lw=0)
    ax.text(np.sqrt(DACCS_2050["low"] * DACCS_2050["high"]), 21.5, "DACCS 2050 range\n(year-matched, Belfer)",
            ha="center", fontsize=7, color="0.4")
    for (lbl, p, src), c in zip(markers, MARKER_COLOR):
        ax.axvline(p, color=c, lw=1.0, alpha=0.8)
        ax.text(p * 1.02, 69, rf"{lbl}" "\n" rf"\${p:.0f}", rotation=90, va="top", ha="left", fontsize=7, color=c)
    ax.set_xscale("log")
    ax.set_xlim(cdrcost.CDR_COST_AXIS["min"], cdrcost.CDR_COST_AXIS["max"])
    ax.set_ylim(20, 70)
    ax.set_xlabel(r"Removal cost P$_{CDR}$ (\$ per t CO$_2$)")
    ax.set_ylabel("x*: abatement cheaper than removal up to this coverage (%)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Break-even N$_2$O abatement coverage against removal cost", loc="left")
    fig.text(0.01, -0.1,
             "x* solves MC(x*) = R x P$_{CDR}$ (marginal cost on both sides), year-matched: Harmsen 2019 SSP2-sheet MACC and R "
             "at the same year; annual flows, no discounting.\nRemoval cost is left as the free axis on purpose: today's DACCS "
             "price should not be applied to removal in the 2070s and no learning rate can be forecast credibly,\nso the reader "
             "locates their own assumption. Bands: R 16-84% / 5-95% pooled over 841 configs x C1-C5 scenarios. Coverage is a "
             "share of Harmsen's SSP2 baseline\n(IMAGE 3.0.1); it depends on no scenario. Costs 2024 USD.",
             fontsize=7.3, color="0.35")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"costcomp_B_xstar.{ext}"))
    pl.close(fig)
    pd.DataFrame(curve_rows).to_csv(os.path.join(outdir, "costcomp_B_xstar_curve.csv"), index=False)

    # ---- x*(t) at fixed price: does the balance shift toward removal over time? ----
    trows = []
    for y in TIME_YEARS:
        r = R["2026"][y]
        m = maccs[y]
        for lbl, p, src in markers:
            x, st = xstar(m, r["p50"] * p)
            trows.append(dict(year=y, marker=lbl, P_CDR=p, R_p50=r["p50"], breakeven=r["p50"] * p,
                              xstar=float(x[0]), status=str(st[0]), ceiling=m.ceiling,
                              headroom_pp=(m.ceiling - float(x[0])) * 100))
    td = pd.DataFrame(trows)
    td.to_csv(os.path.join(outdir, "costcomp_B_xstar_time.csv"), index=False)
    fig, axs = pl.subplots(1, 2, figsize=(11, 4.4))
    ceil = td.drop_duplicates("year")
    axs[0].plot(ceil.year, ceil.ceiling * 100, color="0.3", lw=1.2, ls=":", label="MACC ceiling")
    for (lbl, p, src), c in zip(markers, MARKER_COLOR):
        d = td[td.marker == lbl]
        axs[0].plot(d.year, d.xstar * 100, color=c, lw=1.8, marker="o", ms=3.5, label=rf"{lbl} (\${p:.0f})")
        axs[1].plot(d.year, d.headroom_pp, color=c, lw=1.8, marker="o", ms=3.5)
    axs[0].set_ylabel("x* (% of Harmsen SSP2 baseline)")
    axs[1].set_ylabel("Ceiling - x* (percentage points)\nabatable, but costlier than removal")
    for a in axs:
        a.set_xlabel("Year (MACC and R both evaluated at this year)")
    axs[0].legend(fontsize=7.5, loc="upper left")
    axs[0].set_title("A.  x* at fixed removal prices", loc="left")
    axs[1].set_title("B.  Technical potential priced out by removal", loc="left")
    fig.text(0.01, -0.06, "2026 anchor, pooled-median R (C1-C5). MACC tabulated every 5 years in Harmsen's SSP2 sheets "
             "(read directly, no time interpolation). Prices held fixed across years by construction.", fontsize=7.5, color="0.35")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"costcomp_B_xstar_time.{ext}"))
    pl.close(fig)

    lines.append("x*(t), 2026 anchor, pooled-median R: year  R  ceiling | x* at each marker")
    for y in TIME_YEARS:
        d = td[td.year == y]
        lines.append(f"  {y}  R={d.R_p50.iloc[0]:5.1f}  ceil={d.ceiling.iloc[0]:5.1%} | " +
                     "  ".join(f"${p:.0f}:{x:5.1%}" for p, x in zip(d.P_CDR, d.xstar)))
    # stated as a check, not assumed
    max_be = max(R[a][y]["p95"] for a, y in (("2026", 2050), ("2026", 2100), ("nzco2", 2100))) * p_cdr.max()
    min_be = min(R[a][y]["p5"] for a, y in (("2026", 2050), ("2026", 2100), ("nzco2", 2100))) * p_cdr.min()
    lines += ["", f"Break-even range over the whole CDR axis and R p5-p95: ${min_be:,.0f} .. ${max_be:,.0f}/tN2O "
              f"(first priced MACC level ${maccs[2100].cost[1]:,.0f}; ceiling cost ${maccs[2100].cost_max:,.0f})"]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "costcomp_B_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
