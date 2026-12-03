#!/usr/bin/env python
"""
costcomp_part_c.py -- Part C: measure-level comparison. Needs no position on
the coverage axis and no baseline reconciliation.

    break_even [$/tN2O] = R [tCO2/tN2O] x P_CDR [$/tCO2]

is compared directly with each published measure's cost per tonne N2O.

DECODING, NOT A METRIC CHOICE: a study reporting "$70/tCO2e" means $70 per
CO2-equivalent tonne AS THAT STUDY COMPUTED IT. Multiplying by the GWP100
the study used (273 for AR6-basis studies, 298 for AR4-basis) recovers its
cost per physical tonne of N2O. GWP100 is not used anywhere in our own
comparison -- R is.

Currency: EUR -> USD at the price year's annual mean rate, then USD of year Y
-> 2024 USD with the GDP deflator (constants in costcomp_common). Costs with
no stated price year are NOT deflated and are flagged in the table.

Inputs: costcomp_measure_costs.py (sourced costs) and Part B's
costcomp_B_xstar_markers.csv (break-even thresholds; run costcomp_part_b.py first).
Outputs: costcomp_C_measures.{pdf,png}, costcomp_C_measures.csv, costcomp_C_numbers.txt
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import costcomp_common as cc
import costcomp_measure_costs as mc

SECTOR_COLOR = {"Industrial": "#0072B2", "Energy": "#56B4E9", "Wastewater": "#009E73",
                "Cropland": "#E69F00", "Livestock": "#D55E00"}
MARKER_STYLE = {"ERW central": ":", "BECCS central": "-.", "DACCS 2050 central": "--", "DACCS today (large plant)": "-"}


def to_usd2024_per_tn2o(value, m):
    """Decode a source's own unit to 2024 USD per physical tonne N2O."""
    if value is None:
        return np.nan
    v = float(value)
    if m["unit"] in (mc.USD_T_CO2E, mc.EUR_T_CO2E):
        if m["gwp"] is None:
            raise ValueError(f"{m['measure']}: CO2e-denominated cost needs the study's GWP100 to decode")
        v *= m["gwp"]                                # undo the study's own CO2e conversion
    if m["currency"] == "EUR":
        if m["price_year"] not in cc.USD_PER_EUR:
            raise KeyError(f"{m['measure']}: no sourced USD/EUR rate for {m['price_year']}; add one to costcomp_common")
        v *= cc.USD_PER_EUR[m["price_year"]]
    if m["price_year"] is not None:
        if m["price_year"] not in cc.GDPDEF:
            raise KeyError(f"{m['measure']}: no GDPDEF value for {m['price_year']}; add one to costcomp_common")
        v *= cc.GDPDEF[cc.TARGET_USD_YEAR] / cc.GDPDEF[m["price_year"]]
    return v


def load_breakeven(outdir):
    path = os.path.join(outdir, "costcomp_B_xstar_markers.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- Part C reads Part B's break-even thresholds; run costcomp_part_b.py first")
    be = pd.read_csv(path)
    need = {"anchor", "year", "marker", "P_CDR", "breakeven_p16", "breakeven_p50", "breakeven_p84"}
    if not need <= set(be.columns):
        raise KeyError(f"{path}: expected columns {sorted(need)}; have {sorted(be.columns)}")
    return be[(be.anchor == "2026") & ~be.marker.str.contains("year-matched")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_costcomp"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)
    be = load_breakeven(outdir)

    rows = []
    for m in mc.MEASURES:
        lo, hi = to_usd2024_per_tn2o(m["low"], m), to_usd2024_per_tn2o(m["high"], m)
        row = dict(measure=m["measure"], sector=m["sector"], cost_low_usd2024_tN2O=lo, cost_high_usd2024_tN2O=hi,
                   reported=f"{m['low']}-{m['high']} {m['unit']}", gwp_decoded=m["gwp"], currency=m["currency"],
                   price_year=m["price_year"], price_year_note=m["price_year_note"],
                   deflated=m["price_year"] is not None, lower_bound_only=m["high"] is None,
                   efficiency=m["efficiency"], source=m["source"], confidence=m["confidence"])
        for _, b in be.iterrows():
            key = f"{b.year}_{b.marker.split(' (')[0].replace(' ', '_')}"
            # ratio < 1: measure is that many times cheaper than the removal delivering the same outcome
            row[f"ratio_lo_{key}"] = lo / b.breakeven_p50
            row[f"ratio_hi_{key}"] = (hi if np.isfinite(hi) else lo) / b.breakeven_p50
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(outdir, "costcomp_C_measures.csv"), index=False)

    # ---- numbers file ----
    lines = ["costcomp Part C -- measure-level comparison",
             "Costs decoded to 2024 USD per physical t N2O: x study GWP100 (decoding its own CO2e), EUR->USD at "
             f"{cc.USD_PER_EUR}, GDPDEF to {cc.TARGET_USD_YEAR}. Rows with no stated price year are NOT deflated (flag '*').",
             "Break-even = R x P_CDR, 2026 anchor, pooled-median R over (scenario x config), C1-C5 [16-84% in brackets]:"]
    for _, b in be.iterrows():
        lines.append(f"  {b.year} {b.marker:28s} ${b.P_CDR:4.0f}/tCO2 -> ${b.breakeven_p50:>9,.0f}/tN2O "
                     f"[{b.breakeven_p16:,.0f}-{b.breakeven_p84:,.0f}]")
    lines += ["", "Ratio = measure cost / removal break-even (2100, pooled median R). <1: abatement cheaper by 1/ratio.",
              f"{'measure':52s} {'2024 $/tN2O':>17s} | {'vs ERW $150':>13s} {'vs DACCS $250':>14s} {'vs DACCS $600':>14s}"]
    for _, r in tab.sort_values("cost_low_usd2024_tN2O").iterrows():
        cost = (f"{r.cost_low_usd2024_tN2O:,.0f}+" if r.lower_bound_only else
                f"{r.cost_low_usd2024_tN2O:,.0f}" if np.isclose(r.cost_low_usd2024_tN2O, r.cost_high_usd2024_tN2O) else
                f"{r.cost_low_usd2024_tN2O:,.0f}-{r.cost_high_usd2024_tN2O:,.0f}")
        flag = "" if r.deflated else "*"
        def rat(k):
            lo, hi = r[f"ratio_lo_2100_{k}"], r[f"ratio_hi_2100_{k}"]
            return f"{lo:.3f}" if np.isclose(lo, hi) else f"{lo:.3f}-{hi:.3f}"
        lines.append(f"{r.measure[:51]:52s} {cost + flag:>17s} | {rat('ERW_central'):>13s} "
                     f"{rat('DACCS_2050_central'):>14s} {rat('DACCS_today'):>14s}")
    lines += ["", "UNCOSTED in the compiled sources (no number invented):"]
    lines += [f"  {src}: {what}" for src, what in mc.UNCOSTED]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "costcomp_C_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)

    # ---- figure: horizontal ranges against vertical break-even lines ----
    fs.apply_rcparams()
    order = tab.sort_values(["sector", "cost_low_usd2024_tN2O"], key=lambda s: s.map(
        {k: i for i, k in enumerate(SECTOR_COLOR)}) if s.name == "sector" else s).reset_index(drop=True)
    fig, axs = pl.subplots(1, 2, figsize=(13, 0.34 * len(order) + 2.2), sharey=True)
    floor = 30.0   # $0 measures drawn at this floor on the log axis, marked with a hollow dot
    for ax, year in zip(axs, (2050, 2100)):
        for i, r in order.iterrows():
            col = SECTOR_COLOR[r.sector]
            lo = max(r.cost_low_usd2024_tN2O, floor)
            hi = r.cost_high_usd2024_tN2O if np.isfinite(r.cost_high_usd2024_tN2O) else lo
            hi = max(hi, floor)
            ax.plot([lo, hi], [i, i], color=col, lw=4.0, alpha=0.85, solid_capstyle="round")
            zero = r.cost_low_usd2024_tN2O <= 0
            ax.plot([lo], [i], "o", ms=6.5, mfc="white" if zero else col, mec=col, mew=1.4)
            if r.lower_bound_only:
                ax.annotate("", (lo * 3.2, i), (lo, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
            if not r.deflated:
                ax.text(hi * 1.25, i, "*", va="center", fontsize=9, color="0.4")
        bey = be[be.year == year]
        for _, b in bey.iterrows():
            ls = MARKER_STYLE.get(b.marker, "-")
            ax.axvspan(b.breakeven_p16, b.breakeven_p84, color="0.5", alpha=0.05, lw=0)
            ax.axvline(b.breakeven_p50, color="0.2", lw=1.1, ls=ls)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.7, 2e6)
        ax.set_title(f"{'A' if year == 2050 else 'B'}.  Break-even at {year}  (R$_{{50}}$ = "
                     f"{bey.breakeven_p50.iloc[0] / bey.P_CDR.iloc[0]:.0f} tCO$_2$/tN$_2$O)", loc="left")
        ax.set_xlabel(f"Abatement cost ({cc.TARGET_USD_YEAR} USD per t N$_2$O, log)")
        ax.grid(axis="x", alpha=0.08)
        ax.grid(axis="y", alpha=0)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels(order.measure, fontsize=7.8)
    axs[0].set_ylim(-0.7, len(order) - 0.3)
    handles = [Line2D([0], [0], color=c, lw=4, label=s) for s, c in SECTOR_COLOR.items()]
    prices = dict(zip(be.marker, be.P_CDR))
    handles += [Line2D([0], [0], color="0.2", lw=1.1, ls=MARKER_STYLE[m], label=rf"{m} \${prices[m]:.0f}/tCO$_2$")
                for m in MARKER_STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.55, 1.04))
    fig.text(0.01, -0.035,
             "Left of a vertical line: the measure is cheaper than the removal that delivers the same forcing outcome "
             "(break-even = R x P$_{CDR}$; R pooled over 841 configs x C1-C5 scenarios, 2026 anchor; grey band = R 16-84%). "
             "Studies' \\$/tCO$_2$e decoded with\nthe GWP100 each study used (273 or 298) -- undoing their unit, not adopting "
             "GWP100. EUR at 2017 mean rate; GDP deflator to 2024. * = price year not stated, not deflated. Hollow dot = "
             "reported at \\$0. Arrow = lower bound only.", fontsize=7.3, color="0.35")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"costcomp_C_measures.{ext}"))
    pl.close(fig)


if __name__ == "__main__":
    main()
