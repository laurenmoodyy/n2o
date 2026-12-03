#!/usr/bin/env python
"""
shortfall_cost_figure.py -- Task 2: what an N2O abatement shortfall costs to
REMOVE versus what it would have cost to ABATE. No MACC, no coverage axis,
no baseline mapping: measured physical quantities and literature prices.

Per grid arm (2026 anchor), category C1-C7, at 2050 and 2100:
  N2O not abated  [Mt/yr]   Tier B. SIGN CONVENTION: delta = n2o[ar6] - n2o[arm].
                            Cut arms (25/50/75/100%): delta > 0 is abatement the arm
                            delivers beyond the AR6 pathway -- the shortfall if it is
                            NOT delivered. Minus arms (-25/-50%): delta < 0, the arm
                            emits MORE than the pathway; the shortfall is -delta.
                            Reported as the positive tonnage s = sign x delta.
  removal required [Gt/yr]  Tier E removal for the arm, sign-flipped to the same
                            convention (r = -sign x removal), positive = removal.
  cost to remove   [$bn/yr] r x P_CDR, every CDR_COST_MARKER.
  cost to abate    [$bn/yr] s x c, c = measure cost in 2024 $/tN2O decoded by
                            costcomp_part_c.to_usd2024_per_tn2o.
  ratio                     cost to remove / cost to abate, median POOLED over
                            (scenario x config) of the per-column ratio
                            (= pooled-median of r/s, x P / c).

Why the 2026 anchor: it is the only anchor defined in every category and at
both 2050 and 2100 (net-zero-anchored arms have not started by 2050, and
C6/C7 never reach net zero).

Abatement price band: the shortfalls here (>=1.6 Mt N2O/yr) exceed the entire
industrial abatement potential (0.42-0.60 Mt/yr, GNOA Table 5.1), so the
marginal tonnes are agricultural. Inner band: nitrification inhibitors,
global deployment (Val Martin et al. 2024). Outer band: GNOA Table 5.1
croplands & grasslands sector range. Both are PRESENT-DAY costs.

Outputs: shortfall_cost_{2050,2100}.{pdf,png}, shortfall_cost_table.csv, shortfall_cost_numbers.txt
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
import costcomp_measure_costs as mcost
import cdr_cost_parameters as cdrcost
from costcomp_part_c import to_usd2024_per_tn2o

YEARS = (2050, 2100)
CATEGORIES = cc.ALL_2026_CATEGORIES    # C1-C7; C8 excluded (Tier E inversion did not converge)
LEVELS = [("grid_2026_minus50", -50), ("grid_2026_minus25", -25), ("grid_2026_25", 25),
          ("grid_2026_50", 50), ("grid_2026_75", 75), ("zeroN2O_2026", 100)]
INNER_MEASURE = "Nitrification inhibitors, global deployment"
OUTER_MEASURE = "Croplands & grasslands, sector"
ABATE_COLOR, REMOVE_COLOR = "#E69F00", "#0072B2"
CLOSE_RATIO = 1.2     # "genuinely close": cheapest removal within 20% of dearest abatement


def measure_band(name):
    hits = [m for m in mcost.MEASURES if m["measure"] == name]
    if len(hits) != 1:
        raise KeyError(f"costcomp_measure_costs.MEASURES: expected exactly one entry named {name!r}, found {len(hits)}")
    m = hits[0]
    return to_usd2024_per_tn2o(m["low"], m), to_usd2024_per_tn2o(m["high"], m), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_shortfall"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)

    inner_lo, inner_hi, inner_m = measure_band(INNER_MEASURE)
    outer_lo, outer_hi, outer_m = measure_band(OUTER_MEASURE)
    markers = list(cdrcost.CDR_COST_MARKERS)
    p_lo, p_hi = min(p for _, p, _ in markers), max(p for _, p, _ in markers)

    rows = []
    for cat in CATEGORIES:
        for arm, level in LEVELS:
            ra = cc.removal_and_abated(cat, arm, YEARS)
            if ra is None:
                raise FileNotFoundError(f"tierE/{cat}/{arm}.npz is an 'empty' marker file -- the 2026 family "
                                        f"is expected in every category")
            sign = 1.0 if level > 0 else -1.0
            for y in YEARS:
                s = sign * ra[y]["abated"]                     # (n_scen,) Mt N2O/yr, positive by convention
                r = -sign * ra[y]["removal"]                    # (n_scen, n_cfg) Gt CO2/yr, positive = removal
                if np.any(s <= 0):
                    raise AssertionError(f"{cat}/{arm}/{y}: {int((s <= 0).sum())} scenarios with non-positive "
                                         f"shortfall under the stated sign convention")
                frac_pos = float(np.mean(r > 0))
                per_t = r / s[:, None]                         # Gt/Mt per column (= R/1000)
                row = dict(category=cat, level_pct=level, arm=arm, year=y, n_scenarios=ra["n_joined"],
                           frac_removal_positive=frac_pos,
                           N2O_not_abated_Mt_p50=float(np.median(s)),
                           N2O_not_abated_Mt_p16=float(np.percentile(s, 16)),
                           N2O_not_abated_Mt_p84=float(np.percentile(s, 84)),
                           removal_Gt_p50=float(np.median(r)), removal_Gt_p16=float(np.percentile(r, 16)),
                           removal_Gt_p84=float(np.percentile(r, 84)),
                           R_p50=float(np.median(per_t)) * cc.GT_PER_MT_TO_T_PER_T)
                for lbl, p, _ in markers:
                    row[f"remove_bn_{int(p)}"] = row["removal_Gt_p50"] * p          # Gt x $/t = $bn
                for tag, c in (("inner_lo", inner_lo), ("inner_hi", inner_hi), ("outer_lo", outer_lo), ("outer_hi", outer_hi)):
                    row[f"abate_bn_{tag}"] = row["N2O_not_abated_Mt_p50"] * c / 1e3   # Mt x $/t = $M -> /1e3 = $bn
                # ratio: median-of-ratio, pooled over (scenario x config); linear in P and 1/c
                med_per_t = float(np.median(per_t))                                  # Gt per Mt
                ratio = lambda p, c: med_per_t * 1e9 * p / (1e6 * c)                  # ($/yr per Mt abated)/($/yr)
                row.update(ratio_inner_min=ratio(p_lo, inner_hi), ratio_inner_max=ratio(p_hi, inner_lo),
                           ratio_inner_daccs_min=ratio(250.0, inner_hi), ratio_inner_daccs_max=ratio(600.0, inner_lo),
                           ratio_outer_min=ratio(p_lo, outer_hi), ratio_outer_max=ratio(p_hi, outer_lo),
                           ratio_of_medians_inner_daccs=(row["remove_bn_250"] / row["abate_bn_inner_hi"],
                                                         row["remove_bn_600"] / row["abate_bn_inner_lo"]))
                # overlap judged on the same statistic as the ratio (median-of-ratio): the bands
                # overlap when the cheapest removal is no dearer than the dearest abatement
                row["bands_overlap_outer"] = row["ratio_outer_min"] <= 1.0
                row["bands_overlap_inner"] = row["ratio_inner_min"] <= 1.0
                row["close_outer"] = 1.0 < row["ratio_outer_min"] <= CLOSE_RATIO
                rows.append(row)
        print(f"  {cat} done")
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(outdir, "shortfall_cost_table.csv"), index=False)

    # ---- numbers ----
    lines = ["shortfall_cost -- cost to remove vs cost to abate an N2O shortfall (2026 anchor)",
             "Sign: delta = n2o[ar6] - n2o[arm]; shortfall s = +delta for cut arms, -delta for the +25/+50% (minus) arms.",
             "Removal = Tier E, sign-flipped to the same convention. Medians pooled over (scenario x config).",
             f"Abate inner band: {INNER_MEASURE} = ${inner_lo:,.0f}-{inner_hi:,.0f}/tN2O ({inner_m['source']}; "
             f"price year: {inner_m['price_year_note']})",
             f"Abate outer band: {OUTER_MEASURE} = ${outer_lo:,.0f}-{outer_hi:,.0f}/tN2O ({outer_m['source']}; "
             f"price year: {outer_m['price_year_note']})",
             "Remove band: " + ", ".join(f"{l} ${p:.0f}" for l, p, _ in markers),
             "Ratio = remove/abate, median-of-ratio pooled over (scenario x config). 'all' = ERW $150..DACCS $600 vs inner band;"
             " 'DACCS' = $250..$600 vs inner band (the brief's framing); 'outer' = all markers vs GNOA sector band.", ""]
    hdr = (f"  {'cat':3s} {'lvl':>5s} {'N2O Mt':>7s} {'remove Gt [16-84]':>19s} {'R':>5s} | {'abate $bn (NI)':>15s} "
           f"{'remove $bn ($150-600)':>22s} | {'ratio all':>11s} {'ratio DACCS':>12s} {'ratio outer':>12s}")
    for y in YEARS:
        lines += [f"=== {y}", hdr]
        for _, r in tab[tab.year == y].iterrows():
            lines.append(f"  {r.category:3s} {r.level_pct:+5d} {r.N2O_not_abated_Mt_p50:7.2f} "
                         f"{r.removal_Gt_p50:5.2f} [{r.removal_Gt_p16:4.2f}-{r.removal_Gt_p84:4.2f}] {r.R_p50:5.0f} | "
                         f"{r.abate_bn_inner_lo:6.0f}-{r.abate_bn_inner_hi:<7.0f} "
                         f"{r.remove_bn_150:9.0f}-{r.remove_bn_600:<11.0f} | "
                         f"{r.ratio_inner_min:4.1f}-{r.ratio_inner_max:<5.1f}  {r.ratio_inner_daccs_min:4.1f}-{r.ratio_inner_daccs_max:<6.1f}"
                         f"  {r.ratio_outer_min:4.1f}-{r.ratio_outer_max:<5.1f}{'  OVERLAP(outer)' if r.bands_overlap_outer else ''}")
        lines.append("")
    # extremes
    for col, name in (("ratio_inner_max", "widest (all markers vs NI)"), ("ratio_inner_min", "narrowest (all markers vs NI)"),
                      ("ratio_outer_min", "narrowest against the GNOA outer band")):
        i = tab[col].idxmax() if "max" in col else tab[col].idxmin()
        r = tab.loc[i]
        lines.append(f"{name}: {r[col]:.2f}x at {r.category} {r.level_pct:+d}% {r.year} (R={r.R_p50:.0f})")
    ov = tab[tab.bands_overlap_outer]
    lines.append(f"Outer-band overlaps (GNOA-high vs ERW $150, ratio <= 1): {len(ov)} of {len(tab)} rows"
                 + (": " + "; ".join(f"{r.category} {r.level_pct:+d}% {r.year}" for _, r in ov.iterrows()) if len(ov) else ""))
    ib = tab[tab.bands_overlap_inner]
    lines.append(f"Inner-band overlaps (NI-high vs ERW $150, ratio <= 1): {len(ib)} of {len(tab)} rows"
                 + (": " + "; ".join(f"{r.category} {r.level_pct:+d}% {r.year}" for _, r in ib.iterrows()) if len(ib) else ""))
    cl = tab[tab.close_outer]
    lines.append(f"Close but separate (outer ratio 1.0-{CLOSE_RATIO}): {len(cl)} rows: "
                 + "; ".join(f"{r.category} {r.level_pct:+d}% {r.year} ({r.ratio_outer_min:.2f})" for _, r in cl.iterrows()))
    lines.append(f"Removal sign check: min fraction of (scenario, config) columns with removal > 0 under the convention: "
                 f"{tab.frac_removal_positive.min():.4f}")
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "shortfall_cost_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)

    # ---- figures: C1 primary, C2-C7 small multiples ----
    fs.apply_rcparams()
    for y in YEARS:
        fig = pl.figure(figsize=(13, 7.6))
        gs = fig.add_gridspec(3, 4, width_ratios=[2.2, 1, 1, 1], hspace=0.55, wspace=0.32)
        axes = {"C1": fig.add_subplot(gs[:, 0])}
        for k, cat in enumerate(CATEGORIES[1:]):
            axes[cat] = fig.add_subplot(gs[k // 3, 1 + k % 3], sharey=axes["C1"])
        # lay C2-C7 out on rows 0-1 (3 per row); row 2 holds the key
        key_ax = fig.add_subplot(gs[2, 1:]); key_ax.axis("off")
        for cat, ax in axes.items():
            d = tab[(tab.year == y) & (tab.category == cat)].set_index("level_pct").loc[[lv for _, lv in LEVELS]]
            x = np.arange(len(d))
            ax.fill_between(x, d.abate_bn_outer_lo, d.abate_bn_outer_hi, color=ABATE_COLOR, alpha=0.18, lw=0)
            ax.fill_between(x, d.abate_bn_inner_lo, d.abate_bn_inner_hi, color=ABATE_COLOR, alpha=0.55, lw=0)
            ax.fill_between(x, d.remove_bn_150, d.remove_bn_600, color=REMOVE_COLOR, alpha=0.35, lw=0)
            for _, p, _ in markers:
                ax.plot(x, d[f"remove_bn_{int(p)}"], color=REMOVE_COLOR, lw=0.6, alpha=0.8)
            ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{lv:+d}%" for lv in d.index], fontsize=7 if cat != "C1" else 9)
            ax.axvline(1.5, color="0.6", lw=0.6, ls=":")
            ax.grid(alpha=0.15)
            n = int(d.n_scenarios.iloc[0])
            ax.set_title(f"{cat}  (n={n})", loc="left", color=fs.category_ink(cat), fontsize=11 if cat == "C1" else 9)
            for xi, (_, r) in zip(x, d.iterrows()):
                big = cat == "C1"
                ax.text(xi, r.remove_bn_600 * (1.35 if big else 1.25),
                        f"x{r.ratio_inner_min:.1f}-{r.ratio_inner_max:.1f}" if big else f"{r.ratio_inner_min:.1f}-{r.ratio_inner_max:.0f}",
                        ha="center", fontsize=8 if big else 6, color="0.2", fontweight="bold" if big else None)
                if big:
                    ax.text(xi, r.abate_bn_outer_lo * 0.72, f"{r.N2O_not_abated_Mt_p50:.1f} Mt\n{r.removal_Gt_p50:.2f} Gt",
                            ha="center", va="top", fontsize=7, color="0.35")
        axes["C1"].set_ylabel("Annual cost ($bn / yr, log)".replace("$", "\\$"))
        axes["C1"].set_xlabel("Shortfall level (grid arm): N$_2$O above (-) / abatement forgone beyond (+) the AR6 pathway",
                              fontsize=8.5)
        axes["C1"].set_ylim(5, 5000)
        from matplotlib.patches import Patch
        key_ax.legend(handles=[
            Patch(color=ABATE_COLOR, alpha=0.55, label=rf"abate: nitrification inhibitors \${inner_lo:,.0f}-{inner_hi:,.0f}/t N$_2$O"),
            Patch(color=ABATE_COLOR, alpha=0.18, label=rf"abate: GNOA cropland/grassland sector \${outer_lo:,.0f}-{outer_hi:,.0f}/t N$_2$O"),
            Patch(color=REMOVE_COLOR, alpha=0.35, label=rf"remove: ERW \${p_lo:.0f} to DACCS today \${p_hi:.0f}/t CO$_2$ (thin lines = each marker)"),
        ], loc="center left", fontsize=8, frameon=False, title=f"x a-b = remove / abate, all CDR markers vs inhibitors; {y}",
            title_fontsize=8)
        fig.suptitle(f"Cost of an N$_2$O shortfall in {y}: remove the equivalent CO$_2$, or abate the N$_2$O",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.text(0.01, -0.035,
                 f"Abatement costs are present-day; R is at {y}. This is conservative: abatement should get cheaper with learning, "
                 "so today's prices understate its advantage. 2026 anchor: the only anchor\ndefined in every category at both "
                 "2050 and 2100. Measure costs are decoded from each study's own GWP100 to recover cost per physical tonne of "
                 "N$_2$O; that undoes the study's units and does not import\nGWP100 into the comparison. Shortfall from Tier B "
                 "(exact, config-invariant); removal = forcing-matched Tier E removal; medians pooled over (scenario x 841 configs); "
                 "C8 excluded (Tier E non-convergence). Annual flows, no discounting.", fontsize=7.3, color="0.35")
        fig.savefig(os.path.join(outdir, f"shortfall_cost_{y}.pdf"), dpi=130, bbox_inches="tight")
        fig.savefig(os.path.join(outdir, f"shortfall_cost_{y}.png"), dpi=130, bbox_inches="tight")
        pl.close(fig)


if __name__ == "__main__":
    main()
