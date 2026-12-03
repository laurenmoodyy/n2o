#!/usr/bin/env python
"""
costcomp_part_d.py -- Part D: the shortfall framing. What does FAILING to
abate cost, using the sweep's own measured data and no MACC?

For each grid arm, per category, at 2050 and 2100:
    shortfall  |n2o[ar6] - n2o[arm]|  MtN2O/yr   Tier B (config-invariant -> exact)
    removal    |Tier E removal|       GtCO2/yr   forcing-matched substitute
    cost       removal x P_CDR        $bn/yr     at each CDR_COST_MARKER
Reading the arms as shortfalls:
    grid_*_25/50/75, zeroN2O_*  -- abatement the arm delivers beyond the AR6
        pathway; if it is NOT delivered, this removal is what replaces it
    grid_2026_minus25/minus50   -- N2O 25/50% ABOVE the AR6 pathway; the
        removal that restores the scenario's own climate outcome
Central values: median pooled over (scenario x config) within the category;
16-84% alongside. Scenarios whose arm has not started by the year (nz
anchors before net zero) are excluded and counted.
1 GtCO2/yr x 1 $/tCO2 = $1bn/yr.

Outputs: costcomp_D_shortfall.{pdf,png}, costcomp_D_shortfall.csv, costcomp_D_numbers.txt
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

YEARS = (2050, 2100)
CATEGORIES = cc.ALL_2026_CATEGORIES          # C1-C7; C8 excluded, as in figure_7_forcing_matched
FAMILIES = {
    "2026":  ["grid_2026_minus50", "grid_2026_minus25", "grid_2026_25", "grid_2026_50", "grid_2026_75", "zeroN2O_2026"],
    "nzco2": ["grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75", "zeroN2O_nzco2"],
    "nzghg": ["grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75", "zeroN2O_nzghg"],
}
ARM_STEP = {"minus50": "+50% N2O", "minus25": "+25% N2O", "25": "25% cut", "50": "50% cut", "75": "75% cut"}
MIN_ACTIVE_MT = 1e-3


def arm_label(arm):
    return "100% cut" if arm.startswith("zeroN2O") else ARM_STEP[arm.split("_")[-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_costcomp"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)
    markers = cdrcost.CDR_COST_MARKERS

    rows = []
    for cat in CATEGORIES:
        for anchor, arms in FAMILIES.items():
            if anchor != "2026" and cat not in cc.NZ_CATEGORIES:
                continue
            for arm in arms:
                ra = cc.removal_and_abated(cat, arm, YEARS)
                if ra is None:
                    continue
                for y in YEARS:
                    removal, abated = ra[y]["removal"], ra[y]["abated"]
                    active = np.abs(abated) > MIN_ACTIVE_MT
                    row = dict(category=cat, anchor=anchor, arm=arm, step=arm_label(arm), year=y,
                               n_scen=int(active.sum()), n_not_started=int((~active).sum()))
                    if active.any():
                        # shortfall and removal magnitudes, paired per (scenario, config)
                        shortfall = np.abs(abated[active])
                        rem = np.abs(removal[active])
                        rem_flat = rem[np.isfinite(rem)]
                        row.update(shortfall_MtN2O_p50=float(np.median(shortfall)),
                                   shortfall_MtN2O_p16=float(np.percentile(shortfall, 16)),
                                   shortfall_MtN2O_p84=float(np.percentile(shortfall, 84)),
                                   removal_GtCO2_p50=float(np.median(rem_flat)),
                                   removal_GtCO2_p16=float(np.percentile(rem_flat, 16)),
                                   removal_GtCO2_p84=float(np.percentile(rem_flat, 84)))
                        for lbl, p, _ in markers:
                            # cost is linear in removal, so its percentiles are removal's x P
                            for q in ("p16", "p50", "p84"):
                                row[f"cost_bn_{q}_{int(p)}"] = row[f"removal_GtCO2_{q}"] * p
                    rows.append(row)
        print(f"  {cat} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "costcomp_D_shortfall.csv"), index=False)

    # ---- numbers ----
    prices = [int(p) for _, p, _ in markers]
    lines = ["costcomp Part D -- shortfall framing (Tier B shortfall, Tier E removal; no MACC)",
             "Median pooled over (scenario x config) within category [16-84%]. Cost $bn/yr = removal GtCO2/yr x P $/tCO2.",
             f"Markers: " + ", ".join(f"{l} ${p:.0f}" for l, p, _ in markers), ""]
    for y in YEARS:
        for anchor in FAMILIES:
            sub = df[(df.year == y) & (df.anchor == anchor) & (df.n_scen > 0)]
            if sub.empty:
                lines.append(f"=== {y}, {anchor} anchor: no scenario has started this family by {y}")
                continue
            lines.append(f"=== {y}, {anchor} anchor")
            lines.append(f"  {'cat':3s} {'step':9s} {'n':>4s} {'shortfall Mt':>13s} {'removal Gt/yr [16-84]':>24s} | "
                         + "  ".join(f"${p}:{'$bn/yr':>7s}" for p in prices))
            for _, r in sub.iterrows():
                lines.append(f"  {r.category:3s} {r.step:9s} {r.n_scen:4d} {r.shortfall_MtN2O_p50:13.2f} "
                             f"{r.removal_GtCO2_p50:8.2f} [{r.removal_GtCO2_p16:5.2f}-{r.removal_GtCO2_p84:5.2f}] | "
                             + "  ".join(f"${p}:{r[f'cost_bn_p50_{p}']:7.0f}" for p in prices))
            lines.append("")
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "costcomp_D_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)

    # ---- figure: removal and cost vs shortfall, 2026 family, both years ----
    fs.apply_rcparams()
    fig, axs = pl.subplots(1, 2, figsize=(12, 5.0))
    sub = df[(df.anchor == "2026") & (df.n_scen > 0)]
    for y, mk in zip(YEARS, ("o", "s")):
        for cat in CATEGORIES:
            d = sub[(sub.year == y) & (sub.category == cat)].sort_values("shortfall_MtN2O_p50")
            if d.empty:
                continue
            col = fs.category_ink(cat)
            axs[0].errorbar(d.shortfall_MtN2O_p50, d.removal_GtCO2_p50,
                            yerr=[d.removal_GtCO2_p50 - d.removal_GtCO2_p16, d.removal_GtCO2_p84 - d.removal_GtCO2_p50],
                            color=col, marker=mk, ms=4.5, lw=1.1, ls="-" if y == 2100 else ":", capsize=0,
                            mfc=col if y == 2100 else "white",
                            label=f"{cat}" if y == 2100 else None)
    axs[0].set_xlabel("N$_2$O abatement shortfall (Mt N$_2$O / yr)")
    axs[0].set_ylabel("Removal that substitutes (Gt CO$_2$ / yr)")
    axs[0].set_title("A.  Removal required by an abatement shortfall", loc="left")
    axs[0].legend(ncol=2, fontsize=8, title="filled/solid 2100; hollow/dotted 2050", title_fontsize=7.5)
    # panel B: cost at each marker, pooled across C1-C5 per step (median of category medians shown as points)
    d2100 = sub[(sub.year == 2100) & sub.category.isin(cc.NZ_CATEGORIES)]
    steps = ["+25% N2O", "25% cut", "50% cut", "+50% N2O", "75% cut", "100% cut"]
    g = d2100.groupby("step")[["shortfall_MtN2O_p50", "removal_GtCO2_p50"]].median().reindex(steps).dropna()
    g = g.sort_values("shortfall_MtN2O_p50")
    colors = ["#CC79A7", "#009E73", "#E69F00", "#D55E00"]
    for (lbl, p, _), c in zip(markers, colors[::-1]):
        axs[1].plot(g.shortfall_MtN2O_p50, g.removal_GtCO2_p50 * p, marker="o", ms=4.5, color=c, lw=1.6,
                    label=rf"{lbl} (\${p:.0f}/tCO$_2$)")
    for st, r in g.iterrows():
        axs[1].annotate(st.replace("N2O", "N$_2$O"), (r.shortfall_MtN2O_p50, r.removal_GtCO2_p50 * max(pp for _, pp, _ in markers)),
                        xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color="0.4")
    axs[1].set_xlabel("N$_2$O abatement shortfall at 2100 (Mt N$_2$O / yr)")
    axs[1].set_ylabel("Annual cost of the substituting removal (\\$bn / yr)")
    axs[1].set_title("B.  What the shortfall costs, 2100 (C1-C5)", loc="left")
    axs[1].legend(fontsize=7.5, loc="upper left")
    fig.text(0.01, -0.07, "Shortfall = |N$_2$O(AR6) - N$_2$O(arm)| from Tier B (exact: emissions are config-invariant); removal = "
             "forcing-matched Tier E removal, median pooled over (scenario x 841 configs), bars 16-84%.\n2026-anchored grid arms; "
             "'+25/+50% N$_2$O' are arms 25/50% ABOVE each scenario's pathway, the cut arms are abatement beyond it. Panel B: "
             "median of C1-C5 category medians per step. Annual flows, no discounting.", fontsize=7.3, color="0.35")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"costcomp_D_shortfall.{ext}"))
    pl.close(fig)


if __name__ == "__main__":
    main()
