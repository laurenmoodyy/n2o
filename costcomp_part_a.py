#!/usr/bin/env python
"""
costcomp_part_a.py -- Part A: the shape of the Harmsen (2019) N2O MACC,
SSP2-compatible sheets, 2050 and 2100, costs in 2024 USD per tonne N2O.

Answers: is x*(P_CDR) informative, or pinned at the ceiling?
  * decile table: marginal cost at 10%, 20%, ... coverage, up to the ceiling
  * coverage available below $100 / $1k / $10k / $100k per tN2O
  * where the curve turns vertical: local escalation per percentage point
    (log10 MC(x+1pp) - log10 MC(x)) > 1, i.e. >10x per pp

Outputs (outdir, default figures_costcomp/):
  costcomp_A_macc.{pdf,png}, costcomp_A_macc_curve.csv, costcomp_A_numbers.txt

Run: ./.venv/bin/python costcomp_part_a.py [--outdir DIR]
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

YEAR_COLOR = {2050: "#56B4E9", 2100: "#0072B2"}   # Okabe-Ito sky blue / blue, as in figure_style
COST_THRESHOLDS = (100.0, 1_000.0, 10_000.0, 100_000.0)  # $/tN2O, 2024 USD (brief's thresholds)
VERTICAL_DECADES_PER_PP = 1.0                              # ">1 order of magnitude per pp" (brief)


def escalation_profile(macc, window_pp=0.1):
    """Local escalation in decades of cost per percentage point,
    (log10 MC(x + w) - log10 MC(x)) / w, on w = 0.1 pp windows across the
    priced part of the curve. A 1 pp window averages a near-vertical wall
    with the flat terrace above it and hides the wall, so 0.1 pp is used."""
    x_first = float(macc.x[1])  # coverage at the first PRICED tabulated level; below it the
                                # curve only resolves "$0" vs "first level", so no slope exists
    xs = np.arange(np.ceil(x_first * 1000) / 10, macc.ceiling * 100 - window_pp + 1e-9, window_pp) / 100.0
    lo, hi = macc.mc(xs), macc.mc(xs + window_pp / 100.0)
    ok = (lo > 0) & np.isfinite(hi)
    return xs[ok], (np.log10(hi[ok]) - np.log10(lo[ok])) / window_pp


def vertical_spans(xs, esc, threshold=VERTICAL_DECADES_PER_PP):
    """Contiguous coverage spans where escalation exceeds `threshold` decades/pp."""
    spans, start = [], None
    for x, e in zip(xs, esc):
        if e > threshold and start is None:
            start = x
        elif e <= threshold and start is not None:
            spans.append((start, x)); start = None
    if start is not None:
        spans.append((start, xs[-1]))
    return spans


def source_breakdown(year, cost_levels_tceq=(0, 60, 1200, 3600, 4000)):
    """Coverage (pp of the six-source SSP2 baseline) supplied by each Harmsen
    source at selected native cost levels ($/tC-eq, 2010 USD)."""
    wb = cc.openpyxl.load_workbook(cc.HARMSEN_XLSX, read_only=True, data_only=True)
    base = cc._sheet_frame(wb, "SSP2 CH4 N2O baseline emissions")
    base = base[base["Year"] == year].set_index("Region")
    total = sum(base[c].astype(float).sum() for c in cc.HARMSEN_N2O_SOURCES.values())
    rows = []
    for src, col in cc.HARMSEN_N2O_SOURCES.items():
        df = cc._sheet_frame(wb, f"SSP2 N2O_{src}")
        cost_col = next(c for c in df.columns if str(c).startswith("Implementation"))
        df = df[df[df.columns[0]] == year].set_index(cost_col)
        regions = [c for c in df.columns if c in base.index]
        w = base.loc[regions, col].astype(float).values
        row = dict(source=src, baseline_share=w.sum() / total)
        for c in cost_levels_tceq:
            row[f"pp_at_{c}"] = float(df.loc[c, regions].astype(float).values @ w) / total * 100
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(macc):
    out = {"year": macc.year, "ceiling": macc.ceiling, "cost_max": macc.cost_max,
           "x_at_zero_cost": float(macc.coverage_at(0.0)),
           "first_priced_cost": float(macc.cost[1])}
    out["deciles"] = [(d / 100, float(macc.mc(d / 100)[0])) for d in range(10, 100, 10) if d / 100 <= macc.ceiling]
    out["deciles"].append((macc.ceiling, float(macc.mc(macc.ceiling)[0])))
    # Read thresholds off tabulated levels only: coverage at the highest tabulated
    # cost <= c (resolved), and at the next level up (bracket). Interpolating
    # between $0 and the first priced level would invent resolution the data lacks.
    out["below"] = []
    for c in COST_THRESHOLDS:
        i = int(np.searchsorted(macc.cost, c, side="right") - 1)
        out["below"].append((c, float(macc.x[i]), float(macc.x[min(i + 1, len(macc.x) - 1)]),
                             float(macc.cost[i])))
    xs, esc = escalation_profile(macc)
    out["vertical_spans"] = vertical_spans(xs, esc)
    out["max_escalation"] = (float(xs[np.argmax(esc)]), float(esc.max()))
    out["sources"] = source_breakdown(macc.year)
    # share of the total log-escalation (first priced level -> top) in the last N pp
    lmin, lmax = np.log10(out["first_priced_cost"]), np.log10(macc.cost_max)
    out["escalation_share_last"] = {}
    for pp in (5, 10, 20):
        c = macc.mc(macc.ceiling - pp / 100)[0]
        out["escalation_share_last"][pp] = (float(c), (lmax - np.log10(max(c, out["first_priced_cost"]))) / (lmax - lmin))
    return out


def macc_cost(macc, x):
    return float(macc.mc(x)[0])


def make_figure(maccs, summaries, outdir):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(8.2, 5.6))
    for year, m in maccs.items():
        priced = m.cost > 0
        ax.step(m.x[priced] * 100, m.cost[priced], where="post", color=YEAR_COLOR[year], lw=2.0,
                label=f"{year}  (ceiling {m.ceiling:.1%})")
        ax.axvline(m.ceiling * 100, color=YEAR_COLOR[year], lw=1.0, ls="--")
        ax.annotate(f"ceiling {year}\n{m.ceiling:.1%}", (m.ceiling * 100, m.cost_max), xytext=(4, -26),
                    textcoords="offset points", fontsize=7.5, color=fs.darken(YEAR_COLOR[year]))
        x0 = summaries[year]["x_at_zero_cost"]
        ax.plot([0, x0 * 100], [m.cost[1] * 0.33] * 2, color=YEAR_COLOR[year], lw=5, alpha=0.55,
                solid_capstyle="butt")
    ax.annotate("\\$0/t block (no-regret measures not\ntaken in SSP2; log axis cannot show 0)",
                (1, maccs[2100].cost[1] * 0.33), xytext=(0, -22), textcoords="offset points",
                fontsize=7.5, color="0.35")
    # anatomy, at Harmsen's native cost levels ($/tC-eq, 2010 USD) -- see source_breakdown()
    desert_lo, desert_hi, industrial_done = cc.usd2010_per_tceq_to_usd2024_per_tn2o([1200.0, 3600.0, 60.0])
    ax.axhspan(desert_lo, desert_hi, color="0.5", alpha=0.07, lw=0)
    ax.text(2, np.sqrt(desert_lo * desert_hi), "cost desert: +0.3-0.5 pp of coverage\nacross this whole range "
            "(1,200-3,600 USD/tC-eq, 2010)", fontsize=7.5, color="0.35", va="center")
    ax.text(2, desert_hi * 1.15, "top tranche: fertiliser + manure, equal-step ramp to ceiling", fontsize=7.5,
            color="0.35")
    ax.annotate("adipic + nitric acid fully\nabated by here (60 USD/tC-eq)", (31.5, industrial_done), xytext=(-110, 22),
                textcoords="offset points", fontsize=7.5, color="0.35",
                arrowprops=dict(arrowstyle="-", color="0.6", lw=0.7))
    for c in COST_THRESHOLDS:
        if c < maccs[2100].cost[1] * 0.25:
            continue   # below the plotted range
        ax.axhline(c, color="0.6", lw=0.6, ls=":")
        ax.text(0.5, c * 1.08, rf"\${c:,.0f}", fontsize=7, color="0.45")
    ax.set_yscale("log")
    ax.set_xlim(0, 70)
    ax.set_ylim(maccs[2100].cost[1] * 0.25, maccs[2100].cost_max * 2.5)
    ax.set_xlabel("Coverage: share of Harmsen SSP2 baseline N$_2$O abated (%)")
    ax.set_ylabel(f"Marginal abatement cost ({cc.TARGET_USD_YEAR} USD per t N$_2$O)")
    ax.legend(loc="lower right")
    ax.set_title("Harmsen et al. (2019) N$_2$O MACC, SSP2-compatible sheets, global", loc="left")
    fig.text(0.01, -0.06,
             "Emissions-weighted stack of 6 sources x 26 IMAGE regions (Harmsen SSP2 baseline weights). "
             f"Costs: 2010 USD/tC-eq (AR4) / 3.667 x 298 decoded to\nphysical N$_2$O, deflated to "
             f"{cc.TARGET_USD_YEAR} USD with the US GDP deflator (x{cc.USD2010_TO_USD2024:.3f}). Tabulated at 201 "
             "cost levels (20 USD/tC-eq steps); not extrapolated past the ceiling.", fontsize=7.5, color="0.35")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"costcomp_A_macc.{ext}"))
    pl.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(cc.PROJECT_DIR, "figures_costcomp"))
    args = ap.parse_args()
    outdir = cc.ensure_outdir(args.outdir)

    maccs = {y: cc.Macc(y) for y in cc.MACC_YEARS}
    summaries = {y: summarise(m) for y, m in maccs.items()}

    pd.concat([m.table.assign(year=y) for y, m in maccs.items()]).to_csv(
        os.path.join(outdir, "costcomp_A_macc_curve.csv"), index=False)
    make_figure(maccs, summaries, outdir)

    lines = ["costcomp Part A -- Harmsen 2019 N2O MACC shape (SSP2-compatible sheets)",
             f"Costs in {cc.TARGET_USD_YEAR} USD per tonne N2O (GDPDEF x{cc.USD2010_TO_USD2024:.4f} from 2010 USD).",
             f"Tabulation step: $20/tC-eq = ${cc.usd2010_per_tceq_to_usd2024_per_tn2o(20.0):,.0f}/tN2O -- "
             "nothing between $0 and this is resolved.", ""]
    for y, s in summaries.items():
        lines += [f"=== {y}", f"ceiling {s['ceiling']:.2%} at ${s['cost_max']:,.0f}/tN2O; "
                  f"{s['x_at_zero_cost']:.2%} at $0; first priced level ${s['first_priced_cost']:,.0f}",
                  "  coverage   marginal cost $/tN2O"]
        lines += [f"  {x:7.1%}   {c:>14,.0f}" for x, c in s["deciles"]]
        lines += ["  coverage available below threshold (absolute / share of ceiling):"]
        lines += [f"    <= ${c:>9,.0f}: {x:6.2%} ({x / s['ceiling']:5.1%} of ceiling)  [read at tabulated ${ci:,.0f}; "
                  f"next level gives {xn:.2%}]" for c, x, xn, ci in s["below"]]
        lines.append("  near-vertical spans (>1 decade of cost per pp, 0.1 pp windows):")
        for a, b in s["vertical_spans"]:
            lines.append(f"    {a:.1%} -> {b:.1%}   MC ${macc_cost(maccs[y], a):,.0f} -> ${macc_cost(maccs[y], b):,.0f}")
        if not s["vertical_spans"]:
            lines.append("    none")
        lines.append(f"  steepest 0.1pp window at {s['max_escalation'][0]:.2%}: {s['max_escalation'][1]:.1f} decades/pp")
        lines.append("  coverage by source (pp of six-source baseline) at native $/tC-eq 2010 levels 0 / 60 / 1200 / 3600 / 4000:")
        for _, r in s["sources"].iterrows():
            lines.append(f"    {r.source:10s} share {r.baseline_share:5.1%}:  " +
                         " / ".join(f"{r[f'pp_at_{c}']:5.2f}" for c in (0, 60, 1200, 3600, 4000)))
        for pp, (c, share) in s["escalation_share_last"].items():
            lines.append(f"  last {pp:2d} pp below ceiling start at ${c:,.0f}; carry {share:.0%} of the log-cost escalation")
        lines.append("")
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "costcomp_A_numbers.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
