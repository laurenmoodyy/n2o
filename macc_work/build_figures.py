"""
Figures for the Harmsen N2O MACC work (macc_work/). Reads the two CSVs this
task already produced, plus a quick recompute of per-source saturation
curves (not previously saved to disk), and writes PNGs to macc_work/figures/.

Uses the project's existing figure_style.py (project root) so these figures
match the visual language of the paper's other figures: the official IPCC
AR6 C1-C8 category palette, the same rcParams, etc. Nothing in figure_style.py
is modified -- it's only imported.

Run with the project venv's Python (matplotlib needs its libexpat fix):
    /Users/laurenmoody/PycharmProjects/PythonProject/.venv/bin/python3.14 build_figures.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root, for figure_style

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import figure_style as fs
from build_macc import (
    N2O_SOURCES, SSP2_BASELINE_COLS, C_TO_CO2, GWP_N2O_AR4,
    OUR_EXCHANGE_RATE_TCO2_PER_TN2O, load_source_sheet, load_ssp2_baseline,
)
import openpyxl

fs.apply_rcparams()
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUTDIR, exist_ok=True)

# Okabe-Ito qualitative set (same family already used for POLICY_COLOR in
# figure_style.py) -- fixed hue per N2O source, never reassigned.
SOURCE_COLOR = {
    "nitr acid":  "#0072B2",   # blue
    "adip acid":  "#56B4E9",   # sky blue -- paired with nitr acid: both industrial
    "transport":  "#E69F00",   # orange
    "sewage":     "#CC79A7",   # reddish purple
    "fertilizer": "#D55E00",   # vermillion -- paired with manure: both agricultural
    "manure":     "#009E73",   # bluish green
}
SOURCE_LABEL = {
    "nitr acid": "Nitric acid", "adip acid": "Adipic acid",
    "transport": "Transport", "sewage": "Domestic sewage",
    "fertilizer": "Fertilizer (agricultural soils)", "manure": "Manure management",
}
SOURCE_ORDER = ["nitr acid", "adip acid", "transport", "sewage", "fertilizer", "manure"]

YEAR_COLOR = {2050: "#0072B2", 2100: "#D55E00"}  # reused from POLICY_COLOR (blue / vermillion)

CAT_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]


def usd_tN2O_to_tCO2_ours(x):
    return np.asarray(x) / OUR_EXCHANGE_RATE_TCO2_PER_TN2O


def usd_tCO2_ours_to_tN2O(x):
    return np.asarray(x) * OUR_EXCHANGE_RATE_TCO2_PER_TN2O


# ---------------------------------------------------------------------
# Figure 1: Global N2O MACC curve (2050 vs 2100), with ceiling markers
# ---------------------------------------------------------------------
def fig1_global_macc(global_df):
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for year in [2050, 2100]:
        sub = global_df[global_df["year"] == year].sort_values("reduction_fraction_global")
        ax.plot(sub["reduction_fraction_global"] * 100, sub["cost_usd2010_per_tN2O"],
                color=YEAR_COLOR[year], lw=2, solid_capstyle="round", label=str(year))
        ceiling = sub["reduction_fraction_global"].max()
        top_cost = sub["cost_usd2010_per_tN2O"].max()
        ax.axvline(ceiling * 100, color=YEAR_COLOR[year], lw=0.8, ls=(0, (4, 3)), alpha=0.7)
        ax.annotate(f"ceiling {ceiling*100:.0f}%",
                    xy=(ceiling * 100, top_cost),
                    xytext=(ceiling * 100 - 2, top_cost),
                    ha="right", va="bottom", fontsize=8.5, color=YEAR_COLOR[year])

    ax.set_yscale("log")
    ax.set_xlim(0, 75)
    ax.set_xlabel("Reduction of total N$_2$O emissions (%, relative to Harmsen SSP2 baseline weights)")
    ax.set_ylabel("Marginal cost (2010 USD / tonne N$_2$O)")
    ax.set_title("Global N$_2$O marginal abatement cost curve")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    secax = ax.secondary_yaxis(
        "right",
        functions=(usd_tN2O_to_tCO2_ours, usd_tCO2_ours_to_tN2O),
    )
    secax.set_ylabel("2010 USD / tonne CO$_2$ (our exchange rate, 394 t/t)")

    ax.legend(title="Year", loc="upper left", frameon=False)
    ax.text(0.02, 0.02,
            "No reduction level exists past the ceiling at any price in this dataset.",
            transform=ax.transAxes, fontsize=8, color="0.4", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig1_global_macc_curve.png"))
    plt.close(fig)


# ---------------------------------------------------------------------
# Figure 2: Per-source saturation curves -- why the tail is agricultural
# ---------------------------------------------------------------------
def compute_source_curves(wb, baseline, years=(2050, 2100)):
    rows = []
    for year in years:
        base_year = baseline[baseline["Year"] == year]
        for src in N2O_SOURCES:
            df, regions = load_source_sheet(wb, src)
            sub = df[df["year"] == year].sort_values("cost_usd_per_tCeq_2010")
            col = SSP2_BASELINE_COLS[src]
            w = {row["Region"]: float(row[col]) for _, row in base_year.iterrows()}
            total_w = sum(w.values())
            for _, row in sub.iterrows():
                frac = sum(max(float(row[r]), 0.0) * w.get(r, 0.0) for r in regions if row[r] is not None) / total_w
                cost_tCeq = row["cost_usd_per_tCeq_2010"]
                cost_tN2O = (cost_tCeq / C_TO_CO2) * GWP_N2O_AR4
                rows.append({"year": year, "source": src, "cost_usd2010_per_tN2O": cost_tN2O,
                             "reduction_fraction_own_source": frac})
    return pd.DataFrame(rows)


def fig2_source_saturation(source_df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True)
    for ax, year in zip(axes, [2050, 2100]):
        for src in SOURCE_ORDER:
            sub = source_df[(source_df["year"] == year) & (source_df["source"] == src)].sort_values("cost_usd2010_per_tN2O")
            ax.plot(sub["cost_usd2010_per_tN2O"], sub["reduction_fraction_own_source"] * 100,
                    color=SOURCE_COLOR[src], lw=2, label=SOURCE_LABEL[src])
        ax.set_xscale("log")
        ax.set_xlim(left=10)
        ax.set_xlabel("Marginal cost (2010 USD / tonne N$_2$O, log scale)")
        ax.set_title(f"{year}")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    axes[0].set_ylabel("Reduction of that source's own emissions (%)")
    fig.suptitle("Per-source N$_2$O abatement potential: industrial sources saturate cheap,\nagricultural sources do not",
                 fontsize=11, fontweight="bold", y=1.02)
    handles = [Line2D([0], [0], color=SOURCE_COLOR[s], lw=2, label=SOURCE_LABEL[s]) for s in SOURCE_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig2_source_saturation.png"), bbox_inches="tight")
    plt.close(fig)
    source_df.to_csv(os.path.join(os.path.dirname(OUTDIR), "source_level_macc_by_year.csv"), index=False)


# ---------------------------------------------------------------------
# Figure 3: Where each AR6 category sits on the curve
# ---------------------------------------------------------------------
def fig3_category_positions(arm_df):
    pos = (arm_df.drop_duplicates(["category", "year"])
           .pivot(index="category", columns="year", values="current_reduction_fraction")
           .loc[CAT_ORDER] * 100)
    years = [2020, 2050, 2100]
    x = np.arange(len(CAT_ORDER))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for i, year in enumerate(years):
        offsets = x + (i - 1) * width
        colors = [fs.category_bright(c) for c in CAT_ORDER]
        bars = ax.bar(offsets, pos[year].values, width=width, color=colors,
                       alpha=[1.0, 0.75, 0.55][i], edgecolor="white", linewidth=0.5,
                       label=str(year))
    ax.set_xticks(x)
    ax.set_xticklabels(CAT_ORDER)
    ax.set_ylabel("N$_2$O already abated vs. AR6 C8 (no-policy proxy) (%)")
    ax.set_title("Where each AR6 category already sits on the N$_2$O abatement curve")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    # legend explaining the opacity encodes year (color already means category elsewhere)
    alpha_handles = [Line2D([0], [0], marker="s", color="none", markerfacecolor="0.3",
                             markeredgecolor="none", markersize=10, alpha=a, label=str(y))
                      for y, a in zip(years, [1.0, 0.75, 0.55])]
    ax.legend(handles=alpha_handles, title="Year", loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig3_category_positions.png"))
    plt.close(fig)


# ---------------------------------------------------------------------
# Figure 4: Cost of the +25% grid arm, by category -- the headline spread
# ---------------------------------------------------------------------
def fig4_grid_arm_cost(arm_df):
    sub = arm_df[(arm_df["grid_arm_pct_further_cut"] == 0.25) & (arm_df["year"].isin([2050, 2100]))].copy()
    sub = sub.set_index(["category", "year"])["marginal_cost_usd2010_per_tN2O"].unstack("year").loc[CAT_ORDER]

    x = np.arange(len(CAT_ORDER))
    width = 0.35
    any_infeasible = False
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for i, year in enumerate([2050, 2100]):
        vals = sub[year].values
        feasible = ~np.isnan(vals)
        ax.bar(x[feasible] + (i - 0.5) * width, vals[feasible], width=width,
               color=YEAR_COLOR[year], label=str(year), edgecolor="white", linewidth=0.5)
        infeasible = ~feasible
        if infeasible.any():
            any_infeasible = True
            ax.scatter(x[infeasible] + (i - 0.5) * width, np.full(infeasible.sum(), ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 6000),
                       marker="x", color=YEAR_COLOR[year], s=50, zorder=5)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(CAT_ORDER)
    ax.set_ylabel("Marginal cost of a further 25%-of-remaining-N$_2$O cut\n(2010 USD / tonne N$_2$O, log scale)")
    ax.set_title("Cost of the grid-arm cut, starting from each category's own position")
    ax.legend(title="Year", loc="upper left", frameon=False)
    if any_infeasible:
        ax.text(0.98, 0.95, "x = infeasible (would exceed that year's ceiling)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.4")
    else:
        ax.text(0.98, 0.95, "All eight categories can still reach this +25% arm within the curve's ceiling.\n(The +50% and +75% arms cannot -- see category_positions_and_grid_arms.csv)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="0.4")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig4_grid_arm_cost_spread.png"))
    plt.close(fig)


def main():
    global_df = pd.read_csv("harmsen_n2o_macc_global.csv")
    arm_df = pd.read_csv("category_positions_and_grid_arms.csv")

    wb = openpyxl.load_workbook("mmc1.xlsx", read_only=True, data_only=True)
    baseline = load_ssp2_baseline(wb)
    source_df = compute_source_curves(wb, baseline)

    fig1_global_macc(global_df)
    fig2_source_saturation(source_df)
    fig3_category_positions(arm_df)
    fig4_grid_arm_cost(arm_df)
    print("Wrote 4 figures to", OUTDIR)


if __name__ == "__main__":
    main()
