"""
Build a global N2O marginal abatement cost (MACC) curve from Harmsen et al. (2019)
regional/source-level data, and place AR6 C1-C8 category N2O trajectories on it.

Inputs (read-only, all fetched fresh from the publisher's supplementary-material
CDN -- these are NOT part of the project's restricted pipeline files):
    macc_work/mmc1.xlsx  -- Harmsen et al. 2019 CH4/N2O MAC curves (Data in Brief supplement)
    data/AR6_Scenarios_Database_World_v1.1.csv  -- read-only, "Emissions|N2O" rows only
    data/AR6-metadata-vetted.csv                -- read-only, Category column only

Outputs:
    macc_work/harmsen_n2o_macc_global.csv
    macc_work/category_positions_and_grid_arms.csv
    macc_work/README.md (written separately)

No FaIR runs. No modification of any file outside macc_work/.
"""
import os

import pandas as pd
import openpyxl

# ---------------------------------------------------------------------------
# Judgment-call constants (all stated here explicitly, also repeated in README)
# ---------------------------------------------------------------------------
C_TO_CO2 = 3.6666666666666665      # molecular weight ratio 44/12, from Harmsen "Information" sheet
GWP_N2O_AR4 = 298                   # AR4 100-yr GWP for N2O, from Harmsen "Information" sheet
USD_2010_TO_2015 = 1.1165           # Harmsen's own inflator, from "Information" sheet (not applied by default -- costs kept in 2010 USD, see README)
OUR_EXCHANGE_RATE_TCO2_PER_TN2O = 394.0  # midpoint of the sweep's stated 389-399 range (per-task input, not derived here)

N2O_SOURCES = ["adip acid", "fertilizer", "manure", "nitr acid", "sewage", "transport"]
SSP2_BASELINE_COLS = {
    "adip acid": "N2O from adipic acid production",
    "fertilizer": "N2O from fertilizer use",
    "manure": "N2O from animal waste",
    "nitr acid": "N2O from nitric acid production",
    "sewage": "N2O Domestic sewage",
    "transport": "N2O from transport",
}
YEARS = [2015, 2020, 2050, 2100]

# Which of the workbook's two curve sets to read (Information sheet, cells E6/E7):
#   ""      -> baseline-independent sheets 'N2O_<source>': reductions relative to the
#              2015 global-average emission factor (frozen-technology reference;
#              5,796 negative cells across adipic/nitric/sewage/transport).
#   "SSP2 " -> 'SSP2 N2O_<source>': "Source-specific emission reductions in SSP2 are
#              deducted from the reductions in the baseline-independent MACs", i.e.
#              reductions relative to Harmsen's own SSP2 baseline -- the reference
#              that the weights below (the SSP2 baseline-emissions sheet) describe.
# Switched to "SSP2 " on 2026-11-13 following the stage 1 baseline-alignment finding.
# Previous outputs are kept as *__baseline_independent_2026-09-17.csv.
SHEET_PREFIX = "SSP2 "

SCRATCH = "/private/tmp/claude-501/-Users-laurenmoody-PycharmProjects-PythonProject/9a484a55-1c79-43b3-b1e3-53697457a8a0/scratchpad"


def load_source_sheet(wb, source):
    ws = wb[f"{SHEET_PREFIX}N2O_{source}"]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[1]  # row 0 is blank, row 1 is the real header
    df = pd.DataFrame(rows[2:], columns=header)
    df = df.rename(columns={"t": "year", "Implementation costs": "cost_usd_per_tCeq_2010"})
    region_cols = [c for c in df.columns if c not in ("year", "cost_usd_per_tCeq_2010")]
    return df, region_cols


def load_ssp2_baseline(wb):
    ws = wb["SSP2 CH4 N2O baseline emissions"]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    df = pd.DataFrame(rows[1:], columns=header)
    return df


def main():
    wb = openpyxl.load_workbook("mmc1.xlsx", read_only=True, data_only=True)
    baseline = load_ssp2_baseline(wb)

    source_frames = {}
    region_cols_ref = None
    for src in N2O_SOURCES:
        df, region_cols = load_source_sheet(wb, src)
        source_frames[src] = df
        region_cols_ref = region_cols  # same 26 regions in every sheet

    # ------------------------------------------------------------------
    # Build the global, emissions-weighted MACC curve for each year
    # ------------------------------------------------------------------
    global_rows = []
    n_clipped = 0
    for year in YEARS:
        # weights: SSP2 baseline emissions (Mt C-eq, AR4 GWP) per region x source, this year
        base_year = baseline[baseline["Year"] == year]
        weights = {}  # (region, source) -> Mt C-eq
        total_baseline_Ceq = 0.0
        for src in N2O_SOURCES:
            col = SSP2_BASELINE_COLS[src]
            for _, row in base_year.iterrows():
                w = float(row[col])
                weights[(row["Region"], src)] = w
                total_baseline_Ceq += w

        # cost levels are identical across all source sheets (0..4000 step 20)
        cost_levels = sorted(source_frames[N2O_SOURCES[0]][
            source_frames[N2O_SOURCES[0]]["year"] == year
        ]["cost_usd_per_tCeq_2010"].unique())

        for cost in cost_levels:
            abated_by_source = {src: 0.0 for src in N2O_SOURCES}
            for src in N2O_SOURCES:
                df = source_frames[src]
                row = df[(df["year"] == year) & (df["cost_usd_per_tCeq_2010"] == cost)]
                if row.empty:
                    continue
                row = row.iloc[0]
                for region in region_cols_ref:
                    frac = row[region]
                    if frac is None:
                        continue
                    # JUDGMENT CALL: clip negative reduction fractions to 0.
                    # Harmsen's reduction values are benchmarked against the GLOBAL AVERAGE
                    # 2015 emission factor, not each region's own factor -- so a region that
                    # already sits below the 2015 global average shows up as a negative
                    # "reduction" (it would have to get WORSE to match the benchmark).
                    # Summed literally, these negatives drag the weighted global curve below
                    # zero even at zero cost (verified: -15% at $0/tC-eq before this clip).
                    # A region cannot supply negative abatement, so we floor at 0. See README.
                    if float(frac) < 0:
                        n_clipped += 1
                    frac = max(float(frac), 0.0)
                    w = weights.get((region, src), 0.0)
                    abated_by_source[src] += frac * w

            total_abated_Ceq = sum(abated_by_source.values())
            reduction_fraction = total_abated_Ceq / total_baseline_Ceq if total_baseline_Ceq else float("nan")
            dominant_source = max(abated_by_source, key=abated_by_source.get)

            cost_per_tCeq = cost
            cost_per_tCO2e_AR4 = cost_per_tCeq / C_TO_CO2
            cost_per_tN2O = cost_per_tCO2e_AR4 * GWP_N2O_AR4
            cost_per_tCO2_equiv_ours = cost_per_tN2O / OUR_EXCHANGE_RATE_TCO2_PER_TN2O

            global_rows.append({
                "year": year,
                "cost_usd2010_per_tCeq_AR4_harmsen_native": cost_per_tCeq,
                "cost_usd2010_per_tCO2e_AR4": cost_per_tCO2e_AR4,
                "cost_usd2010_per_tN2O": cost_per_tN2O,
                "cost_usd2010_per_tCO2_equiv_ours": cost_per_tCO2_equiv_ours,
                "reduction_fraction_global": reduction_fraction,
                "dominant_source": dominant_source,
                "emissions_basis": "Harmsen SSP2 baseline (IMAGE), Mt C-eq AR4 GWP100, region x source weights",
            })

    global_df = pd.DataFrame(global_rows)
    print(f"Sheet set: {SHEET_PREFIX or 'baseline-independent '}N2O_<source>; "
          f"negative reduction cells clipped to 0: {n_clipped}")
    global_df.to_csv("harmsen_n2o_macc_global.csv", index=False)
    print("Wrote harmsen_n2o_macc_global.csv:", global_df.shape)

    # ceiling check: max reduction fraction reached at top cost bin, per year
    ceilings = global_df.sort_values("cost_usd2010_per_tCeq_AR4_harmsen_native").groupby("year")["reduction_fraction_global"].max()
    print("\nCeiling (max reduction fraction at $4000/tC-eq) by year:")
    print(ceilings)

    # ------------------------------------------------------------------
    # Interpolate: marginal cost at 25/50/75/90% for 2050 and 2100
    # ------------------------------------------------------------------
    def cost_at_fraction(year, target_frac, cost_col):
        import numpy as np
        sub = global_df[global_df["year"] == year].sort_values("reduction_fraction_global")
        # collapse duplicate x-values (flat stretches of the curve) by taking the min cost
        # at each distinct reduction fraction -- the curve is monotone non-decreasing in cost
        collapsed = sub.groupby("reduction_fraction_global")[cost_col].min().sort_index()
        x = collapsed.index.values
        y = collapsed.values
        if target_frac > x.max():
            return None  # infeasible at any price in this dataset -- ceiling below target
        return float(np.interp(target_frac, x, y))

    print("\nMarginal cost ($/tN2O) at key reduction levels:")
    for year in [2050, 2100]:
        for frac in [0.25, 0.50, 0.75, 0.90]:
            c = cost_at_fraction(year, frac, "cost_usd2010_per_tN2O")
            print(f"  year={year} frac={frac:.2f}  cost=${c}" if c is not None else f"  year={year} frac={frac:.2f}  INFEASIBLE (ceiling below this)")

    # dominant source at each of those levels
    print("\nDominant source near each level:")
    for year in [2050, 2100]:
        sub = global_df[global_df["year"] == year].sort_values("reduction_fraction_global")
        for frac in [0.25, 0.50, 0.75, 0.90]:
            near = sub.iloc[(sub["reduction_fraction_global"] - frac).abs().argsort()[:1]]
            if not near.empty:
                print(f"  year={year} frac={frac:.2f} -> dominant={near['dominant_source'].values[0]} (actual frac at that row={near['reduction_fraction_global'].values[0]:.3f})")

    # ------------------------------------------------------------------
    # AR6 category positions + grid-arm costing
    # ------------------------------------------------------------------
    cat_input = f"{SCRATCH}/n2o_with_category.csv"
    if not os.path.exists(cat_input):
        raise FileNotFoundError(
            f"{cat_input} -- the AR6 category N2O table this section needs lived in a "
            f"since-deleted session scratchpad. The global curve above HAS been written. "
            f"This section's C8-median baseline was also superseded by the stage 1 finding "
            f"(Harmsen's baseline is IMAGE 3.0.1 SSP2-Baseline), so it is not rebuilt here; "
            f"the old table is kept as category_positions_and_grid_arms__baseline_independent_2026-09-17.csv.")
    n2o_cat = pd.read_csv(cat_input)
    n2o_cat = n2o_cat[n2o_cat["Category"].notna()]
    cat_years = ["2020", "2050", "2100"]
    cat_median = n2o_cat.groupby("Category")[cat_years].median()
    print("\nAR6 category median total N2O (kt N2O/yr):")
    print(cat_median)

    arm_rows = []
    for year_str in cat_years:
        year = int(year_str)
        baseline_ktN2O = float(cat_median.loc["C8", year_str])
        for cat in sorted(cat_median.index):
            scen_ktN2O = float(cat_median.loc[cat, year_str])
            current_frac = 1.0 - scen_ktN2O / baseline_ktN2O
            for arm_pct in [0.25, 0.50, 0.75]:
                new_frac = current_frac + arm_pct * (1.0 - current_frac)
                ceiling = float(ceilings.loc[year]) if year in ceilings.index else None
                feasible = (ceiling is not None) and (new_frac <= ceiling)
                cost_tN2O = cost_at_fraction(year, new_frac, "cost_usd2010_per_tN2O") if feasible else None
                cost_tCO2e_AR4 = cost_at_fraction(year, new_frac, "cost_usd2010_per_tCO2e_AR4") if feasible else None
                cost_tCO2_ours = cost_at_fraction(year, new_frac, "cost_usd2010_per_tCO2_equiv_ours") if feasible else None
                arm_rows.append({
                    "category": cat,
                    "year": year,
                    "baseline_used": "AR6 C8 median (same ensemble, no-new-climate-policy proxy)",
                    "N2O_scenario_ktN2Oyr": scen_ktN2O,
                    "N2O_baseline_C8_ktN2Oyr": baseline_ktN2O,
                    "current_reduction_fraction": current_frac,
                    "grid_arm_pct_further_cut": arm_pct,
                    "resulting_reduction_fraction": new_frac,
                    "ceiling_this_year": ceiling,
                    "feasible_on_harmsen_curve": feasible,
                    "marginal_cost_usd2010_per_tN2O": cost_tN2O,
                    "marginal_cost_usd2010_per_tCO2e_AR4": cost_tCO2e_AR4,
                    "marginal_cost_usd2010_per_tCO2_equiv_ours": cost_tCO2_ours,
                })
    arm_df = pd.DataFrame(arm_rows)
    arm_df.to_csv("category_positions_and_grid_arms.csv", index=False)
    print("\nWrote category_positions_and_grid_arms.csv:", arm_df.shape)
    print(arm_df[arm_df["year"].isin([2050, 2100])].to_string())


if __name__ == "__main__":
    main()
