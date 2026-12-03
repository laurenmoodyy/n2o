"""
n2o_forcing_decomp_diagnostics.py -- Section 0 gate + completeness check +
species ranking + ozone-sign check for the N2O forcing decomposition task.

Read-only against postrun/. Does not import or modify figure_style.py,
figure_1_v2.py/figure_2_v2.py/figure_3_v2.py, cdr_cost_parameters.py, or
postrun_load.py's internals beyond its public loader functions.
"""
import os
import gc

import numpy as np
import pandas as pd

import postrun_load as pl

POSTRUN_DIR = os.environ.get("POSTRUN_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "postrun"))
PRIMARY_ARM = "zeroN2O_2026"


def load_npz(*parts, keys=None):
    path = os.path.join(POSTRUN_DIR, *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected file not found, stopping rather than guessing.")
    with np.load(path, allow_pickle=False) as d:
        if keys is None:
            return {k: d[k] for k in d.files}
        missing = [k for k in keys if k not in d.files]
        if missing:
            raise ValueError(f"{path}: missing expected keys {missing} (present: {d.files})")
        return {k: d[k] for k in keys}


def main():
    idx = load_npz("index.npz")
    arm_names = [str(a) for a in idx["arm_names"]]
    tb = idx["timebounds"]
    print(f"[gate] arm_names ({len(arm_names)}): {arm_names}")
    assert arm_names.index("ar6") == 0 or "ar6" in arm_names, "ar6 arm must exist"
    assert PRIMARY_ARM in arm_names, f"{PRIMARY_ARM} must exist"
    i_ar6 = arm_names.index("ar6")
    i_zero = arm_names.index(PRIMARY_ARM)

    sidx = pl.scenario_index()
    print(f"[gate] scenario_index rows: {len(sidx)}  (expect 1174)")
    assert len(sidx) == 1174, f"expected 1174 scenarios, got {len(sidx)}"
    cat_counts = sidx["category"].value_counts().sort_index()
    print("[gate] category counts:\n", cat_counts.to_string())
    expected = {"C1": 90, "C2": 132, "C3": 305, "C4": 158, "C5": 210, "C6": 97, "C7": 153, "C8": 29}
    for c, n in expected.items():
        got = int(cat_counts.get(c, 0))
        assert got == n, f"category {c}: expected {n} scenarios, got {got}"
    print("[gate] category counts match the verified facts exactly.")

    # ------------------------------------------------------------------
    # Load tierC/paired_dforcing.npz -- 3.6GB uncompressed, load once
    # ------------------------------------------------------------------
    print("\n[load] postrun/tierC/paired_dforcing.npz ...")
    tc = load_npz("tierC", "paired_dforcing.npz")
    species = [str(s) for s in tc["species"]]
    species_all_nan = tc["species_all_nan"]
    data = tc["data"]  # (n_scen, n_arms, n_time, n_species) float32
    print(f"[gate] paired_dforcing.npz data shape: {data.shape} (expect (1174, 23, 551, 61))")
    assert data.shape == (1174, len(arm_names), len(tb), len(species))
    n_all_nan = int(species_all_nan.sum())
    print(f"[gate] species: {len(species)}; all-NaN count: {n_all_nan}")
    if n_all_nan:
        print("  all-NaN species:", [s for s, v in zip(species, species_all_nan) if v])
    else:
        print("  no species are entirely NaN -- every one of the 61 has at least some non-NaN forcing in ar6.")

    sp_n2o = species.index("N2O")
    sp_ozone = species.index("Ozone")
    sp_ch4 = species.index("CH4")

    # --- direction-of-difference sign test -------------------------------
    yi_2100 = int(np.argmin(np.abs(tb - 2100)))
    n2o_diff_2100 = data[:, i_zero, yi_2100, sp_n2o]
    med_n2o_diff = float(np.nanmedian(n2o_diff_2100))
    n_neg = int(np.sum(n2o_diff_2100 < 0))
    n_pos = int(np.sum(n2o_diff_2100 > 0))
    n_nan = int(np.sum(np.isnan(n2o_diff_2100)))
    print(f"\n[sign test] N2O channel, arm={PRIMARY_ARM}, year=2100, pooled across scenarios:")
    print(f"  median = {med_n2o_diff:.6f} W/m2   (negative expected if this is arm - ar6, "
          f"since zeroing N2O emissions REDUCES N2O forcing relative to ar6)")
    print(f"  n negative={n_neg}  n positive={n_pos}  n nan={n_nan}  of {len(n2o_diff_2100)}")

    # --- CO2 / CO2 FFI / CO2 AFOLU double-count check ---------------------
    print("\n[double-count check] CO2 vs CO2 FFI vs CO2 AFOLU forcing channels "
          "(median paired diff at 2100, primary arm):")
    for name in ["CO2", "CO2 FFI", "CO2 AFOLU"]:
        vals = data[:, i_zero, yi_2100, species.index(name)]
        n_nonzero = int(np.sum(np.abs(np.nan_to_num(vals)) > 1e-12))
        print(f"  {name:12s} median={np.nanmedian(vals): .8f}  n_nonzero_of_{len(vals)}={n_nonzero}")

    # ------------------------------------------------------------------
    # Completeness check: sum over species vs Tier B paired_dforcing_total
    # ------------------------------------------------------------------
    print("\n[completeness] summing 61 species channels vs tierB/paired_dforcing_total.npz p50 ...")
    tb_total = load_npz("tierB", "paired_dforcing_total.npz", keys=["data", "grid"])
    grid = str(tb_total["grid"][0])
    print(f"  tierB paired_dforcing_total grid = {grid!r}")
    assert grid == "timebounds", f"expected timebounds grid, got {grid!r}"
    p50_idx = 2  # [p5,p16,p50,p84,p95]
    tb_total_p50 = tb_total["data"][:, i_zero, :, p50_idx]  # (1174, 551)

    species_sum_all61 = np.nansum(data[:, i_zero, :, :], axis=-1)  # (1174, 551)
    diff_all61 = species_sum_all61 - tb_total_p50
    finite = np.isfinite(diff_all61) & np.isfinite(tb_total_p50)
    max_abs_all61 = float(np.nanmax(np.abs(diff_all61[finite])))
    print(f"  [all 61 species summed] max abs discrepancy vs tierB p50: {max_abs_all61:.6f} W/m2 "
          f"(n finite cells compared: {finite.sum()})")
    # locate where the max discrepancy occurs
    masked = np.where(finite, np.abs(diff_all61), -np.inf)
    flat_i = int(np.argmax(masked))
    si_max, ti_max = np.unravel_index(flat_i, masked.shape)
    srow = sidx.iloc[si_max]
    print(f"  max discrepancy at scenario={srow['scenario']} (category={srow['category']}), "
          f"timebound={tb[ti_max]:.1f}, species_sum={species_sum_all61[si_max, ti_max]:.6f}, "
          f"tierB_p50={tb_total_p50[si_max, ti_max]:.6f}")
    # distribution of the discrepancy, not just its max, to judge whether the max is a rare
    # outlier (consistent with median-of-sum != sum-of-medians at odd timepoints) or systemic
    abs_diffs = np.abs(diff_all61[finite])
    print(f"  discrepancy percentiles (W/m2): p50={np.percentile(abs_diffs,50):.6f} "
          f"p95={np.percentile(abs_diffs,95):.6f} p99={np.percentile(abs_diffs,99):.6f} "
          f"p99.9={np.percentile(abs_diffs,99.9):.6f} max={abs_diffs.max():.6f}")

    excl = {"CO2 FFI", "CO2 AFOLU"}
    keep_idx = [i for i, s in enumerate(species) if s not in excl]
    species_sum_59 = np.nansum(data[:, i_zero, :, keep_idx], axis=0)  # careful with axis order, fix below
    # np.nansum on fancy-indexed last axis: data[:, i_zero, :, keep_idx] has shape (n_keep, 1174, 551) due to
    # advanced indexing placing the fancy-index axis first -- sum over axis 0 to get (1174, 551).
    diff_59 = species_sum_59 - tb_total_p50
    finite59 = np.isfinite(diff_59) & np.isfinite(tb_total_p50)
    max_abs_59 = float(np.nanmax(np.abs(diff_59[finite59])))
    print(f"  [59 species, excluding CO2 FFI & CO2 AFOLU] max abs discrepancy vs tierB p50: {max_abs_59:.6f} W/m2")

    del tb_total, tb_total_p50
    gc.collect()

    # spot check against Tier A (raw per-config, eval years only) at 2100, config-median vs species-sum-of-medians
    print("\n[completeness, Tier A spot check] at eval_year=2100 ...")
    ta_total = load_npz("tierA", "paired_dforcing_total.npz", keys=["data", "eval_years"])
    eval_years = ta_total["eval_years"]
    yi_a = int(np.argmin(np.abs(eval_years - 2100)))
    ta_median_2100 = np.nanmedian(ta_total["data"][:, i_zero, yi_a, :], axis=-1)  # median over configs -> (1174,)
    tc_sum_2100 = species_sum_all61[:, yi_2100]
    diff_a = tc_sum_2100 - ta_median_2100
    finite_a = np.isfinite(diff_a)
    max_abs_a = float(np.nanmax(np.abs(diff_a[finite_a])))
    print(f"  Tier A: nanmedian(config axis) of paired_dforcing_total at 2100 vs "
          f"tierC species-sum at 2100: max abs discrepancy = {max_abs_a:.6f} W/m2")
    print("  NOTE: Tier C's per-species value is median-ACROSS-CONFIGS-of-the-per-config-diff, "
          "then summed across species. Tier A/B's *_total is median-across-configs of the "
          "per-config TOTAL diff (already summed across species per config). "
          "Since median is nonlinear, sum-of-medians need not equal median-of-sum exactly "
          "even though forcing itself is additive per config -- see discrepancy above.")
    del ta_total
    gc.collect()

    # ------------------------------------------------------------------
    # Top-10 species ranking at 2100, pooled across scenarios
    # ------------------------------------------------------------------
    print(f"\n[ranking] top species by |median paired diff| at 2100, arm={PRIMARY_ARM}, pooled across all 1174 scenarios:")
    med_by_species = np.nanmedian(data[:, i_zero, yi_2100, :], axis=0)  # (61,), NaN where a species has no data at all at this slice
    n_nodata = int(np.sum(np.isnan(med_by_species)))
    if n_nodata:
        print(f"  ({n_nodata} species have no non-NaN paired-diff data at 2100 for this arm: "
              f"{[species[i] for i in range(len(species)) if np.isnan(med_by_species[i])]} -- "
              f"excluded from the ranking denominator, not silently zeroed)")
    med_by_species_filled = np.nan_to_num(med_by_species, nan=0.0)
    order = np.argsort(-np.abs(med_by_species_filled))
    total_abs = float(np.nansum(np.abs(med_by_species)))
    rows = []
    for rank, si in enumerate(order, start=1):
        v = med_by_species[si]
        share = (abs(float(v)) / total_abs) if (total_abs and not np.isnan(v)) else 0.0
        rows.append((rank, species[si], float(v) if not np.isnan(v) else None, share))
    for r in rows[:10]:
        vstr = f"{r[2]:+.6f}" if r[2] is not None else "   n/a  "
        print(f"  {r[0]:2d}. {r[1]:45s} {vstr} W/m2  ({r[3]*100:5.2f}% of total |median|)")
    top10_share = sum(r[3] for r in rows[:10])
    print(f"  top-10 share of total |median|: {top10_share*100:.2f}%")
    other_share = 1 - top10_share
    print(f"  remaining 51 species ('Other' candidate) share: {other_share*100:.2f}%")

    ranking_df = pd.DataFrame(rows, columns=["rank", "species", "median_diff_2100_Wm2", "share_of_total_abs"])
    ranking_df.to_csv("n2o_forcing_decomp_species_ranking_2100.csv", index=False)
    print("  wrote n2o_forcing_decomp_species_ranking_2100.csv")

    # ------------------------------------------------------------------
    # Ozone channel sign/magnitude per category, 2100 and 2300
    # ------------------------------------------------------------------
    print(f"\n[ozone] per-category sign/magnitude, arm={PRIMARY_ARM}, N2O direct vs Ozone vs CH4:")
    yi_2300 = int(np.argmin(np.abs(tb - 2300)))
    cats = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]
    ozone_rows = []
    for cat in cats:
        gidx = sidx.loc[sidx["category"] == cat, "global_idx"].values
        for yr, yi in [(2100, yi_2100), (2300, yi_2300)]:
            n2o_med = float(np.nanmedian(data[gidx, i_zero, yi, sp_n2o]))
            oz_med = float(np.nanmedian(data[gidx, i_zero, yi, sp_ozone]))
            ch4_med = float(np.nanmedian(data[gidx, i_zero, yi, sp_ch4]))
            ozone_rows.append(dict(category=cat, n_scenarios=len(gidx), year=yr,
                                    n2o_direct_Wm2=n2o_med, ozone_Wm2=oz_med, ch4_Wm2=ch4_med,
                                    ozone_pct_of_n2o_direct=(oz_med / n2o_med * 100) if n2o_med else float("nan")))
    oz_df = pd.DataFrame(ozone_rows)
    print(oz_df.to_string(index=False))
    oz_df.to_csv("n2o_forcing_decomp_ozone_by_category.csv", index=False)
    print("  wrote n2o_forcing_decomp_ozone_by_category.csv")

    del data, tc
    gc.collect()
    print("\ndone.")


if __name__ == "__main__":
    main()
