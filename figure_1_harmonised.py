#!/usr/bin/env python
"""
figure_1_harmonised.py -- reproduces n2o_figures.py's make_figure1 /
make_figure1_6panel / make_figure1_by_gas, UNCHANGED in design, sourced
from the new consolidated postrun/tierB/ instead of a subprocess-import of
the raw AR6 v1.1 database.

THE ONE SUBSTANTIVE CHANGE (per the 2026-09-23 brief): the original
subprocess-imports N2O_scenario_exploration.py to read its module-level
ar6_co2_total/ar6_ch4_total/ar6_n2o_total DataFrames -- raw AR6 v1.1,
pre-migration. The whole pipeline now runs on AR6-harmonised emissions, so
this figure reads the `ar6` arm from Tier B (the harmonised emissions as
fed to FaIR) instead -- consistent with the sweep by construction, not by
a matching argument. Emissions are config-invariant (reconfirmed below for
every category, not assumed), so the Tier B p50 column is used and is
exact, not an approximation; the spread plotted is across scenarios within
a category, exactly as before. The three-subprocess machinery is dropped
entirely -- it existed only to re-import the raw database repeatedly,
which no longer happens.

END YEAR: the original ends at the last AR6 year (2099.5). Tier B runs to
2299.5, but post-2100 is freeze-forward and flat by construction (checked
directly: max per-timepoint std across all post-2100 points, N2O/ar6, is
~0). Panels are kept ending at 2099.5, unchanged from the original, so the
box-whisker still means "2099.5 spread" exactly as before -- noted again
in the suptitle.

Categories: all eight (C1-C8) for the "all-category" and by-gas variants,
per the 2026-09-23 brief -- the flagship 3-panel keeps C1/C3/C6 (the
original's own selection, unchanged).

Run: ./.venv/bin/python figure_1_harmonised.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import figure_style as fs
import postrun_load as pl_data

fs.apply_rcparams()

CATEGORIES = ["C1", "C3", "C6"]                       # unchanged from the original
FIG1_CATEGORIES_8 = [f"C{i}" for i in range(1, 9)]     # was C1-C6; now all 8, per the 2026-09-23 brief
FIG1_CATEGORIES_6 = [f"C{i}" for i in range(1, 7)]     # C1-C6, the original 6-panel's own category set
END_YEAR = 2099.5                                      # unchanged: keeps the box-whisker meaning "2099.5 spread"

_CAT_DESC = {
    "C1": "1.5°C at >50%, no/limited overshoot", "C2": "1.5°C at >50%, high overshoot",
    "C3": "2°C at >67%", "C4": "2°C at >50%", "C5": "2.5°C at >50%",
    "C6": "3°C at >50%", "C7": "4°C at >50%", "C8": "exceed 4°C at >=50%",
}


def _cat_title(cat):
    return f"{cat}   ({_CAT_DESC[cat]})"


def _n_note(all_data):
    return "  ·  ".join(f"{c} n={all_data[c]['n_scenarios']}" for c in all_data)


def _endpoint_label(ax, x_end, y_end, x_box, y_text, base_label, color, fontsize=8):
    ax.plot([x_end], [y_end], marker="o", color=color, ms=5, mec="white",
            mew=0.6, zorder=5, clip_on=False)
    ax.text(x_box, y_text, f"{base_label}\n{y_end - 100:+.0f}%", ha="center",
            va="bottom", fontsize=fontsize, fontweight="bold", color=color, clip_on=False)


# ============================================================
# Data loading -- Tier B, ar6 arm, config-invariant p50 column.
# Preserves the inventory work: pool-size assertion, config-invariance
# assertion, and the fast-path-vs-tier_b_long() validation.
# ============================================================
def _validate_fast_path():
    long_df = pl_data.tier_b_long(["n2o"], categories=["C1"], arms=["ar6"], years=[2020.5, 2060.5, 2099.5])
    assert len(long_df) > 0
    sidx = pl_data.scenario_index()
    arm_names = pl_data._arm_names()
    data, grid = pl_data.load_tier_b_raw("n2o")
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    time_axis = idxfile["timepoints"] if grid == "timepoints" else idxfile["timebounds"]
    c1 = sidx[sidx.category == "C1"].set_index("scenario_id")
    for _, row in long_df.iterrows():
        gi = int(c1.loc[row.scenario_id, "global_idx"])
        yi = int(np.argmin(np.abs(time_axis - row.year)))
        fast = data[gi, arm_names.index("ar6"), yi, :]
        slow = np.array([row.p5, row.p16, row.p50, row.p84, row.p95])
        assert np.allclose(fast, slow, equal_nan=True), (
            f"fast-path/long-form MISMATCH scenario_id={row.scenario_id!r} year={row.year}: "
            f"fast={fast} long-form={slow}")
    print(f"  fast-path validated against tier_b_long() on {len(long_df)} rows: exact agreement")


def _figure1_load_all(cats=None):
    """Same output contract as the original: {cat: {'years', 'pct', 'n_scenarios'}}.
    pct[gas] is (n_scenarios, n_years), % of the across-scenario 2025.5
    median -- identical normalisation convention to the original."""
    cats = list(cats) if cats is not None else CATEGORIES
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174, f"scenario_index.npz has {len(sidx)} scenarios, expected 1174 (merged pool)"
    arm_names = pl_data._arm_names()
    ar6_i = arm_names.index("ar6")

    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp_full = idxfile["timepoints"].astype(float)
    mask = tp_full <= END_YEAR
    years = tp_full[mask]

    raw = {}
    for var in ("co2_ffi", "co2_afolu", "ch4", "n2o"):
        data, grid = pl_data.load_tier_b_raw(var)
        assert data.shape[0] == 1174, f"tierB/{var}.npz scenario axis is {data.shape[0]}, expected 1174"
        assert grid == "timepoints", f"tierB/{var}.npz grid={grid!r}, expected 'timepoints'"
        block = data[:, ar6_i, :, :].astype(np.float64)
        p50 = block[:, :, 2]
        others = block[:, :, [0, 1, 3, 4]]
        assert np.allclose(others, p50[:, :, None], equal_nan=True), (
            f"tierB/{var}.npz, ar6 arm: NOT config-invariant across all 1174 scenarios -- "
            f"the Figure 1 p50-column shortcut is invalid for this variable.")
        raw[var] = p50[:, mask]  # (1174, n_years)

    all_data = {}
    for cat in cats:
        gi = sidx[sidx.category == cat].global_idx.values
        assert len(gi) > 0, f"category {cat!r} has zero scenarios"
        co2 = raw["co2_ffi"][gi] + raw["co2_afolu"][gi]
        pct_by_gas = {}
        ref_idx = int(np.argmin(np.abs(years - 2025.5)))
        for gas, arr in (("CO2", co2), ("CH4", raw["ch4"][gi]), ("N2O", raw["n2o"][gi])):
            ref = np.median(arr[:, ref_idx])
            pct_by_gas[gas] = arr / ref * 100.0
        all_data[cat] = {"years": years, "pct": pct_by_gas, "n_scenarios": len(gi)}
    return all_data


def _figure1_shared_ylim(all_data):
    lo, hi = np.inf, -np.inf
    for cat in all_data:
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]
            lo = min(lo, float(np.percentile(pct, 5, axis=0).min()))
            hi = max(hi, float(np.percentile(pct, 95, axis=0).max()))
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


# ============================================================
# The three original panel designs -- UNCHANGED layout/styling.
# ============================================================
def make_figure1(all_data, shared_ylim, with_ci, outdir, out_name, box_center="mean"):
    fig, axes = pl.subplots(1, 3, figsize=(18, 5.5))
    box_x_offset = {"CO2": 4, "CH4": 11, "N2O": 18}
    box_w = 1.0
    for ax, cat in zip(axes, CATEGORIES):
        years = all_data[cat]["years"]
        end_idx = len(years) - 1
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
        shades = fs.gas_shades(cat)
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]
            pct_med = np.median(pct, axis=0)
            color = shades[gas]
            ax.plot(years, pct_med, color=color, lw=2, label=fs.GAS_LABEL[gas], zorder=3)
            if with_ci:
                ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                color=color, alpha=0.15, lw=0, zorder=2)
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[gas]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], pct_med[end_idx], x, p95 + 2, fs.GAS_LABEL[gas], color)
        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        ax.set_title(_cat_title(cat), fontsize=13, fontweight="bold", color=fs.category_ink(cat))
        ax.set_xlabel("Year")
        ax.set_ylabel("% of 2025 emissions" if ax is axes[0] else "")
        ax.set_xlim(2020, years.max())
        ax.set_ylim(*shared_ylim)
    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6-HARMONISED driving-scenario emissions{ci_note} -- median across category scenarios, "
                f"before any policy divergence\n(Tier B, ar6 arm, config-invariant; box-whisker at right = "
                f"2099.5 spread{bc_note}; grey = pre-policy_start; {_n_note(all_data)})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(outdir, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def make_figure1_8panel(all_data, shared_ylim, with_ci, outdir, out_name, cats=None, box_center="mean",
                        shades_fn=None):
    cats = list(cats) if cats is not None else FIG1_CATEGORIES_8
    shades_fn = shades_fn or fs.gas_shades
    ncol = 3
    nrow = int(np.ceil(len(cats) / ncol))
    fig, axes = pl.subplots(nrow, ncol, figsize=(18, 5.5 * nrow), squeeze=False)
    box_x_offset = {"CO2": 4, "CH4": 11, "N2O": 18}
    box_w = 1.0
    for k, cat in enumerate(cats):
        ax = axes[k // ncol][k % ncol]
        years = all_data[cat]["years"]
        end_idx = len(years) - 1
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
        shades = shades_fn(cat)
        for gas in ("CO2", "CH4", "N2O"):
            pct = all_data[cat]["pct"][gas]
            color = shades[gas]
            med = np.median(pct, axis=0)
            ax.plot(years, med, color=color, lw=2, label=fs.GAS_LABEL[gas], zorder=3)
            if with_ci:
                ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                color=color, alpha=0.15, lw=0, zorder=2)
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[gas]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], med[end_idx], x, p95 + 2, fs.GAS_LABEL[gas], color, fontsize=10.5)
        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        ax.set_title(_cat_title(cat), fontsize=13.5, fontweight="bold", color=fs.category_ink(cat), pad=8)
        ax.set_xlim(2020, years.max())
        ax.set_ylim(*shared_ylim)
        if k % ncol == 0:
            ax.set_ylabel("% of 2025 emissions")
        if k // ncol == nrow - 1 or k + ncol >= len(cats):
            ax.set_xlabel("Year")
    for k in range(len(cats), nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)
    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6-HARMONISED driving-scenario emissions by category{ci_note} -- median across each "
                f"category's scenarios, before any policy divergence\n(Tier B, ar6 arm; box-whisker at right "
                f"= 2099.5 spread{bc_note}; grey = pre-policy_start; {_n_note(all_data)})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.2)
    out_path = os.path.join(outdir, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def make_figure1_by_gas(all_data, shared_ylim, with_ci, outdir, out_name, cats=None, box_center="mean"):
    cats = list(cats) if cats is not None else FIG1_CATEGORIES_8
    gases = ("CO2", "CH4", "N2O")
    fig, axes = pl.subplots(1, 3, figsize=(18, 5.5))
    box_x_offset = {c: 4 + 7 * i for i, c in enumerate(cats)}   # stagger N categories, was fixed 3
    box_w = 1.0
    years_max = max(all_data[c]["years"].max() for c in cats)
    for ax, gas in zip(axes, gases):
        ax.axvspan(2020, 2026.5, color="lightgrey", alpha=0.35, zorder=0)
        for cat in cats:
            years = all_data[cat]["years"]
            end_idx = len(years) - 1
            pct = all_data[cat]["pct"][gas]
            color = fs.gas_shades(cat)["CH4"]
            med = np.median(pct, axis=0)
            ax.plot(years, med, color=color, lw=2, zorder=3, label=f"{cat}  (n={all_data[cat]['n_scenarios']})")
            if with_ci:
                ax.fill_between(years, np.percentile(pct, 5, axis=0), np.percentile(pct, 95, axis=0),
                                color=color, alpha=0.13, lw=0, zorder=2)
            end_vals = pct[:, end_idx]
            p5, p95 = np.percentile(end_vals, [5, 95])
            p25, p75 = np.percentile(end_vals, [25, 75])
            center_v = np.median(end_vals) if box_center == "median" else np.mean(end_vals)
            x = years[end_idx] + box_x_offset[cat]
            ax.plot([x, x], [p5, p95], color=color, lw=2, clip_on=False)
            ax.fill_betweenx([p25, p75], x - box_w, x + box_w, color=color, alpha=0.6, clip_on=False)
            ax.plot([x - box_w, x + box_w], [center_v, center_v], color="black", lw=2, clip_on=False)
            _endpoint_label(ax, years[end_idx], med[end_idx], x, p95 + 2, cat, color)
        ax.axhline(100, color="gray", lw=0.9, ls="--", alpha=0.7)
        ax.axhline(0, color="lightgrey", lw=0.9)
        ax.axvline(2026.5, color="k", ls="--", lw=0.7)
        ax.set_title(fs.GAS_LABEL[gas], fontsize=13, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel("% of 2025 emissions" if ax is axes[0] else "")
        ax.set_xlim(2020, years_max)
        ax.set_ylim(*shared_ylim)
    ci_note = " with 5-95% bands" if with_ci else ""
    bc_note = ", box centre = median" if box_center == "median" else ""
    fig.suptitle(f"AR6-HARMONISED driving-scenario emissions by gas{ci_note} -- median across each category's "
                f"scenarios, before any policy divergence\n(Tier B, ar6 arm; right-edge box-whisker = 2099.5 "
                f"spread per category{bc_note}; grey = pre-policy_start; {_n_note(all_data)})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = os.path.join(outdir, out_name)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Validating fast path against tier_b_long()...")
    _validate_fast_path()

    print("Loading Tier B ar6-arm emissions, C1/C3/C6 + all 8 categories...")
    data_3 = _figure1_load_all(CATEGORIES)
    data_8 = _figure1_load_all(FIG1_CATEGORIES_8)
    ylim_3 = _figure1_shared_ylim(data_3)
    ylim_8 = _figure1_shared_ylim(data_8)

    make_figure1(data_3, ylim_3, False, args.outdir, "figure1_C1C3C6.png")
    make_figure1(data_3, ylim_3, True, args.outdir, "figure1_C1C3C6_ci.png")
    make_figure1_8panel(data_8, ylim_8, False, args.outdir, "figure1_8panel.png")
    make_figure1_8panel(data_8, ylim_8, True, args.outdir, "figure1_8panel_ci.png")
    make_figure1_by_gas(data_8, ylim_8, False, args.outdir, "figure1_by_gas.png")

    # ---- 6-panel (C1-C6), two colour variants ----
    print("Loading Tier B ar6-arm emissions, C1-C6 (6-panel variants)...")
    data_6 = _figure1_load_all(FIG1_CATEGORIES_6)
    ylim_6 = _figure1_shared_ylim(data_6)
    make_figure1_8panel(data_6, ylim_6, False, args.outdir, "figure1_6panel.png",
                        cats=FIG1_CATEGORIES_6, shades_fn=fs.gas_shades)
    make_figure1_8panel(data_6, ylim_6, True, args.outdir, "figure1_6panel_ci.png",
                        cats=FIG1_CATEGORIES_6, shades_fn=fs.gas_shades)
    make_figure1_8panel(data_6, ylim_6, False, args.outdir, "figure1_6panel_n2o_highlight.png",
                        cats=FIG1_CATEGORIES_6, shades_fn=fs.gas_shades_n2o_highlight)
    make_figure1_8panel(data_6, ylim_6, True, args.outdir, "figure1_6panel_n2o_highlight_ci.png",
                        cats=FIG1_CATEGORIES_6, shades_fn=fs.gas_shades_n2o_highlight)

    # ---- companion numbers ----
    txt_path = os.path.join(args.outdir, "figure1_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_1_harmonised -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write("Source: postrun/tierB/{co2_ffi,co2_afolu,ch4,n2o}.npz, arm='ar6', p50 column "
               "(config-invariant, verified for all 1174 scenarios -- exact, not an approximation).\n")
        f.write(f"End year: {END_YEAR} (matches the original AR6-only figure; Tier B continues to 2299.5 "
               "but is freeze-forward/flat post-2100 by construction).\n")
        f.write("Normalisation: % of the across-scenario MEDIAN at 2025.5 (not per-scenario) -- same "
               "convention as the original.\n\n")
        for cat in FIG1_CATEGORIES_8:
            f.write(f"--- {cat} (n={data_8[cat]['n_scenarios']}) ---\n")
            for gas in ("CO2", "CH4", "N2O"):
                pct = data_8[cat]["pct"][gas]
                end_vals = pct[:, -1]
                f.write(f"  {gas}: 2099.5 median={np.median(end_vals):+.1f}%  "
                       f"[p5={np.percentile(end_vals,5):+.1f}, p95={np.percentile(end_vals,95):+.1f}]\n")
            f.write("\n")
    print(f"Wrote {txt_path}")


if __name__ == "__main__":
    main()
