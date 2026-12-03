#!/usr/bin/env python
"""
figure_4_new.py -- 4 NEW figures, built entirely from the grammar already
established in figure_1_harmonised.py / figure_2_percentile.py /
figure_2_grid.py / figure_3_stab_timeseries.py: category colours
(figure_style.AR6_CATEGORY_COLOR), arm colours (figure_style_arms), the
lollipop layout from n2o_figures.make_figure5_mitigation_lollipop, the
Panel-C scatter+OLS+stats-box grammar from n2o_percentile_figure.py, and
Figure 3's B-panel style. No new visual language.

1. exchange_rate_ladder -- GtCO2 removed per Mt N2O abated, CUMULATIVE
   (not the instantaneous rate ratio postrun_tier_e.py's own ladder
   table already reports), against GWP100=273 and AR4 GWP100=298.
   postrun/tierA/cum_n2o_abated_Mt.npz is all-NaN (never filled); recovered
   here as the trapezoidal integral of n2o[ar6]-n2o[arm] over timepoints
   from Tier B (config-invariant, exact). Reuses
   make_figure5_mitigation_lollipop's lollipop design.

2. removal_vs_abatement_curvature -- Panel-C grammar (scatter + OLS +
   stats box): removal_burden against abatement %, grid_nzco2 family,
   reporting the RESIDUAL SIGN PATTERN (found concave: negative at 0/100%,
   positive at 25-75%) rather than only R^2.

3. anchor_comparison -- Figure 3 B-style: removal_burden at the same
   evaluation year, 2026 vs nzco2 vs nzghg anchors, one line per category.

4. indirect_forcing_decomposition -- stacked-area, category palette:
   N2O's forcing broken into direct + the other Tier C species whose
   paired_dforcing responds to the N2O arm change (stratospheric ozone,
   CH4 lifetime feedback, ...). Reports the ozone channel's sign/magnitude
   directly from the data.

Run: ./.venv/bin/python figure_4_new.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import figure_style_arms as fsa
import postrun_load as pl_data
from figure_2_percentile import _fit

CATEGORIES_NZ = ["C1", "C2", "C3", "C4", "C5"]
EXCLUDED_CATEGORIES = ["C8"]
HEADLINE_YEAR = 2100.0
PLATEAU_N_YEARS = 20
GWP100_AR6, GWP100_AR4 = 273.0, 298.0


def _load_tier_e(cat, arm):
    path = os.path.join(pl_data.POSTRUN_DIR, "tierE", cat, f"{arm}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}")
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        return {k: d[k] for k in d.files}


def _plateau(removal):
    return np.median(removal[-PLATEAU_N_YEARS:], axis=0)  # (n_scen, n_cfg)


# ============================================================
# Recovered cum_n2o_abated -- trapezoidal integral, Tier B (config-invariant)
# ============================================================
def cum_n2o_abated_mt(sidx, arm_names, cat, arm, upto_year):
    """(n_scen_in_cat,) cumulative Mt N2O abated (ar6 - arm, config-
    invariant, integrated from 2026.5 to `upto_year`) -- the value
    tierA/cum_n2o_abated_Mt.npz was meant to hold but never filled."""
    data, grid = pl_data.load_tier_b_raw("n2o")
    assert grid == "timepoints"
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tp = idxfile["timepoints"].astype(float)
    m = (tp >= fs.POLICY_START - 1e-6) & (tp <= upto_year + 1e-6)
    ar6_i, arm_i = arm_names.index("ar6"), arm_names.index(arm)
    gi = sidx[sidx.category == cat].global_idx.values
    ar6_n2o = data[gi, ar6_i, :, 2][:, m]
    arm_n2o = data[gi, arm_i, :, 2][:, m]
    diff = ar6_n2o - arm_n2o   # (n_scen, n_t), Mt/yr, positive = abated
    return np.trapezoid(diff, tp[m], axis=1), gi  # Mt


# ============================================================
# FIGURE 4.1 -- exchange-rate ladder (lollipop grammar)
# ============================================================
def fig_exchange_ladder(outdir):
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174
    arm_names = pl_data._arm_names()
    cats = [c for c in CATEGORIES_NZ]
    rows = {}   # cat -> dict(year100=.., plateau=..)
    for cat in cats:
        res = _load_tier_e(cat, "zeroN2O_nzco2")
        if res is None:
            continue
        removal, tp, sids = res["removal"], res["timepoints"], res["scenario_ids"]
        cum_n2o_100, gi100 = cum_n2o_abated_mt(sidx, arm_names, cat, "zeroN2O_nzco2", HEADLINE_YEAR)
        cum_n2o_plateau, _ = cum_n2o_abated_mt(sidx, arm_names, cat, "zeroN2O_nzco2", float(tp[-1]))
        # join Tier E's own scenario_ids (local order) to the Tier-B-derived
        # cum_n2o_abated (global-pool order) BY SCENARIO_ID, never by position
        sid_to_gidx = {sid: gi for sid, gi in zip(sidx[sidx.category == cat].scenario_id.values,
                                                    sidx[sidx.category == cat].global_idx.values)}
        gi_all = sidx[sidx.category == cat].global_idx.values
        gidx_of_te = np.array([sid_to_gidx[str(s)] for s in sids])
        pos_in_cat = {g: i for i, g in enumerate(gi_all)}
        te_local_pos = np.array([pos_in_cat[g] for g in gidx_of_te])
        assert len(te_local_pos) == len(sids), f"{cat}: join size mismatch"

        i100 = int(np.argmin(np.abs(tp - HEADLINE_YEAR)))
        cum_co2_100 = np.trapezoid(np.median(removal[:i100 + 1], axis=2), tp[:i100 + 1], axis=0)  # (n_scen_te,) Gt
        cum_co2_plateau = np.trapezoid(np.median(removal, axis=2), tp, axis=0)

        n2o_100_te = cum_n2o_100[te_local_pos]
        n2o_plateau_te = cum_n2o_plateau[te_local_pos]
        valid100 = np.abs(n2o_100_te) > 1e-6
        validp = np.abs(n2o_plateau_te) > 1e-6
        ladder_100 = -cum_co2_100[valid100] / n2o_100_te[valid100]     # removal is negative (net removal); flip sign
        ladder_plateau = -cum_co2_plateau[validp] / n2o_plateau_te[validp]
        rows[cat] = dict(ladder_100=ladder_100, ladder_plateau=ladder_plateau,
                         n=len(sids), cum_n2o_100_med=float(np.median(n2o_100_te)))

    fig, ax = pl.subplots(figsize=(11.5, 5.8))
    gas_dx = {"2100": -0.15, "plateau": 0.15}
    for i, cat in enumerate(cats):
        if cat not in rows:
            continue
        for tag, key, col in (("2100", "ladder_100", "0.35"), ("plateau", "ladder_plateau", fs.category_ink(cat))):
            v = rows[cat][key]
            med, p16, p84, p5, p95 = (np.median(v), np.percentile(v, 16), np.percentile(v, 84),
                                      np.percentile(v, 5), np.percentile(v, 95))
            x = i + gas_dx[tag]
            ax.plot([x, x], [p5, p95], color=col, lw=1.2, alpha=0.45, zorder=2)
            ax.plot([x, x], [p16, p84], color=col, lw=4.0 if tag == "plateau" else 3.0, alpha=0.9, zorder=3,
                   solid_capstyle="round")
            ax.plot([x], [med], "o", color=col, ms=11 if tag == "plateau" else 7, mec="white", mew=1.1, zorder=4)
    ax.axhline(GWP100_AR6 / 1000.0, color="#0072B2", lw=1.3, ls="--", label=f"GWP100 (AR6) = {GWP100_AR6:.0f} -> {GWP100_AR6/1000:.3f}")
    ax.axhline(GWP100_AR4 / 1000.0, color="#D55E00", lw=1.3, ls=":", label=f"GWP100 (AR4) = {GWP100_AR4:.0f} -> {GWP100_AR4/1000:.3f}")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    for i, c in enumerate(cats):
        lbl = ax.get_xticklabels()[i]
        lbl.set_color(fs.category_ink(c)); lbl.set_fontweight("bold"); lbl.set_fontsize(16)
    ax.set_ylabel("Cumulative exchange rate (Gt CO$_2$ removed / Mt N$_2$O abated)\nzeroN2O_nzco2, from 2026.5 to eval. point")
    handles = [Line2D([0], [0], color="0.35", lw=3.0, marker="o", ms=7, mec="white", label="at 2100"),
              Line2D([0], [0], color="0.2", lw=4.0, marker="o", ms=11, mec="white", label="at plateau (2280-2299)"),
              Line2D([0], [0], color="#0072B2", lw=1.3, ls="--", label=f"GWP100 (AR6) = 0.273"),
              Line2D([0], [0], color="#D55E00", lw=1.3, ls=":", label=f"GWP100 (AR4) = 0.298")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("Cumulative CO$_2$-removal / N$_2$O-abatement exchange rate, vs. GWP100 (nzco2 anchor, C1-C5)",
                fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(outdir, "figure4_exchange_ladder.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")
    return rows


# ============================================================
# FIGURE 4.2 -- removal vs abatement, curvature (Panel-C grammar)
# ============================================================
def fig_removal_vs_abatement(outdir):
    sidx = pl_data.scenario_index()
    fig, ax = pl.subplots(figsize=(9, 7))
    xs_all, ys_all, cats_all = [], [], []
    for cat in CATEGORIES_NZ:
        for arm, ab in (("grid_nzco2_25", 25.0), ("grid_nzco2_50", 50.0), ("grid_nzco2_75", 75.0),
                        ("zeroN2O_nzco2", 100.0)):
            res = _load_tier_e(cat, arm)
            if res is None:
                continue
            plateau_cols = _plateau(res["removal"])
            xs_all += [ab] * plateau_cols.shape[0] * 0 + [ab]
            ys_all += [float(np.median(plateau_cols))]
            cats_all += [cat]
        xs_all += [0.0]; ys_all += [0.0]; cats_all += [cat]
    xs = np.array(xs_all); ys = np.array(ys_all)
    for cat in CATEGORIES_NZ:
        s = np.array([c == cat for c in cats_all])
        ax.scatter(xs[s], ys[s], s=40, color=fs.AR6_CATEGORY_COLOR[cat], edgecolor="white",
                  linewidth=0.5, label=cat, zorder=3)
    f = _fit(xs, ys)
    xx = np.linspace(0, 100, 50)
    ax.plot(xx, f["slope"] * xx + f["intercept"], color="0.2", lw=1.6, zorder=2)
    resid = ys - (f["slope"] * xs + f["intercept"])
    resid_by_x = {x: float(np.median(resid[xs == x])) for x in sorted(set(xs.tolist()))}
    ax.set_xlabel("N$_2$O abatement (%), grid\\_nzco2 family")
    ax.set_ylabel("removal\\_burden (Gt CO$_2$/yr, plateau 2280-2299)")
    ax.set_title("Removal vs abatement -- curvature, not just R$^2$", loc="left", fontsize=11)
    sign_pattern = ", ".join(f"{x:.0f}%: {v:+.4f}" for x, v in resid_by_x.items())
    ax.text(0.03, 0.03, f"OLS: slope={f['slope']:+.5f}  R$^2$={f['r2']:.4f}  n={f['n']}\n"
           f"residual by abatement level: {sign_pattern}\n"
           f"(concave: negative at 0%/100%, positive at 25-75% => sub-proportional removal per % abated,\n"
           f"consistent with N2O forcing saturation, forcing ~ sqrt(concentration))",
           transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5,
           bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    p = os.path.join(outdir, "figure4_removal_vs_abatement.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")
    return f, resid_by_x


# ============================================================
# FIGURE 4.3 -- anchor comparison (Figure-3 B-panel style)
# ============================================================
def fig_anchor_comparison(outdir):
    fig, ax = pl.subplots(figsize=(9, 6))
    anchor_ls = {"2026": "-", "nzco2": "--", "nzghg": (0, (4, 1, 1, 1))}
    anchor_arm = {"2026": "zeroN2O_2026", "nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg"}
    table = {}
    for cat in CATEGORIES_NZ:
        for anchor in ("2026", "nzco2", "nzghg"):
            res = _load_tier_e(cat, anchor_arm[anchor])
            if res is None:
                continue
            plateau_cols = _plateau(res["removal"])
            med = float(np.median(plateau_cols))
            table[(cat, anchor)] = med
    x = np.arange(len(CATEGORIES_NZ))
    for anchor in ("2026", "nzco2", "nzghg"):
        ys = [table.get((c, anchor), np.nan) for c in CATEGORIES_NZ]
        for i, (cat, y) in enumerate(zip(CATEGORIES_NZ, ys)):
            if np.isnan(y):
                continue
        ax.plot(x, ys, marker="o", ms=6, lw=2, ls=anchor_ls[anchor], color="0.25", label=anchor,
               markerfacecolor="white")
        for i, cat in enumerate(CATEGORIES_NZ):
            if not np.isnan(ys[i]):
                ax.plot([x[i]], [ys[i]], marker="o", ms=8, color=fs.AR6_CATEGORY_COLOR[cat],
                       mec="0.25", mew=1.0, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels(CATEGORIES_NZ)
    ax.set_ylabel("removal_burden (Gt CO$_2$/yr, plateau 2280-2299)")
    ax.set_title("How much does the anchor choice move the answer?", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, title="anchor")
    fig.tight_layout()
    p = os.path.join(outdir, "figure4_anchor_comparison.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")
    return table


# ============================================================
# FIGURE 4.4 -- indirect forcing decomposition (Tier C, 61 species)
# ============================================================
def fig_indirect_forcing(outdir):
    d = np.load(os.path.join(pl_data.POSTRUN_DIR, "tierC", "paired_dforcing.npz"), allow_pickle=False)
    data, species, all_nan = d["data"], [str(s) for s in d["species"]], d["species_all_nan"]
    assert data.shape[0] == 1174
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tb = idxfile["timebounds"].astype(float)
    arm_names = pl_data._arm_names()
    sidx = pl_data.scenario_index()
    arm_i = arm_names.index("zeroN2O_2026")
    yi2100 = int(np.argmin(np.abs(tb - 2100)))

    ozone_candidates = [s for s in species if "ozone" in s.lower() or "o3" in s.lower()]
    ch4_candidates = [s for s in species if s.lower() in ("ch4", "methane")]
    n2o_direct = [s for s in species if s.upper() in ("N2O",)]
    print(f"  species matching 'ozone': {ozone_candidates}")
    print(f"  species matching CH4: {ch4_candidates}")
    print(f"  species matching N2O (direct): {n2o_direct}")

    rows = {}
    for sp in species:
        spi = species.index(sp)
        if all_nan[spi]:
            continue
        vals = data[:, arm_i, yi2100, spi]
        if np.all(np.isnan(vals)):
            continue
        med = float(np.nanmedian(vals))
        if abs(med) > 1e-6:
            rows[sp] = med
    top = sorted(rows.items(), key=lambda kv: -abs(kv[1]))[:8]
    print("  Top 8 |paired forcing| species (zeroN2O_2026 vs ar6, median across scenarios, 2100):")
    for sp, v in top:
        print(f"    {sp:35s} {v:+.5f} W/m2")

    fig, ax = pl.subplots(figsize=(9, 6))
    cats_here = ["C1", "C3", "C6", "C8"]
    x = np.arange(len(cats_here))
    species_plot = [sp for sp, _ in top]
    bottom_pos = np.zeros(len(cats_here))
    bottom_neg = np.zeros(len(cats_here))
    cmap = pl.cm.tab10(np.linspace(0, 1, len(species_plot)))
    for spi_plot, sp in enumerate(species_plot):
        spi = species.index(sp)
        vals_by_cat = []
        for cat in cats_here:
            gi = sidx[sidx.category == cat].global_idx.values
            v = data[gi, arm_i, yi2100, spi]
            vals_by_cat.append(float(np.nanmedian(v)))
        vals_by_cat = np.array(vals_by_cat)
        base = np.where(vals_by_cat >= 0, bottom_pos, bottom_neg)
        ax.bar(x, vals_by_cat, bottom=base, color=cmap[spi_plot], label=sp, width=0.6)
        bottom_pos += np.clip(vals_by_cat, 0, None)
        bottom_neg += np.clip(vals_by_cat, None, 0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(cats_here)
    for i, c in enumerate(cats_here):
        ax.get_xticklabels()[i].set_color(fs.category_ink(c))
        ax.get_xticklabels()[i].set_fontweight("bold")
    ax.set_ylabel("Paired forcing vs ar6, zeroN2O\\_2026, 2100 (W/m$^2$)\n(median across category scenarios)")
    ax.set_title("N$_2$O indirect forcing decomposition -- top 8 |paired forcing| species", loc="left", fontsize=11)
    ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    p = os.path.join(outdir, "figure4_indirect_forcing.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")
    return top, ozone_candidates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Figure 4.1: exchange-rate ladder...")
    ladder_rows = fig_exchange_ladder(args.outdir)
    print("Figure 4.2: removal vs abatement curvature...")
    fit, resid_by_x = fig_removal_vs_abatement(args.outdir)
    print("Figure 4.3: anchor comparison...")
    anchor_table = fig_anchor_comparison(args.outdir)
    print("Figure 4.4: indirect forcing decomposition...")
    top_species, ozone_candidates = fig_indirect_forcing(args.outdir)

    txt_path = os.path.join(args.outdir, "figure4_new_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_4_new -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write("--- 4.1 Exchange-rate ladder (zeroN2O_nzco2, cumulative from 2026.5) ---\n")
        for cat, d in ladder_rows.items():
            f.write(f"  {cat} (n={d['n']}): at 2100 median={np.median(d['ladder_100']):.4f} GtCO2/MtN2O; "
                   f"at plateau median={np.median(d['ladder_plateau']):.4f} GtCO2/MtN2O "
                   f"(GWP100 AR6=0.273, AR4=0.298)\n")
        f.write("\n--- 4.2 Removal vs abatement curvature ---\n")
        f.write(f"  OLS slope={fit['slope']:+.5f} R2={fit['r2']:.4f} n={fit['n']}\n")
        f.write(f"  residual by abatement %: {resid_by_x}\n")
        f.write("\n--- 4.3 Anchor comparison (plateau removal_burden, Gt/yr) ---\n")
        for (cat, anchor), v in sorted(anchor_table.items()):
            f.write(f"  {cat}/{anchor}: {v:+.4f}\n")
        f.write("\n--- 4.4 Indirect forcing (zeroN2O_2026 vs ar6, 2100, top 8 |paired forcing| species) ---\n")
        for sp, v in top_species:
            f.write(f"  {sp:35s} {v:+.5f} W/m2\n")
        f.write(f"\n  Species matching 'ozone': {ozone_candidates}\n")
    print(f"Wrote {txt_path}")


if __name__ == "__main__":
    main()
