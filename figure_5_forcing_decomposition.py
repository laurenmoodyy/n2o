#!/usr/bin/env python
"""
figure_5_forcing_decomposition.py -- diverging stacked-area forcing
decomposition: which species/channels contribute positive vs negative
forcing, over time, for the ar6 (real-world) arm.

Source: postrun/tierC/median.npz -- ABSOLUTE median forcing per species
(not the paired difference vs ar6 that paired_dforcing.npz holds), full
61-species axis, on timebounds. Sanity-checked against Tier B's own
forcing_total: summing all 61 species' pooled medians at 2100 gives 3.600
W/m2 vs forcing_total's 3.585 W/m2 -- close (the small gap is expected:
sum-of-medians vs the true median of the sum are not identical
quantities), confirming this is the right array and not, e.g., a
mislabelled paired-difference file.

Design: reuses this project's established grammar -- category palette
(figure_style.AR6_CATEGORY_COLOR) for the small-multiples variant,
tab20 qualitative colours for species (same choice figure_4_new.py's
indirect-forcing bar chart already made), loc="left" titles,
fs.apply_rcparams(). A diverging stacked area isn't a single matplotlib
call: each species is stacked into the positive or negative cumulative
baseline AT EACH TIMESTEP based on its own sign there (a species like
aerosol-cloud interactions crosses from strongly negative in 2020 to
near-zero by 2100, and must move stacks mid-series, not be assigned a
single side for the whole window).

Two figures:
  figure5_forcing_pooled.png       -- one panel, all 1174 scenarios pooled
  figure5_forcing_by_category.png  -- small multiples, C1/C3/C6/C8

Run: ./.venv/bin/python figure_5_forcing_decomposition.py --outdir figures_n2o_v2/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl

import figure_style as fs
import postrun_load as pl_data

XLIM = (2015, 2100)
TOP_N = 9   # + "Other" = 10 stack bands


def _load(arm="ar6"):
    sidx = pl_data.scenario_index()
    assert len(sidx) == 1174, f"scenario_index.npz has {len(sidx)} scenarios, expected 1174"
    arm_names = pl_data._arm_names()
    assert arm in arm_names, f"{arm!r} not in arm_names"
    arm_i = arm_names.index(arm)

    d = np.load(os.path.join(pl_data.POSTRUN_DIR, "tierC", "median.npz"), allow_pickle=False)
    data, species, all_nan = d["data"], [str(s) for s in d["species"]], d["species_all_nan"]
    assert data.shape[0] == 1174, f"tierC/median.npz scenario axis is {data.shape[0]}, expected 1174"
    idxfile = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tb = idxfile["timebounds"].astype(float)
    m = (tb >= XLIM[0]) & (tb <= XLIM[1])
    tb = tb[m]

    # sanity check against Tier B's own forcing_total (independent source),
    # at 2100, pooled -- confirms this really is absolute forcing, not a
    # mislabelled paired-difference array.
    data_ft, grid_ft = pl_data.load_tier_b_raw("forcing_total")
    idx_full = np.load(os.path.join(pl_data.POSTRUN_DIR, "index.npz"), allow_pickle=False)
    tb_full = idx_full["timebounds"].astype(float)
    yi2100_full = int(np.argmin(np.abs(tb_full - 2100)))
    gi_all = sidx.global_idx.values
    yi2100 = int(np.argmin(np.abs(tb - 2100)))
    sum_species = float(np.nansum(np.nanmedian(data[gi_all][:, arm_i, m, :][:, yi2100, :], axis=0)))
    ft_direct = float(np.nanmedian(data_ft[gi_all, arm_i, yi2100_full, :], axis=0)[2])
    print(f"  sanity check @2100: sum of 61 species medians = {sum_species:.4f} W/m2, "
         f"Tier B forcing_total median = {ft_direct:.4f} W/m2 (diff = {sum_species - ft_direct:+.4f})")
    return dict(sidx=sidx, data=data[:, arm_i, m, :], species=species, all_nan=all_nan, tb=tb, arm=arm)


def _select_top_species(values, species, all_nan, top_n=TOP_N):
    """values: (n_time, n_species). Ranks by max |value| anywhere in the
    window (not just the endpoint) -- so a species that's huge early and
    fades (aerosol-cloud interactions) isn't missed by an endpoint-only rank."""
    valid = ~all_nan
    max_abs = np.nanmax(np.abs(values), axis=0)
    max_abs = np.where(valid, max_abs, -1)
    order = np.argsort(-max_abs)
    top_idx = [i for i in order if valid[i]][:top_n]
    return top_idx


def _stack(ax, tb, values, species, colors, net=None):
    """values: (n_time, n_series). Diverging stack: at each timestep, a
    positive value is added to the running positive baseline, a negative
    value to the running negative baseline -- so a series that changes
    sign mid-window moves from one side of zero to the other, rather than
    being locked to whichever side it started on."""
    pos_base = np.zeros(len(tb))
    neg_base = np.zeros(len(tb))
    for i in range(values.shape[1]):
        v = values[:, i]
        vpos = np.where(v > 0, v, 0.0)
        vneg = np.where(v < 0, v, 0.0)
        ax.fill_between(tb, pos_base, pos_base + vpos, color=colors[i], lw=0, zorder=2)
        ax.fill_between(tb, neg_base, neg_base + vneg, color=colors[i], lw=0, zorder=2, label=species[i])
        pos_base += vpos
        neg_base += vneg
    if net is not None:
        ax.plot(tb, net, color="black", lw=1.6, ls="--", zorder=5, label="net total (forcing_total)")
    ax.axhline(0, color="0.3", lw=0.8, zorder=4)


def _global_species_order_and_colors(D):
    """Computed ONCE, from the POOLED (all 1174 scenarios) data -- every
    panel (pooled figure AND each category small-multiple) uses this SAME
    species -> colour mapping. Without this, each panel would rank its
    OWN top species independently and assign tab10 colours by rank
    position -- confirmed to actually happen and actually differ: C8's
    top-9 ranks CH4 above Aerosol-cloud interactions (opposite order from
    C1/C3/C6), so 'orange' silently meant a different species in the C8
    panel than everywhere else, under one shared legend. Species outside
    this fixed top set still get summed into that panel's own 'Other'."""
    gi_all = D["sidx"].global_idx.values
    vals = np.nanmedian(D["data"][gi_all], axis=0)
    top_idx = _select_top_species(vals, D["species"], D["all_nan"])
    species_order = [D["species"][i] for i in top_idx]
    cmap = pl.cm.tab10(np.linspace(0, 1, 10))
    color_map = {sp: cmap[k] for k, sp in enumerate(species_order)}
    color_map["Other"] = (0.6, 0.6, 0.6, 1.0)
    return species_order, color_map


def _panel(ax, D, gi, title, species_order, color_map):
    vals = np.nanmedian(D["data"][gi], axis=0)   # (n_time, n_species)
    idx_of = {sp: D["species"].index(sp) for sp in species_order}
    top_idx = set(idx_of.values())
    other_idx = [i for i in range(len(D["species"])) if i not in top_idx and not D["all_nan"][i]]
    other_sum = np.nansum(vals[:, other_idx], axis=1) if other_idx else np.zeros(vals.shape[0])

    species_plot = species_order + [f"Other ({len(other_idx)} species)"]
    values_plot = np.column_stack([vals[:, idx_of[sp]] for sp in species_order] + [other_sum])
    colors = [color_map[sp] for sp in species_order] + [color_map["Other"]]

    net = np.nansum(vals, axis=1)
    _stack(ax, D["tb"], values_plot, species_plot, colors, net=net)
    ax.set_xlim(*XLIM)
    ax.set_title(title, loc="left", fontsize=10)
    return species_plot, colors


def build_pooled(D, outdir, species_order, color_map):
    fs.apply_rcparams()
    fig, ax = pl.subplots(figsize=(11, 6.5))
    gi_all = D["sidx"].global_idx.values
    _panel(ax, D, gi_all, f"Forcing decomposition, {D['arm']} arm, all 1174 scenarios (median per species)",
          species_order, color_map)
    ax.set_xlabel("year")
    ax.set_ylabel("Forcing (W/m$^2$)")
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    fig.suptitle("What's contributing positive vs negative forcing, over time", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(outdir, "figure5_forcing_pooled.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")


def build_by_category(D, outdir, species_order, color_map, cats=("C1", "C3", "C6", "C8")):
    fs.apply_rcparams()
    fig, axes = pl.subplots(2, 2, figsize=(14, 10), squeeze=False)
    for k, cat in enumerate(cats):
        ax = axes[k // 2][k % 2]
        gi = D["sidx"][D["sidx"].category == cat].global_idx.values
        _panel(ax, D, gi, f"{cat} (n={len(gi)})", species_order, color_map)
        ax.set_title(f"{cat} (n={len(gi)})", loc="left", fontsize=11, fontweight="bold",
                    color=fs.category_ink(cat))
        if k % 2 == 0:
            ax.set_ylabel("Forcing (W/m$^2$)")
        if k // 2 == 1:
            ax.set_xlabel("year")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Forcing decomposition by category, {D['arm']} arm (median per species; "
                f"same species->colour mapping in every panel, fixed from the pooled ranking)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    p = os.path.join(outdir, "figure5_forcing_by_category.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    pl.close(fig)
    print(f"  saved {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures_n2o_v2")
    ap.add_argument("--arm", default="ar6")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print(f"Loading Tier C median.npz, arm={args.arm}...")
    D = _load(args.arm)

    species_order, color_map = _global_species_order_and_colors(D)
    print(f"  global top species (fixed colour mapping, all panels): {species_order}")

    print("Building pooled figure...")
    build_pooled(D, args.outdir, species_order, color_map)
    print("Building by-category figure...")
    build_by_category(D, args.outdir, species_order, color_map)

    txt_path = os.path.join(args.outdir, "figure5_forcing_numbers.txt")
    with open(txt_path, "w") as f:
        f.write("figure_5_forcing_decomposition -- plotted numbers\n" + "=" * 60 + "\n\n")
        f.write(f"Source: postrun/tierC/median.npz, arm={args.arm}, absolute median forcing per species.\n")
        f.write(f"Window: {XLIM[0]}-{XLIM[1]}. Top {TOP_N} species by max|value| anywhere in the window, "
               "rest summed into 'Other'.\n\n")
        gi_all = D["sidx"].global_idx.values
        vals = np.nanmedian(D["data"][gi_all], axis=0)
        for yr in (2020, 2050, 2075, 2100):
            yi = int(np.argmin(np.abs(D["tb"] - yr)))
            f.write(f"--- {yr} (pooled, all categories) ---\n")
            order = np.argsort(-np.abs(vals[yi]))
            for i in order[:12]:
                if D["all_nan"][i]:
                    continue
                f.write(f"  {D['species'][i]:35s} {vals[yi, i]:+.4f} W/m2\n")
            f.write(f"  {'NET TOTAL':35s} {np.nansum(vals[yi]):+.4f} W/m2\n\n")
    print(f"Wrote {txt_path}")


if __name__ == "__main__":
    main()
