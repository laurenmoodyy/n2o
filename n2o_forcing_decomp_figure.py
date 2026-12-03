#!/usr/bin/env python3
"""
n2o_forcing_decomp_figure.py -- N2O's total forcing effect (direct + every
indirect channel), decomposed, from postrun/tierC/paired_dforcing.npz.

Why this exists: the existing absolute-forcing-stack figure splits N2O's
influence across three differently-coloured bands (N2O direct, Ozone,
CH4-via-lifetime-shortening) and only the smallest is labelled "N2O", so a
reader concludes N2O is negligible. This figure isolates N2O's OWN total
effect by pairing the ar6 arm against the zeroN2O arms (N2O emissions set
to zero from 2026.5) and decomposing that paired difference by forcing
channel/species -- so nothing is lumped into an unlabelled residual.

Read-only against postrun/ (merged tiers only, never postrun/_percat/).
Imports figure_style.py read-only for the AR6 category palette; does not
modify it. Does not touch figure_1_v2.py / figure_2_v2.py / figure_3_v2.py /
cdr_cost_parameters.py / postrun_load.py -- another session owns those.

Run:
    ./.venv/bin/python n2o_forcing_decomp_figure.py --outdir n2o_forcing_decomp_out
"""
import argparse
import gc
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PROJECT_DIR = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
POSTRUN_DIR = os.path.join(PROJECT_DIR, "postrun")
sys.path.insert(0, PROJECT_DIR)

import figure_style as fs  # noqa: E402  -- read-only import, not modified

fs.apply_rcparams()

# ----------------------------------------------------------------------
# Channel definition -- established empirically in n2o_forcing_decomp_diagnostics.py:
# at 2100, pooled across all 1174 scenarios, arm=zeroN2O_2026:
#   N2O direct   68.3% of total |paired median forcing|
#   Ozone        19.4%
#   CH4           9.8%
#   everything else (58 species) <2% combined, dominated by Stratospheric
#   water vapour (0.99%) and Aerosol-radiation interactions (0.67%) --
#   both named here rather than silently absorbed, per the brief, but
#   folded into "Other" in the figure since neither is individually material.
# ----------------------------------------------------------------------
CHANNEL_SPECIES = {"N2O_direct": ["N2O"], "Ozone": ["Ozone"], "CH4": ["CH4"]}
CHANNEL_ORDER = ["N2O_direct", "Ozone", "CH4", "Other"]
CHANNEL_LABEL = {"N2O_direct": "N$_2$O direct", "Ozone": "Ozone", "CH4": "CH$_4$", "Other": "Other"}
CHANNEL_COLOR = {
    "N2O_direct": "#0072B2",  # blue -- reuses figure_style's Okabe-Ito family (POLICY_COLOR zero_N2O)
    "Ozone":      "#D55E00",  # vermillion
    "CH4":        "#009E73",  # bluish-green
    "Other":      "#999999",  # neutral grey -- genuinely minor, not meant to compete visually
}

DEFAULT_CATEGORIES = ["C1", "C3", "C6", "C8"]
NZCO2_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]  # only categories where zeroN2O_nzco2 has data
PRIMARY_ARM = "zeroN2O_2026"
NZCO2_ARM = "zeroN2O_nzco2"


def fail(msg):
    raise RuntimeError(f"[n2o_forcing_decomp_figure] {msg}")


def load_npz_strict(path, required_keys):
    if not os.path.exists(path):
        fail(f"missing file: {path}")
    with np.load(path, allow_pickle=False) as d:
        missing = [k for k in required_keys if k not in d.files]
        if missing:
            fail(f"{path}: missing expected keys {missing} (present: {d.files})")
        return {k: d[k] for k in d.files}


class ForcingData:
    """Loads postrun/tierC/paired_dforcing.npz and postrun/tierB/paired_dforcing_total.npz
    once, and exposes per-category/per-arm/per-channel time series."""

    def __init__(self):
        idx = load_npz_strict(os.path.join(POSTRUN_DIR, "index.npz"), ["arm_names", "timebounds"])
        self.arm_names = [str(a) for a in idx["arm_names"]]
        self.tb = idx["timebounds"]

        sidx_path = os.path.join(POSTRUN_DIR, "scenario_index.npz")
        if not os.path.exists(sidx_path):
            fail(f"missing file: {sidx_path}")
        self.sidx = pd.DataFrame(dict(np.load(sidx_path, allow_pickle=False)))
        if len(self.sidx) != 1174:
            fail(f"scenario_index.npz has {len(self.sidx)} rows, expected 1174 -- "
                 f"artifact exclusions should already be applied upstream; stopping rather than guessing why this differs.")

        tc_path = os.path.join(POSTRUN_DIR, "tierC", "paired_dforcing.npz")
        tc = load_npz_strict(tc_path, ["data", "species", "species_all_nan"])
        self.species = [str(s) for s in tc["species"]]
        if len(self.species) != 61:
            fail(f"{tc_path}: expected 61 species, found {len(self.species)}")
        self.data = tc["data"]  # (1174, n_arms, 551, 61) float32
        expected_shape = (1174, len(self.arm_names), len(self.tb), len(self.species))
        if self.data.shape != expected_shape:
            fail(f"{tc_path}: data shape {self.data.shape} != expected {expected_shape}")

        tb_total_path = os.path.join(POSTRUN_DIR, "tierB", "paired_dforcing_total.npz")
        tbt = load_npz_strict(tb_total_path, ["data", "grid"])
        grid = str(tbt["grid"][0])
        if grid != "timebounds":
            fail(f"{tb_total_path}: grid is {grid!r}, expected 'timebounds' -- do not assume, this failed once before.")
        self.total_p50 = tbt["data"][:, :, :, 2]  # p50 is index 2 of [p5,p16,p50,p84,p95]; (1174, n_arms, 551)

        for arm in (PRIMARY_ARM, NZCO2_ARM):
            if arm not in self.arm_names:
                fail(f"arm {arm!r} not found in index.npz arm_names: {self.arm_names}")

        other_mask = np.ones(len(self.species), dtype=bool)
        for sp in ("N2O", "Ozone", "CH4"):
            if sp not in self.species:
                fail(f"species {sp!r} not found in tierC species list")
            other_mask[self.species.index(sp)] = False
        self.other_idx = np.where(other_mask)[0]

    def channel_series(self, category, arm):
        """Returns dict channel -> (n_time,) array (median across the category's
        scenarios of the arm-minus-ar6 paired forcing), plus the independently
        -tracked net total from Tier B (also category-median)."""
        if arm not in self.arm_names:
            fail(f"arm {arm!r} not in arm_names")
        ai = self.arm_names.index(arm)
        gidx = self.sidx.loc[self.sidx["category"] == category, "global_idx"].values
        if len(gidx) == 0:
            fail(f"no scenarios found for category {category!r}")
        block = self.data[gidx][:, ai, :, :]  # (n_scen, n_time, n_species)
        if np.all(np.isnan(block)):
            fail(f"category={category} arm={arm}: entirely NaN -- this arm has no data for this "
                 f"category (expected for zeroN2O_nzco2 on C6/C7/C8; if this is a different "
                 f"combination, stop and check rather than plotting an empty panel).")
        out = {}
        for chan, sp_list in CHANNEL_SPECIES.items():
            sp_i = [self.species.index(s) for s in sp_list]
            out[chan] = np.nanmedian(np.nansum(block[:, :, sp_i], axis=2), axis=0)
        out["Other"] = np.nanmedian(np.nansum(block[:, :, self.other_idx], axis=2), axis=0)
        net_total = np.nanmedian(self.total_p50[gidx][:, ai, :], axis=0)
        return out, net_total, len(gidx)


def make_panel(ax, fd, category, arm, year_max):
    channels, net_total, n = fd.channel_series(category, arm)
    mask = (fd.tb >= 2015) & (fd.tb <= year_max)
    t = fd.tb[mask]

    pos_base = np.zeros_like(t)
    neg_base = np.zeros_like(t)
    for chan in CHANNEL_ORDER:
        y = channels[chan][mask]
        pos_part = np.where(y > 0, y, 0.0)
        neg_part = np.where(y < 0, y, 0.0)
        ax.fill_between(t, pos_base, pos_base + pos_part, color=CHANNEL_COLOR[chan],
                         label=CHANNEL_LABEL[chan], linewidth=0, step=None)
        ax.fill_between(t, neg_base, neg_base + neg_part, color=CHANNEL_COLOR[chan],
                         linewidth=0, step=None)
        pos_base = pos_base + pos_part
        neg_base = neg_base + neg_part

    ax.plot(t, net_total[mask], color="black", ls=(0, (5, 3)), lw=1.4, label="Net (Tier B total)")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.grid(alpha=0.15)

    ink = fs.category_ink(category)
    ax.set_title(f"{category}  (n={n})", loc="left", color=ink, fontweight="bold", fontsize=10)


def build_figure(fd, categories, arm, year_max, outpath_base, dpi=130):
    ncols = 2
    nrows = int(np.ceil(len(categories) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.6 * nrows), sharex=True)
    axes = np.atleast_1d(axes).flatten()
    for i, cat in enumerate(categories):
        make_panel(axes[i], fd, cat, arm, year_max)
    for j in range(len(categories), len(axes)):
        axes[j].axis("off")

    for ax in axes[:len(categories)]:
        ax.set_ylabel("W m$^{-2}$")
    fig.suptitle(f"N$_2$O's total forcing effect, decomposed by channel "
                 f"(arm={arm} $-$ ar6, median across scenarios and configs)",
                 fontsize=11, fontweight="bold", y=1.01)

    handles = [Line2D([0], [0], marker="s", markersize=10, linestyle="none",
                      markerfacecolor=CHANNEL_COLOR[c], markeredgecolor="none", label=CHANNEL_LABEL[c])
               for c in CHANNEL_ORDER]
    handles.append(Line2D([0], [0], color="black", ls=(0, (5, 3)), lw=1.4, label="Net (Tier B total)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(outpath_base + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(outpath_base + ".pdf", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {outpath_base}.png and .pdf")


def build_companion_csv(fd, categories, arm, outpath):
    years_wanted = [2050, 2100, 2200, 2300]
    year_idx = {y: int(np.argmin(np.abs(fd.tb - y))) for y in years_wanted}
    rows = []
    for cat in categories:
        channels, net_total, n = fd.channel_series(cat, arm)
        for y in years_wanted:
            yi = year_idx[y]
            vals = {c: float(channels[c][yi]) for c in CHANNEL_ORDER}
            total = float(net_total[yi])
            direct = vals["N2O_direct"]
            row = dict(category=cat, arm=arm, n_scenarios=n, year=y,
                       net_total_tierB_Wm2=total, species_sum_Wm2=sum(vals.values()))
            for c in CHANNEL_ORDER:
                row[f"{c}_Wm2"] = vals[c]
                row[f"{c}_pct_of_species_sum"] = (vals[c] / sum(vals.values()) * 100) if sum(vals.values()) else float("nan")
            row["direct_pct_of_total"] = (direct / total * 100) if total else float("nan")
            row["indirect_pct_of_total"] = ((total - direct) / total * 100) if total else float("nan")
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(outpath, index=False)
    print(f"  wrote {outpath}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(PROJECT_DIR, "n2o_forcing_decomp_out"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Loading postrun/tierC/paired_dforcing.npz and tierB/paired_dforcing_total.npz ...")
    fd = ForcingData()

    print(f"\nPrimary figure: arm={PRIMARY_ARM}, categories={DEFAULT_CATEGORIES}, 2015-2100")
    build_figure(fd, DEFAULT_CATEGORIES, PRIMARY_ARM, 2100,
                 os.path.join(args.outdir, "n2o_forcing_decomp_figure_2100"))

    print(f"\n2300 variant: arm={PRIMARY_ARM}, categories={DEFAULT_CATEGORIES}, 2015-2300")
    build_figure(fd, DEFAULT_CATEGORIES, PRIMARY_ARM, 2300,
                 os.path.join(args.outdir, "n2o_forcing_decomp_figure_2300"))

    print(f"\nnzco2 variant: arm={NZCO2_ARM}, categories={NZCO2_CATEGORIES}, 2015-2100")
    build_figure(fd, NZCO2_CATEGORIES, NZCO2_ARM, 2100,
                 os.path.join(args.outdir, "n2o_forcing_decomp_figure_nzco2_2100"))

    print("\nCompanion numbers (primary arm, all 8 categories, 2050/2100/2200/2300):")
    all_categories = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]
    build_companion_csv(fd, all_categories, PRIMARY_ARM,
                        os.path.join(args.outdir, "n2o_forcing_decomp_channel_values.csv"))

    del fd
    gc.collect()
    print("\ndone.")


if __name__ == "__main__":
    main()
