"""
n2o_cdr_figure.py -- Figure 3: the CO2 removal that offsets N2O-attributable
warming (output of n2o_cdr_offset.py).

Same layout language as Figure 2 (n2o_figures.make_figure2): one row per AR6
category (C1/C3/C6), 3 columns, category letter + coloured left spine, one
shared x-axis, a single figure legend at the bottom. Colours/styles come
from figure_style.py -- the two counterfactual arms reuse Figure 2's policy
colours (Zero N2O = blue, Ambitious mitigation = green) so the arms read
consistently across figures.

Columns (each shares one y-axis down the three rows, capped near the medians)
  1. Annual CO2 removal rate            (GtCO2/yr)
  2. Cumulative CO2 removal             (GtCO2)
  3. Cumulative removal as a share of the scenario's own gross CO2 emissions
     2026-2300  (%)

Each line is the median across the (scenario, config) ensemble; the shaded
band is the 5-95% range.

__main__ builds four PNGs in figures_n2o/:
  figure3_n2o_cdr_offset.png                    full range (to 2300)
  figure3_n2o_cdr_offset_2100.png               to 2100
  figure3_n2o_cdr_offset_2100_CDRcompare.png    to 2100, + a grey median line
      in columns 1-2 for the scenario's OWN deliberate CDR (Gidden 2023
      OSCARv3.2 'Carbon Removal', World; scenario-list matched to the sweep)
  figure4_n2o_cdr_vs_scenario_cdr.png           bar summary: cumulative
      removal by 2100 -- the two N2O-offset counterfactuals vs the
      scenario's own CDR, one panel per category, whiskers = 5-95%

Reads from:
  raw_output/n2o_cdr_offset_{cat}_{cf}_removal.npz   (removal trajectories)
  raw_output/n2o_calibrated_{cat}_ar6_raw.npz        (scenario CO2 emissions)
  data/gidden2023full.csv                            (scenario CDR)
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style as fs

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
fs.apply_rcparams()

RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
OUT_DIR = os.path.join(FOLDERNAME, "figures_n2o")
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = ["C1", "C3", "C6"]
COUNTERFACTUALS = ["zero_N2O", "ambitious_mitigation"]        # -> fs.POLICY_COLOR / POLICY_LABELS
POLICY_START = fs.POLICY_START

COL_TITLES = ["Annual CO$_2$ removal", "Cumulative CO$_2$ removal",
              "Removal vs scenario CO$_2$"]
COL_YLABEL = ["GtCO$_2$ yr$^{-1}$", "GtCO$_2$", "% of gross scenario CO$_2$"]

SCEN_CDR_COLOR = "#7a7a7a"                                    # grey: the scenario's own CDR
SCEN_CDR_LABEL = "AR6 scenario CDR (Gidden/OSCAR)"
GIDDEN_CSV = os.path.join(FOLDERNAME, "data", "gidden2023full.csv")
GIDDEN_CDR_VAR = "AR6 Reanalysis|OSCARv3.2|Carbon Removal"    # World, Mt CO2/yr


def _munge_id(model, scenario):
    """Reproduce N2O_scenario_exploration's scenario_ids munging so Gidden
    (Model, Scenario) rows can be matched to the sweep's saved scenario ids."""
    return f"{model.replace('/', '_').replace(' ', '_')}_{str(scenario).replace('-', '_')}"


_GIDDEN_CACHE = {}


def _scenario_cdr(cat, tp):
    """The scenario's OWN deliberate CO2 removal (Gidden 2023 OSCARv3.2
    'Carbon Removal', World) for category `cat`, matched to the sweep's
    scenario list and interpolated to the FaIR timepoints `tp`.

    Returns dict with median/lo/hi (5/50/95 across matched scenarios) of
      'ann'   annual removal rate            (GtCO2/yr, per tp)
      'cum'   cumulative removal from 2026.5 (GtCO2)
      'share' cumulative removal as % of that scenario's gross positive
              2026-2300 CO2 emissions -- same denominator as _load_category
    plus 'n_matched', 'n_total'.
    """
    if "df" not in _GIDDEN_CACHE:
        g = pd.read_csv(GIDDEN_CSV)
        g = g[(g["Variable"] == GIDDEN_CDR_VAR) & (g["Region"] == "World")].copy()
        g["mid"] = [_munge_id(m, s) for m, s in zip(g["Model"], g["Scenario"])]
        ycols = [c for c in g.columns if c.strip().isdigit()]
        _GIDDEN_CACHE["df"] = g.set_index("mid")
        _GIDDEN_CACHE["years"] = np.array([int(c) for c in ycols], float)
        _GIDDEN_CACHE["ycols"] = ycols

    g = _GIDDEN_CACHE["df"]
    yrs, ycols = _GIDDEN_CACHE["years"], _GIDDEN_CACHE["ycols"]
    ar6 = np.load(os.path.join(RAW_DIR, f"n2o_calibrated_{cat}_ar6_raw.npz"), allow_pickle=True)
    sids = [str(s) for s in ar6["scenario_ids"]]
    matched = [s for s in sids if s in g.index]
    midx = [sids.index(s) for s in matched]

    raw = g.loc[matched, ycols].to_numpy(float) / 1000.0          # Mt -> Gt, (n_matched, n_years)
    ann = np.vstack([np.interp(tp, yrs, r, left=0.0,
                               right=r[np.isfinite(r)][-1] if np.isfinite(r).any() else 0.0)
                     for r in raw])                                # (n_matched, nTp)
    ann = np.where(np.isfinite(ann), ann, 0.0)
    p0 = int(np.argmin(np.abs(tp - POLICY_START)))
    post = np.arange(len(tp))[None, :] >= p0
    cum = np.cumsum(np.where(post, ann, 0.0), axis=1)

    E = (ar6["co2_ffi"].astype(float) + ar6["co2_afolu"].astype(float))[:, :, 0]   # (nTp, nS)
    gross = np.clip(E[p0:, midx], 0.0, None).sum(axis=0)          # (n_matched,) GtCO2
    share = cum / np.maximum(gross[:, None], 1.0) * 100.0

    def pct(a):
        lo, med, hi = np.percentile(a, [5, 50, 95], axis=0)
        return dict(lo=lo, med=med, hi=hi)

    return {"ann": pct(ann), "cum": pct(cum), "share": pct(share),
            "n_matched": len(matched), "n_total": len(sids)}


def _load_category(cat):
    """Returns tp (timepoints), p0 (first post-policy idx), and per-cf dicts
    of median / 5th / 95th percentile time series for the three columns."""
    ar6 = np.load(os.path.join(RAW_DIR, f"n2o_calibrated_{cat}_ar6_raw.npz"))
    E = (ar6["co2_ffi"].astype(float) + ar6["co2_afolu"].astype(float))    # (nTp, nS, nC)

    out = {}
    tp = p0 = None
    for cf in COUNTERFACTUALS:
        d = np.load(os.path.join(RAW_DIR, f"n2o_cdr_offset_{cat}_{cf}_removal.npz"))
        tp = d["timepoints"].astype(float)
        p0 = int(np.argmin(np.abs(tp - POLICY_START)))
        nT, nS, nC = d["removal_co2"].shape

        rate = -d["removal_co2"].astype(float).reshape(nT, nS * nC)        # GtCO2/yr, >=0
        cum = np.cumsum(rate, axis=0)
        # denominator: the scenario's gross positive CO2 emitted 2026-2300
        # (always > 0, unlike net cumulative which goes negative for C1)
        gross = np.clip(E[p0:], 0.0, None).sum(axis=0).reshape(-1)         # (nS*nC,)
        share = cum / np.maximum(gross[None, :], 1.0) * 100.0             # (%)

        def pct(a):
            lo, med, hi = np.percentile(a, [5, 50, 95], axis=1)
            return dict(lo=lo, med=med, hi=hi)

        out[cf] = {"rate": pct(rate), "cum": pct(cum), "share": pct(share)}
        del rate, cum, share
    return tp, p0, out


def make_figure(year_max=2300, name_suffix="", share_ylim=(0, 200), show_scenario_cdr=False):
    print(f"Building Figure 3 (N2O-offset CO2 removal), to {int(year_max)}"
          f"{' + AR6 scenario CDR' if show_scenario_cdr else ''} ...")
    data = {c: _load_category(c) for c in CATEGORIES}
    scdr = {c: _scenario_cdr(c, data[c][0]) for c in CATEGORIES} if show_scenario_cdr else None
    n = len(CATEGORIES)
    x_view = (2025, year_max)

    fig, axes = pl.subplots(n, 3, figsize=(15, 3.7 * n + 1.6), sharex=True, squeeze=False)

    col_keys = ["rate", "cum", "share"]
    scdr_keys = {"rate": "ann", "cum": "cum", "share": "share"}   # column -> scenario-CDR series
    tp0 = data[CATEGORIES[0]][0]
    vis = tp0 <= year_max
    shared_lim = {}
    for j, key in enumerate(col_keys):
        cands = [data[c][2][cf][key]["med"][vis].max() for c in CATEGORIES for cf in COUNTERFACTUALS]
        cap = 1.4
        if show_scenario_cdr and key in scdr_keys:
            cands += [scdr[c][scdr_keys[key]]["med"][vis].max() for c in CATEGORIES]
            cap = 1.1                      # grey median drives the axis; keep it tight
        shared_lim[j] = (0, max(cands) * cap)
    shared_lim[2] = share_ylim   # column 3 (% of gross 2026-2300 scenario CO2): fixed

    for i, cat in enumerate(CATEGORIES):
        tp, p0, dcat = data[cat]
        ink = fs.category_ink(cat)

        ax_row = axes[i]
        ax_row[0].annotate(cat, xy=(-0.24, 0.5), xycoords="axes fraction",
                           ha="center", va="center", rotation=90, fontsize=16,
                           fontweight="bold", color=ink, annotation_clip=False)
        for ax in ax_row:
            ax.spines["left"].set_color(ink)
            ax.spines["left"].set_linewidth(3.2)

        for j, key in enumerate(col_keys):
            ax = ax_row[j]
            if show_scenario_cdr and key in scdr_keys:      # grey: the scenario's own CDR
                s = scdr[cat][scdr_keys[key]]
                ax.fill_between(tp, s["lo"], s["hi"], color=SCEN_CDR_COLOR, alpha=0.13, lw=0)
                ax.plot(tp, s["med"], color=SCEN_CDR_COLOR, lw=1.8, zorder=2)
            for cf in COUNTERFACTUALS:
                c, ls, lw = fs.policy_style(cf)
                s = dcat[cf][key]
                ax.fill_between(tp, s["lo"], s["hi"], color=c, alpha=0.13, lw=0)
                ax.plot(tp, s["med"], color=c, ls=ls, lw=lw, zorder=3)
            ax.set_ylabel(COL_YLABEL[j])
            ax.set_ylim(*shared_lim[j])
            if i == 0:
                ax.set_title(COL_TITLES[j])
            if i == n - 1:
                ax.set_xlabel("Year")

    axes[0][0].set_xlim(*x_view)

    handles = []
    for cf in COUNTERFACTUALS:
        c, ls, lw = fs.policy_style(cf)
        handles.append(Line2D([0], [0], color=c, ls=ls, lw=lw, label=fs.POLICY_LABELS[cf]))
    if show_scenario_cdr:
        handles.append(Line2D([0], [0], color=SCEN_CDR_COLOR, lw=1.8, label=SCEN_CDR_LABEL))
    handles.append(Patch(facecolor="0.6", alpha=0.3, label="5–95% across ensemble"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.01))

    title = "CO$_2$ removal that offsets the warming attributable to the N$_2$O pathway"
    if int(year_max) != 2300:
        title += f"  —  to {int(year_max)}"
    if show_scenario_cdr:
        title += "  (vs the scenario's own CDR)"
    fig.suptitle(title, fontsize=13, y=0.995)
    share_note = ("column 3 is cumulative removal as a share of the scenario's full 2026–2300 gross CO$_2$"
                  if int(year_max) != 2300 else
                  "each column shares one y-axis across the three rows, capped near the medians")
    cdr_note = ""
    if show_scenario_cdr:
        cov = "; ".join(f"{c} {scdr[c]['n_matched']}/{scdr[c]['n_total']}" for c in CATEGORIES)
        cdr_note = (f" Grey = the scenario's own deliberate CDR (Gidden 2023 OSCARv3.2 'Carbon Removal', "
                    f"World; matched scenarios {cov}).")
    fig.text(0.5, 0.955,
             "Median (line) and 5–95% range (band) across the ensemble, per AR6 category. "
             f"Coloured lines: removal that offsets the total N$_2$O-attributable forcing (paired); {share_note}.{cdr_note}",
             ha="center", fontsize=8, color="0.4", style="italic")

    fig.tight_layout(rect=[0.03, 0.05, 1, 0.92])
    out_path = os.path.join(OUT_DIR, f"figure3_n2o_cdr_offset{name_suffix}.png")
    fig.savefig(out_path)
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


def make_bar_comparison():
    """Figure 4: bar summary -- cumulative CO2 removal by 2100 for the two
    N2O-offset counterfactuals vs the scenario's own deliberate CDR, one
    panel per AR6 category."""
    print("Building Figure 4 (N2O-offset CDR vs scenario CDR, bars) ...")
    i2100 = None
    bars = {}      # cat -> list of (label, color, median, lo, hi)
    for cat in CATEGORIES:
        tp, p0, dcat = _load_category(cat)
        i2100 = int(np.argmin(np.abs(tp - 2100.0)))
        row = []
        for cf in COUNTERFACTUALS:
            s = dcat[cf]["cum"]
            c, _, _ = fs.policy_style(cf)
            row.append((fs.POLICY_LABELS[cf], c, s["med"][i2100 - 1], s["lo"][i2100 - 1], s["hi"][i2100 - 1]))
        sc = _scenario_cdr(cat, tp)["cum"]
        row.append(("Scenario's own CDR", SCEN_CDR_COLOR, sc["med"][i2100 - 1], sc["lo"][i2100 - 1], sc["hi"][i2100 - 1]))
        bars[cat] = row

    ymax = max(b[4] for cat in CATEGORIES for b in bars[cat]) * 1.08

    fig, axes = pl.subplots(1, 3, figsize=(13, 4.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, cat in zip(axes, CATEGORIES):
        ink = fs.category_ink(cat)
        row = bars[cat]
        x = np.arange(len(row))
        for k, (lab, col, med, lo, hi) in enumerate(row):
            ax.bar(k, med, width=0.62, color=col, alpha=0.85, edgecolor=col, lw=0)
            ax.errorbar(k, med, yerr=[[med - lo], [hi - med]], fmt="none",
                        ecolor="0.25", elinewidth=1.4, capsize=5, capthick=1.4)
            ax.text(k, hi + ymax * 0.015, f"{med:.0f}", ha="center", va="bottom", fontsize=9, color="0.2")
        ax.set_xticks(x)
        ax.set_xticklabels(["Offset\nZero N$_2$O", "Offset\nAmbitious", "Scenario's\nown CDR"], fontsize=8.5)
        ax.set_title(cat, fontsize=15, fontweight="bold", color=ink)
        ax.set_ylim(0, ymax)
        ax.spines["bottom"].set_color(ink)
        ax.spines["bottom"].set_linewidth(3.0)
        if ax is axes[0]:
            ax.set_ylabel("Cumulative CO$_2$ removal, 2026–2100  (GtCO$_2$)")

    fig.suptitle("N$_2$O-offsetting CO$_2$ removal vs the CO$_2$ removal already in the scenario",
                 fontsize=13, y=1.0)
    cov = "; ".join(f"{c} {_scenario_cdr(c, _load_category(c)[0])['n_matched']}/"
                    f"{_scenario_cdr(c, _load_category(c)[0])['n_total']}" for c in CATEGORIES)
    fig.text(0.5, 0.915,
             "Bar = ensemble median; whiskers = 5–95%. 'Offset' bars: removal to neutralise the total "
             f"N$_2$O-attributable forcing (across scenario × config). 'Scenario's own CDR': Gidden 2023 "
             f"OSCARv3.2 'Carbon Removal' (matched scenarios {cov}).",
             ha="center", fontsize=8, color="0.4", style="italic")

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path = os.path.join(OUT_DIR, "figure4_n2o_cdr_vs_scenario_cdr.png")
    fig.savefig(out_path)
    pl.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    make_figure()
    make_figure(year_max=2100, name_suffix="_2100", share_ylim=(0, 100))
    make_figure(year_max=2100, name_suffix="_2100_CDRcompare", share_ylim=(0, 100),
                show_scenario_cdr=True)
    make_bar_comparison()
