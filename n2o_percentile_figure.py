"""
n2o_percentile_figure.py -- one row, three panels, from the 10-arm percentile
sweep output.

  A  N2O emissions, all ten arms, as % of each scenario's own 2026.5 level.
  B  dT attributable to the N2O pathway, paired per (scenario, config) column.
  C  Does N2O's warming effect depend on the background scenario?

Reads only saved sweep output. Runs no FaIR and modifies no sweep script.

CONVENTIONS (inherited, not reinvented)
  * Palette / PLOT_END_YEAR / grey pre-policy span / dashed 2026.5 divergence
    line come from figure_style.py and figures_from_raw.py.
  * The 9 (of 18 total POLES/EMF30 unit-error scenarios that reach this
    pool) are excluded via data/n2o_artifact_exclusions.csv, reusing
    select_n2o_percentile_pathways.load_artifact_exclusions() rather than
    re-deriving the test (2026-09-15: switched from a magnitude threshold
    to a fixed exclusion list -- see infilling_work/harmonised/
    a3_artifact_reconciliation.py for why the threshold stops working once
    emissions are harmonised).
  * EVERY dT is PAIRED per (scenario, config) column and only then summarised.
    Never median(T_a) - median(T_b). Column i means the same (scenario,
    config) pair in every arm, because the sweep fills all arms in one loop,
    so the paired difference cancels climate-response and scenario-choice
    variance and isolates the arm effect.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as pl
from matplotlib.lines import Line2D

import figure_style as fs
import select_n2o_percentile_pathways as sp     # reuse the artifact test

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
OUT_DIR = os.path.join(FOLDERNAME, "figures_n2o")

CATEGORIES = [f"C{i}" for i in range(1, 9)]
PCT = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
REFS = ["ar6", "zero_N2O"]
ALL_ARMS = REFS + ["2026_frozen"] + PCT

PLOT_END_YEAR = 2200          # figures_from_raw.py:109
HIST_START = 2015             # figures_from_raw.py:541 axvspan(2015, 2026.5)
POLICY_START = fs.POLICY_START

# The percentile arms are an ORDERED SEQUENCE, so they get a sequential
# colormap: pct05 -> pct95 must read as a gradient of ambition, not as seven
# unrelated categorical colours.
_PCT_CMAP = pl.cm.viridis
PCT_COLOR = {p: _PCT_CMAP(v) for p, v in zip(PCT, np.linspace(0.08, 0.92, len(PCT)))}
REF_STYLE = {
    "ar6":      dict(color="black", ls="-", lw=2.0, label="ar6 (unmodified)"),
    "zero_N2O": dict(color="black", ls="--", lw=1.6, label="zero N$_2$O (bound)"),
}


# ======================================================================
def load_arm(raw_dir, cat, arm):
    p = os.path.join(raw_dir, f"n2opct_calibrated_{cat}_{arm}_raw.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p, allow_pickle=True)


def load_all(raw_dir, verbose=True):
    """Returns dict with pooled arrays, artifact scenarios already dropped.

    temp[arm] : (n_timebounds, n_scenarios, n_configs)  float32
    n2o[arm]  : (n_timepoints, n_scenarios)   -- config-invariant, asserted

    Both time axes are sliced to [HIST_START-1, PLOT_END_YEAR+1] AT LOAD, and
    temperature is kept float32. The full sweep output is ~10 GB in float64;
    nothing outside the plotted window (or past 2100 for Panel C) is ever
    used, so carrying it would only thrash swap. The pairing, the medians and
    the 2100 regression are all computed inside this window and are unchanged
    by the slice -- float32 is the sweep's own storage precision and the
    paired ΔT values (~1e-3..1e-1 K) sit far above its ~1e-5 K resolution.
    """
    tb = tp = tb_m = tp_m = None
    names, cats = [], []
    temp = {a: [] for a in ALL_ARMS}
    n2o = {a: [] for a in ALL_ARMS}
    dropped = {}
    for cat in CATEGORIES:
        ref = load_arm(raw_dir, cat, "ar6")
        if tb is None:
            tb_full = ref["timebounds"].astype(float)
            tp_full = ref["timepoints"].astype(float)
            tb_m = (tb_full >= HIST_START - 1.0) & (tb_full <= PLOT_END_YEAR + 1.0)
            tp_m = (tp_full >= HIST_START - 1.0) & (tp_full <= PLOT_END_YEAR + 1.0)
            tb, tp = tb_full[tb_m], tp_full[tp_m]
        sids = [str(s) for s in ref["scenario_ids"]]
        i2026 = int(np.argmin(np.abs(tp - POLICY_START)))

        # --- artifact exclusion: data/n2o_artifact_exclusions.csv, not re-derived ---
        n0 = ref["n2o"][:, :, 0][tp_m][i2026, :].astype(float)
        keep = ~sp.load_artifact_exclusions(sids)
        dropped[cat] = [(sids[i], float(n0[i])) for i in np.where(~keep)[0]]

        for a in ALL_ARMS:
            d = load_arm(raw_dir, cat, a)
            assert [str(s) for s in d["scenario_ids"]] == sids, f"{cat}/{a}: scenario order"
            assert list(d["config_ids"]) == list(ref["config_ids"]), f"{cat}/{a}: config order"
            e = d["n2o"][tp_m].astype(np.float64)
            dev = float(np.max(np.abs(e - e[:, :, :1])))
            assert dev == 0.0, f"{cat}/{a}: N2O varies across configs by {dev:.3e}"
            temp[a].append(d["temperature"][tb_m][:, keep, :].astype(np.float32))
            n2o[a].append(e[:, keep, 0])
        names += [s for s, k in zip(sids, keep) if k]
        cats += [cat] * int(keep.sum())

    out = dict(tb=tb, tp=tp, names=np.array(names), cats=np.array(cats),
               temp={a: np.concatenate(v, axis=1) for a, v in temp.items()},
               n2o={a: np.concatenate(v, axis=1) for a, v in n2o.items()},
               dropped=dropped)
    if verbose:
        print("Scenarios per category after artifact exclusion:")
        tot_k = tot_d = 0
        for cat in CATEGORIES:
            nk = int((out["cats"] == cat).sum())
            nd = len(dropped[cat])
            tot_k += nk
            tot_d += nd
            print(f"  {cat}: {nk:4d} kept, {nd} dropped" +
                  ("" if not nd else "   " + ", ".join(f"{s} (N2O={v:.4f})" for s, v in dropped[cat])))
        print(f"  TOTAL: {tot_k} kept, {tot_d} dropped")
        assert tot_d == 9, f"expected 9 artifact scenarios, dropped {tot_d}"
        print(f"  configs: {out['temp']['ar6'].shape[2]}")
    return out


def paired_dT(D, arm, ref):
    """T(arm) - T(ref), PAIRED per (scenario, config) column.

    Both arrays are (time, scenario, config) with identical scenario and
    config ordering (asserted at load), so subtracting elementwise pairs
    column i with column i. The pooling to a median happens AFTER, never
    before -- a difference of medians would discard the pairing.
    """
    d = (D["temp"][arm] - D["temp"][ref]).astype(np.float64)
    return d.reshape(d.shape[0], -1)          # (time, scenario*config)


# ======================================================================
def panel_A(ax, D):
    tp, i0 = D["tp"], int(np.argmin(np.abs(D["tp"] - POLICY_START)))
    m = (tp >= HIST_START) & (tp <= PLOT_END_YEAR)
    # Normalise EVERY arm by the SAME denominator -- the unmodified (ar6)
    # N2O level at 2026.5 for that scenario. All arms share the identical
    # pre-policy history, so ar6(2026.5) is "the 2026.5 level" for the
    # scenario; the pct arms equal it there by construction (pct_frac==1 at
    # 2026.5), so they still read as 100%. Using each arm's own e[i0] instead
    # would divide zero_N2O (which is 0 from 2026.5 on) by 0 -> NaN and drop
    # the physical-bound line the panel is meant to show.
    base = D["n2o"]["ar6"][i0][None, :]
    for a in ALL_ARMS:
        e = D["n2o"][a]
        frac = 100.0 * e / base
        # arms are identical across scenarios once normalised (they are the
        # same fractional pathway by construction) -- median over scenarios
        # is exact here, not a summary of spread.
        y = np.median(frac, axis=1)[m]
        if a in REF_STYLE:
            ax.plot(tp[m], y, zorder=5, **REF_STYLE[a])
        elif a == "2026_frozen":
            ax.plot(tp[m], y, color="0.55", ls=":", lw=1.6, zorder=4,
                    label="2026 frozen")
        else:
            ax.plot(tp[m], y, color=PCT_COLOR[a], lw=1.9, zorder=3, label=a)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(100.0, color="0.7", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel("N$_2$O emissions, % of scenario's 2026.5 level")
    ax.set_title("A.  N$_2$O pathways (all categories pooled)", loc="left", fontsize=10)


def panel_B(ax, D, ref, with_bands=False):
    tb = D["tb"]
    m = (tb >= HIST_START) & (tb <= PLOT_END_YEAR)
    arms = [a for a in PCT if a != ref] + [a for a in REFS if a != ref]
    for a in arms:
        d = paired_dT(D, a, ref)
        med = np.median(d, axis=1)[m]
        if a in REF_STYLE:
            ax.plot(tb[m], med, zorder=5, **REF_STYLE[a])
        else:
            ax.plot(tb[m], med, color=PCT_COLOR[a], lw=1.9, zorder=3, label=a)
            if with_bands and a in ("pct05", "pct95"):
                lo = np.percentile(d, 16, axis=1)[m]
                hi = np.percentile(d, 84, axis=1)[m]
                ax.fill_between(tb[m], lo, hi, color=PCT_COLOR[a], alpha=0.18, lw=0, zorder=2)
    fs.mark_policy_start(ax, HIST_START)
    ax.axhline(0.0, color="0.35", lw=0.9, zorder=1)
    ax.set_xlim(HIST_START, PLOT_END_YEAR)
    ax.set_xlabel("year")
    ax.set_ylabel(f"$\\Delta$T vs {ref}  (K)")
    if with_bands:
        ax.text(0.03, 0.97, "shaded: 16–84% across (scenario, config) columns,\npct05 & pct95 only",
                transform=ax.transAxes, va="top", ha="left", fontsize=7, color="0.4")
    ax.set_title(f"B.  Warming attributable to the N$_2$O pathway  (vs {ref})",
                 loc="left", fontsize=10)


def _fit(predictor, response):
    """OLS of `response` on `predictor`: response ~ slope * predictor + ic.
    Returns slope, intercept, R^2, and a t-based 95% CI on the slope.

    For Panel C the predictor is the background 2100 warming and the
    response is the N2O-attributable dT, so `slope` is d(N2O dT)/d(warming)
    in K per K -- the quantity the flat-relationship hypothesis is about.
    """
    p = np.asarray(predictor, float)
    r = np.asarray(response, float)
    n = len(p)
    sl, ic = np.polyfit(p, r, 1)
    rh = sl * p + ic
    ss_res = float(((r - rh) ** 2).sum())
    ss_tot = float(((r - r.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    se = np.sqrt(ss_res / (n - 2) / ((p - p.mean()) ** 2).sum())
    try:
        from scipy import stats
        tcrit = stats.t.ppf(0.975, n - 2)
    except Exception:
        tcrit = 1.96
    return dict(slope=sl, intercept=ic, r2=r2, se=se,
                lo=sl - tcrit * se, hi=sl + tcrit * se, n=n)


def panel_C(ax, D, mode):
    """mode 'range' -> x = T(pct05) - T(pct95); 'total' -> T(ar6) - T(zero_N2O).

    Axes follow the brief: y = the scenario's own 2100 warming (ar6 arm),
    x = the N2O-attributable dT at 2100. Both are paired per (scenario,
    config) then reduced to one point per scenario (median over configs).
    The regression is x ON y -- the hypothesis is "does the N2O effect
    depend on the background scenario", so background warming is the
    predictor and the N2O effect is the response; slope ~ 0 == flat ==
    N2O's warming effect is independent of how hot the scenario is.
    """
    tb = D["tb"]
    i2100 = int(np.argmin(np.abs(tb - 2100)))
    a, b = ("pct05", "pct95") if mode == "range" else ("ar6", "zero_N2O")
    dT = (D["temp"][a] - D["temp"][b]).astype(np.float64)  # paired, per column
    x = np.median(dT[i2100], axis=1)                      # N2O effect, per scenario
    y = np.median(D["temp"]["ar6"][i2100].astype(np.float64), axis=1)  # background warming
    for cat in CATEGORIES:
        s = D["cats"] == cat
        if not s.any():
            continue
        ax.scatter(x[s], y[s], s=17, color=fs.AR6_CATEGORY_COLOR[cat],
                   edgecolor="white", linewidth=0.3, label=cat, zorder=3)
    f = _fit(y, x)                                        # x (response) ON y (predictor)
    yy = np.linspace(y.min(), y.max(), 50)
    ax.plot(f["slope"] * yy + f["intercept"], yy, color="0.2", lw=1.6, zorder=4)
    ax.axvline(float(np.mean(x)), color="0.6", ls=":", lw=1.0, zorder=2)
    lbl = ("T(pct05) $-$ T(pct95): empirical ambition range"
           if mode == "range" else "T(ar6) $-$ T(zero N$_2$O): total N$_2$O contribution")
    ax.set_xlabel(f"$\\Delta$T at 2100 (K)   —   {lbl}")
    ax.set_ylabel("scenario's own 2100 warming, ar6 arm (K)")
    ax.set_title("C.  N$_2$O effect vs. background scenario", loc="left", fontsize=10)
    ax.text(0.03, 0.97,
            f"slope d(N$_2$O $\\Delta$T)/d(warming) = {f['slope']:+.4f} K/K\n"
            f"95% CI [{f['lo']:+.4f}, {f['hi']:+.4f}]     "
            f"$R^2$ = {f['r2']:.3f}   n = {f['n']}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))
    return f, x, y


# ======================================================================
def build(D, ref_B, mode_C, with_bands, out_name):
    fs.apply_rcparams()
    fig, axes = pl.subplots(1, 3, figsize=(19.5, 5.6))
    panel_A(axes[0], D)
    panel_B(axes[1], D, ref_B, with_bands=with_bands)
    f, x, y = panel_C(axes[2], D, mode_C)

    h = [Line2D([0], [0], color=PCT_COLOR[p], lw=2.2, label=p) for p in PCT]
    h += [Line2D([0], [0], **{k: v for k, v in REF_STYLE["ar6"].items()}),
          Line2D([0], [0], **{k: v for k, v in REF_STYLE["zero_N2O"].items()}),
          Line2D([0], [0], color="0.55", ls=":", lw=1.6, label="2026 frozen")]
    axes[0].legend(handles=h, fontsize=7.5, frameon=False, ncol=3, loc="lower center",
                   bbox_to_anchor=(0.6, 0.01),
                   columnspacing=1.1, labelspacing=0.3, handlelength=1.7)
    axes[2].legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2,
                   title="AR6 category", title_fontsize=8, columnspacing=0.9,
                   labelspacing=0.3, handlelength=1.2)
    n_s = len(D["names"])
    n_c = D["temp"]["ar6"].shape[2]
    fig.suptitle("Empirical N$_2$O percentile pathways: emissions, attributable warming, "
                 "and dependence on the background scenario", fontsize=13, y=0.99)
    fig.text(0.5, 0.015,
             f"{n_s} AR6 scenarios (C1–C8) × {n_c} climate configs; 9 N$_2$O-artifact "
             f"scenarios excluded. Every $\\Delta$T is paired per (scenario, config) "
             f"column, then summarised. Panel C: one point per scenario, median across configs.",
             ha="center", fontsize=8, color="0.4", style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    p = os.path.join(OUT_DIR, out_name)
    fig.savefig(p, dpi=140)
    pl.close(fig)
    print(f"  saved {p}")
    return f, x, y


def report(D):
    tb = D["tb"]
    i2100 = int(np.argmin(np.abs(tb - 2100)))
    print("\n" + "=" * 78)
    print("PANEL B: median dT at 2100 (paired per column), with 16-84%")
    print("=" * 78)
    print(f"  {'arm':>12} {'vs pct50':>26} {'vs ar6':>26}")
    for a in PCT + ["ar6", "zero_N2O"]:
        line = f"  {a:>12}"
        for ref in ("pct50", "ar6"):
            if a == ref:
                line += f"{'-':>26}"
                continue
            d = paired_dT(D, a, ref)[i2100]
            line += (f"{np.median(d):>+10.4f} "
                     f"[{np.percentile(d, 16):+.4f},{np.percentile(d, 84):+.4f}]".rjust(16))
        print(line)
    print("\n  (K. Positive = warmer than the reference arm.)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(FOLDERNAME, "raw_output"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"raw dir: {args.raw_dir}")
    D = load_all(args.raw_dir)
    report(D)

    print("\n" + "=" * 78)
    print("PANEL C regressions")
    print("=" * 78)
    fits = {}
    for ref_B, tag_B in (("pct50", "refpct50"), ("ar6", "refar6")):
        for bands, tag_b in ((False, ""), (True, "_bands")):
            for mode_C, tag_C in (("range", "rangeX"), ("total", "totalX")):
                f, x, y = build(D, ref_B, mode_C,
                                bands, f"n2o_percentile_3panel_{tag_B}_{tag_C}{tag_b}.png")
                fits[(ref_B, mode_C, bands)] = f
    print("  regression: N2O-attributable dT (response) ON background 2100 warming (predictor)")
    print("  slope ~ 0  ==  N2O's warming effect is independent of the background scenario\n")
    seen = set()
    for (ref_B, mode_C, bands), f in fits.items():
        if bands or mode_C in seen:
            continue
        seen.add(mode_C)
        xlbl = "T(pct05)-T(pct95)  (empirical ambition range)" if mode_C == "range" \
            else "T(ar6)-T(zero_N2O)  (total N2O contribution)"
        print(f"  x = {xlbl:<44} "
              f"slope {f['slope']:+.5f} K/K  95% CI [{f['lo']:+.5f}, {f['hi']:+.5f}]  "
              f"R2 {f['r2']:.4f}  n={f['n']}")
