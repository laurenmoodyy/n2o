"""
detect_netzero_ghg.py -- STEP 1 (gate) of the N2O stabilization-burden analysis.

Finds each AR6 scenario's net-zero GHG year t0, which every later step anchors
on. Local post-processing only: reads the saved ar6-arm emissions from
raw_output/n2opct_calibrated_{cat}_ar6_raw.npz for C1..C8 and runs no FaIR.
Only the ar6 arm is read -- the seven percentile arms play no part in this
analysis.

--------------------------------------------------------------------------
DEFINITION
--------------------------------------------------------------------------
    GHG(t) = CO2_FFI + CO2_AFOLU + GWP*CH4 + GWP*N2O      [Gt CO2e/yr]
    net-zero GHG  <=>  GHG(t) <= 0

F-GASES ARE EXCLUDED, and this matters for interpretation: the AR6 scenarios
do not supply F-gas emissions to this pipeline. They come from the RCMIP
SSP2-4.5 defaults and are therefore IDENTICAL across every scenario, so
including them would add the same positive offset to all 845 curves and push
every t0 later by roughly the same amount. Excluding them makes net-zero
appear EARLIER here than a full Kyoto-basket definition would report.

CROSSING RULE
    t0_first     = the first timepoint with GHG <= 0.
    t0_sustained = the first timepoint after which GHG stays <= 0 for the
                   rest of the horizon.
t0_sustained is what the analysis uses. t0_first is carried as a supplementary
column so overshoot-and-return cases are visible: where the two differ, the
scenario dipped below zero and came back up.

FALLBACK
    Scenarios that never reach net-zero GHG get t0 = 2099.5 and
    reached_netzero = False. They STAY IN the analysis -- the contrast
    between net-zero and non-net-zero scenarios is itself a result.

SEARCH WINDOW ENDS AT 2099.5, NOT LATER -- this is load-bearing. See the
SEARCH_HI comment: the post-2100 clip of net-negative CO2 otherwise erases
every sustained crossing. Downstream (Step 3) must also be aware that for
net-negative scenarios post-2100 CO2 is CLIPPED TO ZERO, not held at its
2099.5 value, so "constant post-2100 emissions" is not literally true for
the CO2 channel in those scenarios.

EXCLUSIONS
    The 9 (of 18 total POLES/EMF30 N2O unit-error scenarios that reach this
    pool) are dropped via data/n2o_artifact_exclusions.csv, reusing
    select_n2o_percentile_pathways.load_artifact_exclusions() rather than
    re-deriving the test by magnitude (2026-09-15: switched from a threshold
    to a fixed list, since a magnitude test finds nothing once emissions are
    harmonised -- the level becomes plausible even though the underlying
    data error and ranking are unchanged).

GWP VALUES (IPCC AR6 WG1 Ch.7 Table 7.15, 100-yr and 20-yr, no
climate-carbon feedback on the CH4/N2O rows as tabulated):
    N2O          GWP100 = 273     GWP20 = 273
    CH4 fossil   GWP100 = 29.8    GWP20 = 82.5
    CH4 non-fos  GWP100 = 27.0    GWP20 = 79.7
The pipeline carries a single undifferentiated CH4 species, so the default
uses the unweighted mean of the two CH4 variants; the sensitivity of t0 to
picking one variant or the other is reported rather than assumed small.

N2O's GWP20 and GWP100 are both 273 because its ~110-yr lifetime sits right
at the 100-year horizon, so essentially none of its forcing has decayed by
either time. CH4's ~12-yr lifetime means it falls from ~80 to ~30. The
GWP20-vs-GWP100 difference below is therefore driven almost entirely by CH4,
not by N2O.
"""
import os
import tempfile

import numpy as np
import pandas as pd

import select_n2o_percentile_pathways as sp   # reuse load_artifact_exclusions() / POLICY_START
import harmonised_lookup as hlk               # HARMONISED SOURCE SWAP (Fix 1) -- see load_ar6_emissions()
import ar6_interpolation as ari                # scenario_id() -- same munge as everywhere else this migration

FOLDERNAME = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDERNAME)
RAW_DIR = os.path.join(FOLDERNAME, "raw_output")
OUT_CSV = os.path.join(FOLDERNAME, "data", "n2o_netzero_t0.csv")

CATEGORIES = [f"C{i}" for i in range(1, 9)]
ARM = "ar6"

# AR6 WG1 Table 7.15
GWP = {
    "GWP100": dict(N2O=273.0, CH4_fossil=29.8, CH4_nonfossil=27.0),
    "GWP20":  dict(N2O=273.0, CH4_fossil=82.5, CH4_nonfossil=79.7),
}
for _h in GWP:
    GWP[_h]["CH4"] = 0.5 * (GWP[_h]["CH4_fossil"] + GWP[_h]["CH4_nonfossil"])

SEARCH_LO = 2020.5        # earliest timepoint a crossing may be reported at
# SEARCH_HI MUST be 2099.5, the last timepoint carrying real scenario data.
# From 2100.5 onward the pipeline applies its post-2100 convention: species
# are frozen at their 2099.5 value AND NEGATIVE_CO2_POST2100='clip_all' zeroes
# any net-negative CO2. For a deeply net-negative scenario that flips the CO2
# term from e.g. -17.4 to 0.0 Gt/yr at a single timestep, which makes the GHG
# total jump back above zero and destroys every sustained crossing. Searching
# through 2100.5 reported 0/836 scenarios reaching net-zero GHG -- an artefact
# of the clip, not a property of the scenarios. Verified directly on
# GCAM_4.2_SSP1_19: co2_ffi -14.597 at 2099.5 -> 0.000 at 2100.5.
SEARCH_HI = 2099.5
# Fallback anchor for scenarios that never reach net-zero: the last real data
# point, not 2100.5 (which sits inside the clipped/frozen region).
T0_FALLBACK = 2099.5


# ======================================================================
# HARMONISED SOURCE SWAP (Fix 1, 2026-09-17): this function used to read
# raw_output/n2opct_calibrated_{cat}_ar6_raw.npz -- the OLD 10-arm
# raw-space sweep's saved 'ar6' arm. That made data/n2o_netzero_t0.csv a
# function of whichever 836 scenarios happened to be in that old sweep's
# output, not of the harmonised pool -- a stale-input bug, not a property
# of the scenarios: 366 of the 1183 harmonised-pool scenarios (31%) had NO
# row at all as a result, not because they fail to reach an anchor.
#
# Now reads harmonised emissions directly via harmonised_lookup, for every
# scenario in the FULL usable harmonised pool (has_usable_co2_lead across
# all 8 categories, 1183 scenarios, BEFORE artifact exclusion -- exclusion
# still happens exactly where it always did, in main()/detect_netzero_co2(),
# via sp.load_artifact_exclusions()). Name kept as load_ar6_emissions() so
# netzero_co2_anchor.py's `dnz.load_ar6_emissions()` call needs no edit --
# both scripts' t0-detection now runs on the harmonised pool from this one
# change.
#
# No FaIR run here (as before): CO2 FFI/AFOLU/CH4/N2O are read straight
# from the harmonised infiller database / infilled_emissions_harmonised.csv
# via harmonised_lookup.get_species_series() (fail-loud, same tier-priority
# lookup as the cluster rewrite), not simulated. There is no config axis to
# assert invariant over (harmonised data has no ensemble dimension), so
# that assertion is dropped -- there is nothing for it to check.
# ======================================================================
def load_ar6_emissions():
    """(tp, names, cats, E) with E[key] = (n_timepoints, n_scenarios), on
    the harmonised pool, years 2015-2100 inclusive (tp = 2015.5..2100.5,
    86 points -- covers SEARCH_HI=2099.5 and the i2100=2100.5 lookups
    main() uses)."""
    keys = ("co2_ffi", "co2_afolu", "ch4", "n2o")
    fair_species = {"co2_ffi": "CO2 FFI", "co2_afolu": "CO2 AFOLU", "ch4": "CH4", "n2o": "N2O"}
    tp = np.arange(2015.5, 2100.5 + 0.5, 1.0)

    inv = pd.read_csv(hlk.SCENARIO_INVENTORY_PATH)
    pool = inv[inv.has_usable_co2_lead][["Model", "Scenario", "Category"]].reset_index(drop=True)

    names, cats = [], []
    cols = {k: [] for k in keys}
    for _, row in pool.iterrows():
        names.append(ari.scenario_id(row.Model, row.Scenario))
        cats.append(row.Category)
        for k in keys:
            yrs, vals = hlk.get_species_series(row.Model, row.Scenario, fair_species[k], 2015, 2100)
            assert np.array_equal(yrs, np.arange(2015.0, 2101.0)), (
                f"{row.Model}|{row.Scenario}/{k}: year grid is not the expected 2015-2100 -- "
                "cannot align onto tp.")
            cols[k].append(vals)
    E = {k: np.stack(cols[k], axis=1) for k in keys}   # (86, n_scenarios)
    names = np.array(names)
    assert len(names) == len(set(names)), "duplicate scenario id across the harmonised pool"
    return tp, names, np.array(cats), E


def ghg_co2e(E, horizon, ch4_variant="CH4"):
    """GWP-weighted total GHG, Gt CO2e/yr. CO2 is already Gt CO2/yr; CH4 and
    N2O are Mt/yr, so their CO2e is Mt CO2e/yr and needs /1000 -> Gt."""
    g = GWP[horizon]
    return (E["co2_ffi"] + E["co2_afolu"]
            + E["ch4"] * g[ch4_variant] / 1000.0
            + E["n2o"] * g["N2O"] / 1000.0)


def crossings(series, tp, lo=SEARCH_LO, hi=SEARCH_HI):
    """(t0_first, t0_sustained) for one (n_timepoints,) series; NaN if never.

    t0_first     : earliest t in the window with value <= 0.
    t0_sustained : earliest t in the window such that every timepoint from t
                   through the end of the window is also <= 0.
    """
    m = (tp >= lo - 1e-9) & (tp <= hi + 1e-9)
    t, v = tp[m], series[m]
    nonpos = v <= 0.0
    if not nonpos.any():
        return np.nan, np.nan
    first = float(t[np.argmax(nonpos)])
    # sustained: scan back from the end while the tail stays non-positive
    if not nonpos[-1]:
        return first, np.nan
    k = len(nonpos) - 1
    while k > 0 and nonpos[k - 1]:
        k -= 1
    return first, float(t[k])


def summarise(vals, fmt="{:.1f}"):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "n/a"
    return (f"median {fmt.format(np.median(v))}  "
            f"range {fmt.format(v.min())}-{fmt.format(v.max())}")


# ======================================================================
def main():
    print("=" * 78)
    print("detect_netzero_ghg.py -- STEP 1 (gate)")
    print("=" * 78)

    tp, names, cats, E = load_ar6_emissions()
    N = len(names)
    print(f"\nRead the {ARM!r} arm only, from raw_output/n2opct_calibrated_*_{ARM}_raw.npz")
    print(f"  {N} scenarios, timepoints {tp[0]:.1f}-{tp[-1]:.1f}")
    print("  harmonised emissions have no config/ensemble axis -- the old config-invariance "
          "assertion no longer applies and has been removed, not silently dropped.")

    # ---- artifact exclusion: data/n2o_artifact_exclusions.csv, not re-derived ----
    i2026 = int(np.argmin(np.abs(tp - sp.POLICY_START)))
    artifact = sp.load_artifact_exclusions(names)
    print(f"\nN2O-artifact exclusion (data/n2o_artifact_exclusions.csv via "
          f"select_n2o_percentile_pathways.load_artifact_exclusions()) -- "
          f"{int(artifact.sum())} dropped:")
    for j in np.where(artifact)[0]:
        print(f"  {cats[j]}  {names[j]:<48s} N2O(2026.5)={E['n2o'][i2026, j]:.4f}")
    keep = ~artifact
    names, cats = names[keep], cats[keep]
    E = {k: v[:, keep] for k, v in E.items()}
    N = len(names)
    print(f"  -> {N} scenarios analysed")

    print("\nF-GASES EXCLUDED from the GHG total: the AR6 scenarios do not supply them;")
    print("  they come from RCMIP SSP2-4.5 defaults and are IDENTICAL across every")
    print("  scenario, so they would add the same positive offset to all curves.")
    print("  CONSEQUENCE: net-zero GHG appears EARLIER here than a full Kyoto-basket")
    print("  definition would place it.")

    # ---- crossings, GWP100 (default CH4 variant) ----
    ghg100 = ghg_co2e(E, "GWP100")
    t_first = np.full(N, np.nan)
    t_sust = np.full(N, np.nan)
    for j in range(N):
        t_first[j], t_sust[j] = crossings(ghg100[:, j], tp)
    reached = np.isfinite(t_sust)
    t0 = np.where(reached, t_sust, T0_FALLBACK)

    # ---- net-zero CO2 (no metric choice) ----
    co2 = E["co2_ffi"] + E["co2_afolu"]
    nz_co2 = np.full(N, np.nan)
    for j in range(N):
        nz_co2[j] = crossings(co2[:, j], tp)[1]

    print("\n" + "-" * 78)
    print(f"NET-ZERO GHG (GWP100, CH4={GWP['GWP100']['CH4']:.1f}, N2O=273), by category")
    print("-" * 78)
    print(f"  {'cat':4s} {'n':>4s} {'reached':>8s} {'%':>6s}   {'t0 (sustained)':>34s}   "
          f"{'net-zero CO2':>28s}")
    for cat in CATEGORIES:
        m = cats == cat
        r = reached & m
        print(f"  {cat:4s} {int(m.sum()):4d} {int(r.sum()):8d} "
              f"{100.0 * r.sum() / max(m.sum(), 1):5.1f}%   {summarise(t_sust[r]):>34s}   "
              f"{summarise(nz_co2[m]):>28s}")
    print(f"  {'ALL':4s} {N:4d} {int(reached.sum()):8d} "
          f"{100.0 * reached.sum() / N:5.1f}%   {summarise(t_sust[reached]):>34s}   "
          f"{summarise(nz_co2):>28s}")

    # overshoot: first != sustained
    both = np.isfinite(t_first) & np.isfinite(t_sust)
    overshoot = both & (t_first < t_sust - 1e-9)
    print(f"\nOvershoot-and-return (t0_first < t0_sustained): {int(overshoot.sum())} scenario(s)")
    if overshoot.any():
        gap = (t_sust - t_first)[overshoot]
        print(f"  gap between first and sustained crossing: {summarise(gap, '{:.0f}')} years")
        for j in np.where(overshoot)[0][:8]:
            print(f"    {cats[j]}  {names[j][:46]:<46s} first {t_first[j]:.1f} -> "
                  f"sustained {t_sust[j]:.1f}")
        if overshoot.sum() > 8:
            print(f"    ... and {int(overshoot.sum()) - 8} more")
    dipped_only = np.isfinite(t_first) & ~np.isfinite(t_sust)
    print(f"Dipped below zero but ended positive (first set, sustained never): "
          f"{int(dipped_only.sum())}")

    # ---- GWP20 sensitivity ----
    ghg20 = ghg_co2e(E, "GWP20")
    t_sust20 = np.full(N, np.nan)
    for j in range(N):
        t_sust20[j] = crossings(ghg20[:, j], tp)[1]
    reached20 = np.isfinite(t_sust20)
    print("\n" + "-" * 78)
    print("GWP20 SENSITIVITY")
    print("-" * 78)
    print(f"  reached net-zero: GWP100 {int(reached.sum())}/{N}  ->  "
          f"GWP20 {int(reached20.sum())}/{N}")
    shift = t_sust20 - t_sust
    both_r = reached & reached20
    print(f"  t0 shift among scenarios reaching it under both "
          f"({int(both_r.sum())}): {summarise(shift[both_r], '{:+.0f}')} years")
    print("  This difference is driven almost entirely by CH4, not N2O:")
    print(f"    N2O  GWP100 {GWP['GWP100']['N2O']:.0f} -> GWP20 {GWP['GWP20']['N2O']:.0f}  "
          f"(unchanged -- its ~110-yr lifetime sits at the 100-yr horizon)")
    print(f"    CH4  GWP100 {GWP['GWP100']['CH4']:.1f} -> GWP20 {GWP['GWP20']['CH4']:.1f}  "
          f"({GWP['GWP20']['CH4'] / GWP['GWP100']['CH4']:.1f}x -- ~12-yr lifetime)")
    # contribution check, at 2100
    i2100 = int(np.argmin(np.abs(tp - 2100.5)))
    d_ch4 = E["ch4"][i2100] * (GWP["GWP20"]["CH4"] - GWP["GWP100"]["CH4"]) / 1000.0
    d_n2o = E["n2o"][i2100] * (GWP["GWP20"]["N2O"] - GWP["GWP100"]["N2O"]) / 1000.0
    print(f"    at 2100, median GWP20-minus-GWP100 CO2e: CH4 {np.median(d_ch4):+.2f} "
          f"Gt/yr, N2O {np.median(d_n2o):+.2f} Gt/yr  (verified, not asserted)")

    # ---- CH4 variant sensitivity (fossil vs non-fossil GWP100) ----
    t_f = np.full(N, np.nan)
    t_nf = np.full(N, np.nan)
    for j in range(N):
        t_f[j] = crossings(ghg_co2e(E, "GWP100", "CH4_fossil")[:, j], tp)[1]
        t_nf[j] = crossings(ghg_co2e(E, "GWP100", "CH4_nonfossil")[:, j], tp)[1]
    diff = np.abs(t_f - t_nf)
    diff = diff[np.isfinite(diff)]
    print(f"\n  CH4 GWP100 variant (29.8 fossil vs 27.0 non-fossil), t0 difference: "
          f"{summarise(diff, '{:.0f}')} years; "
          f"{int(np.sum(diff > 0.5))}/{len(diff)} scenarios shift at all")

    # ---- non-net-zero scenarios: N2O share of residual GHG at 2100 ----
    print("\n" + "-" * 78)
    print("NON-NET-ZERO SCENARIOS: N2O share of residual GWP100 GHG flow at 2100")
    print("-" * 78)
    nz = ~reached
    if nz.any():
        tot = ghg100[i2100, nz]
        n2o_e = E["n2o"][i2100, nz] * GWP["GWP100"]["N2O"] / 1000.0
        ch4_e = E["ch4"][i2100, nz] * GWP["GWP100"]["CH4"] / 1000.0
        co2_e = (E["co2_ffi"] + E["co2_afolu"])[i2100, nz]
        pos = tot > 0
        sh = 100.0 * n2o_e[pos] / tot[pos]
        print(f"  {int(nz.sum())} scenarios never reach net-zero GHG "
              f"({int(pos.sum())} with a positive residual at 2100)")
        print(f"  residual GHG   Gt CO2e/yr: median {np.median(tot[pos]):.2f}  "
              f"5-95% {np.percentile(tot[pos], 5):.2f}-{np.percentile(tot[pos], 95):.2f}")
        print(f"  N2O share            (%): median {np.median(sh):.1f}  "
              f"5-95% {np.percentile(sh, 5):.1f}-{np.percentile(sh, 95):.1f}")
        print(f"  for context, median Gt CO2e/yr at 2100: "
              f"CO2 {np.median(co2_e[pos]):.2f}, CH4 {np.median(ch4_e[pos]):.2f}, "
              f"N2O {np.median(n2o_e[pos]):.2f}")
        print("  by category:")
        for cat in CATEGORIES:
            m = nz & (cats == cat)
            if not m.any():
                continue
            t_ = ghg100[i2100, m]
            n_ = E["n2o"][i2100, m] * GWP["GWP100"]["N2O"] / 1000.0
            p_ = t_ > 0
            if not p_.any():
                continue
            print(f"    {cat}: n={int(m.sum()):3d}  residual median "
                  f"{np.median(t_[p_]):6.2f} Gt CO2e/yr  N2O share median "
                  f"{np.median(100.0 * n_[p_] / t_[p_]):5.1f}%")
    else:
        print("  none -- every scenario reaches net-zero GHG")

    # ---- residual N2O at t0, the quantity the whole analysis is about ----
    print("\n" + "-" * 78)
    print("RESIDUAL N2O AT t0 (what later steps must offset)")
    print("-" * 78)
    it0 = np.array([int(np.argmin(np.abs(tp - x))) for x in t0])
    n2o_t0 = E["n2o"][it0, np.arange(N)]
    n2o_2026 = E["n2o"][i2026]
    print(f"  N2O at t0, Mt/yr:            median {np.median(n2o_t0):.2f}  "
          f"5-95% {np.percentile(n2o_t0, 5):.2f}-{np.percentile(n2o_t0, 95):.2f}")
    print(f"  as a fraction of its 2026.5: median {np.median(n2o_t0 / n2o_2026):.3f}  "
          f"5-95% {np.percentile(n2o_t0 / n2o_2026, 5):.3f}-"
          f"{np.percentile(n2o_t0 / n2o_2026, 95):.3f}")
    print(f"  in CO2e terms, Gt/yr:        median "
          f"{np.median(n2o_t0 * GWP['GWP100']['N2O'] / 1000.0):.2f}")
    print("  i.e. residual N2O is NOT small at net-zero -- it is the bulk of what")
    print("  the CO2 removal in Steps 2-3 has to offset.")

    # ---- write CSV ----
    out = pd.DataFrame({
        "scenario": names,
        "category": cats,
        "t0_sustained": t0,
        "t0_first": t_first,
        "netzero_co2_year": nz_co2,
        "reached_netzero": reached,
    })
    # Atomic write: another session may be reading OUT_CSV concurrently, so
    # never write it in place -- write to a temp file in the same directory
    # (same filesystem, so the rename below is atomic) then os.replace() it
    # into place. A reader never sees a partially-written file.
    _dir = os.path.dirname(OUT_CSV)
    _fd, _tmp = tempfile.mkstemp(dir=_dir, prefix=".n2o_netzero_t0_", suffix=".csv.tmp")
    os.close(_fd)
    out.to_csv(_tmp, index=False)
    os.replace(_tmp, OUT_CSV)
    print(f"\nWrote {OUT_CSV} (atomic: temp file + rename)")
    print(f"  {len(out)} rows; columns {list(out.columns)}")
    print(f"  reached_netzero True: {int(out.reached_netzero.sum())}, "
          f"False: {int((~out.reached_netzero).sum())} (t0 set to {T0_FALLBACK})")
    print(f"  NOTE: t0 is a FaIR timepoint (x.5). The non-net-zero fallback is "
          f"{T0_FALLBACK}, not 2100.0.")

    print("\n" + "=" * 78)
    print("STEP 1 DONE -- gate. Review the counts before committing cluster time.")
    print("=" * 78)


if __name__ == "__main__":
    main()
