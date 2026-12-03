#!/usr/bin/env python3
"""
tierE_floor_check.py -- solver diagnostics for the Tier E CDR inversion.

WHY THIS EXISTS
---------------
The Tier E inversion asks: how much CO2 must be removed so that the CO2 forcing
deficit exactly cancels the N2O forcing difference between an abatement arm and
the ar6 baseline? It solves for a target CO2 concentration each year.

Two ways that solve can quietly produce a number that is not model output:

  1. BELOW THE FLOOR. If the target CO2 concentration falls below 277.15 ppm
     (pre-industrial), FaIR's CO2 forcing formula changes branch and the
     carbon-cycle parameters were never calibrated there. Those columns are
     extrapolation. `below_floor_frac` records, per scenario, what fraction of
     the 841 configs breached it.

  2. HIT THE CLIP. The Gauss-Newton step is clipped at 150 ppm. A column that
     hits the clip has had its required removal SILENTLY UNDERSTATED --
     it wanted to move further and was not allowed to. `hit_clip_frac` records
     this per scenario.

Plus `fit_resid_ppm`, the per-(scenario, config) residual of the solve itself.

The C1 and C2 removal_burden rows reported below-floor fractions of 0.17-0.34.
That is a quarter to a third of the ensemble sitting in an uncalibrated regime,
concentrated in the two most policy-relevant categories. This script answers the
only question that matters about that: DOES IT MOVE THE NUMBER?

WHAT IT REPORTS
---------------
  Part 1  Per (category, arm) diagnostics for all 112 solves.
  Part 2  For the full-elimination arms, the median removal recomputed three
          ways -- all scenarios, only unbreached scenarios, and scenarios with
          a mild breach -- at BOTH evaluation years (2100 and the 2280-2300
          plateau), since those differ by ~2.7x and the choice is still open.

A KNOWN LIMITATION, STATED UP FRONT
-----------------------------------
`below_floor_frac` is stored per SCENARIO (a fraction over configs), not as a
per-(scenario, config) mask. So the individual breaching columns cannot be
identified or dropped. The sensitivity test here drops whole scenarios by their
breach fraction, which is coarser. It bounds the effect rather than removing it
exactly -- dropping a scenario whose breach fraction is 0.2 also discards the
80% of its configs that were fine.

If Part 2 shows a material shift, the fix is to have the solve write a boolean
mask instead of a fraction. That is a re-run, so check whether it matters first.

USAGE
    ./.venv/bin/python tierE_floor_check.py
    ./.venv/bin/python tierE_floor_check.py --root postrun/tierE
"""

import argparse
import glob
import os
import sys

import numpy as np

# FaIR's pre-industrial CO2 concentration. Below this the forcing formula
# changes branch and the carbon cycle is outside its calibration range.
FLOOR_PPM = 277.15

# A solve residual above this is worth counting individually.
RESID_THRESH_PPM = 3.0

# Arms representing complete N2O elimination -- the headline quantity.
HEADLINE_ARMS = ("zeroN2O_2026", "zeroN2O_nzco2", "zeroN2O_nzghg")

# Keys Part 1 needs. Arms where no scenario reached the anchor were written
# with a reduced key set, so this is checked rather than assumed.
REQUIRED_DIAG_KEYS = frozenset(
    {"scenario_ids", "below_floor_frac", "hit_clip_frac", "fit_resid_ppm"}
)

# Keys Part 2 additionally needs.
REQUIRED_SENS_KEYS = REQUIRED_DIAG_KEYS | {"removal", "timepoints"}

# The two candidate evaluation conventions.
EVAL_YEAR = 2100
PLATEAU_YEARS = 20  # median over the final N modelled years


def year_index(timepoints, year):
    """Index of `year` in a timepoints axis running 1750.5 ... 2299.5."""
    return int(np.argmin(np.abs(timepoints - (year + 0.5))))


def scan_diagnostics(files):
    """Part 1: cheap pass. Reads only the small diagnostic arrays."""
    rows = []
    for path in files:
        category = os.path.basename(os.path.dirname(path))
        arm = os.path.splitext(os.path.basename(path))[0]

        with np.load(path, allow_pickle=False) as d:
            present = set(d.files)
            missing = REQUIRED_DIAG_KEYS - present
            if missing:
                # Not an error: arms no scenario reached were written with a
                # reduced key set. Record it and name the file rather than
                # dying without saying which one.
                rows.append(dict(category=category, arm=arm, n_scen=0,
                                 path=path, missing=sorted(missing),
                                 present=sorted(present)))
                continue

            n_scen = len(d["scenario_ids"])
            if n_scen == 0:
                rows.append(dict(category=category, arm=arm, n_scen=0,
                                 path=path, missing=None))
                continue

            below = np.asarray(d["below_floor_frac"], dtype=float)
            clip = np.asarray(d["hit_clip_frac"], dtype=float)
            resid = np.abs(np.asarray(d["fit_resid_ppm"], dtype=float))

            rows.append(dict(
                category=category,
                arm=arm,
                n_scen=n_scen,
                below_mean=float(below.mean()),
                below_max=float(below.max()),
                # how many scenarios breached the floor at all
                n_breach=int((below > 0).sum()),
                clip_max=float(clip.max()),
                n_clip=int((clip > 0).sum()),
                resid_p95=float(np.percentile(resid, 95)),
                resid_max=float(resid.max()),
                n_resid_bad=int((resid > RESID_THRESH_PPM).sum()),
                n_cells=int(resid.size),
            ))
    return rows


def print_diagnostics(rows):
    print("=" * 100)
    print("PART 1 -- solver diagnostics, all Tier E solves")
    print("=" * 100)
    print(f"{'cat':<4} {'arm':<20} {'n_scen':>6} {'below_avg':>10} {'below_max':>10} "
          f"{'n_breach':>9} {'clip_max':>9} {'resid_p95':>10} {'>3ppm':>8}")
    print("-" * 100)

    for r in rows:
        if r["n_scen"] == 0:
            note = ("(empty -- no scenario reaches this anchor)"
                    if not r.get("missing")
                    else f"(SKIPPED -- missing {', '.join(r['missing'])})")
            print(f"{r['category']:<4} {r['arm']:<20} {'0':>6}   {note}")
            continue
        flag = ""
        if r["below_mean"] > 0.10:
            flag += " <-- FLOOR"
        if r["n_clip"] > 0:
            flag += " <-- CLIP"
        if r["n_resid_bad"] > 0:
            flag += " <-- RESID"
        print(f"{r['category']:<4} {r['arm']:<20} {r['n_scen']:>6} "
              f"{r['below_mean']:>10.3f} {r['below_max']:>10.3f} "
              f"{r['n_breach']:>9} {r['clip_max']:>9.3f} "
              f"{r['resid_p95']:>10.4f} {r['n_resid_bad']:>8}{flag}")

    # Headline verdicts on the two silent-failure modes.
    print()
    live = [r for r in rows if r["n_scen"] > 0]

    total_clip = sum(r["n_clip"] for r in live)
    if total_clip == 0:
        print("CLIP:  clean -- no scenario in any solve hit the 150 ppm Newton clip.")
    else:
        print(f"CLIP:  *** {total_clip} scenario-solves hit the clip. Their required "
              f"removal is UNDERSTATED. ***")

    total_bad = sum(r["n_resid_bad"] for r in live)
    total_cells = sum(r["n_cells"] for r in live)
    worst = max(r["resid_max"] for r in live)
    print(f"RESID: {total_bad} of {total_cells:,} cells above {RESID_THRESH_PPM} ppm "
          f"({100.0 * total_bad / total_cells:.4f}%); worst = {worst:.3f} ppm.")

    n_floor_arms = sum(1 for r in live if r["below_mean"] > 0.10)
    print(f"FLOOR: {n_floor_arms} of {len(live)} solves have a mean breach fraction "
          f"above 10%. Part 2 tests whether that moves the answer.")

    empty = [r for r in rows if r["n_scen"] == 0 and not r.get("missing")]
    skipped = [r for r in rows if r.get("missing")]
    print(f"EMPTY: {len(empty)} solves have no scenarios (expected for anchored "
          f"arms in C6-C8).")

    if skipped:
        print()
        print(f"SKIPPED: {len(skipped)} file(s) lack keys this script needs. "
              f"Expected for arms no")
        print("         scenario reached, but check the key lists below in case "
              "it is something else:")
        for r in skipped:
            print(f"   {r['path']}")
            print(f"      missing : {', '.join(r['missing'])}")
            print(f"      present : {', '.join(r['present']) or '(nothing)'}")
    print()


def sensitivity(files):
    """Part 2: does excluding floor-breaching scenarios move the median?

    Loads the full `removal` array, so it runs one file at a time and frees
    each before moving on. C3's is ~1.1 GB.
    """
    print("=" * 100)
    print("PART 2 -- does excluding floor-breaching scenarios change the answer?")
    print("=" * 100)
    print("Median removal (GtCO2/yr, negative = removal), recomputed over three")
    print("scenario subsets. 'clean' keeps only scenarios where NO config breached")
    print("277.15 ppm; 'mild' keeps those with a breach fraction <= 10%.")
    print()

    headline_files = [
        f for f in files
        if os.path.splitext(os.path.basename(f))[0] in HEADLINE_ARMS
    ]

    print(f"{'cat':<4} {'arm':<16} {'year':>6} {'n_all':>6} {'med_all':>9} "
          f"{'n_clean':>8} {'med_clean':>10} {'n_mild':>7} {'med_mild':>9} {'shift%':>8}")
    print("-" * 100)

    max_shift = 0.0
    max_shift_where = None

    for path in sorted(headline_files):
        category = os.path.basename(os.path.dirname(path))
        arm = os.path.splitext(os.path.basename(path))[0]

        with np.load(path, allow_pickle=False) as d:
            if REQUIRED_SENS_KEYS - set(d.files):
                continue  # already reported in Part 1
            n_scen = len(d["scenario_ids"])
            if n_scen == 0:
                continue
            below = np.asarray(d["below_floor_frac"], dtype=float)
            timepoints = np.asarray(d["timepoints"], dtype=float)
            removal = np.asarray(d["removal"], dtype=np.float64)

        i_eval = year_index(timepoints, EVAL_YEAR)

        # (n_scen, n_config) at each of the two conventions
        slices = {
            EVAL_YEAR: removal[i_eval],
            f"{int(timepoints[-PLATEAU_YEARS])}-{int(timepoints[-1])}":
                np.median(removal[-PLATEAU_YEARS:], axis=0),
        }
        del removal

        keep_clean = below == 0.0
        keep_mild = below <= 0.10

        for label, block in slices.items():
            med_all = float(np.median(block))
            med_clean = (float(np.median(block[keep_clean]))
                         if keep_clean.any() else np.nan)
            med_mild = (float(np.median(block[keep_mild]))
                        if keep_mild.any() else np.nan)

            if np.isfinite(med_clean) and med_all != 0.0:
                shift = 100.0 * (med_clean - med_all) / abs(med_all)
            else:
                shift = np.nan

            if np.isfinite(shift) and abs(shift) > abs(max_shift):
                max_shift = shift
                max_shift_where = f"{category}/{arm} @ {label}"

            print(f"{category:<4} {arm:<16} {str(label):>6} "
                  f"{n_scen:>6} {med_all:>9.3f} "
                  f"{int(keep_clean.sum()):>8} {med_clean:>10.3f} "
                  f"{int(keep_mild.sum()):>7} {med_mild:>9.3f} "
                  f"{shift:>7.1f}%")
        print()

    print("-" * 100)
    if max_shift_where is None:
        print("VERDICT: no headline arm had scenarios to compare.")
    elif abs(max_shift) < 5.0:
        print(f"VERDICT: largest shift from dropping breaching scenarios is "
              f"{max_shift:+.1f}% ({max_shift_where}).")
        print("         Below 5% -- the floor breaches are not driving the result.")
        print("         Report the number as-is, with the breach fraction stated "
              "as a caveat in methods.")
    elif abs(max_shift) < 15.0:
        print(f"VERDICT: largest shift is {max_shift:+.1f}% ({max_shift_where}).")
        print("         Material but not disqualifying. Report both numbers, or "
              "report the clean subset")
        print("         as the headline and the full set as a sensitivity.")
    else:
        print(f"VERDICT: *** largest shift is {max_shift:+.1f}% "
              f"({max_shift_where}). ***")
        print("         The floor breaches ARE driving the result. The stored "
              "per-scenario fraction is")
        print("         too coarse to fix this in post -- the solve needs to write "
              "a per-(scenario, config)")
        print("         boolean mask so the breaching columns can be excluded "
              "individually.")
    print()
    print("Reminder: dropping a whole scenario also discards its non-breaching "
          "configs, so these")
    print("shifts bound the effect rather than isolating it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="postrun/tierE",
                    help="Tier E directory (default: postrun/tierE)")
    ap.add_argument("--skip-sensitivity", action="store_true",
                    help="Part 1 only; skip the arrays that take time to load")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "*", "*.npz")))
    if not files:
        sys.exit(f"No .npz files under {args.root!r}. "
                 f"Run from the project root, or pass --root.")

    print(f"\nTier E floor check -- {len(files)} solve files under {args.root}\n")

    rows = scan_diagnostics(files)
    print_diagnostics(rows)

    if not args.skip_sensitivity:
        sensitivity(files)


if __name__ == "__main__":
    main()
