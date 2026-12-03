"""
RETAINED AS A RECORD OF THE INVESTIGATION. NOT PRODUCTION CODE.

This module is not called by anything in this project and must not be
wired back in. It is kept on disk, and the formula below is preserved,
because the investigation it documents was real and its result is part
of the methods record (methods_text/nox_correction_note.md).

What this was and why it isn't used: fill_from_rcmip() delivers RCMIP's
NOx as-is. fair-calibrate's AR6-updated_no-contrails constraint set (the
841-member ensemble this project's calibrated_constrained_parameters_v1.4.0.csv
comes from) does NOT use that series -- its own build script
(08_make-ssp-emissions-binary.py) overwrites NOx with the GFED-sector
formula below before running. Measured: our fill_from_rcmip() NOx sits
~4.3-4.8% low against that corrected series over 2000-2022 (~7 Mt/yr
near-constant absolute shortfall), growing to >30% low in the 19th
century. Applying it (tested, then reverted) closed 75.5% of the
raw-path CH4-vs-observations bias, 48.3% of the harmonised-path bias,
and 29.5% of a temperature-residual gap against the calibration's own
published targets -- a real, measured, and non-trivial effect.

It was reverted because AR6's own harmonised emissions database turns
out to be built on the UNCORRECTED RCMIP convention -- confirmed
directly: AR6's harmonised NOx matches fill_from_rcmip()'s uncorrected
value at 2015 to ten significant figures. fair-calibrate and AR6 are two
different projects that each ran their own FaIR setup internally
consistently (calibration: corrected NOx; AR6: uncorrected NOx); this
project is the first to combine fair-calibrate's ensemble with AR6's
emissions, so it is the first to meet this seam. Correcting only the
pre-2015 shared history (the only place the fix could be applied without
inventing a method, since AR6's harmonised file carries NOx as a single
variable with no sectors to apply the formula to) created a new +4.22%
discontinuity at the 2015 join, on the path that most needs a clean
splice there. A documented, understood, near-constant small mismatch
against the calibration was judged better than that discontinuity.
"""
import numpy as np
import pandas as pd

RCMIP_EMISSIONS_CSV = "/Users/laurenmoody/Library/Caches/pooch/4e0139cb5adff04ce6ccd33237419e53-rcmip-emissions-annual-means-v5-1-0.csv"

GFED_SECTORS = [
    "Emissions|NOx|MAGICC AFOLU|Agricultural Waste Burning",
    "Emissions|NOx|MAGICC AFOLU|Forest Burning",
    "Emissions|NOx|MAGICC AFOLU|Grassland Burning",
    "Emissions|NOx|MAGICC AFOLU|Peat Burning",
]
# NO2/NO molecular weight ratio. The GFED-sourced AFOLU burning sectors are
# reported on a NO (not NO2) mass basis; MAGICC's own "Agriculture" and
# "Fossil and Industrial" NOx sectors are already NO2-mass-basis, so only
# the burning term needs this scaling before the three groups can be
# summed on a common basis. (fair-calibrate 08_make-ssp-emissions-binary.py)
NO_TO_NO2_MASS_FACTOR = 46.006 / 30.006


def corrected_nox_rcmip(scenario, rcmip_path=RCMIP_EMISSIONS_CSV):
    """
    The calibration's own corrected NOx series for `scenario` (annual,
    World), calendar years 1750-2499.

    Formula, from fair-calibrate's 08_make-ssp-emissions-binary.py:
        (sum of 4 GFED AFOLU-burning sectors) x NO_TO_NO2_MASS_FACTOR
        + Emissions|NOx|MAGICC AFOLU|Agriculture
        + Emissions|NOx|MAGICC Fossil and Industrial

    Returns (years, values) as two 1-D numpy arrays, both length 750.
    """
    df = pd.read_csv(rcmip_path)

    def pull(var):
        return (df.loc[(df["Scenario"] == scenario) & (df["Region"] == "World") &
                       (df["Variable"] == var), "1750":"2500"]
                .interpolate(axis=1).values.squeeze())

    burning = sum(pull(v) for v in GFED_SECTORS) * NO_TO_NO2_MASS_FACTOR
    ag = pull("Emissions|NOx|MAGICC AFOLU|Agriculture")
    fi = pull("Emissions|NOx|MAGICC Fossil and Industrial")
    corrected = (burning + ag + fi)[:750]
    years = np.arange(1750, 2500)
    return years, corrected


def apply_nox_correction(f, scenario, rcmip_path=RCMIP_EMISSIONS_CSV):
    """
    Overwrite f.emissions' NOx for `scenario` with the calibration's
    corrected series, linearly interpolated onto f's own (midyear)
    timepoints. Call immediately after f.fill_from_rcmip() and before
    fill_species_configs()/run() -- every entry point in this migration
    that uses RCMIP-sourced NOx calls this, and only this, for the fix.

    Returns the corrected array (timepoints, config) actually written, for
    callers that want to reuse it (e.g. to rebuild a "baseline_emissions"
    snapshot for broadcasting to derived scenarios).
    """
    tp = np.asarray(f.timepoints)
    years, corrected = corrected_nox_rcmip(scenario, rcmip_path=rcmip_path)
    corrected_mid = np.interp(tp, years.astype(float), corrected)
    n_config = f.emissions.sizes["config"]
    written = np.tile(corrected_mid[:, None], (1, n_config))
    f.emissions.loc[dict(scenario=scenario, specie="NOx")] = written
    return written


if __name__ == "__main__":
    # Step 1 assertion: reproduce the exact values already computed by hand
    # in Check 2a, at the four years already checked.
    years, corrected = corrected_nox_rcmip("ssp245")
    expected = {2000: 142.6945, 2014: 162.6680, 2019: 156.7595, 2022: 153.9869}
    print("=== assertion: corrected_nox_rcmip('ssp245') vs Check 2a hand-computed values ===")
    for y, exp in expected.items():
        got = float(corrected[years == y][0])
        print(f"  {y}: got={got:.4f}  expected~={exp:.4f}  diff={got - exp:+.6f}")
        assert abs(got - exp) < 0.001, f"mismatch at {y}: {got} vs {exp}"
    print("PASS -- shared module reproduces the Check 2a values exactly.")
