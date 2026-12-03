"""
ar6_interpolation.py -- corrected AR6 -> annual-timeseries interpolation.

WHY THIS FILE EXISTS
--------------------
The original recipe (`extract_c6_emissions_for_fair.py:interpolate_emissions`,
replicated verbatim as `N2O_scenario_exploration._interpolate_like_pipeline`)
hardcodes its interpolation anchors to DECADES only:

    known_years = [2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]

and never reads the 2025 / 2035 / 2045 / 2055 columns even though the AR6
database reports them. That was an inherited assumption from when the
extraction only had decade columns in hand -- there is no stated rationale
for discarding sub-decadal future structure, and it is measurably wrong:

  * the N2O(2026.5) policy-start anchor is biased by up to 16% (55 of 836
    scenarios biased >5%), because a sharp reported 2020->2025 decline gets
    smoothed away by the 2020->2030 chord. That anchor multiplies an arm's
    ENTIRE grafted trajectory, so the error is not local.
  * the mitigation-ambition ranking metric moves by up to 11.6 units on a
    scale whose percentile spacing is only 3-6 units; 108 scenarios move
    more than 5 ambition-percentile points.
  * cumulative emissions 2026.5-2100 move much less (median -0.008%,
    worst -3.3%) -- the decade points are real, so the chord integrates
    acceptably. It is the ANCHOR and the RANKING that break.

WHAT THIS FILE DOES DIFFERENTLY
-------------------------------
Uses every reported year column that actually exists FOR THAT ROW, at or
after `MIN_ANCHOR_YEAR` (2020). Anchors are detected per row, not assumed:
AR6 is 5-yearly to ~2060 and 10-yearly after, individual scenarios are
sometimes missing columns, and `np.interp` handles the resulting irregular
spacing correctly.

WHAT IS DELIBERATELY UNCHANGED
------------------------------
Pre-2020 reported points (2005, 2010, 2015, ...) are still excluded. That
exclusion is the one with a documented rationale in the original docstring:
np.interp's boundary behaviour then holds the 2020 value flat backward for
every year before 2020, which is exactly what the historical portion of the
FaIR run wants (the 1750-2019 span comes from RCMIP, and the 2020.5-2025.5
window is separately bridged by the converging RCMIP harmonisation).

Consequence, stated plainly: a sweep built on this module's output will NOT
be bit-identical to the earlier decade-anchored sweeps' `ar6` arm.
"""
import numpy as np
import pandas as pd

META_COLUMNS = ["Model", "Scenario", "Region", "Variable", "Unit"]

# Anchors at or after this year are used; earlier reported points are
# deliberately ignored (see module docstring).
MIN_ANCHOR_YEAR = 2020.0

# The annual half-year grid the original recipe produced. Kept identical so
# downstream indexing is unchanged.
DEFAULT_TARGET_YEARS = np.arange(1995.5, 2099.5 + 0.5, 1.0)

# The old, wrong anchor set -- kept only so callers can reproduce the legacy
# behaviour for A/B comparison. Do not use it for new results.
LEGACY_DECADE_ANCHORS = np.array(
    [2020.0, 2030.0, 2040.0, 2050.0, 2060.0, 2070.0, 2080.0, 2090.0, 2100.0]
)


def year_columns(df):
    """{float year: column label} for every column of `df` that parses as a year."""
    out = {}
    for c in df.columns:
        try:
            out[float(c)] = c
        except (ValueError, TypeError):
            pass
    return out


def interpolate_row(row, ycols, target_years, min_anchor_year=MIN_ANCHOR_YEAR,
                    anchors=None):
    """
    One AR6 row -> values on `target_years`.

    Anchors are every year column >= min_anchor_year that this row actually
    reports (non-NaN). Pass `anchors` to force a fixed anchor set (used only
    to reproduce the legacy decade behaviour).

    Returns (values, anchor_years_used).
    """
    if anchors is None:
        cand = np.array(sorted(y for y in ycols if y >= min_anchor_year - 1e-9))
    else:
        cand = np.asarray(sorted(anchors), dtype=float)

    vals = np.array([
        float(row[ycols[y]]) if (y in ycols and pd.notna(row[ycols[y]])) else np.nan
        for y in cand
    ])
    good = ~np.isnan(vals)
    if good.sum() < 2:
        raise ValueError(
            f"row reports only {int(good.sum())} usable anchor(s) at/after "
            f"{min_anchor_year:.0f}; cannot interpolate"
        )
    yy, vv = cand[good], vals[good]
    return np.interp(np.asarray(target_years, dtype=float), yy, vv), yy


def interpolate_variable(raw_df, variable_name, target_years=None,
                         min_anchor_year=MIN_ANCHOR_YEAR, anchors=None,
                         return_anchor_report=False):
    """
    Drop-in replacement for `_interpolate_like_pipeline`, but anchor-correct.

    Same signature/return shape as the original (meta columns + one column
    per target year, named by str(year)), so callers that then hand the frame
    to `df_to_timeseries`-style column slicing keep working.

    With `return_anchor_report=True` also returns a DataFrame recording, per
    row, how many anchors were used and their span -- so a run can print
    what it actually interpolated across instead of asserting it.
    """
    if target_years is None:
        target_years = DEFAULT_TARGET_YEARS
    target_years = np.asarray(target_years, dtype=float)

    sub = raw_df[raw_df["Variable"] == variable_name].reset_index(drop=True)
    if len(sub) == 0:
        raise ValueError(f"no rows for Variable={variable_name!r}")
    ycols = year_columns(sub)

    out = np.empty((len(sub), len(target_years)))
    report = []
    for i in range(len(sub)):
        vals, used = interpolate_row(sub.iloc[i], ycols, target_years,
                                     min_anchor_year=min_anchor_year,
                                     anchors=anchors)
        out[i, :] = vals
        report.append(dict(
            Model=sub.iloc[i]["Model"], Scenario=sub.iloc[i]["Scenario"],
            n_anchors=len(used), first_anchor=used[0], last_anchor=used[-1],
            n_subdecadal=int(np.sum(used % 10 != 0)),
        ))

    interp_df = pd.DataFrame(out, columns=[str(y) for y in target_years])
    res = pd.concat([sub[META_COLUMNS].reset_index(drop=True), interp_df], axis=1)
    if return_anchor_report:
        return res, pd.DataFrame(report)
    return res


def freeze_after(series, target_years, freeze_year=2099.5):
    """Hold the `freeze_year` value flat for every later target year.

    Matches the sweep pipeline's post-2100 convention (species frozen at
    their 2099.5 value), so a grid that extends past 2099.5 behaves the same
    way the saved sweep output does.
    """
    target_years = np.asarray(target_years, dtype=float)
    out = np.array(series, dtype=float, copy=True)
    k = int(np.argmin(np.abs(target_years - freeze_year)))
    out[target_years > freeze_year + 1e-9] = out[k]
    return out


def scenario_id(model, scenario):
    """The project's standard scenario-id munge (matches the sweep's npz ids)."""
    return model.replace("/", "_").replace(" ", "_") + "_" + scenario.replace("-", "_")
