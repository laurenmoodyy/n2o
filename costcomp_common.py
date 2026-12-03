"""
costcomp_common.py -- shared inputs for the N2O abatement-vs-removal cost
comparison (costcomp_part_a.py, costcomp_part_b.py, costcomp_part_c.py,
costcomp_part_d.py).

Everything a cost comparison needs lives here, once:
  * the Harmsen et al. (2019) N2O MACC rebuilt from the SSP2-COMPATIBLE
    sheets (stage 1 correction -- see build_ssp2_macc's docstring),
  * the currency harmonisation (one named deflator, sourced),
  * R, the forcing-matched exchange rate, at any evaluation year, pooled
    over (scenario x config) exactly as figure_7_forcing_matched.compute_R
    does it, but not restricted to the 2100 / plateau windows,
  * Tier B / Tier E loaders that fail loudly with the filename.

Read-only against postrun/ (merged tiers only: tierB/, tierE/{CAT}/,
scenario_index.npz, index.npz -- never _percat/). No os.chdir, no
absolute /Users/... paths: everything is resolved relative to this file.
"""
import os

import numpy as np
import openpyxl
import pandas as pd

import postrun_load as pl_data

PROJECT_DIR = os.environ.get("WAE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
HARMSEN_XLSX = os.path.join(PROJECT_DIR, "macc_work", "mmc1.xlsx")

# ======================================================================
# Units and currency -- every constant sourced
# ======================================================================
# Harmsen et al. 2019 "Information" sheet (mmc1.xlsx): costs in 2010 USD per
# tonne C-equivalent, AR4 GWP100; C:CO2 mass ratio 1:3.6667; N2O GWP100 (AR4) 298.
C_TO_CO2 = 44.0 / 12.0
GWP100_AR4_N2O = 298.0
# IPCC AR6 WGI Ch.7 Table 7.15: N2O GWP100 = 273. Used ONLY to decode
# studies that report $/tCO2e on an AR6 basis (Part C) -- never as a metric.
GWP100_AR6_N2O = 273.0
GWP100_AR5_N2O = 265.0  # IPCC AR5 WGI Ch.8 Table 8.7, for decoding AR5-basis studies

# Deflator: US GDP implicit price deflator, BEA NIPA via FRED series GDPDEF
# (index 2017=100), annual mean of quarterly values, retrieved 2026-11-13:
#   2010 = 89.628, 2017 = 99.995, 2020 = 105.362, 2024 = 125.581.
# Target year 2024 USD: the CDR cost sources in cdr_cost_parameters.py were
# gathered 2026-09 from 2023-2025 publications quoting current-dollar costs,
# so 2024 is the closest common vintage. NOTE Harmsen's own sheet gives a
# 2010->2015 inflator of 1.1165, above GDPDEF's 1.0858 for the same span --
# we use the standard GDP deflator throughout rather than mix the two.
GDPDEF = {2010: 89.628, 2017: 99.995, 2020: 105.362, 2024: 125.581}
TARGET_USD_YEAR = 2024
USD2010_TO_USD2024 = GDPDEF[TARGET_USD_YEAR] / GDPDEF[2010]   # = 1.4011
# Exchange rate for EUR-denominated costs: USD per EUR, 2017 annual mean of
# monthly values, Federal Reserve H.10 via FRED series EXUSEU, retrieved 2026-11-13.
USD_PER_EUR = {2017: 1.1297}

# Tonnes: 1 GtCO2/yr / 1 MtN2O/yr = 1000 tCO2/tN2O (see figure_7_forcing_matched.py).
GT_PER_MT_TO_T_PER_T = 1000.0

# Harmsen SSP2 baseline sheet column for each N2O MAC source sheet.
HARMSEN_N2O_SOURCES = {
    "adip acid":  "N2O from adipic acid production",
    "fertilizer": "N2O from fertilizer use",
    "manure":     "N2O from animal waste",
    "nitr acid":  "N2O from nitric acid production",
    "sewage":     "N2O Domestic sewage",
    "transport":  "N2O from transport",
}
MACC_YEARS = (2050, 2100)

ZERO_ARM = {"nzco2": "zeroN2O_nzco2", "nzghg": "zeroN2O_nzghg", "2026": "zeroN2O_2026"}
NZ_CATEGORIES = ["C1", "C2", "C3", "C4", "C5"]
ALL_2026_CATEGORIES = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]   # C8 excluded as in figure_7


def usd2010_per_tceq_to_usd2024_per_tn2o(cost):
    """Harmsen native $/tC-eq (2010 USD, AR4) -> $/t N2O (2024 USD).
    /3.6667 decodes tC-eq to tCO2e; x298 decodes AR4-CO2e to physical N2O
    (decoding Harmsen's own units, not adopting GWP100 as our metric)."""
    return np.asarray(cost, dtype=float) / C_TO_CO2 * GWP100_AR4_N2O * USD2010_TO_USD2024


# ======================================================================
# MACC -- Harmsen 2019, SSP2-compatible sheets
# ======================================================================
def _sheet_frame(wb, name):
    if name not in wb.sheetnames:
        raise KeyError(f"{HARMSEN_XLSX}: expected sheet {name!r}; have {wb.sheetnames}")
    rows = list(wb[name].iter_rows(values_only=True))
    hdr = next(i for i, r in enumerate(rows) if r and any(c is not None for c in r))
    return pd.DataFrame(rows[hdr + 1:], columns=rows[hdr]).dropna(how="all")


def build_ssp2_macc(year):
    """Global N2O MACC at `year` from Harmsen et al. (2019), Data in Brief
    25:104334, SSP2-compatible sheets ('SSP2 N2O_*').

    Why these sheets: the workbook's Information sheet says the
    baseline-independent sheets are reductions relative to the 2015 global
    average emission factor, while in the SSP2 sheets 'source-specific
    emission reductions in SSP2 are deducted' -- i.e. coverage is a
    fraction of Harmsen's own SSP2 baseline (IMAGE 3.0.1 SSP2-Baseline),
    the right reference for ADDITIONAL abatement. No flooring is needed.

    Aggregation is the standard emissions-weighted MACC stack: for each
    cost level, sum fraction(region, source) x SSP2 baseline(region,
    source) and divide by the six-source total. Coverage is then made
    non-decreasing in cost (np.maximum.accumulate; same step as
    figure_6_substitution._load_macc).

    Returns DataFrame: cost_usd2010_per_tCeq, cost_usd2024_per_tN2O, coverage."""
    if not os.path.exists(HARMSEN_XLSX):
        raise FileNotFoundError(f"{HARMSEN_XLSX} -- the Harmsen et al. 2019 mmc1.xlsx supplement; "
                                f"see macc_work/README.md for where it came from")
    wb = openpyxl.load_workbook(HARMSEN_XLSX, read_only=True, data_only=True)
    base = _sheet_frame(wb, "SSP2 CH4 N2O baseline emissions")
    base = base[base["Year"] == year].set_index("Region")
    if base.empty:
        raise ValueError(f"{HARMSEN_XLSX}: no SSP2 baseline rows for year={year}")

    total_w, abated, costs = 0.0, None, None
    for src, base_col in HARMSEN_N2O_SOURCES.items():
        df = _sheet_frame(wb, f"SSP2 N2O_{src}")
        ycol = "t" if "t" in df.columns else df.columns[0]
        cost_col = next(c for c in df.columns if str(c).startswith("Implementation"))
        df = df[df[ycol] == year].sort_values(cost_col)
        if df.empty:
            raise ValueError(f"{HARMSEN_XLSX}: sheet 'SSP2 N2O_{src}' has no rows for year={year}")
        regions = [c for c in df.columns if c in base.index]
        if len(regions) != 26:
            raise ValueError(f"'SSP2 N2O_{src}': expected 26 IMAGE regions matching the baseline sheet, got {len(regions)}")
        w = base.loc[regions, base_col].astype(float).values
        contrib = df[regions].astype(float).values @ w
        abated = contrib if abated is None else abated + contrib
        total_w += w.sum()
        these = df[cost_col].astype(float).values
        if costs is not None and not np.array_equal(costs, these):
            raise ValueError(f"'SSP2 N2O_{src}': cost levels differ from the other source sheets")
        costs = these
    coverage = np.maximum.accumulate(abated / total_w)
    return pd.DataFrame({"cost_usd2010_per_tCeq": costs,
                         "cost_usd2024_per_tN2O": usd2010_per_tceq_to_usd2024_per_tn2o(costs),
                         "coverage": coverage})


class Macc:
    """Marginal cost <-> coverage on a tabulated MACC.

    Reading convention (standard for a discretely tabulated MACC): coverage
    is linear in cost between adjacent tabulated cost levels. mc(x) is the
    inverse. Never evaluated beyond the ceiling (the coverage reached at the
    top tabulated cost) -- mc() returns NaN there, coverage_at() saturates
    at the ceiling and flags it."""

    def __init__(self, year):
        self.year = year
        self.table = build_ssp2_macc(year)
        self.cost = self.table["cost_usd2024_per_tN2O"].values
        self.x = self.table["coverage"].values
        self.ceiling = float(self.x[-1])
        self.cost_max = float(self.cost[-1])

    def coverage_at(self, cost):
        """Coverage available at marginal cost <= `cost` ($/tN2O, 2024 USD)."""
        return np.interp(np.asarray(cost, float), self.cost, self.x)

    def mc(self, x):
        """Marginal cost ($/tN2O, 2024 USD) of the tonne at coverage x.
        NaN above the ceiling -- not extrapolated."""
        x = np.atleast_1d(np.asarray(x, float))
        out = np.full(x.shape, np.nan)
        # strictly increasing segment ends for the inverse
        xu, iu = np.unique(self.x, return_index=True)
        # for a flat step (same coverage over several cost levels) the marginal
        # tonne at that coverage is bought at the FIRST cost reaching it
        cu = self.cost[iu]
        ok = x <= self.ceiling + 1e-12
        out[ok] = np.interp(x[ok], xu, cu)
        return out


# ======================================================================
# Postrun loaders
# ======================================================================
def load_tier_e(cat, arm):
    path = os.path.join(pl_data.POSTRUN_DIR, "tierE", cat, f"{arm}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} -- expected Tier E removal for category {cat!r}, arm {arm!r}")
    with np.load(path, allow_pickle=False) as d:
        if "empty" in d.files:
            return None
        for key in ("removal", "timepoints", "scenario_ids"):
            if key not in d.files:
                raise KeyError(f"{path}: missing key {key!r} (have {d.files})")
        return {k: d[k] for k in ("removal", "timepoints", "scenario_ids")}


_TIER_B_N2O = None


def tier_b_n2o():
    """(data (n_scen, n_arm, n_tp, 5), timepoints, scenario_index DataFrame, arm_names)."""
    global _TIER_B_N2O
    if _TIER_B_N2O is None:
        data, grid = pl_data.load_tier_b_raw("n2o")
        if grid != "timepoints":
            raise ValueError(f"postrun/tierB/n2o.npz: expected grid 'timepoints', got {grid!r}")
        idx_path = os.path.join(pl_data.POSTRUN_DIR, "index.npz")
        if not os.path.exists(idx_path):
            raise FileNotFoundError(f"{idx_path} -- needed for the Tier B timepoint axis")
        with np.load(idx_path, allow_pickle=False) as d:
            tp = d["timepoints"].astype(float)
        _TIER_B_N2O = (data, tp, pl_data.scenario_index(), pl_data._arm_names())
    return _TIER_B_N2O


def time_index(tp, year):
    """Timepoint nearest `year`. FaIR timepoints are half-years (2100.5), so
    year=2100 resolves to 2099.5 or 2100.5 -- both are the 2100 annual flow;
    we take year + 0.5 explicitly to make the choice deterministic."""
    target = float(year) + 0.5
    i = int(np.argmin(np.abs(tp - target)))
    if abs(tp[i] - target) > 1e-6:
        raise ValueError(f"no timepoint at {target} (nearest {tp[i]})")
    return i


def removal_and_abated(cat, arm, years):
    """For one (category, arm), at each of `years` (one file read):
    removal  (n_scen, n_cfg) GtCO2/yr from Tier E (negative = removal),
    abated   (n_scen,)       MtN2O/yr = n2o[ar6] - n2o[arm] from Tier B
             (config-invariant, so exact), joined BY SCENARIO_ID.
    Returns {year: dict(removal, abated)} plus 'scenario_ids', or None."""
    te = load_tier_e(cat, arm)
    if te is None:
        return None
    data, tp_b, sidx, arm_names = tier_b_n2o()
    if len(te["timepoints"]) != len(tp_b) or not np.allclose(te["timepoints"], tp_b, atol=1e-6):
        raise ValueError(f"tierE/{cat}/{arm}.npz timepoints != postrun/index.npz timepoints")
    cat_idx = sidx[sidx.category == cat].set_index("scenario_id")
    sids = [str(s) for s in te["scenario_ids"]]
    missing = [s for s in sids if s not in cat_idx.index]
    if missing:
        raise KeyError(f"tierE/{cat}/{arm}.npz: {len(missing)} scenario_ids not in scenario_index.npz, e.g. {missing[:3]}")
    g = np.array([int(cat_idx.loc[s, "global_idx"]) for s in sids])
    if len(g) != te["removal"].shape[1]:
        raise AssertionError(f"tierE/{cat}/{arm}.npz: joined {len(g)} scenarios by id, removal carries "
                             f"{te['removal'].shape[1]}")
    a_ar6, a_arm = arm_names.index("ar6"), arm_names.index(arm)
    out = {"scenario_ids": sids, "n_joined": len(g)}
    for year in years:
        ti = time_index(tp_b, year)
        abated = data[g, a_ar6, ti, 2].astype(float) - data[g, a_arm, ti, 2].astype(float)
        out[year] = dict(removal=te["removal"][ti].astype(float), abated=abated)
    return out


def R_samples(cat, anchor, year, min_abated_mt=1e-3):
    """Forcing-matched exchange rate R [tCO2/tN2O] at `year`, one value per
    (scenario, config) -- the same construction as
    figure_7_forcing_matched.compute_R (zeroN2O arm, paired per column,
    sign flipped so R > 0), generalised to any evaluation year.
    Scenarios whose abatement has not started by `year` (|abated| below
    min_abated_mt, e.g. nzco2 anchor before net zero) are dropped and counted.

    Returns (R_flat, R_by_scenario (n_valid, n_cfg), n_dropped)."""
    ra = removal_and_abated(cat, ZERO_ARM[anchor], [year])
    if ra is None:
        return np.array([]), np.empty((0, 0)), 0
    ra = ra[year]
    valid = np.abs(ra["abated"]) > min_abated_mt
    R = -GT_PER_MT_TO_T_PER_T * ra["removal"][valid] / ra["abated"][valid, None]
    R_flat = R[np.isfinite(R)]
    return R_flat, R, int((~valid).sum())


def pooled_R(cats, anchor, year):
    """Pooled over (scenario x config) across `cats` -- the project
    convention. Also returns the median of per-scenario config-medians so
    the difference can be reported, not just asserted."""
    flats, per_scen, n_drop, n_scen = [], [], 0, 0
    for cat in cats:
        flat, by_scen, dropped = R_samples(cat, anchor, year)
        flats.append(flat)
        if by_scen.size:
            per_scen.append(np.nanmedian(by_scen, axis=1))
            n_scen += by_scen.shape[0]
        n_drop += dropped
    allR = np.concatenate(flats) if flats else np.array([])
    if allR.size == 0:
        raise ValueError(f"no valid R samples for anchor={anchor} year={year} cats={cats}")
    pct = {f"p{p}": float(np.percentile(allR, p)) for p in (5, 16, 50, 84, 95)}
    return dict(samples=allR, n_samples=int(allR.size), n_scenarios=n_scen, n_dropped=n_drop,
                median_of_scenario_medians=float(np.median(np.concatenate(per_scen))), **pct)


def pooled_R_by_year(cats, anchor, years, min_abated_mt=1e-3, by_category=False, keep_samples=True):
    """pooled_R for many years, reading each Tier E file once (they are
    ~150 MB each). Returns {year: pooled_R-style dict}. Also verifies the
    unit chain on the real arrays: removal cost per tonne abated, computed
    in dollars and tonnes, must equal R x P for an arbitrary P.
    by_category=True adds out[year]['by_category'][cat] = {p16, p50, p84,
    n_scenarios} (each category pooled over its own scenario x config).
    keep_samples=False drops the pooled sample array (memory, many years)."""
    acc = {y: dict(flats=[], per_scen=[], n_drop=0, n_scen=0, by_cat={}) for y in years}
    for cat in cats:
        ra = removal_and_abated(cat, ZERO_ARM[anchor], years)
        if ra is None:
            continue
        for y in years:
            removal, abated = ra[y]["removal"], ra[y]["abated"]
            valid = np.abs(abated) > min_abated_mt
            R = -GT_PER_MT_TO_T_PER_T * removal[valid] / abated[valid, None]
            if valid.any():
                _check_units(removal[valid], abated[valid], R, where=f"{cat}/{ZERO_ARM[anchor]}/{y}")
                flat = R[np.isfinite(R)]
                acc[y]["flats"].append(flat)
                acc[y]["per_scen"].append(np.nanmedian(R, axis=1))
                if by_category:
                    acc[y]["by_cat"][cat] = dict(n_scenarios=int(valid.sum()),
                                                 **{f"p{p}": float(np.percentile(flat, p)) for p in (16, 50, 84)})
            acc[y]["n_drop"] += int((~valid).sum())
            acc[y]["n_scen"] += int(valid.sum())
    out = {}
    for y, a in acc.items():
        if not a["flats"]:
            out[y] = None
            continue
        allR = np.concatenate(a["flats"])
        out[y] = dict(samples=allR if keep_samples else None, n_samples=int(allR.size), n_scenarios=a["n_scen"],
                      n_dropped=a["n_drop"],
                      median_of_scenario_medians=float(np.median(np.concatenate(a["per_scen"]))),
                      **{f"p{p}": float(np.percentile(allR, p)) for p in (5, 16, 50, 84, 95)})
        if by_category:
            out[y]["by_category"] = a["by_cat"]
    return out


def _check_units(removal_gt, abated_mt, R, where, p_test=123.0):
    """Dimensional check on real arrays: (removal GtCO2/yr -> tCO2/yr) x P $/tCO2
    divided by (abated MtN2O/yr -> tN2O/yr) is $/tN2O, and must equal R x P."""
    dollars_per_yr = -removal_gt * 1e9 * p_test                # tCO2/yr x $/tCO2
    tonnes_n2o_per_yr = abated_mt[:, None] * 1e6                # tN2O/yr
    per_tonne = dollars_per_yr / tonnes_n2o_per_yr              # $/tN2O
    if not np.allclose(per_tonne, R * p_test, rtol=1e-9, equal_nan=True):
        raise AssertionError(f"{where}: unit chain failed -- removal cost per tN2O != R x P_CDR")


def ensure_outdir(path):
    os.makedirs(path, exist_ok=True)
    return path
