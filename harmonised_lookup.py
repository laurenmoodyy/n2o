"""
harmonised_lookup.py -- the ONE shared module N2O_big_cluster_run.py (and
nothing else) uses to read harmonised-space emissions. Not a protected
file; not imported by any of the five protected sweep scripts.

FAIL LOUD, NEVER FALL BACK. Every lookup function here raises on a missing
or unexpected input rather than substituting a default or warning and
continuing -- per the rewrite's explicit instruction. A crash here during
the smoke test is cheap; a silent fallback in a submitted job is not.

Source-of-truth priority per (scenario, species), per MIGRATION_MANIFEST.md
Part 2/§1 of this rewrite:
  1. infilled_emissions_harmonised.csv       -- core + aerosol infilled values
  2. infilled_emissions_fgas_harmonised.csv  -- PFC x3 + SF6 infilled values
  3. infilled_emissions_hfc_harmonised.csv   -- the 7 HFC infilled values
  4. the harmonised infiller database itself -- everything else, INCLUDING
     every species/scenario combination absent from files 1-3 above (a
     missing row in an infilled file means "reported directly," not
     "missing data" -- see the manifest's join-logic trap).

Unit conversions are centralised in `convert_units()` -- the one place this
rewrite converts anything, replacing five independent inline `/1000.0`
sites the manifest flagged as the pattern that produced two of this
migration's three unit bugs.
"""
import numpy as np
import pandas as pd

HARM_DB_PATH = ("infilling_work/infiller_db/"
                "1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv")
INFILLED_CORE_PATH = "infilling_work/harmonised/infilled_emissions_harmonised.csv"
INFILLED_FGAS_PATH = "infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv"
INFILLED_HFC_PATH = "infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv"
SCENARIO_INVENTORY_PATH = "infilling_work/harmonised/a4_scenario_inventory.csv"
ARTIFACT_EXCLUSIONS_PATH = "data/n2o_artifact_exclusions.csv"

# FaIR species name -> (AR6 harmonised "sp" name [Variable with the
# "AR6 climate diagnostics|Harmonized|Emissions|" prefix stripped], reported
# unit, target FaIR unit, conversion factor target=source*factor).
# Only CO2 (Mt->Gt) and N2O (kt->Mt) need a real factor; everything else is
# already in the unit FaIR expects (confirmed against each file's own Unit
# column -- see MIGRATION_MANIFEST.md Part 2 and this module's own
# assert-before-convert check in convert_units()).
SPECIES_MAP = {
    "CO2 FFI":    ("CO2|Energy and Industrial Processes", "Mt CO2/yr", 1.0 / 1000.0),
    "CO2 AFOLU":  ("CO2|AFOLU",                            "Mt CO2/yr", 1.0 / 1000.0),
    "CH4":        ("CH4",                                  "Mt CH4/yr", 1.0),
    "N2O":        ("N2O",                                  "kt N2O/yr", 1.0 / 1000.0),
    "Sulfur":     ("Sulfur",                                "Mt SO2/yr", 1.0),
    "BC":         ("BC",                                    "Mt BC/yr", 1.0),
    "OC":         ("OC",                                    "Mt OC/yr", 1.0),
    "NOx":        ("NOx",                                  "Mt NO2/yr", 1.0),
    "CO":         ("CO",                                    "Mt CO/yr", 1.0),
    "VOC":        ("VOC",                                  "Mt VOC/yr", 1.0),
    # F-gases -- kt <species>/yr in the harmonised file, kt/yr is also
    # FaIR's own native input unit for every one of these species, so the
    # factor is 1.0. Species names deliberately NOT derived from the HFC
    # file's Unit-column string (manifest trap: Variable says "HFC43-10",
    # Unit says "HFC4310", no hyphen) -- both sides of this map are
    # hardcoded from the Variable/FaIR-species names, never parsed out of
    # a unit string.
    # PFC keys are the TRUE FaIR species names ("CF4", not "PFC|CF4" --
    # caught running the smoke test: fill(..., specie="PFC|CF4") raised
    # KeyError, since FaIR's specie axis uses the bare gas name; "PFC|" is
    # only the AR6 Variable-name prefix, used here purely as the join
    # value against the harmonised file's "sp" column, not as a FaIR
    # species name).
    "CF4":        ("PFC|CF4",     "kt CF4/yr",    1.0),
    "C2F6":       ("PFC|C2F6",    "kt C2F6/yr",   1.0),
    "C6F14":      ("PFC|C6F14",   "kt C6F14/yr",  1.0),
    "SF6":        ("SF6",         "kt SF6/yr",    1.0),
    "HFC-125":    ("HFC|HFC125",  "kt HFC125/yr",  1.0),
    "HFC-134a":   ("HFC|HFC134a", "kt HFC134a/yr", 1.0),
    "HFC-143a":   ("HFC|HFC143a", "kt HFC143a/yr", 1.0),
    "HFC-227ea":  ("HFC|HFC227ea","kt HFC227ea/yr",1.0),
    "HFC-23":     ("HFC|HFC23",   "kt HFC23/yr",   1.0),
    "HFC-32":     ("HFC|HFC32",   "kt HFC32/yr",   1.0),
    # Unit-column text for this one is "kt HFC4310/yr" (no hyphen) even
    # though Variable says "HFC43-10" (manifest trap) -- SPECIES_MAP's key
    # and the "sp" join value both use the hyphenated Variable form; only
    # the literal Unit string (checked by convert_units()) uses the
    # no-hyphen form, matched here exactly as it appears in the files.
    "HFC-4310mee":("HFC|HFC43-10","kt HFC4310/yr",1.0),
}
FGAS_SPECIES = ["CF4", "C2F6", "C6F14", "SF6",
               "HFC-125", "HFC-134a", "HFC-143a", "HFC-227ea", "HFC-23", "HFC-32", "HFC-4310mee"]


def convert_units(value, fair_species, reported_unit):
    """The one unit-conversion function this rewrite uses. Asserts the
    caller's claimed `reported_unit` matches what SPECIES_MAP expects for
    `fair_species` BEFORE converting -- catching a unit mismatch here
    rather than silently applying the wrong factor."""
    if fair_species not in SPECIES_MAP:
        raise KeyError(f"convert_units: no entry for FaIR species {fair_species!r}")
    _, expected_unit, factor = SPECIES_MAP[fair_species]
    if reported_unit != expected_unit:
        raise ValueError(
            f"convert_units: {fair_species!r} expected unit {expected_unit!r}, "
            f"got {reported_unit!r} -- refusing to guess a conversion factor.")
    return np.asarray(value, dtype=float) * factor


_harm_db = None
_infilled_core = None
_infilled_fgas = None
_infilled_hfc = None
_year_cols_db = None


def _load_db():
    global _harm_db, _year_cols_db
    if _harm_db is not None:
        return
    df = pd.read_csv(HARM_DB_PATH)
    df["sp"] = df["Variable"].str.replace(
        "AR6 climate diagnostics|Harmonized|Emissions|", "", regex=False)
    _year_cols_db = sorted([c for c in df.columns if c.isdigit()], key=int)
    _harm_db = df


def _load_infilled(which):
    """which in {'core','fgas','hfc'}. Each infilled CSV's Variable column
    still carries the full "AR6 climate diagnostics|Harmonized|Emissions|"
    prefix -- stripped here the same way as the DB, for a consistent join
    key ("sp"). The HFC file's Unit column has the "HFC43-10" -> "HFC4310"
    hyphen-drop trap (manifest Part 2) -- Unit is read straight through
    (never parsed for a species name) and only used by convert_units()'s
    assert, which is keyed off the Variable-derived "sp", not the unit
    string, so that trap cannot silently mis-map a species here."""
    global _infilled_core, _infilled_fgas, _infilled_hfc
    path = {"core": INFILLED_CORE_PATH, "fgas": INFILLED_FGAS_PATH, "hfc": INFILLED_HFC_PATH}[which]
    df = pd.read_csv(path)
    df["sp"] = df["Variable"].str.replace(
        "AR6 climate diagnostics|Harmonized|Emissions|", "", regex=False)
    df = df.set_index(["Model", "Scenario", "sp"])
    if which == "core":
        _infilled_core = df
    elif which == "fgas":
        _infilled_fgas = df
    else:
        _infilled_hfc = df


def _infilled_frame_for(sp):
    """Which infilled CSV (if any) could contain a row for AR6 species
    name `sp`. None for CH4/N2O/Sulfur -- always DB-only, per the manifest's
    explicit note that those three never need infilling in the usable pool."""
    if sp in ("CH4", "N2O", "Sulfur"):
        return None
    if sp.startswith("PFC|") or sp == "SF6":
        _load_infilled("fgas")
        return _infilled_fgas
    if sp.startswith("HFC|"):
        _load_infilled("hfc")
        return _infilled_hfc
    _load_infilled("core")
    return _infilled_core


def get_species_series(model, scenario, fair_species, year_start=2015, year_end=2100):
    """Fail-loud harmonised-space lookup for one (model, scenario,
    fair_species), returned on the harmonised file's own annual year grid
    (year_start..year_end inclusive), in FaIR's native unit for that
    species (converted via convert_units()).

    Priority: infilled file (if this species has one and this scenario has
    a row in it) -> harmonised DB direct value. A missing row in the
    infilled file is NOT an error -- it means the scenario reports the
    species directly (manifest's central join-logic fact). Only a missing
    row in BOTH the infilled file and the DB is an error.

    Returns (years, values) as two 1-D float arrays.
    """
    _load_db()
    sp, expected_unit, _ = SPECIES_MAP[fair_species]

    inf_df = _infilled_frame_for(sp)
    row = None
    unit = None
    if inf_df is not None and (model, scenario, sp) in inf_df.index:
        r = inf_df.loc[(model, scenario, sp)]
        if isinstance(r, pd.DataFrame):
            raise ValueError(f"{fair_species}: duplicate rows for ({model}, {scenario}) "
                             f"in the infilled file -- key should be unique.")
        row = r
        unit = row["Unit"]
        year_cols = [c for c in inf_df.columns if c.isdigit()]
    if row is None:
        sub = _harm_db[(_harm_db.Model == model) & (_harm_db.Scenario == scenario) & (_harm_db.sp == sp)]
        if sub.empty:
            raise ValueError(
                f"get_species_series: no row for ({model!r}, {scenario!r}, {fair_species!r} "
                f"[AR6 sp={sp!r}]) in EITHER the infilled file or the harmonised DB. "
                f"This scenario should not be in the usable pool for this species -- "
                f"refusing to substitute a default.")
        row = sub.iloc[0]
        unit = row["Unit"]
        year_cols = _year_cols_db

    years = np.array([float(y) for y in year_cols if year_start <= float(y) <= year_end])
    cols = [c for c in year_cols if year_start <= float(c) <= year_end]
    vals = row[cols].to_numpy(dtype=float)
    if np.isnan(vals).any():
        raise ValueError(
            f"get_species_series: NaN in ({model!r}, {scenario!r}, {fair_species!r}) "
            f"over {year_start}-{year_end} -- refusing to fill() a NaN-poisoned series.")
    vals = convert_units(vals, fair_species, unit)
    return years, vals


# ------------------------------------------------------------ scenario pool
def load_pool(category):
    """The harmonised-space scenario pool for one AR6 category: has_usable_co2_lead
    AND in the requested Category, MINUS the 18-scenario artifact exclusion list
    (data/n2o_artifact_exclusions.csv) -- imported from select_n2o_percentile_pathways,
    not re-derived, per the manifest's Part 5 finding that this is the canonical
    loader (no threshold re-derivation here).

    Returns a DataFrame with columns Model, Scenario (rows = usable, in-category,
    non-artifact scenarios).
    """
    import select_n2o_percentile_pathways as snp  # canonical artifact-exclusion loader
    inv = pd.read_csv(SCENARIO_INVENTORY_PATH)
    usable = inv[inv.has_usable_co2_lead & (inv.Category == category)][["Model", "Scenario"]].copy()
    excl_keys = snp.load_artifact_exclusions()  # raw (Model, Scenario) set, no `names` arg
    before_n = len(usable)
    usable = usable[~usable.apply(lambda r: (r.Model, r.Scenario) in excl_keys, axis=1)]
    after_n = len(usable)
    print(f"  [harmonised_lookup] category {category}: {before_n} usable -> "
          f"{after_n} after artifact exclusion ({before_n - after_n} removed)")
    return usable.reset_index(drop=True)


# ------------------------------------------------------------ net-zero anchor years
_netzero_ghg = None
_netzero_co2 = None


def _scenario_key(model, scenario):
    """The munged id used as the join key in n2o_netzero_t0.csv /
    n2o_netzero_co2_t0.csv -- matches ar6_interpolation.scenario_id()'s
    convention exactly (NOT the raw (Model, Scenario) pair)."""
    import ar6_interpolation as ari
    return ari.scenario_id(model, scenario)


def load_netzero_anchors():
    global _netzero_ghg, _netzero_co2
    if _netzero_ghg is None:
        _netzero_ghg = pd.read_csv("data/n2o_netzero_t0.csv").set_index("scenario")
        _netzero_co2 = pd.read_csv("data/n2o_netzero_co2_t0.csv").set_index("scenario")
    return _netzero_ghg, _netzero_co2


def get_netzero_ghg_year(model, scenario):
    """Sustained net-zero GHG crossing year, or None if never reached OR if
    this scenario has no row at all in data/n2o_netzero_t0.csv.

    IMPORTANT, FOUND DURING THIS REWRITE (not anticipated in
    MIGRATION_MANIFEST.md): 366 of the 1183 harmonised-pool usable
    scenarios (31%) have NO row in n2o_netzero_t0.csv at all -- a
    coverage gap between that file's population and the harmonised pool,
    distinct from "computed and found not to reach net-zero." Both cases
    return None here (arms 3/4/8-13 are equally undefined either way), but
    they are NOT the same thing and are counted separately by
    `anchor_coverage_report()` below -- silently merging them would hide a
    real data gap behind "didn't mitigate enough," which is not what's
    happening for the missing-row scenarios.

    SENTINEL-AWARE for the "present" case: t0_sustained is 2099.5 (the
    horizon boundary), not NaN, when reached_netzero is False -- checked
    explicitly here, never trusted as a real crossing year (manifest
    t0-lookup trap).
    """
    ghg, _ = load_netzero_anchors()
    key = _scenario_key(model, scenario)
    if key not in ghg.index:
        return None
    row = ghg.loc[key]
    if not bool(row["reached_netzero"]):
        return None
    return float(row["t0_sustained"])


def get_netzero_co2_year(model, scenario):
    """Sustained net-zero CO2 crossing year, or None if never reached OR if
    this scenario has no row at all in data/n2o_netzero_co2_t0.csv. Same
    coverage-gap and sentinel caveats as get_netzero_ghg_year()."""
    _, co2 = load_netzero_anchors()
    key = _scenario_key(model, scenario)
    if key not in co2.index:
        return None
    row = co2.loc[key]
    if not bool(row["reached_netzero_co2"]):
        return None
    return float(row["t0_co2_sustained"])


def anchor_coverage_report(pool):
    """Per-scenario breakdown of why an anchor is unavailable: no row in
    the netzero file at all, vs. present but never reached. `pool` is a
    DataFrame with Model/Scenario columns (e.g. from load_pool())."""
    ghg, co2 = load_netzero_anchors()
    rows = []
    for _, r in pool.iterrows():
        key = _scenario_key(r.Model, r.Scenario)
        ghg_status = ("no_row" if key not in ghg.index
                     else ("reached" if bool(ghg.loc[key, "reached_netzero"]) else "not_reached"))
        co2_status = ("no_row" if key not in co2.index
                     else ("reached" if bool(co2.loc[key, "reached_netzero_co2"]) else "not_reached"))
        rows.append(dict(Model=r.Model, Scenario=r.Scenario, ghg_status=ghg_status, co2_status=co2_status))
    return pd.DataFrame(rows)
