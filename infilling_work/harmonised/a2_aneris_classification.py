"""
STEP A2 -- classify, per species, which harmonisation adjustment aneris
applied: constant-ratio, converging, offset, or other/mixed. Cheap
diagnostic (budgeted minutes): compares harmonised vs raw v1.1 on the
decadal grid common to both (2020-2100; harmonised has no 2015-only point
worth comparing since raw v1.1 is at the same value there almost by
definition of the join).
"""
import numpy as np
import pandas as pd

HARM = "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv"
RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
DEC = [str(y) for y in range(2020, 2101, 10)]

RAW_TO_HARM = {
    "Emissions|BC": "BC", "Emissions|OC": "OC", "Emissions|Sulfur": "Sulfur",
    "Emissions|NOx": "NOx", "Emissions|CO": "CO", "Emissions|VOC": "VOC",
    "Emissions|CH4": "CH4", "Emissions|N2O": "N2O", "Emissions|NH3": "NH3",
    "Emissions|CO2": None,  # raw total CO2 has no single harmonised counterpart (split into AFOLU/EIP)
    "Emissions|CO2|AFOLU": "CO2|AFOLU",
    "Emissions|CO2|Energy and Industrial Processes": "CO2|Energy and Industrial Processes",
}

h = pd.read_csv(HARM)
h["sp"] = h.Variable.str.replace("AR6 climate diagnostics|Harmonized|Emissions|", "", regex=False)

want_raw_vars = [v for v in RAW_TO_HARM if v is not None] + ["Emissions|CO2"]
rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(want_raw_vars) & ch.Region.eq("World")
    if m.any():
        rows.append(ch.loc[m])
raw = pd.concat(rows, ignore_index=True)

results = []
detail_rows = []
for raw_var, harm_sp in RAW_TO_HARM.items():
    if harm_sp is None:
        continue
    r = raw[raw.Variable == raw_var][["Model", "Scenario"] + DEC].copy()
    r = r.set_index(["Model", "Scenario"])
    hh = h[h.sp == harm_sp][["Model", "Scenario"] + DEC].copy()
    hh = hh.set_index(["Model", "Scenario"])
    common = r.index.intersection(hh.index)
    r = r.loc[common].astype(float)
    hh = hh.loc[common].astype(float)
    ok = r.notna().all(axis=1) & hh.notna().all(axis=1)
    r, hh = r[ok], hh[ok]
    if len(r) == 0:
        continue

    ratio = hh / r.replace(0, np.nan)
    offset = hh - r

    # classify each scenario
    classes = []
    conv_years = []
    for (mdl, scn) in r.index:
        rr = ratio.loc[(mdl, scn)].to_numpy()
        oo = offset.loc[(mdl, scn)].to_numpy()
        rr_valid = rr[np.isfinite(rr)]
        # constant ratio: ratio varies by <0.5% relative across all decades
        if len(rr_valid) >= 2 and (np.nanmax(rr_valid) - np.nanmin(rr_valid)) < 0.005 * np.nanmean(np.abs(rr_valid)):
            classes.append("constant-ratio")
            conv_years.append(np.nan)
            continue
        # offset: additive difference constant across decades
        if (np.nanmax(oo) - np.nanmin(oo)) < 0.02 * (np.nanmax(np.abs(r.loc[(mdl,scn)])) + 1e-9):
            classes.append("offset")
            conv_years.append(np.nan)
            continue
        # converging: ratio (or offset) trends toward 1 (or 0) -- find first
        # decade where |ratio-1| < 1% and stays under 2% thereafter
        yrs = np.array([int(y) for y in DEC])
        dev = np.abs(rr - 1.0)
        conv_yr = np.nan
        for k in range(len(yrs)):
            if dev[k] < 0.01 and np.all(dev[k:] < 0.02):
                conv_yr = yrs[k]
                break
        if np.isfinite(conv_yr):
            classes.append("converging")
            conv_years.append(conv_yr)
        else:
            classes.append("other/mixed")
            conv_years.append(np.nan)

    cls = pd.Series(classes, index=r.index)
    counts = cls.value_counts()
    frac = (counts / len(cls) * 100).round(1)
    conv_only = pd.Series(conv_years, index=r.index)[cls == "converging"]
    results.append(dict(
        species=harm_sp, n=len(r),
        pct_constant_ratio=frac.get("constant-ratio", 0.0),
        pct_converging=frac.get("converging", 0.0),
        median_convergence_year=conv_only.median() if len(conv_only) else np.nan,
        pct_offset=frac.get("offset", 0.0),
        pct_other_mixed=frac.get("other/mixed", 0.0),
        median_ratio_2030=float(np.nanmedian(ratio["2030"])),
        median_pct_adj_2030=float(100 * (np.nanmedian(ratio["2030"]) - 1)),
    ))
    for (mdl, scn), c in cls.items():
        detail_rows.append(dict(species=harm_sp, Model=mdl, Scenario=scn, klass=c))

res = pd.DataFrame(results)
res.to_csv("infilling_work/harmonised/a2_aneris_classification.csv", index=False)
pd.DataFrame(detail_rows).to_csv("infilling_work/harmonised/a2_aneris_classification_detail.csv", index=False)
pd.set_option("display.width", 180)
print(res.to_string(index=False))

# sanity check against the stated N2O facts: POLES EMF30 constant-ratio x1248
poles = raw[(raw.Model == "POLES EMF30") & (raw.Variable == "Emissions|N2O")]
print(f"\nPOLES EMF30 N2O scenarios in raw db: {len(poles)}")
if len(poles):
    hn = h[h.sp == "N2O"].set_index(["Model", "Scenario"])
    for _, r in poles.head(3).iterrows():
        key = (r.Model, r.Scenario)
        if key in hn.index:
            rr = hn.loc[key, DEC].astype(float) / r[DEC].astype(float).values
            print(f"  {r.Scenario}: ratio by decade = {rr.round(1).tolist()}")
