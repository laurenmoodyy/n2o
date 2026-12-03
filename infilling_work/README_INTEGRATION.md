# Infilled AR6 emissions — integration guide

## The file

`infilling_work/infilled_emissions_AR6format.csv`

- Exact column layout of `data/AR6_Scenarios_Database_World_v1.1.csv`
  (Model, Scenario, Region, Variable, Unit, 1995 … 2100).
- 1418 rows = 357 recovered scenarios × the species each was missing.
- Variables: `Emissions|BC`, `Emissions|OC`, `Emissions|NOx`, `Emissions|CO`,
  `Emissions|VOC`, `Emissions|CH4|AFOLU`, `Emissions|N2O|AFOLU`,
  `Emissions|CO2|AFOLU`, `Emissions|CO2|Energy and Industrial Processes`.
  (No `Emissions|Sulfur` / `Emissions|CH4` / `Emissions|N2O` — every excluded
  scenario already reports those.)
- Units match AR6: `Mt BC/yr`, `Mt OC/yr`, `Mt NO2/yr`, `Mt CO/yr`, `Mt VOC/yr`,
  `Mt CH4/yr`, `kt N2O/yr`, `Mt CO2/yr`.
- Annual values 2020–2100 are filled; 1995–2019 are blank (silicone does not
  infill history — the sweep takes pre-2020 from RCMIP/SSP245 and holds the
  2020 value flat backward, exactly as for reported rows).

Verified: after concatenation all 357 excluded scenarios have a complete
filter-species set, and every infilled row survives the pipeline's decadal
`np.interp` recipe with no NaN/inf.

## How to use it (no sweep-script changes required)

Wherever a sweep reads the raw AR6 database:

```python
_raw_main = pd.read_csv("data/AR6_Scenarios_Database_World_v1.1.csv")
_raw_infl = pd.read_csv("infilling_work/infilled_emissions_AR6format.csv")
raw_df = pd.concat([_raw_main, _raw_infl], ignore_index=True)
```

or, for the chunked readers in `N2O_scenario_exploration.py` etc., append
`_raw_infl` rows to the accumulated frame before the completeness-filter
intersection. The completeness filter then keeps the recovered scenarios
automatically — `common_scenarios` grows from 77→97 for C6, 213→311 for C3,
etc. (full table in `step3_recovery_summary.csv`).

`data/AR6_Scenarios_Database_World_v1.1.csv` is **not modified**.

## Method (one line for the methods section)

Missing species were infilled with silicone (Lamboll et al., GMD 2020) using
the `QuantileRollingWindows` cruncher led by total CO2 (CH4/N2O totals for the
AFOLU sub-species), against an infiller database built from the raw reported
`Emissions|*` of the 1202 vetted AR6 scenarios. The AR6 WGIII infiller database
(Zenodo 10.5281/zenodo.6390768) was **not** used directly: its relationships are
defined on AR6-harmonised emissions and carry a systematic +10–30 % near-term
aerosol bias into this pipeline's (differently harmonised) data space —
see `STEP2_VALIDATION.md`. Missing CO2 sub-sectors were derived as
total − reported-other-sector (AR6's own approach), never infilled.

## Caveats (from Step 4)

1. Infilled trajectories are smoother and less dispersed than reported ones
   (QRW returns the CO2-conditional median).
2. `Emissions|N2O|AFOLU` is pulled ~12 % low by 2100 — inflates the inferred
   `n2o_fossil = n2o_total − n2o_afolu` for the 185 scenarios that needed it.
3. Recovering these scenarios is not neutral for the N2O analysis: the excluded
   set is systematically **more ambitious on N2O** (median ambition metric
   60.8 vs 65.6, p < 1e-4), strongest in C3/C5/C6.

## Files

| file | what |
|---|---|
| `infilled_emissions_AR6format.csv` | **the deliverable** |
| `step3_provenance.csv` | per (scenario, variable): method, clip count, value range |
| `step3_recovery_summary.csv` | recovered / excluded count per category |
| `s2_scenario_inventory.csv` | every vetted scenario: passes-filter + per-species reporting flags |
| `STEP2_VALIDATION.md` | why the AR6 DB fails, why the raw DB works |
| `STEP4_SANITY.md` | distribution / physicality / N2O-ambition checks |
| `step4_envelopes.png`, `step4_n2o_ambition.png` | diagnostic figures |
| `ENV_NOTES.md` | venv + infiller-DB provenance |
