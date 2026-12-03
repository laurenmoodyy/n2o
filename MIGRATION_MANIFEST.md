# Migration Manifest

Input to the rewrite of `N2O_percentile_exploration.py` (the protected sweep
script the cluster actually runs) to consume harmonised-space emissions
instead of raw-space AR6 data. Read-only inspection of the five protected
files; nothing in them was changed to produce this document.

Protected files (do not modify; md5 confirmed unchanged at the end of every
session in this migration):
`N2O_percentile_exploration.py`, `N2O_scenario_exploration.py`,
`wholesale_allc6_extension.py`, `ch4n2o_sweep.py`, `N2O_netzero_counterfactual.py`.

## Sections

1. Every file created or modified in this migration
2. Schemas of every data file the sweep will need to read
3. What `N2O_percentile_exploration.py` currently does, and where it must change
4. Regeneration order, from AR6 source files
5. Duplicated logic

---

## PART 1 — every file created or modified in this migration

Type key: **PS** = production script (called by something else / meant to be re-run),
**OS** = one-off/exploratory script (ran once for a check, not meant to be re-run as-is),
**DO** = data output (CSV/NPY), **MT** = methods text, **FIG** = figure script.

### `infilling_work/` (raw-space infilling, Block A/B of this migration — precedes the harmonised switch)

| Path | Type | What it is | Writes | Reads |
|---|---|---|---|---|
| `infilling_work/s2_identify.py` | PS | Completeness filter: which vetted AR6 scenarios pass/fail the required-species filter. Filter list updated 2026-09-15 to drop `CH4\|AFOLU`/`N2O\|AFOLU` (AFOLU decision). | `infilling_work/s2_scenario_inventory.csv`, `s2_results_long.csv`, `s2_results_test_c.csv`, `s2_summary.csv`, `s2_validation_sample.csv` | `data/AR6_Scenarios_Database_World_v1.1.csv`, `data/AR6-metadata-vetted.csv` |
| `infilling_work/step3_infill.py` | PS | Infills the species s2_identify.py flagged missing, raw AR6 space. `SPEC` dict updated 2026-09-15 to drop CH4/N2O AFOLU infilling (see s2_identify.py). | `infilling_work/infilled_emissions_AR6format.csv`, `step3_provenance.csv`, `step3_recovery_summary.csv` | `s2_scenario_inventory.csv`, raw AR6 database, silicone infiller DB |
| `infilling_work/step4_sanity.py` | OS, **dead/superseded** | Pre-harmonised-migration validation: infilled-vs-retained comparison, plus an **independently reimplemented** N2O ambition metric (`n2o_metric()`, line ~172) — see Part 5. | `infilling_work/step4_n2o_ambition.csv`, `step4_envelope_flags.csv` | `infilled_emissions_AR6format.csv`, raw AR6 database |
| `infilling_work/step4_figures.py` | FIG, dead/superseded | Plots step4_sanity.py's output. | `step4_n2o_ambition.png` (+ others) | `step4_n2o_ambition.csv` |
| `infilling_work/infilled_emissions_AR6format.csv` | DO, **raw-space, not harmonised — do not wire into the harmonised rewrite** | Final raw-space infilled output, 1048 rows post-AFOLU-decision. | — | step3_infill.py |
| `infilling_work/infilled_emissions_AR6format_BEFORE_item5.csv` | DO, dead (backup) | Pre-AFOLU-decision backup of the above. | — | — |
| `infilling_work/s2_scenario_inventory_BEFORE_item5.csv`, `step3_provenance_BEFORE_item5.csv` | DO, dead (backups) | Pre-AFOLU-decision backups. | — | — |
| `infilling_work/item6_scenario_count_diagnostic.csv` | DO | Scenario-count diagnostic table, raw-space (Block B item 6). | — | s2_scenario_inventory.csv |

**This entire `infilling_work/` top-level group is the raw-space pipeline.**
It answers "which scenarios need infilling and what does raw-space infilling
look like" but its OUTPUT (`infilled_emissions_AR6format.csv`) is **not**
what the harmonised-path rewrite should read. The harmonised infiller
database (`infilling_work/infiller_db/...`) and `infilling_work/harmonised/*`
below are the current, live artifacts.

### `infilling_work/harmonised/` (the harmonised-space migration itself)

Grouped by pipeline stage. `A1`-`A8`/`Item1`-`Item3`/`Task1`-`Task2`/`Check1`
are this session's internal step names; file prefixes match.

| Path | Type | What it is | Writes | Reads |
|---|---|---|---|---|
| `a1_join_continuity.py` | PS | Verifies the RCMIP-history / harmonised-file 2015 join is a clean splice, per species. `PER_SPECIES_SCALE = {"N2O": 1000.0}` fix applied here (was missing, now present). No NOx correction (deliberately, see `nox_correction_note.md`). | `a1_join_continuity.csv`, `a1_scenario_survival.csv` | harmonised infiller DB, `data/AR6-metadata-vetted.csv`, `fill_from_rcmip()` |
| `a1_join_continuity_BEFORE_noxfix.csv` | DO, dead (backup) | Snapshot before the (since-reverted) NOx correction was tested. | — | — |
| `a2_aneris_classification.py` | PS | Classifies each species' aneris harmonisation method (offset/ratio/etc.) per scenario. | `a2_aneris_classification.csv`, `a2_aneris_classification_detail.csv` | harmonised infiller DB, raw AR6 v1.1 |
| `a3_artifact_reconciliation.py` | PS | Canonical derivation of the 18 POLES EMF30 N2O-unit-error artifact scenarios (`N2O max < 100kt over 2030-2100`), and which 9 of them are present in the harmonised file. **This is the source of `data/n2o_artifact_exclusions.csv`.** | `data/n2o_artifact_exclusions.csv`, `a3_artifact_reconciliation.csv`, `a3_shape_preservation.csv` | raw AR6 v1.1, harmonised infiller DB |
| `a4_infill_harmonised.py` | PS | Harmonised-space QRW infilling for core+aerosol species (`CORE = ["Emissions|CH4","Emissions|N2O"]` + aerosols). Defines `has_usable_co2_lead` — **the pool gate ("the pin")**, unchanged by every later step. | `infilled_emissions_harmonised.csv`, `a4_scenario_inventory.csv`, `a4_provenance.csv`, `a4_per_category_summary.csv` | harmonised infiller DB |
| `a4_crossval.py` | PS | 10-fold CV for A4's species. | `a4_crossval_long.csv`, `a4_crossval_summary.csv` | harmonised infiller DB |
| `a5_fgas_infill.py` | OS | F-gas validation only (HFC 10-fold — rejected; PFC full-LOO — accepted; SF6 10-fold — accepted). Does not execute production infilling. | `a5_crossval_long.csv`, `a5_crossval_summary.csv` | harmonised infiller DB, `a4_scenario_inventory.csv` |
| `a5_fgas_execute.py` | PS | Executes PFC(x3) + SF6 infilling (QRW, CO2-led) — **current production method for these 4 species**. | `infilled_emissions_fgas_harmonised.csv`, `a5_provenance.csv`, `a5_hfc_not_infilled_cost.csv` | harmonised infiller DB, `a4_scenario_inventory.csv` |
| `a6_percentile_arms.py` | PS | Re-derives the N2O percentile arms in harmonised space (same band-averaging as `select_n2o_percentile_pathways.py`, harmonised N2O as input). | `a6_n2o_percentile_pathways_harmonised.csv` | harmonised infiller DB, `select_n2o_percentile_pathways.py` (imported) |
| `a8_concentration_and_temperature.py` | OS | The one repeatable historical-period FaIR diagnostic: 8-category raw-vs-harmonised concentration/temperature comparison. No NOx correction (reverted). | `a8_temperature_comparison.csv` | harmonised infiller DB, raw AR6 v1.1, `data/calibrated_constrained_parameters_v1.4.0.csv`, `data/species_configs_properties_calibration1.4.1.csv` |
| `item1_hfc_aggregate_led.py` | OS | HFC aggregate-led (vs CO2-led) infilling validation, full LOO. | `item1_hfc_aggregate_led_long.csv`, `item1_hfc_aggregate_led_summary.csv`, `item1_side_by_side.csv` | harmonised infiller DB |
| `item1_execute.py` | PS, **dead/superseded** | First production execution of HFC infilling (6 of 7 species, HFC-agg lead only, no HFC23). Output overwritten by `task2_execute.py` then `task2_execute_v2.py`. **Do not run — it would regress `infilled_emissions_hfc_harmonised.csv` to an inferior, superseded method.** | (superseded) `infilled_emissions_hfc_harmonised.csv`, `item1_provenance.csv` | harmonised infiller DB |
| `item1b_kigali_check.py` | OS | SSP2-4.5 vs. Kigali-consistent (SSP1-2.6/1-1.9) HFC forcing comparison. Informational only — no production output. | `item1b_kigali_forcing_diff.csv` | `fill_from_rcmip()`, `data/species_configs_properties_calibration1.4.1.csv` |
| `item2_ch4_attribution.py` | OS | CH4 emissions-vs-precursor-lifetime attribution (raw/harm/hybrid), the historical-period FaIR run behind the CH4 caveat. No NOx correction (reverted). | `item2_ch4_attribution.csv` | raw AR6 v1.1, harmonised infiller DB, calibration files |
| `item2_ch4_attribution_BEFORE_noxfix.csv` | DO, dead (backup) | Snapshot before the (since-reverted) NOx correction. | — | — |
| `item3_ngfs2_ambition.py` | OS | Where the 19 harmonised-file-absent scenarios sit in the raw-space N2O ambition distribution. Imports `select_n2o_percentile_pathways` for the metric — not reimplemented. | `item3_ngfs2_ambition_percentiles.csv` | raw AR6 v1.1, harmonised infiller DB, `select_n2o_percentile_pathways.py` |
| `nox_correction.py` | **RETAINED, NOT PRODUCTION** — see its own header | The GFED-sector NOx correction formula and `apply_nox_correction()`. Not called by anything. Formula preserved for the record; do not wire back in (see `methods_text/nox_correction_note.md` for why). | — (module only) | RCMIP emissions csv (pooch cache) |
| `check1_calibration_reproduction.py` | OS | Reproduces fair-calibrate's own 4 constraint targets under 4 configurations (det/stoch x asis/noxfix). | `check1_*_temperature.npy`, `check1_*_co2.npy`, `check1_*_ohc.npy` (12 files, 4 configs x 3 arrays) | `data/calibrated_constrained_parameters_v1.4.0.csv`, `fill_from_rcmip()` |
| `check1_after_noxfix.py` | OS, historical record | Originally the "with correction" pass; correction call now removed (functionally duplicates `check1_calibration_reproduction.py`'s det_asis pass). Kept for its saved `*_noxfix_*.npy` record. | `check1_det_asis_noxfix_*.npy` | same as above |
| `task1_consistent_validation.py` | OS | Re-validates PFC and HFC-aggregate-led under 10-fold (was full-LOO), for one consistent validation table across all infilled species. | `task1_new_10fold_long.csv`, `task1_consistent_10fold_table.csv` | harmonised infiller DB |
| `task2_execute.py` | PS, **dead/superseded** | First uniform 3-tier HFC execution (QRW for tier 2, all 7 species incl. HFC23). Superseded by `task2_execute_v2.py` (decomposer for tier 2). **Do not run.** | (superseded) `infilled_emissions_hfc_harmonised.csv`, `task2_provenance.csv`, `task2_tier_counts.csv` | harmonised infiller DB |
| `task2_execute_v2.py` | PS | **Current production HFC execution.** Tier 2 = `DecomposeCollectionTimeDepRatio` (split the `Emissions\|HFC` total), tier 3 = QRW led by CO2. All 7 species, uniform. | `infilled_emissions_hfc_harmonised.csv` **(current)**, `task2_provenance_v2.csv`, `task2_conservation_v2_full551.csv` | harmonised infiller DB, `a4_scenario_inventory.csv` |
| `task2_decompose_10fold.log` + `task2_decompose_*` csvs | DO | Decomposer validation numbers (10-fold), used to justify the tier-2 method switch. | — | harmonised infiller DB |
| `task2_bydiff_gate_hfc23.csv`, `task2_bydiff_gate_hfc4310.csv` | DO | The by-difference validation-gate test (rejected — see `hfc_tier_methods.md`). | — | harmonised infiller DB |
| `task2_residual_pct.csv` | DO | The "unmodelled remainder" (7-of-11-HFC-species) quantification. | — | harmonised infiller DB |
| `task2b_ssp245_hfc.csv`, `task2b_headtohead.csv` | DO | CO2-led vs SSP2-4.5-copy head-to-head for HFC tier-3 population. | — | `fill_from_rcmip()`, `a5_crossval_long.csv` |
| `task4_scenario_count_table.csv` | DO | The final scenario-count-by-category table (Task 4). | — | `a4_scenario_inventory.csv`, `data/n2o_artifact_exclusions.csv` |
| `tier2_conservation_check.csv` | DO, dead (superseded by `tier2_conservation_check_gwpfixed.csv`) | First (buggy, non-GWP-weighted) tier-2 conservation check. | — | — |
| `tier2_conservation_check_gwpfixed.csv` | DO | Corrected (GWP-weighted) plain-QRW conservation check — historical record of why the decomposer was adopted. | — | — |
| `IGCC_GMST_1850-2022.csv` | DO (copied reference data) | Copy of fair-calibrate's own observed-GMST target series, used by `check1_*` scripts. | — | (copied from `~/Downloads/fair-calibrate-1.4.1/data/forcing/`) |
| `a1_run_*.log`, `a4_crossval.log`, `a5_fgas.log`, `item1_hfc.log`, `task1.log`, `task2_execute*.log`, `check1_*.log`, `item2_run_*.log` | DO (run logs) | stdout captures of the above scripts. Not consumed by anything; useful only as a human record. | — | — |

### `data/*.csv` created or modified this migration

| Path | Type | What it is | Writes | Reads |
|---|---|---|---|---|
| `data/n2o_artifact_exclusions.csv` | DO, **canonical exclusion list** | 18 POLES EMF30 artifact scenarios, Model/Scenario/reason. | `a3_artifact_reconciliation.py` | consumed by `select_n2o_percentile_pathways.load_artifact_exclusions()`, `detect_netzero_ghg.py`, `figure_n2o_percentile_bands.py`, `n2o_percentile_figure.py` |
| `data/n2o_netzero_t0.csv` | DO | Per-scenario GHG net-zero crossing years (836 scenarios). Regenerated atomically this migration; byte-identical (same md5) to the pre-migration backup. | `detect_netzero_ghg.py` | consumed by `netzero_co2_anchor.py`, `select_n2o_percentile_pathways.py` |
| `data/n2o_netzero_t0_BEFORE_migration.csv` | DO, dead (backup, confirmed identical) | Pre-migration snapshot. | — | — |
| `data/n2o_netzero_co2_t0.csv` | DO | Per-scenario CO2-specific net-zero crossing years. | `netzero_co2_anchor.py` | consumed downstream by `netzero_co2_anchor.py`'s own later steps |

### `methods_text/`

| Path | Type | What it is |
|---|---|---|
| `methods_text/ch4_precursor_caveat.md` | MT | CH4-under-harmonisation caveat. Current version (3rd revision): quantified split between NOx-convention-mismatch (measured, not applied) and unexplained remainder. |
| `methods_text/hfc23_note.md` | MT | Why HFC23 is the awkward HFC species (HCFC-22 byproduct, plant-driven not mitigation-driven). |
| `methods_text/hfc_tier_methods.md` | MT | The 3-tier HFC hierarchy, silicone class per tier, the by-difference gate test and its rejection, the 7-of-11-species disclosure. |
| `methods_text/nox_correction_note.md` | MT | The NOx finding as a permanent record: formula, gap size, what it explained, why it's not applied. |

### Named files from the prompt, individually

| Path | Status |
|---|---|
| `netzero_co2_anchor.py` | Not modified this migration; read for this manifest. Imports `detect_netzero_ghg` (`import detect_netzero_ghg as dnz`) — reuses `dnz.crossings()`/`dnz.load_ar6_emissions()`, does not re-derive. |
| `detect_netzero_ghg.py` | Modified in Block B (this migration's predecessor session) to use `select_n2o_percentile_pathways.load_artifact_exclusions()` and an atomic write (tempfile + `os.replace`) for `data/n2o_netzero_t0.csv`. Canonical home of `crossings()`. |
| `select_n2o_percentile_pathways.py` | Modified in Block B: added `ARTIFACT_EXCLUSIONS_CSV` and `load_artifact_exclusions()`. Canonical home of the N2O ambition metric (`integral_metric`, `build_n2o`) and the percentile-band derivation that produces `data/n2o_percentile_pathways.csv`. |
| `step3_infill.py` | `infilling_work/step3_infill.py` — see the `infilling_work/` table above. |
| `s2_identify.py` | `infilling_work/s2_identify.py` — see the `infilling_work/` table above. |
| Figure scripts | `n2o_percentile_figure.py`, `figure_n2o_percentile_bands.py`, `n2o_figures.py` — see Part 1 note below; none modified this migration, all read-only consumers of sweep output. |
| Validation tables | `task1_consistent_10fold_table.csv` (one method, all species), `task2_bydiff_gate_*.csv`, `item1_side_by_side.csv` — see `infilling_work/harmonised/` table. |
| The NOx correction | `infilling_work/harmonised/nox_correction.py` — written, tested, reverted from production, retained as a non-production record. See Part 3.5. |

**Figure scripts, precisely which sweep each reads:**
- `n2o_figures.py` reads `N2O_scenario_exploration.py`'s output (5-arm sweep, `OUTPUT_PREFIX="n2o_"`).
- `n2o_percentile_figure.py` and `figure_n2o_percentile_bands.py` read `N2O_percentile_exploration.py`'s output (10-arm percentile sweep, `OUTPUT_PREFIX="n2opct_{ENSEMBLE}_{CATEGORY}..."`).
None of the three run FaIR or modify any sweep script.

### Does any earlier version of the infilled HFC output still exist on disk?

**No.** `item1_execute.py`, `task2_execute.py`, and `task2_execute_v2.py` all
write to the same path,
`infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv`, and each
successive run overwrote the last. Only the current file (from
`task2_execute_v2.py`, decomposer-based, 4047 rows, confirmed via its
`Variable` list and cross-checked against `task2_provenance_v2.csv`'s
method counts: 2717 `decompose_timedepratio` + 1330 `qrw` = 4047) is on
disk. **The risk is not a stray old CSV — it is `item1_execute.py` or
`task2_execute.py` being run again by mistake**, which would silently
regress the file to an inferior, already-rejected method. Both are marked
dead above for exactly this reason.

---

## PART 2 — schemas of every data file the sweep will need to read

### `infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv` (HFC infilled values)

- Columns, in order: `Model, Scenario, Region, Variable, Unit, 2015, 2016, ..., 2100` (86 year columns, annual)
- Units, per row (stated in the `Unit` column, one unit per species): `kt HFC125/yr`, `kt HFC134a/yr`, `kt HFC143a/yr`, `kt HFC227ea/yr`, `kt HFC23/yr`, `kt HFC32/yr`, `kt HFC4310/yr` — **note the variable-name/unit mismatch: the `Variable` column says `HFC43-10` but the `Unit` column says `HFC4310` (no hyphen) — a real, easy-to-miss string-matching trap if the rewrite joins on unit-derived species names.**
- Key columns: `(Model, Scenario, Variable)` — unique, confirmed (0 duplicate rows on this key).
- 4047 rows, 741 unique `(Model, Scenario)` pairs, 7 unique `Variable` values (one per HFC species).
- Time coverage: annual, 2015-2100 inclusive (86 columns). **Already annual — see Part 3.3.**
- Missing values: none (`isna().sum().sum() == 0` — every cell is populated; this file only contains rows this migration actually filled or the scenario's own tier-1 direct values are NOT in this file at all — see below).
- **This file contains ONLY tier-2 and tier-3 values (infilled), not tier-1 (directly-reported) values.** A scenario that reports an HFC species directly does not appear in this file for that species at all — the rewrite must fall back to the harmonised infiller database's own reported value for any `(Model, Scenario, Variable)` combination not present here. This is the single most important join-logic fact in this schema.
- 3-row sample:
```
Model                    Scenario                    Region  Variable                                                          Unit           2015        2020        2100
REMIND-MAgPIE 2.1-4.2    EN_INDCi2030_600_COV_NDCp   World   AR6 climate diagnostics|Harmonized|Emissions|HFC|HFC125            kt HFC125/yr    79.32      121.88       21.42
REMIND-MAgPIE 2.1-4.2    EN_INDCi2030_600_COV_NDCp   World   AR6 climate diagnostics|Harmonized|Emissions|HFC|HFC134a           kt HFC134a/yr  203.30      277.78       43.55
```

### `infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv` (PFC x3 + SF6)

- Columns: same shape as above — `Model, Scenario, Region, Variable, Unit, 2015...2100`.
- Units: `kt CF4/yr`, `kt C2F6/yr`, `kt C6F14/yr`, `kt SF6/yr`.
- Key: `(Model, Scenario, Variable)`, unique.
- 2948 rows, 974 unique `(Model, Scenario)`, 4 unique `Variable`.
- Same tier-1-excluded convention as the HFC file above — this only has infilled (not directly-reported) values.
- Time coverage: annual, 2015-2100.
- No missing values.
- 3-row sample:
```
Model         Scenario   Region   Variable                                                Unit         2015       2020       2100
AIM/CGE 2.0   SSP1-26    World    AR6 climate diagnostics|Harmonized|Emissions|PFC|CF4     kt CF4/yr    10.87       9.95       2.86
AIM/CGE 2.0   SSP1-26    World    AR6 climate diagnostics|Harmonized|Emissions|PFC|C2F6    kt C2F6/yr    1.57       1.73       0.22
```

### `infilling_work/harmonised/infilled_emissions_harmonised.csv` (core + aerosol species, non-F-gas)

- Columns: same shape — `Model, Scenario, Region, Variable, Unit, 2015...2100`.
- Units: `Mt OC/yr`, `Mt NO2/yr` (NOx reported as NO2-equivalent mass, note — not the raw-NOx convention `nox_correction.py` discusses, which is a FaIR-internal species-config detail, not an AR6-reporting-unit one), `Mt CO/yr`, `Mt VOC/yr`, `Mt NH3/yr`, `Mt BC/yr`, `Mt CO2/yr`.
- Key: `(Model, Scenario, Variable)`, unique.
- 1242 rows, 258 unique `(Model, Scenario)`, 7 unique `Variable`: OC, NOx, CO, VOC, NH3, BC, `CO2|AFOLU`. **CH4, N2O, and Sulfur never appear** — every scenario in the usable pool already reports them directly, so they were never infilled and this file has no rows for them (do not read this file expecting CH4/N2O — read the harmonised infiller DB directly for those, they need no infilling).
- No missing values.

### `data/n2o_artifact_exclusions.csv`

- Columns, in order: `Model, Scenario, reason`.
- No numeric columns (no unit issue here).
- Key: `(Model, Scenario)`, unique. 18 rows, all `POLES EMF30`.
- `reason` is a fixed descriptive string (identical text on every row): `"POLES EMF30 N2O unit-error artifact (raw N2O max<100kt over 2030-2100, ~1000-1250x too low); excluded regardless of harmonisation status since the harmonised-space level is plausible but the underlying data error (and hence the ranking) is unchanged"`.
- No missing values.
- 3-row sample:
```
Model         Scenario           reason
POLES EMF30   EMF30_BCOC-EndU    POLES EMF30 N2O unit-error artifact ...
POLES EMF30   EMF30_Baseline     POLES EMF30 N2O unit-error artifact ...
POLES EMF30   EMF30_CH4-Only     POLES EMF30 N2O unit-error artifact ...
```
- **Note for the rewrite**: this is the harmonised-space-aware version of the artifact list. Only 9 of these 18 are present in the harmonised file at all (the other 9 aren't in the harmonised database, so they're excluded by absence, not by this list) — see `a3_artifact_reconciliation.csv` for the 9-vs-9 split. The 18-row list is correct to apply universally regardless of that split (a scenario absent from the harmonised file doesn't need excluding again).

### `data/n2o_netzero_t0.csv`

- Columns, in order: `scenario, category, t0_sustained, t0_first, netzero_co2_year, reached_netzero`.
- Units: `t0_sustained`, `t0_first`, `netzero_co2_year` are all **years, float, half-year timepoint convention** (e.g. `2064.5`) — not calendar-year integers.
- `reached_netzero` is boolean.
- Key: `scenario` (the munged id, e.g. `AIM_CGE_2.2_EN_NPi2020_300f` — matches `ar6_interpolation.scenario_id()`'s convention, NOT the raw `(Model, Scenario)` pair — the rewrite must apply the same munge to join this file against anything else). Uniqueness on `scenario` not re-verified here but expected unique by construction (one row per scenario per the script that writes it).
- 836 rows.
- Time coverage: not a timeseries file — one row per scenario, each holding scalar crossing-year values.
- Missing values: `NaN` for `t0_first` when no even-transient crossing was found (607 of 609 `reached_netzero=False` rows); `NaN` for `netzero_co2_year` when CO2 itself never reaches net-zero (412 of 836 rows). **`t0_sustained` uses a SENTINEL, not NaN, when never reached: exactly `2099.5` (the horizon boundary) for all 609 `reached_netzero=False` rows** — a real trap if the rewrite treats `t0_sustained` as "the crossing year" without checking `reached_netzero` first.
- 3-row sample:
```
scenario                       category  t0_sustained  t0_first  netzero_co2_year  reached_netzero
AIM_CGE_2.2_EN_NPi2020_300f    C1        2064.5        2064.5    2054.5            True
AIM_CGE_2.2_EN_NPi2020_600     C1        2099.5        NaN       2055.5            False
AIM_Hub-Global_2.0_1.5C        C1        2064.5        2064.5    2053.5            True
```

### `data/n2o_netzero_co2_t0.csv`

- Columns, in order: `scenario, category, t0_co2_sustained, t0_co2_first, t0_ghg, reached_netzero_co2`.
- Same year/float convention as above (half-year timepoints).
- Key: `scenario`, same munged-id convention as `n2o_netzero_t0.csv`.
- 836 rows.
- Missing values: 791 total NaN cells across the file (not decomposed further here — check `t0_co2_first`/`t0_co2_sustained` individually before use, same sentinel-vs-NaN risk as the file above is likely to apply).
- 3-row sample:
```
scenario                       category  t0_co2_sustained  t0_co2_first  t0_ghg  reached_netzero_co2
AIM_CGE_2.2_EN_NPi2020_300f    C1        2054.5            2054.5        2064.5  True
AIM_CGE_2.2_EN_NPi2020_600     C1        2055.5            2055.5        2099.5  True
AIM_Hub-Global_2.0_1.5C        C1        2053.5            2053.5        2064.5  True
```

---

## PART 3 — what `N2O_percentile_exploration.py` currently does, and where it must change

(Read-only. Line numbers as of the current on-disk file, 3576 lines total.)

### 3.1 Where emissions are assembled — the main replacement site

**Function: `process_c6_batch(batch_start_idx, batch_end_idx, time_end=2300)`, line 1689.**

Sequence inside it:
1. `f.fill_from_rcmip()` (line 1788) — RCMIP ssp245 background, 1750 onward.
2. `baseline_emissions = f.emissions.loc[dict(scenario='ssp245')].copy()` (line 1794) captured.
3. For each of the 10 policy scenarios per C6 name, `f.emissions.loc[dict(scenario=_scen)] = baseline_emissions` (line 2065) — **every species starts as the RCMIP/ssp245 default, full stop.**
4. `df_to_timeseries()` (line 1485, module-level, not shown above) pulls each AR6 species' timeseries from the **module-level raw-AR6 DataFrames** (`ar6_co2_total`, `ar6_ch4_total`, `ar6_n2o_total`, `ar6_sulfur`, `ar6_bc`, `ar6_oc`, `ar6_nox`, `ar6_co`, `ar6_voc`, `ar6_co2_afolu`, `ar6_ch4_afolu`, `ar6_n2o_afolu`, `ar6_co2_eip` — all built at module load time, lines 1161-1173).
5. Unit conversions applied inline: CO2 Mt→Gt (`/1000.0`, line 1961), N2O kt→Mt (`/1000.0`, line 2022).
6. Two-channel CO2 partition (`co2_non_afolu_ts = co2_total_ts - co2_afolu_ts`, line 2012) and CH4/N2O fossil-minus-AFOLU differencing (lines 2044-2045).
7. Gap-fill (2020.5-2025.5) via `harmonize_to_rcmip()` (line 1555), lines 2078-2108.
8. Per-policy `fill()` calls (POLICY 1 through 10, further down the function, not reproduced here) write each species into each policy scenario from `policy_start=2026.5` onward.

**This is the main replacement site.** The rewrite's job is: replace steps 4-6 (module-level `ar6_*` DataFrame construction + the raw-space unit conversions) with reads from the harmonised infiller database + `infilled_emissions_*_harmonised.csv` (falling back to the harmonised DB's own reported value where the infilled files have no row — see Part 2), and re-derive the gap-fill/harmonize-to-rcmip step for whatever the harmonised file's actual pre-2026.5 behaviour should be (the harmonised file already agrees with RCMIP at 2015 by construction, so this step may become a no-op or need rethinking entirely, not just a data-source swap — not resolved here, flagged for the rewrite to decide).

### 3.2 F-gases — confirmed, never carried; where SSP2-4.5 enters

**Confirmed by direct search: zero occurrences of `specie='HFC...'`, `specie='PFC...'`, or `specie='SF6'` anywhere in this file.** No individual F-gas species is ever explicitly filled.

**Where SSP2-4.5 enters and never leaves**: line 2065 (`for _scen in _all_scens: f.emissions.loc[dict(scenario=_scen)] = baseline_emissions`) broadcasts RCMIP/ssp245's full species set — including all 40 halogenated gases (`_HALOGENATED_GASES`, line 932, covers PFC/SF6/HFC and more) — into every policy scenario. **Nothing overwrites them afterward, for any policy, for the entire 1750-2300 run.** This is the exact site the rewrite must add fill calls for PFC(x3), SF6, and the 7 HFCs, reading from `infilled_emissions_fgas_harmonised.csv` / `infilled_emissions_hfc_harmonised.csv` (falling back to direct harmonised-DB values, per Part 2) — inserted after step 3 above and before/alongside the existing per-species fill loop.

`_HALOGENATED_GASES` (line 932) already lists all 40 by their FaIR species names (`"HFC-125"`, `"PFC"` isn't a FaIR name — the individual ones are `"CF4"`, `"C2F6"`, `"C6F14"`, etc., `"SF6"`) and is used only to set `forcing_scale` (`fscale_minorGHG`) per species, line ~172 area (calibrated-path config filling) — it plays no role in emissions filling and does not need to change for this purpose, only the emissions-fill step does.

### 3.3 `ar6_interpolation.py` — would the sweep interpolate already-annual data? **Yes, and it would silently discard real data. Flagging prominently, as asked.**

The sweep's `_interpolate_like_pipeline()` (line 1127) delegates to
`ari.interpolate_variable(raw_df, variable_name, target_years=np.arange(1995.5, 2099.5+0.5, 1.0), min_anchor_year=2020.0)`
(`ar6_interpolation.py`, function `interpolate_variable`, line 109; per-row anchor logic in `interpolate_row`, line 79).

Two distinct problems if this machinery is left in place, unmodified, and pointed at the harmonised file (which reports a real value for every single year 2015-2100, not just every 5th/10th year):

1. **`min_anchor_year=2020.0` would silently discard the harmonised file's real 2015-2019 data.** `interpolate_row` only accepts a year column as an anchor if `y >= min_anchor_year`. The harmonised file has genuine, real, already-validated annual values for 2015-2019 (this migration's whole A1/A8/item2 work depends on those specific years). With `min_anchor_year` left at 2020.0, those five real years would be thrown away and `np.interp`'s flat-backward-extrapolation behavior would hold the 2020 value flat back to 1995.5 instead — **silently recreating, on real harmonised data, the exact class of bug this migration exists to fix.** This constant must be changed (to something ≤2015, or the function bypassed entirely for harmonised input) before this module touches harmonised data.
2. **Even with that fixed, `np.interp` between adjacent already-annual anchors introduces a timing-convention mismatch, not data loss.** With annual anchors at every integer year and `target_years` at half-year points, `np.interp` linearly averages each pair of adjacent integer-year values onto the half-year grid — treating a year-column's value as sitting AT the literal integer year. **This project's own harmonised-migration scripts (`a8_concentration_and_temperature.py`, `item2_ch4_attribution.py`) use a different convention**: they treat a year-column's value as sitting at `year + 0.5` (`yrs = np.array([float(y) + 0.5 for y in h_year_cols])`, e.g. `item2_ch4_attribution.py` line ~102) before interpolating onto FaIR's half-year timepoints. Feeding harmonised data through `ar6_interpolation.py` unmodified would apply the FIRST convention, silently disagreeing with the SECOND convention this migration has used everywhere else for the same file. This is a smaller effect than point 1 (no data is discarded, values just shift by up to half a year via linear blending) but is a real, second, separate inconsistency to resolve — not just re-use the module as-is.

**Bottom line for the rewrite**: `ar6_interpolation.py` is not simply "no longer needed" — the *raw-AR6* interpolation problem it solves genuinely disappears (the harmonised file needs no interpolation for its own 2015-2100 span, since it's already annual and already on the target grid's underlying year-spacing). But if the rewrite keeps calling `_interpolate_like_pipeline`/`ari.interpolate_variable` on harmonised input out of habit (same call sites, different DataFrame), it actively corrupts the result. The correct fix is to bypass this interpolation path entirely for the harmonised species and align to the year+0.5 convention already used elsewhere in this migration, not to patch `min_anchor_year` and call it done.

### 3.4 Artifact exclusions — not applied at all, currently

**Confirmed: zero references to `N2O_FLOOR`, `n2o_artifact_exclusions`, or `load_artifact_exclusions` anywhere in this file.** It does not import `select_n2o_percentile_pathways` (confirmed — see the file's full import list, lines 422-463; no such import exists). **The 18 POLES EMF30 artifact scenarios are not excluded by this sweep script at all, by any mechanism** — it processes whatever is in its category-filtered scenario list (`_category_scenarios`) with no artifact check. This is not "re-derives by threshold" — it's simply absent. The rewrite needs to add an explicit exclusion step, most naturally by importing `select_n2o_percentile_pathways.load_artifact_exclusions()` (the canonical function, added in Block B of this migration) rather than inlining a new check.

### 3.5 Where the NOx correction would be inserted — and confirmed: not currently called

**Confirmed: zero references to `nox_correction` or `apply_nox_correction` anywhere in this file** (grep, whole file). This is expected — `nox_correction.py` didn't exist while this file was protected, and per the revert decision (`methods_text/nox_correction_note.md`) it should **stay** uncalled: this project's decision is to leave NOx uncorrected everywhere, including here. If that decision is ever reversed, the insertion point would be immediately after `f.fill_from_rcmip()` (line 1788), before `baseline_emissions` is captured (line 1794) — the same pattern used in `a1_join_continuity.py`/`a8_concentration_and_temperature.py`/`item2_ch4_attribution.py` while the correction was live. Not recommended to act on this without a fresh decision; noted for completeness only.

### 3.6 Every constant the rewrite touches, by name and current value

| Constant | Line | Current value | Note |
|---|---|---|---|
| `ENSEMBLE` | 565 | `'calibrated'` | Branches config source (`df_calibrated` vs `df_climate`) and species-properties file. Already set to the value the harmonised rewrite needs; no change expected. |
| `CALIBRATED_SPECIES_FILE` | 927 | `"data/species_configs_properties_calibration1.4.1.csv"` | This is the file this migration calls `SPECIES_PROPERTIES_PATH` elsewhere — same file, different constant name in this script. No change needed (already the harmonised-migration's file). |
| `NEGATIVE_CO2_POST2100` | 703 | `'clip_all'` | Governs post-2100 negative-CO2 handling; independent of the emissions-source swap, but the two-channel CO2 partition it interacts with (§3.1 step 6) will need re-deriving for whichever CO2 variables the harmonised file actually reports (`Emissions\|CO2\|AFOLU` and `Emissions\|CO2\|Energy and Industrial Processes` — same names as raw AR6, confirmed via `a4`/`a8` work this migration, so this is likely a low-risk swap, but verify the harmonised file's Other/Waste coverage story is the same as documented in the raw-space two-channel fix, lines 1966-2011 — not verified here). |
| `ALL_POLICIES` | 594 | `['ar6', 'zero_N2O', '2026_frozen'] + PCT_POLICIES` (10 total: `PCT_POLICIES` has 7 entries, `N2O_PERCENTILES = [5,10,25,50,75,90,95]`) | The `assert len(ALL_POLICIES) == 10` at line 2057 (inside `process_c6_batch`) will still hold as long as this list isn't changed — the emissions-source swap does not change policy count, only what each policy's *other* species are filled from. |
| `OUTPUT_PREFIX` | 790 | `f"n2opct_{ENSEMBLE}_{_cat_suffix}{_negco2_suffix}"` | Should almost certainly change (e.g. add a `harm_` component) so a harmonised-space run's output files don't collide with or get mistaken for a raw-space run's — not changing this is the single easiest way to silently overwrite or conflate two different pipelines' output under one filename. |
| `gap_start`, `gap_end` | 1871-1872 (local to `process_c6_batch`) | `2020.5`, `2025.5` | The entire rationale for this gap-fill window (§3.1 step 7, `harmonize_to_rcmip()`) is that raw AR6 has no real signal before 2020.5. The harmonised file has real signal from 2015.5. **This gap-fill step's whole premise may not apply to harmonised input at all** — needs a decision, not just a constant tweak. |
| `SCENARIO_CATEGORY` | referenced throughout, defined near top of CONFIGURATION section (not line-pinned here — appears in the `_cat_suffix`/`_category_scenarios` construction) | (run-specific, e.g. `'C1'`/`'C3'`/`'C6'`/`'all'`) | Unaffected by the emissions-source swap; governs which scenarios are processed, not what data feeds them. |

### 3.7 What it saves

Per §"outputs", already detailed in Part 1: per-scenario `.npz` files under
`raw_output/_per_scenario/{OUTPUT_PREFIX}scenario_{c6_name}.npz` (line 2896),
per-policy aggregated `.npz` under `raw_output/{OUTPUT_PREFIX}{policy}_raw.npz`
(line 3102), plus two summary CSVs:
`{OUTPUT_PREFIX}summary_stats.csv` (line 3505) and
`{OUTPUT_PREFIX}temperature_trajectory.csv` (line 3529). None of these
currently carry a forcing-channel breakdown per species — any new
forcing-channel additions (e.g. attributing warming to the F-gas fill
specifically) would need new fields added to the per-scenario `.npz`
`_save_kwargs` dict (line ~2990) and/or the two summary CSVs, not a new
file, to stay inside the existing load pattern the figure scripts expect.

---

## PART 4 — regeneration order

Numbered from AR6 source files. Steps 1-9 are the harmonised-space migration
proper; steps 10+ are what the sweep rewrite adds on top.

1. **`a1_join_continuity.py`** — inputs: harmonised infiller DB, `data/AR6-metadata-vetted.csv`. Outputs: `a1_join_continuity.csv`, `a1_scenario_survival.csv`. Verifies the join; produces no artifact consumed downstream (diagnostic only).
2. **`a2_aneris_classification.py`** — inputs: harmonised infiller DB, raw AR6 v1.1. Outputs: `a2_aneris_classification.csv` (+ detail). Diagnostic only, not consumed downstream.
3. **`a3_artifact_reconciliation.py`** — inputs: raw AR6 v1.1, harmonised infiller DB. Outputs: **`data/n2o_artifact_exclusions.csv`** (consumed by step 4b below and by the wider N2O pipeline), `a3_artifact_reconciliation.csv`.
4. **`a4_infill_harmonised.py`** — inputs: harmonised infiller DB. Outputs: `infilled_emissions_harmonised.csv`, **`a4_scenario_inventory.csv`** (defines the pool gate `has_usable_co2_lead`, consumed by every later infilling step).
   - 4a. **`a4_crossval.py`** — inputs: harmonised infiller DB. Outputs: `a4_crossval_long.csv`/`_summary.csv`. Diagnostic only.
5. **`a5_fgas_infill.py`** (validation, diagnostic only) then **`a5_fgas_execute.py`** — inputs: harmonised infiller DB, `a4_scenario_inventory.csv`. Outputs: `infilled_emissions_fgas_harmonised.csv`.
6. **`item1_hfc_aggregate_led.py`** (validation) → **`task1_consistent_validation.py`** (re-validation, 10-fold) → **`task2_execute_v2.py`** — inputs: harmonised infiller DB, `a4_scenario_inventory.csv`. Outputs: **`infilled_emissions_hfc_harmonised.csv`** (current version). (`item1_execute.py` and `task2_execute.py` are dead intermediate steps in this history — do not re-run them; going straight from validation to `task2_execute_v2.py` reproduces the current file.)
7. **`item1b_kigali_check.py`** — inputs: `fill_from_rcmip()`, species-properties file. Output: informational only, not consumed downstream.
8. **`a6_percentile_arms.py`** — inputs: harmonised infiller DB, `select_n2o_percentile_pathways.py` (imported). Output: `a6_n2o_percentile_pathways_harmonised.csv`. Not yet wired into `data/n2o_percentile_pathways.csv` (the file `N2O_percentile_exploration.py` actually reads) — **this is a gap**: the sweep still reads the raw-space percentile file unless/until this harmonised version replaces it.
9. **`a8_concentration_and_temperature.py`** and **`item2_ch4_attribution.py`** — inputs: raw AR6 v1.1, harmonised infiller DB, `data/calibrated_constrained_parameters_v1.4.0.csv`, `data/species_configs_properties_calibration1.4.1.csv`. Outputs: diagnostic CSVs only, not consumed downstream. Order-independent relative to steps 1-8 (both only read the DB, not any of the other steps' outputs) but conventionally run last as a check on everything above.
   - Separately: **`check1_calibration_reproduction.py`** — inputs: `data/calibrated_constrained_parameters_v1.4.0.csv`. Output: diagnostic `.npy` arrays, standalone, no dependency on steps 1-9.
10. **The sweep rewrite** (`N2O_percentile_exploration.py`, once modified) — inputs: `infilled_emissions_harmonised.csv`, `infilled_emissions_fgas_harmonised.csv`, `infilled_emissions_hfc_harmonised.csv` (all three, steps 4/5/6 above), the harmonised infiller DB directly (for tier-1/directly-reported species-year values, per Part 2's join-logic note), `data/n2o_artifact_exclusions.csv` (step 3), and — pending resolution of the §4.8 gap — either `data/n2o_percentile_pathways.csv` (current, raw-space) or `a6_n2o_percentile_pathways_harmonised.csv` (step 8, not yet wired in) for the percentile arms.

**Nothing above is orphaned**: every file consumed by a later step is produced by an earlier one, except the one explicitly flagged gap in step 8/10 (the harmonised percentile-arm file exists but isn't yet the one the sweep would read).

---

## PART 5 — duplicated logic

| Operation | Canonical implementation | Duplicate(s) found | Verdict |
|---|---|---|---|
| Artifact exclusion (POLES EMF30 list) | `data/n2o_artifact_exclusions.csv`, derived by `a3_artifact_reconciliation.py`, served via `select_n2o_percentile_pathways.load_artifact_exclusions()` | None found. `detect_netzero_ghg.py`, `figure_n2o_percentile_bands.py`, `n2o_percentile_figure.py` all call the canonical loader. **`N2O_percentile_exploration.py` doesn't duplicate it — it simply doesn't apply it at all** (Part 3.4) — an absence, not a duplication. | Clean. Rewrite should import the canonical loader, not write a new check. |
| N2O ambition metric (integral of N2O(t)/N2O(2026.5)) | `select_n2o_percentile_pathways.py::integral_metric()`/`build_n2o()` | **`infilling_work/step4_sanity.py::n2o_metric()`** (line ~172) independently reimplements the same integral-ratio formula via a direct `np.trapezoid` call, not imported from the canonical module. | **Real duplication**, but low-risk: `step4_sanity.py` is a dead, pre-harmonised-migration one-off (Part 1). Not wired into anything live. If ever revived, replace with an import rather than fix in place. |
| Net-zero crossing detection | `detect_netzero_ghg.py::crossings()` | None found as a re-implementation. `netzero_co2_anchor.py` explicitly imports and reuses it (`import detect_netzero_ghg as dnz`, its own comment: "reused, not re-derived"). | Clean. |
| Unit conversions (N2O kt/Mt, CO2 Mt/Gt) | Applied inline, per-script, at point of use — no single shared function exists anywhere in this project for these conversions. | Not "duplicated" in the sense of divergent copies, but genuinely **repeated** (by design, each script converts its own AR6-sourced values) in: `N2O_percentile_exploration.py` (lines 1961-1963, 2022-2023), `a1_join_continuity.py` (`PER_SPECIES_SCALE`), `a8_concentration_and_temperature.py`, `item2_ch4_attribution.py`, `infilling_work/step4_sanity.py`. This is exactly the pattern that produced **two of this migration's three unit bugs** (N2O kt/Mt missing in `a1`; HFC radiative-efficiency ppt/ppb in `item1b_kigali_check.py`) — see below. | No canonical function exists to point the rewrite at. Worth creating one (e.g. a tiny `unit_convert(value, from_unit, to_unit)` helper) rather than adding a fourth independent `/1000.0` site, but not done here — flagged as a recommendation, not an existing duplicate to resolve. |
| GWP weighting (HFC-134a-equivalent conversion factors) | No canonical source in this project's own code — the authoritative source used throughout this migration is the external `openscm_units` package (`AR5GWP100` context), queried fresh each time. | One persisted, hardcoded copy: `task2_execute_v2.py` lines ~197-201 (`weights_ar5` dict, used only in that script's own post-execution conservation check). Several other ad-hoc checks during this migration used the same hardcoded values but were run as throwaway interpreter sessions, never saved to a `.py` file. | Not duplicated on disk (only one saved copy), but it's a magic-number dict, not derived from `openscm_units` at runtime. If a rewrite needs GWP weighting again, prefer calling `openscm_units` directly (as done live throughout this migration's investigation) over copying `task2_execute_v2.py`'s dict a second time. |

**The three unit bugs this migration has produced, for context on why the "unit conversions" row above is flagged even though nothing is technically duplicated wrong right now:**
1. N2O kt vs Mt in `a1_join_continuity.py`'s comparison loop (found and fixed this migration).
2. HFC radiative efficiency ppt vs ppb in `item1b_kigali_check.py` (found and fixed this migration).
3. (Referenced by the user as already known — the third is presumably from earlier in this project's history, not re-identified here.)

All three came from a unit conversion being applied inconsistently across near-identical code paths, not from a single shared function being wrong once. This is the strongest argument in this manifest for centralizing unit conversions before the rewrite touches more of them, even though Part 5 finds no second copy of any specific conversion currently disagreeing with a first.

---

## Answers to the specific questions in this request

- **Would the sweep interpolate already-annual harmonised data?** Yes, if `_interpolate_like_pipeline()`/`ar6_interpolation.interpolate_variable()` is pointed at harmonised input without changes. Worse than wasteful: with `min_anchor_year=2020.0` left as-is, it would **silently discard the harmonised file's real 2015-2019 data** and hold 2020 flat backward instead — a real corruption, not just redundant computation. A second, independent issue (integer-year vs. year+0.5 anchor convention) would also introduce a timing mismatch against how this migration's other scripts treat the same file. See Part 3.3.
- **Does the sweep call the NOx correction?** No. Confirmed by grep — zero references to `nox_correction` or `apply_nox_correction` anywhere in `N2O_percentile_exploration.py`. Consistent with the revert decision already on record.
- **Duplicated logic found**: one real instance — the N2O ambition metric is independently reimplemented in the dead `infilling_work/step4_sanity.py`, alongside its canonical home in `select_n2o_percentile_pathways.py`. Everything else checked (artifact exclusion, net-zero detection) is clean (single implementation, properly imported elsewhere). Unit conversions and GWP weighting are repeated-but-not-yet-divergent, flagged as a recommendation.
- **Dead/superseded files that could be wired in by mistake**: `infilling_work/harmonised/item1_execute.py` and `task2_execute.py` (both would regress `infilled_emissions_hfc_harmonised.csv` to a superseded method if re-run); `infilling_work/infilled_emissions_AR6format.csv` and everything under the raw-space `infilling_work/` top level (not harmonised — wrong pipeline entirely for this rewrite); `infilling_work/step4_sanity.py`/`step4_figures.py` (pre-migration, and the source of the duplicated ambition-metric logic above); the `_BEFORE_*` backup CSVs throughout (all confirmed dead, kept only as snapshots).
- **Harder to change than the request assumed**: the gap-fill/`harmonize_to_rcmip()` step (§3.1 step 7, §3.6 `gap_start`/`gap_end`) is not a data-source swap — its entire premise (raw AR6 has no real pre-2020.5 signal) doesn't hold for the harmonised file, which has real signal from 2015.5. This needs a design decision (skip the gap-fill entirely for harmonised species? redefine what it bridges?), not a constant edit. Similarly, `a6_percentile_arms.py` already produced a harmonised-space percentile file, but it is **not yet wired into** `data/n2o_percentile_pathways.csv` (the file the sweep actually reads) — that connection has to be made as part of the rewrite, it doesn't already exist.
