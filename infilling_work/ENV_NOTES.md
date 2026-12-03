# Infilling work — environment notes

Separate from the main `.venv` (Python 3.14) so the other running session is untouched.

## Virtual environment
- Path: `.venv_infilling/` (project root)
- Interpreter: `/usr/local/bin/python3.12` → Python 3.12.0, arm64
- Run with: `.venv_infilling/bin/python <script>`

## Installed (key versions)
- silicone 1.3.0
- pyam-iamc 3.5.0
- pandas 2.3.3
- numpy 2.4.6
- scipy 1.18.1
- matplotlib 3.10.9

## Infiller database — USE THE OFFICIAL FILE

**`1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv`** (39.2 MB)
  - Obtained by the user from the IIASA AR6 Scenario Explorer (Zenodo DOI 10.5281/zenodo.6390768)
  - MD5 `30fae0530d76cbcb144f134e9ed0051f` — matches the hash in climate-assessment conftest.py exactly
  - 1295 scenarios, World, annual 2015–2100, 23411 rows, 26 "AR6 climate diagnostics|Harmonized|Emissions|*" variables
  - Species coverage (scenarios): CO2 1287, CO2|EIP 1290, CO2|AFOLU 1260, CH4 1272, N2O 1281,
    Sulfur 1271, OC 1072, NOx 1072, CO 1062, VOC 1052, BC 1008  (all needed species present)
  - Internally consistent: CO2 total == CO2|AFOLU + CO2|EIP exactly.
  - **This is the file used for Step 2 onward.** Cite Zenodo DOI 10.5281/zenodo.6390768.

Verified against the repo copy (`ar6_vetted_infillerdatabase.csv`, from iiasa/climate-assessment
test-data): on the 22,889 shared (model,scenario,variable) rows, **every species is bit-identical
(round-off ~1e-13) EXCEPT `Emissions|CO2` (total)**. The repo copy's total-CO2 series was left
inconsistent with its own updated AFOLU+EIP components (climate-assessment PR #90, sector-definition
rework); mean |CO2 - (AFOLU+EIP)| = 563 Mt in the repo copy vs 0 in the official file. Scenario
coverage also differs (1257 shared, 38 official-only, 137 repo-only). Since total CO2 is the silicone
infilling lead variable, the official file is the correct choice.

- `infilling_work/infiller_db/ar6_vetted_infillerdatabase.csv` (41.7 MB) — repo copy from
  iiasa/climate-assessment, kept only to reproduce the equivalence check (identical to the
  official file for every species except total CO2). Superseded; not used by Step 3.

Note: Step 3 ultimately used a **raw-reported** infiller DB built in-script from
`data/AR6_Scenarios_Database_World_v1.1.csv` (1202 vetted scenarios), NOT either harmonised
file — see STEP2_VALIDATION.md. The official harmonised file is kept for provenance / the
methods-section DOI citation and in case the approach is revisited.
