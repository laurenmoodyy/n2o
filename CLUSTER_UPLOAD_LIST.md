# CLUSTER_UPLOAD_LIST.md

**Changed since this document was first written** (still nothing has
actually been uploaded to the cluster yet, as of this note): three more
Section A files were fixed after the initial audit below —
`N2O_big_cluster_run.py` (the `XDG_CACHE_HOME` pooch-cache fix, and the
arm-count assertion bug — it hardcoded `{15, 23}` as the only valid arm
counts, when a scenario reaching exactly one of the two independent
anchors gets 19), `run_n2o_big_cluster.sbatch` (the matching
`XDG_CACHE_HOME` export), and `n2o_arms.py` (self-test strengthened to
cover the mixed-anchor case, no runtime behavior change). Sections B/C/D
and the rest of Section A are unaffected. If you haven't run the rsync
command below yet, it already picks up current file content — no
separate action needed for these three. If you upload piecemeal, those
three are the ones that changed.

Derived by walking `N2O_big_cluster_run.py`'s actual import graph and
grepping every module it imports (transitively) for file opens — not from
memory of this session. All paths are relative to `WAE_PROJECT_DIR`
(`/scratch/users/lemoody/non_co2` on serc) so they can be copied straight
across. Sizes are local, current, on-disk sizes.

Method: traced `import` statements in `N2O_big_cluster_run.py`,
`harmonised_lookup.py`, `n2o_arms.py`, `select_n2o_percentile_pathways.py`,
and `ar6_interpolation.py`; grepped each for `read_csv(`, `open(`,
`np.load(`, `read_properties(`, and hardcoded `.csv`/`.npz` path literals;
checked which branches are actually reachable (`ENSEMBLE = 'calibrated'` is
hardcoded, so the `'cummins'` branch's file reads are dead code); and
checked module-level code (not just function bodies) for import-time side
effects, since those run even if the function that "owns" a file is never
called.

**One critical finding from that last step, already fixed**: importing
`select_n2o_percentile_pathways.py` used to run `os.chdir()` into a
hardcoded Mac path at module load time — and `N2O_big_cluster_run.py`
imports it at its own top level, before its *own* `WAE_PROJECT_DIR`-based
chdir runs. On the cluster that chdir would have fired first, against a
path that doesn't exist there, crashing at import time with a confusing
`FileNotFoundError` before a single file-existence check or FaIR call ran.
It never showed up locally only because the hardcoded path happens to be
this machine's real path (silent no-op here). Fixed to read
`WAE_PROJECT_DIR` the same way the sweep itself does — see Section A.

---

## A. Scripts and modules to upload

Everything the sweep imports, directly or transitively, that is new or has
changed. (`ar6_interpolation.py` is also a transitive dependency — via
`harmonised_lookup._scenario_key()` — but it predates this rewrite and is
unchanged, so it's in Section C, not here.)

| file | size | why |
|---|---|---|
| `N2O_big_cluster_run.py` | 227,234 B (~222 KB) | the sweep itself. Changed this session: CHECK E's arm-iteration bug fix, the PART-1 `WAE_FORCE_ALL_ARMS` verification flag, the pre-flight input check, the `XDG_CACHE_HOME` hard-override fix, and the arm-count assertion fix (was hardcoded to `{15, 23}`; a scenario reaching exactly one anchor gets 19). |
| `harmonised_lookup.py` | 15,262 B (~14.9 KB) | the one shared module for harmonised-space emissions/anchor lookups. New this rewrite, unchanged since. |
| `n2o_arms.py` | 11,191 B (~10.9 KB) | 23-arm definitions. New this rewrite; self-test strengthened this session to cover the mixed-anchor case (no runtime behavior change — the self-test only runs via `python n2o_arms.py` directly, not during the sweep). |
| `select_n2o_percentile_pathways.py` | 38,648 B (~37.8 KB) | `harmonised_lookup.load_pool()` calls into `load_artifact_exclusions()` here. **Changed this session** — see the chdir fix above; must be re-uploaded even if an older copy is already on the cluster. |
| `run_n2o_big_cluster.sbatch` | 8,191 B (~8.0 KB) | the array-job submission script. Updated this session to `--mem=128G --cpus-per-task=4`, then again to export `XDG_CACHE_HOME` explicitly (see the pooch-cache fix). |

Total: ~286 KB — trivial, a normal `scp` handles this instantly.

## B. Data files to upload

Every path actually opened at runtime, per the trace above.

| file | size | opened by |
|---|---|---|
| `infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv` | 39,175,787 B (~37.4 MB) | `harmonised_lookup.HARM_DB_PATH` — the harmonised infiller database, fallback tier for any (scenario, species) not covered by the three infilled files below |
| `infilling_work/harmonised/infilled_emissions_harmonised.csv` | 2,070,938 B (~2.0 MB) | `harmonised_lookup.INFILLED_CORE_PATH` |
| `infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv` | 5,068,891 B (~4.8 MB) | `harmonised_lookup.INFILLED_FGAS_PATH` |
| `infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv` | 6,900,616 B (~6.6 MB) | `harmonised_lookup.INFILLED_HFC_PATH` — **must be the `task2_execute_v2.py` decomposer-version output (4047 rows), not `item1_execute.py`'s or `task2_execute.py`'s** — all three write the same output path locally; the pre-flight check (Section 2 below) verifies row count before upload matters. |
| `infilling_work/harmonised/a4_scenario_inventory.csv` | 124,204 B (~121 KB) | `harmonised_lookup.SCENARIO_INVENTORY_PATH` — the usable-scenario pool per category |
| `infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv` | 20,972 B (~20.5 KB) | `N2O_big_cluster_run.py`'s `_N2O_PCT_CSV_PATH` — the harmonised percentile-arm source (pct05..pct95 arms) |
| `data/n2o_artifact_exclusions.csv` | 5,138 B (~5.0 KB) | `select_n2o_percentile_pathways.ARTIFACT_EXCLUSIONS_CSV`, read by `load_artifact_exclusions()` |
| `data/n2o_netzero_t0.csv` | 66,348 B (~64.8 KB) | `harmonised_lookup.get_netzero_ghg_year()` — **must be the regenerated harmonised-pool version (1174 scenario rows), not the stale pre-Fix-1 file (836 rows)**. See Fix 1 in the prior report: uploading the stale file silently reinstates the exact net-zero-anchor undercount Fix 1 removed. |
| `data/n2o_netzero_co2_t0.csv` | 67,912 B (~66.3 KB) | `harmonised_lookup.get_netzero_co2_year()` — same regenerated-version requirement |
| `data/calibrated_constrained_parameters_v1.4.0.csv` | 754,928 B (~737 KB) | listed again here since the sweep opens it directly (`pd.read_csv`) — but see Section C: this is shared calibration infrastructure, very likely **already** on the cluster from earlier sweep uploads. Confirm before re-copying 737 KB for nothing. |
| `data/CH4_lifetime_v1.4.0.csv` | 200 B | calibration v1.4.0's CH4-lifetime chemical-sensitivity override (single `historical_best` row) |
| `data/species_configs_properties_calibration1.4.1.csv` | 11,267 B (~11.0 KB) | `CALIBRATED_SPECIES_FILE` — species structure paired with the v1.4.0 parameters (see Section C note — likely already present) |
| `data/volcanic_solar.csv` | 78,552 B (~76.7 KB) | Solar/Volcanic forcing base series, 1750–2300 |

**RCMIP cache (network dependency, not strictly "upload," but the same
fail-fast principle applies)**: `f.fill_from_rcmip()` downloads 3 files
from `rcmip-protocols-au.s3-ap-southeast-2.amazonaws.com` on first use.
`N2O_big_cluster_run.py` already has a pre-staging mechanism for this
(copy files into `pooch_cache/pooch/` under `WAE_PROJECT_DIR`, matching
pooch's own cache-key naming, before pooch ever gets asked) — but that
directory didn't exist anywhere in this project until this session. I
populated it from this machine's already-downloaded pooch cache and
verified the 3 filenames match exactly what `fair==2.2.4`'s
`fill_from_rcmip()` will ask for (by computing pooch's URL-hash naming
directly against the URLs baked into the installed `fair` package):

| file | size |
|---|---|
| `pooch_cache/pooch/4e0139cb5adff04ce6ccd33237419e53-rcmip-emissions-annual-means-v5-1-0.csv` | 48,047,695 B (~45.8 MB) |
| `pooch_cache/pooch/5f5aaae42825c07fae96f2f4f79299d7-rcmip-concentrations-annual-means-v5-1-0.csv` | 21,268,575 B (~20.3 MB) |
| `pooch_cache/pooch/59aa61b4caaf17cd39d350c8aa865c34-rcmip-radiative-forcing-annual-means-v5-1-0.csv` | 5,054,656 B (~4.8 MB) |

If compute nodes on `serc` have no outbound network access, these 3 files
(~71 MB) are the difference between the job working and hanging/failing at
`fill_from_rcmip()`. If they have network access, staging is a nice-to-have
(saves a redundant download per array task) but not required — the
pre-flight check (Section 2) treats a missing one as a warning, not a
fatal error, since this check can't know the compute node's network
situation in advance.

Section B total (excluding the RCMIP cache): ~15.1 MB — a normal `scp`,
seconds to low tens-of-seconds depending on link speed. With the RCMIP
cache: ~86 MB — still quick, but no longer "instant."

## C. Already on the cluster and unchanged — confirm, don't assume

These are shared infrastructure from earlier sweep uploads (`ch4n2o_sweep.py`,
`wholesale_allc6_extension.py`, and the raw-space percentile-pathway work),
not new to this rewrite. `N2O_big_cluster_run.py` reads the two calibration
files directly and `ar6_interpolation.py` transitively (via
`harmonised_lookup._scenario_key()`, and directly by two of the five
protected sweep scripts — `N2O_percentile_exploration.py` and
`N2O_netzero_counterfactual.py` — which is why it should already be there).
Verify with `md5sum` on the cluster against these local values, not by
assuming a prior upload succeeded or is still current:

| file | local size | local md5 |
|---|---|---|
| `data/calibrated_constrained_parameters_v1.4.0.csv` | 754,928 B | `aef4d0d213bfe4e5b82ffbe1606a3a13` |
| `data/species_configs_properties_calibration1.4.1.csv` | 11,267 B | `c6706ece6080838b48940c9a57f28106` |
| `ar6_interpolation.py` | 7,025 B | `90ee00025ed6e5a8fd34c5072d26cf62` |
| the container (`wae_sweep.sif`, referenced in `run_n2o_big_cluster.sbatch` as `/scratch/users/lemoody/non_co2/wae_sweep.sif`) | — | confirm it exists at that exact path and that its `fair` install reports `2.2.4` (`apptainer exec wae_sweep.sif python3 -c "import fair; print(fair.__version__)"`) — the RCMIP `known_hash` values and pooch cache-key filenames in Section B are specific to that version; a different `fair` version could compute different cache filenames and silently miss the staged RCMIP cache, falling through to a live download. |

Suggested verification command (run once, from the cluster):

```bash
cd /scratch/users/lemoody/non_co2
md5sum data/calibrated_constrained_parameters_v1.4.0.csv data/species_configs_properties_calibration1.4.1.csv ar6_interpolation.py
ls -la wae_sweep.sif
apptainer exec wae_sweep.sif python3 -c "import fair; print(fair.__version__)"
```

## D. Looks necessary but isn't

Checked against the actual import/call chain rather than assumed — nothing
here is opened by anything `N2O_big_cluster_run.py` actually calls.

- **`data/AR6_Scenarios_Database_World_v1.1.csv`** (343,154,043 B, ~327 MB
  — by far the largest file in the project). The obvious candidate, and
  confirmed unnecessary: `select_n2o_percentile_pathways.py` defines
  `RAW_AR6 = os.path.join(FOLDERNAME, "data", "AR6_Scenarios_Database_World_v1.1.csv")`
  as a module-level path constant, but it's only ever *used* inside that
  module's own `load_pool()` and ranking functions — which
  `harmonised_lookup.load_pool()` never calls (it only calls
  `load_artifact_exclusions()`, which reads
  `data/n2o_artifact_exclusions.csv`, nothing else). Not opened anywhere
  in the reachable chain. Don't upload it — it would be the single biggest
  item by far (~4x everything else in this document combined) for zero
  runtime benefit.
- **`infilling_work/infiller_db/ar6_vetted_infillerdatabase.csv`**
  (41,735,759 B, ~39.8 MB). Sits right next to the actual required file
  (`1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv`,
  Section B) in the same directory, similar name, similar size — an easy
  mis-grab. `harmonised_lookup.HARM_DB_PATH` points at the long
  zenodo-hash-prefixed filename specifically; this shorter-named sibling is
  never referenced anywhere in the codebase's import chain.
- **`data/4xCO2_cummins_ebm3.csv`** (16,570 B). Read by
  `N2O_big_cluster_run.py` — but only inside the `if ENSEMBLE == 'cummins':`
  branch, and `ENSEMBLE = 'calibrated'` is hardcoded at module level. That
  branch never executes for this sweep. Harmless either way at 16 KB, but
  not required.
- **`data/n2o_percentile_pathways.csv`** (20,972 B) and
  **`data/n2o_pathways_fair.csv`** (5,731 B). Both are
  `select_n2o_percentile_pathways.py`'s own *output*/reference paths
  (`OUT_CSV`, `REF_CSV`), produced by and for the older raw-space
  percentile-pathway pipeline. The harmonised rewrite reads a
  same-shaped but distinctly-named file instead
  (`infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv`,
  Section B) — easy to confuse by name, not the same file, not opened by
  this rewrite's chain.
- **The HFC-file build intermediates** in `infilling_work/harmonised/`
  (`item1_hfc_aggregate_led.py`, `item1_hfc_aggregate_led_long.csv`,
  `item1_hfc_aggregate_led_summary.csv`, `item1_hfc.log`,
  `a5_hfc_not_infilled_cost.csv`, `task2_bydiff_gate_hfc23.csv`,
  `task2_bydiff_gate_hfc4310.csv`, `task2b_ssp245_hfc.csv`,
  `item1_execute.py`, `task2_execute.py`, `task2_execute_v2.py`). These
  produced `infilled_emissions_hfc_harmonised.csv` (Section B) but aren't
  read at sweep runtime — only the finished CSV is. Someone grabbing "the
  HFC stuff" by directory-browsing would reasonably scoop these up; none
  of them need to go.

---

## scp / rsync command (Sections A + B, one shot)

```bash
rsync -avR --progress \
  N2O_big_cluster_run.py \
  harmonised_lookup.py \
  n2o_arms.py \
  select_n2o_percentile_pathways.py \
  run_n2o_big_cluster.sbatch \
  infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv \
  infilling_work/harmonised/infilled_emissions_harmonised.csv \
  infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv \
  infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv \
  infilling_work/harmonised/a4_scenario_inventory.csv \
  infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv \
  data/n2o_artifact_exclusions.csv \
  data/n2o_netzero_t0.csv \
  data/n2o_netzero_co2_t0.csv \
  data/calibrated_constrained_parameters_v1.4.0.csv \
  data/CH4_lifetime_v1.4.0.csv \
  data/species_configs_properties_calibration1.4.1.csv \
  data/volcanic_solar.csv \
  pooch_cache/pooch/4e0139cb5adff04ce6ccd33237419e53-rcmip-emissions-annual-means-v5-1-0.csv \
  pooch_cache/pooch/5f5aaae42825c07fae96f2f4f79299d7-rcmip-concentrations-annual-means-v5-1-0.csv \
  pooch_cache/pooch/59aa61b4caaf17cd39d350c8aa865c34-rcmip-radiative-forcing-annual-means-v5-1-0.csv \
  <cluster_host>:/scratch/users/lemoody/non_co2/
```

`-R` (relative) preserves each file's path under `WAE_PROJECT_DIR` exactly
as listed above, so nothing needs manual directory creation on the far end
beyond what `rsync` does itself. Run from `/Users/laurenmoody/PycharmProjects/PythonProject`
(this project's root). Total payload ~86 MB (~15 MB without the RCMIP
cache, if network access on compute nodes makes that unnecessary — see
Section B).

The two calibration files from Section C are deliberately **not** in this
command — confirm they're already present (verification command above)
before deciding whether to add them.
