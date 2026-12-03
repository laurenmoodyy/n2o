# C1 Acceptance Checklist

For when `run_n2o_big_cluster.sbatch --array=1` (category C1) lands, before
submitting `--array=2-8`. Work through top to bottom; the last item is the
one that decides whether `--mem=128G` stays uniform for the remaining 7
categories or needs raising first.

Context: PART 1's empirical Fix-3 verification (15-vs-23-arm diff on a
no-anchor C7 scenario) returned exactly 0 for every key -- temperature,
both concentrations, forcing_total, all 61 forcing species, all 5 emissions
channels, full time axis, all 841 configs. That result stands independent
of C1; nothing below re-tests it. C1 is the correctness case (highest
anchor coverage -> all 23 arms actually exercised) and the sizing case
(first real multi-scenario MaxRSS data point).

## 1. MaxRSS and elapsed time

```bash
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS,ReqMem
```

Record MaxRSS and Elapsed. Compare MaxRSS against the sizing decision rule
(item 8) before touching `--array=2-8`.

## 2. Scenario count

- C1 usable pool: 90 scenarios.
- C1 after artifact exclusions: still 90 (C1 loses none -- confirmed during
  Fix 1's harmonised-pool regeneration; unlike C2-C7, C1 has zero rows
  removed by `load_artifact_exclusions()`).
- Check the run log's `harmonised_lookup` line reports `90 usable -> 90
  after artifact exclusion (0 removed)` for C1.

## 3. All 23 arms present; `skipped_arms` empty for both-anchor scenarios

- `raw_output/_channels/` should contain entries for all 23 arms (not just
  15) for this category, since C1 has scenarios reaching both anchors.
- For each of the 49 C1 scenarios that reach both net-zero CO2 and net-zero
  GHG (from the post-Fix-1 `data/n2o_netzero_t0.csv` /
  `data/n2o_netzero_co2_t0.csv` tables), open its per-scenario raw npz
  (`raw_output/_per_scenario/`) and confirm `skipped_arms` is empty (`[]`).
- For the other 41 (GHG not reached), confirm `skipped_arms` lists exactly
  the anchor arms that depend on the anchor(s) not reached for that
  scenario -- not all 8, unless neither anchor is reached (see item 7).

## 4. Forcing channels sum to `forcing_total` -- on the FULL category

- Not a repeat of the single-scenario check already run. For every arm that
  ran in C1, sum `_forcing_channels/*_forcing_<specie>_raw.npz` across all
  61 species (`forcing_all`'s specie axis) and compare against
  `_channels/*_forcing_total_raw.npz`, across every scenario and config in
  the category, not just the smoke-test scenario/config used earlier.
- Tolerance: same as the smoke-test gate already used elsewhere in this
  project (tight -- this is an exact-by-construction identity, not an
  estimate).

## 5. Both summary CSVs written, expected row counts

- `n2opct_harm_calibrated_C1_freeze_*.csv` -- two files (the pair this
  script has produced throughout: e.g. summary stats and paired
  differences). Confirm both exist and are non-empty.
- Row counts: cross-check against the number of (policy, metric, period)
  combinations expected for 23 arms x however many metrics/periods this
  run's STATISTICAL ANALYSIS section computes -- not a fixed number here
  since it depends on which anchor arms had >=1 contributing scenario, but
  it should be internally consistent with the `skipped_arms` counts from
  item 3 (an arm with 0 contributing scenarios should have 0 rows, not
  garbage rows).

## 6. Spot-check emissions provenance (2-3 scenarios)

- Pick 2-3 C1 scenarios spanning different models/vintages if possible.
- For each, compare the `ar6` arm's saved emissions (CO2 FFI, CO2 AFOLU,
  CH4, N2O, Sulfur) against the infilled/harmonised CSVs
  (`harmonised_lookup.get_species_series`) directly, at a few sampled
  years.
- **Include at least one tier-1-direct species** (a species read straight
  from the harmonised DB with no infiller step) -- this is the path most
  likely to fail silently, since it skips the infiller CSV entirely and a
  wrong column/unit slip there wouldn't trip any of the infiller-side
  assertions this script already runs.

## 7. Anchor arms are NaN, not zero or ar6-identical, for non-reaching scenarios

- For the 41 C1 scenarios that don't reach net-zero GHG: confirm their
  `zeroN2O_nzghg`/`grid_nzghg_*` arm values are **NaN** in the consolidated
  output (i.e. these scenarios are absent from that arm's `scenario_ids`
  array in `_channels/`, per the skip-and-omit convention -- not present
  with a fabricated zero or a silently-duplicated `ar6` value).
- Same check for any C1 scenarios not reaching net-zero CO2 (should be
  none, per Fix 1's regenerated table -- C1 co2_reached=87/90 -- so this
  should also be a check that the other 3 behave the same way for the
  `nzco2`-dependent arms).
- This is the check that would catch a regression back toward the old
  ar6-identical-holding-value being mistaken for a real arm result
  downstream.

## 8. Sizing decision rule (stated in advance)

Under `BATCH_SIZE=1`, peak memory should not grow with category size -- one
scenario is resident in FaIR at a time, and consolidation is bounded
post-Fix-2 to one (policy, key) pair at a time. So:

- **If C1's MaxRSS is close to the single-scenario figure (~12 GB):** the
  architecture is confirmed, memory is flat with n, and uniform 128G sizing
  is safe for all remaining categories including C3 (305 scenarios, the
  largest).
- **If C1's MaxRSS is much higher than ~12 GB:** something accumulates
  across scenarios that the n=1 test could not reveal, and C3 at 305
  scenarios would scale roughly 3.4x worse (305/90) by scenario count
  alone. In that case: **stop. Do not submit `--array=2-8`.** Raise
  `--mem` in `run_n2o_big_cluster.sbatch` and size it from the observed
  C1 slope (not a guess) before submitting the remaining 7 categories.

This is the real purpose of running C1 first, ahead of the other 7: not
just correctness, but finding out whether memory scales with n while it
still only costs one array task to find out.
