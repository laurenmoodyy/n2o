# Step 4 — sanity check of the infilled scenarios

357 recovered scenarios (all excluded scenarios, C1–C8), 1418 infilled series
(1377 silicone QRW + 41 CO2 sub-sector by difference).

## (1) Emissions distributions — CLEAN

| check | result |
|---|---|
| infilled decade value outside **[min,max] of ALL retained** (same species) | **0 of 1418** |
| year-on-year discontinuity larger than anything in the retained set | **0** |
| negative / non-physical values (pre-clip) | **0** — nothing was clipped |
| infilled value outside its **own category's** retained envelope | 15 series (N2O\|AFOLU ×5, CO2\|EIP ×7, CO2\|AFOLU ×3) — all still inside the all-category envelope; all are high-baseline C6/C7/C8 scenarios or the difference-derived CO2 sub-sectors (real reported arithmetic, not silicone) |

Infilled medians track the retained medians closely at every horizon (see
`step4_envelopes.png`):

| species | 2030 infilled / retained | 2100 infilled / retained |
|---|---|---|
| BC | 5.72 / 5.75 | 1.76 / 1.95 |
| OC | 26.4 / 26.3 | 10.8 / 11.6 |
| NOx | 102.9 / 101.3 | 43.5 / 44.0 |
| CO | 736 / 733 | 309 / 320 |
| VOC | 141 / 138 | 73.6 / 73.3 |
| CH4\|AFOLU | 152 / 152 | 106 / 109 |
| N2O\|AFOLU | 8067 / 7822 | 5944 / 6819 |

Expected artefacts, not errors:
- **Infilled spread is narrower** than the retained spread (QRW returns the
  CO2-conditional median, so infilled scenarios carry less scatter than real ones).
- **N2O\|AFOLU is pulled ~12% low by 2100** (5944 vs 6819 kt). Partly the ambition
  signal below, partly QRW regression-to-median. Matters because the sweep uses
  `n2o_fossil = n2o_total − n2o_afolu`, so a low AFOLU inflates the inferred fossil
  share for these 185 scenarios. Flag for the methods log.
- CH4\|AFOLU infilled band runs slightly wide/high mid-century; median fine.

## (2) N2O ambition metric — the excluded set IS systematically different

Metric (`select_n2o_percentile_pathways.py`): ∫ N2O(t)/N2O(2026.5) dt over 2026.5–2100.5,
corrected AR6 interpolation, N2O_FLOOR = 1.0 Mt. **Lower = more mitigation ambition.**
Uses *raw reported* N2O for both groups (N2O was always reported) — unaffected by any
infilling error.

| | n | median | mean | p10 | p90 |
|---|---|---|---|---|---|
| retained | 836 | 65.6 | 67.0 | 55.6 | 82.3 |
| recovered | 357 | **60.8** | 63.6 | 49.5 | 82.4 |

Mann–Whitney U: **p < 0.0001**. By 2100 the recovered scenarios' N2O has fallen to
72.3 % of its 2026.5 level vs 77.8 % for retained (p = 0.0003).

Category breakdown (median metric, retained → recovered):

| C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 |
|---|---|---|---|---|---|---|---|
| 62.6→59.0 | 57.9→57.3 | **62.8→55.7** | 60.5→59.8 | **64.1→60.2** | **70.2→56.5** | 82.3→83.6 | 84.4→74.4* |

(*C8 recovered n = 5; C6 recovered n = 20 — treat with care.)

**Answer to the open methods-log question:** the scenarios the completeness filter drops
are *not* a random subset — they are systematically **more ambitious on N2O**, most
strongly in C3, C5 and C6. Excluding them biases the pipeline's N2O pool toward
weaker N2O mitigation; recovering them shifts the pool's central N2O pathway downward
(more cuts), especially for the mid-stringency categories.

## Verdict

The infilled emissions are physically well-behaved and distributionally consistent with
the reported scenarios. The two things to carry into the write-up: (i) infilled series
are smoother / less dispersed than reported ones, and N2O\|AFOLU sits ~12 % low late-
century; (ii) recovering these scenarios is not neutral for the N2O analysis — it
corrects a real ambition bias in the current filter.
