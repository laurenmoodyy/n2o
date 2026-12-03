# Step 2 — infilling validation (leave-one-out)

## Setup
- 54 held-out scenarios spanning C1–C8 (`s2_validation_sample.csv`), each reporting a
  complete species set and present in the official AR6 infiller DB.
- For each: remove from the infiller DB, hide one species, infill with silicone
  `QuantileRollingWindows`, lead = `Emissions|CO2` (exactly the AR6 climate-assessment config),
  compare infilled vs actual at 2020–2100 (5-yr grid). 918 (scenario × year) points per species.
- Relative error = (infilled − actual) / actual, pooled. "bias" = median *signed* rel error.

## Three variants

| | infiller DB | lead + target space |
|---|---|---|
| **A native** | official AR6 (harmonised) | AR6-harmonised (from the DB) |
| **B transfer** | official AR6 (harmonised) | **raw AR6-reported, pipeline-interpolated** |
| **C raw-DB** | **raw AR6-reported** (1202 vetted scenarios, pipeline-interpolated) | raw AR6-reported |

A = pure cruncher skill. B = the AR6 relationships applied to the pipeline's actual inputs.
C = same silicone method but kept entirely in the pipeline's raw data space.

## Results — median |rel err|  /  95th pct |rel err|  /  bias

| species | A median | A p95 | A bias | B median | B p95 | B bias | C median | C p95 | C bias |
|---|---|---|---|---|---|---|---|---|---|
| Sulfur | 0.105 | 0.37 | +0.036 | 0.125 | 0.40 | **+0.088** | 0.104 | 0.40 | +0.034 |
| BC | 0.137 | 1.91 | +0.031 | 0.225 | 2.18 | **+0.143** | 0.188 | 2.01 | +0.008 |
| OC | 0.205 | 1.76 | +0.017 | 0.232 | 3.30 | +0.085 | 0.236 | 3.04 | −0.000 |
| NOx | 0.069 | 0.48 | +0.007 | 0.174 | 0.57 | **+0.154** | 0.074 | 0.51 | +0.020 |
| CO | 0.130 | 0.70 | +0.015 | 0.147 | 0.86 | +0.080 | 0.131 | 0.79 | +0.007 |
| VOC | 0.079 | 0.66 | +0.016 | 0.326 | 1.16 | **+0.326** | 0.154 | 0.79 | +0.042 |
| CH4 | 0.086 | 0.62 | +0.005 | 0.113 | 0.63 | +0.041 | 0.102 | 0.61 | +0.001 |
| N2O | 0.091 | 0.35 | −0.016 | 0.138 | 0.36 | +0.026 | 0.095 | 0.37 | −0.022 |
| CO2\|EIP | 0.112 | 2.10 | −0.076 | 0.109 | 2.26 | −0.055 | 0.110 | 2.05 | −0.063 |
| CO2\|AFOLU | 0.54 | 5.2 | −0.22 | 0.54 | 12.5 | −0.34 | 0.56 | 10.0 | −0.31 |

(CO2\|EIP / \|AFOLU relative errors are inflated by near-zero / sign-changing values;
norm-by-RMS metric in `s2_summary.csv`. EIP norm ≈ 0.07, AFOLU norm ≈ 0.35–0.46.)

## B transfer bias decays with time (harmonisation-offset signature)

median signed rel err, Test B:

| horizon | BC | OC | Sulfur | NOx | CO | VOC |
|---|---|---|---|---|---|---|
| 2025–35 | +0.26 | +0.10 | +0.07 | +0.24 | +0.08 | +0.52 |
| 2040–55 | +0.15 | +0.09 | +0.13 | +0.17 | +0.08 | +0.53 |
| 2060–2100 | +0.07 | +0.04 | +0.08 | +0.04 | +0.05 | +0.25 |

## Conclusions

1. **The AR6 infiller database does NOT transfer cleanly to this pipeline (Test B).**
   Systematic *positive* bias in every aerosol / reactive species — worst for the
   forcing-relevant ones (BC +14%, NOx +15%, VOC +33% pooled; +24–52% at 2025–35).
   The bias is directional (not averaging noise) and largest in the near term, exactly
   the signature of the raw-vs-AR6-harmonised offset. Sulfur is the least affected
   aerosol (+9%). N2O, CH4, CO2\|EIP transfer acceptably.

2. **Silicone's method itself is sound (Test A):** near-zero bias, median errors
   7–20% for the species that matter, though with fat tails (BC/OC p95 ≈ 180%).

3. **Staying in raw data space fixes the bias (Test C).** A raw-reported infiller DB
   removes essentially all systematic bias (|bias| ≤ 4% everywhere except the CO2
   sub-sectors) and also cuts median error for NOx (17→7%), VOC (33→15%), Sulfur
   (12.5→10.4%), N2O (14→9.5%), BC (22→19%). Residual problems: OC (median 24%,
   fat tail), and a handful of BC outliers (WITCH-family, C7/C8 baselines, p95 ≈ 200%).

4. **CO2\|AFOLU and CO2\|EIP should not be infilled with silicone at all** — do it AR6's
   way: total CO2 is reported by every excluded scenario, so the missing sub-sector =
   total − reported sub-sector (only 15 scenarios miss AFOLU, 26 miss EIP).

5. **CH4\|AFOLU / N2O\|AFOLU** (needed by the sweep, missing in 185 excluded scenarios)
   are absent from the AR6 infiller DB entirely. Would need a raw-DB infill led by
   CH4 / N2O total — well posed, not yet tested.
