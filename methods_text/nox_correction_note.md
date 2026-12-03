## Historical NOx: a real, measured input mismatch against the calibration ensemble, not corrected

This project's 841-member calibrated ensemble
(`calibrated_constrained_parameters_v1.4.0.csv`, fair-calibrate v1.4
AR6-updated_no-contrails) and this project's historical emissions
(AR6's harmonised scenario database, joined to RCMIP via
`fill_from_rcmip()` before 2015) come from two different projects that
each ran their own FaIR setup, each internally consistent on its own
terms, but not with each other on one species: NOx.

**fair-calibrate's build script does not use RCMIP's NOx as-is.**
`08_make-ssp-emissions-binary.py`, in the fair-calibrate source,
overwrites it before running the ensemble:

```
(4 GFED AFOLU-burning sectors x 46.006/30.006) + Agriculture + Fossil-and-Industrial
```

46.006/30.006 is the NO2/NO molecular-weight ratio: the GFED-sourced
burning sectors are reported on a NO mass basis, while MAGICC's own
Agriculture and Fossil-and-Industrial NOx sectors are already
NO2-mass-basis, so only the burning term needs this scaling before the
three groups can be summed.

**AR6's own harmonised scenario database uses the uncorrected
convention.** Confirmed directly: AR6's harmonised-file NOx matches
`fill_from_rcmip()`'s uncorrected value at 2015 to ten significant
figures. AR6 ran its own FaIR calibration alongside its own emissions,
both uncorrected, so this seam never surfaced inside AR6's own workflow.
It surfaces here because this project is (as far as we're aware) the
first to combine fair-calibrate's ensemble with AR6's harmonised
emissions -- a combination no published workflow does, so there is no
established convention to defer to.

**Size of the gap**: ~7 Mt/yr near-constant absolute shortfall in
`fill_from_rcmip()`'s NOx against the calibration's corrected series,
which is -4.3% to -5.0% relative across 2000-2022 (and >30% low in the
19th century, where the absolute gap is the same size but the base level
is much smaller).

**This is a measured, material part of the explanation for two
previously-documented biases, not a hypothesis.** Applying the
correction to historical NOx (tested directly, in both cases against
this project's own established targets) removes:
- **75.5%** of the raw-path CH4-vs-observations bias (+4.28% -> +1.05%)
- **48.3%** of the harmonised-path CH4-vs-observations bias (+4.99% -> +2.58%)
- **29.5%** of a temperature residual against the calibration's own
  published 2003-2022 warming target (+0.061 degC -> +0.043 degC)

N2O concentration at 2019 was completely unmoved by the correction
(323.452 ppb raw, 323.393 ppb harm/hybrid, before and after, to three
decimal places) -- exactly the expected behaviour, since N2O's
atmospheric lifetime does not depend on OH the way CH4's does, and it
confirms the mechanism identified here (NOx -> OH -> CH4 lifetime) is
specific to methane, not a generic side effect of touching NOx.

### Why it is nonetheless not applied

Three reasons, each sufficient on its own:

1. **AR6's harmonised NOx is built on the uncorrected convention** (see
   above), so correcting our RCMIP-sourced history alone does not bring
   the two data sources into agreement -- it makes them disagree with
   each other where they previously (coincidentally) matched.
2. **A pre-2015-only correction creates a discontinuity.** The fix can
   only be applied to the shared pre-2015 RCMIP history, since that is
   the only place `fill_from_rcmip()`'s NOx is actually used --
   post-2015, the harmonised path switches to each scenario's own
   AR6-reported data. Applying the correction there and not to AR6's own
   post-2015 values creates a real +4.22% NOx discontinuity right at the
   2015 join, in a species that feeds both ozone forcing and methane
   lifetime -- tested directly (`a1_join_continuity.py`) and confirmed.
3. **Correcting the post-2015 side is not available without inventing a
   method.** The GFED-sector formula needs sectoral NOx data (four
   AFOLU-burning sectors, an Agriculture sector, a Fossil-and-Industrial
   sector). AR6's harmonised file carries NOx as a single variable with
   no sectoral breakdown. Applying an equivalent correction there would
   mean scaling by an assumed ratio or adding an assumed offset -- a
   method this project has not used elsewhere and does not invent here.

The choice, then, is between a documented, near-constant, ~4.3-5.0%
mismatch against the calibration ensemble (present throughout, both
paths, quantified above) and a discontinuity introduced at exactly the
join this migration's whole premise depends on being clean. The former
is taken. Uncorrected `fill_from_rcmip()` NOx is used everywhere in this
project, with this note as the record of why, and
`infilling_work/harmonised/nox_correction.py` retained (not called by
anything) as the record of the formula and the investigation that
produced these numbers.
