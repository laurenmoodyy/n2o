<!--
OPEN ITEM (do not action now, per instructions): post-run, check whether
the residual CH4 bias below (after accounting for the NOx-convention
mechanism) persists to 2100, and whether it moves removal_burden via the
CH4-N2O indirect-forcing interaction. Not checked yet.
-->

## Methane concentration under harmonisation

Switching from raw-reported to harmonised emissions raises the diagnosed
atmospheric CH4 concentration at 2019 by 4.99% against observations, vs.
a 2.7% offset on the raw-space path. The residual bias on both paths now
has a quantified, partially-identified cause, not just a plausible
mechanism.

**Roughly half to three-quarters of it is attributable to a NOx
convention mismatch** between this project's calibrated FaIR ensemble
(fair-calibrate v1.4, which was fitted using a GFED-sector-corrected NOx
series) and this project's historical emissions (RCMIP via
`fill_from_rcmip()`, using RCMIP's uncorrected NOx -- AR6's own
harmonised database uses the same uncorrected convention). Lower NOx
means less atmospheric OH, which independently lengthens CH4's lifetime
and raises its steady-state concentration. Tested directly: applying the
correction removes 75.5% of the raw-path bias (+4.28% -> +1.05%) and
48.3% of the harmonised-path bias (+4.99% -> +2.58%), with the diagnosed
lifetime parameter shortening on both paths as the mechanism predicts,
and N2O concentration completely unmoved (a clean negative control --
N2O's lifetime doesn't depend on OH). Full numbers, formula, and the
reason this correction is not applied in production are in
`methods_text/nox_correction_note.md`.

**The remainder -- roughly a quarter to a half of the original bias,
+1.05% on the raw path and +2.58% on the harmonised path -- stays
unexplained.** The originally-proposed mechanism (harmonisation raising
CO and VOC, which also consume OH and lengthen CH4's lifetime) remains a
real, independent, and still-plausible contributor to this remainder:
harmonisation raises CO by 9.1% and VOC by 28.9% at 2030 relative to the
raw path, and the diagnosed lifetime parameter is longer on the
harmonised path than the raw path even after the NOx-mismatch effect is
accounted for (0.6995 vs. 0.6053 at 2019, both under uncorrected NOx).
It has not been re-isolated and re-quantified on its own since the NOx
finding, and that re-quantification is not done here -- flagged as the
natural next step if this residual needs to be reduced further, not
attempted in this pass.

### What still stands from the original version of this caveat

Two points, unaffected by the NOx finding and still true:

- The 2019 comparison is a projection checked against an observation over
  a four-year window (2015-2019): neither path uses observed 2015-2019
  precursor emissions as an input, so some residual drift is expected on
  general grounds, independent of the specific NOx-convention issue.
- Calibrating a reduced-complexity emulator against the historical record
  and then running it forward on harmonised scenario emissions --
  exactly this pipeline's arrangement -- is the standard setup used
  throughout the field (e.g. FaIR itself is calibrated this way in Smith
  et al. 2024, GMD 17, 8569), not a property specific to this project's
  harmonisation step.

The literature check reported previously (no citable quantified CH4/N2O
concentration-offset number found in Kikstra et al. 2022 or the
fair-calibrate v1.4.1 paper) is unaffected by any of the above and is not
repeated here.

**This is a stronger caveat than either earlier version of this file.**
It previously described a plausible mechanism (v1) and then an unproven
coexistence with an input error (v2, before the correction was tested and
reverted). It now has a measured split between a quantified,
input-error-driven component and a genuine, still-unexplained remainder,
and a documented reason the input error is not corrected in production.
