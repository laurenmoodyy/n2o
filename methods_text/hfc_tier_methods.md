## HFC species: three-tier hierarchy and the silicone class at each tier

For each of the seven individual HFC species, and applied identically
across all seven (no per-species exceptions):

1. **Reports the species directly** -- native reported value used as-is;
   no infilling method involved.
2. **Reports the aggregate (`Emissions|HFC`) but not the species** -- the
   aggregate is apportioned to its components with silicone's
   `DecomposeCollectionTimeDepRatio` (`silicone.multiple_infillers`),
   which derives each component's characteristic share of the reported
   total from the donor database and applies it so the predicted
   components sum back to that scenario's own reported total.
3. **Reports neither the aggregate nor the species** -- estimated from
   `Emissions|CO2` using silicone's `QuantileRollingWindows`
   (`silicone.database_crunchers`, via `infill_all_required_variables`),
   the same cruncher used for every other infilled species in this
   pipeline.

### Why the decomposer, despite worse per-species accuracy

`QuantileRollingWindows` regresses each HFC species against the total
independently, so seven independent fits do not sum back to what the
scenario actually reported: re-checked directly, the shortfall against
the reported total was systematically negative (median -15.0%, 99.7% of
scenario-years off by more than 1%) -- a one-directional bias that
accumulates in total HFC forcing rather than canceling.
`DecomposeCollectionTimeDepRatio` is purpose-built for this exact
problem and is exact by construction: for scenarios where the entire
7-species set is apportioned from the total, the predicted components
sum to the reported total to floating-point precision (verified on all
361 such scenarios in the tier-2 population). The accepted cost is
individual-species accuracy: 5 of 7 species validate worse under the
decomposer than under plain QRW, HFC23 most severely (10-fold median
relative error 53.8% -> 119%). This is a deliberate trade -- compensating
errors in an aggregate that must be internally consistent were judged
more important than a smaller but one-directional error in each
component -- not an oversight, and no hybrid of the two methods is used
for any species.

### A partial-conservation gap, and why the obvious fix was tested and rejected

Exact conservation holds only for the 361 (of 551) tier-2 scenarios
where the *entire* 7-species set is apportioned from the total together.
For the remaining 190 scenarios -- 184 missing only HFC23, 6 missing only
HFC43-10, with the other six species reported directly -- the decomposer
still predicts a single species' value as its typical share of the
*whole* total, without conditioning on the six real, scenario-specific
values already sitting alongside it. Summing those six real values plus
the one predicted value therefore does not reproduce the reported total:
median gap -20.9% (p5 -46.6%, p95 -6.8%) for this 190-scenario subset,
essentially all of it attributable to HFC23 (184 of the 190).

The obvious fix -- solve for the single missing species by difference
(E_missing = (reported total - sum of GWP-weighted known species) /
GWP_missing), the same accounting already used for the 16 CO2 sub-sector
cases -- was tested against a validation gate before being applied
anywhere, and **failed it**. On the 445 scenarios that report all 7
species and the total (so the true value is known), by-difference against
the real total predicts HFC23 at a median of **+137.9%** relative error
(p5 -14.2%, p95 +114.3%, correlation 0.04 -- essentially no relationship
to the true value) and HFC43-10 at a median of **+5508%** (correlation
-0.18). Both systematically and severely overshoot, which is the gate's
"do not adopt" outcome: `Emissions|HFC` is not restricted to these seven
species -- the AR6/FaIR HFC set also includes at least HFC152a, HFC236fa,
HFC245fa and HFC365mfc (present in `species_configs_properties_calibration1.4.1.csv`
but not modelled in this pipeline), and by-difference dumps that entire
unmodelled remainder onto whichever single species happens to be missing.
For a small-magnitude species like HFC43-10 that remainder dwarfs the
true value; for HFC23 it still overwhelms it despite HFC23's large GWP
(dividing a large, mostly-foreign residual by a large GWP weight still
leaves a large native-unit error when the target's own true value is
small). By-difference also produced a negative predicted value in 342 of
3389 HFC23 scenario-years (10%) and 1098 of 4005 HFC43-10 scenario-years
(27%) -- reported here uncapped, not silently clipped, as a second,
independent sign that the arithmetic identity assumed (total = sum of
just our seven) does not hold in this data.

**Decision: by-difference is not adopted.** The decomposer stays in
place for all 551 tier-2 scenarios, and the -20.9% partial-conservation
gap on the 190-scenario HFC23/HFC43-10-only subset is documented here as
a known, accepted limitation rather than corrected -- correcting it would
require either reliably locating the missing four minor species in this
database (not currently modelled) or accepting the same contamination
this test just ruled out.

### This pipeline models 7 of the 11 HFC species FaIR tracks

`Emissions|HFC` is AR6's total across all HFC species FaIR is calibrated
for -- HFC125, HFC134a, HFC143a, HFC152a, HFC227ea, HFC23, HFC236fa,
HFC245fa, HFC32, HFC365mfc and HFC4310mee (`species_configs_properties_calibration1.4.1.csv`).
This pipeline models seven of the eleven: HFC152a, HFC236fa, HFC245fa and
HFC365mfc are not infilled or otherwise represented anywhere in this
pipeline. Neither the harmonised infiller database nor the raw AR6 v1.1
database reports all eleven individually for any scenario -- the raw
database reports one of the four (HFC245fa) for a subset of scenarios,
the other three never appear as their own variable in either database --
so the check requested (compare the decomposer's 7-species output against
ratios implied by scenarios reporting all 11) cannot be run as specified;
no such population exists in this data. The closest available direct
measurement instead uses the 445-scenario group that reports the total
and all 7 modelled species: there, `reported total - GWP-weighted sum of
the 7` isolates whatever the other species (plus any reporting noise)
contribute, as a fraction of the total.

**Size of the unmodelled remainder:** median **+5.8%** of the GWP-weighted
total (AR5GWP100; p5 -48.6%, p95 +29.6%; n=4005 scenario-years). The wide
spread and the fact that 28% of scenario-years come out *negative* (our 7
species alone already exceed the reported total) says this isn't a clean
fixed "4 missing gases contribute X%" constant -- it's dominated by
cross-model reporting inconsistency in this multi-IAM database, with the
missing-species gap sitting inside that noise rather than standing apart
from it. Treat +5.8% as a typical order of magnitude, not a precise
correction factor.

**Whether the inflation is uniform or concentrated when the decomposer
absorbs it -- checked directly, and it is concentrated, not uniform.**
Using the decomposer's own signed (not absolute) cross-validation bias
per species, on the same 445-scenario pool:

| Species | median signed bias |
|---|---|
| HFC125 | -1.4% |
| HFC134a | +2.6% |
| HFC143a | +18.8% |
| HFC227ea | -4.3% |
| HFC32 | +12.5% |
| HFC43-10 | +25.7% |
| **HFC23** | **+119.2%** |

Two species (HFC125, HFC227ea) show negligible or slightly negative
bias; the rest are inflated, and overwhelmingly concentrated in HFC23,
whose bias alone (+119.2%) accounts for essentially all of the
decomposer's earlier-reported degradation on that species (53.8% ->
119% absolute median error) -- confirming that degradation is systematic
overshoot, not added noise. This traces to the same mechanism as the
CO2-led and aggregate-led results throughout this exercise: HFC23's
emissions (an HCFC-22 manufacturing byproduct, plant-abatement-driven,
see the HFC23 note above) don't track the total's overall growth, so
`DecomposeCollectionTimeDepRatio`'s time-dependent ratio for HFC23 is
the least reliable of the seven, and it is where the unexplained residual
preferentially lands when the total is forced to close.

**Methods framing:** state explicitly that this pipeline represents 7 of
the 11 HFC species FaIR tracks (naming the four omitted), and that where
the reported total is apportioned across only those seven
(`DecomposeCollectionTimeDepRatio`, tier 2), any contribution from the
four omitted species is absorbed into the seven modelled species rather
than discarded -- preserving total HFC forcing approximately, which this
project judges preferable to dropping that share of the total silently.
That absorption is not spread evenly: it concentrates in HFC23 and, to a
lesser extent, HFC43-10. Do not describe the modelled seven as the full
HFC basket.
