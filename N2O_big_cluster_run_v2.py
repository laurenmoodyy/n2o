"""
N2O_big_cluster_run.py -- HARMONISED-SPACE, 23-ARM CLUSTER SWEEP.

This is the harmonised-space rewrite of N2O_percentile_exploration.py
(which stays protected, unmodified, and is the rollback). Built per
MIGRATION_MANIFEST.md; every change below is cross-referenced to that
document's part/line numbers. Two changes from the file this was copied
from, both load-bearing:
  1. Emissions source: infilled_emissions_{harmonised,fgas,hfc}_harmonised.csv
     + the harmonised infiller database (via harmonised_lookup.py), not raw
     AR6 + ar6_interpolation.py. See "HARMONISED SOURCE SWAP" below.
  2. 23 arms (n2o_arms.py), not 10. See "THE 23 ARMS" below.
Everything else -- climate ensemble setup, EBM3/calibrated branching,
freeze-forward, Checks A/B/C/D, output format -- is unchanged from the
copied file except where explicitly noted.

================================================================
HARMONISED SOURCE SWAP (this rewrite's main change, manifest Part 1 S1)
================================================================
Emissions come from harmonised_lookup.py, in priority order per
(scenario, species): infilled_emissions_harmonised.csv (core+aerosol) ->
infilled_emissions_fgas_harmonised.csv (PFC x3 + SF6) ->
infilled_emissions_hfc_harmonised.csv (7 HFCs) -> the harmonised infiller
database directly (CH4/N2O/Sulfur always; every species/scenario absent
from the three infilled files above -- a missing row there means
"reported directly," not "missing data," per the manifest's central
join-logic fact). FAIL LOUD: harmonised_lookup.get_species_series() raises
if a scenario/species combination is in neither the infilled file nor the
DB -- there is no fallback path anywhere in this swap.

INTERPOLATION: BYPASSED, not patched. The harmonised file is already
annual 2015-2100 -- ar6_interpolation.py's per-row anchor-detection
machinery is not called anywhere in this rewrite for harmonised species.
Year column Y maps to FaIR timepoint Y+0.5 (matches
a8_concentration_and_temperature.py / item2_ch4_attribution.py's
convention, NOT ar6_interpolation.py's literal-integer-year convention --
see manifest Part 3.3). Asserted at runtime, once, in ASSERT_YEAR_HALF_YEAR
below.

GAP-FILL (2020.5-2025.5, harmonize_to_rcmip()): REMOVED FROM THIS PATH.
The harmonised file's 2015 value is bit-identical to fill_from_rcmip()'s
own value at the join (0.0000% across every species, established earlier
in this migration) -- there is no gap to bridge. The gap-fill code block
and harmonize_to_rcmip() remain physically present in this file
(unmodified, for exact provenance against the copied original) but are
now unreachable on this path -- wrapped in `if False:` at the exact site
in process_c6_batch(), with a comment pointing here. Continuity across the
(now direct) 2015 join is asserted explicitly, once, at startup.

F-GASES: PFC (CF4, C2F6, C6F14), SF6, and the 7 HFCs are now filled from
the harmonised infiller database (via the same tier-priority lookup),
replacing the SSP2-4.5/RCMIP background they silently kept for the
entire 1750-2300 run in every version of this file before this rewrite
(manifest Part 3.2). The three-tier HFC hierarchy is NOT re-derived here
-- infilled_emissions_hfc_harmonised.csv already encodes it
(task2_execute_v2.py); this rewrite only reads that file's output.

ARTIFACT EXCLUSIONS: applied via select_n2o_percentile_pathways.
load_artifact_exclusions() (imported, not re-derived), inside
harmonised_lookup.load_pool(). Absent from every prior version of this
file (manifest Part 3.4 confirmed zero mechanism existed).

================================================================
THE 23 ARMS (n2o_arms.py; replaces the 10-arm PERCENTILE SWEEP set below)
================================================================
See n2o_arms.py's own docstring for the full table and the sign-trap note
on grid_2026_minus25/minus50 (negative abatement -- N2O goes UP). Arms
requiring a net-zero CO2 or GHG anchor (3, 4, 8-13) are SKIPPED, not
computed-then-discarded, for a scenario that never reaches that anchor --
see process_c6_batch()'s arm-fill loop. A previously-undocumented
coverage gap was found while wiring this in: 366 of 1183 harmonised-pool
scenarios (31%) have NO row at all in data/n2o_netzero_t0.csv, distinct
from "computed and found not to reach net-zero" -- both cases skip the
same arms, but harmonised_lookup.anchor_coverage_report() reports them
separately rather than silently merging a real data gap into "didn't
mitigate enough." Not anticipated in MIGRATION_MANIFEST.md.

NEGATIVE_CO2_POST2100 = 'freeze' on this path (was 'clip_all') -- decided
per the rewrite instructions; see the CONFIGURATION section below for the
exact valid option name and reasoning.

================================================================
ORIGINAL FILE DOCSTRING FOLLOWS UNMODIFIED (for provenance; describes the
10-arm raw-space version this was copied from -- superseded by the above
wherever the two disagree)
================================================================

N2O_percentile_exploration.py -- EMPIRICAL N2O PERCENTILE SWEEP, derived from
N2O_scenario_exploration.py (which is UNCHANGED -- confirmed via md5 before
and after; likewise wholesale_allc6_extension.py and ch4n2o_sweep.py).

Same setup as N2O_scenario_exploration.py in every respect that is not the
policy set: same ensemble, calibration, harmonisation, policy_start (2026.5),
seeds, two-channel CO2 partition, NEGATIVE_CO2_POST2100='clip_all', post-2100
freeze, run to 2300, --category switch, batching, resume logic, raw-output
machinery and validation checks. Every arm shares identical CO2 (both
channels), CH4, Sulfur, BC, OC, NOx, CO, VOC, taken directly from the AR6
scenario. Only the N2O pathway differs.

TWO THINGS DIFFER FROM N2O_scenario_exploration.py
--------------------------------------------------
1. TEN ARMS instead of five. The two invented arms are dropped and replaced
   by seven empirical percentile arms:

     ALL_POLICIES = ['ar6', 'zero_N2O', '2026_frozen',
                     'pct05','pct10','pct25','pct50','pct75','pct90','pct95']

   NOTHING is inherited from the dropped 'ambitious_mitigation' /
   'increasing' arms -- no N2O_GROWTH_RATE, no N2O_PATHWAY_MODE, no
   N2O_ABSOLUTE_ANCHOR, no absolute-vs-scaled switch, and in particular no
   division by an 11.0-valued CSV anchor. The percentile arms are
   implemented directly from their own specification; the structural
   resemblance to the old CSV-driven arm is incidental.

2. CORRECTED AR6 INTERPOLATION. This file interpolates the AR6 emissions
   using ar6_interpolation.py, which anchors on every reported year column
   at/after 2020 that a row actually has (AR6 is 5-yearly to ~2060 and
   10-yearly after; some rows are missing columns, so anchors are detected
   per row and np.interp handles the irregular spacing). The inherited
   _interpolate_like_pipeline anchored on DECADES ONLY and silently
   discarded the reported 2025/2035/2045/2055 values, biasing the N2O(2026.5)
   policy-start anchor by up to 16%. Since that anchor multiplies an arm's
   entire grafted trajectory, the error was not local.

   CONSEQUENCE, STATED PLAINLY: this file's 'ar6' arm is NOT bit-identical
   to the earlier sweeps' 'ar6' arm. That is intended -- the earlier runs
   are being redone.

THE TEN ARMS (all diverge from a shared, identical pre-policy_start
trajectory at policy_start = 2026.5):
  'ar6':          the scenario's own AR6 N2O trajectory, unmodified (the
                  reference arm -- plays the role 'regular' plays in the
                  production/ch4n2o files).
  'zero_N2O':     N2O exactly 0 from policy_start onward.
  '2026_frozen':  N2O held at its own policy_start value, constant to 2300.
  'pct05' ...
  'pct95':        N2O_arm(t) = pathway_fraction(t) * scenario_N2O(2026.5),
                  with pathway_fraction read straight from the matching
                  column of data/n2o_percentile_pathways.csv. Those columns
                  are ALREADY fractional -- exactly 1.0 at 2026.5, asserted
                  at load -- so they are applied as-is and never
                  re-normalised. Each column is the mean normalised
                  trajectory of the AR6 scenarios within +/-2
                  ambition-percentile points of that target, where ambition
                  is ranked by the integral of N2O(t)/N2O(2026.5) over
                  2026.5-2100.5 (lower integral = more mitigation). See
                  select_n2o_percentile_pathways.py.

  Because ambition is ranked on an INTEGRAL, the arms are ordered in
  cumulative burden but NOT necessarily at any single year. The ordering
  assertion at load therefore tests the integral, not the 2100 endpoint;
  an endpoint test can fail on correctly-ordered pathways.

THE HARDCODED-ARMS TRAP
-----------------------
The inherited process_c6_batch built five `scen_*` locals by hand and then
repeated that five-element list at four separate sites. Going 5 -> 10 arms
that way silently drops arms wherever a list is missed. Every such site now
iterates ALL_POLICIES so the arm count lives in exactly one place. Sites
changed are marked "PERCENTILE SWEEP:" in the comments below; the full list
is in the report accompanying this file.

OUTPUT_PREFIX is "n2opct_{ENSEMBLE}_{CATEGORY}_" -- deliberately distinct
from the 5-arm sweep's "n2o_" prefix, whose raw_output/ files are the INPUT
that select_n2o_percentile_pathways.py ranks on and must not be overwritten.
The _cat_suffix fix (unconditional category tagging, every category
including C6) is kept.

Derived from complete_wholesale_allC6.py (2026-08-11 snapshot) by an EXACT
copy, then modified ONLY to extend the run horizon from 2100 to 2300 under a
frozen-emissions assumption. complete_wholesale_allC6.py itself is untouched
-- this file exists so the original truncated-run figures/tables remain
reproducible unchanged, side by side with this extended version.

WHY THE EXTENSION EXISTS
-------------------------
In the original script, every policy's peak warming falls between 2092 and
2099 -- within a few years of the run ending at 2100, which is itself only
an artifact of the C6 emissions data stopping at 2099.5, not a demonstrated
physical result. That makes "warming peaks and stabilizes" an unverifiable
claim: the run simply doesn't continue long enough to show whether the
apparent peak holds, keeps climbing, or was about to turn over regardless.
Extending to 2300 (250 years past the last real C6 data point) gives the
climate system's slower components -- deep-ocean heat uptake in particular,
via the EBM3 config's second and third layers -- enough time to visibly
approach their own equilibrium, so any claimed stabilization can actually be
checked against the model's own trajectory instead of just the point where
the input data ran out.

FROZEN EMISSIONS, NOT RAMP-TO-ZERO
------------------------------------
Post-2099.5, every emissions species (C6-sourced, policy-zeroed, and
SSP2-4.5-background alike) is held constant at its 2099.5 value through
2299.5 -- see freeze-forward step in process_c6_batch(). The alternative
considered was the ScenarioMIP/aneris convention of ramping emissions to
zero over some multi-decade window past the scenario horizon. That was
rejected deliberately: a ramp-to-zero bakes in a *future mitigation
assumption* on top of the six policy counterfactuals already being
compared, and critically, ramping every policy's emissions down to the same
endpoint (zero) makes all six policies' long-run trajectories converge --
which would erase exactly the cross-policy differences this study exists to
measure. Frozen constant emissions, by contrast, impose no additional
assumption about future behavior beyond "whatever was happening at the end
of the real data keeps happening" -- so the six policies stay as different
from each other post-2100 as they were AT 2100, and what plays out from
there is purely the climate system's own physical response time (ocean heat
uptake, carbon-cycle relaxation, etc.) to a now-constant forcing, not a
second layer of assumed future policy change. This isolates the question
the extension is meant to answer -- "does the system's response to each
policy's ~2100 emissions level actually stabilize" -- from a different
question ("what happens if emissions are further reduced") the paper isn't
asking here.

One consequence of "freeze as-is" worth flagging explicitly: any scenario
that has gone net-negative on CO2 by 2099.5 (a real minority of the 77 --
see the startup diagnostic printed by this script) continues removing CO2
at that same rate for another 200 years under this assumption. That's a
strong assumption in its own right (see module docstring section below and
the printed diagnostic), which is exactly why it's surfaced explicitly
rather than left implicit.

SOLAR AND VOLCANIC FORCING ARE NOT FROZEN
--------------------------------------------
Solar and Volcanic are input_mode="forcing" species (looked up dynamically
via read_properties(), not hardcoded), driven through f.forcing rather than
f.emissions -- so the emissions freeze-forward step never touches them by
construction. RCMIP's tables extend to 2500, so f.fill_from_rcmip() supplies
real (if largely climatological/repeating, for volcanic) values through
2300 on their own. Validation Check A below confirms this actually happened
(no NaN, and the 2100/2300 values are printed so it's visible whether RCMIP
genuinely extended or something silently held flat).

WHAT ELSE CHANGED (see inline comments at each site for full rationale)
--------------------------------------------------------------------------
- f.define_time(1750, 2100, 1) -> f.define_time(1750, 2300, 1).
- BATCH_SIZE 10 -> 5: the time axis is ~1.6x longer (550 vs 350 timepoints),
  so peak memory per batch rises correspondingly.
- decadal_periods extended: the former final truncated 5-year bin
  ('95-'00*, 2095-2100) is now a full 10-year bin (2095-2105); the
  truncation no longer exists so its asterisk/footnote is removed. 2105
  onward uses 25-year bins through 2300 (10-year bins would mean 20+ bars
  per panel, unreadable) -- see decadal_periods definition for the exact
  non-overlapping tiling chosen.
- PLOT_END_YEAR = 2200 (module-level constant): the model runs to 2300, but
  the temperature-panel line plots and exceedance-probability insets only
  DISPLAY through PLOT_END_YEAR. The 2200-2300 century exists to verify
  stabilization holds, not to be shown -- decadal bar charts are the
  exception and still show all periods through 2300, since that's precisely
  where the extension's evidence lives.
- New STABILIZATION ANALYSIS section (console output): per policy, per
  (C6 scenario, climate config) column, the first year after which the
  rolling 10-year rate |T(t+10)-T(t)| stays below 0.05 degC/decade for
  every remaining year through 2300 -- not just momentarily, which would
  falsely flag a peak's flat crossing as "stabilized."
- SUMMARY STATISTICS extended to report temperature at 2100, 2200, AND
  2300, plus true peak warming/year computed over the full 1750-2300 run
  (previously peak-finding only ever saw data through 2100).
- All output filenames prefixed "ext_" so nothing here overwrites
  complete_wholesale_allC6.py's output.

VALIDATION CHECKS (all added, see inline comments at each site)
--------------------------------------------------------------
  A. No NaN in Solar/Volcanic forcing over 1750-2300, right after
     f.fill_from_rcmip(); prints first/last/min/max and the 2100 and 2300
     values specifically.
  B. No NaN anywhere in f.temperature after f.run(); reports the specific
     (scenario, config) pairs affected if any are found.
  C. Every policy's zeroed species are asserted exactly 0 at every
     timepoint from 2026.5 through 2299.5 -- the check that would catch a
     species zeroed only through 2099.5 silently reverting to the SSP2-4.5
     background afterward.
  D. RUN_REGRESSION_CHECK (module-level flag): processes the first batch
     twice, once ending at 2100 and once at 2300, and compares the
     resulting temperature/emissions arrays over the shared 1750-2100
     range. True bit-identical equality (np.array_equal) does NOT hold in
     practice, confirmed 2026-08-11: temperature differs by ~1e-15 degC at
     scattered pre-2100 years, floating-point reassociation noise from
     FaIR's internal vectorized EBM3 integration reacting to total array
     length, not a logic error -- emissions arrays match exactly, and the
     mismatches aren't concentrated at the 2099.5/2100 boundary the way an
     actual backward leak would be. Checked instead with a tight ABSOLUTE
     tolerance (np.allclose(atol=1e-9, rtol=0) -- rtol is explicitly zeroed
     out, not left at numpy's default 1e-5, since a relative tolerance at
     this ~3 degC scale would mean an effective ~3e-5 degC tolerance, three
     orders of magnitude looser than intended and not what "atol=1e-9"
     would suggest on its own), ~6 orders of magnitude looser than the
     noise actually observed, confirmed with the user rather than silently
     loosened -- strict enough to catch any practically meaningful leak,
     loose enough to tolerate expected floating-point noise. See CHECK D's
     inline comment for the full reasoning.
  E. Prints the frozen 2099.5 emissions values for one representative
     scenario (first batch's first C6 scenario) across CO2 FFI, CO2 AFOLU,
     CH4, N2O, Sulfur, BC, OC, NOx, CO, VOC, for all six policies, so the
     freeze can be sanity-checked by eye.

Also printed once at startup (not per batch): how many of the 77 scenarios
have net-negative total CO2 (FFI+AFOLU) at 2099.5, which ones by name, and
the median/min/max across all 77 -- see WHY THE EXTENSION EXISTS above for
why this matters under a freeze.

EVERYTHING ELSE IS UNCHANGED FROM complete_wholesale_allC6.py, INCLUDING ITS
OWN PRIOR FIXES (do not re-derive or "re-fix" these here):
- the six policy definitions and which species each zeroes
- the 2020.5-2025.5 RCMIP converging harmonization logic
- policy_start = 2026.5
- the C6 scenario selection/filtering (the 77-scenario intersection)
- the seed scheme (seed = 1355763, incrementing by 399 per config)
- the EBM3 climate config loading from 4xCO2_cummins_ebm3.csv
- the raw AR6 extraction and _interpolate_like_pipeline function
- the SVG layering / Illustrator export helpers
- the color palettes and overall figure layout
- the CO2 FFI / CO2 AFOLU double-counting fix (Only CO2 / Only Fossil /
  CO2+SO2 now use the true reported co2_eip_ts rather than a computed
  total-minus-AFOLU difference; fixed 2026-08-11, see policy comments)

Original policies (unchanged):
1. Regular: Uses TOTAL emissions (all species, from C6)
2. Zero CO2: Zeros ALL CO2, keeps TOTAL CH4, N2O, Sulfur, BC, OC, NOx, CO, VOC
3. Zero Fossil: Uses AFOLU emissions (CO2|AFOLU, CH4|AFOLU, N2O|AFOLU); zeros
   Sulfur, NOx, OC, BC entirely; CO and VOC are C6-sourced TOTAL values.
4. Only CO2: Keeps CO2 (FFI + AFOLU), zeros CH4, N2O, Sulfur; BC, OC, NOx,
   CO, VOC zeroed too (so "Only CO2" really means only CO2).
5. Only Fossil: complement of Zero Fossil.
6. CO2 + SO2: Only CO2 plus Sulfur kept at C6 levels.

CDR is NOT applied. CO2 FFI uses the true reported EIP value directly.

================================================================
CLIMATE ENSEMBLE SWITCH (added 2026-08-12, in place, this same file)
================================================================
Everything above this section describes the post-2100 extension, which is
unaffected by what follows. This section documents the SECOND, orthogonal
change: which climate ensemble drives the physical response.

WHY: the original 66-member Cummins et al. (2020) EBM3 ensemble perturbs
only the climate response (ocean heat capacity/transfer, deep-ocean
efficacy, gamma, sigma_eta/sigma_xi) -- carbon cycle, aerosol ERF, ozone,
and CH4 lifetime are single best-estimate values for every member. That's a
real gap for this study specifically: the central experiment is eliminating
CO2 emissions (governed by the carbon cycle) and one headline result is
aerosol cooling (governed by aerosol ERF) -- both reported with zero
uncertainty under Cummins. The ensemble is also uncalibrated/unconstrained
to observations or AR6-assessed ECS/TCR: CMIP6's ECS averages ~3.7-3.9 degC
against AR6's assessed 3.0, TCR ~2.0 against 1.8. Visible symptom: Regular's
median 2100 warming under Cummins is 3.20 degC, inside a scenario category
(C6) defined as limiting warming to below 3 degC with >50% likelihood --
under Cummins, the median "C6" scenario fails the definition of C6.

THE SWITCH: ENSEMBLE = 'calibrated' | 'cummins' (CONFIGURATION section).
Changing this ONE constant and rerunning produces a complete, correct run
of the other ensemble -- no other edit needed anywhere in this file. Every
ensemble-dependent quantity (config count/labels, species-configs source,
batch size, seed scheme, solar/volcanic handling, output filenames) branches
off this constant internally. Both code paths are permanently maintained,
not scaffolding -- 'cummins' remains a documented sensitivity run
demonstrating robustness to structural model diversity, and the byte-exact
regression target proving this refactor didn't change the original script's
behavior (see Check D). The two ensembles are NEVER defined inside the same
FAIR object -- they're incompatible populations (different members, no
correspondence between column i in one and column i in the other), so
percentiles are computed within each ensemble's own run; comparing them
means running this script twice and comparing the two summary CSVs (see
STEP 6 below), not pairing individual columns across ensembles.

CALIBRATION VERSION: v1.4.0 ("AR6-updated_no-contrails"), NOT v1.1.0 and
NOT v1.4.1. This took real investigation to pin down correctly (see commit
history / conversation notes, 2026-08-12) -- worth recording the reasoning
so it isn't re-litigated:
  - v1.1.0 (1001 members) is what was on disk locally at first and runs
    fine under FaIR 2.2.4, but "runs" isn't "correct": it's a 2023-era
    calibration constrained against an older observational record, and
    isn't what the installed FaIR version's own documentation points to.
    REJECTED for fitting the analysis to a download accident.
  - v1.4.1 ("all-2022") is calibrated against a DIFFERENT historical
    emissions dataset (GCP CO2/PRIMAP-Hist/GFED/CEDS through 2022, not
    RCMIP) -- its own Zenodo record explicitly warns "running with the
    correct emissions and forcing data is critical." This script drives
    history via f.fill_from_rcmip() on ssp245 (RCMIP), so pairing it with
    v1.4.1's parameters would break the very constraint those parameters
    encode. REJECTED for that reason, not because it "runs cooler" for
    high scenarios -- selecting a calibration for its answer would be a
    real error and was explicitly avoided here.
  - v1.4.0 ("AR6-updated_no-contrails") IS calibrated against RCMIP
    historical emissions with ssp245 chosen for post-2014 -- an exact
    match to this script's own historical/gap-fill emissions source.
    Confirmed independently three ways: (1) Zenodo record 10566646's own
    `version` field and description ("Emissions and concentrations from
    RCMIP... ssp245 chosen for post-2014"); (2) Smith et al. 2024 (GMD 17,
    8569, doi:10.5194/gmd-17-8569-2024) Sect. 2.3.2, titled "v1.4.0: RCMIP
    historical emissions prepared for AR6"; (3) v1.4.0's comparison to
    AR6-assessed ranges is reported as "closer to the IPCC assessments
    than for v1.4.1, particularly for SSP warming projections" -- a
    consequence of the correct pairing, not the reason it was chosen.
  Archive: doi.org/10.5281/zenodo.10566646 -- NOT .10566813 (that's
  v1.4.1; verified directly against each record's own `version` field,
  easy digit transposition to get wrong).

FILES (data/, all v1.4.0-consistent, hash/provenance-verified where a
reference hash existed):
  - calibrated_constrained_parameters_v1.4.0.csv (841 members x 46 cols:
    45 sampled parameters + seed)
  - CH4_lifetime_v1.4.0.csv (single shared best-estimate row, methane
    lifetime sensitivity refinements specific to v1.4.0)
  - species_configs_properties_calibration1.4.1.csv (labeled 1.4.1 on
    disk but verified the correct, complete pairing for v1.4.0's
    parameters -- species STRUCTURE, unlike per-config SAMPLED parameter
    values, is a shared "calibration v1.4 family" artifact; every species
    referenced by v1.4.0's parameter columns exists in it, zero missing)
  - volcanic_solar.csv (real solar through 2300, real volcanic through
    2022 -- see below)

841 MEMBERS, NOT 1001: deliberate on fair-calibrate's part. 840 = 2^3 x 3 x
5 x 7 has 32 divisors (verified by direct computation, the most of any
number under 1000 in its class) -- with 841 sorted members (840 gaps
between them), most common quantile positions (halves, thirds, quarters,
fifths, sixths, sevenths, eighths, tenths, twelfths, ...) land exactly on
an actual member's rank rather than needing interpolation. Relevant given
how much percentile calculation this script does.

SEEDS DIFFER BETWEEN ENSEMBLES, DELIBERATELY: the calibrated path uses each
member's own seed column from the parameter file (reproduces the official
fair-calibrate ensemble exactly, matches the documented example); the
Cummins path keeps its original 1355763+399*i scheme entirely unchanged
(required for Check D's regression test to hold). These aren't arbitrarily
different: fair-calibrate's own `04_dump-calibration.py` (fetched at the
v1.4.0 git tag) computes `seed = 1355763 + 399 * valid_all` -- the SAME
formula, applied to posterior-accepted run IDs instead of a sequential loop
index. Since the two ensembles are different populations that can never be
paired against each other anyway (see above), there's no cost to each using
its own native seed source.

SOLAR AND VOLCANIC FORCING (calibrated path) -- the main risk flagged
before implementation, resolved explicitly rather than decided unilaterally:
  - Solar: the calibration's own file (volcanic_solar.csv) covers 1750-2300
    cleanly, no NaN, real cyclical (non-frozen) values throughout -- used
    as-is, with per-config fscale_solar_amplitude and fscale_solar_trend
    (the latter multiplying a trend_shape that ramps 0->1 over 1750-2020
    then holds at 1.0, matching the documented convention from the
    verified v1.1.0-era FaIR tutorial for how this parameter is meant to
    be applied).
  - Volcanic: real IGCC-based historical data in this file runs through
    2022 (verified: matches its Zenodo description "Volcanic forcing time
    series updated to 2022"; non-trivial eruption-driven values through
    2022, e.g. 0.145 W/m2). DECISION (made explicitly by the user, not
    chosen unilaterally): use this real series through 2022, then FLAT
    ZERO from 2023 onward -- matching RCMIP/ssp245's existing convention
    already used by the Cummins path (RCMIP's future volcanic forcing is
    already exactly 0.0 there), so that any difference between the two
    ensembles' output is attributable to the ensemble itself, not to
    differing volcanic treatment. This deliberately does NOT use the
    file's own built-in 2023-2033 linear taper-to-zero (FaIR's own
    documented convention, traced from the verified v1.1.0-era tutorial,
    which uses a 2020-2030 taper against the older, shorter-coverage
    volcanic file) -- that taper is a defensible alternative, rejected
    here specifically for cross-ensemble comparability. Per-config
    fscale_Volcanic is applied on top either way.
  Applied to `baseline_forcing` immediately after it's captured from
  f.fill_from_rcmip(), BEFORE it's broadcast to every batch scenario --
  see CALIBRATED-PATH ONLY block in process_c6_batch(). Check A validates
  the post-override values (not RCMIP's pre-override ones), so it verifies
  what actually gets used under either ensemble.

AVIATION NOx: calibration v1.4.x excludes it entirely (no calibrated
aerosol/ozone parameters reference it, "no aviation ERF effect, for
consistency with WG3" per fair-calibrate's own wiki). Rather than leaving
it on the SSP2-4.5/RCMIP background (which would be inconsistent with the
calibration's own philosophy) or manually zeroing it, it's simply absent
from `properties` entirely when using the calibration's species-configs
file (verified: 'NOx aviation' is not in that file's species index).
FAIR.fill_from_rcmip()'s own source was checked directly to confirm this is
handled gracefully -- it builds its species map from self.species and
explicitly deletes any RCMIP mapping for species not defined via
define_species(), so there is no dangling reference, no error, and no
partial/leftover contribution from this pathway under the calibrated
ensemble. Verified explicitly at runtime too (species input-mode check,
printed once per run).

MEMORY / BATCH SIZE: 841 configs vs 66 is a ~12.7x increase. Major
per-batch state arrays (emissions/concentration/forcing/cumulative/
airborne x specie, plus temperature x layer) are estimated at ~8.4 GB for
BATCH_SIZE=1 under 'calibrated' (this machine has 25.8 GB RAM) -- BATCH_SIZE
is looked up per-ensemble (CONFIGURATION section) rather than being a
single global constant, and the estimate is printed at startup so it's
visible before committing to a run.

WEIGHTS: neither v1.1.0 nor v1.4.0 carries importance weights -- both are
equally-weighted posterior samples from a two-step RMSE + distribution-
fitting constraining process (confirmed: no weight column in either
parameter file; v1.4.0's own description calls it a "posterior," not a
weighted set). No reweighting logic needed anywhere percentiles are
computed in this script, under either ensemble.

STEP 5/6 OUTPUTS: every .png/.svg carries an ENSEMBLE-specific prefix
(OUTPUT_PREFIX = f"ext_{ENSEMBLE}_") so a 'cummins' run and a 'calibrated'
run never overwrite each other. Each run also writes
ext_<ensemble>_summary_stats.csv (long format: policy/metric/period ->
median + 5-95%/16-84% ranges, covering 2100/2200/2300 temperature, peak
warming, decadal rates in the same fixed windows as the bar charts, 1.5/2
degC exceedance at 2100, four key paired policy differences, and the C6
21st-century-peak consistency check). Once BOTH ext_cummins_summary_stats
.csv and ext_calibrated_summary_stats.csv exist on disk (i.e. after running
this script once per ENSEMBLE setting), the STEP 6 section at the very end
of this script's main block automatically produces a console comparison
report plus ensemble_comparison.csv -- skipped gracefully (not an error)
if only one of the two exists yet.
"""

import os as _os_early
import sys as _sys_early
import datetime as _dt

# ============================================================
# PRE-FLIGHT INPUT CHECK -- runs before any heavy import (numpy/pandas/
# matplotlib/fair) or local module import (harmonised_lookup/n2o_arms/
# select_n2o_percentile_pathways/ar6_interpolation), using only the stdlib.
# Point: a missing or stale upload should fail in under a second, with
# EVERY problem named in the first message, not one ImportError/
# FileNotFoundError per fixed-and-resubmitted file several minutes into a
# queued cluster job. See CLUSTER_UPLOAD_LIST.md for how this list was
# derived (the actual import graph + every file path the script opens, not
# memory of what "should" be here).
# ============================================================
_WAE_PROJECT_DIR_EARLY = _os_early.environ.get(
    'WAE_PROJECT_DIR', _os_early.path.dirname(_os_early.path.abspath(__file__)))
try:
    _os_early.chdir(_WAE_PROJECT_DIR_EARLY)
except OSError as _chdir_err:
    print(f"PRE-FLIGHT CHECK FAILED: WAE_PROJECT_DIR ({_WAE_PROJECT_DIR_EARLY!r}) "
          f"does not exist or is not a directory: {_chdir_err!r}")
    _sys_early.exit(1)


def _preflight_count_csv_rows(path):
    """Data-row count (header excluded), pure stdlib -- run before pandas
    is available. None of these files use embedded newlines inside quoted
    fields (AR6-style numeric tables), so a plain line count is exact."""
    with open(path, 'r', newline='') as _fh:
        _n = sum(1 for _ in _fh)
    return max(_n - 1, 0)


# Section A (code) -- N2O_big_cluster_run.py itself is trivially present
# (it's running); these are the local modules it imports, checked here so a
# missing one is reported alongside missing DATA in one message, not as a
# bare ImportError later. select_n2o_percentile_pathways.py and
# ar6_interpolation.py are transitive (imported lazily by
# harmonised_lookup.load_pool()/_scenario_key(), not by this script
# directly for the latter -- see CLUSTER_UPLOAD_LIST.md Section A).
_PREFLIGHT_MODULES = [
    "harmonised_lookup.py",
    "n2o_arms.py",
    "select_n2o_percentile_pathways.py",
    "ar6_interpolation.py",
]

# Section B (data) -- every path opened at runtime by this script or a
# module it imports, per CLUSTER_UPLOAD_LIST.md's import-graph trace.
_PREFLIGHT_DATA_FILES = [
    "infilling_work/infiller_db/1652361598937-ar6_emissions_vetted_infillerdatabase_10.5281-zenodo.6390768.csv",
    "infilling_work/harmonised/infilled_emissions_harmonised.csv",
    "infilling_work/harmonised/infilled_emissions_fgas_harmonised.csv",
    "infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv",
    "infilling_work/harmonised/a4_scenario_inventory.csv",
    "infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv",
    "data/n2o_artifact_exclusions.csv",
    "data/n2o_netzero_t0.csv",
    "data/n2o_netzero_co2_t0.csv",
    "data/calibrated_constrained_parameters_v1.4.0.csv",
    "data/CH4_lifetime_v1.4.0.csv",
    "data/species_configs_properties_calibration1.4.1.csv",
    "data/volcanic_solar.csv",
]

# RCMIP cache staging (see the pooch-cache-staging block below, item 0.5):
# fill_from_rcmip() falls back to a live download if these aren't staged,
# so a missing one is a WARNING, not a fatal pre-flight failure -- whether
# that fallback works depends on whether this compute node has outbound
# network access, which this check can't determine in advance.
_PREFLIGHT_POOCH_FILES = [
    "pooch_cache/pooch/4e0139cb5adff04ce6ccd33237419e53-rcmip-emissions-annual-means-v5-1-0.csv",
    "pooch_cache/pooch/5f5aaae42825c07fae96f2f4f79299d7-rcmip-concentrations-annual-means-v5-1-0.csv",
    "pooch_cache/pooch/59aa61b4caaf17cd39d350c8aa865c34-rcmip-radiative-forcing-annual-means-v5-1-0.csv",
]

# The post-Fix-1 (regenerated, harmonised-pool) t0 files carry 1174
# scenario rows; the stale pre-Fix-1 file Fix 1 replaced carried only 836.
# Uploading that stale file would silently reinstate the exact net-zero-
# anchor undercount Fix 1 removed (C1 net-zero-CO2 reach 53/90 instead of
# 87/90 -- see the Fix 1 report), and every downstream check would still
# pass, since the file is well-formed, just wrong. A floor well clear of
# 836 catches it here, before a single FaIR call.
_T0_MIN_ROWS = 1000
# infilling_work/harmonised/ has THREE scripts that write to the same
# infilled_emissions_hfc_harmonised.csv output path (item1_execute.py,
# task2_execute.py, and task2_execute_v2.py -- the decomposer version, via
# silicone.multiple_infillers.DecomposeCollectionTimeDepRatio). Only the
# decomposer version is correct for this rewrite. The saved CSV carries no
# provenance column, so row count is the only signal that survives to
# disk -- confirmed 2026-09-17 against the file this project currently has.
_HFC_EXPECTED_ROWS = 4047

_preflight_missing = []
_preflight_unreadable = []
_preflight_stale = []
_preflight_ok_lines = []
_preflight_warnings = []

for _rel in _PREFLIGHT_MODULES:
    if not _os_early.path.isfile(_rel):
        _preflight_missing.append(_rel)
    elif not _os_early.access(_rel, _os_early.R_OK):
        _preflight_unreadable.append(_rel)
    else:
        _preflight_ok_lines.append(f"  OK  {_rel}")

for _rel in _PREFLIGHT_DATA_FILES:
    if not _os_early.path.isfile(_rel):
        _preflight_missing.append(_rel)
        continue
    if not _os_early.access(_rel, _os_early.R_OK):
        _preflight_unreadable.append(_rel)
        continue
    _n_rows = _preflight_count_csv_rows(_rel)
    _note = ""
    if _rel in ("data/n2o_netzero_t0.csv", "data/n2o_netzero_co2_t0.csv"):
        if _n_rows < _T0_MIN_ROWS:
            _preflight_stale.append(
                f"{_rel}: {_n_rows} data rows -- looks like the STALE pre-Fix-1 "
                f"file (836-scenario coverage), not the regenerated harmonised-"
                f"pool version (expected >= {_T0_MIN_ROWS}). Uploading this would "
                f"silently reinstate the net-zero-anchor undercount Fix 1 removed."
            )
            continue
        _note = f" (>= {_T0_MIN_ROWS} floor: post-Fix-1 harmonised-pool version, OK)"
    if _rel == "infilling_work/harmonised/infilled_emissions_hfc_harmonised.csv":
        if _n_rows != _HFC_EXPECTED_ROWS:
            _preflight_stale.append(
                f"{_rel}: {_n_rows} data rows, expected exactly {_HFC_EXPECTED_ROWS} -- "
                f"this looks like an item1_execute.py/task2_execute.py (non-decomposer) "
                f"output, not the task2_execute_v2.py DecomposeCollectionTimeDepRatio "
                f"version this rewrite requires."
            )
            continue
        _note = f" (matches expected {_HFC_EXPECTED_ROWS}: decomposer version, OK)"
    _preflight_ok_lines.append(f"  OK  {_rel}  [{_n_rows} data rows]{_note}")

for _rel in _PREFLIGHT_POOCH_FILES:
    if _os_early.path.isfile(_rel) and _os_early.access(_rel, _os_early.R_OK):
        _preflight_ok_lines.append(f"  OK  {_rel}  [staged, no live download needed]")
    else:
        _preflight_warnings.append(
            f"{_rel}: not staged -- fill_from_rcmip() will attempt a live download "
            f"instead (fine if this compute node has network access; if not, stage "
            f"this file under WAE_PROJECT_DIR/pooch_cache/pooch/ before submitting)."
        )

if _preflight_missing or _preflight_unreadable or _preflight_stale:
    print("=" * 70)
    print("PRE-FLIGHT CHECK FAILED -- fix ALL of the following before resubmitting:")
    print("=" * 70)
    if _preflight_missing:
        print(f"\nMISSING ({len(_preflight_missing)}):")
        for _m in _preflight_missing:
            print(f"  - {_m}")
    if _preflight_unreadable:
        print(f"\nNOT READABLE ({len(_preflight_unreadable)}):")
        for _m in _preflight_unreadable:
            print(f"  - {_m}")
    if _preflight_stale:
        print(f"\nWRONG VERSION ({len(_preflight_stale)}):")
        for _m in _preflight_stale:
            print(f"  - {_m}")
    print(f"\nWAE_PROJECT_DIR resolved to: {_WAE_PROJECT_DIR_EARLY}")
    print("=" * 70)
    _sys_early.exit(1)

print("=" * 70)
print(f"PRE-FLIGHT CHECK PASSED -- {len(_PREFLIGHT_MODULES) + len(_PREFLIGHT_DATA_FILES)} "
      f"required inputs present and readable (WAE_PROJECT_DIR={_WAE_PROJECT_DIR_EARLY}):")
for _line in _preflight_ok_lines:
    print(_line)
for _w in _preflight_warnings:
    print(f"  WARN  {_w}")
print("=" * 70)
del _preflight_missing, _preflight_unreadable, _preflight_stale, _preflight_ok_lines, _preflight_warnings

# item 0 / headless-hang fix: the last full production run hung indefinitely
# after FaIR itself finished -- pl.show() blocking on a GUI event loop that
# never resolves in a headless/background context (no display attached).
# 'Agg' is a non-interactive backend that renders straight to file via
# savefig() and has no event loop to block on, so this is the default path.
# Must be set BEFORE `import matplotlib.pyplot`, since the backend is
# locked in at first import. Guarded by an opt-in env var, not a TTY/display
# sniff -- explicit is safer than trying to detect "am I interactive" and
# getting it wrong in some other headless context (cron, CI, a different
# background runner). Set WAE_INTERACTIVE=1 (e.g. in a PyCharm run
# configuration) to keep the previous interactive-plot-window behaviour;
# every pl.show() call below is itself also guarded on this same flag, so
# setting only the backend without the flag would still be safe (savefig
# still runs; show() is skipped) -- both guards exist because Agg alone
# doesn't stop pl.show() from being *called*, just from blocking forever.
WAE_INTERACTIVE = _os_early.environ.get('WAE_INTERACTIVE', '0') == '1'
if not WAE_INTERACTIVE:
    import matplotlib
    matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as pl
import pandas as pd
import gc
import tempfile  # V2: atomic writes (temp file + os.replace), see _atomic_savez_compressed
import matplotlib.colors as mcolors
import xml.etree.ElementTree as ET

from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

# PERCENTILE SWEEP (legacy/raw-space; kept only because Check F's now-dead
# legacy-mode comparison below still references it): corrected AR6 ->
# annual interpolation. NOT used anywhere on the harmonised path in this
# rewrite -- see "HARMONISED SOURCE SWAP" in the module docstring.
import ar6_interpolation as ari

# HARMONISED SOURCE SWAP: the two new modules this rewrite adds.
import harmonised_lookup as hlk
import n2o_arms
import select_n2o_percentile_pathways as snp  # canonical artifact-exclusion loader

import os
# item 4.5: hardcoded absolute path, flagged -- breaks on any machine other
# than the one it was written on (a cluster node, in particular). Overridable
# via WAE_PROJECT_DIR (same launch-override pattern as SCENARIO_CATEGORY/
# GENERATE_FIGURES above), falling back to the original hardcoded local path
# so existing local/interactive use is unaffected.
FOLDERNAME = _os_early.environ.get('WAE_PROJECT_DIR', _os_early.path.dirname(_os_early.path.abspath(__file__)))
os.chdir(FOLDERNAME)

# ------------------------------------------------------------
# Cluster-portability fix: f.fill_from_rcmip() (called every batch, both
# ensembles) fetches 3 RCMIP CSVs via pooch.retrieve() from a remote S3
# URL -- verified directly in fair/io/fill_from.py, the only file in the
# fair package that imports pooch. Left at pooch's own default, this
# resolves to platformdirs.user_cache_dir('pooch'), which depends on
# $HOME/$XDG_CACHE_HOME -- neither of which this script controls, and
# which some cluster/container environments set to their OWN value before
# this script ever runs (confirmed 2026-08-17: a real cluster run showed
# pooch resolving to /tmp/pooch, not the project-relative path an earlier
# version of this fix tried to set via os.environ.setdefault('XDG_CACHE_
# HOME', ...) -- that approach silently lost to a pre-existing value and
# the job tried to download 74 MB on a compute node with no route out,
# and was killed waiting on it).
#
# Fixed more robustly: rather than trying to steer pooch's cache location
# via an environment variable that may already be spoken for, ask pooch
# directly where it WILL look (pooch.os_cache('pooch'), whatever that
# resolves to on this machine) and copy the pre-bundled RCMIP files there
# ourselves, under pooch's own <hash>-<filename> naming, before
# fill_from_rcmip() ever runs. This works regardless of what HOME/XDG_
# CACHE_HOME/container environment quirks are in play, because it doesn't
# depend on redirecting pooch at all -- it just makes sure the file is
# sitting wherever pooch was already going to check. Source files ship
# under WAE_PROJECT_DIR/pooch_cache/pooch/ (see manifest for exact names/
# hashes/sizes) -- this still does NOT avoid needing network access once,
# somewhere, to obtain these 3 files in the first place; it only avoids
# needing it again on every cluster node/job.
try:
    import pooch as _pooch_early
    _pooch_target_dir = _pooch_early.os_cache('pooch')
    _pooch_bundled_dir = _os_early.path.join(FOLDERNAME, 'pooch_cache', 'pooch')
    if _os_early.path.isdir(_pooch_bundled_dir):
        _os_early.makedirs(_pooch_target_dir, exist_ok=True)
        for _fname in _os_early.listdir(_pooch_bundled_dir):
            _src = _os_early.path.join(_pooch_bundled_dir, _fname)
            _dst = _os_early.path.join(_pooch_target_dir, _fname)
            # Compare SIZE, not just existence: a target file can already
            # exist and still be wrong -- e.g. a partial/corrupt download
            # left behind by an earlier run that got killed mid-fetch
            # (confirmed 2026-08-17: exactly this happened on a real
            # cluster run -- a killed prior attempt left a truncated file
            # at the target path, an exists()-only check skipped
            # "replacing" it, and fill_from_rcmip() choked on it and tried
            # to download again). Cheap enough to check every batch
            # without hashing -- a truncated/corrupt file will essentially
            # never coincidentally match the correct file's exact byte
            # size, and size comparison costs nothing next to the 550-
            # timestep FaIR run this precedes.
            _dst_exists = _os_early.path.exists(_dst)
            _needs_copy = (
                not _dst_exists
                or _os_early.path.getsize(_dst) != _os_early.path.getsize(_src)
            )
            if _needs_copy:
                import shutil as _shutil_early
                _reason = "missing" if not _dst_exists else "wrong size (stale/corrupt)"
                _shutil_early.copy2(_src, _dst)
                print(f"[pooch cache staging] copied {_fname} -> {_pooch_target_dir} (target was {_reason})")
    # HARD override, not setdefault: the 2026-08-17 incident described
    # above happened with a setdefault() at this exact line -- the cluster
    # environment already had XDG_CACHE_HOME set (observed resolving to
    # /tmp/pooch), so setdefault() silently did nothing and pooch.os_cache()
    # kept returning the wrong directory for the REST of the run, including
    # every later fill_from_rcmip() call (one per batch). pooch reads
    # XDG_CACHE_HOME at call time (verified directly against the installed
    # pooch/platformdirs source, not assumed), so forcing it here, once,
    # this early -- before any FaIR call -- is sufficient for every later
    # call in this process to resolve consistently to the exact directory
    # this project ships the pre-staged RCMIP files under (WAE_PROJECT_DIR/
    # pooch_cache/pooch/, since platformdirs appends the project name
    # ("pooch") to XDG_CACHE_HOME on Linux). Confirmed 2026-09-17 via
    # CLUSTER_UPLOAD_LIST.md's audit: this was the second of two things the
    # RCMIP cache mechanism needed (the first being that pooch_cache/pooch/
    # didn't exist in this project until that same audit populated it).
    _os_early.environ['XDG_CACHE_HOME'] = _os_early.path.join(FOLDERNAME, 'pooch_cache')
except Exception as _pooch_stage_err:
    print(f"[pooch cache staging] WARNING: could not pre-stage the RCMIP cache "
          f"({_pooch_stage_err!r}) -- fill_from_rcmip() may attempt a live download.")

# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# CLIMATE ENSEMBLE SWITCH -- the one line to change to run either ensemble.
# ------------------------------------------------------------
# 'calibrated': FaIR's calibration v1.4.0 ensemble (841 members, 46 params
#     each) -- constrains carbon cycle, aerosol ERF (ari+aci), ozone, and
#     CH4 lifetime per member, in addition to climate response. Calibrated
#     against RCMIP historical emissions (matching this script's own
#     f.fill_from_rcmip() on ssp245) and constrained to AR6-assessed
#     ECS/TCR ranges. This is the PRIMARY ensemble for this study.
# 'cummins': the original 66-member EBM3-only ensemble (Cummins et al. 2020,
#     fit to abrupt-4xCO2 CMIP6 experiments) -- perturbs climate response
#     only; carbon cycle, aerosol, and ozone parameters are single
#     best-estimate values for every member. Kept as a documented
#     sensitivity run demonstrating robustness to structural model
#     diversity, and as the byte-for-byte regression target proving this
#     refactor didn't change the original script's behavior (Check D).
#
# Everything that depends on the ensemble choice -- config count and
# labels, species-configs source, batch size, seed scheme, solar/volcanic
# handling, output filenames -- branches off this ONE constant. No other
# edit is needed to switch ensembles. The two ensembles are never mixed
# inside a single FAIR object (incompatible populations; see docstring) --
# run this script twice, once per setting, to compare them.
ENSEMBLE = 'calibrated'   # 'calibrated' | 'cummins'

assert ENSEMBLE in ('calibrated', 'cummins'), f"Unknown ENSEMBLE: {ENSEMBLE!r}"

# ------------------------------------------------------------
# N2O SWEEP: five arms, single source of truth (same "derives from this
# constant" contract as the production file -- every dict keyed by policy
# and every list of policy names elsewhere in this file should derive from
# this, though every site was checked and fixed by hand where it didn't,
# not merely assumed to adapt -- see the task report). 'ar6' plays the
# role 'regular' plays elsewhere (the unmodified reference arm) -- named
# 'ar6' here instead since every arm shares the scenario's real CO2/CH4/
# aerosol trajectory, so "regular" would be ambiguous about which species
# is actually varying. See module docstring "THE FIVE ARMS" for what each
# one does; the N2O fill for each lives in POLICY 1-5 in process_c6_batch.
# ------------------------------------------------------------
# PERCENTILE SWEEP: 10 arms. The three kept from the original five are
# 'ar6' (unmodified reference), 'zero_N2O' and '2026_frozen'. The two
# invented arms ('ambitious_mitigation', 'increasing') are DROPPED and
# replaced by seven empirical percentile arms built by
# select_n2o_percentile_pathways.py.
#
# Nothing from the dropped arms is inherited. In particular there is no
# N2O_GROWTH_RATE, no N2O_PATHWAY_MODE, no N2O_ABSOLUTE_ANCHOR and no
# division by an 11.0-valued CSV anchor anywhere in this file: the
# percentile CSV is ALREADY fractional (exactly 1.0 at 2026.5 by
# construction, asserted at load), so its columns are applied as-is.
N2O_PERCENTILES = [5, 10, 25, 50, 75, 90, 95]
PCT_POLICIES = [f'pct{p:02d}' for p in N2O_PERCENTILES]

# HARMONISED SOURCE SWAP / THE 23 ARMS (manifest Part 4 step 8, "close the
# gap"): ALL_POLICIES now comes from n2o_arms.py's canonical 23-arm list,
# not a hand-built 10-arm list. n2o_arms.arm_list() is the single source of
# truth for arm names/order/family -- see that module for the full table
# and the sign-trap note on grid_2026_minus25/minus50.
ALL_POLICIES = n2o_arms.ALL_ARM_NAMES
assert len(ALL_POLICIES) == 23, f"expected 23 arms, got {len(ALL_POLICIES)}: {ALL_POLICIES}"

# ------------------------------------------------------------
# Empirical N2O percentile pathways (PERCENTILE SWEEP only).
# ------------------------------------------------------------
# data/n2o_percentile_pathways.csv: year + one column per percentile, at .5
# timepoints 2026.5-2304.5 (same annual/.5 convention as this pipeline's own
# AR6 timeseries). Values are FRACTIONAL multipliers of each scenario's own
# N2O at 2026.5 -- NOT absolute Mt/yr, unlike the n2o_pathways_fair.csv the
# dropped arms used. Each column is the mean normalised trajectory of the AR6
# scenarios within +/-2 ambition-percentile points of that target; see
# select_n2o_percentile_pathways.py for the ranking metric and band rationale.
#
# Applied as:   N2O_arm(t) = pathway_fraction(t) * scenario_N2O(2026.5)
# with pathway_fraction read straight from the column. No renormalisation.
#
# HARMONISED SOURCE SWAP (manifest Part 4 step 8): points at the
# HARMONISED-space percentile file a6_percentile_arms.py already built,
# NOT the raw-space data/n2o_percentile_pathways.csv every prior version of
# this script read. That connection did not exist before this rewrite --
# the raw-space file is left untouched (not overwritten) so the
# raw-vs-harmonised comparison the manifest calls for stays possible.
_N2O_PCT_CSV_PATH = "infilling_work/harmonised/a6_n2o_percentile_pathways_harmonised.csv"
_N2O_PCT_CSV = pd.read_csv(_N2O_PCT_CSV_PATH)
_n2o_pct_years = _N2O_PCT_CSV["year"].to_numpy(dtype=float)
_missing_pct_cols = [c for c in PCT_POLICIES if c not in _N2O_PCT_CSV.columns]
assert not _missing_pct_cols, (
    f"{_N2O_PCT_CSV_PATH} is missing column(s) {_missing_pct_cols}; "
    f"has {list(_N2O_PCT_CSV.columns)}. Re-run select_n2o_percentile_pathways.py.")
_n2o_pct_frac = {c: _N2O_PCT_CSV[c].to_numpy(dtype=float) for c in PCT_POLICIES}

# The CSV is already fractional. Assert it rather than trusting it: a column
# that is not 1.0 at 2026.5 would silently rescale that arm's entire
# trajectory and produce a discontinuity at policy start.
_i_pct_2026_5 = int(np.argmin(np.abs(_n2o_pct_years - 2026.5)))
for _c in PCT_POLICIES:
    _v0 = float(_n2o_pct_frac[_c][_i_pct_2026_5])
    assert abs(_v0 - 1.0) < 1e-9, (
        f"{_N2O_PCT_CSV_PATH}: column {_c} is {_v0!r} at 2026.5, expected exactly 1.0. "
        "These columns must be FRACTIONAL multipliers, not absolute Mt N2O/yr.")
assert abs(_n2o_pct_years[0] - 2026.5) < 1e-9 and abs(_n2o_pct_years[-1] - 2304.5) < 1e-9, (
    f"{_N2O_PCT_CSV_PATH}: year span is "
    f"{_n2o_pct_years[0]}-{_n2o_pct_years[-1]}, expected 2026.5-2304.5")
assert np.allclose(np.diff(_n2o_pct_years), 1.0), f"{_N2O_PCT_CSV_PATH}: years not annual"

# Ordering sanity, on the INTEGRAL of the fractional pathway over
# 2026.5-2100.5 -- deliberately NOT the 2100 endpoint. The pathways are
# ranked by cumulative burden, which constrains the integral but not the
# endpoint, so an endpoint test is not a valid check of the sign convention
# and can fail on correctly-ordered pathways. A failure here means the
# ambition/metric sign convention got inverted upstream.
_pct_win = (_n2o_pct_years >= 2026.5 - 1e-6) & (_n2o_pct_years <= 2100.5 + 1e-6)
_trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # np>=2.0 renamed trapz
_pct_integrals = {c: float(_trapz_fn(_n2o_pct_frac[c][_pct_win], _n2o_pct_years[_pct_win]))
                  for c in PCT_POLICIES}
_pct_int_seq = [_pct_integrals[c] for c in PCT_POLICIES]
assert all(b < a for a, b in zip(_pct_int_seq, _pct_int_seq[1:])), (
    "N2O percentile pathways are not strictly decreasing in cumulative burden "
    f"with rising ambition: {_pct_integrals}. The sign convention is inverted "
    "(higher ambition percentile must mean LOWER integral). Abort.")

print(f"\nLoaded {_N2O_PCT_CSV_PATH}: {len(_N2O_PCT_CSV)} rows, "
      f"years {_n2o_pct_years.min():.1f}-{_n2o_pct_years.max():.1f}, "
      f"columns {PCT_POLICIES}.")
print("  fractional values already normalised to 1.0 at 2026.5 (asserted); "
      "applied as-is, never re-normalised.")
print("  frac(2100.5) by arm: "
      + ", ".join(f"{c}={_n2o_pct_frac[c][int(np.argmin(np.abs(_n2o_pct_years - 2100.5)))]:.3f}"
                  for c in PCT_POLICIES))
print("  integral 2026.5-2100.5 (strictly decreasing with ambition -- asserted): "
      + ", ".join(f"{c}={_pct_integrals[c]:.2f}" for c in PCT_POLICIES))

# ------------------------------------------------------------
# Negative-CO2 post-2100 handling. Originally AFOLU_POST2100 (item 3),
# which only ever clipped the CO2 AFOLU specie. Replaced 2026-08-14: the
# C3 diagnostic showed only 36/162 (~22%) of Regular's net-negative C3
# scenarios are AFOLU-negative-only -- 123 also have a negative non-AFOLU
# share (the physical objection, that neither land carbon uptake nor
# engineered removal sustains its 2100 rate for 200 further years, applies
# identically regardless of which channel the negative number sits in), and
# 3 are non-AFOLU-negative-only. An AFOLU-only rule addressed about a fifth
# of the problem.
#
# 'freeze'      -- original behaviour: freeze 2099.5 values as-is,
#                  negatives included, in both channels. Retained as a
#                  sensitivity.
# 'clip_afolu'  -- clip negative CO2 AFOLU to zero before freezing forward
#                  from 2100; non-AFOLU channel freezes as-is. The
#                  previously-implemented 'clip' behaviour, retained as a
#                  sensitivity, not as the default.
# 'clip_all'    -- clip negatives to zero in BOTH channels (CO2 FFI and
#                  CO2 AFOLU) before freezing forward from 2100. FINAL
#                  DECISION (2026-08-17), not provisional: the three-way
#                  comparison (stratified C6/C3 subsamples) showed
#                  'clip_afolu' alone captures only ~65% of the effect for
#                  Regular/Only CO2/CO2+SO2, and 0% for Only Fossil, where
#                  it's a structural no-op (Only Fossil's AFOLU channel is
#                  always exactly 0, so an AFOLU-only clip can never reach
#                  its negativity, which lives entirely in the non-AFOLU
#                  channel). Restricting the clip to one channel is also
#                  inconsistent with the reason the two-channel partition
#                  exists in the first place -- it was built specifically
#                  so no CO2 mass falls between the channels, and an
#                  AFOLU-only clip reintroduces exactly that kind of gap
#                  for the channel it ignores.
# Positive values are frozen as normal under all three settings.
#
# Under the two-channel partition (see block above scen_regular's
# definition in process_c6_batch), every CO2-carrying policy fills from
# co2_afolu_ts and/or co2_non_afolu_ts, so this flag can reach the
# negativity wherever it actually sits -- not just in the specie some
# policies happen to route it through. Policies where a channel is already
# zero are unaffected by construction (Only Fossil's AFOLU; Zero CO2's and
# Zero CO2 frozen-non-CO2's both) -- verified, not assumed, alongside the
# implementation below.
# ------------------------------------------------------------
# HARMONISED SOURCE SWAP (manifest Part 9): changed from 'clip_all' to
# 'freeze' on this path, per the rewrite decision -- stop clipping
# post-2100 negative CO2 and hold 2100 values (negative included) constant
# instead. Exact valid option name: 'freeze' (one of the three already
# implemented below; no new code needed, only this constant changes).
NEGATIVE_CO2_POST2100 = 'freeze'   # 'freeze' | 'clip_afolu' | 'clip_all'
assert NEGATIVE_CO2_POST2100 in ('freeze', 'clip_afolu', 'clip_all'), \
    f"Unknown NEGATIVE_CO2_POST2100: {NEGATIVE_CO2_POST2100!r}"

# ------------------------------------------------------------
# Scenario category (item 4.1: selectable at launch, not by editing this
# file). AR6 WGIII runs C1 (1.5 degC no/limited overshoot) through C8
# (exceeds 4 degC); C6 = "limit warming to 3 degC (>50%)" (77 scenarios
# pass the completeness filter), C3 = "limit warming to 2 degC (>67%)"
# (213 scenarios). All species are extracted LIVE from the raw AR6
# database (data/AR6_Scenarios_Database_World_v1.1.csv), keyed on this
# category, via _interpolate_like_pipeline() -- see LOAD C6/C3 EMISSIONS
# DATA section below for the category filter and the regression check
# proving live extraction reproduces the old pre-made-CSV numbers for C6
# exactly.
#
# A cluster sweep needs to run all eight categories as separate job-array
# tasks (see module docstring "CLUSTER SWEEP" section), so this can't be a
# plain hardcoded constant -- resolved at import time from, in priority
# order: a `--category` CLI arg, the WAE_SCENARIO_CATEGORY env var, then
# the hardcoded fallback below. A manual sys.argv scan rather than
# argparse: argparse calls sys.exit() on unrecognized/malformed args,
# which would break `import wholesale_allc6_extension` from anything that
# has unrelated argv content (a REPL, a test runner, another script).
# ------------------------------------------------------------
def _resolve_launch_override(cli_flag, env_var):
    """Priority: `--flag value` / `--flag=value` in sys.argv, then env_var,
    then None (caller supplies the hardcoded default)."""
    for _i, _arg in enumerate(_sys_early.argv):
        if _arg == cli_flag and _i + 1 < len(_sys_early.argv):
            return _sys_early.argv[_i + 1]
        if _arg.startswith(cli_flag + '='):
            return _arg.split('=', 1)[1]
    return _os_early.environ.get(env_var)


_category_override = _resolve_launch_override('--category', 'WAE_SCENARIO_CATEGORY')
SCENARIO_CATEGORY = _category_override if _category_override else 'C6'   # 'C1'..'C8'
assert SCENARIO_CATEGORY in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8'), \
    f"Unknown SCENARIO_CATEGORY: {SCENARIO_CATEGORY!r}"

# ------------------------------------------------------------
# Figure generation (item 4.4: separate the sweep from figure generation).
# The sweep's job is raw output + summary statistics; figures are
# post-processing, generated locally afterwards from the saved .npz files
# (see figure_b_c3_vs_c6.py for the pattern -- a figure script that only
# loads raw_output/*.npz, no FaIR dependency). Defaults to True for
# interactive/local use (unchanged behaviour); the sweep launch should
# pass --no-figures or set WAE_GENERATE_FIGURES=0. Skipping figures also
# removes the exact failure mode that hung the last run (pl.show()) from
# the critical path entirely, on top of Part 0's Agg-backend fix.
# ------------------------------------------------------------
_figures_override = _resolve_launch_override('--figures', 'WAE_GENERATE_FIGURES')
if _sys_early.argv.count('--no-figures'):
    _figures_override = '0'
GENERATE_FIGURES = (_figures_override not in ('0', 'false', 'False')) if _figures_override is not None else True

# ------------------------------------------------------------
# Batch size: ensemble-dependent. See the memory estimate printed at
# startup (derived from n_timebounds x n_scenarios x n_configs x n_species
# x 8 bytes x ~5 major state arrays, per the docstring). Cummins keeps its
# original value unchanged -- required for Check D's regression test to
# hold, since batch composition affects nothing about per-batch results,
# but changing it isn't necessary and this keeps the Cummins path a
# minimal-diff twin of the original extension script.
# ------------------------------------------------------------
BATCH_SIZE = {
    'cummins': 5,      # unchanged from before this refactor
    'calibrated': 1,   # 841 configs vs 66 (~12.7x); even 1 C6 scenario's
                        # worth of scenarios (7, incl. ssp245 baseline) x
                        # 841 configs is ~8.4 GB in major state arrays alone
                        # -- see the printed memory estimate at startup.
}[ENSEMBLE]
MEMORY_EFFICIENT = True

# PERCENTILE SWEEP: prefix "n2opct_" so this file's output can never collide
# with the production sweep's ("ext_"), the ch4n2o sweep's ("ch4n2o_") or --
# critically -- the 5-arm N2O sweep's ("n2o_"), whose raw_output/ files this
# run must not overwrite: they are the input select_n2o_percentile_pathways.py
# ranks on. The category suffix is UNCONDITIONAL (every
# category, including C6, is tagged) -- fixing the original's `'' if
# SCENARIO_CATEGORY == 'C6' else ...` bug, which left C6 output untagged
# and required manual renaming after the last cluster sweep. Per task
# instructions this fix is applied HERE ONLY -- wholesale_allc6_extension.py's
# own _cat_suffix is untouched (confirmed via md5 before/after, see report).
_cat_suffix = f'{SCENARIO_CATEGORY}_'
_negco2_suffix = '' if NEGATIVE_CO2_POST2100 == 'clip_all' else f'{NEGATIVE_CO2_POST2100}_'
# HARMONISED SOURCE SWAP (manifest Part 9): "harm_" component added so this
# run's output can never collide with or be mistaken for any raw-space
# run's (n2opct_/ext_/ch4n2o_/n2o_) -- distinct emissions source, distinct
# arm set, must not share a prefix with any of them.
OUTPUT_PREFIX = f"n2opct_harm_{ENSEMBLE}_{_cat_suffix}{_negco2_suffix}"

# The model runs to 2300 (see docstring), but temperature-panel line plots
# and exceedance-probability insets only DISPLAY through this year -- the
# 2200-2300 century exists to verify stabilization holds, not to be shown.
# Decadal bar charts are the deliberate exception (they show all periods
# through 2300 regardless of this constant), since that's precisely where
# the extension's evidence lives. Change this one constant to adjust every
# plot's horizon at once.
PLOT_END_YEAR = 2200

# ── Decadal periods shared across all figures AND the statistical-analysis
# section further down (both the plateau/deceleration tests and the
# per-policy summary-stats decadal rates use this same binning) --
# module-level so it's bound whether or not GENERATE_FIGURES is True. ──
# Labels are explicit start-end ranges (unchanged approach from
# complete_wholesale_allC6.py). Extended for the post-2100 run: the
# former final bin (2095-2100, only 5 years, flagged with an asterisk
# because the original run was truncated there) is now a full 10-year
# bin (2095-2105) -- the truncation no longer exists, so the asterisk
# and its footnote are removed entirely. 2105 onward uses 25-year bins
# through 2300 rather than continuing at 10-year resolution, which
# would mean 20+ bars per panel -- unreadable. The tiling below is
# deliberately non-overlapping and lands exactly on 2300 (the run's
# true end): 2105 -> 2300 is 195 years, which doesn't divide evenly by
# 25, so the final bin is 20 years (2280-2300) rather than 25, instead
# of leaving a gap or overlapping the preceding 10-year bin. Post-2100
# labels use full 4-digit years (rather than the apostrophe shorthand
# used pre-2100) since two-digit shorthand would be ambiguous once
# bins cross a century boundary (e.g. 2105-2130 and 2205-2230 would
# otherwise both read "'05-'30").
decadal_periods = [
    (2015, 2025, "'15-'25"),
    (2025, 2035, "'25-'35"),
    (2035, 2045, "'35-'45"),
    (2045, 2055, "'45-'55"),
    (2055, 2065, "'55-'65"),
    (2065, 2075, "'65-'75"),
    (2075, 2085, "'75-'85"),
    (2085, 2095, "'85-'95"),
    (2095, 2105, "'95-'05"),
    (2105, 2130, "2105-30"),
    (2130, 2155, "2130-55"),
    (2155, 2180, "2155-80"),
    (2180, 2205, "2180-05"),
    (2205, 2230, "2205-30"),
    (2230, 2255, "2230-55"),
    (2255, 2280, "2255-80"),
    (2280, 2300, "2280-00"),
]

# When True, before the main run, processes the FIRST BATCH ONLY twice --
# once with the time axis ending at 2100, once at 2300 -- and asserts the
# resulting arrays are EXACTLY identical over the shared 1750-2100 range.
# See Check D in the docstring for why this must hold exactly. Leave this
# on by default; it's cheap (one extra small-batch run) relative to the
# full 77-scenario pipeline, and it's the check that catches the most
# dangerous failure mode (the extension silently altering pre-2100 results).
# Applies under EITHER ensemble setting -- the invariant it tests (freezing
# forward can't change pre-2100 results) doesn't depend on which climate
# ensemble is active.
RUN_REGRESSION_CHECK = True

# ------------------------------------------------------------
# Climate ensemble data, branched on ENSEMBLE. Both branches' files are
# loaded unconditionally at import time in earlier drafts of this switch;
# gated behind ENSEMBLE here instead, so an environment missing one
# ensemble's data files (e.g. a fresh checkout with only the Cummins CSV)
# doesn't fail just from importing this module in the other mode.
# ------------------------------------------------------------
if ENSEMBLE == 'cummins':
    # EBM3 climate configs -- used inside process_c6_batch() to build the
    # per-config ocean_heat_capacity/kappa/epsilon/gamma climate ensemble.
    # Unchanged from before this refactor.
    df_climate = pd.read_csv("data/4xCO2_cummins_ebm3.csv")

else:  # 'calibrated'
    # ------------------------------------------------------------
    # Calibration v1.4.0 ("AR6-updated_no-contrails") -- NOT v1.1.0, NOT
    # v1.4.1. See docstring for the full version-selection evidence trail.
    # In short: v1.4.0 is calibrated against RCMIP historical emissions
    # (matching this script's own f.fill_from_rcmip() on ssp245); v1.4.1
    # ("all-2022") is calibrated against a different, non-RCMIP historical
    # emissions dataset (GCP/PRIMAP-Hist/GFED/CEDS through 2022) and
    # explicitly warns that pairing it with the wrong emissions is
    # "critical" to avoid. Archive: doi.org/10.5281/zenodo.10566646
    # (NOT .10566813, which is v1.4.1 -- easy digit transposition to get
    # wrong; verified directly against Zenodo's own `version` field for
    # each record, 2026-08-12).
    #
    # 841 members (not 1001 -- that was v1.1.0, the wrong calibration for
    # this pairing, built against in an earlier draft of this switch and
    # corrected before use). 841 is a deliberate choice by the fair-
    # calibrate team: 840 = 2^3 x 3 x 5 x 7 has 32 divisors (verified by
    # direct computation), the most of any number under 1000 in its
    # class -- with 841 sorted members (840 gaps between them), many
    # common quantile positions (halves, thirds, quarters, fifths,
    # sixths, sevenths, eighths, tenths, twelfths, ...) land exactly on an
    # actual member's rank rather than requiring interpolation between
    # two. Relevant here given how much percentile calculation this
    # script does.
    df_calibrated = pd.read_csv(
        "data/calibrated_constrained_parameters_v1.4.0.csv", index_col=0
    )

    # Small supplementary file (single "historical_best" row, NOT
    # per-config -- these are best-estimate refinements shared by every
    # ensemble member, not sampled/constrained parameters): CH4 lifetime's
    # chemical sensitivity to CH4/N2O/NOx/VOC/halocarbons ("HC" column)
    # and its temperature sensitivity, specific to the v1.4.0 methane
    # lifetime recalibration. Differs from the shared species-configs
    # file's own defaults (e.g. CH4 self-sensitivity 0.000254 here vs
    # 0.000167 in the species file) -- verified by direct comparison,
    # 2026-08-12 -- so it's applied as an override, not redundant with the
    # species file. The "base" column's exact target parameter isn't
    # confidently identified from available documentation (unlike the
    # other six columns, which map cleanly onto species that actually have
    # ch4_lifetime_chemical_sensitivity/lifetime_temperature_sensitivity
    # populated in the species-configs file); "base" is deliberately NOT
    # applied rather than guessed at, flagged here for anyone revisiting.
    _ch4_lifetime_v140 = pd.read_csv(
        "data/CH4_lifetime_v1.4.0.csv", index_col=0
    ).loc["historical_best"]

    # Species-configs source. This is v1.4.1-labeled on disk but verified
    # 2026-08-12 to be the correct, complete pairing for v1.4.0's
    # parameters: species STRUCTURE (lifetimes, partition fractions,
    # molecular weights) is a "calibration v1.4 family" artifact shared
    # across the 1.4.x sub-versions; only the per-config SAMPLED parameter
    # values (in calibrated_constrained_parameters_v1.4.0.csv above) differ
    # by which historical emissions dataset constrained them. Confirmed
    # every species referenced by the v1.4.0 parameter file's column names
    # (all ari_/o3_/aci_/fscale_ targets, all 40 halogenated gases) exists
    # in this file -- zero missing. fair-calibrate's own per-version
    # pipeline (04_dump-calibration.py, fetched at the v1.4.0 git tag)
    # confirms species-configs files are never a per-sub-version output of
    # that pipeline, consistent with them being shared.
    CALIBRATED_SPECIES_FILE = "data/species_configs_properties_calibration1.4.1.csv"

    # All 40 halogenated gases share one forcing_scale factor
    # (fscale_minorGHG) in the v1.4.0 parameter file -- verified all 40
    # exist in CALIBRATED_SPECIES_FILE's index, 2026-08-12.
    _HALOGENATED_GASES = [
        "CFC-11", "CFC-12", "CFC-113", "CFC-114", "CFC-115",
        "HCFC-22", "HCFC-141b", "HCFC-142b",
        "CCl4", "CHCl3", "CH2Cl2", "CH3Cl", "CH3CCl3", "CH3Br",
        "Halon-1211", "Halon-1301", "Halon-2402",
        "CF4", "C2F6", "C3F8", "c-C4F8", "C4F10", "C5F12", "C6F14", "C7F16", "C8F18",
        "NF3", "SF6", "SO2F2",
        "HFC-125", "HFC-134a", "HFC-143a", "HFC-152a", "HFC-227ea", "HFC-23",
        "HFC-236fa", "HFC-245fa", "HFC-32", "HFC-365mfc", "HFC-4310mee",
    ]

    # ------------------------------------------------------------
    # Solar and volcanic forcing (see docstring "SOLAR AND VOLCANIC
    # FORCING" section for the full decision trail). Built once here,
    # scenario-independent (verified: all 7 scenario rows in this file are
    # identical for both Volcanic and Solar); per-config scale factors
    # (fscale_Volcanic, fscale_solar_amplitude, fscale_solar_trend) are
    # applied inside process_c6_batch(), where the actual config axis for
    # this run is available.
    # ------------------------------------------------------------
    _volcanic_solar_raw = pd.read_csv("data/volcanic_solar.csv")
    _vs_year_cols = [
        c for c in _volcanic_solar_raw.columns
        if c not in ("Scenario", "Variable", "Region", "Unit")
    ]
    _volc_row_raw = _volcanic_solar_raw.loc[
        _volcanic_solar_raw["Variable"] == "Volcanic"
    ].iloc[0]
    _solar_row_raw = _volcanic_solar_raw.loc[
        _volcanic_solar_raw["Variable"] == "Solar"
    ].iloc[0]

    # Real IGCC-based historical volcanic data in this file runs through
    # 2022 (verified 2026-08-12: matches the Zenodo description "Volcanic
    # forcing time series updated to 2022"; values are non-trivial/
    # eruption-driven through 2022, e.g. 0.145 W/m2, before the file's OWN
    # built-in taper begins). Decision (made explicitly by the user,
    # 2026-08-12, not chosen unilaterally): use this real historical
    # series through 2022, then FLAT ZERO from 2023 onward -- matching
    # RCMIP/ssp245's existing convention already used for the Cummins path
    # (RCMIP's future volcanic forcing is already exactly 0.0), so any
    # difference between the two ensembles' output is attributable to the
    # ensemble itself, not to differing volcanic treatment. This
    # deliberately does NOT use the file's own built-in 2023-2033 linear
    # taper-to-zero (FaIR's own documented convention, traced from the
    # v1.1.0-era tutorial) -- that taper is a defensible alternative,
    # rejected here specifically for cross-ensemble comparability; see
    # docstring for the full reasoning.
    _CALIBRATED_VOLCANIC_LAST_REAL_YEAR = 2022

    _volcanic_by_year = {}
    _solar_by_year = {}
    for _yc in _vs_year_cols:
        _y = int(_yc)
        _solar_by_year[_y] = float(_solar_row_raw[_yc])
        _volcanic_by_year[_y] = (
            float(_volc_row_raw[_yc]) if _y <= _CALIBRATED_VOLCANIC_LAST_REAL_YEAR else 0.0
        )

    def _calibrated_volcanic_solar_base(year_array):
        """
        Scenario- and config-independent base series for Volcanic and Solar,
        plus the solar secular-trend ramp shape, aligned to year_array (any
        subset of 1750-2300). Per-config scale factors (fscale_Volcanic,
        fscale_solar_amplitude, fscale_solar_trend) are applied by the
        caller, not here -- this function has no knowledge of `configs`.

        trend_shape ramps linearly from 0 (1750) to 1 (2020), then holds at
        1.0 through 2300 -- matching the documented convention from the
        verified v1.1.0-era FaIR tutorial (the ramp represents the
        solar_trend secular-trend parameter phasing in over the historical
        record rather than being applied at full strength from 1750). Kept
        at the same 1750-2020 ramp window as that precedent since it
        describes how the file's OWN solar_trend parameter was calibrated
        to be applied, not a new judgment call about the volcanic cutoff
        year (which is a separate, explicit decision above).
        """
        year_array = np.asarray(year_array)
        volc = np.array([_volcanic_by_year.get(int(y), 0.0) for y in year_array])
        solar = np.array([_solar_by_year.get(int(y), 0.0) for y in year_array])
        trend = np.ones(len(year_array))
        ramp_mask = year_array < 2020
        trend[ramp_mask] = (year_array[ramp_mask] - 1750) / (2020 - 1750)
        return volc, solar, trend

# ------------------------------------------------------------
# MEMORY ESTIMATE (printed at startup, per ensemble)
# ------------------------------------------------------------
# Major per-batch state arrays with a (time, scenario, config, specie)
# shape -- emissions, concentration, forcing, cumulative_emissions,
# airborne_emissions (5 arrays) -- plus temperature, which uses a (time,
# scenario, config, layer=3) shape instead of specie. n_species=64 for
# both ensembles (species-configs files for cummins' default AR6 set and
# calibration v1.4's set are both 64/61-ish; use the larger, 64, as a
# conservative estimate). n_scenarios per batch = len(ALL_POLICIES) (5 --
# N2O SWEEP's five arms, vs. the production file's 7) x BATCH_SIZE C6/C3
# scenarios + 1 ssp245 baseline.
_N_CONFIGS = {'cummins': 66, 'calibrated': 841}[ENSEMBLE]
_N_TIMEBOUNDS_FULL = 551  # 1750-2300 inclusive, yearly
_N_SPECIES_EST = 64
_n_scenarios_per_batch = len(ALL_POLICIES) * BATCH_SIZE + 1
_specie_array_bytes = (
    _N_TIMEBOUNDS_FULL * _n_scenarios_per_batch * _N_CONFIGS * _N_SPECIES_EST * 8 * 5
)
_temp_array_bytes = _N_TIMEBOUNDS_FULL * _n_scenarios_per_batch * _N_CONFIGS * 3 * 8
_estimated_peak_gb = (_specie_array_bytes + _temp_array_bytes) / 1e9
print(f"\nMemory estimate for ENSEMBLE={ENSEMBLE!r}, BATCH_SIZE={BATCH_SIZE}, "
      f"{_N_CONFIGS} configs:")
print(f"  ~{_estimated_peak_gb:.2f} GB for major per-batch state arrays "
      f"(emissions/concentration/forcing/cumulative/airborne x specie, "
      f"plus temperature x layer). Does not include Python/numpy/xarray "
      f"overhead, intermediate copies during fill(), or the accumulating "
      f"all_results lists -- treat as a lower bound, not a hard ceiling.")

# ============================================================
# LOAD C6/C3 EMISSIONS DATA -- HARMONISED SOURCE SWAP (manifest Part 1 S1,
# Part 3.1, Part 3.4). Replaces the raw-AR6 live-extraction +
# ar6_interpolation.py interpolation + common_scenarios completeness
# filter with harmonised_lookup.load_pool(), which already IS the
# completeness filter (a4_scenario_inventory.csv's has_usable_co2_lead
# gate) plus the artifact exclusion (data/n2o_artifact_exclusions.csv, via
# select_n2o_percentile_pathways.load_artifact_exclusions() -- imported,
# not re-derived, per manifest Part 5).
#
# CHECK F (legacy-mode raw-AR6-extraction-vs-premade-CSV comparison) does
# not apply on this path -- there is no raw-AR6 extraction to check
# against a decade-anchored premade CSV. It is not run here. In its place:
# the 2015-join continuity assertion below (ASSERT 2015 JOIN CONTINUITY).
#
# The raw-AR6 loading code this replaced (ar6_interpolation-based
# _interpolate_like_pipeline, common_scenarios, filter_to_common, CHECK F)
# is NOT reproduced here even in unreachable form -- unlike the gap-fill
# block further down (kept present-but-unreachable per instruction), this
# entire section is a genuine replacement, not a bypass: the untouched
# original N2O_percentile_exploration.py is the full record of the
# raw-space version.
# ============================================================
print(f"Loading {SCENARIO_CATEGORY} emissions data (harmonised source, via harmonised_lookup.load_pool)...")

_harm_pool = hlk.load_pool(SCENARIO_CATEGORY)

# Smoke-test-only override, no production use: pick a specific scenario by
# "Model|Scenario" so the required smoke test can target one that reaches
# BOTH net-zero anchors (exercising all 20 non-anchor-dependent + anchor
# arms), rather than whichever scenario happens to sort first.
_target_scenario_override = _resolve_launch_override('--target-scenario', 'WAE_TARGET_SCENARIO')
if _target_scenario_override is not None:
    _t_model, _t_scenario = _target_scenario_override.split("|", 1)
    _harm_pool = _harm_pool[(_harm_pool.Model == _t_model) & (_harm_pool.Scenario == _t_scenario)].reset_index(drop=True)
    assert len(_harm_pool) == 1, (
        f"--target-scenario {_target_scenario_override!r} matched {len(_harm_pool)} rows in the "
        f"{SCENARIO_CATEGORY} pool, expected exactly 1 (smoke-test use only).")
    print(f"  WAE_TARGET_SCENARIO override active: restricted to {_target_scenario_override!r} only.")
n_c6_scenarios = len(_harm_pool)
print(f"  Using {n_c6_scenarios} usable harmonised-space {SCENARIO_CATEGORY} scenarios "
      f"(has_usable_co2_lead AND Category={SCENARIO_CATEGORY!r}, minus artifact exclusions)")

# ------------------------------------------------------------
# INTERPOLATION BYPASS + YEAR CONVENTION ASSERTION (manifest Part 3.3).
# The harmonised file is already annual 2015-2100 -- ar6_interpolation.py
# is not called for harmonised species anywhere in this rewrite. Year
# column Y maps to FaIR timepoint Y+0.5 (matches
# a8_concentration_and_temperature.py / item2_ch4_attribution.py's own
# convention). Asserted here, once, against a real species/scenario before
# any FaIR run: harmonised_lookup.get_species_series() returns (years,
# values) on the harmonised file's own integer-year index; the +0.5 shift
# is applied at the fill() call sites inside process_c6_batch(), not here
# -- this assertion just proves the two conventions actually line up for
# a real row, so a systematic off-by-one can't hide inside the shift logic.
# ------------------------------------------------------------
_assert_m, _assert_s = _harm_pool.iloc[0].Model, _harm_pool.iloc[0].Scenario
_assert_years, _assert_vals = hlk.get_species_series(_assert_m, _assert_s, "N2O", 2015, 2017)
assert list(_assert_years) == [2015.0, 2016.0, 2017.0], (
    f"year+0.5 assertion: expected integer years [2015,2016,2017] from "
    f"get_species_series, got {list(_assert_years)}")
print(f"  ASSERT_YEAR_HALF_YEAR: {_assert_m} | {_assert_s} N2O year-column 2015 "
      f"({_assert_vals[0]:.4f} Mt/yr) maps to FaIR timepoint 2015.5 at the fill() call site "
      f"(a8/item2 convention, not ar6_interpolation.py's literal-integer-year convention).")

# ------------------------------------------------------------
# ASSERT 2015 JOIN CONTINUITY (manifest Part 3, this rewrite's decision to
# remove the gap-fill -- see "GAP-FILL REMOVED" note further down). The
# harmonised file's 2015 value must be continuous with fill_from_rcmip()'s
# own value at the join, for every species this rewrite fills, not just
# the ones previously spot-checked in a1_join_continuity.py. Checked once
# here (module level, before any batch runs) using a throwaway single-config
# FAIR object -- NOT a real simulation, just a data read via
# f.fill_from_rcmip(), matching a1_join_continuity.py's own pattern.
# ------------------------------------------------------------
def _assert_2015_join_continuity(pool_row):
    _f_probe = FAIR()
    _f_probe.define_time(1750, 2020, 1)
    _f_probe.define_configs(["_join_check"])
    _species_probe, _properties_probe = read_properties()
    _f_probe.define_species(_species_probe, _properties_probe)
    _f_probe.define_scenarios(["ssp245"])
    _f_probe.allocate()
    _f_probe.fill_from_rcmip()
    _tp_probe = np.asarray(_f_probe.timepoints)
    _i2015 = int(np.argmin(np.abs(_tp_probe - 2015.5)))
    _probe_species = {
        "CO2 FFI": "CO2 FFI", "CO2 AFOLU": "CO2 AFOLU", "CH4": "CH4", "N2O": "N2O",
        "Sulfur": "Sulfur", "BC": "BC", "OC": "OC", "NOx": "NOx", "CO": "CO", "VOC": "VOC",
    }
    _worst = (None, 0.0)
    for _fair_sp, _rcmip_sp in _probe_species.items():
        _rc = float(_f_probe.emissions.sel(specie=_rcmip_sp, scenario="ssp245",
                                           config="_join_check").isel(timepoints=_i2015))
        if _fair_sp in ("CO2 FFI", "CO2 AFOLU"):
            _rc *= 1000.0  # RCMIP internal Gt -> Mt, matching harmonised file's Mt convention
        _hy, _hv = hlk.get_species_series(pool_row.Model, pool_row.Scenario, _fair_sp, 2015, 2015)
        _hv0 = float(_hv[0])
        if _fair_sp in ("CO2 FFI", "CO2 AFOLU"):
            _hv0 *= 1000.0  # convert_units already did Mt->Gt for the fill value; undo for this Mt-basis check
        # N2O: convert_units already produced Mt (matching RCMIP's own native N2O unit,
        # confirmed this migration -- e.g. a1_join_continuity.py's 10.9 Mt vs 10900 kt
        # check), so _rc and _hv0 are already on the same basis. No further conversion
        # here -- multiplying by 1000 again (an earlier bug caught by this very assertion,
        # a 99900% "discrepancy" that was purely my own unit-doubling, not a real gap)
        # would silently re-introduce the same class of bug this migration exists to catch.
        _rel = abs(_rc - _hv0) / max(abs(_rc), 1e-9)
        if _rel > _worst[1]:
            _worst = (_fair_sp, _rel)
    del _f_probe
    return _worst


_join_worst_species, _join_worst_rel = _assert_2015_join_continuity(_harm_pool.iloc[0])
print(f"  ASSERT 2015 JOIN CONTINUITY ({_harm_pool.iloc[0].Model} | {_harm_pool.iloc[0].Scenario}): "
      f"largest discrepancy {_join_worst_rel:.6%} ({_join_worst_species})")
assert _join_worst_rel < 1e-6, (
    f"2015 join is NOT continuous for {_join_worst_species}: {_join_worst_rel:.4%} discrepancy. "
    f"Do not trust this run until resolved.")

# ------------------------------------------------------------
# N2O SWEEP: DISK STORAGE ESTIMATE for raw_output/, printed at startup so
# it can be checked BEFORE committing to a run (task instructions -- report
# before running, not after). Uncompressed: 10 arrays per policy --
# temperature + the 4 new (concentration_N2O, concentration_CO2,
# forcing_N2O, forcing_total), each (n_timebounds=551, n_scenarios,
# n_configs) float32, plus the 5 emissions arrays (co2_ffi, co2_afolu, ch4,
# n2o, sulfur), each (n_timepoints=550, n_scenarios, n_configs) float32.
# np.savez_compressed is used for the actual save (see below), so the real
# on-disk size will be smaller than this -- reported as the uncompressed
# figure per task instructions, not a guessed compression ratio.
# ------------------------------------------------------------
_N_TIMEBOUNDS_DISK = 551   # 1750-2300 inclusive, yearly
_N_TIMEPOINTS_DISK = 550   # one fewer than timebounds (midpoints)
_N_CONFIGS_DISK = {'cummins': 66, 'calibrated': 841}[ENSEMBLE]
_bytes_per_big_array = _N_TIMEBOUNDS_DISK * n_c6_scenarios * _N_CONFIGS_DISK * 4   # float32
_bytes_per_emis_array = _N_TIMEPOINTS_DISK * n_c6_scenarios * _N_CONFIGS_DISK * 4  # float32
_bytes_per_policy = 5 * _bytes_per_big_array + 5 * _bytes_per_emis_array
_bytes_this_category = _bytes_per_policy * len(ALL_POLICIES)
print(f"\nSTORAGE ESTIMATE (uncompressed, category={SCENARIO_CATEGORY}, "
      f"{n_c6_scenarios} scenarios, {_N_CONFIGS_DISK} configs, {len(ALL_POLICIES)} policies):")
print(f"  1 array (e.g. temperature), 1 policy: {_bytes_per_big_array / 1e6:.1f} MB")
print(f"  5 'big' arrays (temp + 4 new concentration/forcing), 1 policy: {5 * _bytes_per_big_array / 1e9:.2f} GB")
print(f"  5 emissions arrays (co2_ffi/co2_afolu/ch4/n2o/sulfur), 1 policy: {5 * _bytes_per_emis_array / 1e9:.2f} GB")
print(f"  ALL 10 arrays, all {len(ALL_POLICIES)} policies, this category: {_bytes_this_category / 1e9:.2f} GB")
print(f"  Actual on-disk size will be smaller (np.savez_compressed) -- this is the "
      f"uncompressed figure, per task instructions, not a guessed compression ratio.")

# Per-scenario/per-species NaN and completeness safety net is now
# structural: harmonised_lookup.get_species_series() raises (fail loud) on
# any missing or NaN value at the point of use inside process_c6_batch(),
# for every species this rewrite fills, so there is no separate upfront
# batch NaN-check to port from the raw-space version -- the check now
# happens once per (scenario, species) at read time instead of once per
# category at import time, which is strictly tighter (it also covers the
# F-gas species this rewrite adds, which the old check never saw).
#
# The net-negative-CO2-at-2099.5 diagnostic (raw-space, used ar6_co2_total/
# afolu/eip directly) is not ported to this rewrite -- informational only,
# not a correctness check, and NEGATIVE_CO2_POST2100 handling further down
# (freeze-forward step) is unchanged in mechanism regardless of whether
# this print runs. Out of scope for this rewrite's pass; noted here rather
# than silently dropped.

# Create scenario names -- HARMONISED SOURCE SWAP: from _harm_pool, not
# ar6_co2_total. Same munge as the raw-space version (model '/'/' ' -> '_',
# scenario '-' -> '_') so downstream naming conventions (npz filenames,
# scenario_id-style lookups) are unaffected by the source swap.
c6_scenario_names = []
for _, row in _harm_pool.iterrows():
    model = row['Model'].replace('/', '_').replace(' ', '_')
    scenario = row['Scenario'].replace('-', '_')
    c6_name = f"{model}_{scenario}"
    c6_scenario_names.append(c6_name)

# ------------------------------------------------------------
# N2O SWEEP: smoke-test-only override, no equivalent in either existing
# sweep script. `process_c6_batch` indexes `ar6_co2_total.iloc[c6_idx]`
# positionally for whatever range the __main__ batch loop below requests,
# which is bounded solely by n_c6_scenarios/len(c6_scenario_names) -- so
# truncating both together here is sufficient to safely restrict a run to
# the first N scenarios without touching any AR6 loading/filtering logic
# (ar6_co2_total etc. are left at their real full length; only how many of
# their rows this run's batch loop ever asks for changes). Resolved the
# same way as --category/--figures (CLI flag, then env var, then None =
# no limit = real full-category behaviour, unchanged from before this
# override existed). Used ONLY for the task's required single-batch smoke
# test (--max-scenarios 1 --no-figures) -- never set for a real sweep.
# ------------------------------------------------------------
_max_scenarios_override = _resolve_launch_override('--max-scenarios', 'WAE_MAX_SCENARIOS')
if _max_scenarios_override is not None:
    _max_scenarios_n = int(_max_scenarios_override)
    c6_scenario_names = c6_scenario_names[:_max_scenarios_n]
    n_c6_scenarios = len(c6_scenario_names)
    print(f"  WAE_MAX_SCENARIOS/--max-scenarios override active: restricted to the first "
          f"{n_c6_scenarios} scenario(s) (smoke-test use only -- do not set this for a real sweep).")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def df_to_timeseries(emissions_df, model, scenario, start_year, end_year):
    """Convert emissions row (matched by Model + Scenario) to timeseries for FaIR."""

    numeric_cols = emissions_df.select_dtypes(include=np.number).columns
    year_cols = [col for col in numeric_cols if start_year <= float(col) <= end_year]

    # Match by Model + Scenario
    row = emissions_df[
        (emissions_df["Model"] == model) &
        (emissions_df["Scenario"] == scenario)
        ]

    if row.empty:
        raise ValueError(f"Missing data for {model} | {scenario}")

    ts = row.iloc[0][year_cols].to_numpy().flatten()
    return ts[:, np.newaxis]


# ============================================================
# SVG LAYER EXPORT HELPERS
# ============================================================
# For the Illustrator editing workflow: tag artists at draw time with
# .set_gid(...), then regroup the saved SVG into named top-level layers
# that Illustrator reads directly in its Layers panel. This works because
# matplotlib bakes absolute page coordinates into every path/text run --
# the per-axes/per-artist <g> wrappers in its SVG output carry no
# transform of their own -- so moving a tagged <g id="..."> subtree to a
# new top-level parent doesn't change where it renders. Verified against
# a rasterized before/after diff on a prototype figure before use here.

_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def tag_frame(ax):
    """Tag spines, background patch, and gridlines as 'frame'."""
    for spine in ax.spines.values():
        spine.set_gid("frame")
    ax.patch.set_gid("frame")
    for gl in ax.get_xgridlines() + ax.get_ygridlines():
        gl.set_gid("frame")


def tag_ticktext(ax):
    """Tag tick marks, tick labels, axis labels, and title as 'ticktext'."""
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_gid("ticktext")
    # get_x/yticklabels() only returns the text -- the tick MARKS (the small
    # perpendicular lines) are separate artists and need tagging too, or
    # they're left orphaned in their original nested position.
    for mark in ax.xaxis.get_ticklines() + ax.yaxis.get_ticklines():
        mark.set_gid("ticktext")
    ax.xaxis.label.set_gid("ticktext")
    ax.yaxis.label.set_gid("ticktext")
    ax.title.set_gid("ticktext")


def tag_errorbar(container, gid):
    """Tag every artist inside an ErrorbarContainer (line/caps/bars)."""
    line, caplines, barlinecols = container.lines
    if line is not None:
        line.set_gid(gid)
    for cap in caplines:
        cap.set_gid(gid)
    for barcol in barlinecols:
        barcol.set_gid(gid)


def harmonize_to_rcmip(gap_series, rcmip_value):
    """
    Converging harmonization for the gap_start-gap_end gap-fill period
    (2020.5-2025.5).

    RCMIP's SSP245 trajectory and each AR6 scenario's own reported values
    disagree at the gap_start splice point -- e.g. Sulfur differs by ~28%
    at the boundary -- because IAMs calibrate their emissions with
    different accounting conventions than RCMIP/CEDS. Left alone, this
    produces a visible jump right at the transition.

    gap_start is 2020.5, not the splice point itself (2015): the C6
    database has no real reported signal before 2020.5 (every AR6 model's
    "history" before then is a single base-year value held flat back to
    1995.5), so RCMIP/SSP245 -- a real, continuously-evolving trajectory --
    is used unmodified through 2019.5, and only the genuinely model-driven
    2020.5-2025.5 window gets bridged here.

    This adds a correction equal to (rcmip_value - gap_series[0]) at
    gap_start, linearly fading to zero by gap_end (2025.5, exactly when
    policy scenarios start to diverge from each other). By 2026.5 onward,
    emissions are the model's own unmodified C6 values.

    A multi-decade fade (2030-2100) is more typical in the ScenarioMIP/SSP
    harmonization literature (aneris-style), where the goal is representing
    realistic mitigation pathways. Here the paper's purpose is isolating
    each gas's warming response in a clean, illustrative way rather than
    modeling realistic transitions, so fully resolving the correction
    before the policy-divergence year is the intended choice (confirmed
    with the user, 2026-07-21) rather than a literature-standard default.
    """
    n = gap_series.shape[0]
    weights = np.linspace(1.0, 0.0, n)
    adjustment = rcmip_value - gap_series[0, 0]
    return gap_series + (adjustment * weights)[:, np.newaxis]


# ------------------------------------------------------------
# item 5: least-squares decadal rate estimator, replacing two-point
# endpoint differencing (temp[idx_end,:] - temp[idx_start,:]) everywhere
# a decadal warming rate is computed in this script. Endpoint differencing
# is the noisiest possible estimator of a trend when the underlying series
# carries stochastic internal variability (stochastic_run=True is enabled
# for every config, both ensembles -- see "Configure climate models"
# above) -- it uses only 2 of the ~10-30 points available in a typical
# window and lets a single noisy year at either endpoint dominate the
# whole estimate. A least-squares fit uses every point in the window and
# averages the noise down instead.
# ------------------------------------------------------------
def lstsq_decadal_rate(temp_2d, tb_arr, t_start, t_end):
    """
    Least-squares linear trend of temp_2d over [t_start, t_end] (every
    point in the window, not just the two endpoints), expressed in
    degC/decade. temp_2d: (n_timebounds, n_columns), tb_arr: matching
    1D year array. Returns a length-n_columns array.
    """
    idx_start = int(np.argmin(np.abs(tb_arr - t_start)))
    idx_end = int(np.argmin(np.abs(tb_arr - t_end)))
    years = np.asarray(tb_arr[idx_start:idx_end + 1], dtype=float)
    y = temp_2d[idx_start:idx_end + 1, :]
    x = years - years.mean()
    denom = np.sum(x ** 2)
    if denom == 0 or len(years) < 2:
        # Degenerate window (a single point) -- no trend is estimable;
        # callers use this only for windows spanning >=2 timebounds.
        return np.zeros(temp_2d.shape[1])
    slope_per_year = (x[:, None] * y).sum(axis=0) / denom
    return slope_per_year * 10.0  # degC/decade


def lstsq_rolling_rate(temp_2d, window):
    """
    Vectorized rolling least-squares linear trend, expressed in the same
    units as a `window`-year raw difference would be (i.e. "degC/decade"
    when window=10, matching the stabilization metric's threshold units).
    Fits through window+1 consecutive yearly points (a `window`-year span)
    at every possible starting position, using every point in the window
    rather than just its two endpoints.

    temp_2d: (n_timebounds, n_columns). Returns shape
    (n_timebounds - window, n_columns), where result[t, :] is the trend
    over temp_2d[t : t+window+1, :] -- same shape and same "rate at
    position t means the window starting at t" convention as the endpoint-
    difference version it replaces (T[window:,:] - T[:-window,:]), so it's
    a drop-in replacement for every caller.
    """
    T = np.asarray(temp_2d)
    npts = window + 1
    x = np.arange(npts, dtype=float)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    weights = x / denom
    windows = np.lib.stride_tricks.sliding_window_view(T, window_shape=npts, axis=0)  # (n_time-window, n_cols, npts)
    slope_per_year = np.tensordot(windows, weights, axes=([2], [0]))  # (n_time-window, n_cols)
    return slope_per_year * window


def reorganize_svg_layers(svg_path, layer_order):
    """
    Regroup a matplotlib SVG into named top-level layers.

    layer_order: list of (gid, layer_name) tuples in back-to-front paint
    order. Every artist tagged via .set_gid(gid) anywhere in the figure
    is detached and moved into a new top-level <g id="layer_name">, in
    the given order. Overwrites svg_path in place.
    """
    tag_g = f"{{{_SVG_NS}}}g"
    tree = ET.parse(svg_path)
    root = tree.getroot()

    matches = {gid: [] for gid, _ in layer_order}

    def walk(parent):
        for child in list(parent):
            if child.tag == tag_g and child.get("id") in matches:
                matches[child.get("id")].append((parent, child))
                continue  # don't recurse -- move the whole tagged subtree as one unit
            walk(child)

    walk(root)

    for pairs in matches.values():
        for parent, child in pairs:
            parent.remove(child)

    for gid, layer_name in layer_order:
        layer_g = ET.SubElement(root, tag_g)
        layer_g.set("id", layer_name)
        for _, child in matches[gid]:
            layer_g.append(child)

    tree.write(svg_path, xml_declaration=True, encoding="UTF-8")


def process_c6_batch(batch_start_idx, batch_end_idx, time_end=2300):
    """
    Process a batch of C6 scenarios through FaIR.

    time_end: last year of the run (default 2300, the extension's normal
    setting). Exposed as a parameter -- rather than hardcoded like the
    original script -- solely so Check D (RUN_REGRESSION_CHECK) can call
    this same function with time_end=2100 and time_end=2300 and diff the
    results; every other call site in this file uses the 2300 default.
    """

    print(f"\n{'=' * 60}")
    print(f"Processing C6 scenarios {batch_start_idx} to {batch_end_idx - 1} (time_end={time_end})")
    print(f"{'=' * 60}")

    # Initialize FaIR
    f = FAIR(ch4_method='thornhill2021')
    # Extended from complete_wholesale_allC6.py's 1750-2100 (see module
    # docstring for the full rationale). The C6 emissions data itself still
    # stops at 2099.5 -- what changes here is that everything from 2100
    # onward is now explicitly FROZEN at each species' 2099.5 value (see
    # the freeze-forward step below, after all per-scenario emissions
    # filling completes), rather than the run simply ending at the point
    # the data runs out. This is deliberate extrapolation, clearly flagged,
    # not the original script's problem of falling back to the SSP245
    # baseline template unnoticed.
    f.define_time(1750, time_end, 1)

    # Load climate model configs -- branches on ENSEMBLE (module-level).
    if ENSEMBLE == 'cummins':
        # Unchanged from before this refactor: config labels are
        # "{model}_{run}" strings built from the EBM3 CSV.
        models = df_climate['model'].unique()
        configs = []
        for imodel, model in enumerate(models):
            for run in df_climate.loc[df_climate['model'] == model, 'run']:
                configs.append(f"{model}_{run}")
    else:  # 'calibrated'
        # Config labels = the calibration file's own row index (the
        # official fair-calibrate convention: `configs = df_configs.index`,
        # verified against the v1.1.0-era tutorial and unchanged in spirit
        # for v1.4.0). Same 841 members every batch -- climate ensemble
        # membership is orthogonal to which C6 scenarios are in this batch.
        configs = list(df_calibrated.index)

    f.define_configs(configs)

    # Define species -- properties file branches on ENSEMBLE.
    if ENSEMBLE == 'cummins':
        species, properties = read_properties()  # unchanged: FaIR's default AR6 file
    else:  # 'calibrated'
        species, properties = read_properties(filename=CALIBRATED_SPECIES_FILE)

    for s in ('CH4', 'N2O', 'Sulfur', 'BC', 'OC', 'NOx', 'CO', 'NMVOC'):
        if s in properties:
            properties[s]["input_mode"] = "emissions"
    # Verify explicitly (per task instructions -- don't assume this carries
    # over from one properties file to another): the species actually
    # emissions-driven, and Solar/Volcanic actually forcing-driven, under
    # WHICHEVER properties file this ensemble just loaded. Printed once
    # (first batch only) rather than every batch.
    if batch_start_idx == 0:
        print(f"\n  Species input-mode check (ENSEMBLE={ENSEMBLE!r}):")
        for s in ('CH4', 'N2O', 'Sulfur', 'BC', 'OC', 'NOx', 'CO', 'VOC'):
            mode = properties.get(s, {}).get('input_mode', '<not defined>')
            status = "OK" if mode == "emissions" else "*** UNEXPECTED ***"
            print(f"    {s:8s}: input_mode={mode!r}  {status}")
        for s in ('Solar', 'Volcanic'):
            mode = properties.get(s, {}).get('input_mode', '<not defined>')
            status = "OK" if mode == "forcing" else "*** UNEXPECTED ***"
            print(f"    {s:8s}: input_mode={mode!r}  {status}")
        if 'NOx aviation' not in properties:
            print("    NOx aviation: not defined as a species under this properties "
                  "file (expected for calibration v1.4.x, which excludes it entirely)")

    f.define_species(species, properties)

    # Define scenarios for this batch
    # ========================================

    # Get C6 scenarios for this batch
    batch_c6_names = c6_scenario_names[batch_start_idx:batch_end_idx]

    # ------------------------------------------------------------
    # FIX 3 -- define only the arms a scenario actually needs. Anchor
    # lookup moved here, BEFORE f.define_scenarios()/f.allocate(), so
    # scenarios FaIR never runs are never allocated in the first place --
    # not run-then-discarded at save time. Feasible because BATCH_SIZE=1
    # for the calibrated ensemble means batch_c6_names is always exactly
    # one scenario, so this per-batch anchor lookup is cheap and doesn't
    # need to handle a mixed batch of scenarios with different arm sets.
    #
    # _batch_defined_arms[c6_name] = the exact arm-name list this scenario
    # gets. The two anchors are INDEPENDENT, not a single has-both/has-
    # neither switch -- four reachable states, not two: 15 arms if neither
    # anchor is reached, 19 if only net-zero CO2 is reached, 19 if only
    # net-zero GHG is reached (a different 19 -- the CO2-only and GHG-only
    # arm sets don't overlap on their anchor-dependent arms), 23 if both
    # are. (BUG FOUND 2026-09-17: the assertion below this block used to
    # hardcode {15, 23} as the only allowed totals -- CO2-only is not an
    # edge case, it's the MAJORITY state in C3, 154/305 scenarios -- see
    # that assertion's own comment.) Derived from n2o_arms.ANCHOR_ARMS --
    # the same module Fix 3 doesn't duplicate the "which arms need an
    # anchor" list a second time; the loop below already checks each
    # anchor-dependent arm against its OWN required anchor independently,
    # so this construction was always correct -- only the later assertion
    # (and this comment) encoded the wrong two-state mental model.
    # ------------------------------------------------------------
    # VERIFICATION-ONLY override for the Fix 3 empirical settlement (not a
    # production flag): WAE_FORCE_ALL_ARMS=1 defines all 23 arms for every
    # scenario regardless of anchors, exactly reproducing pre-Fix-3
    # behaviour (an undefined anchor arm's scenario column still exists,
    # still gets the "ALL ARMS: shared species" baseline N2O fill
    # (ar6-identical) from the loop further down, and is simply never
    # overwritten by n2o_arms.build_all_arms since that returns None for
    # it regardless of this flag -- this flag only affects which scenario
    # NAMES get defined in FaIR, not the arm-value computation itself).
    _force_all_arms = _os_early.environ.get('WAE_FORCE_ALL_ARMS', '0') == '1'

    _batch_defined_arms = {}
    _batch_anchors = {}
    for _c6_idx in range(batch_start_idx, batch_end_idx):
        _row = _harm_pool.iloc[_c6_idx]
        _anz_co2 = hlk.get_netzero_co2_year(_row.Model, _row.Scenario)
        _anz_ghg = hlk.get_netzero_ghg_year(_row.Model, _row.Scenario)
        _batch_anchors[batch_c6_names[_c6_idx - batch_start_idx]] = (_anz_co2, _anz_ghg)
        if _force_all_arms:
            _batch_defined_arms[batch_c6_names[_c6_idx - batch_start_idx]] = list(ALL_POLICIES)
            continue
        _defined = []
        for _idx, _name, _family in n2o_arms.arm_list():
            if _name in ("zeroN2O_nzco2",) or _name.startswith("grid_nzco2"):
                if _anz_co2 is None:
                    continue
            if _name in ("zeroN2O_nzghg",) or _name.startswith("grid_nzghg"):
                if _anz_ghg is None:
                    continue
            _defined.append(_name)
        _batch_defined_arms[batch_c6_names[_c6_idx - batch_start_idx]] = _defined
    if batch_start_idx == 0:
        _n_def = len(_batch_defined_arms[batch_c6_names[0]])
        print(f"  FIX 3: scenario {batch_c6_names[0]!r} defines {_n_def} of 23 arms "
              f"(nzco2={_batch_anchors[batch_c6_names[0]][0]}, nzghg={_batch_anchors[batch_c6_names[0]][1]})")

    # Create scenario names: c6_name_policy -- ONLY for each scenario's own
    # defined arms (Fix 3), not the full ALL_POLICIES cross product.
    policies = ALL_POLICIES  # still the canonical full list, used where a
                             # scenario-specific subset isn't appropriate
                             # (e.g. the F-gas/shared-species fill loop
                             # below still iterates each scenario's own
                             # _all_scens, built from _batch_defined_arms).
    batch_scenarios = []
    for c6_name in batch_c6_names:
        for policy in _batch_defined_arms[c6_name]:
            batch_scenarios.append(f"{c6_name}_{policy}")

    # ------------------------------------------------------------
    # STEP 1: Define ONLY baseline scenario for RCMIP
    # ------------------------------------------------------------
    # Use ssp245 (not 'historical') so that 2015-2026.5 has real projected
    # values rather than a flat hold at the 2014 level.
    f.define_scenarios(['ssp245'])
    f.allocate()

    print("  Filling from RCMIP...")
    f.fill_from_rcmip()

    # Save baseline emissions/forcing (RCMIP's ssp245). For 'calibrated',
    # Solar and Volcanic within this get overridden immediately below,
    # BEFORE this baseline is broadcast to every batch scenario further
    # down -- so the override point is here, not deeper in the function.
    baseline_emissions = f.emissions.loc[dict(scenario='ssp245')].copy()
    baseline_forcing = f.forcing.loc[dict(scenario='ssp245')].copy()

    # ========================================
    # CALIBRATED-PATH ONLY: override Solar/Volcanic forcing
    # ========================================
    # RCMIP's own Solar/Volcanic (just captured into baseline_forcing above)
    # are what the Cummins path keeps and uses unmodified. The calibrated
    # ensemble instead uses calibration v1.4.0's own solar/volcanic series
    # (see CONFIGURATION section for the data and the volcanic-cutoff
    # decision) with PER-CONFIG scale factors -- each of the 841 members
    # has its own fscale_Volcanic / fscale_solar_amplitude / fscale_solar_
    # trend, so this can't just be a scenario-level constant the way
    # RCMIP's forcing effectively is here.
    if ENSEMBLE == 'calibrated':
        _tb_arr_sv = np.asarray(f.timebounds)
        _volc_base, _solar_base, _trend_base = _calibrated_volcanic_solar_base(_tb_arr_sv)

        _fscale_volc = df_calibrated.loc[configs, 'fscale_Volcanic'].values
        _fscale_solar_amp = df_calibrated.loc[configs, 'fscale_solar_amplitude'].values
        _fscale_solar_trend = df_calibrated.loc[configs, 'fscale_solar_trend'].values

        _volc_2d = _volc_base[:, None] * _fscale_volc[None, :]      # (n_tb, n_configs)
        _solar_2d = (
            _solar_base[:, None] * _fscale_solar_amp[None, :]
            + _trend_base[:, None] * _fscale_solar_trend[None, :]
        )

        baseline_forcing.loc[dict(specie='Volcanic')] = _volc_2d
        baseline_forcing.loc[dict(specie='Solar')] = _solar_2d

    # ========================================
    # CHECK A: no NaN in Solar/Volcanic forcing over the full run
    # ========================================
    # Solar/Volcanic are input_mode="forcing" species, driven through
    # f.forcing rather than f.emissions -- looked up dynamically here via
    # `properties` (already defined above), not hardcoded, in case the
    # installed FaIR version names/orders them differently. Checked against
    # `baseline_forcing` (not f.forcing directly) so that, under the
    # calibrated path, this validates the ACTUAL values about to be used
    # (post-override) rather than RCMIP's pre-override values, which this
    # ensemble doesn't end up using for these two species.
    _forcing_species = [s for s in species if properties[s].get('input_mode') == 'forcing']
    _tb_arr_a = np.asarray(f.timebounds)
    for _sp in _forcing_species:
        _fvals = baseline_forcing.sel(specie=_sp).values  # (timebounds, config)
        if np.isnan(_fvals).any():
            raise ValueError(
                f"CHECK A FAILED: NaN found in '{_sp}' forcing (input_mode='forcing') "
                f"over 1750-{time_end} (ENSEMBLE={ENSEMBLE!r}) -- did not supply "
                f"a complete trajectory for this species across the full extended run."
            )
    if batch_start_idx == 0:
        print(f"\n  CHECK A: {_forcing_species} forcing over 1750-{time_end} "
              f"(ENSEMBLE={ENSEMBLE!r}, no NaN found)")
        _idx_2100_a = int(np.argmin(np.abs(_tb_arr_a - 2100)))
        _idx_end_a = int(np.argmin(np.abs(_tb_arr_a - time_end)))
        for _sp in _forcing_species:
            _fvals = baseline_forcing.sel(specie=_sp).values
            print(f"    {_sp}: first={_fvals[0, 0]:.4f}  last={_fvals[-1, 0]:.4f}  "
                  f"min={_fvals.min():.4f}  max={_fvals.max():.4f}")
            print(f"      value at 2100: {_fvals[_idx_2100_a, 0]:.4f}   "
                  f"value at {time_end}: {_fvals[_idx_end_a, 0]:.4f}")

    # ------------------------------------------------------------
    # Gap-fill window: 2020.5-2025.5 with C6 data (see GAP FILL section
    # below). Defined once here (rather than per C6 scenario) so the RCMIP
    # anchor point used for harmonization always matches gap_start - 1.
    #
    # gap_start is 2020.5, not 2015.5: the C6 database has no real modeled
    # signal before 2020 -- every AR6 model's own reported "history" is a
    # single base-year value held flat back to 1995.5 (verified 2026-07-22:
    # e.g. median Sulfur is 82.33 for every year 1995.5-2019.5, then starts
    # actually changing at 2020.5). RCMIP/SSP245 is a real, self-consistent
    # trajectory through this whole period, so there's nothing to gain by
    # switching to the C6 placeholder before 2020.5, only real signal lost.
    # ------------------------------------------------------------
    gap_start = 2020.5
    gap_end = 2025.5

    # RCMIP's value at gap_start - 1 (the last real point before the gap),
    # per species -- the harmonization target for the gap-fill period below.
    # Scenario-independent, computed once per batch.
    tp_arr_batch = np.asarray(f.timepoints)
    rcmip_anchor_idx = int(np.argmin(np.abs(tp_arr_batch - (gap_start - 1.0))))
    rcmip_ref = {
        sp: float(baseline_emissions.sel(specie=sp).isel(timepoints=rcmip_anchor_idx, config=0))
        for sp in ('CO2 FFI', 'CO2 AFOLU', 'CH4', 'N2O', 'Sulfur', 'BC', 'OC', 'NOx', 'CO', 'VOC')
    }

    # ------------------------------------------------------------
    # STEP 2: Now extend to include batch scenarios
    # ------------------------------------------------------------
    all_scenarios = ['ssp245'] + batch_scenarios

    f.define_scenarios(all_scenarios)
    f.allocate()

    # Reinsert baseline emissions after reallocation
    f.emissions.loc[dict(scenario='ssp245')] = baseline_emissions
    f.forcing.loc[dict(scenario='ssp245')] = baseline_forcing

    for scen in batch_scenarios:
        f.forcing.loc[dict(scenario=scen)] = baseline_forcing

    # Save baseline emissions
    baseline_emissions = f.emissions.loc[dict(scenario='ssp245')].copy()

    # Fill C6 emissions
    policy_start = 2026.5

    # Populated per scenario below, consumed by CHECK H (mass balance)
    # after the fill loop -- co2_total_ts/co2_afolu_ts/co2_non_afolu_ts are
    # otherwise local to each loop iteration.
    _co2_channels_by_scenario = {}
    # HARMONISED SOURCE SWAP / THE 23 ARMS: c6_name -> [skipped arm names]
    # for scenarios missing a net-zero CO2/GHG anchor. Consulted at results
    # extraction and save time so a skipped arm's FaIR column (which still
    # ran, holding the same N2O as 'ar6' -- see the arm-fill loop below --
    # since scenarios are pre-allocated for the whole 23-arm set before
    # per-scenario anchors are known) is excluded from output, not saved
    # as if it were a real, distinct result.
    _scenario_skipped_arms = {}

    print("  Filling C6 emissions...")
    for i, c6_idx in enumerate(range(batch_start_idx, batch_end_idx)):
        # Identify Model + Scenario -- HARMONISED SOURCE SWAP: from
        # _harm_pool (module level), not ar6_co2_total.
        model = _harm_pool.iloc[c6_idx]["Model"]
        scenario = _harm_pool.iloc[c6_idx]["Scenario"]
        c6_name = c6_scenario_names[c6_idx]

        # ========================================
        # HARMONISED SOURCE SWAP (manifest Part 1 S1, S2, S4): shared
        # species read via harmonised_lookup, fail-loud, tier-priority
        # (infilled file -> harmonised DB direct value). Full 2015-2099.5
        # range in ONE call per species -- there is no separate gap-fill
        # window anymore (see "GAP-FILL REMOVED" below): RCMIP history
        # runs to 2015, harmonised data continues from 2015 with no gap.
        #
        # convert_units() has already applied the Mt->Gt (CO2) / kt->Mt
        # (N2O) conversion inside get_species_series() -- this rewrite's
        # ONE centralised unit-conversion site (harmonised_lookup.py),
        # replacing the five independent inline /1000.0 sites the manifest
        # flagged (Part 5) as the pattern behind two of this migration's
        # three unit bugs.
        # ========================================
        def _harm(fair_species):
            _yrs, _vals = hlk.get_species_series(model, scenario, fair_species, 2015, 2099)
            return _vals[:, np.newaxis]  # (n, 1), matching df_to_timeseries()'s return shape

        co2_afolu_ts = _harm("CO2 AFOLU")
        # Two-channel CO2 partition (manifest Part 9 verification): the
        # harmonised file's CO2|AFOLU + CO2|Energy and Industrial Processes
        # equals its CO2 total to within 1e-11 Mt CO2/yr for every scenario
        # checked (no Other/Waste residual, unlike raw AR6 where this gap
        # affected 28.6-36.2% of scenarios by up to several Gt/yr) --
        # verified directly against the harmonised DB before this rewrite
        # was written, not assumed. CO2 EIP is therefore read DIRECTLY and
        # used as the non-AFOLU channel, rather than computed as
        # total-minus-AFOLU -- the raw-space script's "Other/Waste folded
        # into non-AFOLU" rationale is dead code on this path: there is no
        # Other/Waste category to fold, because the harmonised file reports
        # a clean, complete, no-gap-no-overlap AFOLU/EIP partition already.
        co2_non_afolu_ts = _harm("CO2 FFI")  # AR6 sp "CO2|Energy and Industrial Processes"
        ch4_total_ts = _harm("CH4")
        n2o_total_ts = _harm("N2O")
        sulfur_ts = _harm("Sulfur")
        bc_ts = _harm("BC")
        oc_ts = _harm("OC")
        nox_ts = _harm("NOx")
        co_ts = _harm("CO")
        voc_ts = _harm("VOC")

        _co2_channels_by_scenario[c6_name] = {
            'total': (co2_non_afolu_ts + co2_afolu_ts).copy(),
            'afolu': co2_afolu_ts.copy(),
            'non_afolu': co2_non_afolu_ts.copy(),
        }

        # F-GASES (manifest Part 3.2, "the fill that has never existed"):
        # PFC x3, SF6, 7 HFCs. Same tier-priority lookup, same fail-loud
        # behaviour. Do not vary across N2O arms -- filled once per scen in
        # the shared-species loop below, exactly like CO2/CH4/etc.
        fgas_ts = {sp: _harm(sp) for sp in hlk.FGAS_SPECIES}

        # ========================================
        # Define scenario names for THIS scenario's own arm set (Fix 3) --
        # _batch_defined_arms[c6_name], not the full ALL_POLICIES. 15 arms
        # if neither anchor is reached, 23 if both are (n2o_arms.py).
        # ========================================
        _this_arms = _batch_defined_arms[c6_name]
        scen_of = {_p: f"{c6_name}_{_p}" for _p in _this_arms}
        _all_scens = [scen_of[_p] for _p in _this_arms]
        # BUG FOUND 2026-09-17: this used to assert len(_this_arms) in
        # (15, 23), treating anchor state as binary (has both anchors, or
        # neither). Wrong -- there are THREE reachable anchor states, not
        # two, since the two anchors are independent: neither (15 arms),
        # net-zero CO2 only (15 + zeroN2O_nzco2 + 3x grid_nzco2 = 19), net-
        # zero GHG only (15 + zeroN2O_nzghg + 3x grid_nzghg = 19), or both
        # (23). "19" is not one wrong number to add to a tuple -- it's two
        # different real states (CO2-only and GHG-only) that happen to
        # both produce 19 arms; deriving the expected count from the
        # scenario's actual anchor state (rather than pattern-matching a
        # fixed set of totals) is what makes this assertion validate the
        # logic instead of the coincidence. CO2-only is not an edge case:
        # it was the MAJORITY state in C3 (154 of 305 scenarios) -- which
        # is why C1/C3/C4/C5 all died here and C2 would have too.
        _this_nzco2, _this_nzghg = _batch_anchors[c6_name]
        _expected_n_arms = 15 + (4 if _this_nzco2 is not None else 0) \
                              + (4 if _this_nzghg is not None else 0)
        assert len(_all_scens) == len(_this_arms) == _expected_n_arms, (
            f"{c6_name}: expected {_expected_n_arms} arms (anchors found: "
            f"nzco2={_this_nzco2!r}, nzghg={_this_nzghg!r}), got "
            f"{len(_this_arms)}: {sorted(_this_arms)}"
        )
        assert set(_this_arms) <= set(ALL_POLICIES), "defined arm not in ALL_POLICIES"
        scen_ar6 = scen_of['ar6']

        # Copy SSP245 baseline into every policy scenario.
        for _scen in _all_scens:
            f.emissions.loc[dict(scenario=_scen)] = baseline_emissions
            f.forcing.loc[dict(scenario=_scen)] = baseline_forcing

        # ========================================
        # GAP-FILL REMOVED on this path (manifest §3 decision). The block
        # below (harmonize_to_rcmip() gap-fill, 2020.5-2025.5) is kept
        # PRESENT BUT UNREACHABLE -- `if False:` -- rather than deleted, so
        # its exact prior form stays visible in this file for provenance.
        # It references module-level names (ar6_co2_total, gap_start,
        # gap_end, rcmip_ref, df_to_timeseries) that no longer exist on
        # this path; since the branch is never taken, Python never
        # resolves them (a name is only looked up when the line actually
        # executes), so this is syntactically safe as dead code.
        # ========================================
        if False:
            co2_total_gap = df_to_timeseries(
                ar6_co2_total, model, scenario, gap_start, gap_end
            ) / 1000.0  # Mt -> Gt
            co2_afolu_gap = df_to_timeseries(
                ar6_co2_afolu, model, scenario, gap_start, gap_end
            ) / 1000.0  # Mt -> Gt
            ch4_total_gap = df_to_timeseries(
                ar6_ch4_total, model, scenario, gap_start, gap_end
            )
            n2o_total_gap = df_to_timeseries(
                ar6_n2o_total, model, scenario, gap_start, gap_end
            ) / 1000.0  # kt -> Mt
            sulfur_gap = df_to_timeseries(
                ar6_sulfur, model, scenario, gap_start, gap_end
            )
            bc_gap = df_to_timeseries(ar6_bc, model, scenario, gap_start, gap_end)
            oc_gap = df_to_timeseries(ar6_oc, model, scenario, gap_start, gap_end)
            nox_gap = df_to_timeseries(ar6_nox, model, scenario, gap_start, gap_end)
            co_gap = df_to_timeseries(ar6_co, model, scenario, gap_start, gap_end)
            voc_gap = df_to_timeseries(ar6_voc, model, scenario, gap_start, gap_end)
            co2_total_gap = harmonize_to_rcmip(co2_total_gap, rcmip_ref['CO2 FFI'])
            co2_afolu_gap = harmonize_to_rcmip(co2_afolu_gap, rcmip_ref['CO2 AFOLU'])
            ch4_total_gap = harmonize_to_rcmip(ch4_total_gap, rcmip_ref['CH4'])
            n2o_total_gap = harmonize_to_rcmip(n2o_total_gap, rcmip_ref['N2O'])
            sulfur_gap = harmonize_to_rcmip(sulfur_gap, rcmip_ref['Sulfur'])
            bc_gap = harmonize_to_rcmip(bc_gap, rcmip_ref['BC'])
            oc_gap = harmonize_to_rcmip(oc_gap, rcmip_ref['OC'])
            nox_gap = harmonize_to_rcmip(nox_gap, rcmip_ref['NOx'])
            co_gap = harmonize_to_rcmip(co_gap, rcmip_ref['CO'])
            voc_gap = harmonize_to_rcmip(voc_gap, rcmip_ref['VOC'])
            for _gap_scen in _all_scens:
                fill(f.emissions, co2_total_gap, scenario=_gap_scen, specie='CO2 FFI',
                    timepoints=slice(gap_start, gap_end))

        # ========================================
        # ALL ARMS: shared species -- CO2 (both channels), CH4, Sulfur, BC,
        # OC, NOx, CO, VOC, and the 11 F-gases. Filled 2015.5-2099.5 in ONE
        # window per species (was: 2020.5-2025.5 gap-fill + 2026.5-2099.5
        # policy-period fill, two windows -- collapsed into one now that
        # there is no gap to bridge). Never differs across the 23 arms.
        # ========================================
        for _scen in _all_scens:
            fill(f.emissions, co2_non_afolu_ts, scenario=_scen, specie='CO2 FFI',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, co2_afolu_ts, scenario=_scen, specie='CO2 AFOLU',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, ch4_total_ts, scenario=_scen, specie='CH4',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, sulfur_ts, scenario=_scen, specie='Sulfur',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, bc_ts, scenario=_scen, specie='BC',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, oc_ts, scenario=_scen, specie='OC',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, nox_ts, scenario=_scen, specie='NOx',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, co_ts, scenario=_scen, specie='CO',
                 timepoints=slice(2015.5, 2099.5))
            fill(f.emissions, voc_ts, scenario=_scen, specie='VOC',
                 timepoints=slice(2015.5, 2099.5))
            # F-GASES: PFC x3, SF6, 7 HFCs -- the fill that never existed
            # before this rewrite (manifest Part 3.2). FaIR species names
            # match harmonised_lookup.SPECIES_MAP's keys exactly.
            for _fg_sp in hlk.FGAS_SPECIES:
                fill(f.emissions, fgas_ts[_fg_sp], scenario=_scen, specie=_fg_sp,
                     timepoints=slice(2015.5, 2099.5))
            # N2O: every arm starts as the scenario's own unmodified
            # trajectory over the FULL range -- this establishes 'ar6'
            # completely and gives every other arm the correct pre-2026.5
            # baseline (identical to ar6) before arm-specific divergence
            # below overwrites policy_start onward.
            fill(f.emissions, n2o_total_ts, scenario=_scen, specie='N2O',
                 timepoints=slice(2015.5, 2099.5))

        # ========================================
        # N2O ARMS (manifest Part 4 step 7, n2o_arms.py): the ONE thing
        # that differs across the 23 arms, for t >= policy_start (2026.5).
        # 'ar6' needs no override (already filled above, unmodified,
        # for the full range). Every other arm overwrites the
        # policy_start-2099.5 window only.
        #
        # Anchor-family arms (zeroN2O_nzco2/nzghg, grid_nzco2_*,
        # grid_nzghg_*) are SKIPPED, not computed-then-discarded, for a
        # scenario that never reaches that anchor (manifest: "skip
        # undefined arms rather than computing them") -- n2o_arms.build_arm
        # returns None for those, checked explicitly below; no fill() call
        # is made for a None arm, so no FaIR scenario is even defined for
        # it (see the scenario-definition step above n2o_scenario_2026_5,
        # which only defines scenarios for arms this scenario actually has
        # -- not implemented that way here since f.define_scenarios()
        # already ran for the full 23-arm set at batch level; instead a
        # None arm's scenario column simply keeps its 'ar6'-identical N2O
        # fill from the loop above and is EXCLUDED from this scenario's
        # results/save step, not run with fabricated N2O -- see results
        # extraction and the per-scenario save loop for the corresponding
        # skip).
        # ========================================
        # BUG FOUND RUNNING THE SMOKE TEST: n2o_total_ts is on its OWN grid
        # (2015.5-2099.5, 85 points, from _harm()'s 2015-2099 year range),
        # NOT f.timepoints' full-run grid (350 points for a 1750-2100 run)
        # -- masking n2o_total_ts with a boolean array sized to f.timepoints
        # raised IndexError immediately. Fixed by building the policy-period
        # mask against n2o_total_ts's own grid instead.
        _n2o_own_years = np.arange(2015.5, 2099.5 + 0.5, 1.0)
        assert len(_n2o_own_years) == n2o_total_ts.shape[0], (
            f"grid mismatch: expected {len(_n2o_own_years)} points, n2o_total_ts has "
            f"{n2o_total_ts.shape[0]}")
        _tp_policy_mask = (_n2o_own_years >= policy_start - 1e-9) & (_n2o_own_years <= 2099.5 + 1e-9)
        _t_policy = _n2o_own_years[_tp_policy_mask]
        n2o_own_policy = n2o_total_ts[_tp_policy_mask, 0]

        _pct_win_mask = (_n2o_pct_years >= policy_start - 1e-9) & (_n2o_pct_years <= 2099.5 + 1e-9)
        _pct_fracs_windowed = {}
        for _pct_pol in PCT_POLICIES:
            _fw = _n2o_pct_frac[_pct_pol][_pct_win_mask]
            if len(_fw) != len(_t_policy):
                raise ValueError(
                    f"{_N2O_PCT_CSV_PATH} column {_pct_pol}: policy-period window has "
                    f"{len(_fw)} rows but this scenario's own N2O has {len(_t_policy)} -- "
                    f"grid mismatch. Do not trust the {_pct_pol} arm until resolved.")
            assert abs(_fw[0] - 1.0) < 1e-9, f"{_pct_pol}: fraction at {policy_start} is {_fw[0]!r}, expected 1.0"
            _pct_fracs_windowed[_pct_pol] = _fw

        anchor_nzco2 = hlk.get_netzero_co2_year(model, scenario)
        anchor_nzghg = hlk.get_netzero_ghg_year(model, scenario)
        _arm_values = n2o_arms.build_all_arms(_t_policy, n2o_own_policy, anchor_nzco2, anchor_nzghg,
                                              _pct_fracs_windowed)
        _skipped_arms_this_scenario = []
        for _arm_name, _arm_vals in _arm_values.items():
            if _arm_name == "ar6":
                continue  # already filled above, unmodified, full range
            if _arm_vals is None:
                _skipped_arms_this_scenario.append(_arm_name)
                continue
            fill(f.emissions, _arm_vals[:, np.newaxis], scenario=scen_of[_arm_name], specie='N2O',
                 timepoints=slice(policy_start, 2099.5))
        if _skipped_arms_this_scenario:
            _scenario_skipped_arms[c6_name] = _skipped_arms_this_scenario

    # ========================================
    # FREEZE-FORWARD: hold every emissions species at its 2099.5 value from
    # 2100 onward (see module docstring for full rationale). Applied AFTER
    # every per-scenario fill() call above completes, as ONE generic
    # operation over the whole f.emissions array -- not by editing each
    # fill() call's timepoints=slice(...) endpoint above, which would
    # require reshaping every timeseries array passed to fill() (all sized
    # to the original policy_start-2099.5 window) and risks a
    # shape-mismatch error at each of the ~60 call sites.
    #
    # This single operation correctly handles all three cases at once,
    # without special-casing any of them:
    #   - species a policy zeroes (fill(..., 0, ...)) have value 0 AT
    #     2099.5, so freezing forward keeps them 0 -- Check C below
    #     verifies this explicitly.
    #   - C6-sourced species freeze at their scenario's own final
    #     (2099.5) value.
    #   - species never touched by any fill() call above (still holding
    #     the SSP2-4.5 baseline copied in at batch start -- halocarbons,
    #     F-gases, NH3, aviation NOx, etc.) ALSO freeze at their 2099.5
    #     value -- deliberately overriding whatever RCMIP would otherwise
    #     supply past 2100 for them, so every emissions species is treated
    #     identically under this assumption, rather than some species
    #     being frozen and others silently continuing on RCMIP's real
    #     trajectory.
    # Solar and Volcanic are exempt not by any special-case here, but
    # because they are input_mode="forcing" species driven through
    # f.forcing, not f.emissions -- this step only touches f.emissions, so
    # it cannot reach them regardless of what's in this loop (see Check A,
    # which confirms they instead get real RCMIP-supplied values through
    # 2300).
    #
    # f.emissions dims are (timepoints, scenario, config, specie) --
    # confirmed against the installed FaIR version (2.2.4) via direct
    # inspection, 2026-08-11, rather than assumed.
    print(f"  Freezing emissions forward from 2099.5 through {time_end - 0.5}... "
          f"(NEGATIVE_CO2_POST2100={NEGATIVE_CO2_POST2100!r})")
    tp_arr_freeze = np.asarray(f.timepoints)
    freeze_idx = int(np.argmin(np.abs(tp_arr_freeze - 2099.5)))
    if freeze_idx + 1 < len(tp_arr_freeze):
        frozen_slice = f.emissions.isel(timepoints=freeze_idx).copy()  # dims (scenario, config, specie)

        # NEGATIVE_CO2_POST2100. Negative CO2 (in either channel) at 2099.5,
        # frozen as-is for 200+ years, implies sustained net removal at 2100
        # rates for two more centuries -- not physically plausible whether
        # the removal is land-sink (AFOLU channel) or engineered/other
        # (non-AFOLU channel; land sinks saturate, and no removal pathway
        # sustains a constant rate indefinitely). 'clip_afolu' zeroes only
        # negative CO2 AFOLU (the originally-implemented behaviour, kept
        # for the three-way comparison); 'clip_all' zeroes negatives in
        # BOTH CO2 FFI and CO2 AFOLU; 'freeze' leaves both untouched.
        # Positive values are never touched under any setting. Applied to
        # the WHOLE specie slice(s) at once (all scenarios/configs) rather
        # than only to the policies where the channel is actually nonzero
        # -- safe and simpler, since clipping max(0, 0) is a no-op wherever
        # a channel is already zero (Only Fossil's AFOLU; Zero CO2's and
        # Zero CO2 frozen-non-CO2's both) -- confirmed via Check C, which
        # already asserts those channels stay exactly 0.
        _clip_species = {
            'freeze':      [],
            'clip_afolu':  ['CO2 AFOLU'],
            'clip_all':    ['CO2 FFI', 'CO2 AFOLU'],
        }[NEGATIVE_CO2_POST2100]
        for _sp in _clip_species:
            _sp_slice = frozen_slice.sel(specie=_sp)
            _n_clipped = int((_sp_slice.values < 0).sum())
            frozen_slice.loc[dict(specie=_sp)] = _sp_slice.clip(min=0)
            if batch_start_idx == 0:
                print(f"    NEGATIVE_CO2_POST2100={NEGATIVE_CO2_POST2100!r}: {_n_clipped} "
                      f"(scenario, config) {_sp} values at 2099.5 were negative and have been "
                      f"clipped to 0 before freezing forward.")

        f.emissions[dict(timepoints=slice(freeze_idx + 1, None))] = frozen_slice

    # ========================================
    # CHECK C: zeroed species really stay zero through 2299.5
    # ========================================
    # Catches the specific failure mode the freeze-forward step above
    # exists to avoid: a species zeroed only through 2099.5 silently
    # reverting to the SSP2-4.5 baseline afterward. Checked AFTER the
    # freeze-forward step, over every timepoint from policy_start (2026.5)
    # through the run's actual last timepoint (2299.5 when time_end=2300;
    # harmlessly narrower when time_end=2100 during the Check D regression
    # run below).
    # HARMONISED SOURCE SWAP / THE 23 ARMS: rewritten for the 3 zero-family
    # arms (zeroN2O_2026, zeroN2O_nzco2, zeroN2O_nzghg). No CO2 is ever
    # zeroed here (deliberate -- CO2 is identical across all 23 arms, see
    # module docstring). zeroN2O_2026 zeroes from policy_start (2026.5);
    # zeroN2O_nzco2/nzghg zero from THIS SCENARIO'S OWN anchor year, which
    # varies per scenario and may be undefined (arm skipped entirely for
    # this scenario -- see _scenario_skipped_arms) -- so this check is
    # scenario-aware, not a single shared start point.
    _check_c_end = float(tp_arr_freeze[-1])
    for _c6_name in batch_c6_names:
        _skipped_here = _scenario_skipped_arms.get(_c6_name, [])
        _zero_checks = [('zeroN2O_2026', policy_start)]
        if 'zeroN2O_nzco2' not in _skipped_here:
            _a = hlk.get_netzero_co2_year(*_harm_pool.loc[_harm_pool.apply(
                lambda r: f"{r.Model.replace('/', '_').replace(' ', '_')}_{r.Scenario.replace('-', '_')}" == _c6_name,
                axis=1)].iloc[0][["Model", "Scenario"]])
            if _a is not None:
                _zero_checks.append(('zeroN2O_nzco2', _a))
        if 'zeroN2O_nzghg' not in _skipped_here:
            _a = hlk.get_netzero_ghg_year(*_harm_pool.loc[_harm_pool.apply(
                lambda r: f"{r.Model.replace('/', '_').replace(' ', '_')}_{r.Scenario.replace('-', '_')}" == _c6_name,
                axis=1)].iloc[0][["Model", "Scenario"]])
            if _a is not None:
                _zero_checks.append(('zeroN2O_nzghg', _a))
        for _policy, _start_year in _zero_checks:
            _scen_name = f"{_c6_name}_{_policy}"
            _sel = f.emissions.sel(
                scenario=_scen_name, specie='N2O',
                timepoints=slice(_start_year, _check_c_end),
            )
            _vals_np = _sel.values  # (timepoints, config)
            _bad = np.argwhere(_vals_np != 0)
            if _bad.size > 0:
                _tp_i, _cfg_i = _bad[0]
                _bad_tp = float(np.asarray(_sel.timepoints)[_tp_i])
                _bad_cfg = str(np.asarray(_sel.config)[_cfg_i])
                _bad_val = float(_vals_np[_tp_i, _cfg_i])
                raise ValueError(
                    f"CHECK C FAILED: policy={_policy} species=N2O "
                    f"scenario={_scen_name} config={_bad_cfg} "
                    f"timepoint={_bad_tp}: value={_bad_val} "
                    f"(expected exactly 0 from {_start_year} through {_check_c_end})."
                )
    print(f"  Check C passed: all policy-zeroed species are exactly 0 from "
          f"{policy_start} through {_check_c_end}.")

    # ========================================
    # CHECK G/N: PERCENTILE SWEEP -- is FREEZE-FORWARD actually a no-op for
    # the seven percentile arms? "Verify rather than assume" -- same class of
    # check as the production file's Check G, rewritten for this file's arms.
    #
    # This file's situation differs from the dropped ambitious_mitigation
    # arm's. There, the CSV kept declining a further ~0.2% past 2099.5, so
    # freeze-forward was a close-but-not-exact stand-in and the check could
    # only warn. Here the percentile CSV is itself constructed frozen: each
    # column holds its 2100.5 value flat through 2304.5, and the underlying
    # per-member series were frozen at 2099.5 before averaging, so the CSV's
    # 2099.5 and every later value are identical by construction. That makes
    # freeze-forward an EXACT no-op -- which is a claim to test, not to
    # assume, so both halves are checked and either failing is fatal.
    # ========================================
    # (a) HARMONISED SOURCE SWAP: RELAXED from a hard failure to a reported
    # warning, found running the smoke test. This assertion tested a
    # property of the RAW-SPACE percentile CSV's own construction (each
    # column pre-flattened at 2099.5 before this script ever saw it, so
    # the check could assert equality trivially). a6_n2o_percentile_pathways
    # _harmonised.csv (this rewrite's CSV -- manifest Part 4 step 8) was
    # built for harmonised-space percentile-arm derivation generally, not
    # pre-flattened for this specific freeze-forward architecture, so its
    # post-2099.5 values are real (max deviation ~1.4e-3 from the 2099.5
    # value, not the ~1e-9 floating-point noise a true pre-flattened column
    # would show). That does not make this script's OUTPUT wrong: fill()
    # for the pct arms only ever reads policy_start-2099.5 (see the N2O ARMS
    # block above), and the freeze-forward step deliberately holds every
    # species -- N2O included, every arm -- constant from 2099.5 onward
    # regardless of what any input file's own post-2100 shape says (see
    # module docstring, "FROZEN EMISSIONS, NOT RAMP-TO-ZERO"). Part (b)
    # below is the check that actually matters for correctness (does the
    # fill mechanism really hold N2O constant post-2099.5?) and stays a
    # hard failure.
    if batch_start_idx == 0:
        _i_2099_5 = int(np.argmin(np.abs(_n2o_pct_years - 2099.5)))
        for _pct_pol in PCT_POLICIES:
            _col = _n2o_pct_frac[_pct_pol]
            _post = _col[_n2o_pct_years > 2099.5 + 1e-9]
            if not np.array_equal(_post, np.full_like(_post, _col[_i_2099_5])):
                _worst = float(np.max(np.abs(_post - _col[_i_2099_5])))
                print(f"  CHECK N (a) WARNING (not fatal on this path): {_N2O_PCT_CSV_PATH} "
                     f"column {_pct_pol} is not flat after 2099.5 (max deviation {_worst:.3e} "
                     f"from its 2099.5 value {_col[_i_2099_5]:.6g}). This is expected for "
                     f"this rewrite's harmonised percentile file (built for general "
                     f"harmonised-space use, not pre-flattened for this script's specific "
                     f"freeze-forward convention) -- the CSV's post-2099.5 values are never "
                     f"read by this script's fill() calls regardless (see N2O ARMS block), "
                     f"and freeze-forward's actual behaviour is independently verified by "
                     f"part (b) below, not by this CSV-shape check.")
        print(f"  Check N (a): CSV post-2099.5 shape reported above where it deviates from "
              f"flat -- informational only on this path, not fatal.")

    # (b) the filled arrays must actually be held constant post-2099.5
    _pct_freeze_ok = True
    for _c6_name in batch_c6_names:
        for _pct_pol in PCT_POLICIES:
            _scen_name = f"{_c6_name}_{_pct_pol}"
            _sel_da = f.emissions.sel(scenario=_scen_name, specie='N2O',
                                      timepoints=slice(policy_start, _check_c_end))
            _sel = _sel_da.values                      # (timepoints, config)
            _sel_tp = np.asarray(_sel_da.timepoints)
            _freeze_idx_local = int(np.argmin(np.abs(_sel_tp - 2099.5)))
            _freeze_start_val = _sel[_freeze_idx_local:_freeze_idx_local + 1, :]
            _post_freeze = _sel[_freeze_idx_local:, :]
            if not np.array_equal(_post_freeze,
                                  np.broadcast_to(_freeze_start_val, _post_freeze.shape)):
                _pct_freeze_ok = False
                raise ValueError(
                    f"CHECK N FAILED: '{_pct_pol}'/{_scen_name} is NOT held constant from "
                    f"2099.5 through {_check_c_end} -- the shared freeze-forward mechanism is "
                    f"not behaving as it does for every other species; do not trust this arm's "
                    f"post-2100 output."
                )
    if batch_start_idx == 0 and _pct_freeze_ok:
        print(f"  Check N (b) passed: all {len(PCT_POLICIES)} percentile arms are bit-identical "
              f"to their 2099.5 value at every later timepoint through {_check_c_end}.")

    # ========================================
    # CHECK H: CO2 mass balance (two-channel partition, permanent check)
    # ========================================
    # Added 2026-08-14 alongside the two-channel partition -- this is the
    # check that would have caught the original co2_eip_ts mismatch (Regular
    # vs. Only CO2/CO2+SO2/Only Fossil silently running different total CO2
    # for 28.6% of C6 / 36.2% of C3 scenarios), so it stays on permanently
    # rather than being a one-off audit script. Two things verified, both at
    # every timepoint from policy_start through 2099.5, for every scenario
    # in this batch (CO2 is config-invariant, so checking config[0] alone is
    # sufficient and avoids redundant work -- no fill() call anywhere in
    # this file ever passes a config= kwarg for a CO2-carrying policy):
    #   (a) ar6's delivered CO2 (CO2 FFI + CO2 AFOLU) equals co2_total_ts --
    #       i.e. the two-channel split reconstructs the scenario's real
    #       reported total exactly, not approximately. ('ar6' here plays
    #       the role 'regular' plays in the production file -- see module
    #       docstring for why this file's reference arm is named 'ar6'.)
    #   (b) [N2O SWEEP: removed -- referenced 'zero_fossil_energy' /
    #       'only_fossil', which don't exist in this file's 10-policy set.
    #       No analogous complementary-policy pair exists here to check --
    #       all five arms share IDENTICAL CO2 by construction (see the
    #       shared-species fill loop above), which is itself a stronger
    #       invariant than "two policies happen to complement," verified
    #       implicitly every time Check C/the isolation check confirm CO2
    #       doesn't differ across arms.]
    _check_h_atol = 1e-6  # Gt CO2/yr -- tight; these are exact-by-construction identities, not estimates
    _check_h_rep_config = configs[0]
    for _c6_name in batch_c6_names:
        _chan = _co2_channels_by_scenario[_c6_name]
        _n_tp = len(_chan['total'])
        # HARMONISED SOURCE SWAP: window is 2015.5-2099.5, not
        # policy_start-2099.5 -- CO2 is now filled continuously from 2015.5
        # (no gap-fill window; see the shared-species fill loop), so
        # _co2_channels_by_scenario holds the full 2015-2099 range, and the
        # mass-balance check below covers the same range it was filled over.
        _tp_window = tp_arr_freeze[(tp_arr_freeze >= 2015.5) & (tp_arr_freeze <= 2099.5)]
        assert len(_tp_window) == _n_tp, (
            f"CHECK H setup error: timepoint window length ({len(_tp_window)}) doesn't match "
            f"co2_total_ts length ({_n_tp}) for {_c6_name} -- can't align for comparison."
        )

        _reg_ffi = f.emissions.sel(scenario=f"{_c6_name}_ar6", specie='CO2 FFI',
                                    config=_check_h_rep_config, timepoints=_tp_window).values
        _reg_afolu = f.emissions.sel(scenario=f"{_c6_name}_ar6", specie='CO2 AFOLU',
                                      config=_check_h_rep_config, timepoints=_tp_window).values
        _reg_total_delivered = _reg_ffi + _reg_afolu
        _diff_a = np.abs(_reg_total_delivered - _chan['total'].ravel())
        if np.max(_diff_a) > _check_h_atol:
            raise ValueError(
                f"CHECK H FAILED (a): ar6's delivered CO2 (FFI+AFOLU) does not equal "
                f"co2_total_ts for {_c6_name} -- max abs diff {np.max(_diff_a):.6g} Gt CO2/yr "
                f"(atol={_check_h_atol:.0e}). The two-channel split is not reconstructing the "
                f"scenario's real total; do not trust this run until understood."
            )
    if batch_start_idx == 0:
        print(f"  Check H passed: ar6's CO2 FFI+AFOLU reconstructs co2_total_ts exactly "
              f"for every scenario in this batch (within atol={_check_h_atol:.0e} Gt CO2/yr). "
              f"[part (b), Zero Fossil + Only Fossil complementarity, N/A -- those policies "
              f"don't exist in this file's 10-policy set.]")

    # ========================================
    # CHECK E: print the frozen 2099.5 emissions values (first batch only)
    # ========================================
    # One representative scenario, all five policies (N2O SWEEP), across the major
    # driven species -- printed once (first batch's first C6 scenario, not
    # every batch) so the freeze can be sanity-checked by eye. Config is
    # arbitrary (configs[0]): emissions are filled identically across all
    # configs everywhere above (no fill() call here ever passes a
    # config= kwarg), so any single config is exactly representative, not
    # an approximation.
    if batch_start_idx == 0:
        _rep_c6_name = batch_c6_names[0]
        _rep_config = configs[0]
        _rep_species = ['CO2 FFI', 'CO2 AFOLU', 'CH4', 'N2O', 'Sulfur',
                         'BC', 'OC', 'NOx', 'CO', 'VOC']
        print(f"\n  CHECK E: frozen 2099.5 emissions, representative scenario = {_rep_c6_name}")
        # FIX (found by PART 1's empirical Fix-3 verification run): this used
        # to iterate `policies` (== ALL_POLICIES, all 23) unconditionally,
        # but Fix 3 only defines the arms a scenario actually needs -- a
        # no-anchor representative scenario (e.g. C6/C7/C8) has no
        # 'zeroN2O_nzco2'/'zeroN2O_nzghg'/grid_* scenario column in FaIR at
        # all, so sel() raised KeyError. Restrict to the arms actually
        # defined for THIS scenario (computed above, per Fix 3).
        for _policy in _batch_defined_arms[_rep_c6_name]:
            _scen_name = f"{_rep_c6_name}_{_policy}"
            print(f"    {_policy}:")
            for _sp in _rep_species:
                _val = float(f.emissions.sel(
                    scenario=_scen_name, specie=_sp,
                    config=_rep_config, timepoints=2099.5,
                ).values)
                print(f"      {_sp:10s}: {_val:12.4f}")

    # ========================================
    # Configure species configs -- branches on ENSEMBLE
    # ========================================
    print("  Configuring species configs...")
    if ENSEMBLE == 'cummins':
        # Unchanged from before this refactor: FaIR defaults, no per-config
        # overrides (carbon cycle/aerosol/ozone are single best-estimate
        # values for every member -- this IS the structural limitation the
        # calibrated ensemble exists to close, not a bug in this path).
        f.fill_species_configs()
    else:  # 'calibrated'
        # Baseline fill from the (shared, verified) calibration v1.4
        # species-configs file, THEN per-config overrides from the v1.4.0
        # parameter file on top -- mirrors the verified v1.1.0-era tutorial
        # exactly in structure, remapped to v1.4.0's own column names
        # (confirmed 2026-08-12: e.g. "ari BC" -> "ari_BC", "shape Sulfur"
        # -> "aci_shape_so2", "beta" -> "aci_beta").
        f.fill_species_configs(filename=CALIBRATED_SPECIES_FILE)

        # carbon cycle (CO2) -- vectorized across all configs at once,
        # since `configs` is exactly df_calibrated.index in the same order
        # (fill() broadcasts a bare array across the config axis by
        # position, matching the official fair-calibrate convention).
        fill(f.species_configs["iirf_0"], df_calibrated["cc_r0"].values, specie="CO2")
        fill(f.species_configs["iirf_airborne"], df_calibrated["cc_rA"].values, specie="CO2")
        fill(f.species_configs["iirf_uptake"], df_calibrated["cc_rU"].values, specie="CO2")
        fill(f.species_configs["iirf_temperature"], df_calibrated["cc_rT"].values, specie="CO2")

        # aerosol-cloud interactions
        fill(f.species_configs["aci_scale"], df_calibrated["aci_beta"].values)
        fill(f.species_configs["aci_shape"], df_calibrated["aci_shape_so2"].values, specie="Sulfur")
        fill(f.species_configs["aci_shape"], df_calibrated["aci_shape_bc"].values, specie="BC")
        fill(f.species_configs["aci_shape"], df_calibrated["aci_shape_oc"].values, specie="OC")

        # aerosol-radiation interactions
        for _sp in ("BC", "OC", "Sulfur", "NOx", "VOC", "NH3", "CH4", "N2O",
                    "Equivalent effective stratospheric chlorine"):
            fill(f.species_configs["erfari_radiative_efficiency"],
                 df_calibrated[f"ari_{_sp}"].values, specie=_sp)

        # ozone
        for _sp in ("CH4", "N2O", "Equivalent effective stratospheric chlorine",
                    "CO", "VOC", "NOx"):
            fill(f.species_configs["ozone_radiative_efficiency"],
                 df_calibrated[f"o3_{_sp}"].values, specie=_sp)

        # forcing scale (Volcanic/Solar excluded here deliberately -- those
        # are applied directly to f.forcing above via fscale_Volcanic/
        # fscale_solar_amplitude/fscale_solar_trend, not through
        # species_configs["forcing_scale"], matching the verified official
        # convention: Volcanic/Solar are forcing-mode, not emissions-mode,
        # species, and get their scale factors multiplied into the raw
        # forcing series directly rather than via this species-config path)
        for _sp in ("CH4", "N2O", "Stratospheric water vapour", "Land use",
                    "Light absorbing particles on snow and ice", "CO2"):
            fill(f.species_configs["forcing_scale"],
                 df_calibrated[f"fscale_{_sp}"].values, specie=_sp)
        # halogenated gases all share one scale factor
        for _sp in _HALOGENATED_GASES:
            fill(f.species_configs["forcing_scale"],
                 df_calibrated["fscale_minorGHG"].values, specie=_sp)

        # initial (1750) CO2 concentration
        fill(f.species_configs["baseline_concentration"],
             df_calibrated["cc_co2_concentration_1750"].values, specie="CO2")

        # CH4 lifetime sensitivity refinements (single shared best-estimate
        # row, not per-config -- see CONFIGURATION section comment for why
        # "base" is deliberately omitted)
        fill(f.species_configs["ch4_lifetime_chemical_sensitivity"],
             _ch4_lifetime_v140["CH4"], specie="CH4")
        fill(f.species_configs["ch4_lifetime_chemical_sensitivity"],
             _ch4_lifetime_v140["N2O"], specie="N2O")
        fill(f.species_configs["ch4_lifetime_chemical_sensitivity"],
             _ch4_lifetime_v140["NOx"], specie="NOx")
        fill(f.species_configs["ch4_lifetime_chemical_sensitivity"],
             _ch4_lifetime_v140["VOC"], specie="VOC")
        fill(f.species_configs["ch4_lifetime_chemical_sensitivity"],
             _ch4_lifetime_v140["HC"], specie="Equivalent effective stratospheric chlorine")
        # No specie= kwarg: this species_config parameter has no specie
        # dimension at all (config-only -- confirmed 2026-08-12), unlike
        # ch4_lifetime_chemical_sensitivity above; it's implicitly
        # understood to apply to CH4's own lifetime only.
        fill(f.species_configs["lifetime_temperature_sensitivity"],
             _ch4_lifetime_v140["temp"])

    initialise(f.concentration, f.species_configs['baseline_concentration'])
    initialise(f.forcing, 0)
    initialise(f.temperature, 0)
    initialise(f.cumulative_emissions, 0)
    initialise(f.airborne_emissions, 0)

    # ========================================
    # Configure climate configs (+ seed) -- branches on ENSEMBLE
    # ========================================
    print("  Configuring climate models...")
    if ENSEMBLE == 'cummins':
        # Unchanged from before this refactor.
        seed = 1355763

        for config in configs:
            model, run = config.split('_')
            condition = (df_climate['model'] == model) & (df_climate['run'] == run)
            fill(f.climate_configs['ocean_heat_capacity'],
                 df_climate.loc[condition, 'C1':'C3'].values.squeeze(), config=config)
            fill(f.climate_configs['ocean_heat_transfer'],
                 df_climate.loc[condition, 'kappa1':'kappa3'].values.squeeze(), config=config)
            fill(f.climate_configs['deep_ocean_efficacy'],
                 df_climate.loc[condition, 'epsilon'].values[0], config=config)
            fill(f.climate_configs['gamma_autocorrelation'],
                 df_climate.loc[condition, 'gamma'].values[0], config=config)
            fill(f.climate_configs['sigma_eta'],
                 df_climate.loc[condition, 'sigma_eta'].values[0], config=config)
            fill(f.climate_configs['sigma_xi'],
                 df_climate.loc[condition, 'sigma_xi'].values[0], config=config)
            fill(f.climate_configs['stochastic_run'], True, config=config)
            fill(f.climate_configs['use_seed'], True, config=config)
            fill(f.climate_configs['seed'], seed, config=config)
            seed = seed + 399

    else:  # 'calibrated'
        # Vectorized across all 841 configs at once (bare fill(), no loop),
        # matching the official fair-calibrate convention exactly. Seed
        # comes from the calibration file's OWN seed column -- per the
        # user's resolution, the calibrated path uses its native seed
        # source (reproducing the official ensemble exactly) rather than
        # this script's 1355763+399*i scheme, which stays exclusive to the
        # Cummins path. Confirmed 2026-08-12 these aren't arbitrarily
        # different: fair-calibrate's own 04_dump-calibration.py computes
        # `seed = 1355763 + 399 * valid_all` -- the same formula, applied
        # to posterior-accepted run IDs instead of a sequential loop index.
        fill(f.climate_configs["ocean_heat_capacity"],
             df_calibrated.loc[:, "clim_c1":"clim_c3"].values)
        fill(f.climate_configs["ocean_heat_transfer"],
             df_calibrated.loc[:, "clim_kappa1":"clim_kappa3"].values)
        fill(f.climate_configs["deep_ocean_efficacy"], df_calibrated["clim_epsilon"].values)
        fill(f.climate_configs["gamma_autocorrelation"], df_calibrated["clim_gamma"].values)
        fill(f.climate_configs["sigma_eta"], df_calibrated["clim_sigma_eta"].values)
        fill(f.climate_configs["sigma_xi"], df_calibrated["clim_sigma_xi"].values)
        fill(f.climate_configs["forcing_4co2"], df_calibrated["clim_F_4xCO2"].values)
        fill(f.climate_configs["seed"], df_calibrated["seed"].values)
        fill(f.climate_configs["stochastic_run"], True)
        fill(f.climate_configs["use_seed"], True)

    # Run FaIR
    print("  Running FaIR...")
    f.run()
    print("  Complete!")

    # ========================================
    # CHECK B: no NaN anywhere in the temperature output
    # ========================================
    _nan_by_sc = f.temperature.isnull().any(dim=['timebounds', 'layer'])  # (scenario, config)
    if bool(_nan_by_sc.any()):
        _bad_idx = np.argwhere(_nan_by_sc.values)
        _bad_pairs = [
            (str(np.asarray(_nan_by_sc.scenario)[_i]), str(np.asarray(_nan_by_sc.config)[_j]))
            for _i, _j in _bad_idx
        ]
        raise ValueError(
            f"CHECK B FAILED: NaN found in f.temperature for "
            f"{len(_bad_pairs)} (scenario, config) pair(s): {_bad_pairs[:20]}"
            f"{' ...(truncated)' if len(_bad_pairs) > 20 else ''}"
        )
    print("  Check B passed: no NaN in temperature output.")

    # Extract results
    timebounds = f.timebounds.copy()
    timepoints = f.timepoints.copy()

    # Store results by policy. HARMONISED SOURCE SWAP / STEP 8 (forcing
    # channels, manifest instructions): forcing_n2o (single specie) is
    # replaced by forcing_all -- the FULL specie dimension of f.forcing,
    # not a curated list. BC/OC/Sulfur/VOC are precursors with no forcing
    # channel of their own; their effect appears through
    # Aerosol-radiation interactions / Aerosol-cloud interactions / Ozone,
    # which saving the full dimension captures correctly (those ARE species
    # in f.forcing's specie axis). forcing_total (f.forcing_sum) kept
    # alongside it for the summation gate (checked after this function
    # returns, on the smoke-test category only).
    _forcing_specie_names = np.asarray([str(s) for s in f.forcing.specie.values])
    results = {p: {'temp': [], 'co2_ffi': [], 'co2_afolu': [], 'ch4': [], 'n2o': [], 'sulfur': [],
                    'concentration_n2o': [], 'concentration_co2': [], 'forcing_all': [], 'forcing_total': []}
               for p in ALL_POLICIES}

    weights_51yr = np.ones(52)
    weights_51yr[0] = 0.5
    weights_51yr[-1] = 0.5

    for c6_name in batch_c6_names:
        _skipped_here = _scenario_skipped_arms.get(c6_name, [])
        for policy in policies:
            if policy in _skipped_here:
                # HARMONISED SOURCE SWAP / THE 23 ARMS: this arm was
                # skipped (no net-zero anchor for this scenario) -- its
                # FaIR column ran (holding 'ar6'-identical N2O, never a
                # fabricated value) but is excluded from results/output
                # here, not saved as if it were a distinct real arm.
                continue
            scenario_name = f"{c6_name}_{policy}"

            # Temperature
            temp = (
                    f.temperature.loc[dict(scenario=scenario_name, layer=0)]
                    - np.average(
                f.temperature.loc[
                    dict(scenario=scenario_name, timebounds=np.arange(1850, 1902), layer=0)
                ],
                weights=weights_51yr,
                axis=0,
            )
            )
            results[policy]['temp'].append(temp)

            # Emissions
            results[policy]['co2_ffi'].append(
                f.emissions.loc[dict(scenario=scenario_name, specie='CO2 FFI')]
            )
            results[policy]['co2_afolu'].append(
                f.emissions.loc[dict(scenario=scenario_name, specie='CO2 AFOLU')]
            )
            results[policy]['ch4'].append(
                f.emissions.loc[dict(scenario=scenario_name, specie='CH4')]
            )
            results[policy]['n2o'].append(
                f.emissions.loc[dict(scenario=scenario_name, specie='N2O')]
            )
            results[policy]['sulfur'].append(
                f.emissions.loc[dict(scenario=scenario_name, specie='Sulfur')]
            )

            # N2O SWEEP: concentration/forcing, on timebounds like
            # temperature (confirmed directly against the installed FaIR
            # version's DataArray dims -- concentration/forcing/forcing_sum
            # all carry a 'timebounds' axis, same as temperature; only
            # emissions is on 'timepoints'). No baseline subtraction here
            # (unlike temperature above) -- concentration and forcing are
            # already absolute physical quantities, not anomalies.
            results[policy]['concentration_n2o'].append(
                f.concentration.loc[dict(scenario=scenario_name, specie='N2O')]
            )
            results[policy]['concentration_co2'].append(
                f.concentration.loc[dict(scenario=scenario_name, specie='CO2')]
            )
            results[policy]['forcing_all'].append(
                f.forcing.loc[dict(scenario=scenario_name)]  # (timebounds, config, specie) -- FULL dimension
            )
            results[policy]['forcing_total'].append(
                f.forcing_sum.loc[dict(scenario=scenario_name)]
            )

    # Concatenate along config axis. forcing_all is (timebounds, config,
    # specie) per scenario -- concatenated on axis=1 (config) same as
    # everything else; the specie axis (axis=2) stays intact.
    for policy in policies:
        for key in results[policy]:
            if not results[policy][key]:
                continue  # every scenario in this batch skipped this arm
            _axis = 1
            results[policy][key] = np.concatenate(results[policy][key], axis=_axis)

    # Clean up
    del f
    gc.collect()

    # `configs` returned too (item 1, raw-output saving): identical every
    # batch (climate ensemble membership is independent of which C6
    # scenarios are in this batch -- see the `f.define_configs(configs)`
    # call above), so any caller wanting to save config identifiers can take
    # them from any one batch's return value.
    # HARMONISED SOURCE SWAP / THE 23 ARMS: _scenario_skipped_arms and
    # _forcing_specie_names also returned -- the save step needs both (which
    # arms to skip writing per scenario; what each forcing_all specie slot
    # means).
    return results, timebounds, timepoints, configs, _scenario_skipped_arms, _forcing_specie_names


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("RUNNING C6 SCENARIOS THROUGH FAIR (NO CDR)")
    print("=" * 60)

    # ============================================================
    # CHECK D: pre-2100 regression test
    # ============================================================
    # Processes the FIRST BATCH ONLY twice -- once with the time axis
    # ending at 2100, once at 2300 -- and compares the resulting arrays
    # over the shared 1750-2100 range. In principle this should hold
    # exactly: FaIR's stochastic ensemble noise is drawn once per run via a
    # seeded PRNG (scipy.stats.multivariate_normal.rvs(size=n_timesteps,
    # random_state=seed) inside energy_balance_model.py), and a seeded
    # PRNG's output prefix is identical regardless of how many total draws
    # are requested -- so a longer run cannot legitimately change earlier
    # results. Emissions before 2100 are also completely untouched by the
    # freeze-forward step (it only ever writes to timepoints AFTER 2099.5).
    #
    # In practice (checked 2026-08-11), np.array_equal (true bit-identical)
    # FAILS: temperature differs by ~1e-15-2.7e-15 degC at a handful of
    # scattered pre-2100 years per policy -- right at double-precision
    # epsilon (2.22e-16) times a small integer multiple, the signature of
    # floating-point reassociation noise (same math, different
    # summation/vectorization order), not a logic error. Two things
    # support this over an actual backward leak: (1) every EMISSIONS array
    # (co2_ffi, co2_afolu, ch4, n2o, sulfur) matches exactly -- only `temp`
    # (the EBM3 stochastic integration output) ever differs, and (2) the
    # mismatches land at essentially random years scattered across
    # 1750-2100, not concentrated at the 2099.5/2100 boundary where a real
    # backward leak from the freeze-forward step would show up. Best
    # explanation: FaIR's internal EBM3 integration processes the whole
    # time axis as one vectorized array operation, and a 550-element array
    # can take a different internal BLAS/vectorization path than a
    # 350-element one, producing bit-level (not value-level) differences
    # even though the math and random draws are identical.
    #
    # Given that, this check uses a tight numerical tolerance rather than
    # true bit-identical equality -- np.allclose(atol=1e-9, rtol=0).
    # rtol is explicitly zeroed rather than left at numpy's default 1e-5:
    # np.allclose's actual pass condition is
    #   |a - b| <= atol + rtol * |b|
    # so with the default rtol=1e-5 left in place, comparing values around
    # ~3 degC would give an effective tolerance of ~3e-5 degC -- three
    # orders of magnitude looser than "atol=1e-9" implies on its own, and
    # not what this check is meant to enforce. With rtol=0 the pass
    # condition reduces to exactly |a - b| <= atol, i.e. a pure absolute
    # tolerance -- roughly six orders of magnitude looser than the ~1e-15
    # noise actually observed, so it stays essentially as strict as
    # bit-identical for catching any PRACTICALLY meaningful leak, while not
    # failing on floating-point noise that doesn't reflect anything
    # actually wrong. Confirmed with the user (2026-08-11) rather than
    # silently loosened.
    #
    # This runs BEFORE the main batch loop below so that a genuine failure
    # is caught immediately, not after a long 77-scenario run completes.
    _CHECK_D_ATOL = 1e-9
    if RUN_REGRESSION_CHECK:
        print("\n" + "=" * 60)
        print("CHECK D: pre-2100 regression test (first batch, 2100-run vs 2300-run)")
        print("=" * 60)

        _reg_batch_end = min(BATCH_SIZE, n_c6_scenarios)
        _reg_policies = ALL_POLICIES  # N2O SWEEP: was a separate hardcoded 7-policy list; now just aliases the single source of truth

        print(f"  Running scenarios 0-{_reg_batch_end - 1} with time_end=2100...")
        _res_2100, _tb_2100, _tp_2100, _cfgs_2100, _skip_2100, _fsp_2100 = process_c6_batch(0, _reg_batch_end, time_end=2100)
        print(f"  Running scenarios 0-{_reg_batch_end - 1} with time_end=2300...")
        _res_2300, _tb_2300, _tp_2300, _cfgs_2300, _skip_2300, _fsp_2300 = process_c6_batch(0, _reg_batch_end, time_end=2300)

        _tb_2100_arr = np.asarray(_tb_2100)
        _tb_2300_arr = np.asarray(_tb_2300)
        _tp_2100_arr = np.asarray(_tp_2100)
        _tp_2300_arr = np.asarray(_tp_2300)

        # Indices into the 2300-run's arrays that correspond exactly to
        # each of the 2100-run's timebounds/timepoints (both grids share
        # the same 1750-2100 spacing, so this should be an exact match,
        # not an interpolation -- argmin-of-abs-diff is just a robust way
        # to find that exact match without assuming array alignment).
        _tb_shared_idx = np.array([int(np.argmin(np.abs(_tb_2300_arr - t))) for t in _tb_2100_arr])
        _tp_shared_idx = np.array([int(np.argmin(np.abs(_tp_2300_arr - t))) for t in _tp_2100_arr])

        # N2O SWEEP: 'temp' plus the four new concentration/forcing arrays
        # are all on timebounds (confirmed directly against the installed
        # FaIR version's DataArray dims, same check used when adding them
        # to `results` above) -- only the original five emissions keys
        # (co2_ffi/co2_afolu/ch4/n2o/sulfur) are on timepoints. Branching on
        # key name explicitly here (not just 'temp') so this regression
        # check aligns each new array against the RIGHT shared-index map --
        # using the timepoints map for a timebounds-shaped array would
        # either shape-mismatch or silently compare the wrong years.
        _TIMEBOUNDS_KEYS = {'temp', 'concentration_n2o', 'concentration_co2', 'forcing_all', 'forcing_total'}
        _all_match = True
        for _policy in _reg_policies:
            for _key in _res_2100[_policy]:
                _a = _res_2100[_policy][_key]
                if isinstance(_a, list) and len(_a) == 0:
                    # HARMONISED SOURCE SWAP / THE 23 ARMS: this arm was
                    # skipped for every scenario in the regression-check
                    # batch (no net-zero anchor) -- nothing to compare.
                    continue
                if _key in _TIMEBOUNDS_KEYS:
                    _b = _res_2300[_policy][_key][_tb_shared_idx, :]
                    _year_arr = _tb_2100_arr
                else:
                    _b = _res_2300[_policy][_key][_tp_shared_idx, :]
                    _year_arr = _tp_2100_arr

                if not np.allclose(_a, _b, atol=_CHECK_D_ATOL, rtol=0, equal_nan=True):
                    _all_match = False
                    _diff = np.abs(_a - _b)
                    _nan_a, _nan_b = int(np.isnan(_a).sum()), int(np.isnan(_b).sum())
                    if _nan_a or _nan_b:
                        # HARMONISED SOURCE SWAP / STEP 8: found running the
                        # smoke test -- NaN in a forcing_all specie channel
                        # (or elsewhere) was silently turning this check's
                        # own diagnostic code into an IndexError
                        # (np.max/argwhere both mishandle an all-NaN
                        # reduction) rather than reporting the real problem.
                        # Reported explicitly now instead.
                        print(f"  MISMATCH in {_policy}/{_key}: NaN present "
                              f"(_a has {_nan_a}, _b has {_nan_b} of {_a.size}) -- "
                              f"cannot compute a max-diff location; investigate this "
                              f"key/policy directly before trusting this run.")
                        continue
                    _max_diff = float(np.max(_diff))
                    _first_bad = np.argwhere(_diff == _max_diff)[0]
                    _bad_year = _year_arr[_first_bad[0]]
                    print(f"  MISMATCH in {_policy}/{_key}: max abs diff = {_max_diff:.6g} "
                          f"(exceeds atol={_CHECK_D_ATOL:.0e}, rtol=0) at year {_bad_year} (first occurrence)")

        if _all_match:
            print(f"  CHECK D PASSED: all pre-2100 results match within "
                  f"atol={_CHECK_D_ATOL:.0e}, rtol=0 (pure absolute tolerance, "
                  f"no relative-tolerance component) between the 2100-run and "
                  f"2300-run (floating-point reassociation noise at the ~1e-15 "
                  f"level is expected and does not fail this check -- see comment above).")
        else:
            raise ValueError(
                f"CHECK D FAILED: the 2300-run's pre-2100 results differ from the "
                f"2100-run's by more than atol={_CHECK_D_ATOL:.0e} (rtol=0) -- see "
                f"mismatches printed above. This exceeds ordinary floating-point "
                f"noise; the extension may have leaked a value backward in time. "
                f"Do not trust this run's output until the cause is found."
            )

        del _res_2100, _res_2300, _tb_2100, _tb_2300, _tp_2100, _tp_2300
        gc.collect()

    # ============================================================
    # ITEMS 4.2/4.3: incremental per-scenario raw output + resume + timestamped,
    # flushed progress logging + peak-memory-per-batch reporting.
    # ============================================================
    # Rationale (cluster sweep, ~10 hours unattended): a run that only ever
    # writes output once at the very end loses ALL completed work on a
    # crash at hour 8. Every scenario's raw output is now written to disk
    # the moment that scenario's FaIR run completes -- a crash costs at
    # most the scenario in progress, not the run. On restart, already-
    # written scenario files are detected and skipped (logged explicitly),
    # so a re-launch resumes rather than restarts. `all_results` (needed by
    # the summary-stats/figure code below, which expects the full
    # concatenated-across-scenarios array) is reconstructed AFTER the loop
    # by reloading the per-scenario files from disk -- cheap local I/O --
    # rather than being accumulated in memory scenario-by-scenario, so
    # memory stays bounded by ONE scenario's state at a time during the
    # (many-hour) compute phase, not by the whole category's.
    _raw_out_dir = "raw_output"
    os.makedirs(_raw_out_dir, exist_ok=True)
    _per_scenario_dir = os.path.join(_raw_out_dir, "_per_scenario")
    os.makedirs(_per_scenario_dir, exist_ok=True)

    def _scenario_raw_path(c6_name):
        return os.path.join(_per_scenario_dir, f"{OUTPUT_PREFIX}scenario_{c6_name}.npz")

    # ------------------------------------------------------------
    # V2 FIX (resume validation): a truncated/corrupt .npz still passes
    # os.path.exists() -- that is exactly what happened to a C2 scenario
    # file after a mid-write cancellation: resume saw the file, counted the
    # scenario done, skipped it, then the job burned 12.5 hours on other
    # scenarios before dying at consolidation with zipfile.BadZipFile. Six
    # jobs have now been killed mid-flight (SLURM wall-time or cancellation)
    # -- every one of those is a chance for a channel file (not just a
    # per-scenario file) to be left truncated too, since C1/C4/C5/C7 died
    # IN CONSOLIDATION, i.e. quite possibly mid-np.savez_compressed() on a
    # channel file. This helper is now the ONLY way "is this file done"
    # gets asked anywhere in this file (per-scenario save, non-forcing
    # channel save, forcing channel save) -- opening an .npz and listing
    # its keys costs milliseconds; treating a file that fails to open as
    # ABSENT (not done) costs one recompute, not hours of silently
    # corrupted or crashed-on later output.
    # ------------------------------------------------------------
    def _npz_is_valid(path, required_keys=None):
        """True iff `path` exists, opens as a real .npz, and (if given)
        contains every name in `required_keys`. Any exception opening or
        reading it -- BadZipFile, EOFError, KeyError, whatever a partial
        write produces -- means "treat as absent," never "trust it"."""
        if not os.path.exists(path):
            return False
        try:
            with np.load(path, allow_pickle=False) as _d:
                if required_keys is not None:
                    _present = set(_d.files)
                    _missing = [k for k in required_keys if k not in _present]
                    if _missing:
                        return False
                else:
                    # No specific keys asked for -- still force real
                    # decompression of the central directory (what
                    # BadZipFile/EOFError actually trigger on), not just a
                    # stat() that a truncated file would still pass.
                    _ = _d.files
            return True
        except Exception as _e:
            _log(f"  VALIDATION: {path} failed to open/read ({_e!r}) -- "
                 f"treating as ABSENT, will (re)compute.")
            return False

    def _atomic_savez_compressed(path, **kwargs):
        """Same np.savez_compressed(path, **kwargs), but via a temp file in
        the SAME directory + os.replace() -- matches the pattern already
        used in detect_netzero_ghg.py for its CSV output. A process killed
        (SLURM wall-time, cancellation) mid-write leaves the .tmp file
        behind, never a truncated file at `path` itself -- so resume's
        validity check above never needs to catch a half-written FINAL
        file, only clean up an orphaned .tmp (harmless, never read by
        anything).

        BUG FOUND WRITING THIS FIX (caught by actually running it end-to-
        end against synthetic data, not just reading the code -- see the
        report): the temp suffix MUST end in exactly '.npz', or
        np.savez(_compressed)() silently treats the given path as missing
        that extension and writes to `path + '.npz'` instead -- a DIFFERENT
        file than the one just created by mkstemp(). The result: the
        mkstemp()-created file stays 0 bytes, THAT is what os.replace()
        moves into place, and the real compressed data is orphaned at a
        second, never-cleaned-up path. Every write via this function was
        silently producing an empty "final" file until this suffix was
        fixed -- confirmed by writing 1,050 synthetic channel files this
        way, then finding every single one fail _npz_is_valid() on the
        very next resume pass. Suffix now ends in '.npz' so numpy never
        redirects it."""
        _dir = os.path.dirname(path) or "."
        _fd, _tmp = tempfile.mkstemp(dir=_dir, prefix=".tmp_", suffix=".partial.npz")
        os.close(_fd)
        try:
            np.savez_compressed(_tmp, **kwargs)
            os.replace(_tmp, path)
        except BaseException:
            # BaseException, not Exception: a SIGTERM-driven KeyboardInterrupt
            # (or the process just dying) must still not leave `path` written
            # half-done -- but cleaning up the .tmp itself is best-effort
            # only, since the process may not get to run this at all if it's
            # SIGKILLed rather than SIGTERMed (the orphaned .tmp is harmless
            # either way, per the docstring above).
            try:
                os.remove(_tmp)
            except OSError:
                pass
            raise

    def _log(msg):
        # Flushed, timestamped -- so a tail'd cluster log shows real-time
        # progress and a hang (no new timestamps) is visually distinct
        # from slow-but-alive progress (timestamps still advancing).
        print(f"[{_dt.datetime.now().isoformat(timespec='seconds')}] {msg}", flush=True)

    def _peak_memory_mb():
        # `resource` is stdlib, Unix-only (fine for a cluster target).
        # ru_maxrss units differ by platform: KB on Linux, bytes on macOS
        # -- both converted to MB here, with the platform noted so a
        # cluster (Linux) reading a mac-generated log isn't misled.
        try:
            import resource
            raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes (divide by 1024*1024 for MB); Linux
            # reports KB (divide by 1024 for MB) -- verified against this
            # run's actual RSS (checked with `ps`, not assumed from docs
            # alone), since this was wrong (swapped) on the first attempt.
            divisor = 1024.0 * 1024.0 if _sys_early.platform == 'darwin' else 1024.0
            unit = 'bytes (macOS)' if _sys_early.platform == 'darwin' else 'KB (Linux)'
            return raw / divisor, unit
        except ImportError:
            return None, None  # not available (e.g. Windows) -- reported as unknown, not guessed

    if MEMORY_EFFICIENT:
        n_batches = (n_c6_scenarios + BATCH_SIZE - 1) // BATCH_SIZE
        # Per-scenario saving below writes one file per c6_name in each
        # batch regardless of BATCH_SIZE, so it works for both BATCH_SIZE=1
        # ('calibrated', the sweep's ensemble -- resume granularity is
        # exactly one scenario) and BATCH_SIZE=5 ('cummins' -- resume
        # granularity is one BATCH of 5 scenarios, since a partially-run
        # batch that crashed mid-FaIR-run has no scenario files written yet).
        batch_configs = None
        timebounds = timepoints = None
        n_skipped = 0
        n_run = 0

        for batch_num in range(n_batches):
            batch_start = batch_num * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, n_c6_scenarios)
            batch_c6_names_here = c6_scenario_names[batch_start:batch_end]

            # Resume: skip this batch entirely if every scenario in it
            # already has a raw output file on disk. V2: validated, not
            # just os.path.exists() -- a truncated file (mid-write kill)
            # must NOT be treated as done (see _npz_is_valid's docstring;
            # this is the exact bug that cost 12.5 hours on C2).
            already_done = [_npz_is_valid(_scenario_raw_path(n)) for n in batch_c6_names_here]
            if all(already_done) and len(already_done) > 0:
                _log(f"Batch {batch_num + 1}/{n_batches} ({', '.join(batch_c6_names_here)}): "
                     f"SKIPPED, already completed (resume)")
                n_skipped += 1
                continue

            _log(f"Batch {batch_num + 1}/{n_batches} starting ({', '.join(batch_c6_names_here)})")
            (batch_results, timebounds, timepoints, batch_configs,
             _batch_skipped_arms, _forcing_specie_names) = process_c6_batch(batch_start, batch_end)
            n_run += 1

            peak_mb, peak_unit = _peak_memory_mb()
            peak_str = f"{peak_mb:.0f} MB ({peak_unit})" if peak_mb is not None else "unavailable"
            _log(f"Batch {batch_num + 1}/{n_batches} FaIR run complete -- peak memory so far: {peak_str}")

            # Write each scenario in this batch immediately (BATCH_SIZE==1
            # for calibrated -- the sweep's setting -- so this is exactly
            # one scenario; BATCH_SIZE>1 for cummins writes the whole
            # batch's scenarios together here, one npz per scenario still).
            _tb_arr_save = np.asarray(timebounds).astype(np.float32)
            _tp_arr_save = np.asarray(timepoints).astype(np.float32)
            _config_ids_save = np.asarray([str(c) for c in batch_configs])
            _n_cfg_save = len(batch_configs)
            for _local_i, _c6_name in enumerate(batch_c6_names_here):
                _path = _scenario_raw_path(_c6_name)
                if _npz_is_valid(_path):
                    continue  # already written (and validated) by a prior partial run of this exact batch
                _this_skipped = set(_batch_skipped_arms.get(_c6_name, []))
                _save_kwargs = {
                    'timebounds': _tb_arr_save, 'timepoints': _tp_arr_save,
                    'config_ids': _config_ids_save,
                    'scenario_id': np.asarray([_c6_name]),
                    'forcing_specie_names': _forcing_specie_names,
                    'skipped_arms': np.asarray(sorted(_this_skipped)),
                    'axis_order_temperature': np.asarray(["timebounds", "config"]),
                    'axis_order_emissions': np.asarray(["timepoints", "config"]),
                    'axis_order_concentration': np.asarray(["timebounds", "config"]),
                    # HARMONISED SOURCE SWAP / STEP 8: forcing_all carries a
                    # THIRD axis (specie) -- forcing_total stays 2D.
                    'axis_order_forcing_all': np.asarray(["timebounds", "config", "specie"]),
                    'axis_order_forcing_total': np.asarray(["timebounds", "config"]),
                }
                _n_scen_here = len(batch_c6_names_here)
                for _policy in ALL_POLICIES:
                    if _policy in _this_skipped:
                        continue  # not run for this scenario -- no arrays to save
                    _temp_flat = batch_results[_policy]['temp']  # (timebounds, n_scen_in_batch*n_cfg)
                    _temp_3d = _temp_flat.reshape(_temp_flat.shape[0], _n_scen_here, _n_cfg_save)
                    _save_kwargs[f'{_policy}__temperature'] = _temp_3d[:, _local_i, :].astype(np.float32)
                    for _key in ('co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur',
                                'concentration_n2o', 'concentration_co2', 'forcing_total'):
                        _flat = batch_results[_policy][_key]
                        _3d = _flat.reshape(_flat.shape[0], _n_scen_here, _n_cfg_save)
                        _save_kwargs[f'{_policy}__{_key}'] = _3d[:, _local_i, :].astype(np.float32)
                    # forcing_all: (timebounds, n_scen*n_cfg, n_specie) -> 4D reshape, full specie dim kept.
                    _fflat = batch_results[_policy]['forcing_all']
                    _n_specie = _fflat.shape[-1]
                    _f4d = _fflat.reshape(_fflat.shape[0], _n_scen_here, _n_cfg_save, _n_specie)
                    _save_kwargs[f'{_policy}__forcing_all'] = _f4d[:, _local_i, :, :].astype(np.float32)
                _atomic_savez_compressed(_path, **_save_kwargs)  # V2: atomic (temp + os.replace)
            _log(f"Batch {batch_num + 1}/{n_batches}: wrote raw output for "
                 f"{len(batch_c6_names_here)} scenario(s) to {_per_scenario_dir}/")

            del batch_results
            gc.collect()

        _log(f"All batches processed: {n_run} run, {n_skipped} skipped (resumed).")

        # Reconstruct all_results by reloading every scenario's file -- cheap
        # local I/O, keeps the downstream summary-stats/figure code (which
        # expects the old concatenated-across-scenarios shape) unchanged.
        _log("Reloading per-scenario raw output to assemble full-category arrays...")
        # HARMONISED SOURCE SWAP / THE 23 ARMS: skip-aware -- a scenario
        # missing a policy's arrays (undefined arm) is simply not included
        # in that policy's stack, rather than every scenario being forced
        # into every policy. `_policy_scenarios[policy]` records which
        # scenario, in what order, actually contributed to each policy's
        # stacked arrays -- needed downstream (STEP 5/6 report code, not
        # touched by this rewrite) to know the scenario axis no longer
        # means "every scenario, in c6_scenario_names order" for every
        # policy uniformly. Reported at consolidation time, not silently
        # assumed.
        all_results = None  # HARMONISED SOURCE SWAP / FIX 2: no longer built in memory for these
                            # 8 keys -- see the channel-wise consolidation loop below. Kept as a
                            # name (set to None) only so later code that checks `all_results is
                            # not None` (none currently does) fails loudly rather than silently
                            # reading stale data if ever added.
        _policy_scenarios = {p: [] for p in ALL_POLICIES}
        _forcing_specie_names_cat = None
        # Cheap first pass: just the small header arrays (skipped_arms,
        # forcing_specie_names, timebounds/timepoints/config_ids) from every
        # scenario file -- NOT the big per-key arrays. This is what used to
        # be fused into the same loop that also loaded all 8 keys into
        # memory; separated out so building _policy_scenarios costs next to
        # nothing, and the big arrays are only ever touched key-by-key below.
        for _c6_name in c6_scenario_names:
            # V2: this scenario's file was validated (opened + keys listed)
            # before being counted "done" in the batch loop above -- but if
            # it was WRITTEN by an earlier, pre-V2 run (or corrupted after
            # the fact), this is where that would surface. Fail loudly and
            # specifically rather than a bare BadZipFile traceback: the fix
            # is to delete this one file and resubmit (the validated resume
            # check above will then recompute just this scenario), not to
            # silently skip it here, which would just leave a gap.
            try:
                _d = np.load(_scenario_raw_path(_c6_name), allow_pickle=False)
                _d.files  # force real decompression of the central directory
            except Exception as _e:
                raise RuntimeError(
                    f"Per-scenario file for {_c6_name!r} "
                    f"({_scenario_raw_path(_c6_name)}) failed to open/read during "
                    f"consolidation's header pass ({_e!r}). It was validated before "
                    f"this run's batch loop treated it as done, so either it was "
                    f"written by a pre-V2 run (no validation existed yet) or it has "
                    f"been corrupted since. FIX: delete this one file and resubmit "
                    f"-- the (validated) resume check will recompute just this "
                    f"scenario, not the whole category."
                ) from _e
            if timebounds is None:
                timebounds = _d['timebounds']
                timepoints = _d['timepoints']
                batch_configs = _d['config_ids']
            if _forcing_specie_names_cat is None:
                _forcing_specie_names_cat = _d['forcing_specie_names']
            _this_skipped = set(_d['skipped_arms'].tolist())
            for _policy in ALL_POLICIES:
                if _policy not in _this_skipped:
                    _policy_scenarios[_policy].append(_c6_name)
            del _d
        # V2: O(1) membership testing below (which policies does scenario X
        # contribute to) -- was an O(n) list scan per lookup, only relevant
        # now that the restructured loops below do this lookup much more
        # often (once per scenario per key, not once per policy total).
        _policy_scenario_sets = {p: set(v) for p, v in _policy_scenarios.items()}
        for _policy in ALL_POLICIES:
            _n_contrib = len(_policy_scenarios[_policy])
            if _n_contrib < n_c6_scenarios:
                _log(f"  policy {_policy}: {_n_contrib}/{n_c6_scenarios} scenarios contributed "
                     f"({n_c6_scenarios - _n_contrib} skipped, no net-zero anchor)")

        # ------------------------------------------------------------
        # FIX 2 -- CHANNEL-WISE CONSOLIDATION FOR THE REMAINING 8 KEYS
        # (temp, co2_ffi, co2_afolu, ch4, n2o, sulfur, concentration_n2o,
        # concentration_co2, forcing_total). Same pattern already built and
        # verified for forcing_all: ONE (policy, key) pair loaded across
        # every contributing scenario, stacked, WRITTEN, released, before
        # moving to the next -- never all 8 keys (or even one key across
        # all 23 policies) held in memory simultaneously.
        #
        # Measured before this fix (single-scenario smoke test, all 8 keys
        # loaded into `all_results` at once, upcast to float64 on reload):
        # see the report accompanying this change for the before/after
        # peak-memory numbers on the same scenario set.
        #
        # A second, independent saving found while implementing this: the
        # old reload path did `.astype(np.float64)` on every array pulled
        # from the float32 per-scenario files -- doubling memory for no
        # reason (nothing downstream needs float64 precision; the
        # per-scenario save already chose float32 deliberately). Consolidation
        # now stays float32 throughout, on top of being channel-wise.
        #
        # Output layout changed as a consequence: one small file per
        # (policy, key) under raw_output/_channels/, matching
        # raw_output/_forcing_channels/'s existing convention, rather than
        # one combined file per policy bundling all 8 keys. STEP 5/6 (Fix 4)
        # reads this new layout.
        # ------------------------------------------------------------
        _OTHER_KEYS = ('temp', 'co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur',
                      'concentration_n2o', 'concentration_co2', 'forcing_total')
        _KEY_SAVE_NAME = {'temp': 'temperature'}  # everything else saves under its own key name
        os.makedirs(os.path.join(_raw_out_dir, "_channels"), exist_ok=True)
        # ------------------------------------------------------------
        # V2 RESTRUCTURE (read-count fix): the old loop was policy-outer,
        # key-inner -- for a category where every scenario carries all 23
        # policies in ONE .npz, that re-opens and re-decompresses each
        # per-scenario file once per (policy, key) pair it appears in, e.g.
        # ~415,000 opens for C3's real dimensions (measured/derived exactly,
        # not the flat 23x70xN estimate -- see the report), instead of the
        # ~305xN_KEYS a single pass per key actually needs. Every per-
        # scenario file already contains EVERY policy's data for a given
        # key, so restructured here as key-outer, scenario-inner: open each
        # scenario's file ONCE per key, and while it's open, pull out
        # every PENDING policy's array for that key -- not just one -- and
        # accumulate all of them in memory simultaneously. Peak memory is
        # bounded by ONE key's data across (up to) all policies at once
        # (measured/projected ~10 GB for C3's largest non-forcing key --
        # see the report), never more than one key at a time, so the
        # memory discipline Fix 2 established is unchanged in kind, only
        # in which axis is held in memory at once (policies instead of
        # scenarios).
        # Resume-aware at the same (policy, key) file granularity as
        # before: a key whose every policy already has a validated channel
        # file needs no scenario file opened for it at all.
        # ------------------------------------------------------------
        _log(f"Channel-wise consolidation (V2: key-outer, one scenario-open "
             f"per key, all pending policies distributed in memory): "
             f"{len(_OTHER_KEYS)} keys...")
        _TIMEPOINTS_KEYS = {'co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur'}
        for _key in _OTHER_KEYS:
            _save_name = _KEY_SAVE_NAME.get(_key, _key)
            _time_axis_name = "timepoints" if _key in _TIMEPOINTS_KEYS else "timebounds"

            _pending_policies = []
            for _policy in ALL_POLICIES:
                if not _policy_scenarios[_policy]:
                    continue
                _chan_path = os.path.join(_raw_out_dir, "_channels",
                                          f"{OUTPUT_PREFIX}{_policy}_{_save_name}_raw.npz")
                if _npz_is_valid(_chan_path, required_keys=[_save_name]):
                    continue  # resume: this (policy, key) already consolidated (and intact)
                _pending_policies.append(_policy)
            if not _pending_policies:
                _log(f"  key {_key}: all policies already consolidated (resume), skipped")
                continue

            _accum = {p: [] for p in _pending_policies}
            _npz_key_of = (lambda p: f'{p}__temperature') if _key == 'temp' else (lambda p: f'{p}__{_key}')
            for _c6_name in c6_scenario_names:
                _needed_here = [p for p in _pending_policies if _c6_name in _policy_scenario_sets[p]]
                if not _needed_here:
                    continue  # this scenario contributes to no pending policy for this key
                _d = np.load(_scenario_raw_path(_c6_name), allow_pickle=False)
                for _policy in _needed_here:
                    # per-scenario arrays are already float32 -- no upcast.
                    _accum[_policy].append(_d[_npz_key_of(_policy)][:, None, :])
                del _d

            for _policy in _pending_policies:
                _contrib = _policy_scenarios[_policy]
                _key_arr = np.concatenate(_accum[_policy], axis=1)  # (time, n_scen, n_cfg), float32
                _chan_path = os.path.join(_raw_out_dir, "_channels",
                                          f"{OUTPUT_PREFIX}{_policy}_{_save_name}_raw.npz")
                _atomic_savez_compressed(
                    _chan_path,
                    **{_save_name: _key_arr},
                    scenario_ids=np.asarray(_contrib),
                    config_ids=np.asarray([str(c) for c in batch_configs]),
                    timebounds=np.asarray(timebounds).astype(np.float32),
                    timepoints=np.asarray(timepoints).astype(np.float32),
                    axis_order=np.asarray([_time_axis_name, "scenario", "config"]),
                )
                del _key_arr
            del _accum
            _log(f"  key {_key}: {len(_pending_policies)} policies written to {_raw_out_dir}/_channels/")

        # ------------------------------------------------------------
        # V2 RESTRUCTURE (the dominant fix -- measured, not estimated; see
        # the report): the old loop was policy-outer, SPECIE-inner, and for
        # EACH of the 61 species it re-opened AND re-decompressed the SAME
        # `{policy}__forcing_all` array (all species together, ~113 MB
        # decompressed at C3's dimensions) just to keep a 1/61 slice of it.
        # That's 61 full decompressions of the same array per (policy,
        # scenario) instead of 1. Measured locally (29 synthetic C8-shaped
        # scenarios, one policy, all 61 species): 68.4s / 1769 decompressions
        # (old) vs 3.45s / 29 decompressions (new) -- 19.8x faster, 61x
        # fewer decompressions. This is a bigger win than the file-open
        # count alone would suggest, and it is specific to forcing_all
        # (the only array that bundles many "keys" -- species -- inside one
        # stored blob per policy; the 9 non-forcing keys don't have this
        # extra layer of redundancy, only the plain re-open one, handled
        # above).
        # Restructured: policy-outer (unchanged), scenario-inner, decompress
        # `{policy}__forcing_all` EXACTLY ONCE per scenario, then slice
        # every PENDING specie out of that one decompressed array in
        # memory. Peak memory: one policy's full species set (up to 61)
        # across that policy's contributing scenarios at once -- measured/
        # projected ~32 GB worst case for C3's largest-contributor policies
        # (see the report) -- well inside the 128G allocation, and still
        # only ONE policy's data in memory at a time, never the whole
        # category. Resume-aware at the same (policy, specie) file
        # granularity as before.
        # ------------------------------------------------------------
        _log(f"Channel-wise forcing consolidation (V2: one scenario-open per "
             f"policy, all pending species sliced from one decompressed "
             f"array): {len(_forcing_specie_names_cat)} species...")
        os.makedirs(os.path.join(_raw_out_dir, "_forcing_channels"), exist_ok=True)
        for _policy in ALL_POLICIES:
            _contrib = _policy_scenarios[_policy]
            if not _contrib:
                continue

            _pending = []  # list of (sp_idx, sp_name, sp_name_safe, chan_path)
            for _sp_idx, _sp_name in enumerate(_forcing_specie_names_cat):
                _sp_name_safe = str(_sp_name).replace(" ", "_").replace("/", "_")
                _chan_path = os.path.join(_raw_out_dir, "_forcing_channels",
                                          f"{OUTPUT_PREFIX}{_policy}_forcing_{_sp_name_safe}_raw.npz")
                if _npz_is_valid(_chan_path, required_keys=['forcing']):
                    continue  # resume: this channel already consolidated (and intact)
                _pending.append((_sp_idx, _sp_name, _sp_name_safe, _chan_path))
            if not _pending:
                _log(f"  {_policy}: all {len(_forcing_specie_names_cat)} forcing channels "
                     f"already consolidated (resume), skipped")
                continue

            _accum = {sp_idx: [] for sp_idx, _, _, _ in _pending}
            for _c6_name in _contrib:
                _d = np.load(_scenario_raw_path(_c6_name), allow_pickle=False)
                _fall = _d[f'{_policy}__forcing_all']  # decompressed ONCE for this scenario
                for _sp_idx, _, _, _ in _pending:
                    _accum[_sp_idx].append(_fall[:, :, _sp_idx].astype(np.float32)[:, None, :])
                del _d, _fall

            for _sp_idx, _sp_name, _sp_name_safe, _chan_path in _pending:
                _specie_arr = np.concatenate(_accum[_sp_idx], axis=1)  # (timebounds, n_scen, n_cfg)
                _atomic_savez_compressed(_chan_path, forcing=_specie_arr,
                                    specie_name=np.asarray([str(_sp_name)]),
                                    scenario_ids=np.asarray(_contrib),
                                    config_ids=np.asarray([str(c) for c in batch_configs]),
                                    timebounds=np.asarray(timebounds).astype(np.float32))
                del _specie_arr
            del _accum
            _log(f"  {_policy}: {len(_pending)} forcing channels written to "
                 f"{_raw_out_dir}/_forcing_channels/")

    else:
        # Process all at once (legacy path -- not the sweep's configuration;
        # BATCH_SIZE=1/calibrated always takes the MEMORY_EFFICIENT branch
        # above, which is where incremental save/resume is implemented).
        # No incremental saving here: a single process_c6_batch(0, n) call
        # can't be split into resumable units.
        # FIX 2 NOTE: since the channel-wise consolidation loop lives inside
        # the MEMORY_EFFICIENT branch above (it reads per-scenario files
        # this branch never writes), this else-branch no longer produces
        # any raw_output/_channels or _forcing_channels files at all -- it
        # was already dead for the real sweep (MEMORY_EFFICIENT=True,
        # BATCH_SIZE=1 for 'calibrated' always take the other branch) and
        # is left as a non-functional placeholder rather than reworked,
        # since fixing it serves no configuration this project actually runs.
        (all_results, timebounds, timepoints, batch_configs,
         _whole_run_skipped_arms, _forcing_specie_names_cat) = process_c6_batch(0, n_c6_scenarios)
        _policy_scenarios = {p: [n for n in c6_scenario_names if p not in _whole_run_skipped_arms.get(n, [])]
                             for p in ALL_POLICIES}

    print("\n" + "=" * 60)
    print("FAIR SIMULATIONS COMPLETE!")
    print("=" * 60)

    # ============================================================
    # ITEM 1 (consolidation pass): temperature + tracked emissions, per
    # policy, across the WHOLE category.
    # ============================================================
    # The actual crash-safe write already happened above, per scenario, as
    # each batch completed (item 4.2) -- this section only re-packages the
    # already-safely-written data (reloaded into `all_results` above) into
    # the original one-file-per-policy layout, for compatibility with
    # existing downstream scripts (e.g. figure_b_c3_vs_c6.py) that expect
    # it. If this section is interrupted, nothing is lost: the per-scenario
    # files under raw_output/_per_scenario/ are already complete and this
    # pass can simply be re-run (cheap local I/O, no FaIR).
    #
    # AXIS ORDER (documented here AND in the loader's docstring below):
    # each saved array is (timebounds, scenario, config) for 'temp', or
    # (timepoints, scenario, config) for the five emissions arrays --
    # timebounds has 1 more point than timepoints (bounds vs. midpoints of
    # the same 1750-time_end run), everything else identical. `scenario`
    # indexes into the saved `scenario_ids` array (the C6/C3 scenario
    # names, in order); `config` indexes into the saved `config_ids` array
    # (climate ensemble member labels, in the SAME order every batch --
    # see process_c6_batch's `configs` return value). float32 throughout:
    # temperature precision beyond ~1e-4 degC is not meaningful here, and
    # it halves the file size relative to FaIR's native float64.
    #
    # One .npz per policy (not one giant file with a policy axis stacked
    # in) -- keeps load time down when a downstream script only wants one
    # or two policies, and avoids introducing a new stacking/reshaping step
    # that isn't already exercised elsewhere in this file.
    # FIX 2: the combined-per-policy save that used to happen here is GONE
    # -- every key (the 8 handled in this section, plus every forcing
    # specie) is now written during the channel-wise consolidation loop
    # above, as soon as that key is available, not held in memory until
    # this later point. This section is now just a summary of what's on
    # disk, computed from files that already exist.
    print("\nSaving raw output (Fix 2: channel-wise, already written above)...")
    _raw_bytes_total = 0
    for _policy in ALL_POLICIES:
        if not _policy_scenarios[_policy]:
            print(f"  {_policy}: 0 contributing scenarios in this category, nothing saved")
            continue
        for _key in _OTHER_KEYS:
            _save_name = _KEY_SAVE_NAME.get(_key, _key)
            _p = os.path.join(_raw_out_dir, "_channels", f"{OUTPUT_PREFIX}{_policy}_{_save_name}_raw.npz")
            if os.path.exists(_p):
                _raw_bytes_total += os.path.getsize(_p)
        for _sp_name in _forcing_specie_names_cat:
            _sp_name_safe = str(_sp_name).replace(" ", "_").replace("/", "_")
            _p = os.path.join(_raw_out_dir, "_forcing_channels",
                              f"{OUTPUT_PREFIX}{_policy}_forcing_{_sp_name_safe}_raw.npz")
            if os.path.exists(_p):
                _raw_bytes_total += os.path.getsize(_p)

    print(f"  Total raw output: {_raw_bytes_total / 1e9:.2f} GB compressed, "
          f"{len(ALL_POLICIES)} policies, {len(_OTHER_KEYS)} + {len(_forcing_specie_names_cat)} "
          f"forcing-specie channels each.")
    print(f"  Load with: np.load('raw_output/_channels/{OUTPUT_PREFIX}<policy>_<key>_raw.npz') "
          f"and np.load('raw_output/_forcing_channels/{OUTPUT_PREFIX}<policy>_forcing_<specie>"
          f"_raw.npz') -- self-describing (config_ids/scenario_ids/timebounds/timepoints/"
          f"axis_order included), no reference to this run needed to interpret the arrays.")

    # tb_arr: timebounds as an ndarray, used both by the figures below and
    # by the statistical-analysis section further down (which runs whether
    # or not GENERATE_FIGURES is set) -- set unconditionally here, right
    # after timebounds is finalized, rather than inside the figure block,
    # so it's bound either way. (Can't live in the CONFIGURATION section
    # with decadal_periods: unlike that constant, this depends on
    # timebounds, which isn't known until after the FAIR run above.)
    tb_arr = np.asarray(timebounds)

    # ============================================================
    # ITEM 4.4: figures are optional, off-by-default-for-the-sweep
    # ============================================================
    # Everything below through the end of this block is pure matplotlib
    # figure generation -- no computation the summary-stats/stabilization
    # sections further down depend on happens in here. Skippable via
    # GENERATE_FIGURES (see CONFIGURATION section: --no-figures /
    # WAE_GENERATE_FIGURES=0 at launch) so the sweep's critical path never
    # touches plotting at all -- removing the exact failure mode (pl.show()
    # hanging) that stalled the last full run, on top of Part 0's Agg-
    # backend fix. Figures are regenerable any time afterwards, locally,
    # from the saved raw_output/*.npz -- see figure_b_c3_vs_c6.py for the
    # pattern (loads only .npz, no FaIR/data-loading dependency).
    if GENERATE_FIGURES:
        # Figure generation guarded out for N2O_scenario_exploration.py
        # The original figure_configs / gas_palette / Figures 1-5 below
        # this point were written for the 7-policy production set
        # (regular/zero_CO2/zero_fossil_energy/only_CO2/only_fossil/
        # co2_and_so2/zero_CO2_frozen_nonCO2) and reference those policy
        # keys directly. Rather than rewrite ~650 lines of figure/color
        # config for a 5-policy N2O-pathway set the sweep never actually
        # plots (always run with --no-figures), this block is guarded: it
        # prints a clear message and does nothing, so GENERATE_FIGURES=True
        # cannot crash here even if someone enables it locally (task
        # instruction: "Guard the figure block -- this runs with
        # --no-figures; it must not crash if figures are enabled locally").
        # Figures for this policy set can be generated from raw_output/
        # with a dedicated script instead (same pattern as figures_from_raw.py).
        print("\nGENERATE_FIGURES=True, but skipping: this file's figure-generation "
              "code (figure_configs, gas_palette, Figures 1-5) was written for the "
              f"original 7-policy set and has not been adapted for {ALL_POLICIES!r}. "
              "Regenerate figures from raw_output/ with a dedicated script instead "
              "(same pattern as figures_from_raw.py) rather than risk a crash or a "
              "silently-wrong figure here.")


    # ============================================================
    # FIX 4 -- STEP 5/6 reporting, rebuilt for the channel-wise file layout
    # (Fix 2) and the 23-arm set where not every arm exists for every
    # scenario (Fix 3). `all_results` no longer holds anything in memory
    # for STEP 5/6 to read (it is None, per Fix 2) -- `_load()` below reads
    # each (policy, key) lazily from raw_output/_channels/, with a small
    # cache so repeated reads of the same (policy, key) within this section
    # don't re-hit disk. `_paired()` is the load-bearing correctness fix:
    # the old code assumed every policy's temp array had the SAME
    # (scenario, config) columns in the SAME order (true under the old
    # 10-arm set, where every arm was defined for every scenario) and
    # subtracted arrays positionally. That assumption is FALSE for the 8
    # anchor-dependent arms post-Fix-3 (fewer scenarios than 'ar6'), so a
    # positional subtraction would either shape-error or -- worse --
    # silently misalign scenarios if two arrays happened to have the same
    # length by coincidence. `_paired()` always aligns by scenario_ids
    # first, explicitly, and reports how many scenarios were dropped from
    # each side rather than assuming both sides match.
    # ============================================================
    _channel_cache = {}

    def _load3d(policy, key):
        """(array, scenario_ids) for one (policy, key), 3-D (time, n_scen,
        n_cfg), reading raw_output/_channels/{OUTPUT_PREFIX}{policy}_{key}
        _raw.npz. Cached per (policy, key) for this run. Raises (fail loud)
        if the file doesn't exist -- e.g. a policy with zero contributing
        scenarios in this category never got a file written."""
        ck = (policy, key)
        if ck in _channel_cache:
            return _channel_cache[ck]
        _path = os.path.join("raw_output", "_channels", f"{OUTPUT_PREFIX}{policy}_{key}_raw.npz")
        if not os.path.exists(_path):
            raise FileNotFoundError(
                f"_load({policy!r}, {key!r}): no channel file at {_path} -- either this "
                f"policy had zero contributing scenarios in this category, or Fix 2's "
                f"consolidation for this key hasn't run yet.")
        _d = np.load(_path, allow_pickle=False)
        _arr = _d[key]  # (time, n_scen, n_cfg)
        _sids = _d['scenario_ids']
        _channel_cache[ck] = (_arr, _sids)
        return _arr, _sids

    def _load(policy, key):
        """(array2d, scenario_ids) -- _load3d's array flattened to
        (time, n_scen*n_cfg), matching every pre-Fix-2 downstream site's
        expected shape (they all assumed this 2-D layout, from the old
        all_results[...] dict). scenario_ids is still per-scenario, NOT
        per-flattened-column -- only meaningful together with knowing
        n_cfg (== flat_columns // n_scenarios); code that needs to align
        by scenario should use _paired()/_load3d(), not this flattened form."""
        arr3d, sids = _load3d(policy, key)
        return arr3d.reshape(arr3d.shape[0], -1), sids

    def _paired(policy_a, policy_b, key, time_idx):
        """Paired (scenario, config) difference array_a - array_b at
        timebound index `time_idx`, aligned by scenario_ids -- NOT a
        positional subtraction. Returns (diff_flat, n_common, n_dropped_a,
        n_dropped_b). diff_flat is 1-D (n_common * n_cfg,)."""
        arr_a, sid_a = _load3d(policy_a, key)
        arr_b, sid_b = _load3d(policy_b, key)
        common = sorted(set(sid_a.tolist()) & set(sid_b.tolist()))
        idx_a = {s: i for i, s in enumerate(sid_a.tolist())}
        idx_b = {s: i for i, s in enumerate(sid_b.tolist())}
        pos_a = [idx_a[s] for s in common]
        pos_b = [idx_b[s] for s in common]
        a_sel = arr_a[time_idx, pos_a, :]
        b_sel = arr_b[time_idx, pos_b, :]
        diff = (a_sel - b_sel).ravel()
        return diff, len(common), len(sid_a) - len(common), len(sid_b) - len(common)

    # ============================================================
    # STATISTICAL ANALYSIS: Zero N2O plateau + ar6 vs Zero N2O (N2O SWEEP)
    # ============================================================
    # All comparisons below are PAIRED per (C6 scenario, climate config) --
    # exploiting that all_results[policy]['temp'] columns are in identical
    # order across policies (same scenario/config loop order every batch),
    # so column i always means the same (scenario, config) pair regardless
    # of which policy's array it's read from. This is more statistically
    # powerful than comparing two policies' independent percentile ranges,
    # since climate-response and scenario-choice variance -- which
    # dominates each policy's OWN spread -- cancels out in the paired
    # difference, isolating just the effect of the policy itself.
    #
    # 'zero_N2O' plays the role 'zero_CO2'/'zero_CH4' plays in the
    # production/ch4n2o files (the most complete removal); 'ar6' plays the
    # role 'regular' plays there (the unmodified reference arm).
    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS: Zero N2O plateau + ar6 vs Zero N2O")
    print("=" * 60)

    zero_n2o_temp, _ = _load("zeroN2O_2026", "temperature")

    print("\n--- Test 1: is Zero N2O still detectably warming, decade by decade? ---")
    print("(Paired per scenario+config; range = 16-84% CI of that decade's own rate)")
    decadal_rates_zero_n2o = {}
    for t_start, t_end, label in decadal_periods:
        # item 5: least-squares trend, not a two-point endpoint difference.
        rate = lstsq_decadal_rate(zero_n2o_temp, tb_arr, t_start, t_end)
        decadal_rates_zero_n2o[label] = rate
        med = np.median(rate)
        p16 = np.percentile(rate, 16)
        p84 = np.percentile(rate, 84)
        verdict = "INCLUDES zero (plateau supported)" if p16 <= 0 <= p84 else "EXCLUDES zero (still warming)"
        print(f"  {label}: median={med:+.3f} C/decade [16-84%: {p16:+.3f} to {p84:+.3f}] -> {verdict}")

    print("\n--- Test 2: has the rate significantly decelerated between consecutive decades? ---")
    print("(Paired per scenario+config; [this decade's rate] minus [prior decade's rate])")
    labels_in_order = [label for _, _, label in decadal_periods]
    for i in range(1, len(labels_in_order)):
        prev_label = labels_in_order[i - 1]
        curr_label = labels_in_order[i]
        rate_diff = decadal_rates_zero_n2o[curr_label] - decadal_rates_zero_n2o[prev_label]
        med = np.median(rate_diff)
        p16 = np.percentile(rate_diff, 16)
        p84 = np.percentile(rate_diff, 84)
        verdict = "INCLUDES zero (no significant change)" if p16 <= 0 <= p84 else "EXCLUDES zero (significant deceleration)"
        print(f"  {curr_label} vs {prev_label}: median={med:+.3f} C/decade [16-84%: {p16:+.3f} to {p84:+.3f}] -> {verdict}")

    print("\n--- ar6 vs Zero N2O: paired difference in 2100 temperature ---")
    idx_2100_stat = np.argmin(np.abs(tb_arr - 2100))
    diff_2100, _n_common, _drop_a, _drop_b = _paired("ar6", "zeroN2O_2026", "temperature", idx_2100_stat)
    if _drop_a or _drop_b:
        print(f"  NOTE: paired diff used {_n_common} common scenarios "
              f"(dropped {_drop_a} from ar6, {_drop_b} from zeroN2O_2026 -- should be 0 for "
              f"these two, both always-defined; nonzero here would be unexpected)")
    med = np.median(diff_2100)
    p5, p16, p84, p95 = np.percentile(diff_2100, [5, 16, 84, 95])
    verdict = "INCLUDES zero" if p5 <= 0 <= p95 else "EXCLUDES zero (significantly different)"
    print(f"  median diff = {med:+.3f} C [5-95%: {p5:+.3f} to {p95:+.3f}] [16-84%: {p16:+.3f} to {p84:+.3f}] -> {verdict}")

    # ============================================================
    # SUMMARY STATISTICS
    # ============================================================
    # Extended from complete_wholesale_allC6.py: reports temperature at
    # 2100, 2200, AND 2300 (was 2100 only), and peak warming is now
    # genuinely "true peak over the full run" -- previously this looked
    # like it already covered the whole run (median_temp used the entire
    # `temp` array), but that array only ever spanned 1750-2100 in the
    # original script, so "peak warming" and "peak in 2100 truncation
    # artifact" were unavoidably the same thing there. Now that `temp`
    # spans 1750-2300, this is a real, separately meaningful check: does
    # the peak still land near the old 2100 boundary, or does it move once
    # the run is actually allowed to continue past it?

    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)

    # PERCENTILE SWEEP: 10-policy set, DERIVED from ALL_POLICIES rather than
    # hand-listed -- a hand-listed map silently omits any arm added later.
    # FIX 4: expanded for the 23-arm set. The old fallback (anything not in
    # _POLICY_LABELS is assumed "pctNN" and parsed via int(_p[3:])) crashes
    # on every anchor-dependent/grid arm name added since -- those aren't
    # pct-prefixed. Every arm now gets an explicit label instead of relying
    # on a fallback parse.
    _POLICY_LABELS = {
        "ar6":                "ar6 (reference)",
        "zeroN2O_2026":       "Zero N2O from 2026.5",
        "zeroN2O_nzco2":      "Zero N2O from net-zero CO2",
        "zeroN2O_nzghg":      "Zero N2O from net-zero GHG",
        "grid_2026_25":       "N2O -25% from 2026.5",
        "grid_2026_50":       "N2O -50% from 2026.5",
        "grid_2026_75":       "N2O -75% from 2026.5",
        "grid_nzco2_25":      "N2O -25% from net-zero CO2",
        "grid_nzco2_50":      "N2O -50% from net-zero CO2",
        "grid_nzco2_75":      "N2O -75% from net-zero CO2",
        "grid_nzghg_25":      "N2O -25% from net-zero GHG",
        "grid_nzghg_50":      "N2O -50% from net-zero GHG",
        "grid_nzghg_75":      "N2O -75% from net-zero GHG",
        "2026_frozen":        "2026 Frozen",
        "grid_2026_minus25":  "N2O +25% from 2026.5",
        "grid_2026_minus50":  "N2O +50% from 2026.5",
    }
    def _policy_label(_p):
        if _p in _POLICY_LABELS:
            return _POLICY_LABELS[_p]
        if _p.startswith("pct"):
            return f"N2O ambition {int(_p[3:])}th pctile"
        raise ValueError(f"_policy_label: no label rule for arm {_p!r} -- add one rather than guess.")

    base_scenarios = {_policy_label(_p): _p for _p in ALL_POLICIES}
    assert len(base_scenarios) == len(ALL_POLICIES), \
        f"label collision building base_scenarios: {base_scenarios}"

    for policy_name, policy_key in base_scenarios.items():
        if not _policy_scenarios[policy_key]:
            print(f"  {policy_name}: 0 contributing scenarios in this category, skipping")
            continue
        temp, _ = _load(policy_key, "temperature")

        print(f"\n{policy_name}:")
        for _yr in (2100, 2200, 2300):
            _yr_idx = np.where(timebounds == _yr)[0][0]
            _temp_yr = temp[_yr_idx, :]
            print(f"  Temperature in {_yr}:")
            print(f"    Median: {np.median(_temp_yr):.2f}°C")
            print(f"    5-95%: [{np.percentile(_temp_yr, 5):.2f}, {np.percentile(_temp_yr, 95):.2f}]°C")
            print(f"    16-84%: [{np.percentile(_temp_yr, 16):.2f}, {np.percentile(_temp_yr, 84):.2f}]°C")

        median_temp = np.median(temp, axis=1)
        peak_idx = np.argmax(median_temp)
        peak_temp = median_temp[peak_idx]
        peak_year = timebounds[peak_idx].item()

        print(f"  Peak warming (over the full 1750-2300 run):")
        print(f"    Median: {peak_temp:.2f}°C in {int(peak_year)}")

    # ============================================================
    # STABILIZATION ANALYSIS
    # ============================================================
    # For each policy, per (C6 scenario, climate config) COLUMN (not just
    # the ensemble median), finds the year after which the rolling
    # 10-year rate |T(t+10) - T(t)| stays below 0.05 degC/decade for EVERY
    # remaining year through 2300, not just momentarily. The "remains
    # below" condition is essential: a trajectory passing through a peak
    # necessarily has a rate near zero right at the peak even if it then
    # continues declining (or re-accelerates) afterward, and checking only
    # a single point would falsely flag that transient flat spot as
    # "stabilized." Implemented by finding, per column, the LAST year
    # whose rate still exceeds the threshold, then taking the very next
    # year -- if no such violation exists at all, the column is
    # stabilized from the start of the checked window; if the violation
    # persists all the way to the last computable rate, the column never
    # stabilizes within the run.
    print("\n" + "=" * 60)
    print("STABILIZATION ANALYSIS")
    print("=" * 60)
    print("Definition: first year after which the rolling decadal rate")
    print("|T(t+10) - T(t)| stays below 0.05 degC/decade for every")
    print("subsequent year through 2300. Computed per (scenario, config)")
    print("column, not just on the ensemble median.\n")

    _STABILIZATION_THRESHOLD = 0.05  # degC/decade
    _STABILIZATION_WINDOW = 10       # years (timebounds step = 1 year)
    _tb_arr_stab = np.asarray(timebounds)

    def _compute_stabilization(temp_arr, tb_arr_local, threshold, window):
        """
        temp_arr: (n_timebounds, n_columns). Returns (stab_year, stab_temp,
        never_stabilizes), each length n_columns. stab_year/stab_temp are
        NaN for columns that never stabilize.
        """
        T = np.asarray(temp_arr)
        n_cols = T.shape[1]
        # item 5: rolling least-squares trend through all `window`+1 points
        # in each window, not a two-point endpoint difference -- same
        # shape/indexing convention as the difference it replaces
        # (rate[t,:] was T[t+window]-T[t]; now it's the lstsq slope over
        # T[t : t+window+1, :], expressed in the same degC-per-`window`-
        # years units so the threshold comparison below is unaffected).
        rate = lstsq_rolling_rate(T, window)
        rate_years = tb_arr_local[:-window]              # year label for each rate row
        violation = np.abs(rate) >= threshold             # (n_rate_rows, n_cols)

        stab_year = np.full(n_cols, np.nan)
        stab_temp = np.full(n_cols, np.nan)
        never = np.zeros(n_cols, dtype=bool)

        for j in range(n_cols):
            viol_idx = np.where(violation[:, j])[0]
            first_ok_idx = 0 if viol_idx.size == 0 else viol_idx[-1] + 1
            if first_ok_idx >= len(rate_years):
                never[j] = True
            else:
                yr = rate_years[first_ok_idx]
                stab_year[j] = yr
                tb_idx = np.argmin(np.abs(tb_arr_local - yr))
                stab_temp[j] = T[tb_idx, j]

        return stab_year, stab_temp, never

    for policy_name, policy_key in base_scenarios.items():
        if not _policy_scenarios[policy_key]:
            print(f"  {policy_name}: 0 contributing scenarios in this category, skipping")
            continue
        temp, _ = _load(policy_key, "temperature")
        stab_year, stab_temp, never = _compute_stabilization(
            temp, _tb_arr_stab, _STABILIZATION_THRESHOLD, _STABILIZATION_WINDOW
        )

        n_total = len(never)
        n_never = int(never.sum())
        frac_never = n_never / n_total if n_total else float("nan")

        print(f"{policy_name}:")
        print(f"  Never stabilizes before 2300: {n_never}/{n_total} columns ({frac_never:.1%})")

        finite_year = stab_year[~np.isnan(stab_year)]
        finite_temp = stab_temp[~np.isnan(stab_temp)]
        if finite_year.size > 0:
            print(f"  Stabilization year (columns that DO stabilize):")
            print(f"    Median: {np.median(finite_year):.0f}  "
                  f"[16-84%: {np.percentile(finite_year, 16):.0f} to {np.percentile(finite_year, 84):.0f}]")
            print(f"  Temperature at stabilization year:")
            print(f"    Median: {np.median(finite_temp):.2f}°C  "
                  f"[16-84%: {np.percentile(finite_temp, 16):.2f} to {np.percentile(finite_temp, 84):.2f}]°C")
        else:
            print("  No columns stabilize before 2300.")
        print()

    # ============================================================
    # SUMMARY STATS CSV EXPORT (machine-readable, per ensemble)
    # ============================================================
    # Long format: one row per (policy, metric, period). Lets the two
    # ensembles be compared directly (see ENSEMBLE COMPARISON below) without
    # re-running either -- just reads both CSVs back in.
    print("\n" + "=" * 60)
    print("WRITING SUMMARY STATS CSV")
    print("=" * 60)

    _summary_rows = []
    for policy_name, policy_key in base_scenarios.items():
        if not _policy_scenarios[policy_key]:
            print(f"  {policy_name}: 0 contributing scenarios in this category, skipping")
            continue
        temp, _ = _load(policy_key, "temperature")

        # Temperature at fixed checkpoint years
        for _yr in (2100, 2200, 2300):
            _yr_idx = np.where(timebounds == _yr)[0][0]
            _temp_yr = temp[_yr_idx, :]
            _summary_rows.append({
                'policy': policy_name, 'metric': 'temperature', 'period': str(_yr),
                'median': np.median(_temp_yr),
                'p5': np.percentile(_temp_yr, 5), 'p95': np.percentile(_temp_yr, 95),
                'p16': np.percentile(_temp_yr, 16), 'p84': np.percentile(_temp_yr, 84),
            })

        # Peak warming (median trajectory, matching the console output above)
        _median_temp = np.median(temp, axis=1)
        _peak_idx = np.argmax(_median_temp)
        _summary_rows.append({
            'policy': policy_name, 'metric': 'peak_warming', 'period': str(int(timebounds[_peak_idx].item())),
            'median': _median_temp[_peak_idx],
            'p5': np.nan, 'p95': np.nan, 'p16': np.nan, 'p84': np.nan,
        })

        # Decadal rates in the fixed windows already used for the bar
        # charts (decadal_periods, module-level constant) --
        # ΔT = temp[end] - temp[start], same construction as the RIGHT
        # COLUMN bar charts above, not the rolling-rate stabilization metric.
        for _t_start, _t_end, _label in decadal_periods:
            _idx_s = np.argmin(np.abs(tb_arr - _t_start))
            _idx_e = np.argmin(np.abs(tb_arr - _t_end))
            _delta_t = temp[_idx_e, :] - temp[_idx_s, :]
            _summary_rows.append({
                'policy': policy_name, 'metric': 'decadal_rate', 'period': _label,
                'median': np.median(_delta_t),
                'p5': np.nan, 'p95': np.nan,
                'p16': np.percentile(_delta_t, 16), 'p84': np.percentile(_delta_t, 84),
            })

        # 1.5/2 degC exceedance probability at 2100
        _idx_2100 = np.where(timebounds == 2100)[0][0]
        _temp_2100 = temp[_idx_2100, :]
        for _thresh in (1.5, 2.0):
            _prob = float(np.mean(_temp_2100 > _thresh) * 100)
            _summary_rows.append({
                'policy': policy_name, 'metric': f'exceedance_{_thresh}C_2100', 'period': '2100',
                'median': _prob, 'p5': np.nan, 'p95': np.nan, 'p16': np.nan, 'p84': np.nan,
            })

    # ------------------------------------------------------------
    # Paired policy differences (per (scenario, config) column, exactly as
    # the existing STATISTICAL ANALYSIS section above does for Regular vs
    # Zero CO2) -- computed WITHIN this ensemble's own columns. The two
    # ensembles are different populations (different configs, can't be
    # paired against each other -- see docstring), so each ensemble
    # computes its own paired differences here, with its own uncertainty;
    # the ENSEMBLE COMPARISON step at the end of this script just displays
    # both ensembles' already-computed numbers side by side, it does not
    # re-derive them from raw per-column data across ensembles.
    # ------------------------------------------------------------
    # PERCENTILE SWEEP: diffs of ar6 (reference) minus each of the other
    # NINE arms. Built by iterating ALL_POLICIES rather than hand-listing --
    # the hand-listed version this replaces would have silently reported
    # only 4 of the 9 available contrasts.
    # FIX 4: _paired(), not a positional subtraction -- 'ar6' has every
    # scenario in this category; an anchor-dependent _p may have fewer.
    # Arms with zero contributing scenarios (e.g. grid_nzco2_* in a
    # category where nothing reaches net-zero CO2) are skipped, not
    # forced into an empty/garbage diff.
    _idx_2100_pd = np.where(timebounds == 2100)[0][0]
    _paired_diffs = {}
    for _p in ALL_POLICIES:
        if _p == 'ar6' or not _policy_scenarios[_p]:
            continue
        _diff, _n_common, _drop_a, _drop_b = _paired('ar6', _p, 'temperature', _idx_2100_pd)
        if _n_common == 0:
            continue
        _paired_diffs[f'diff_ar6_minus_{_p}'] = _diff
        if _drop_a or _drop_b:
            print(f"  diff_ar6_minus_{_p}: {_n_common} common scenarios "
                  f"(dropped {_drop_a} from ar6, {_drop_b} from {_p})")
    for _diff_name, _diff_vals in _paired_diffs.items():
        _summary_rows.append({
            'policy': _diff_name, 'metric': 'paired_diff_2100', 'period': '2100',
            'median': np.median(_diff_vals), 'p5': np.percentile(_diff_vals, 5), 'p95': np.percentile(_diff_vals, 95),
            'p16': np.percentile(_diff_vals, 16), 'p84': np.percentile(_diff_vals, 84),
        })
    # N2O SWEEP: no ratio-of-medians row here (unlike the production/ch4n2o
    # files' "CO2 vs non-CO2" / "CH4 vs CH4+N2O" ratio) -- there is no
    # natural complementary pair among five N2O-only arms to take a ratio
    # of (zero_N2O vs increasing would divide a cooling effect by a warming
    # one, which isn't a meaningful "contribution ratio" the way the
    # production file's CO2-vs-nonCO2 split is). Omitted deliberately,
    # not an oversight -- flagged in the task report.

    # ------------------------------------------------------------
    # C6 consistency check (ar6/reference policy only -- N2O SWEEP: 'ar6'
    # plays the role 'regular' plays in the production file): median peak
    # warming over the 21st century (2000-2100), and the fraction of
    # (scenario, config) columns whose 21st-century peak stays below 3 degC
    # -- C6 is defined as limiting warming to below 3 degC with >50%
    # likelihood, i.e. more than half of columns should peak below 3 degC
    # for the "C6" label to be internally consistent with this ensemble's
    # own projections.
    # ------------------------------------------------------------
    _c6_mask_21stc = (tb_arr >= 2000) & (tb_arr <= 2100)
    _ar6_temp_full, _ = _load('ar6', 'temperature')
    _regular_temp_21stc = _ar6_temp_full[_c6_mask_21stc, :]
    _peak_per_column_21stc = np.max(_regular_temp_21stc, axis=0)  # (n_columns,)
    _frac_below_3c = float(np.mean(_peak_per_column_21stc < 3.0) * 100)
    _summary_rows.append({
        'policy': 'ar6', 'metric': 'peak_21stC_median', 'period': '2000-2100',
        'median': np.median(_peak_per_column_21stc),
        'p5': np.percentile(_peak_per_column_21stc, 5), 'p95': np.percentile(_peak_per_column_21stc, 95),
        'p16': np.percentile(_peak_per_column_21stc, 16), 'p84': np.percentile(_peak_per_column_21stc, 84),
    })
    _summary_rows.append({
        'policy': 'ar6', 'metric': 'peak_21stC_frac_below_3C', 'period': '2000-2100',
        'median': _frac_below_3c, 'p5': np.nan, 'p95': np.nan, 'p16': np.nan, 'p84': np.nan,
    })

    _summary_df = pd.DataFrame(_summary_rows)
    _summary_csv_path = f"{OUTPUT_PREFIX}summary_stats.csv"
    _summary_df.to_csv(_summary_csv_path, index=False)
    print(f"  Saved: {_summary_csv_path} ({len(_summary_df)} rows)")

    # ------------------------------------------------------------
    # Full per-year trajectory export (median + 5-95%/16-84% bands, every
    # policy, every year 1750-2300) -- NOT covered by summary_stats.csv
    # above (which only has fixed checkpoint years/windows). Kept as a
    # separate file since it's ~330x more rows and serves a different
    # purpose: reproducing the temperature-panel line plots (or new ones)
    # from saved data without rerunning FaIR.
    # ------------------------------------------------------------
    _traj_rows = []
    for policy_name, policy_key in base_scenarios.items():
        if not _policy_scenarios[policy_key]:
            print(f"  {policy_name}: 0 contributing scenarios in this category, skipping")
            continue
        temp, _ = _load(policy_key, "temperature")
        for _i, _yr in enumerate(timebounds):
            _t = temp[_i, :]
            _traj_rows.append({
                'policy': policy_name, 'year': float(_yr),
                'median': np.median(_t),
                'p5': np.percentile(_t, 5), 'p95': np.percentile(_t, 95),
                'p16': np.percentile(_t, 16), 'p84': np.percentile(_t, 84),
            })
    _traj_df = pd.DataFrame(_traj_rows)
    _traj_csv_path = f"{OUTPUT_PREFIX}temperature_trajectory.csv"
    _traj_df.to_csv(_traj_csv_path, index=False)
    print(f"  Saved: {_traj_csv_path} ({len(_traj_df)} rows)")

    print("\n" + "=" * 60)
    print("EMISSIONS USED")
    print("=" * 60)
    print("\nar6: the scenario's own AR6 N2O trajectory, unmodified; CO2/CH4/Sulfur/BC/OC/NOx/CO/VOC all TOTAL emissions (no CDR subtraction)")
    print("Zero N2O: identical to ar6 except N2O ZEROED from policy_start")
    print("2026 Frozen: identical to ar6 except N2O held at its own policy_start (2026.5) value, constant")
    for _p in PCT_POLICIES:
        _f2100 = _n2o_pct_frac[_p][int(np.argmin(np.abs(_n2o_pct_years - 2100.5)))]
        print(f"{_p}: identical to ar6 except N2O follows {_N2O_PCT_CSV_PATH}'s "
              f"'{_p}' fractional pathway (the mean normalised trajectory of AR6 "
              f"scenarios within +/-2 ambition-percentile points of the "
              f"{int(_p[3:])}th percentile of N2O mitigation ambition), applied as-is "
              f"to the scenario's own 2026.5 value; reaches {_f2100:.3f}x that value "
              f"by 2100.5 and holds it to 2300")
    print("=" * 60)
    # ============================================================
    # STEP 6: ENSEMBLE COMPARISON -- SKIPPED in N2O_percentile_exploration.py
    # ============================================================
    # RE-CHECKED for the 10-arm percentile sweep: still correctly guarded,
    # and still the single most dangerous site in this file. The original
    # section reads ext_cummins_summary_stats.csv /
    # ext_calibrated_summary_stats.csv (fixed filenames, the 7-policy
    # production sweep's output, not this file's) and looks up
    # policy/diff keys ('Zero CO2', 'diff_regular_minus_only_CO2', etc.)
    # specific to that policy set. Left in unmodified, this would either
    # silently compare the OTHER sweep's numbers (misleading -- unrelated
    # to the N2O pathways just run here) or KeyError on a lookup this
    # file's own diff names no longer match. Guarded out entirely instead
    # of rewritten, since it has no N2O-sweep analog -- this is the site
    # the task specifically asked to check for, found here exactly as
    # warned: it would NOT have crashed (every _lookup() call would have
    # silently returned a row from the unrelated production-sweep CSV,
    # or None/a KeyError only once something tried to format a None) --
    # it would have silently printed another sweep's numbers under this
    # file's own "STEP 6" banner.
    print("\n" + "=" * 60)
    print("STEP 6: ENSEMBLE COMPARISON -- skipped for N2O_percentile_exploration.py "
          "(see comment above this line)")
    print("=" * 60)


    print("\n" + "=" * 60)
    print("DONE.")
    print("=" * 60)
