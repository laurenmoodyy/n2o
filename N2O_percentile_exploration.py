"""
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
import matplotlib.colors as mcolors
import xml.etree.ElementTree as ET

from fair import FAIR
from fair.io import read_properties
from fair.interface import fill, initialise

# PERCENTILE SWEEP: corrected AR6 -> annual interpolation (see the module
# docstring, item 2, and ar6_interpolation.py's own docstring). Shared with
# select_n2o_percentile_pathways.py so the ranking and the sweep cannot
# drift apart -- one implementation, not two copies.
import ar6_interpolation as ari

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
    # Still set XDG_CACHE_HOME too, only if unset, as a harmless secondary
    # nudge for any OTHER pooch-based fetch this environment might add later.
    _os_early.environ.setdefault('XDG_CACHE_HOME', _os_early.path.join(FOLDERNAME, 'pooch_cache'))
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
ALL_POLICIES = ['ar6', 'zero_N2O', '2026_frozen'] + PCT_POLICIES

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
_N2O_PCT_CSV_PATH = "data/n2o_percentile_pathways.csv"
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
NEGATIVE_CO2_POST2100 = 'clip_all'   # 'freeze' | 'clip_afolu' | 'clip_all'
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
OUTPUT_PREFIX = f"n2opct_{ENSEMBLE}_{_cat_suffix}{_negco2_suffix}"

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
# LOAD C6/C3 EMISSIONS DATA
# ============================================================
# item 4: ALL species (CO2/CH4/N2O/Sulfur total and AFOLU, plus BC/OC/NOx/
# CO/VOC/CO2-EIP) are now extracted LIVE from the raw AR6 database and
# keyed on SCENARIO_CATEGORY, rather than CO2/CH4/N2O/Sulfur coming from
# pre-made C6-only CSVs (data/outputs/AR6_*_C6_interpolated.csv) while only
# the other five were live-extracted. This makes SCENARIO_CATEGORY a true
# one-line switch: nothing downstream of this section reads from a
# category-specific pre-made file anymore. _interpolate_like_pipeline (the
# same function that already handled BC/OC/NOx/CO/VOC/CO2-EIP, verified
# numerically against the old pre-made C6 CSVs at the time it was written)
# is reused unchanged for all twelve variables now -- no new interpolation
# logic. See the CHECK F regression test below this block for the safety
# net proving this reproduces the old pre-made-CSV C6 numbers exactly.

print(f"Loading {SCENARIO_CATEGORY} emissions data (live extraction from raw AR6 database)...")

# ------------------------------------------------------------
# Category membership: AR6-metadata-vetted.csv carries the official WGIII
# category (C1-C8) per (Model, Scenario), independent of which variables
# that scenario happens to report -- this is the category filter; data
# completeness (below) is a separate, later filter.
# ------------------------------------------------------------
_ar6_metadata = pd.read_csv("data/AR6-metadata-vetted.csv", low_memory=False)
_category_scenarios = set(zip(
    _ar6_metadata.loc[_ar6_metadata["Category"] == SCENARIO_CATEGORY, "Model"],
    _ar6_metadata.loc[_ar6_metadata["Category"] == SCENARIO_CATEGORY, "Scenario"],
))
print(f"  {len(_category_scenarios)} scenarios carry Category={SCENARIO_CATEGORY!r} in AR6-metadata-vetted.csv")

# Units: AR6 reports Mt CO2/yr, Mt CH4/yr, kt N2O/yr, Mt SO2/yr, Mt BC/yr,
# Mt OC/yr, Mt NO2/yr, Mt CO/yr, Mt VOC/yr (verified against the raw
# database's own Unit column, 2026-08-14) -- exactly the units the
# downstream unit-conversion lines below (Mt->Gt for CO2, kt->Mt for N2O)
# already assume, so live extraction requires no new conversion logic,
# only a swap of the data SOURCE.
_RAW_AR6_PATH = "data/AR6_Scenarios_Database_World_v1.1.csv"
_ALL_LIVE_VARS = {
    "CO2 total":  "Emissions|CO2",
    "CH4 total":  "Emissions|CH4",
    "N2O total":  "Emissions|N2O",
    "Sulfur":     "Emissions|Sulfur",
    "CO2 AFOLU":  "Emissions|CO2|AFOLU",
    "CH4 AFOLU":  "Emissions|CH4|AFOLU",
    "N2O AFOLU":  "Emissions|N2O|AFOLU",
    "BC":         "Emissions|BC",
    "OC":         "Emissions|OC",
    "NOx":        "Emissions|NOx",
    "CO":         "Emissions|CO",
    "VOC":        "Emissions|VOC",
    # True reported fossil+industry CO2 (added 2026-08-11, alongside the fix
    # for Only CO2 / CO2+SO2 / Only Fossil double-counting AFOLU -- see
    # policy comments below). AR6/IAMC's standard variable for this is
    # "Emissions|CO2|Energy and Industrial Processes": the actual value IAM
    # teams report as CO2's non-AFOLU total, NOT the same thing as
    # `co2_total_ts - co2_afolu_ts` computed in-script. Checked against the
    # 77 C6 scenarios used here (2026-08-11): all 77 report it, but it
    # differs from the computed total-minus-AFOLU by a real, non-trivial
    # amount (up to ~1800-3200 Mt CO2/yr) for 17-21 of the 77 -- Total
    # includes categories (Emissions|CO2|Other, |Waste) that some IAMs
    # report separately from EIP, which total-minus-AFOLU silently folds
    # into the "fossil" bucket. Using the real reported variable avoids
    # that misallocation.
    "CO2 EIP":    "Emissions|CO2|Energy and Industrial Processes",
}

print(f"\nExtracting {list(_ALL_LIVE_VARS.values())} from raw AR6 database...")
print("  (reads a ~340MB file in chunks; only needs to happen once per run)")

_raw_chunks = []
for _chunk in pd.read_csv(_RAW_AR6_PATH, chunksize=100_000):
    _var_mask = _chunk["Variable"].isin(list(_ALL_LIVE_VARS.values()))
    _cat_mask = [(m, s) in _category_scenarios for m, s in zip(_chunk["Model"], _chunk["Scenario"])]
    _mask = _var_mask & pd.Series(_cat_mask, index=_chunk.index)
    if _mask.any():
        _raw_chunks.append(_chunk.loc[_mask])
_raw_new_species = pd.concat(_raw_chunks, ignore_index=True)
print(f"  {len(_raw_new_species)} rows read (all variables, {SCENARIO_CATEGORY} scenarios only)")


def _interpolate_like_pipeline(raw_df, variable_name):
    """
    PERCENTILE SWEEP: CORRECTED interpolation. Delegates to
    ar6_interpolation.interpolate_variable, which anchors on every reported
    year column at/after 2020 that each row actually has -- detected per
    row, so the 5-yearly-to-2060 / 10-yearly-after structure and any missing
    columns are handled by np.interp's irregular-spacing support rather than
    assumed away.

    What this REPLACES: the inherited version hardcoded
        known_years = [2020, 2030, ... 2100]
    and never read the reported 2025/2035/2045/2055 columns. There was no
    stated rationale for that (it was inherited from
    extract_c6_emissions_for_fair.py, written when only decade columns were
    in hand) and it is measurably wrong: the N2O(2026.5) policy-start anchor
    is biased by up to 16% (49 of 836 scenarios by >5%), and that anchor
    scales every grafted arm's entire trajectory.

    What is DELIBERATELY UNCHANGED: pre-2020 reported points (2005, 2010,
    ...) are still excluded. That exclusion is the one with a documented
    rationale -- np.interp then holds the 2020 value flat backward for all
    earlier years, which is what the historical portion of the run wants
    (1750-2019 comes from RCMIP, and 2020.5-2025.5 is separately bridged by
    the converging RCMIP harmonisation).

    Name and signature kept so every call site below is untouched.
    """
    return ari.interpolate_variable(
        raw_df, variable_name,
        target_years=np.arange(1995.5, 2099.5 + 0.5, 1.0),
        min_anchor_year=2020.0,
    )


ar6_co2_total = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CO2 total"])
ar6_ch4_total = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CH4 total"])
ar6_n2o_total = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["N2O total"])
ar6_sulfur    = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["Sulfur"])
ar6_co2_afolu = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CO2 AFOLU"])
ar6_ch4_afolu = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CH4 AFOLU"])
ar6_n2o_afolu = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["N2O AFOLU"])
ar6_bc  = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["BC"])
ar6_oc  = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["OC"])
ar6_nox = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["NOx"])
ar6_co  = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CO"])
ar6_voc = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["VOC"])
ar6_co2_eip = _interpolate_like_pipeline(_raw_new_species, _ALL_LIVE_VARS["CO2 EIP"])

print("Row counts (live-extracted, before completeness filter):")
print("CO2 total:", len(ar6_co2_total))
print("CH4 total:", len(ar6_ch4_total))
print("N2O total:", len(ar6_n2o_total))
print("Sulfur:", len(ar6_sulfur))
print("CO2 AFOLU:", len(ar6_co2_afolu))
print("CH4 AFOLU:", len(ar6_ch4_afolu))
print("N2O AFOLU:", len(ar6_n2o_afolu))
print("BC:", len(ar6_bc))
print("OC:", len(ar6_oc))
print("NOx:", len(ar6_nox))
print("CO:", len(ar6_co))
print("VOC:", len(ar6_voc))
print("CO2 EIP (true fossil+industry):", len(ar6_co2_eip))

# Helper to create scenario ID (moved above Check F, which uses it -- was
# originally defined further down, right before common_scenarios).
def scenario_id(df):
    return set(zip(df["Model"], df["Scenario"]))


# ------------------------------------------------------------
# CHECK F: the extraction path reproduces the old pre-made C6 CSVs (item 4's
# safety net). Only meaningful/run when SCENARIO_CATEGORY == 'C6', since
# the pre-made files only ever covered C6. Compares every (Model, Scenario)
# row present in BOTH the extraction and the old CSV, at every shared
# year column, using the same allclose tolerance philosophy as Check D
# (atol only, rtol=0 -- these are physical emissions quantities spanning
# many orders of magnitude, e.g. Sulfur ~tens of Mt/yr vs CO2 ~tens of
# thousands, so a single absolute tolerance has to be chosen per variable,
# not shared across them).
#
# ***  WHY THIS CHECK'S COMPARISON BASIS DIFFERS FROM WHAT THE SWEEP RUNS  ***
#
# PERCENTILE SWEEP: this check compares a deliberately LEGACY-MODE extraction
# against the pre-made CSVs, NOT the extraction the sweep actually uses.
#
# The pre-made data/outputs/AR6_*_C6_interpolated.csv files were built with
# the legacy decade-anchor recipe (anchors 2020, 2030, ... 2100 only). This
# file's production path now interpolates across every reported anchor at or
# after 2020 (see _interpolate_like_pipeline / ar6_interpolation.py), which
# reads the 2025/2035/2045/2055 columns the legacy recipe discarded. The two
# therefore CANNOT agree by construction -- comparing them was guaranteed to
# fail, which is exactly what killed the first C6 run at 22 s.
#
# Rebuilding the pre-made CSVs would destroy the check's value: it would then
# be comparing the new code against output of the new code. Instead the check
# re-extracts in legacy mode and compares THAT, which preserves precisely
# what this check was protecting -- scenario matching, the kt->Mt / Mt->Gt
# unit handling, the (Model, Scenario) join, and the integrity of the
# extraction path from the raw 340 MB database -- none of which depend on the
# anchor set. What it deliberately no longer asserts is that the production
# anchors equal the legacy anchors; that difference is the intended change,
# is quantified in ar6_interpolation.py's docstring, and is separately
# verified by the corrected-interpolation checks.
#
# The check is NOT disabled: a real extraction regression (wrong scenario
# join, wrong units, a dropped variable) still fails it. The three protected
# scripts still interpolate on decade anchors, so their own Check F remains a
# like-for-like comparison and must not be changed.
# ------------------------------------------------------------
if SCENARIO_CATEGORY == 'C6':
    print("\n" + "=" * 60)
    print("CHECK F: LEGACY-mode C6 extraction vs pre-made C6_interpolated.csv files")
    print("  (legacy mode on purpose -- the pre-made CSVs are decade-anchored;")
    print("   the sweep itself runs on all reported anchors. See comment above.)")
    print("=" * 60)

    def _legacy_extract_for_check_f(variable_name):
        """Re-extract one variable using the LEGACY decade anchors, solely so
        Check F compares like with like against the decade-anchored pre-made
        CSVs. Never used for anything the sweep computes."""
        return ari.interpolate_variable(
            _raw_new_species, variable_name,
            target_years=np.arange(1995.5, 2099.5 + 0.5, 1.0),
            anchors=ari.LEGACY_DECADE_ANCHORS,
        )

    _check_f_pairs = [
        ("CO2 total", _ALL_LIVE_VARS["CO2 total"], "data/outputs/AR6_CO2_total_C6_interpolated.csv", 1e-6),
        ("CH4 total", _ALL_LIVE_VARS["CH4 total"], "data/outputs/AR6_CH4_total_C6_interpolated.csv", 1e-6),
        ("N2O total", _ALL_LIVE_VARS["N2O total"], "data/outputs/AR6_N2O_total_C6_interpolated.csv", 1e-6),
        ("Sulfur",    _ALL_LIVE_VARS["Sulfur"],    "data/outputs/AR6_Sulfur_C6_interpolated.csv", 1e-6),
        ("CO2 AFOLU", _ALL_LIVE_VARS["CO2 AFOLU"], "data/outputs/AR6_CO2_AFOLU_C6_interpolated.csv", 1e-6),
        ("CH4 AFOLU", _ALL_LIVE_VARS["CH4 AFOLU"], "data/outputs/AR6_CH4_AFOLU_C6_interpolated.csv", 1e-6),
        ("N2O AFOLU", _ALL_LIVE_VARS["N2O AFOLU"], "data/outputs/AR6_N2O_AFOLU_C6_interpolated.csv", 1e-6),
    ]
    _check_f_all_ok = True
    for _name, _check_f_var, _premade_path, _atol in _check_f_pairs:
        _live_df = _legacy_extract_for_check_f(_check_f_var)
        _premade_df = pd.read_csv(_premade_path)
        _shared = scenario_id(_live_df) & scenario_id(_premade_df)
        _year_cols = [c for c in _premade_df.columns if c not in ("Model", "Scenario", "Region", "Variable", "Unit")]
        _year_cols = [c for c in _year_cols if c in _live_df.columns]
        _max_diff = 0.0
        for _m, _s in _shared:
            _live_row = _live_df[(_live_df.Model == _m) & (_live_df.Scenario == _s)].iloc[0]
            _pre_row  = _premade_df[(_premade_df.Model == _m) & (_premade_df.Scenario == _s)].iloc[0]
            _diff = np.abs(_live_row[_year_cols].to_numpy(dtype=float) - _pre_row[_year_cols].to_numpy(dtype=float))
            _max_diff = max(_max_diff, float(np.nanmax(_diff)))
        _ok = _max_diff <= _atol
        _check_f_all_ok &= _ok
        print(f"  {_name:10s}: {len(_shared)} shared scenarios, max abs diff = {_max_diff:.3g} "
              f"(atol={_atol:.0e}) {'OK' if _ok else '*** MISMATCH ***'}")
    print(f"  CHECK F {'PASSED' if _check_f_all_ok else 'FAILED'}: legacy-mode extraction "
          f"{'reproduces' if _check_f_all_ok else 'does NOT reproduce'} the pre-made C6 CSVs.")
    if not _check_f_all_ok:
        raise ValueError(
            "CHECK F FAILED: the LEGACY-mode extraction does not reproduce the pre-made "
            "C6 CSV values within tolerance. Note this check deliberately runs in legacy "
            "decade-anchor mode (see the comment above it), so an anchor-set difference "
            "is NOT the explanation -- this indicates a real extraction regression "
            "(scenario join, unit conversion, or a dropped/renamed variable). Do not "
            "trust this run's output until the discrepancy is understood.")
    del _legacy_extract_for_check_f, _check_f_pairs, _live_df, _premade_df

print("Aligning scenarios across TOTAL, AFOLU, and new-species datasets...")

# Get intersection (no CDR requirement). Now also requires BC/OC/NOx/CO/VOC
# totals and CO2 EIP, on top of the original CO2 total + CO2/CH4/N2O AFOLU
# requirement, since every species is now C6-sourced rather than some
# falling back to a generic background.
common_scenarios = (
        scenario_id(ar6_co2_total)
        & scenario_id(ar6_co2_afolu)
        & scenario_id(ar6_ch4_afolu)
        & scenario_id(ar6_n2o_afolu)
        & scenario_id(ar6_bc)
        & scenario_id(ar6_oc)
        & scenario_id(ar6_nox)
        & scenario_id(ar6_co)
        & scenario_id(ar6_voc)
        & scenario_id(ar6_co2_eip)
)

print(f"  Scenarios in CO2 total: {len(ar6_co2_total)}")
print(f"  Scenarios with complete AFOLU + BC/OC/NOx/CO/VOC + CO2 EIP data: {len(common_scenarios)}")


# Filter all datasets to intersection
def filter_to_common(df):
    mask = list(zip(df["Model"], df["Scenario"]))
    mask = [m in common_scenarios for m in mask]
    return df.loc[mask].reset_index(drop=True)


ar6_co2_total = filter_to_common(ar6_co2_total)
ar6_ch4_total = filter_to_common(ar6_ch4_total)
ar6_n2o_total = filter_to_common(ar6_n2o_total)
ar6_sulfur = filter_to_common(ar6_sulfur)
ar6_co2_afolu = filter_to_common(ar6_co2_afolu)
ar6_ch4_afolu = filter_to_common(ar6_ch4_afolu)
ar6_n2o_afolu = filter_to_common(ar6_n2o_afolu)
ar6_bc = filter_to_common(ar6_bc)
ar6_oc = filter_to_common(ar6_oc)
ar6_nox = filter_to_common(ar6_nox)
ar6_co = filter_to_common(ar6_co)
ar6_voc = filter_to_common(ar6_voc)
ar6_co2_eip = filter_to_common(ar6_co2_eip)

n_c6_scenarios = len(ar6_co2_total)
print(f"  Using {n_c6_scenarios} fully reported C6 scenarios")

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

# Being present in common_scenarios only means a (Model, Scenario) ROW
# exists in each file -- it doesn't guarantee every year in that row is
# actually reported. A scenario with partial reporting (e.g. missing a
# few years of AFOLU CH4) would otherwise inject NaN into fill() and
# silently NaN-poison that scenario's entire ensemble column with no
# error. Check explicitly, over 2015-2099.5 -- a superset of the years
# these files are actually used for (gap-fill 2020.5-2025.5 plus policy
# period 2026.5-2099.5), kept broad here as a conservative safety net.
_year_check_datasets = {
    "CO2 total": ar6_co2_total,
    "CH4 total": ar6_ch4_total,
    "N2O total": ar6_n2o_total,
    "Sulfur": ar6_sulfur,
    "CO2 AFOLU": ar6_co2_afolu,
    "CH4 AFOLU": ar6_ch4_afolu,
    "N2O AFOLU": ar6_n2o_afolu,
    "BC": ar6_bc,
    "OC": ar6_oc,
    "NOx": ar6_nox,
    "CO": ar6_co,
    "VOC": ar6_voc,
    "CO2 EIP": ar6_co2_eip,
}
for _name, _df in _year_check_datasets.items():
    _numeric_cols = _df.select_dtypes(include=np.number).columns
    _year_cols = [c for c in _numeric_cols if 2015.0 <= float(c) <= 2099.5]
    _nan_rows = _df.loc[_df[_year_cols].isna().any(axis=1), ["Model", "Scenario"]]
    if not _nan_rows.empty:
        raise ValueError(
            f"{_name}: {len(_nan_rows)} scenario(s) have missing years within "
            f"2015-2099.5 despite passing the common_scenarios filter:\n"
            f"{_nan_rows.to_string(index=False)}"
        )
print("  Checked for NaNs in 2015-2099.5: none found")

# ============================================================
# DIAGNOSTIC: net-negative CO2 at 2099.5, PER POLICY (printed once, not per batch)
# ============================================================
# Under the freeze-forward extension (see module docstring), whatever CO2
# value each policy is actually driving CO2 FFI/AFOLU with at 2099.5
# continues unchanged through 2299.5. A scenario that's already net-negative
# at 2099.5 means 200+ more years of continued net CO2 removal at that same
# rate under this assumption -- a strong claim, so its prevalence is
# surfaced explicitly here.
#
# Originally (2026-08-11) this only checked ar6_co2_total (the scenario's
# reported FFI+AFOLU total), which is what Regular/Only Fossil/Only CO2/
# CO2+SO2 effectively freeze. That's NOT what Zero Fossil Energy freezes,
# though: that policy's CO2 FFI is zeroed by design, so its ENTIRE frozen
# CO2 signal is CO2 AFOLU alone (see POLICY 3 above) -- and AFOLU going
# negative is invisible in the FFI+AFOLU total (fossil emissions swamp it),
# so the original single check silently missed it. Corrected 2026-08-12,
# reported by the user, to check the actual CO2 quantity each policy
# freezes, not just the scenario's raw total.
#
# N2O SWEEP: CO2 is IDENTICAL across all five policies here (all five fill
# CO2 FFI/AFOLU from co2_non_afolu_ts/co2_afolu_ts exactly as 'regular'
# does in the production file -- see POLICY 1-5 below) -- deliberate, per
# task instructions ("do not alter CO2 or any non-N2O species in any
# arm"). Collapsed from the original's per-policy dict (5 different CO2
# treatments across the old 7-policy set) to one report, since printing
# the same numbers five times under five different policy labels would be
# noise, not signal -- same simplification ch4n2o_sweep.py made for its
# 3-policy set.
print("\n" + "=" * 60)
print("DIAGNOSTIC: net-negative CO2 (as frozen) at 2099.5")
print("(identical across all five policies here -- CO2 is unchanged by "
      "this file's policy set, see module docstring)")
print("=" * 60)

_total_v = ar6_co2_total["2099.5"].to_numpy()  # Mt CO2/yr
_afolu_v = ar6_co2_afolu["2099.5"].to_numpy()  # Mt CO2/yr
_eip_v   = ar6_co2_eip["2099.5"].to_numpy()    # Mt CO2/yr -- diagnostic only, no longer used to fill anything

_neg_mask = _total_v < 0
print(f"  {int(_neg_mask.sum())} of {len(_total_v)} scenarios negative at 2099.5")
print(f"  Median: {np.median(_total_v):,.1f} Mt CO2/yr   "
      f"Min: {np.min(_total_v):,.1f} Mt CO2/yr   Max: {np.max(_total_v):,.1f} Mt CO2/yr")
if _neg_mask.any():
    print("  Negative scenarios (frozen at this rate through 2300):")
    _sub = ar6_co2_total.loc[_neg_mask, ["Model", "Scenario", "2099.5"]].sort_values("2099.5")
    for _, _row in _sub.iterrows():
        print(f"    {_row['Model']} | {_row['Scenario']}: {_row['2099.5']:,.1f} Mt CO2/yr")

# Create scenario names
c6_scenario_names = []
for _, row in ar6_co2_total.iterrows():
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

    # Create scenario names: c6_name_policy
    policies = ALL_POLICIES
    batch_scenarios = []
    for c6_name in batch_c6_names:
        for policy in policies:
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

    print("  Filling C6 emissions...")
    for i, c6_idx in enumerate(range(batch_start_idx, batch_end_idx)):
        # Identify Model + Scenario from TOTAL dataset (master list)
        model = ar6_co2_total.iloc[c6_idx]["Model"]
        scenario = ar6_co2_total.iloc[c6_idx]["Scenario"]
        c6_name = c6_scenario_names[c6_idx]

        # =========================
        # TOTAL emissions
        # =========================
        co2_total_ts = df_to_timeseries(
            ar6_co2_total, model, scenario, policy_start, 2099.5
        )
        ch4_total_ts = df_to_timeseries(
            ar6_ch4_total, model, scenario, policy_start, 2099.5
        )
        n2o_total_ts = df_to_timeseries(
            ar6_n2o_total, model, scenario, policy_start, 2099.5
        )
        sulfur_ts = df_to_timeseries(            ar6_sulfur, model, scenario, policy_start, 2099.5
        )

        # New species (total only -- no AFOLU split used, see module
        # docstring); no unit conversion needed, AR6 units already match
        # FaIR's expected input units for all five.
        bc_ts  = df_to_timeseries(ar6_bc,  model, scenario, policy_start, 2099.5)
        oc_ts  = df_to_timeseries(ar6_oc,  model, scenario, policy_start, 2099.5)
        nox_ts = df_to_timeseries(ar6_nox, model, scenario, policy_start, 2099.5)
        co_ts  = df_to_timeseries(ar6_co,  model, scenario, policy_start, 2099.5)
        voc_ts = df_to_timeseries(ar6_voc, model, scenario, policy_start, 2099.5)

        # True reported fossil+industry CO2 (Emissions|CO2|Energy and
        # Industrial Processes) -- see module-level comment above
        # _CO2_EIP_VAR. Same Mt CO2/yr unit as co2_total_ts, so gets the
        # same Mt->Gt conversion below.
        co2_eip_ts = df_to_timeseries(ar6_co2_eip, model, scenario, policy_start, 2099.5)

        # =========================
        # AFOLU emissions
        # =========================
        co2_afolu_ts = df_to_timeseries(
            ar6_co2_afolu, model, scenario, policy_start, 2099.5
        )
        ch4_afolu_ts = df_to_timeseries(
            ar6_ch4_afolu, model, scenario, policy_start, 2099.5
        )
        n2o_afolu_ts = df_to_timeseries(
            ar6_n2o_afolu, model, scenario, policy_start, 2099.5
        )

        # Convert CO2 from Mt to Gt
        co2_total_ts = co2_total_ts / 1000.0
        co2_afolu_ts = co2_afolu_ts / 1000.0
        co2_eip_ts   = co2_eip_ts / 1000.0  # kept for diagnostics only -- see below, no longer used to fill

        # ========================================
        # TWO-CHANNEL CO2 PARTITION (2026-08-14, replaces the 2026-08-11
        # co2_eip_ts-based fix)
        # ========================================
        # The 2026-08-11 fix correctly identified that filling CO2 FFI with
        # co2_total_ts while ALSO filling CO2 AFOLU double-counts AFOLU, but
        # picked the wrong complement: co2_eip_ts (Emissions|CO2|Energy and
        # Industrial Processes) is a real reported AR6 variable, but it is
        # NOT total-minus-AFOLU -- AR6 separately reports "Other"/"Waste"
        # CO2 categories that fall outside both EIP and AFOLU. Audited
        # 2026-08-14: co2_eip_ts + co2_afolu_ts != co2_total_ts for 28.6% of
        # C6 scenarios (up to 3.2 Gt CO2/yr) and 36.2% of C3 scenarios (up
        # to 10.8 Gt CO2/yr), growing toward 2100. Policies filled from
        # co2_eip_ts (Only CO2, CO2+SO2, Only Fossil) were therefore running
        # different total CO2 than Regular (filled from co2_total_ts) for a
        # material share of scenarios -- corroborated structurally by Zero
        # Fossil (AFOLU-only) + Only Fossil (EIP-only) summing to
        # EIP+AFOLU, not Total, when they're supposed to be complements.
        #
        # Fixed by defining exactly two channels that partition co2_total_ts
        # with no gap and no overlap -- co2_eip_ts is no longer used to fill
        # anything (retained above only as a diagnostic quantity, e.g. for
        # the net-negative-CO2 printout below, which still reports it for
        # continuity):
        #   co2_afolu_channel     = co2_afolu_ts               (unchanged)
        #   co2_non_afolu_channel = co2_total_ts - co2_afolu_ts (NEW)
        # By construction, co2_non_afolu_channel + co2_afolu_channel ==
        # co2_total_ts exactly (Check H below verifies this holds through
        # FaIR, not just at this line) -- Other/Waste is now folded into
        # "non-AFOLU" rather than dropped. Every CO2-carrying policy below
        # fills exclusively from these two channels.
        #
        # Consequence flagged explicitly, not silently absorbed: Regular
        # previously always had CO2 AFOLU = 0, so it never received FaIR's
        # land-use-albedo forcing term (species_configs
        # land_use_cumulative_emissions_to_forcing, nonzero only for CO2
        # AFOLU -- see fair.py step 13). Every other CO2-carrying policy
        # already had real AFOLU and so already received it. Regular now
        # does too -- a real, accepted physics change (~0.0157 degC in
        # earlier single-scenario testing), not bookkeeping.
        #
        # Only Fossil's CO2 FFI specie -- filled with co2_non_afolu_channel,
        # same as Regular/Only CO2/CO2+SO2 -- therefore now represents "all
        # non-land-use CO2" (EIP + Other/Waste), NOT "energy and industrial
        # processes" strictly, despite the specie's literal FaIR name.
        # NOTE FOR METHODS: do not read "CO2 FFI" literally for any policy
        # in this script from this point on -- it is the non-AFOLU channel.
        co2_non_afolu_ts = co2_total_ts - co2_afolu_ts
        _co2_channels_by_scenario[c6_name] = {
            'total': co2_total_ts.copy(),
            'afolu': co2_afolu_ts.copy(),
            'non_afolu': co2_non_afolu_ts.copy(),
        }

        # (sulfur_nonfossil_ts removed — zero fossil zeroes Sulfur entirely)

        # Convert N2O from kt to Mt
        n2o_total_ts = n2o_total_ts / 1000.0
        n2o_afolu_ts = n2o_afolu_ts / 1000.0

        # Fossil-only CH4 and N2O = total minus AFOLU -- kept as a computed
        # difference because, unlike CO2, AR6 doesn't report a single
        # combined "non-AFOLU total" variable for these two gases (only
        # separate Energy/Industrial Processes/Other/Waste sub-categories
        # with lower individual coverage), so there's no directly-reported
        # equivalent to switch to.
        #
        # CO2's fossil+industry value used to be computed the same way
        # (co2_fossil_ts = co2_total_ts - co2_afolu_ts, added 2026-07-31 to
        # fix Only Fossil double-counting AFOLU CO2). Replaced 2026-08-11
        # with the true reported co2_eip_ts (Emissions|CO2|Energy and
        # Industrial Processes, extracted above) instead of computing it --
        # verified all 77 scenarios report it, but for 17-21 of them it
        # differs from total-minus-AFOLU by up to ~1800-3200 Mt CO2/yr,
        # since Total includes Other/Waste CO2 categories that
        # total-minus-AFOLU was silently folding into "fossil". Now used
        # for CO2 FFI in Only CO2, Only Fossil, and CO2+SO2 below -- see
        # each policy's comment for the double-counting bug this also
        # fixes.
        ch4_fossil_ts = ch4_total_ts - ch4_afolu_ts
        n2o_fossil_ts = n2o_total_ts - n2o_afolu_ts

        # ========================================
        # Define all scenario names up front.
        # PERCENTILE SWEEP: DRIVEN FROM ALL_POLICIES, not hardcoded. The
        # original built five `scen_*` locals by hand and then repeated that
        # five-element list at four separate sites; going 5 -> 10 arms that
        # way silently drops arms wherever a list was missed. Every site now
        # iterates _all_scens, so the arm count lives in exactly one place.
        # ========================================
        scen_of = {_p: f"{c6_name}_{_p}" for _p in ALL_POLICIES}
        _all_scens = [scen_of[_p] for _p in ALL_POLICIES]
        assert len(_all_scens) == len(ALL_POLICIES) == 10, \
            f"expected 10 arms, got {len(ALL_POLICIES)}: {ALL_POLICIES}"
        scen_ar6 = scen_of['ar6']
        scen_zero_n2o = scen_of['zero_N2O']
        scen_frozen2026 = scen_of['2026_frozen']

        # Copy SSP245 baseline into every policy scenario.
        for _scen in _all_scens:
            f.emissions.loc[dict(scenario=_scen)] = baseline_emissions
            f.forcing.loc[dict(scenario=_scen)] = baseline_forcing

        # ========================================
        # GAP FILL: 2020.5–2025.5 with C6 data (gap_start/gap_end defined
        # once above, alongside the RCMIP harmonization anchor)
        # ========================================
        # RCMIP/SSP245 is used through 2019.5, since the C6 database has no
        # real reported signal before 2020.5 (see note above gap_start).
        # The baseline above uses SSP245 for 2015–2026.5, but we want
        # each scenario's own trajectory once it actually has one. We extract
        # the C6 values for gap_start-gap_end and overwrite all five policies
        # identically — policies don't diverge until 2026.5.
        co2_total_gap = df_to_timeseries(
            ar6_co2_total, model, scenario, gap_start, gap_end
        ) / 1000.0  # Mt → Gt
        co2_afolu_gap = df_to_timeseries(
            ar6_co2_afolu, model, scenario, gap_start, gap_end
        ) / 1000.0  # Mt → Gt
        ch4_total_gap = df_to_timeseries(
            ar6_ch4_total, model, scenario, gap_start, gap_end
        )
        n2o_total_gap = df_to_timeseries(
            ar6_n2o_total, model, scenario, gap_start, gap_end
        ) / 1000.0  # kt → Mt
        sulfur_gap = df_to_timeseries(
            ar6_sulfur, model, scenario, gap_start, gap_end
        )
        bc_gap  = df_to_timeseries(ar6_bc,  model, scenario, gap_start, gap_end)
        oc_gap  = df_to_timeseries(ar6_oc,  model, scenario, gap_start, gap_end)
        nox_gap = df_to_timeseries(ar6_nox, model, scenario, gap_start, gap_end)
        co_gap  = df_to_timeseries(ar6_co,  model, scenario, gap_start, gap_end)
        voc_gap = df_to_timeseries(ar6_voc, model, scenario, gap_start, gap_end)

        # Harmonize each gap-fill series to RCMIP's historical 2014.5 value,
        # fading to zero by gap_end (2025.5) -- see harmonize_to_rcmip().
        co2_total_gap = harmonize_to_rcmip(co2_total_gap, rcmip_ref['CO2 FFI'])
        co2_afolu_gap = harmonize_to_rcmip(co2_afolu_gap, rcmip_ref['CO2 AFOLU'])
        ch4_total_gap = harmonize_to_rcmip(ch4_total_gap, rcmip_ref['CH4'])
        n2o_total_gap = harmonize_to_rcmip(n2o_total_gap, rcmip_ref['N2O'])
        sulfur_gap    = harmonize_to_rcmip(sulfur_gap,    rcmip_ref['Sulfur'])
        bc_gap        = harmonize_to_rcmip(bc_gap,        rcmip_ref['BC'])
        oc_gap        = harmonize_to_rcmip(oc_gap,        rcmip_ref['OC'])
        nox_gap       = harmonize_to_rcmip(nox_gap,       rcmip_ref['NOx'])
        co_gap        = harmonize_to_rcmip(co_gap,        rcmip_ref['CO'])
        voc_gap       = harmonize_to_rcmip(voc_gap,       rcmip_ref['VOC'])

        for _gap_scen in _all_scens:   # PERCENTILE SWEEP: all 10 arms, driven from ALL_POLICIES
            fill(f.emissions, co2_total_gap, scenario=_gap_scen, specie='CO2 FFI',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, co2_afolu_gap, scenario=_gap_scen, specie='CO2 AFOLU',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, ch4_total_gap, scenario=_gap_scen, specie='CH4',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, n2o_total_gap, scenario=_gap_scen, specie='N2O',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, sulfur_gap, scenario=_gap_scen, specie='Sulfur',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, bc_gap, scenario=_gap_scen, specie='BC',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, oc_gap, scenario=_gap_scen, specie='OC',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, nox_gap, scenario=_gap_scen, specie='NOx',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, co_gap, scenario=_gap_scen, specie='CO',
                 timepoints=slice(gap_start, gap_end))
            fill(f.emissions, voc_gap, scenario=_gap_scen, specie='VOC',
                 timepoints=slice(gap_start, gap_end))

        # ========================================
        # ALL FIVE ARMS: shared CO2 (both channels), CH4, Sulfur, BC, OC,
        # NOx, CO, VOC (N2O SWEEP) -- identical to how 'regular' fills these
        # species in the production file's POLICY 1. Two-channel CO2
        # partition unchanged (see block above scen_ar6's definition for the
        # full history/rationale): CO2 FFI = non-AFOLU channel, CO2 AFOLU =
        # AFOLU channel -- sums to co2_total_ts exactly. Filled once per
        # scenario name in a loop, rather than five times under five
        # different policy names, precisely BECAUSE these species never
        # differ across arms in this file -- see module docstring / task
        # instructions ("do not alter CO2 or any non-N2O species in any arm").
        # ========================================
        for _scen in _all_scens:
            fill(f.emissions, co2_non_afolu_ts, scenario=_scen, specie='CO2 FFI',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, co2_afolu_ts, scenario=_scen, specie='CO2 AFOLU',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, ch4_total_ts, scenario=_scen, specie='CH4',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, sulfur_ts, scenario=_scen, specie='Sulfur',
                 timepoints=slice(policy_start, 2099.5))
            # C6-sourced (not SSP2-4.5 background, unlike wholesale_removal_coolers.py)
            fill(f.emissions, bc_ts, scenario=_scen, specie='BC',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, oc_ts, scenario=_scen, specie='OC',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, nox_ts, scenario=_scen, specie='NOx',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, co_ts, scenario=_scen, specie='CO',
                 timepoints=slice(policy_start, 2099.5))
            fill(f.emissions, voc_ts, scenario=_scen, specie='VOC',
                 timepoints=slice(policy_start, 2099.5))

        # ========================================
        # N2O pathways -- the ONE thing that differs across the ten arms.
        # Every pathway (except 'ar6', the unmodified reference) is anchored
        # to THIS SCENARIO'S OWN N2O value at policy_start, read at runtime
        # from n2o_total_ts itself -- never a hardcoded emissions level.
        # ========================================
        n2o_scenario_2026_5 = float(n2o_total_ts[0, 0])  # scenario's own AR6 N2O at policy_start (Mt N2O/yr)

        # POLICY 1: ar6 -- the scenario's own AR6 N2O trajectory, unmodified.
        fill(f.emissions, n2o_total_ts, scenario=scen_ar6, specie='N2O',
             timepoints=slice(policy_start, 2099.5))

        # POLICY 2: zero_N2O -- exactly 0 from policy_start onward.
        fill(f.emissions, 0, scenario=scen_zero_n2o, specie='N2O',
             timepoints=slice(policy_start, None))

        # POLICY 3: 2026_frozen -- held at the scenario's own policy_start
        # value, constant through 2099.5 -- the generic FREEZE-FORWARD step
        # below then continues that same value through 2300, same as every
        # other already-constant species elsewhere in this pipeline (e.g.
        # the production file's zero_CO2_frozen_nonCO2 policy).
        fill(f.emissions, n2o_scenario_2026_5, scenario=scen_frozen2026, specie='N2O',
             timepoints=slice(policy_start, 2099.5))

        # POLICIES 4-10: the seven empirical percentile arms.
        #
        #     N2O_arm(t) = pathway_fraction(t) * scenario_N2O(2026.5)
        #
        # pathway_fraction is read STRAIGHT from the CSV column. The values
        # are already fractional (exactly 1.0 at 2026.5, asserted at module
        # load), so they are applied as-is: no re-normalisation, and
        # specifically no division by any CSV anchor -- the dropped
        # ambitious_mitigation arm divided by its column's own 2026.5 value
        # (11.0) because that column was in absolute Mt N2O/yr. Doing that
        # here would divide an already-fractional series by 1.0 at best, and
        # silently rescale every arm if the CSV ever changed units. The
        # percentile arms are implemented from their own spec; the structural
        # resemblance to the old arm is incidental.
        _n2o_window_mask = (_n2o_pct_years >= policy_start) & (_n2o_pct_years <= 2099.5)
        for _pct_pol in PCT_POLICIES:
            _frac_window = _n2o_pct_frac[_pct_pol][_n2o_window_mask]
            if len(_frac_window) != n2o_total_ts.shape[0]:
                raise ValueError(
                    f"{_N2O_PCT_CSV_PATH} column {_pct_pol}: {policy_start}-2099.5 window "
                    f"has {len(_frac_window)} rows but this scenario's own n2o_total_ts "
                    f"has {n2o_total_ts.shape[0]} -- the CSV's year grid no longer aligns "
                    f"with the AR6 pipeline's annual .5-timepoint grid. "
                    f"Do not trust the {_pct_pol} arm until resolved."
                )
            # Continuity at policy start: fraction is 1.0 there, so the arm
            # must begin at the scenario's own AR6 N2O value, not at some
            # pathway-derived level.
            assert abs(_frac_window[0] - 1.0) < 1e-9, (
                f"{_pct_pol}: fraction at {policy_start} is {_frac_window[0]!r}, expected 1.0")
            _n2o_pct_ts = (_frac_window * n2o_scenario_2026_5)[:, np.newaxis]
            fill(f.emissions, _n2o_pct_ts, scenario=scen_of[_pct_pol], specie='N2O',
                 timepoints=slice(policy_start, 2099.5))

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
    # N2O SWEEP: rewritten for the 5-arm set. No CO2 is ever zeroed here
    # (deliberate -- CO2 is identical across all five policies, see module
    # docstring). Only 'zero_N2O' zeroes anything at all; 'ar6',
    # '2026_frozen', 'ambitious_mitigation', and 'increasing' all carry a
    # nonzero N2O pathway by construction, so none of them belong in this
    # "expect exactly 0" dict.
    _expected_zero_species = {
        'zero_N2O': ['N2O'],
    }
    _check_c_end = float(tp_arr_freeze[-1])
    for _c6_name in batch_c6_names:
        for _policy, _zero_species in _expected_zero_species.items():
            _scen_name = f"{_c6_name}_{_policy}"
            for _sp in _zero_species:
                _sel = f.emissions.sel(
                    scenario=_scen_name, specie=_sp,
                    timepoints=slice(policy_start, _check_c_end),
                )
                _vals_np = _sel.values  # (timepoints, config)
                _bad = np.argwhere(_vals_np != 0)
                if _bad.size > 0:
                    _tp_i, _cfg_i = _bad[0]
                    _bad_tp = float(np.asarray(_sel.timepoints)[_tp_i])
                    _bad_cfg = str(np.asarray(_sel.config)[_cfg_i])
                    _bad_val = float(_vals_np[_tp_i, _cfg_i])
                    raise ValueError(
                        f"CHECK C FAILED: policy={_policy} species={_sp} "
                        f"scenario={_scen_name} config={_bad_cfg} "
                        f"timepoint={_bad_tp}: value={_bad_val} "
                        f"(expected exactly 0 from {policy_start} through {_check_c_end})."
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
    # (a) the CSV's own post-2100 values must equal its 2099.5 value exactly
    if batch_start_idx == 0:
        _i_2099_5 = int(np.argmin(np.abs(_n2o_pct_years - 2099.5)))
        for _pct_pol in PCT_POLICIES:
            _col = _n2o_pct_frac[_pct_pol]
            _post = _col[_n2o_pct_years > 2099.5 + 1e-9]
            if not np.array_equal(_post, np.full_like(_post, _col[_i_2099_5])):
                _worst = float(np.max(np.abs(_post - _col[_i_2099_5])))
                raise ValueError(
                    f"CHECK N FAILED (CSV): {_N2O_PCT_CSV_PATH} column {_pct_pol} is not "
                    f"flat after 2099.5 (max deviation {_worst:.3e} from its 2099.5 value "
                    f"{_col[_i_2099_5]:.6g}). Freeze-forward would then silently replace the "
                    f"CSV's intended post-2100 trajectory. Re-run "
                    f"select_n2o_percentile_pathways.py."
                )
        print(f"  Check N (a) passed: all {len(PCT_POLICIES)} percentile columns are exactly "
              f"flat from 2099.5 through {_n2o_pct_years[-1]:.1f} -- freeze-forward cannot "
              f"discard an intended post-2100 trajectory because there is none to discard.")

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
        _tp_window = tp_arr_freeze[(tp_arr_freeze >= policy_start) & (tp_arr_freeze <= 2099.5)]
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
        for _policy in policies:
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

    # Store results by policy. N2O SWEEP additions (task instructions --
    # this sweep needs more than temperature+emissions saved):
    # concentration_N2O, concentration_CO2, forcing_N2O, forcing_total --
    # all extracted the same way temperature already is (an xarray .loc
    # selection on the (scenario, layer/specie) dims), no new mechanism.
    results = {p: {'temp': [], 'co2_ffi': [], 'co2_afolu': [], 'ch4': [], 'n2o': [], 'sulfur': [],
                    'concentration_n2o': [], 'concentration_co2': [], 'forcing_n2o': [], 'forcing_total': []}
               for p in ALL_POLICIES}

    weights_51yr = np.ones(52)
    weights_51yr[0] = 0.5
    weights_51yr[-1] = 0.5

    for c6_name in batch_c6_names:
        for policy in policies:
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
            results[policy]['forcing_n2o'].append(
                f.forcing.loc[dict(scenario=scenario_name, specie='N2O')]
            )
            results[policy]['forcing_total'].append(
                f.forcing_sum.loc[dict(scenario=scenario_name)]
            )

    # Concatenate along config axis
    for policy in policies:
        for key in results[policy]:
            results[policy][key] = np.concatenate(results[policy][key], axis=1)

    # Clean up
    del f
    gc.collect()

    # `configs` returned too (item 1, raw-output saving): identical every
    # batch (climate ensemble membership is independent of which C6
    # scenarios are in this batch -- see the `f.define_configs(configs)`
    # call above), so any caller wanting to save config identifiers can take
    # them from any one batch's return value.
    return results, timebounds, timepoints, configs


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
        _res_2100, _tb_2100, _tp_2100, _cfgs_2100 = process_c6_batch(0, _reg_batch_end, time_end=2100)
        print(f"  Running scenarios 0-{_reg_batch_end - 1} with time_end=2300...")
        _res_2300, _tb_2300, _tp_2300, _cfgs_2300 = process_c6_batch(0, _reg_batch_end, time_end=2300)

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
        _TIMEBOUNDS_KEYS = {'temp', 'concentration_n2o', 'concentration_co2', 'forcing_n2o', 'forcing_total'}
        _all_match = True
        for _policy in _reg_policies:
            for _key in _res_2100[_policy]:
                _a = _res_2100[_policy][_key]
                if _key in _TIMEBOUNDS_KEYS:
                    _b = _res_2300[_policy][_key][_tb_shared_idx, :]
                    _year_arr = _tb_2100_arr
                else:
                    _b = _res_2300[_policy][_key][_tp_shared_idx, :]
                    _year_arr = _tp_2100_arr

                if not np.allclose(_a, _b, atol=_CHECK_D_ATOL, rtol=0):
                    _all_match = False
                    _diff = np.abs(_a - _b)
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
            # already has a raw output file on disk.
            already_done = [os.path.exists(_scenario_raw_path(n)) for n in batch_c6_names_here]
            if all(already_done) and len(already_done) > 0:
                _log(f"Batch {batch_num + 1}/{n_batches} ({', '.join(batch_c6_names_here)}): "
                     f"SKIPPED, already completed (resume)")
                n_skipped += 1
                continue

            _log(f"Batch {batch_num + 1}/{n_batches} starting ({', '.join(batch_c6_names_here)})")
            batch_results, timebounds, timepoints, batch_configs = process_c6_batch(batch_start, batch_end)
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
                if os.path.exists(_path):
                    continue  # already written by a prior partial run of this exact batch
                _save_kwargs = {
                    'timebounds': _tb_arr_save, 'timepoints': _tp_arr_save,
                    'config_ids': _config_ids_save,
                    'scenario_id': np.asarray([_c6_name]),
                    'axis_order_temperature': np.asarray(["timebounds", "config"]),
                    'axis_order_emissions': np.asarray(["timepoints", "config"]),
                    # N2O SWEEP additions: same (timebounds, config) axis
                    # order as temperature (see results-extraction comment
                    # for why -- confirmed against installed FaIR dims).
                    'axis_order_concentration': np.asarray(["timebounds", "config"]),
                    'axis_order_forcing': np.asarray(["timebounds", "config"]),
                }
                for _policy in ALL_POLICIES:
                    _temp_flat = batch_results[_policy]['temp']  # (timebounds, n_scen_in_batch*n_cfg)
                    _n_scen_here = len(batch_c6_names_here)
                    _temp_3d = _temp_flat.reshape(_temp_flat.shape[0], _n_scen_here, _n_cfg_save)
                    _save_kwargs[f'{_policy}__temperature'] = _temp_3d[:, _local_i, :].astype(np.float32)
                    for _key in ('co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur'):
                        _flat = batch_results[_policy][_key]
                        _3d = _flat.reshape(_flat.shape[0], _n_scen_here, _n_cfg_save)
                        _save_kwargs[f'{_policy}__{_key}'] = _3d[:, _local_i, :].astype(np.float32)
                    # N2O SWEEP: concentration_N2O, concentration_CO2,
                    # forcing_N2O, forcing_total -- same reshape pattern as
                    # temperature (timebounds-shaped, not timepoints-shaped).
                    for _key in ('concentration_n2o', 'concentration_co2', 'forcing_n2o', 'forcing_total'):
                        _flat = batch_results[_policy][_key]
                        _3d = _flat.reshape(_flat.shape[0], _n_scen_here, _n_cfg_save)
                        _save_kwargs[f'{_policy}__{_key}'] = _3d[:, _local_i, :].astype(np.float32)
                np.savez_compressed(_path, **_save_kwargs)
            _log(f"Batch {batch_num + 1}/{n_batches}: wrote raw output for "
                 f"{len(batch_c6_names_here)} scenario(s) to {_per_scenario_dir}/")

            del batch_results
            gc.collect()

        _log(f"All batches processed: {n_run} run, {n_skipped} skipped (resumed).")

        # Reconstruct all_results by reloading every scenario's file -- cheap
        # local I/O, keeps the downstream summary-stats/figure code (which
        # expects the old concatenated-across-scenarios shape) unchanged.
        _log("Reloading per-scenario raw output to assemble full-category arrays...")
        all_results = {p: {'temp': [], 'co2_ffi': [], 'co2_afolu': [], 'ch4': [], 'n2o': [], 'sulfur': [],
                            'concentration_n2o': [], 'concentration_co2': [], 'forcing_n2o': [], 'forcing_total': []}
                        for p in ALL_POLICIES}
        for _c6_name in c6_scenario_names:
            _d = np.load(_scenario_raw_path(_c6_name), allow_pickle=False)
            if timebounds is None:
                timebounds = _d['timebounds']
                timepoints = _d['timepoints']
                batch_configs = _d['config_ids']
            for _policy in ALL_POLICIES:
                all_results[_policy]['temp'].append(_d[f'{_policy}__temperature'].astype(np.float64)[:, None, :])
                for _key in ('co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur',
                             'concentration_n2o', 'concentration_co2', 'forcing_n2o', 'forcing_total'):
                    all_results[_policy][_key].append(_d[f'{_policy}__{_key}'].astype(np.float64)[:, None, :])
        for _policy in ALL_POLICIES:
            for _key in all_results[_policy]:
                # (time, 1, config) per scenario -> concatenate on the scenario
                # axis, then flatten (scenario, config) together to match the
                # original flat (time, scenario*config) shape the rest of this
                # script expects.
                _stacked = np.concatenate(all_results[_policy][_key], axis=1)  # (time, n_scen, n_cfg)
                all_results[_policy][_key] = _stacked.reshape(_stacked.shape[0], -1)

    else:
        # Process all at once (legacy path -- not the sweep's configuration;
        # BATCH_SIZE=1/calibrated always takes the MEMORY_EFFICIENT branch
        # above, which is where incremental save/resume is implemented).
        # No incremental saving here: a single process_c6_batch(0, n) call
        # can't be split into resumable units.
        all_results, timebounds, timepoints, batch_configs = process_c6_batch(0, n_c6_scenarios)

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
    print("\nSaving raw output (item 1)...")
    _raw_out_dir = "raw_output"
    os.makedirs(_raw_out_dir, exist_ok=True)
    _tb_arr_save = np.asarray(timebounds)
    _tp_arr_save = np.asarray(timepoints)
    _config_ids_save = np.asarray([str(c) for c in batch_configs])
    _scenario_ids_save = np.asarray(c6_scenario_names)
    _n_scen_save = len(c6_scenario_names)
    _n_cfg_save = len(batch_configs)

    _raw_bytes_total = 0
    for _policy in ALL_POLICIES:
        _temp_flat = all_results[_policy]['temp']       # (timebounds, n_scen*n_cfg)
        _temp_3d = _temp_flat.reshape(_temp_flat.shape[0], _n_scen_save, _n_cfg_save).astype(np.float32)

        _emis_3d = {}
        for _key in ('co2_ffi', 'co2_afolu', 'ch4', 'n2o', 'sulfur'):
            _flat = all_results[_policy][_key]           # (timepoints, n_scen*n_cfg)
            _emis_3d[_key] = _flat.reshape(_flat.shape[0], _n_scen_save, _n_cfg_save).astype(np.float32)

        # N2O SWEEP additions: concentration_N2O, concentration_CO2,
        # forcing_N2O, forcing_total -- same (timebounds, scenario, config)
        # shape as temperature, not the (timepoints, ...) shape emissions use.
        _extra_3d = {}
        for _key in ('concentration_n2o', 'concentration_co2', 'forcing_n2o', 'forcing_total'):
            _flat = all_results[_policy][_key]           # (timebounds, n_scen*n_cfg)
            _extra_3d[_key] = _flat.reshape(_flat.shape[0], _n_scen_save, _n_cfg_save).astype(np.float32)

        _out_path = os.path.join(_raw_out_dir, f"{OUTPUT_PREFIX}{_policy}_raw.npz")
        np.savez_compressed(
            _out_path,
            temperature=_temp_3d,               # (timebounds, scenario, config), float32, degC
            co2_ffi=_emis_3d['co2_ffi'],         # (timepoints, scenario, config), float32, GtCO2/yr
            co2_afolu=_emis_3d['co2_afolu'],     # (timepoints, scenario, config), float32, GtCO2/yr
            ch4=_emis_3d['ch4'],                 # (timepoints, scenario, config), float32, MtCH4/yr
            n2o=_emis_3d['n2o'],                 # (timepoints, scenario, config), float32, MtN2O/yr
            sulfur=_emis_3d['sulfur'],           # (timepoints, scenario, config), float32, MtSO2/yr
            concentration_N2O=_extra_3d['concentration_n2o'],  # (timebounds, scenario, config), float32, ppb
            concentration_CO2=_extra_3d['concentration_co2'],  # (timebounds, scenario, config), float32, ppm
            forcing_N2O=_extra_3d['forcing_n2o'],              # (timebounds, scenario, config), float32, W/m2
            forcing_total=_extra_3d['forcing_total'],          # (timebounds, scenario, config), float32, W/m2 (f.forcing_sum)
            timebounds=_tb_arr_save.astype(np.float32),
            timepoints=_tp_arr_save.astype(np.float32),
            config_ids=_config_ids_save,
            scenario_ids=_scenario_ids_save,
            axis_order_temperature=np.asarray(["timebounds", "scenario", "config"]),
            axis_order_emissions=np.asarray(["timepoints", "scenario", "config"]),
            axis_order_concentration=np.asarray(["timebounds", "scenario", "config"]),
            axis_order_forcing=np.asarray(["timebounds", "scenario", "config"]),
        )
        _raw_bytes_total += os.path.getsize(_out_path)
        print(f"  Saved: {_out_path}  "
              f"(temperature {_temp_3d.shape}, emissions {_emis_3d['co2_ffi'].shape}, "
              f"{os.path.getsize(_out_path) / 1e6:.1f} MB compressed)")

    print(f"  Total raw output: {_raw_bytes_total / 1e9:.2f} GB compressed, "
          f"{len(ALL_POLICIES)} policies.")
    print(f"  Load with: np.load('raw_output/{OUTPUT_PREFIX}<policy>_raw.npz') -- "
          f"self-describing (config_ids/scenario_ids/timebounds/timepoints/axis_order_* "
          f"included), no reference to this run needed to interpret the arrays.")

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

    zero_n2o_temp = all_results["zero_N2O"]["temp"]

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
    diff_2100 = all_results["ar6"]["temp"][idx_2100_stat, :] - all_results["zero_N2O"]["temp"][idx_2100_stat, :]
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
    _POLICY_LABELS = {
        "ar6":          "ar6 (reference)",
        "zero_N2O":     "Zero N2O",
        "2026_frozen":  "2026 Frozen",
    }
    def _policy_label(_p):
        # NB: must be a function, not a dict.get(default) -- an f-string
        # default is evaluated for EVERY key, including 'ar6', where the
        # int(_p[3:]) percentile parse is meaningless and raises.
        if _p in _POLICY_LABELS:
            return _POLICY_LABELS[_p]
        return f"N2O ambition {int(_p[3:])}th pctile"

    base_scenarios = {_policy_label(_p): _p for _p in ALL_POLICIES}
    assert len(base_scenarios) == len(ALL_POLICIES), \
        f"label collision building base_scenarios: {base_scenarios}"

    for policy_name, policy_key in base_scenarios.items():
        temp = all_results[policy_key]['temp']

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
        temp = all_results[policy_key]['temp']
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
        temp = all_results[policy_key]['temp']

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
    _idx_2100_pd = np.where(timebounds == 2100)[0][0]
    _paired_diffs = {
        f'diff_ar6_minus_{_p}':
            all_results['ar6']['temp'][_idx_2100_pd, :] - all_results[_p]['temp'][_idx_2100_pd, :]
        for _p in ALL_POLICIES if _p != 'ar6'
    }
    assert len(_paired_diffs) == len(ALL_POLICIES) - 1, \
        f"expected {len(ALL_POLICIES) - 1} paired diffs, built {len(_paired_diffs)}"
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
    _regular_temp_21stc = all_results['ar6']['temp'][_c6_mask_21stc, :]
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
        temp = all_results[policy_key]['temp']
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
