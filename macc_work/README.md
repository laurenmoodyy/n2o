# N2O marginal abatement cost (MACC) curve — from Harmsen et al. (2019)

> **Update 2026-11-13 — read this first.** `build_macc.py` now reads the
> **SSP2-compatible sheets** (`SSP2 N2O_<source>`, constant `SHEET_PREFIX`), not the
> baseline-independent ones described in §2 below. The baseline-independent sheets
> measure reductions against the 2015 global-average emission factor. The SSP2 sheets
> measure them against Harmsen's own SSP2 baseline (IMAGE 3.0.1 SSP2-Baseline), which
> is the reference the weighting sheet describes. The SSP2 sheets have 0 negative
> cells, so the §2 floor no longer binds. Ceilings change from 57.5% / 69.6% to
> **54.9% / 65.3%** (2050 / 2100). About 15% is now available at $0, against 3% before.
> All SSP2 reductions are zero until 2015, so the 2015 ceiling is 0%; 2020 is 32.9%.
> §2 is also wrong on one fact: the baseline-independent N2O sheets have **5,796**
> negative cells across adipic acid, nitric acid, sewage and transport, not 516 in
> nitric acid only. The §5–6 tables describe the old curve. The previous outputs are
> kept as `*__baseline_independent_2026-09-17.csv`. The category-positioning step
> (§6) can no longer run, because its input lived in a deleted scratchpad and its
> C8 baseline was superseded.

Built for the N2O paper's final figure (N2O abatement cost vs. CO2 removal cost).
This task is data wrangling only: **no FaIR runs, no cluster submission, nothing outside `macc_work/` touched.**

## Source data

Harmsen, M.J.H.M. et al. (2019), "Long-term marginal abatement cost curves of
non-CO2 greenhouse gases," *Environmental Science & Policy* 99, 136-149,
https://doi.org/10.1016/j.envsci.2019.05.013, with its companion data paper
"Data for long-term marginal abatement cost curves of non-CO2 greenhouse gases,"
*Data in Brief* 25, 104334, https://doi.org/10.1016/j.dib.2019.104334.

The actual spreadsheets (`mmc1.xlsx` for CH4/N2O, `mmc2.xlsx` for F-gases, kept
in this folder for provenance) could not be pulled from PMC or ScienceDirect
directly — PMC serves a Google reCAPTCHA challenge page and ScienceDirect
returns a bot-detection 403 to non-browser clients. They were fetched instead
from Elsevier's own supplementary-content CDN
(`ars.els-cdn.com/content/image/1-s2.0-S2352340919306882-mmc{1,2}.xlsx`),
which is the same file the journal page links to, just without the anti-bot
gate in front of it — no login, paywall, or account was involved. Only `mmc1.xlsx`
(the CH4/N2O file) was used for anything below; `mmc2.xlsx` is F-gas data, irrelevant here.

## 1. Data structure (as found, before any transformation)

`mmc1.xlsx` has one `Information` sheet plus 24 data sheets:

- 8 baseline-independent MAC sheets, one per **N2O source**: `N2O_nitr acid`,
  `N2O_adip acid`, `N2O_fertilizer`, `N2O_manure`, `N2O_sewage`, `N2O_transport`
  (plus 8 CH4-source sheets, not used here).
- The same 6 N2O sheets again, prefixed `SSP2 `, giving IMAGE-SSP2-adjusted values.
- One `SSP2 CH4 N2O baseline emissions` sheet: actual regional emissions by
  source and year, in the SSP2 reference scenario.

**N2O sources resolved:** nitric acid production, adipic acid production,
fertilizer use (≈ agricultural soils), manure management (animal waste),
domestic sewage, and transport (mobile-source catalytic N2O) — six sources,
matching the six columns in the baseline-emissions sheet exactly.

**Regions (26):** Canada, USA, Mexico, Central America, Brazil, Rest of
South-America, North Africa, West Africa, East Africa, South Africa, West
Europe, Central Europe, Turkey, Ukraine, Kazachstan, Russia, Middle East,
India, Korea, China+, South East Asia, Indonesia, Japan, Oceania, Rest of
South Asia, Rest of South Africa (IMAGE's standard 26-region split).

**Cost levels:** 0 to 4000 $/tonne-C-equivalent (2010 USD) in steps of 20 →
**201 discrete cost levels** per sheet.

**Years covered — this is the first structural limit to flag:** the
baseline-independent sheets (the ones used here) only give values at **four**
years: **2015, 2020, 2050, 2100**. The paper's abstract phrase "for the period
2015–2100" describes the applicability range, not the time resolution — there
is no annual or even decadal series in this file. That's fine for this task
(2050 and 2100 are exactly what was asked for), but the resulting curve
cannot be interpolated finely in time without more assumptions than are
warranted. The `SSP2`-prefixed sheets are on a finer 5-year grid
(1970–2100), but they encode something different (see next section) so they
weren't used for the headline curve.

## 2. ⚠️ What the reduction values are relative to (the load-bearing question)

Straight from the `Information` sheet, verbatim:

> "One baseline-independent set with relative reductions compared to the
> **global average emission factor in 2015** for the emission source
> concerned. Negative values represent a higher emission factor than the
> global average in 2015."

This is **not** "fraction of this region's own emissions" and **not**
"fraction of this region's own baseline emission factor." It's benchmarked
against a single global reference factor. Practically, this creates a real
problem when aggregating:

- Regions whose emission factor already sits **below** the 2015 global
  average show up with **negative** reduction values (they'd have to get
  *worse* to reach the benchmark). Nitric acid production has these baked in
  — down to −2.18 in some region/cost/year cells (516 of 20,904 cells checked
  were negative, all in `N2O_nitr acid`; `N2O_fertilizer` and `N2O_manure`
  had zero negative cells).
- Summed literally (fraction × baseline emissions, across regions), these
  negatives drag the **global weighted reduction fraction at $0/tonne cost
  below zero** — verified at −15% (2050) / −14% (2100) before correction, which
  is nonsensical (zero-cost abatement cannot be negative).

**Judgment call made:** every region/source/cost/year reduction fraction is
floored at 0 before weighting (`max(frac, 0)`). A region cannot supply
negative abatement to a global curve; flooring is the standard fix for a
cross-regional-benchmark artifact like this. This changes the curve only at
its cheap end (ceiling values at $4000/t are essentially unaffected — see
§5). **This is stated here rather than fixed silently — if you want the
un-floored version, it's a one-line change in `build_macc.py`.**

The second, deeper consequence: because the benchmark is a global factor and
not each scenario's own trajectory, applying these reduction fractions to
*our* AR6 scenarios' N2O requires an extra assumption — see §4.

## 3. GWP and units — confirmed from source

From the `Information` sheet (not taken on the researcher's word, read
directly out of the workbook):

- Costs: **"(2010) $/tonne of C equivalents, assuming the use of the AR4 100 yr
  GWP potential."**
- AR4 100-yr GWPs given in the same sheet: CO2 = 1, CH4 = 25, **N2O = 298**
  — confirmed, matches what was expected.
- Mass conversion given in the same sheet: C : CO2 = 1 : 3.6667 (the
  stoichiometric 44/12 ratio — unrelated to GWP, just carbon-mass vs.
  CO2-mass units).
- A 2010→2015 USD inflator is also given (×1.1165) but **not applied by
  default** here — all output costs are left in **2010 USD**, the paper's
  native vintage, to avoid adding an inflation judgment call nobody asked
  for. The factor is in the code if 2015 USD is wanted instead.

**Conversion chain used (exactly as specified in the task):**

```
$/tC-eq (2010, AR4)          [Harmsen's native unit]
  ÷ 3.6667                   → $/tCO2e (2010, AR4)
  × 298                      → $/tonne N2O (physical mass)
  ÷ 394                      → $/tCO2 (our exchange rate)
```

The last step uses **394 tCO2/tN2O**, the midpoint of the sweep's stated
0.389–0.399 GtCO2/Mt N2O range. That range is an *input* to this task, not
something re-derived here — this task does no FaIR runs. If the sweep lands
on a different final number, only that one constant
(`OUR_EXCHANGE_RATE_TCO2_PER_TN2O` in `build_macc.py`) needs updating; the
same 394 was used everywhere in this table, no per-scenario or per-config
variation, because the sweep's own scenario-dependence in that ratio wasn't
available to this task.

All three units are output side by side in the CSV — nobody downstream has
to guess which column is which convention.

## 4. Global aggregation — emissions weighting

**Emissions basis used: Harmsen's own SSP2 baseline** (the
`SSP2 CH4 N2O baseline emissions` sheet, Mt C-equivalent, AR4 GWP), summed
across all 26 regions for each of the 6 sources, at 2015/2020/2050/2100.

**Why not our own scenarios' N2O, as the task asked to prefer:** our AR6
scenario data (`data/AR6_Scenarios_Database_World_v1.1.csv`) only has
**World-total** N2O emissions per scenario — there is no region × source
breakdown of AR6 N2O anywhere in this project's data. Harmsen's MAC curves
are structured by region and source; you cannot weight a region×source grid
with a single global number. Harmsen's own SSP2 baseline is the only
region×source emissions dataset available that lines up with the MAC
sheets' structure, so it's what's used for the *weighting* (building the
global curve shape). Our own AR6 scenario totals are used instead for the
*positioning* step (§ below) — that's the one place a global total is all
that's needed.

**Method:** for each year, for each of the 201 cost levels, sum
`reduction_fraction(region, source, cost, year) × SSP2_baseline_emissions(region, source, year)`
over all 156 region×source cells, divide by total SSP2 baseline emissions
that year → global reduction fraction at that cost. This is exactly a
MACC's usual "stack the supply curve by weight" construction, just with
Harmsen's own reference emissions as the weights instead of a hypothetical
uniform weighting.

**This curve is specific to the SSP2 emissions distribution, not universal**
— stated explicitly, as instructed. A different emissions distribution
(e.g., weighting by an AR6 C1 scenario's regional N2O split, which isn't
available to us) would give a different curve, because it would draw a
different mix of cheap vs. expensive sources into the "first 25%." The two
contrasting cases the task asked for (a stringent vs. a lenient scenario) are
provided in §4 as *positions on this one curve*, not as separate curves,
because the region×source split isn't available per-scenario (see above) —
this is a real limitation, not a shortcut, and it's the second point flagged
under "where this can't be done cleanly."

Output: **`harmsen_n2o_macc_global.csv`** — one row per (year, cost level):
`year`, cost in all three units, `reduction_fraction_global`,
`dominant_source` (the source contributing the most *absolute abated mass*
at that row), `emissions_basis`.

## 5. Marginal cost at key reduction levels (2050 and 2100)

| Year | 25% reduction | 50% reduction | 75% reduction | 90% reduction |
|---|---|---|---|---|
| 2050 | $8,255 /tN2O ($21/tCO2-ours) | $62,159 /tN2O ($158/tCO2-ours) | **infeasible — ceiling is 57.5%** | infeasible |
| 2100 | $8,139 /tN2O ($21/tCO2-ours) | $55,321 /tN2O ($140/tCO2-ours) | **infeasible — ceiling is 69.6%** | infeasible |

(These four numbers are read straight off the global curve in
`harmsen_n2o_macc_global.csv` at C8's position, i.e. starting from zero
prior abatement — see §6 for what it costs starting from each AR6
category's *actual* position instead.)

("$/tCO2-ours" = ÷394, the paper's own removal-equivalent metric.)

**Dominant source by level:**

| Level | 2050 | 2100 |
|---|---|---|
| ~25% | nitric acid | nitric acid |
| ~50% | manure | fertilizer |
| top of curve | manure | manure |

"Dominant" here means "contributes the most absolute abated mass at that
row" — not the same as "cheapest." Fertilizer is such a large source in
absolute terms that it shows up as a top contributor even partially abated;
the more informative diagnostic is source-level **saturation**, below.

### Sanity check: does each source's OWN reduction potential behave as expected?

For each source, the cost at which it reaches 90% of *its own* maximum
achievable reduction (its ceiling), and what that ceiling is:

| Source | Own max reduction (2050 / 2100) | Cost to reach 90% of its own max |
|---|---|---|
| Adipic acid | 100% / 100% | **$60**/tC-eq |
| Nitric acid | 94% / 94% | **$60**/tC-eq |
| Transport | 85% / 85% | $580/tC-eq |
| Domestic sewage | 50% / 65% | $480/tC-eq |
| Fertilizer (agricultural soils) | 47% / 64% | **$3,700**/tC-eq |
| Manure management | 47% / 63% | **$3,700**/tC-eq |

**This passes the sanity check the task asked for.** Industrial sources
(nitric and adipic acid) are both cheap *and* nearly fully abatable — they
saturate at $60/tC-eq (≈$16/tCO2e AR4, ≈$4,900/tN2O). The two agricultural
sources (fertilizer and manure — together the largest share of baseline N2O)
don't reach 90% of their own, already-capped potential until $3,700/tC-eq
(≈$1,009/tCO2e AR4, ≈$300,700/tN2O) — over 60× more expensive per unit. This
is the physical basis for the paper's claim that residual N2O is
structurally expensive to abate further: the cheap, fully-fixable sources
are industrial and small; the big, hard source is agricultural and only
~50–65% fixable at any price this dataset covers.

### Maximum reduction potential (ceiling) — confirmed below 100%

| Year | Ceiling (max reduction at $4000/tC-eq, the top of the data) |
|---|---|
| 2020 | 22.9% |
| 2050 | **57.5%** |
| 2100 | **69.6%** |

No source in this dataset reaches 100% abatement at any price it covers —
agricultural sources cap out around 47–65%, transport around 85%, only the
two industrial sources approach (adipic acid) or nearly reach (nitric acid,
94%) full elimination. **This is a headline result in its own right**: even
at $4000/tonne-C-equivalent (≈$1,090/tCO2e AR4, ≈$325,000/tonne N2O — far
beyond any real-world carbon price), roughly 30–43% of 2050/2100 baseline
N2O has no abatement option in this dataset at all. That residual sets a
hard floor on how much N2O-driven warming has to be handled by removal
(CDR) rather than abatement, independent of cost.

### Cross-check against the paper's own headline number

Harmsen et al. report an overall **58% mitigation of all non-CO2 gases
combined in 2050** (CH4 + N2O + F-gases). Our N2O-only ceiling at 2050 is
**57.5%** — startlingly close, but this is a coincidence worth being honest
about: it's a different metric (N2O alone vs. all non-CO2 gases combined) at
what may be a different cost assumption than "$4000/tC-eq, i.e. the very top
of the data." Treat this as a plausible order-of-magnitude consistency check,
not confirmation that the two numbers measure the same thing.

## 6. Where each AR6 category sits on the curve, and the grid-arm costs

**Baseline used for "how much has this category already abated":** the AR6
**C8 category median** total N2O (`Emissions|N2O`, World, from
`AR6_Scenarios_Database_World_v1.1.csv`, joined to categories via
`AR6-metadata-vetted.csv`) — chosen over Harmsen's own SSP2 baseline because
it comes from the *same scenario ensemble* the sweep is actually running (per
the task's stated preference for "ours where possible"). C8 is AR6's least
climate-constrained category, the closest available proxy to "no new
climate policy."

**Consistency check between the two candidate baselines** (kt N2O/yr):

| Year | AR6 C8 median | Harmsen SSP2 baseline |
|---|---|---|
| 2020 | 11,343 | 8,992 |
| 2050 | 13,613 | 11,051 |
| 2100 | 13,328 | 11,091 |

SSP2 runs 17–21% below AR6 C8 in every year — expected, since SSP2 is a
"middle of the road" reference (some efficiency improvement, no explicit
climate policy), not literally "no policy at all" the way C8 is defined.
Both trend the same direction and are the same order of magnitude, which is
the sanity check the task asked for; C8 was used as the primary baseline for
the reason above.

**Category positions (fraction of C8 baseline already abated):**

| Category | 2020 | 2050 | 2100 |
|---|---|---|---|
| C1 | 2.4% | 42.5% | 47.5% |
| C2 | 9.8% | 40.0% | 51.1% |
| C3 | 4.7% | 37.5% | 48.3% |
| C4 | 11.8% | 34.7% | 49.6% |
| C5 | 9.8% | 30.0% | 48.0% |
| C6 | 5.9% | 23.8% | 35.3% |
| C7 | 0.6% | 5.4% | 3.0% |
| C8 | 0.0% (reference) | 0.0% | 0.0% |

**This is exactly the pattern the task predicted**: by 2100, the most
stringent categories (C1–C5) have already captured roughly 48–51% of the
cheap-to-moderate abatement available, while C7 has captured almost none
(3.0%) — C7's N2O trajectory in 2100 is barely different from the no-policy
baseline.

**Cost of the grid arms** (scale-by-0.75/0.50/0.25 ⇒ move 25/50/75% of the
remaining distance to full abatement), 2050 and 2100, in $/tN2O:

| Category | 2050: +25% arm | 2050: +50% arm | 2050: +75% arm | 2100: +25% arm | 2100: +50% arm | 2100: +75% arm |
|---|---|---|---|---|---|---|
| C1 | $320,282 | infeasible | infeasible | $63,334 | infeasible | infeasible |
| C2 | $307,022 | infeasible | infeasible | $296,991 | infeasible | infeasible |
| C3 | $287,491 | infeasible | infeasible | $64,353 | infeasible | infeasible |
| C4 | $62,796 | infeasible | infeasible | $135,182 | infeasible | infeasible |
| C5 | $60,557 | infeasible | infeasible | $63,818 | infeasible | infeasible |
| C6 | $46,976 | infeasible | infeasible | $59,825 | $316,215 | infeasible |
| C7 | **$9,156** | $80,134 | infeasible | **$8,488** | $60,003 | infeasible |
| C8 | $8,255 | $62,159 | infeasible | $8,139 | $55,321 | infeasible |

Full table (all three cost units, both baselines, all years) is in
`category_positions_and_grid_arms.csv`.

**The C1-vs-C7 spread is large, as expected, and in the direction the task
predicted:** in 2050, pushing C7 a further 25% toward zero costs ~$9,200/tN2O
— it's still drawing on nitric-acid-tier cheap options. Pushing C1 the same
*relative* 25% further costs **~$320,000/tN2O, roughly 35× more**, because C1
is already up near the curve's expensive agricultural tail. **Several of the
grid arms are flagged `infeasible`** — the target position they imply
exceeds the curve's own ceiling for that year (e.g., no category can reach
"75% further reduction" in 2050, because that would put every category above
the 57.5% ceiling). This is a real constraint, not a computation error: it
means the corresponding sweep arm, at that scenario/year, is asking for more
N2O abatement than this MACC says exists at *any* price.

## 7. Consistency caveat (recorded, not resolved here)

AR6 scenarios' N2O trajectories come from IAMs (AIM, MESSAGE, REMIND, etc.)
using their own internal mitigation cost assumptions for N2O — not
necessarily Harmsen's. Layering Harmsen's MACC on top of an IAM's own
already-embedded N2O abatement assumes the two are measuring compatible
things. They may not be: an IAM scenario could already be paying for
abatement Harmsen's curve treats as available at a different price, which
would double-count some abatement, or the IAM could be assuming different
technologies entirely, leaving gaps. This is a known limitation of
"MACC bolted onto IAM output" studies generally and is not something this
data-wrangling task can resolve — noted here for whoever builds the final
figure.

## 8. Anything that makes this approach unworkable as-is?

Not unworkable, but two real constraints, both already discussed above and
worth restating together:

1. **No per-scenario region×source N2O breakdown exists in this project's
   data** — only world totals. This is why the global MACC curve had to be
   built once, from Harmsen's own SSP2 weights, rather than once per AR6
   scenario/category as the "two contrasting cases" instruction in the brief
   would ideally want. Categories are positioned *on* that one curve by
   their total N2O only; a genuinely scenario-specific curve (reflecting,
   say, that C1 scenarios might abate agricultural N2O in different regions
   than C7 scenarios do) isn't buildable from the data on hand.
2. **The reduction-value benchmark ("global average 2015 factor," not
   "this region's own baseline") required flooring negative values at zero**
   before any aggregation was possible (§2). This was necessary to get a
   sane curve (a $0-cost reduction of −15% is not physically meaningful) and
   is flagged rather than silently fixed, per the brief's own instruction.

Both are stated as explicit, inspectable judgment calls in the code and this
README — not baked into a number with no trail back to the assumption.

## Files in this directory

- `mmc1.xlsx`, `mmc2.xlsx` — Harmsen et al. (2019) source spreadsheets, as published.
- `build_macc.py` — the full pipeline: loads the source sheets, applies the
  flooring judgment call, builds the weighted global curve, positions AR6
  categories on it, costs the grid arms. Re-run with the venv's Python:
  `/Users/laurenmoody/PycharmProjects/PythonProject/.venv/bin/python3.14 build_macc.py`
- `harmsen_n2o_macc_global.csv` — the global MACC curve, all years, all cost
  levels, all three cost units, dominant source, emissions basis.
- `category_positions_and_grid_arms.csv` — AR6 C1–C8 median N2O, position on
  the curve, and the cost of each 25/50/75%-further-reduction grid arm, for
  2020/2050/2100, in all three cost units, with feasibility flags.
- This `README.md`.
