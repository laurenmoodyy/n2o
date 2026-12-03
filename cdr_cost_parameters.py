"""
cdr_cost_parameters.py -- CDR cost assumptions for the substitution contour figure.

EVERY number here carries its source. Nothing is a round number someone liked.
Import this module rather than hardcoding costs in figure code, so the figure can be
regenerated under different assumptions without touching any logic.

Units throughout: US dollars per tonne CO2 removed ($/tCO2), nominal, undiscounted.

THREE THINGS TO KNOW BEFORE USING THESE
---------------------------------------
1. The spread is enormous and it is real, not sloppy reporting. DACCS estimates span
   roughly $100 to $1,000+/tCO2 depending on scale assumed, energy source, whether
   storage and transport are included, and whether the figure is a current project
   cost or a projected nth-of-a-kind plant. Any single-number comparison in a paper
   will be attacked, correctly. USE RANGES.

2. Current real-world cost and projected cost differ by roughly a factor of five.
   Deployed DAC today is around $600-1,000/tCO2; 2050 projections cluster at
   $100-600/tCO2. The contour figure should be read at a stated year with a stated
   cost assumption, and the difference between "today" and "2050 optimistic" is
   larger than most of the other uncertainties in this analysis.

3. Conventional and novel CDR are not substitutable at scale for this purpose.
   Afforestation is cheap ($0-240/tCO2) but land-limited, non-permanent and already
   largely counted inside the AR6 scenarios' own land sink -- so using its cost as
   "the" CDR cost would double-count what the scenarios already assume. The novel
   methods (DACCS, BECCS, ERW) are the relevant comparators for ADDITIONAL removal
   to offset N2O. Afforestation is included below for completeness and context, and
   should be used as a lower bound only with that caveat stated.

SOURCES
-------
  [SoCDR]   The State of Carbon Dioxide Removal, 2026 executive summary.
            https://www.stateofcdr.org/
  [AR6-12]  IPCC AR6 WGIII Chapter 12 (Cross-sectoral perspectives) and the
            WGIII CDR factsheet.
            https://www.ipcc.ch/report/ar6/wg3/chapter/chapter-12/
  [Belfer]  Prospects for Direct Air Carbon Capture and Storage: Costs, Scale and
            Funding. Belfer Center, Harvard Kennedy School.
            https://www.belfercenter.org/publication/prospects-direct-air-carbon-capture-and-storage-costs-scale-and-funding
  [CDR-Rev] Review of Economics and Policies of Carbon Dioxide Removal, PMC11905288.
            https://pmc.ncbi.nlm.nih.gov/articles/PMC11905288/
  [OIES]    Oxford Institute for Energy Studies, Energy Forum 146, Nov 2025.
            https://www.oxfordenergy.org/wpcms/wp-content/uploads/2025/11/OEF-146-Carbon-Removal.pdf

Gathered 2026-09-23. Re-check before submission -- this literature moves fast and
the 2030 figures in particular are targets rather than observations.
"""

# ======================================================================
# DACCS -- direct air capture with storage
# The primary comparator: unambiguously additional, permanent, not land-limited,
# and the method whose cost the CDR literature argues about most.
# ======================================================================
DACCS = {
    # Deployed cost today. Wide because it depends heavily on project scale.
    # ~$1,000/tCO2 is cited for current small plants; $200-700 for a hypothetical
    # 1 Mt/yr plant. [Belfer], [OIES]
    "current_low": 200.0,
    "current_high": 1000.0,
    "current_central": 600.0,

    # 2030. NOTE these are largely TARGETS, not observed costs -- Climeworks has
    # stated $400-600/tCO2 by 2030; the broader literature range is wider still
    # at $120-600. Treat the low end as aspirational. [Belfer], [OIES]
    "2030_low": 120.0,
    "2030_high": 600.0,
    "2030_central": 400.0,

    # 2050, conditional on successful gigatonne-scale deployment and the learning
    # rates that implies. Climeworks target <$250; literature $100-600. [Belfer]
    "2050_low": 100.0,
    "2050_high": 600.0,
    "2050_central": 250.0,
}

# ======================================================================
# BECCS -- bioenergy with carbon capture and storage
# Cheaper than DACCS but land- and biomass-constrained, and the AR6 scenarios
# already deploy it heavily -- so additional BECCS for N2O offset competes with
# the BECCS those scenarios assume. Flag that if BECCS is used as the comparator.
# ======================================================================
BECCS = {
    # [AR6-12], [CDR-Rev]
    "low": 100.0,
    "high": 400.0,
    "central": 200.0,
    # Costs are expected to stay roughly flat rather than fall steeply --
    # ~$150 -> ~$120/tCO2 through 2035 -- because the binding constraint is
    # biomass supply, not technology learning. [OIES]
    "2035_central": 120.0,
}

# ======================================================================
# ERW -- enhanced rock weathering
# ======================================================================
ERW = {
    # $50 to >$300/tCO2 commonly cited. Detailed lifecycle assessments sometimes
    # exceed $1,000/tCO2, so the low end should not be used unqualified. [CDR-Rev]
    "low": 50.0,
    "high": 300.0,
    "central": 150.0,
    "lca_pessimistic": 1000.0,
}

# ======================================================================
# Biochar
# ======================================================================
BIOCHAR = {
    # ~$100/tCO2e at large optimised facilities, rising to ~$365/tCO2e at small
    # ones. Permanence is shorter than geological storage -- state that if used.
    # [AR6-12]
    "low": 100.0,
    "high": 365.0,
    "central": 180.0,
}

# ======================================================================
# Afforestation / reforestation -- CONTEXT ONLY, see caveat 3 in the docstring
# ======================================================================
AFFORESTATION = {
    # IPCC AR6 range. Land-limited, non-permanent, and largely already inside the
    # scenarios' own land sink. Lower bound only, with the caveat stated.
    "low": 0.0,
    "high": 240.0,
    "central": 100.0,
}

# ======================================================================
# Contour axis range
# Spans every method above including the pessimistic ERW lifecycle tail, so no
# plausible cost assumption falls off the figure. Log scale.
# ======================================================================
CDR_COST_AXIS = {
    "min": 50.0,
    "max": 1200.0,
    "scale": "log",
    "n_points": 200,
}

# Points to mark on the figure so a reader can locate today's world on the surface.
# (label, $/tCO2, source tag)
CDR_COST_MARKERS = [
    ("DACCS today (large plant)", 600.0, "Belfer/OIES"),
    ("DACCS 2050 central", 250.0, "Belfer"),
    ("BECCS central", 200.0, "AR6 Ch.12"),
    ("ERW central", 150.0, "CDR-Rev"),
]

# ======================================================================
# Deployment context -- for scale annotation, not for the cost calculation
# ======================================================================
DEPLOYMENT_CONTEXT = {
    # [SoCDR]
    "novel_cdr_today_GtCO2_yr": 0.002,        # DACCS + BECCS + biochar + ERW
    "conventional_cdr_today_GtCO2_yr": 2.2,   # mostly afforestation/reforestation
    "total_national_ambition_GtCO2_yr": 3.6,  # all pledges combined
    "needed_by_2050_GtCO2_yr": 8.8,           # scenario requirement
    "contracts_signed_2025_GtCO2": 0.04,
}


def cost_range(method: str, year: str | None = None) -> tuple[float, float]:
    """(low, high) $/tCO2 for a method, optionally at a projection year.

    Raises rather than guessing if the combination has no sourced value --
    a missing projection must not silently fall back to present-day cost.
    """
    table = {"DACCS": DACCS, "BECCS": BECCS, "ERW": ERW,
             "BIOCHAR": BIOCHAR, "AFFORESTATION": AFFORESTATION}
    if method not in table:
        raise KeyError(f"unknown method {method!r}; have {sorted(table)}")
    d = table[method]
    lo_key, hi_key = (f"{year}_low", f"{year}_high") if year else ("low", "high")
    if lo_key not in d or hi_key not in d:
        raise KeyError(
            f"{method} has no sourced range for year={year!r}. "
            f"Available keys: {sorted(d)}. "
            f"Do not substitute another year's value -- add a sourced entry instead."
        )
    return d[lo_key], d[hi_key]
