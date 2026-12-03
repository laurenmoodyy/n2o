"""
demo_macc_cdr_costs.py -- CDR cost ranges and the forcing-matched exchange
rate R used by demo_macc_figure.py (the PROVISIONAL N2O MACC vs CDR figure).

Source for every cost: State of Carbon Dioxide Removal, Edition 3 (June 2026),
Chapter 10. Page numbers are the report's own; values were read out of the
report by the project lead and are transcribed here unchanged. Costs are as
quoted by the report (US$/tCO2, no deflation applied -- the underlying studies
use different currency years, which the report does not harmonise either).

Why a separate module: the CDR numbers and R are inputs a reader will want
to audit or swap; keeping them out of the plotting code means the figure
script never contains a cost number of its own.
"""

SOCDR_CITATION = "State of Carbon Dioxide Removal, 3rd ed. (June 2026), Ch. 10"

# Report-wide framing quoted in the figure caption (p. 233).
SOCDR_FRAMING_QUOTE = ("Cost estimates across all methods span a similarly wide range, "
                       "from <US$10/tCO2 to upper limits exceeding US$1,000/tCO2.")
SOCDR_FRAMING_PAGE = 233

# ----------------------------------------------------------------------
# R, the forcing-matched exchange rate [tCO2 removed per tN2O abated]
# ----------------------------------------------------------------------
# Established project numbers -- DO NOT recompute here. Provenance:
#   figures_rcross/rcross_numbers.txt (written by rcross_R_vs_gwp100.py):
#     "=== 2026 anchor          C1-C5 pooled ... R(2100)= 339.4"
#     "=== net-zero-CO2 anchor  C1-C5 pooled ... R(2100)= 416.1"
# Rounded to 339 / 416 as specified in the figure brief (2026-11-19).
# R is path-dependent: it depends on the anchor AND the evaluation year
# (~156 at the 2280-2299 plateau). It is NOT GWP100 (AR6 273, AR4 298):
# GWP100 is a pulse metric, R is a sustained-flow rate.
R_2026_ANCHOR_2100 = 339.0
R_NZCO2_ANCHOR_2100 = 416.0
R_DESCRIPTIONS = {
    R_2026_ANCHOR_2100: "2026 anchor, evaluated 2100",
    R_NZCO2_ANCHOR_2100: "net-zero-CO₂ anchor, evaluated 2100",
}


def describe_R(R):
    """Anchor/year text for a given R. An R that is not one of the two
    established values is labelled as user-supplied, so a figure made with
    --R 250 can never be mistaken for a project result."""
    return R_DESCRIPTIONS.get(float(R), "user-supplied value via --R; not an established project number")


# ----------------------------------------------------------------------
# CDR cost entries (US$/tCO2)
# ----------------------------------------------------------------------
# draw: "primary" = drawn as a band by default; "faint" = optional fifth
# band, drawn lighter with a footnote; None = recorded but not drawn
# (open-ended or unquantified bounds that cannot be drawn as a band).
CDR_COSTS = [
    dict(key="daccs_current", label="DACCS (current)", low=400, high=2500, page=242, draw="primary",
         note="van der Spek et al. 2025, levelised cost of gross removal"),
    dict(key="daccs_scale", label="DACCS (at scale, future)", low=100, high=600, page=242, draw="primary",
         note="same review, once deployment reaches Gt scale"),
    dict(key="beccs_ipcc", label="BECCS (IPCC)", low=15, high=400, page=239, draw="primary",
         note="IPCC range"),
    dict(key="beccs_oh", label="BECCS (Oh et al. 2025)", low=13, high=288, page=239, draw=None,
         note="review; biomass combustion at upper end"),
    dict(key="beccs_iea", label="BECCS (IEA, current)", low=75, high=300, page=239, draw=None,
         note="IEA long-term 40-125"),
    dict(key="biochar", label="Biochar", low=70, high=360, page=240, draw="primary",
         note="recent comprehensive cost analysis, future costs"),
    dict(key="ew", label="Enhanced weathering", low=50, high=None, page=245, draw=None,
         note="50 - >300; detailed LCA estimates exceed 1,000"),
    dict(key="afforestation", label="Afforestation / reforestation", low=5, high=53, page=237, draw="faint",
         note="5-53 at scale; 0-240 wider range. Small evidence base focused on implementation "
              "and opportunity costs; MRV and transaction costs would raise it (p. 237)"),
    dict(key="mineral", label="Mineral products", low=None, high=None, page=245, draw=None,
         note="10s - >500; reactive industrial wastes to natural feedstocks"),
    dict(key="burial", label="Biomass burial", low=10, high=200, page=240, draw=None,
         note="excludes MRV"),
]
for _e in CDR_COSTS:
    _e["citation"] = f"{SOCDR_CITATION}, p. {_e['page']}"


def drawn_bands(include_afforestation=True):
    """The entries the figure draws, in a fixed order (colour follows the
    entity, so the order never changes with R)."""
    keep = {"primary"} | ({"faint"} if include_afforestation else set())
    return [e for e in CDR_COSTS if e["draw"] in keep]


def to_usd_per_tN2O(usd_per_tCO2, R):
    """Cost of removing enough CO2 to offset one tonne of N2O:
    R [tCO2/tN2O] x P_CDR [$/tCO2]."""
    return float(R) * float(usd_per_tCO2)


# Sanity table from the brief (R = 339). check_brief_arithmetic() stops the
# run if our conversion ever disagrees with it.
_BRIEF_EXPECTED_R339 = {
    "daccs_current": (135_600, 847_500),
    "daccs_scale": (33_900, 203_400),
    "beccs_ipcc": (5_085, 135_600),
    "biochar": (23_730, 122_040),
}


def check_brief_arithmetic():
    by_key = {e["key"]: e for e in CDR_COSTS}
    for key, (lo, hi) in _BRIEF_EXPECTED_R339.items():
        got = (to_usd_per_tN2O(by_key[key]["low"], 339), to_usd_per_tN2O(by_key[key]["high"], 339))
        if abs(got[0] - lo) > 0.5 or abs(got[1] - hi) > 0.5:
            raise AssertionError(f"demo_macc_cdr_costs.py: {key} at R=339 gives {got}, brief expects {(lo, hi)}")


if __name__ == "__main__":
    check_brief_arithmetic()
    for R in (R_2026_ANCHOR_2100, R_NZCO2_ANCHOR_2100):
        print(f"R = {R:g} tCO2/tN2O ({describe_R(R)})")
        for e in drawn_bands():
            print(f"  {e['label']:<32} {e['low']:>5}-{e['high']:<5} $/tCO2 -> "
                  f"{to_usd_per_tN2O(e['low'], R):>9,.0f} - {to_usd_per_tN2O(e['high'], R):>9,.0f} $/tN2O")
