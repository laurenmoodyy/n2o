"""
figure_style.py -- one shared visual language for every figure in this
project (n2o_figures.py, figures_from_raw.py, the ch4n2o_* figures, ...).
Import it, don't copy colours around.

Why a module instead of a dict pasted into each script: right now
n2o_figures.py defines its own neon POLICY_COLOR, figures_from_raw.py has
a separate gas_palette, and nothing guarantees "Zero N2O" is the same
blue in two figures side by side. Centralising it fixes that and means a
colour change happens in one place.

What's in here
--------------
POLICY_COLOR / POLICY_LABELS / POLICY_LS / POLICY_LW / POLICY_ORDER
    One fixed hue per N2O policy arm. The palette is the Okabe-Ito
    colour-blind-safe set, and the arms are ordered blue -> red by how
    much N2O each one implies (Zero N2O = blue ... Increasing = red), so
    the colours themselves carry the ordering. The AR6 reference arm is
    deliberately a thin BLACK DASHED line, not a 6th bright colour -- it
    is the baseline every other arm is measured against, so it should
    recede, not compete.

AR6_CATEGORY_COLOR  (C1..C8)
    The official IPCC AR6 WGIII scenario-category palette, copied verbatim
    from the IAM-consortium `pyam` library's PYAM_COLORS table
    ("AR6-C1".."AR6-C8"). That is the same ramp used in the AR6 WGIII
    report figures and the IIASA AR6 Scenario Explorer. Cool light blue =
    most stringent (C1); warm red-brown = highest warming (C8). C2 is a
    green outlier on purpose in the source palette (it's the "overshoot
    then return to 1.5C" special case, not a point on the 1.5->4C ramp).
    Use the raw value as an envelope FILL; use category_ink() when you
    need a line or text colour (the pale ones are unreadable as ink).

GAS_COLOR / GAS_LABEL
    The project's existing "regular / un-diverged" gas colours
    (== figures_from_raw.gas_palette["regular"]), re-exported so there is
    a single definition.

Helpers: apply_rcparams(), category_ink(), policy_style(),
mark_policy_start(), policy_legend(), darken().
"""
import colorsys

import matplotlib as mpl
from matplotlib.lines import Line2D

# Half-year FaIR convention for the policy divergence year (see CLAUDE.md).
POLICY_START = 2026.5


# ------------------------------------------------------------------
# N2O policy arms
# ------------------------------------------------------------------
# Okabe-Ito palette (https://jfly.uni-koeln.de/color/). Distinguishable
# in the common forms of colour-blindness and in greyscale, and it prints
# cleanly -- unlike the previous neon set, which vibrated on screen and
# had green/yellow arms that many readers cannot tell apart.
POLICY_COLOR = {
    "ar6":                  "#000000",  # reference -- drawn thin + dashed
    "zero_N2O":             "#0072B2",  # blue           (least N2O)
    "ambitious_mitigation": "#009E73",  # bluish-green
    "2026_frozen":          "#CC79A7",  # reddish-purple  (mid-high N2O)
    "increasing":           "#D55E00",  # vermillion      (most N2O)
}
# Note: 2026_frozen is reddish-purple rather than Okabe-Ito's orange
# (#E69F00) on purpose -- orange sits too close to the vermillion of the
# "increasing" arm, and the two overlap in the emissions panel.

POLICY_LABELS = {
    "ar6":                  "AR6 (reference)",
    "zero_N2O":             "Zero N$_2$O",
    "ambitious_mitigation": "Ambitious mitigation",
    "2026_frozen":          "2026 frozen",
    "increasing":           "Increasing",
}

# Per-arm line style / width. Everything is a solid 1.8pt line; the
# reference arm is dashed but the SAME weight as the others -- it should
# read as "the baseline" through the dash pattern, not by being fainter.
POLICY_LS = {"ar6": (0, (6, 3))}
POLICY_LW = {}

# Draw / legend order: reference first, then blue -> red.
POLICY_ORDER = ["ar6", "zero_N2O", "ambitious_mitigation", "2026_frozen", "increasing"]


# ------------------------------------------------------------------
# IPCC AR6 WGIII scenario categories (official palette)
# ------------------------------------------------------------------
AR6_CATEGORY_COLOR = {
    "C1": "#97CEE4",  # limit warming to 1.5C (>50%), no/limited overshoot
    "C2": "#778663",  # return to 1.5C (>50%) after high overshoot
    "C3": "#6F7899",  # limit warming to 2C (>67%)
    "C4": "#A7C682",  # limit warming to 2C (>50%)
    "C5": "#8CA7D0",  # limit warming to 2.5C (>50%)
    "C6": "#FAC182",  # limit warming to 3C (>50%)
    "C7": "#F18872",  # limit warming to 4C (>50%)
    "C8": "#BD7161",  # exceed 4C (>=50%)
}


# ------------------------------------------------------------------
# Reference / un-diverged gas colours (== figures_from_raw "regular")
# ------------------------------------------------------------------
GAS_COLOR = {"CO2": "#08519c", "CH4": "#3182bd", "N2O": "#6baed6", "Sulfur": "#9ecae1"}
GAS_LABEL = {"CO2": "CO$_2$", "CH4": "CH$_4$", "N2O": "N$_2$O", "Sulfur": "SO$_2$"}


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
def darken(hex_color, keep=0.65):
    """Blend a hex colour toward black. keep=1.0 returns it unchanged,
    keep=0.0 returns black. Used to turn the pale category fill colours
    (C1's #97CEE4, etc.) into something dark enough to read as a line or
    as label text on white."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, int(round(c * keep)))) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def category_ink(cat):
    """A legible line/text colour for an AR6 category -- the category's
    fill colour darkened enough to read on a white background."""
    return darken(AR6_CATEGORY_COLOR[cat], keep=0.62)


def category_wash(cat, lightness=0.93):
    """A very pale tint of a category's colour, for background shading
    (e.g. the pre-policy span in Figure 2) -- keeps the hue so the band
    reads as "this is the C1 / C3 / C6 panel" without competing with the
    data lines."""
    return _set_lightness(AR6_CATEGORY_COLOR[cat], lightness)


def _set_lightness(hex_color, lightness):
    """Return hex_color with its HLS lightness replaced by `lightness`
    (0..1), hue and saturation kept. Used to build an even light->dark
    ramp from one base colour regardless of how light/dark that base
    already is."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, _, sat = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hue, lightness, sat)
    return "#{:02x}{:02x}{:02x}".format(
        *(max(0, min(255, int(round(c * 255)))) for c in (r, g, b)))


def _set_sat_light(hex_color, sat, lightness):
    """Return hex_color with HLS saturation and lightness both replaced,
    hue kept."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, _, _ = colorsys.rgb_to_hls(r, g, b)
    r, g, b = colorsys.hls_to_rgb(hue, lightness, sat)
    return "#{:02x}{:02x}{:02x}".format(
        *(max(0, min(255, int(round(c * 255)))) for c in (r, g, b)))


# Punchy, high-saturation take on the category hues -- for figures where
# the category IS the series and the muted category_ink() reads as dull
# (e.g. n2o_figures' by-gas Figure 1). Per-category (sat, lightness); C3's
# lightness is pulled down so its blue separates from C1's cyan.
_CATEGORY_BRIGHT_SL = {
    "C1": (0.85, 0.52), "C2": (0.80, 0.45), "C3": (0.88, 0.42),
    "C4": (0.75, 0.50), "C5": (0.80, 0.55), "C6": (0.92, 0.52),
    "C7": (0.85, 0.52), "C8": (0.80, 0.45),
}


def category_bright(cat):
    """Vivid version of an AR6 category colour (hue kept, saturation and
    lightness cranked). Use where category_ink() looks washed out."""
    sat, light = _CATEGORY_BRIGHT_SL.get(cat, (0.82, 0.48))
    return _set_sat_light(AR6_CATEGORY_COLOR[cat], sat, light)


# Fixed lightness per gas: CO2 darkest, N2O lightest. Same ordering as the
# old blue gas family, but anchored to absolute lightness so the three
# lines are equally separated in every category (C3's slate base is
# otherwise too dark to spread by scaling alone).
_GAS_LIGHTNESS = {"CO2": 0.30, "CH4": 0.48, "N2O": 0.66}


def gas_shades(cat, gases=("CO2", "CH4", "N2O")):
    """One category's colour rendered as a light->dark ramp, one shade per
    gas. Lets each Figure-1 category panel be monochrome in its own IPCC
    colour (C1 blue, C3 slate, C6 amber) instead of all three panels
    sharing one blue family. CO2 is the darkest shade, N2O the lightest."""
    base = AR6_CATEGORY_COLOR[cat]
    return {g: _set_lightness(base, _GAS_LIGHTNESS[g]) for g in gases}


_GREY_BASE = "#808080"          # any grey works: hue is irrelevant at s=0


def gas_shades_n2o_highlight(cat, gases=("CO2", "CH4", "N2O")):
    """Like gas_shades(), but only N2O keeps the category colour. CO2 and
    CH4 are rendered in GREYSCALE, at the SAME lightness values gas_shades()
    uses for them (_GAS_LIGHTNESS) -- so CO2 is still the darker of the two
    and CH4 the lighter, same separation as before, just desaturated. Use
    where N2O should visually pop out of a panel while CO2/CH4 stay legible
    as "the other two, one darker one lighter"."""
    base = AR6_CATEGORY_COLOR[cat]
    out = {}
    for g in gases:
        light = _GAS_LIGHTNESS[g]
        out[g] = _set_lightness(base, light) if g == "N2O" else _set_lightness(_GREY_BASE, light)
    return out


def policy_style(policy):
    """(color, linestyle, linewidth) for one N2O policy arm -- unpack
    straight into ax.plot(..., color=c, ls=ls, lw=lw)."""
    return (POLICY_COLOR[policy],
            POLICY_LS.get(policy, "-"),
            POLICY_LW.get(policy, 1.8))


def mark_policy_start(ax, hist_start, policy_year=POLICY_START, color="0.92"):
    """Shade the pre-policy period (all arms are identical there) and mark
    the divergence year with a dashed vertical line. `color` defaults to
    light grey; pass category_wash(cat) to tint it in the panel's category
    colour instead."""
    ax.axvspan(hist_start, policy_year, color=color, zorder=0, lw=0)
    ax.axvline(policy_year, color="0.35", ls="--", lw=0.7, zorder=1)


def policy_legend(fig, policies=None, labels=None, **kw):
    """One figure-level legend for the policy arms, so a multi-panel
    figure has a single legend instead of one per axolotl. Extra kwargs
    pass through to fig.legend (e.g. bbox_to_anchor)."""
    policies = policies or POLICY_ORDER
    labels = labels or POLICY_LABELS
    handles = []
    for p in policies:
        c, ls, lw = policy_style(p)
        handles.append(Line2D([0], [0], color=c, linestyle=ls, lw=lw, label=labels[p]))
    opts = dict(loc="lower center", ncol=len(policies), frameon=False,
                bbox_to_anchor=(0.5, 0.0))
    opts.update(kw)
    return fig.legend(handles=handles, **opts)


def apply_rcparams():
    """Project-wide matplotlib defaults: white ground, no top/right
    spines, a faint horizontal grid, consistent font sizes, and
    dpi/bbox for saving. Call once near the top of a figure script,
    after matplotlib.use('Agg')."""
    mpl.rcParams.update({
        "figure.facecolor":     "white",
        "axes.facecolor":       "white",
        "axes.edgecolor":       "#333333",
        "axes.linewidth":       0.8,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.grid":            True,
        "axes.grid.axis":       "y",
        "grid.color":           "#000000",
        "grid.alpha":           0.08,
        "grid.linewidth":       0.6,
        "axes.titlesize":       11,
        "axes.titleweight":     "bold",
        "axes.labelsize":       10,
        "xtick.labelsize":      9,
        "ytick.labelsize":      9,
        "legend.fontsize":      9,
        "legend.frameon":       False,
        "font.size":            10,
        "figure.dpi":           110,
        "savefig.dpi":          200,
        "savefig.bbox":         "tight",
    })
