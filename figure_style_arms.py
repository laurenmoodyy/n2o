"""
figure_style_arms.py -- EXTENDS figure_style.py with styling for the 23-arm
N2O sweep. Imports figure_style.py rather than duplicating it; every
existing convention there (AR6_CATEGORY_COLOR, gas_shades, category_ink,
GAS_LABEL, POLICY_START, mark_policy_start, apply_rcparams, ...) is used
as-is, unchanged, from here.

What's added, and why
----------------------
The old 5-arm POLICY_COLOR set (figure_style.py) doesn't cover the 23-arm
sweep's grid_*/pct*/zeroN2O_* names. Two NEW families are added here,
following the exact convention n2o_percentile_figure.py already
established for the percentile arms (a sequential colormap, sampled
0.08->0.92, because the arms are an ordered sequence, not categories) --
not invented fresh:

  GRID_COLOR   grid_2026_{minus50,minus25,25,50,75}, grid_nzco2_{25,50,75},
               grid_nzghg_{25,50,75}, zeroN2O_nzco2, zeroN2O_nzghg.
               Sequential ramp in `cividis` (PCT_COLOR already uses
               `viridis`, so grid and percentile arms are never the same
               hue family), sampled by actual abatement VALUE via
               Normalize(-50, 100) -- not by rank -- so grid_2026_minus25/
               minus50 sit visibly on the continuation of the SAME ramp
               past ar6 (0%), not a second, disconnected ramp.
  zeroN2O_2026 keeps figure_style.py's existing "zero_N2O" style verbatim
               (black, dashed, lw=1.6) -- same arm, renamed in the new
               sweep, not a new colour.
  ANCHOR_LINESTYLE  anchor is encoded by linestyle, never colour, so
               grid_2026_50 / grid_nzco2_50 / grid_nzghg_50 read as "the
               same abatement level, different anchor": solid (2026,
               matches ar6/zeroN2O_2026's own solid/dashed weight),
               dashed (nzco2), dash-dot (nzghg).

PCT_COLOR / PCT / REF_STYLE are re-exported from n2o_percentile_figure.py
unchanged (import, not copy) so a script using this module gets the exact
same percentile-arm styling already proven in that figure.
"""
import matplotlib.pyplot as pl
import numpy as np

import figure_style as fs   # the existing, unmodified shared style module

# NOT imported from n2o_percentile_figure.py: that script chdirs to a
# hardcoded Mac path at module level (the exact landmine class this
# project's general requirements now forbid in new code), and importing
# it here would make every script that imports figure_style_arms.py
# inherit that side effect transitively. Its PCT / PCT_COLOR / REF_STYLE
# definitions are reproduced VERBATIM instead (same list, same colormap,
# same linspace(0.08, 0.92) sampling) -- same convention, not re-derived,
# just without the import-time hazard.
PCT = ["pct05", "pct10", "pct25", "pct50", "pct75", "pct90", "pct95"]
_PCT_CMAP = pl.cm.viridis
PCT_COLOR = {p: _PCT_CMAP(v) for p, v in zip(PCT, np.linspace(0.08, 0.92, len(PCT)))}
REF_STYLE = {
    "ar6":      dict(color="black", ls="-", lw=2.0, label="ar6 (unmodified)"),
    "zeroN2O_2026": dict(color="black", ls="--", lw=1.6, label="zero N$_2$O (bound)"),  # was "zero_N2O"
}

GAS_LABEL = fs.GAS_LABEL
AR6_CATEGORY_COLOR = fs.AR6_CATEGORY_COLOR
POLICY_START = fs.POLICY_START
category_ink = fs.category_ink
gas_shades = fs.gas_shades
mark_policy_start = fs.mark_policy_start
apply_rcparams = fs.apply_rcparams

# ------------------------------------------------------------------
# Grid arm family (the abatement-percent grid, 5 arms at 2026.5 + 3 arms
# per t0 anchor, plus the 3 zeroN2O_* full-elimination endpoints).
# ------------------------------------------------------------------
GRID_ABATEMENT_PCT = {"minus50": -50.0, "minus25": -25.0, "25": 25.0, "50": 50.0, "75": 75.0}
_GRID_CMAP = pl.cm.cividis                 # distinct hue family from PCT's viridis
_GRID_NORM_LO, _GRID_NORM_HI = -50.0, 100.0
_GRID_SAMPLE_LO, _GRID_SAMPLE_HI = 0.08, 0.92   # same sampling window n2o_percentile_figure.py uses for PCT


def _grid_sample(abatement_pct):
    frac = (abatement_pct - _GRID_NORM_LO) / (_GRID_NORM_HI - _GRID_NORM_LO)
    frac = _GRID_SAMPLE_LO + frac * (_GRID_SAMPLE_HI - _GRID_SAMPLE_LO)
    return _GRID_CMAP(frac)


def _grid_abatement_of(arm):
    if arm.startswith("zeroN2O_"):
        return 100.0
    suffix = arm.rsplit("_", 1)[-1]
    return GRID_ABATEMENT_PCT[suffix]


def _grid_anchor_of(arm):
    if arm == "zeroN2O_2026":
        return "2026"
    if arm.startswith("grid_2026_") or arm == "zeroN2O_2026":
        return "2026"
    if "nzco2" in arm:
        return "nzco2"
    if "nzghg" in arm:
        return "nzghg"
    raise KeyError(f"can't determine anchor for arm {arm!r}")


# Anchor encoded by LINESTYLE only, never colour -- so grid_2026_50,
# grid_nzco2_50, grid_nzghg_50 read as the same abatement level (same
# colour) at three different anchors (three different dash patterns).
# "2026" gets a plain solid line, matching ar6's own solid weight class;
# the two t0 anchors get dashed / dash-dot so they're distinguishable from
# each other and from ar6/zeroN2O_2026's reserved dash pattern below.
ANCHOR_LINESTYLE = {"2026": "-", "nzco2": "--", "nzghg": (0, (4, 1, 1, 1))}

GRID_ARMS = ["grid_2026_minus50", "grid_2026_minus25", "grid_2026_25", "grid_2026_50", "grid_2026_75",
            "grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75",
            "grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75",
            "zeroN2O_nzco2", "zeroN2O_nzghg"]   # zeroN2O_2026 deliberately excluded -- see ARM_STYLE below

# ar6 (existing style, unchanged: solid black lw=2.0) and zeroN2O_2026
# (was "zero_N2O": black dashed lw=1.6 -- SAME style, renamed arm, per the
# 2026-09-23 brief) are NOT part of the grid colour ramp.
ARM_STYLE = {
    "ar6": dict(color="black", ls="-", lw=2.0, label="ar6 (unmodified)"),
    "zeroN2O_2026": dict(color="black", ls="--", lw=1.6, label="zero N$_2$O (bound)"),
    "2026_frozen": dict(color="0.55", ls=":", lw=1.6, label="2026 frozen"),
}
for _arm in GRID_ARMS:
    _ab = _grid_abatement_of(_arm)
    _anchor = _grid_anchor_of(_arm)
    _sign = "+" if _ab >= 0 else ""
    ARM_STYLE[_arm] = dict(color=_grid_sample(_ab), ls=ANCHOR_LINESTYLE[_anchor], lw=1.9,
                           label=f"{_arm}  ({_sign}{_ab:.0f}%)")
for _p in PCT:
    ARM_STYLE[_p] = dict(color=PCT_COLOR[_p], ls="-", lw=1.9, label=_p)


def arm_style(arm):
    """(color, ls, lw, label) dict for one arm name, unpack into ax.plot(**kw)
    minus 'label' where a manual legend is built instead."""
    return dict(ARM_STYLE[arm])
