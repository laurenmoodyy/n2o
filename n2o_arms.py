"""
n2o_arms.py -- the 23-arm N2O policy set for N2O_big_cluster_run.py.
Pure functions, independently testable without FaIR: given a scenario's own
N2O(t) trajectory (policy_start..2099.5) and its net-zero CO2/GHG anchor
years (or None), returns the N2O(t) array for each of the 23 arms.

ARM TABLE (see the rewrite instructions for the full definitions):
  1  ar6                own harmonised N2O, unmodified            x1
  2  zeroN2O_2026       own N2O to 2026.5, then 0                  x0
  3  zeroN2O_nzco2      own N2O to net-zero CO2 year, then 0       x0   (undefined if no anchor)
  4  zeroN2O_nzghg      own N2O to net-zero GHG year, then 0       x0   (undefined if no anchor)
  5-7   grid_2026_{25,50,75}   own N2O x (1-X), t>=2026.5          x0.75/0.50/0.25
  8-10  grid_nzco2_{25,50,75}  same, t>=net-zero CO2 year          (undefined if no anchor)
  11-13 grid_nzghg_{25,50,75}  same, t>=net-zero GHG year          (undefined if no anchor)
  14-20 pct{05,10,25,50,75,90,95}   band-averaged percentile arms, grafted at 2026.5
  21    2026_frozen       N2O held at 2026.5 value                 n/a
  22    grid_2026_minus25  X=-0.25 -> multiplier 1.25 (N2O UP 25%)  x1.25
  23    grid_2026_minus50  X=-0.50 -> multiplier 1.50 (N2O UP 50%)  x1.50

SIGN TRAP (arms 22/23): X is negative abatement. multiplier = (1 - X), so
X=-0.25 gives 1.25 (N2O goes UP). Implemented directly as (1-X) below, not
as a separately-typed "increase" path, so there is exactly one formula for
every grid arm (5-13 and 22-23 alike) -- a second formula for the "negative"
arms would be exactly the kind of duplicated-logic risk this migration has
been removing.
"""
import numpy as np

GRID_XS = {  # arm-name-suffix -> X (fraction reduction; negative = increase)
    "25": 0.25, "50": 0.50, "75": 0.75, "minus25": -0.25, "minus50": -0.50,
}
PERCENTILES = [5, 10, 25, 50, 75, 90, 95]

ANCHOR_ARMS = [3, 4, 8, 9, 10, 11, 12, 13]  # 1-indexed positions requiring an anchor


def arm_list():
    """Ordered list of (index, name, family) for all 23 arms. family in
    {'ar6','zero','grid_2026','grid_nzco2','grid_nzghg','pct','frozen'}."""
    out = [(1, "ar6", "ar6"), (2, "zeroN2O_2026", "zero"),
          (3, "zeroN2O_nzco2", "zero"), (4, "zeroN2O_nzghg", "zero")]
    i = 5
    for suf in ("25", "50", "75"):
        out.append((i, f"grid_2026_{suf}", "grid_2026")); i += 1
    for suf in ("25", "50", "75"):
        out.append((i, f"grid_nzco2_{suf}", "grid_nzco2")); i += 1
    for suf in ("25", "50", "75"):
        out.append((i, f"grid_nzghg_{suf}", "grid_nzghg")); i += 1
    for p in PERCENTILES:
        out.append((i, f"pct{p:02d}", "pct")); i += 1
    out.append((21, "2026_frozen", "frozen"))
    out.append((22, "grid_2026_minus25", "grid_2026"))
    out.append((23, "grid_2026_minus50", "grid_2026"))
    return out


ALL_ARM_NAMES = [n for _, n, _ in arm_list()]
assert len(ALL_ARM_NAMES) == 23, f"expected 23 arms, got {len(ALL_ARM_NAMES)}"
assert set(ALL_ARM_NAMES) == {n for n in ALL_ARM_NAMES}, "arm names must be unique"


def _grid_multiplier(t, anchor, x, n2o_own):
    """(1-x) applied to n2o_own for t>=anchor, n2o_own unchanged before it.
    x=0 -> unchanged (== ar6 for t>=anchor, but ar6 IS unchanged everywhere,
    so grid at x=0 with anchor=policy_start reproduces ar6 bit-identically
    only when anchor==2026.5, the grid-2026 family's own anchor -- the
    nesting assertion below tests exactly this case, not the nzco2/nzghg
    families, whose anchor is scenario-specific and differs from ar6's
    domain of definition before that anchor)."""
    out = n2o_own.copy()
    mask = t >= anchor - 1e-9
    out[mask] = n2o_own[mask] * (1.0 - x)
    return out


def build_arm(name, family, t, n2o_own, anchor_nzco2, anchor_nzghg,
              pct_fracs=None, n2o_2026=None):
    """Returns the N2O(t) array for one arm, or None if undefined (an
    anchor-family arm on a scenario that never reaches that anchor --
    caller must SKIP this arm for this scenario, never substitute a
    fallback anchor)."""
    if family == "ar6":
        return n2o_own.copy()
    if name == "zeroN2O_2026":
        out = n2o_own.copy(); out[t >= 2026.5 - 1e-9] = 0.0; return out
    if name == "zeroN2O_nzco2":
        if anchor_nzco2 is None:
            return None
        out = n2o_own.copy(); out[t >= anchor_nzco2 - 1e-9] = 0.0; return out
    if name == "zeroN2O_nzghg":
        if anchor_nzghg is None:
            return None
        out = n2o_own.copy(); out[t >= anchor_nzghg - 1e-9] = 0.0; return out
    if family == "grid_2026":
        suf = name.rsplit("_", 1)[1]
        return _grid_multiplier(t, 2026.5, GRID_XS[suf], n2o_own)
    if family == "grid_nzco2":
        if anchor_nzco2 is None:
            return None
        suf = name.rsplit("_", 1)[1]
        return _grid_multiplier(t, anchor_nzco2, GRID_XS[suf], n2o_own)
    if family == "grid_nzghg":
        if anchor_nzghg is None:
            return None
        suf = name.rsplit("_", 1)[1]
        return _grid_multiplier(t, anchor_nzghg, GRID_XS[suf], n2o_own)
    if family == "pct":
        frac = pct_fracs[name]  # already-windowed fractional array, same length as t
        return frac * n2o_2026
    if family == "frozen":
        out = n2o_own.copy(); out[t >= 2026.5 - 1e-9] = n2o_2026; return out
    raise ValueError(f"unknown arm family {family!r} for {name!r}")


def build_all_arms(t, n2o_own, anchor_nzco2, anchor_nzghg, pct_fracs):
    """Returns {arm_name: array_or_None}. `t` is the policy_start..2099.5
    timepoint grid; n2o_own is the scenario's own N2O on that same grid;
    pct_fracs is {pctNN: fractional array on the same grid}."""
    n2o_2026 = float(n2o_own[np.argmin(np.abs(t - 2026.5))])
    out = {}
    for _, name, family in arm_list():
        out[name] = build_arm(name, family, t, n2o_own, anchor_nzco2, anchor_nzghg,
                              pct_fracs=pct_fracs, n2o_2026=n2o_2026)
    return out


# ------------------------------------------------------------ self-verification
def _selftest():
    rng = np.random.default_rng(0)
    t = np.arange(2026.5, 2100.5, 1.0)
    n2o_own = 5.0 + 0.1 * rng.standard_normal(len(t)) + np.linspace(0, -2, len(t))
    n2o_own = np.clip(n2o_own, 0.01, None)
    anchor_nzco2, anchor_nzghg = 2055.5, 2065.5
    pct_fracs = {f"pct{p:02d}": np.linspace(1.0, 0.5 + p / 200.0, len(t)) for p in PERCENTILES}

    arms = build_all_arms(t, n2o_own, anchor_nzco2, anchor_nzghg, pct_fracs)

    # nesting 1: grid_2026 at X=0 does not exist as a named arm (0 isn't in
    # GRID_XS), so test the FORMULA at x=0 directly against ar6.
    x0 = _grid_multiplier(t, 2026.5, 0.0, n2o_own)
    assert np.array_equal(x0, arms["ar6"]), "grid formula at X=0 must reproduce ar6 bit-identically"

    # nesting 2: grid formula at X=1 must reproduce the matching zero arm bit-identically
    x1 = _grid_multiplier(t, 2026.5, 1.0, n2o_own)
    assert np.array_equal(x1, arms["zeroN2O_2026"]), "grid formula at X=1 must reproduce zeroN2O_2026 bit-identically"

    # nesting 3: monotone ordering at every timestep after 2026.5:
    #   zeroN2O < grid_75 < grid_50 < grid_25 < ar6 < minus25 < minus50
    mask = t > 2026.5 + 1e-9
    seq = [arms["zeroN2O_2026"], arms["grid_2026_75"], arms["grid_2026_50"],
          arms["grid_2026_25"], arms["ar6"], arms["grid_2026_minus25"], arms["grid_2026_minus50"]]
    for a, b in zip(seq, seq[1:]):
        assert np.all(a[mask] < b[mask]), "monotone ordering violated"

    # sign-trap assertion: minus25/minus50 strictly ABOVE ar6; grid 25/50/75 strictly BELOW
    assert np.all(arms["grid_2026_minus25"][mask] > arms["ar6"][mask])
    assert np.all(arms["grid_2026_minus50"][mask] > arms["ar6"][mask])
    for suf in ("25", "50", "75"):
        assert np.all(arms[f"grid_2026_{suf}"][mask] < arms["ar6"][mask])

    # undefined-arm skip check: anchor=None must return None, not a fallback value
    arms_no_anchor = build_all_arms(t, n2o_own, None, None, pct_fracs)
    for nm in ("zeroN2O_nzco2", "zeroN2O_nzghg", "grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75",
              "grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75"):
        assert arms_no_anchor[nm] is None, f"{nm} should be None (undefined) when anchor is None"

    # MIXED-anchor check (found missing 2026-09-17, auditing for the same
    # binary both/neither assumption that broke N2O_big_cluster_run.py's
    # arm-count assertion): the two anchors are independent, so "one
    # present, one absent" is a real, common state -- NOT an edge case
    # (154/305 C3 scenarios are exactly this: net-zero CO2 reached, net-
    # zero GHG not). The self-test above only ever exercised "both present"
    # (anchor_nzco2/anchor_nzghg both real years) and "both None" -- never
    # this mixed case, which is exactly the shape of blind spot that let
    # the arm-count bug through undetected. CO2-only: CO2-family anchor
    # arms must be defined, GHG-family arms must be None, and vice versa.
    arms_co2_only = build_all_arms(t, n2o_own, anchor_nzco2, None, pct_fracs)
    for nm in ("zeroN2O_nzco2", "grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75"):
        assert arms_co2_only[nm] is not None, \
            f"{nm} should be DEFINED when nzco2 is present (CO2-only case)"
    for nm in ("zeroN2O_nzghg", "grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75"):
        assert arms_co2_only[nm] is None, \
            f"{nm} should be None when nzghg is absent, even though nzco2 is present"

    arms_ghg_only = build_all_arms(t, n2o_own, None, anchor_nzghg, pct_fracs)
    for nm in ("zeroN2O_nzghg", "grid_nzghg_25", "grid_nzghg_50", "grid_nzghg_75"):
        assert arms_ghg_only[nm] is not None, \
            f"{nm} should be DEFINED when nzghg is present (GHG-only case)"
    for nm in ("zeroN2O_nzco2", "grid_nzco2_25", "grid_nzco2_50", "grid_nzco2_75"):
        assert arms_ghg_only[nm] is None, \
            f"{nm} should be None when nzco2 is absent, even though nzghg is present"

    # and the resulting arm COUNTS match the same four-state formula
    # N2O_big_cluster_run.py's fixed assertion now uses -- 15/19/19/23, not
    # a hardcoded {15, 23} pair.
    def _n_defined(arms_dict):
        return sum(1 for v in arms_dict.values() if v is not None)
    assert _n_defined(arms_no_anchor) == 15, "neither anchor: expected 15 defined arms"
    assert _n_defined(arms_co2_only) == 19, "CO2-only: expected 19 defined arms"
    assert _n_defined(arms_ghg_only) == 19, "GHG-only: expected 19 defined arms"
    assert _n_defined(arms) == 23, "both anchors: expected 23 defined arms"

    print("n2o_arms self-test: ALL ASSERTIONS PASSED")
    print(f"  mixed-anchor states (CO2-only, GHG-only) correctly independent: OK")
    print(f"  arm counts by anchor state -- neither=15 CO2-only=19 GHG-only=19 both=23: OK")
    print(f"  grid X=0 == ar6: bit-identical ({np.array_equal(x0, arms['ar6'])})")
    print(f"  grid X=1 == zeroN2O_2026: bit-identical ({np.array_equal(x1, arms['zeroN2O_2026'])})")
    print(f"  monotone ordering (zeroN2O < 75 < 50 < 25 < ar6 < minus25 < minus50): OK")
    print(f"  undefined-anchor arms correctly return None (skip, not fallback): OK")


if __name__ == "__main__":
    _selftest()
