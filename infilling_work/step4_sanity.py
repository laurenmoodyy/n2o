"""
STEP 4 -- sanity-check the infilled scenarios.

(1) Emissions-distribution check: for each infilled species and category,
    compare the infilled trajectories against the retained (filter-passing)
    scenarios' real reported trajectories. Flags:
      * any infilled decade value outside [min, max] of retained for that
        species+category (out-of-envelope)
      * non-physical values (negatives that had to be clipped -> from
        step3_provenance.csv; zeros where the species is never zero)
      * discontinuities: |year-on-year change| > DISC_FRAC x local level,
        larger than anything in the retained set
(2) N2O ambition metric (select_n2o_percentile_pathways.py definition):
      metric(s) = trapz over [2026.5, 2100.5] of  N2O_s(t)/N2O_s(2026.5)
    computed for recovered vs retained scenarios (both use raw reported
    N2O). Lower metric = more mitigation ambition. Tests whether the
    excluded set differs systematically in N2O ambition.

Outputs: infilling_work/step4_envelope_flags.csv
         infilling_work/step4_n2o_ambition.csv
         infilling_work/STEP4_SANITY.md  (written by hand after review)
"""
import sys
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import ar6_interpolation as ari

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
INVENTORY = "infilling_work/s2_scenario_inventory.csv"
INFILLED = "infilling_work/infilled_emissions_AR6format.csv"
PROV = "infilling_work/step3_provenance.csv"

DEC = list(range(2020, 2101, 10))
DECS = [str(y) for y in DEC]
DISC_FRAC = 0.60          # yr-on-yr change flagged if > this fraction of local level
N2O_FLOOR = 1.0           # Mt N2O/yr at 2026.5
WINDOW = (2026.5, 2100.5)

SPECIES_AR6 = {
    "BC": "Emissions|BC", "OC": "Emissions|OC", "NOx": "Emissions|NOx",
    "CO": "Emissions|CO", "VOC": "Emissions|VOC", "Sulfur": "Emissions|Sulfur",
    "CH4|AFOLU": "Emissions|CH4|AFOLU", "N2O|AFOLU": "Emissions|N2O|AFOLU",
    "CO2|AFOLU": "Emissions|CO2|AFOLU",
    "CO2|EIP": "Emissions|CO2|Energy and Industrial Processes",
}
POS_DEFINITE = {"Emissions|BC", "Emissions|OC", "Emissions|NOx", "Emissions|CO",
                "Emissions|VOC", "Emissions|Sulfur"}

inv = pd.read_csv(INVENTORY)
retained = inv[inv.passes_filter][["Model", "Scenario", "Category"]]
retained_set = set(zip(retained.Model, retained.Scenario))
cat_of = inv.set_index(["Model", "Scenario"])["Category"].to_dict()

infilled = pd.read_csv(INFILLED)
infilled_set = set(zip(infilled.Model, infilled.Scenario))
prov = pd.read_csv(PROV)

want_vars = set(SPECIES_AR6.values()) | {"Emissions|N2O"}
need_sc = retained_set | infilled_set
chunks = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(want_vars) & ch.Region.eq("World") & [
        (a, b) in need_sc for a, b in zip(ch.Model, ch.Scenario)]
    if m.any():
        chunks.append(ch.loc[m])
raw = pd.concat(chunks, ignore_index=True)


def retained_decadal(ar6var):
    r = raw[(raw.Variable == ar6var) & [(a, b) in retained_set for a, b in zip(raw.Model, raw.Scenario)]]
    out = {}
    for _, row in r.iterrows():
        v = row[DECS].to_numpy(float)
        if np.isnan(v).any():
            continue
        out[(row.Model, row.Scenario)] = v
    return out


def infilled_decadal(ar6var):
    r = infilled[infilled.Variable == ar6var]
    out = {}
    for _, row in r.iterrows():
        v = row[DECS].to_numpy(float)
        out[(row.Model, row.Scenario)] = v
    return out


# ---------------------------------------------------------------- (1) envelope
flags = []
for key, ar6var in SPECIES_AR6.items():
    ret = retained_decadal(ar6var)
    inf = infilled_decadal(ar6var)
    if not inf:
        continue
    # per-category retained envelope at each decade
    ret_by_cat = {}
    for (m, s), v in ret.items():
        ret_by_cat.setdefault(cat_of[(m, s)], []).append(v)
    ret_all = np.array(list(ret.values()))
    for (m, s), v in inf.items():
        c = cat_of[(m, s)]
        arr = np.array(ret_by_cat.get(c, [])) if ret_by_cat.get(c) else ret_all
        lo, hi = np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
        lo_all, hi_all = np.nanmin(ret_all, axis=0), np.nanmax(ret_all, axis=0)
        oob_cat = (v < lo - 1e-9) | (v > hi + 1e-9)
        oob_all = (v < lo_all - 1e-9) | (v > hi_all + 1e-9)
        # discontinuity: max yr-on-yr fractional jump between decades / 10
        dv = np.abs(np.diff(v)) / 10.0
        lvl = np.maximum(np.abs(v[:-1]), np.abs(v[1:]))
        frac = np.where(lvl > 1e-6, dv / lvl, 0.0)
        ret_frac_max = np.nanmax([
            np.nanmax(np.where(
                np.maximum(np.abs(rv[:-1]), np.abs(rv[1:])) > 1e-6,
                (np.abs(np.diff(rv)) / 10.0) / np.maximum(np.abs(rv[:-1]), np.abs(rv[1:])),
                0.0))
            for rv in ret_all]) if len(ret_all) else np.inf
        neg_clipped = int(prov[(prov.model == m) & (prov.scenario == s) &
                               (prov.variable == ar6var)]["clipped"].sum())
        row = dict(species=ar6var, model=m, scenario=s, category=c,
                   oob_cat_decades=int(oob_cat.sum()),
                   oob_allcat_decades=int(oob_all.sum()),
                   max_frac_jump=float(np.nanmax(frac)),
                   retained_max_frac_jump=float(ret_frac_max),
                   disc_flag=bool(np.nanmax(frac) > max(DISC_FRAC, ret_frac_max)),
                   neg_clipped_years=neg_clipped,
                   v2030=float(v[1]), v2050=float(v[3]), v2100=float(v[8]))
        flags.append(row)

fl = pd.DataFrame(flags)
fl.to_csv("infilling_work/step4_envelope_flags.csv", index=False)
print("=== (1) ENVELOPE / SANITY ===")
print(f"infilled (species,scenario) rows checked: {len(fl)}")
print("\nout-of-envelope vs OWN CATEGORY (any decade):")
print(fl[fl.oob_cat_decades > 0].groupby("species").size().to_string() or "  none")
print("\nout-of-envelope vs ALL retained (any decade):")
sub = fl[fl.oob_allcat_decades > 0]
print(sub.groupby("species").size().to_string() or "  none")
if len(sub):
    print(sub.sort_values("oob_allcat_decades", ascending=False)
          [["species", "model", "scenario", "category", "oob_allcat_decades",
            "v2030", "v2050", "v2100"]].head(20).to_string(index=False))
print("\ndiscontinuity flags:")
print(fl[fl.disc_flag].groupby("species").size().to_string() or "  none")
print("\nnegative-clipped:")
print(fl[fl.neg_clipped_years > 0].groupby("species")["neg_clipped_years"]
      .agg(["size", "sum"]).to_string() or "  none")

# distribution comparison table (median [p5-p95]) at 2030/2050/2100
print("\n=== distribution: infilled vs retained  (median [p5, p95]) ===")
for key, ar6var in SPECIES_AR6.items():
    ret = np.array(list(retained_decadal(ar6var).values()))
    infv = np.array(list(infilled_decadal(ar6var).values()))
    if len(infv) == 0:
        continue
    def q(a, i):
        return f"{np.median(a[:, i]):8.2f} [{np.percentile(a[:,i],5):8.2f},{np.percentile(a[:,i],95):8.2f}]"
    print(f"  {ar6var}")
    for yi, yr in [(1, 2030), (3, 2050), (8, 2100)]:
        print(f"    {yr}: retained n={len(ret):4d} {q(ret,yi)}   infilled n={len(infv):3d} {q(infv,yi)}")

# ---------------------------------------------------------------- (2) N2O ambition
tp = np.arange(2020.5, 2100.5 + 0.5, 1.0)
wmask = (tp >= WINDOW[0] - 1e-6) & (tp <= WINDOW[1] + 1e-6)
i2026 = int(np.argmin(np.abs(tp - 2026.5)))
trapz = np.trapezoid

def n2o_metric(model, scenario):
    r = raw[(raw.Model == model) & (raw.Scenario == scenario) & (raw.Variable == "Emissions|N2O")]
    if len(r) == 0:
        return None
    ycols = ari.year_columns(r)
    try:
        vals, used = ari.interpolate_row(r.iloc[0], ycols, tp, anchors=None)
    except ValueError:
        return None
    vals = vals / 1000.0
    vals = ari.freeze_after(vals, tp, freeze_year=2099.5)
    n0 = vals[i2026]
    if n0 < N2O_FLOOR:
        return ("floor", n0)
    frac = vals / n0
    return ("ok", float(trapz(frac[wmask], tp[wmask])), float(n0), float(vals[-1] / n0))

rows = []
for grp, sc_set in [("retained", retained_set),
                    ("recovered", infilled_set)]:
    for (m, s) in sc_set:
        r = n2o_metric(m, s)
        if r is None:
            continue
        if r[0] == "floor":
            rows.append(dict(group=grp, model=m, scenario=s, category=cat_of.get((m, s)),
                             status="floor_excluded", metric=np.nan, n2o_2026=r[1], frac_2100=np.nan))
        else:
            rows.append(dict(group=grp, model=m, scenario=s, category=cat_of.get((m, s)),
                             status="ok", metric=r[1], n2o_2026=r[2], frac_2100=r[3]))
am = pd.DataFrame(rows)
am.to_csv("infilling_work/step4_n2o_ambition.csv", index=False)

ok = am[am.status == "ok"]
print("\n=== (2) N2O AMBITION METRIC  (lower = more ambition; trapz N2O(t)/N2O(2026.5) over 2026.5-2100.5) ===")
print(f"floor-excluded: retained {int(((am.group=='retained')&(am.status=='floor_excluded')).sum())}, "
      f"recovered {int(((am.group=='recovered')&(am.status=='floor_excluded')).sum())}")
for grp in ("retained", "recovered"):
    g = ok[ok.group == grp].metric
    print(f"  {grp:10s} n={len(g):4d}  median={g.median():.2f}  mean={g.mean():.2f}  "
          f"p10={g.quantile(.1):.2f}  p25={g.quantile(.25):.2f}  p75={g.quantile(.75):.2f}  p90={g.quantile(.9):.2f}")
print("\n  by category (median metric):")
piv = ok.pivot_table(index="category", columns="group", values="metric", aggfunc="median")
cnt = ok.pivot_table(index="category", columns="group", values="metric", aggfunc="count")
print(piv.round(2).to_string())
print("\n  n per category:")
print(cnt.to_string())

# Mann-Whitney
try:
    from scipy.stats import mannwhitneyu
    a = ok[ok.group == "retained"].metric
    b = ok[ok.group == "recovered"].metric
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    print(f"\n  Mann-Whitney U (retained vs recovered): p = {p:.4f}  "
          f"(medians {a.median():.2f} vs {b.median():.2f})")
    # frac_2100 too
    a2 = ok[ok.group == "retained"].frac_2100
    b2 = ok[ok.group == "recovered"].frac_2100
    u2, p2 = mannwhitneyu(a2, b2, alternative="two-sided")
    print(f"  Mann-Whitney U on N2O(2100)/N2O(2026.5): p = {p2:.4f}  "
          f"(medians {a2.median():.3f} vs {b2.median():.3f})")
except Exception as e:
    print("  (scipy test skipped:", e, ")")
