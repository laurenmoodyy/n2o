"""Step 4 diagnostic figures: infilled vs retained emissions envelopes,
and the N2O ambition-metric distributions."""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
try:
    import figure_style as fs
    fs.apply_rcparams()
except Exception:
    pass

RAW = "data/AR6_Scenarios_Database_World_v1.1.csv"
YEARS = list(range(2020, 2101, 10))
YS = [str(y) for y in YEARS]

inv = pd.read_csv("infilling_work/s2_scenario_inventory.csv")
retained = set(zip(inv[inv.passes_filter].Model, inv[inv.passes_filter].Scenario))
infilled = pd.read_csv("infilling_work/infilled_emissions_AR6format.csv")
inf_set = set(zip(infilled.Model, infilled.Scenario))

SPECIES = ["Emissions|BC", "Emissions|OC", "Emissions|NOx", "Emissions|CO",
           "Emissions|VOC", "Emissions|CH4|AFOLU", "Emissions|N2O|AFOLU",
           "Emissions|CO2|AFOLU"]
LAB = {"Emissions|BC": "BC (Mt/yr)", "Emissions|OC": "OC (Mt/yr)",
       "Emissions|Sulfur": "Sulfur (Mt SO2/yr)", "Emissions|NOx": "NOx (Mt NO2/yr)",
       "Emissions|CO": "CO (Mt/yr)", "Emissions|VOC": "VOC (Mt/yr)",
       "Emissions|CH4|AFOLU": "CH4|AFOLU (Mt/yr)", "Emissions|N2O|AFOLU": "N2O|AFOLU (kt/yr)",
       "Emissions|CO2|AFOLU": "CO2|AFOLU (Mt/yr)"}

want = set(SPECIES)
rows = []
for ch in pd.read_csv(RAW, chunksize=200_000):
    m = ch.Variable.isin(want) & ch.Region.eq("World") & np.array([
        (a, b) in retained for a, b in zip(ch.Model, ch.Scenario)])
    if m.any():
        rows.append(ch.loc[m])
raw = pd.concat(rows, ignore_index=True)


def band(df, var):
    d = df[df.Variable == var]
    vals = d[YS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    vals = vals[~np.isnan(vals).any(axis=1)]
    if len(vals) == 0:
        return None
    return (np.percentile(vals, 5, 0), np.percentile(vals, 50, 0),
            np.percentile(vals, 95, 0), len(vals))


fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, var in zip(axes.flat, SPECIES):
    br, bi = band(raw, var), band(infilled, var)
    if br is None or bi is None:
        ax.set_visible(False); continue
    lo_r, md_r, hi_r, n_r = br
    lo_i, md_i, hi_i, n_i = bi
    ax.fill_between(YEARS, lo_r, hi_r, color="0.7", alpha=.5, label=f"retained p5-95 (n={n_r})")
    ax.plot(YEARS, md_r, color="0.25", lw=2, label="retained median")
    ax.fill_between(YEARS, lo_i, hi_i, color="#D55E00", alpha=.25, label=f"infilled p5-95 (n={n_i})")
    ax.plot(YEARS, md_i, color="#D55E00", lw=2, ls="--", label="infilled median")
    ax.set_title(LAB[var], fontsize=10)
    ax.legend(fontsize=6, loc="best")
    ax.set_xlim(2020, 2100)
fig.suptitle("Step 4 — infilled vs retained emissions envelopes (World)", fontsize=12)
fig.tight_layout()
fig.savefig("infilling_work/step4_envelopes.png", dpi=130)
print("wrote infilling_work/step4_envelopes.png")

# --- N2O ambition
am = pd.read_csv("infilling_work/step4_n2o_ambition.csv")
ok = am[am.status == "ok"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
bins = np.linspace(ok.metric.min(), ok.metric.max(), 40)
for grp, col in [("retained", "0.4"), ("recovered", "#0072B2")]:
    g = ok[ok.group == grp].metric
    a1.hist(g, bins=bins, density=True, alpha=.5, color=col, label=f"{grp} (n={len(g)}, med={g.median():.1f})")
a1.set_xlabel("N2O ambition metric  (lower = more mitigation)")
a1.set_ylabel("density"); a1.legend(); a1.set_title("N2O ambition: recovered vs retained")

cats = sorted(ok.category.unique())
xr = np.arange(len(cats))
for i, grp in enumerate(["retained", "recovered"]):
    meds = [ok[(ok.group == grp) & (ok.category == c)].metric.median() for c in cats]
    a2.bar(xr + (i - .5) * .4, meds, width=.4,
           color="0.4" if grp == "retained" else "#0072B2", label=grp)
a2.set_xticks(xr); a2.set_xticklabels(cats); a2.set_ylabel("median metric")
a2.set_title("median N2O ambition metric by category"); a2.legend()
fig.tight_layout()
fig.savefig("infilling_work/step4_n2o_ambition.png", dpi=130)
print("wrote infilling_work/step4_n2o_ambition.png")
