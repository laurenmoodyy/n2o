import numpy as np
import pandas as pd

df = pd.read_pickle("analysis_work/item2_results.pkl")
tb = np.load("analysis_work/item2_timebounds.npy")

pre = tb < 2026.5
post = tb >= 2026.5
i2026 = int(np.argmin(np.abs(tb - 2026.5)))
i2050 = int(np.argmin(np.abs(tb - 2050)))
i2100 = int(np.argmin(np.abs(tb - 2100)))


def get(scenario, harm, arm, field):
    row = df[(df.scenario == scenario) & (df.harm == harm) & (df.arm == arm)].iloc[0]
    return row[field]


print("=" * 78)
print("PAIRED QUANTITIES (ar6 - zero_N2O): does the harmonisation correction change them?")
print("=" * 78)
for scenario in df.scenario.unique():
    for field, label, unit in [("T", "temperature", "degC"), ("Ftot", "forcing", "W/m2")]:
        on_ar6 = get(scenario, "on", "ar6", field)
        on_zero = get(scenario, "on", "zero_N2O", field)
        off_ar6 = get(scenario, "off", "ar6", field)
        off_zero = get(scenario, "off", "zero_N2O", field)
        paired_on = on_ar6 - on_zero
        paired_off = off_ar6 - off_zero
        delta = paired_on - paired_off       # (timebounds, config)
        max_pre = np.max(np.abs(delta[pre, :]))
        max_post = np.max(np.abs(delta[post, :]))
        signal_2100 = np.median(paired_on[i2100, :])
        print(f"\n{scenario}  [{label}]")
        print(f"  max|delta| BEFORE 2026.5 (should be ~0, sanity check): {max_pre:.3e} {unit}")
        print(f"  max|delta| FROM 2026.5 onward                        : {max_post:.3e} {unit}")
        print(f"  paired signal itself at 2100 (median over configs)   : {signal_2100:.4f} {unit}")
        if abs(signal_2100) > 1e-12:
            print(f"  -> max post-2026.5 harmonisation artifact = "
                  f"{100*max_post/abs(signal_2100):.4f}% of the paired signal at 2100")

print("\n" + "=" * 78)
print("ABSOLUTE (single-arm 'ar6') QUANTITIES: does harmonisation change these? (it should)")
print("=" * 78)
for scenario in df.scenario.unique():
    on_T = get(scenario, "on", "ar6", "T")
    off_T = get(scenario, "off", "ar6", "T")
    on_C = get(scenario, "on", "ar6", "CO2c")
    off_C = get(scenario, "off", "ar6", "CO2c")
    print(f"\n{scenario}")
    for i, yr in [(i2026, 2026.5), (i2050, 2050), (i2100, 2100)]:
        dT = np.median(on_T[i, :] - off_T[i, :])
        dC = np.median(on_C[i, :] - off_C[i, :])
        print(f"  {yr}: absolute T (harmonised-unharmonised) median = {dT:+.5f} degC   "
              f"absolute CO2 concentration diff = {dC:+.4f} ppm")
