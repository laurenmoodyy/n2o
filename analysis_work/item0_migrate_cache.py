"""Migrate existing cached .pkl / .csv outputs from the old Q3_* naming to
removal_burden_*, so they match the renamed code (Item 0). No re-solving --
this only renames keys/columns/filenames, the underlying numbers are
untouched."""
import glob
import os
import pickle
import pandas as pd

FILE_RENAMES = {
    "outputs/approachB_q3_per_scenario.csv": "outputs/approachB_removal_burden_per_scenario.csv",
    "outputs/timeseries_B_q3_trajectories.csv": "outputs/timeseries_B_removal_burden_trajectories.csv",
    "analysis_work/item4_after_q3_per_scenario.csv": "analysis_work/item4_after_removal_burden_per_scenario.csv",
}
for old, new in FILE_RENAMES.items():
    if os.path.exists(old):
        os.rename(old, new)
        print(f"renamed {old} -> {new}")

COL_MAP = {
    "Q3_med": "removal_burden_med", "Q3_16": "removal_burden_16", "Q3_84": "removal_burden_84",
    "Q3_solved": "removal_burden_solved", "Q3_abs": "removal_burden_abs",
    "fit_q3_max": "fit_removal_burden_max", "fit_q3_med": "fit_removal_burden_med",
    "fit_max_q3": "fit_max_removal_burden", "fit_med_q3": "fit_med_removal_burden",
    "nbelow_q3": "nbelow_removal_burden", "nclip_q3": "nclip_removal_burden",
    "below_ref_q3": "below_ref_removal_burden", "hard_clip_q3": "hard_clip_removal_burden",
    "Q3_removal_full": "removal_burden_full",
}
KEY_MAP = {
    "q3scen": "removal_burden_scen", "q3_cols_all": "removal_burden_cols_all",
    "q3_cols_nz": "removal_burden_cols_nz", "q3_cols_non": "removal_burden_cols_non",
}


def migrate_df(df):
    if isinstance(df, pd.DataFrame):
        return df.rename(columns=COL_MAP)
    return df


def migrate_pkl(path):
    with open(path, "rb") as fh:
        blob = pickle.load(fh)
    if not isinstance(blob, dict):
        return False
    new_blob = {}
    changed = False
    for k, v in blob.items():
        nk = KEY_MAP.get(k, k)
        if nk != k:
            changed = True
        nv = migrate_df(v)
        if isinstance(nv, pd.DataFrame) and list(nv.columns) != list(v.columns):
            changed = True
        new_blob[nk] = nv
    if changed:
        with open(path, "wb") as fh:
            pickle.dump(new_blob, fh)
    return changed


def migrate_csv(path):
    df = pd.read_csv(path)
    new_cols = [COL_MAP.get(c, c) for c in df.columns]
    if new_cols != list(df.columns):
        df.columns = new_cols
        df.to_csv(path, index=False)
        return True
    return False


pkl_files = (glob.glob("outputs/_approachB_cache/*.pkl")
            + glob.glob("analysis_work/item4_before/*.pkl"))
for p in pkl_files:
    print(f"{p}: {'migrated' if migrate_pkl(p) else 'no change'}")

csv_files = (glob.glob("outputs/approachB_*.csv")
            + glob.glob("analysis_work/item4_*.csv")
            + glob.glob("outputs/timeseries_B_*.csv"))
for p in csv_files:
    print(f"{p}: {'migrated' if migrate_csv(p) else 'no change'}")
