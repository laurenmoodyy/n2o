#!/usr/bin/env python
"""
postrun_manifest.py -- scans postrun/ and writes postrun/MANIFEST.md:
every output file's path, shape, columns/keys, units (where known), and
size; total size; and the rsync command to fetch the whole directory.
Run last, after Tiers A/B/C and E have both completed (or partially --
it reports what actually exists, not what was planned).
"""
import os
import numpy as np

import postrun_common as pc

UNITS = {
    "temperature": "K (anomaly vs 1850-1900)", "forcing_total": "W/m2", "forcing_N2O": "W/m2", "forcing_CO2": "W/m2",
    "n2o": "Mt N2O/yr", "ch4": "Mt CH4/yr", "co2_ffi": "Gt CO2/yr", "co2_afolu": "Gt CO2/yr", "sulfur": "Mt SO2/yr",
    "concentration_n2o": "ppb", "concentration_co2": "ppm",
    "paired_dT": "K (arm - ar6, paired)", "paired_dforcing_N2O": "W/m2 (paired)",
    "paired_dforcing_CO2": "W/m2 (paired)", "paired_dforcing_total": "W/m2 (paired)",
    "peak_warming": "K", "peak_warming_year": "year",
    "cum_n2o_abated_Mt": "Mt N2O", "cum_n2o_abated_Mtyr": "Mt N2O * yr",
    "removal": "GtCO2/yr", "median": "W/m2 (per-channel forcing median)", "paired_dforcing": "W/m2 (median, paired)",
}


def _size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def _fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def describe_npz(path):
    try:
        with np.load(path, allow_pickle=False) as d:
            main_key = "data" if "data" in d.files else ("removal" if "removal" in d.files else d.files[0])
            shape = d[main_key].shape if main_key in d.files else None
            keys = list(d.files)
        return shape, keys
    except Exception as e:
        return None, [f"UNREADABLE ({e!r})"]


def main():
    rows = []
    total = 0
    for root, _dirs, files in os.walk(pc.OUT_DIR):
        for fn in sorted(files):
            if fn.endswith((".done", ".partial.npz")) or "_checkpoints" in root:
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, pc.OUT_DIR)
            sz = _size(path)
            total += sz
            if fn.endswith(".npz"):
                shape, keys = describe_npz(path)
                var = fn[:-4]
                units = UNITS.get(var, "")
                rows.append((rel, str(shape), ", ".join(keys), units, _fmt_bytes(sz)))
            elif fn.endswith(".csv"):
                try:
                    import pandas as pd
                    cols = list(pd.read_csv(path, nrows=0).columns)
                except Exception as e:
                    cols = [f"UNREADABLE ({e!r})"]
                rows.append((rel, "(table)", ", ".join(cols), "", _fmt_bytes(sz)))
            else:
                rows.append((rel, "", "", "", _fmt_bytes(sz)))

    lines = ["# postrun MANIFEST", "", f"Total size: **{_fmt_bytes(total)}**", ""]
    if total > 10 * 1024 ** 3:
        lines.append("**> 10 GB -- see the note in RESULTS.md / the report for what to trim before downloading.**")
        lines.append("")
    lines += ["| file | shape | keys/columns | units | size |", "|---|---|---|---|---|"]
    for rel, shape, keys, units, sz in sorted(rows):
        lines.append(f"| `{rel}` | {shape} | {keys} | {units} | {sz} |")

    lines += ["", "## Fetch everything", "", "```bash",
             f"rsync -avz --progress <cluster_host>:{pc.OUT_DIR}/ ./postrun/", "```"]

    with open(os.path.join(pc.OUT_DIR, "MANIFEST.md") + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(os.path.join(pc.OUT_DIR, "MANIFEST.md") + ".tmp", os.path.join(pc.OUT_DIR, "MANIFEST.md"))
    pc.log(f"MANIFEST.md written: {len(rows)} files, {_fmt_bytes(total)} total")
    if total > 10 * 1024 ** 3:
        pc.log(f"*** postrun/ exceeds 10 GB ({_fmt_bytes(total)}) -- flagging per the brief, not trimming automatically. ***")


if __name__ == "__main__":
    main()
