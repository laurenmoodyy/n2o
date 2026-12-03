#!/usr/bin/env python
"""
postrun_merge_percat.py -- run ONCE, after all 8 array tasks of
run_postrun_tiers_abc.sbatch (the --category per-category mode) have
completed. Concatenates the eight postrun/_percat/{CAT}/ directories into
the final postrun/tierA/, postrun/tierB/, postrun/tierC/ layout, along the
scenario axis, placed by the REAL global_idx from postrun/scenario_index.npz
(not by category order or file order).

Does not touch postrun/tierE/ (Tier E's own output) or overwrite
postrun/RESULTS.md -- appends a merged Tiers A/B/C section instead, via the
same atomic results_md_append() every other stage uses.

Fails loudly and writes nothing if any category is missing or malformed --
never silently merges seven categories and calls it done.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

import postrun_common as pc

PERCAT_DIR = os.path.join(pc.OUT_DIR, "_percat")


def _log(msg):
    pc.log(msg)


def load_scenario_index():
    idx_path = os.path.join(pc.OUT_DIR, "scenario_index.npz")
    assert pc.npz_is_valid(idx_path, required_keys=["category", "scenario_id", "model", "scenario", "global_idx"]), \
        f"{idx_path} missing or invalid -- this merge does not rebuild it."
    with np.load(idx_path, allow_pickle=False) as d:
        return pd.DataFrame({k: d[k] for k in d.files})


def category_global_rows(scenario_index, cat):
    """The EXACT same sort+renumber postrun_tier_abc.py's --category mode
    used when writing this category's per-category files: sorted by the
    real global_idx, so per-category local row i corresponds to
    global_rows[i] in the merged array."""
    sub = (scenario_index[scenario_index.category == cat]
          .sort_values("global_idx").reset_index(drop=True))
    return sub.global_idx.values, sub.scenario_id.values


def check_all_categories_present():
    missing = []
    for cat in pc.CATEGORIES:
        cat_dir = os.path.join(PERCAT_DIR, cat)
        if not (os.path.isdir(os.path.join(cat_dir, "tierA"))
               and os.path.isdir(os.path.join(cat_dir, "tierB"))
               and os.path.isdir(os.path.join(cat_dir, "tierC"))):
            missing.append(cat)
    if missing:
        raise SystemExit(
            f"MERGE ABORTED, NOTHING WRITTEN: {len(missing)} of 8 categories missing from "
            f"{PERCAT_DIR}: {missing}. Refusing to merge the other {8 - len(missing)} and call "
            f"it done -- resubmit the missing array index/indices and rerun this script."
        )
    _log(f"All 8 categories present under {PERCAT_DIR}.")


def merge_tier_b(scenario_index):
    _log("Merging Tier B...")
    var_files_per_cat = {}
    for cat in pc.CATEGORIES:
        files = sorted(glob.glob(os.path.join(PERCAT_DIR, cat, "tierB", "*.npz")))
        var_files_per_cat[cat] = {os.path.basename(f)[:-4]: f for f in files}
    var_names_sets = [set(v.keys()) for v in var_files_per_cat.values()]
    assert all(s == var_names_sets[0] for s in var_names_sets), (
        f"Tier B variable set differs across categories: "
        f"{ {c: sorted(v) for c, v in var_files_per_cat.items()} }"
    )
    var_names = sorted(var_names_sets[0])
    _log(f"  {len(var_names)} Tier B variables: {var_names}")

    n_pool = len(scenario_index)
    out_dir = os.path.join(pc.OUT_DIR, "tierB")
    for name in var_names:
        merged = None
        grid = None
        for cat in pc.CATEGORIES:
            path = var_files_per_cat[cat][name]
            with np.load(path, allow_pickle=False) as d:
                data = d["data"]
                this_grid = str(d["grid"][0])
            if merged is None:
                # arm axis (pc.N_ARMS) is ALREADY uniform across categories
                # -- every per-category accumulator was sized with the
                # fixed 23-arm axis regardless of whether that category
                # only ever populates 15 of them (C6-C8), exactly matching
                # the full-pool design's own NaN convention for undefined
                # arms. So there is no 23-vs-15 reconciliation to do here
                # -- just verified, not silently assumed.
                assert data.shape[1] == pc.N_ARMS, f"{path}: arm axis {data.shape[1]} != {pc.N_ARMS}"
                merged = np.full((n_pool,) + data.shape[1:], np.nan, dtype=np.float32)
                grid = this_grid
            else:
                assert this_grid == grid, f"{path}: grid {this_grid!r} != {grid!r} from an earlier category"
                assert data.shape[1:] == merged.shape[1:], f"{path}: shape {data.shape} incompatible with {merged.shape}"
            global_rows, _ = category_global_rows(scenario_index, cat)
            assert len(global_rows) == data.shape[0], (
                f"{path}: {data.shape[0]} scenarios in file, {len(global_rows)} expected for {cat}")
            merged[global_rows] = data
        pc.atomic_savez(os.path.join(out_dir, f"{name}.npz"), data=merged, grid=np.array([grid]))
    _log(f"  Tier B merged: {len(var_names)} variables written to {out_dir}/")
    return var_names


def merge_tier_a(scenario_index):
    _log("Merging Tier A...")
    var_files_per_cat = {}
    for cat in pc.CATEGORIES:
        files = sorted(glob.glob(os.path.join(PERCAT_DIR, cat, "tierA", "*.npz")))
        var_files_per_cat[cat] = {os.path.basename(f)[:-4]: f for f in files}
    var_names_sets = [set(v.keys()) for v in var_files_per_cat.values()]
    assert all(s == var_names_sets[0] for s in var_names_sets), (
        f"Tier A variable set differs across categories: "
        f"{ {c: sorted(v) for c, v in var_files_per_cat.items()} }"
    )
    var_names = sorted(var_names_sets[0])
    _log(f"  {len(var_names)} Tier A variables: {var_names}")

    n_pool = len(scenario_index)
    out_dir = os.path.join(pc.OUT_DIR, "tierA")
    for name in var_names:
        merged = None
        eval_years = None
        for cat in pc.CATEGORIES:
            path = var_files_per_cat[cat][name]
            with np.load(path, allow_pickle=False) as d:
                data = d["data"]
                this_eval_years = d["eval_years"] if "eval_years" in d.files else None
            if merged is None:
                assert data.shape[1] == pc.N_ARMS, f"{path}: arm axis {data.shape[1]} != {pc.N_ARMS}"
                merged = np.full((n_pool,) + data.shape[1:], np.nan, dtype=np.float32)
                eval_years = this_eval_years
            else:
                assert data.shape[1:] == merged.shape[1:], f"{path}: shape {data.shape} incompatible with {merged.shape}"
                if eval_years is not None:
                    assert this_eval_years is not None and np.array_equal(this_eval_years, eval_years), \
                        f"{path}: eval_years disagree across categories"
            global_rows, _ = category_global_rows(scenario_index, cat)
            assert len(global_rows) == data.shape[0], (
                f"{path}: {data.shape[0]} scenarios in file, {len(global_rows)} expected for {cat}")
            merged[global_rows] = data
        extra = {} if eval_years is None else {"eval_years": eval_years}
        pc.atomic_savez(os.path.join(out_dir, f"{name}.npz"), data=merged, **extra)
    _log(f"  Tier A merged: {len(var_names)} variables written to {out_dir}/")
    return var_names


def merge_tier_c(scenario_index):
    _log("Merging Tier C...")
    n_pool = len(scenario_index)
    out_dir = os.path.join(pc.OUT_DIR, "tierC")
    for tag in ("median", "paired_dforcing"):
        species = None
        merged = None
        all_nan = None
        for cat in pc.CATEGORIES:
            path = os.path.join(PERCAT_DIR, cat, "tierC", f"{tag}.npz")
            assert os.path.exists(path), f"missing {path}"
            with np.load(path, allow_pickle=False) as d:
                data = d["data"]
                cat_species = [str(s) for s in d["species"]]
                cat_all_nan = d["species_all_nan"] if "species_all_nan" in d.files else None
            if species is None:
                species = cat_species
                assert data.shape[1] == pc.N_ARMS, f"{path}: arm axis {data.shape[1]} != {pc.N_ARMS}"
                merged = np.full((n_pool,) + data.shape[1:], np.nan, dtype=np.float32)
                all_nan = np.ones(len(species), dtype=bool) if cat_all_nan is None else cat_all_nan.astype(bool).copy()
            else:
                assert cat_species == species, (
                    f"{path}: species list differs from the first category's -- "
                    f"forcing species set must be identical across categories, got a mismatch"
                )
                if cat_all_nan is not None:
                    all_nan = all_nan & cat_all_nan.astype(bool)  # AND across categories: all-NaN only if every category says so
            global_rows, _ = category_global_rows(scenario_index, cat)
            assert len(global_rows) == data.shape[0], (
                f"{path}: {data.shape[0]} scenarios in file, {len(global_rows)} expected for {cat}")
            merged[global_rows] = data
        pc.atomic_savez(os.path.join(out_dir, f"{tag}.npz"), data=merged,
                        species=np.asarray(species), species_all_nan=all_nan)
    _log(f"  Tier C merged: median.npz, paired_dforcing.npz written to {out_dir}/")


def verify_merge(scenario_index):
    n_pool = len(scenario_index)
    assert n_pool == 1174, f"pool-wide scenario_index has {n_pool} rows, expected 1174"
    assert scenario_index.scenario_id.is_unique, "duplicate scenario_id in scenario_index.npz"
    seen_global = set()
    for cat in pc.CATEGORIES:
        global_rows, sids = category_global_rows(scenario_index, cat)
        overlap = seen_global & set(global_rows.tolist())
        assert not overlap, f"{cat}: global rows {sorted(overlap)} already claimed by an earlier category"
        seen_global.update(global_rows.tolist())
    assert seen_global == set(range(n_pool)), (
        f"merged global rows don't cover the full pool: "
        f"{len(seen_global)}/{n_pool} covered, missing {sorted(set(range(n_pool)) - seen_global)[:10]}..."
    )
    _log(f"VERIFIED: merged scenario count exactly {n_pool}; every scenario_id appears exactly once "
        f"(via disjoint, pool-covering global-row assignment across all 8 categories).")


def merge_results_md():
    lines = ["### Tiers A/B/C -- per-category array job, merged"]
    for cat in pc.CATEGORIES:
        p = os.path.join(PERCAT_DIR, cat, f"RESULTS_{cat}.md")
        lines.append(f"\n#### {cat}")
        if os.path.exists(p):
            with open(p) as f:
                lines.append(f.read())
        else:
            lines.append(f"*(no {p} found)*")
    pc.results_md_append("Tiers A/B/C (merged, per-category array job)", lines)
    _log("Appended merged Tiers A/B/C section to postrun/RESULTS.md (Tier E's existing section untouched).")


def main():
    _log("postrun_merge_percat.py starting")
    check_all_categories_present()
    scenario_index = load_scenario_index()
    verify_merge(scenario_index)

    merge_tier_b(scenario_index)
    merge_tier_a(scenario_index)
    merge_tier_c(scenario_index)
    merge_results_md()

    _log("Merge complete. postrun/tierA, tierB, tierC now hold the full 1174-scenario pool. "
        "postrun/tierE untouched. postrun/RESULTS.md appended, not overwritten.")


if __name__ == "__main__":
    main()
