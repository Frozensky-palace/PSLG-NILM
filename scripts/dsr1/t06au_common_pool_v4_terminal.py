"""DSR1-T06-AU: pool v4 — terminal low-state exception rebuild.

Protocol identity: ``DSR1_TERMINAL_LOW_60S_20261026`` (frozen rule doc
docs/dataset_simulation/TERMINAL_LOW_RULE_2026-10-26.md, author ruling
2026-10-26: accept the 60 s rule + 164 coverage, register nine instances;
GPU start stays gated on the real human-review precondition).

Non-overwriting: builds a NEW pool directory. pool-v3, models, annotation
history and all downstream results are read-only inputs.

Frozen rule (applied uniformly to train AND dev of both objects, no ID
whitelist; test never read): consider only the LAST merged segment of an
admitted activity, only if it is state 1. Take the maximal suffix of grid
cells strictly below the object's FROZEN admission threshold — consumed
verbatim from the pool-v3 manifest field ``admission_threshold_w`` (no
re-estimation, no second halving). The rule fires iff
  * the suffix does not cover the whole segment,
  * grid support duration ``n_cells * step_s >= 60``,
  * tail p95 < threshold,
  * frozen-K2 label of the new tail == 0 and of the truncated high part
    == 1,
  * the truncated part still clears the original 90 s stability gate.
The new boundary is the first cell of the suffix (real grid coordinates);
start edges, internal boundaries and the 90 s internal rule are untouched.

Calibration baked in (hard-fails before any v4 byte is written):
  1. the UNMODIFIED t06k_common_pool_v2 builder was run locally on the
     fetched t06j extraction tree (hash-verified round trip) and
     reproduced the shipped pool-v3 exactly — every file content-identical
     (LF-normalized for np.savetxt outputs and array-identical for npz;
     Windows text-mode newlines and savez zip timestamps are the only
     serialization differences); state_inventory.csv and
     real_cycle_library.csv matched byte-for-byte;
  2. this builder re-derives every train segmentation from raw and asserts
     per-segment equality with the shipped inventory before applying the
     rule (521/521 zero-mismatch gate).

Usage (local, CPU):
  PYTHONHASHSEED=0 ./.venv/Scripts/python.exe -m scripts.dsr1.t06au_common_pool_v4_terminal \
      --run <t06j extraction dir> --pool-v3 <pool v3 dir> \
      --t06j-manifest <t06j>/activity_manifest.json \
      --vocab-dir <t06k-k2-vocab> --mode replica --out <dir>
  PYTHONHASHSEED=0 ./.venv/Scripts/python.exe -m scripts.dsr1.t06au_common_pool_v4_terminal \
      ... --mode terminal --out <new pool dir> \
      --acceptance-out <json> [--crosscheck-json <review terminal_diff json>]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
for _p in (str(_REPO), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t06k_common_pool_v2 import (  # noqa: E402
    INVENTORY_COLUMNS, MAX_PATH_STATES, MODELING_STEP_S, assign_frozen_k2,
    digest, process_activity)
from t06k_shape_policy import descriptor, shape_cuts  # noqa: E402

PROTOCOL = "DSR1_TERMINAL_LOW_60S_20261026"
BASE_PROTOCOL = "DSR1_T06K_COMMON_POOL_2"
D_MIN_S = 60.0
MIN_SHAPE_S = 90.0  # original internal stability gate (frozen policy)
# Author-corrected expectations (independent_review_20261026); asserted
# when --crosscheck-json is absent, cross-checked when present.
EXPECTED = {
    "m6": {"n_fired": 164, "n_dev_fired": 0,
           "threshold_w": 1165.0,
           "mean_power_scale_v3": 2353.073438805347,
           "mean_power_scale_v4": 2352.6931567143256,
           "buckets_v3": [88, 120, 160, 184, 200, 584],
           "buckets_v4": [88, 112, 144, 184, 200, 584]},
    "snm": {"n_fired": 0, "n_dev_fired": 0,
            "threshold_w": 1496.7914999999998},
}
# LengthBucketizer.fit arithmetic (src/generation/full_cycle_cvae.py
# BUCKET_MULTIPLE=8, n_buckets=6) replicated for the CPU check.
BUCKET_MULTIPLE = 8
N_BUCKETS = 6


def bucket_boundaries(lengths: np.ndarray) -> list[int]:
    quantiles = np.quantile(np.asarray(lengths, dtype=np.int64),
                            np.linspace(0.0, 1.0, N_BUCKETS + 1))
    return sorted({int(np.ceil((q + 7) / BUCKET_MULTIPLE) * BUCKET_MULTIPLE)
                   for q in quantiles[1:]})


def cuts_to_merged(cuts, grid_p, clz):
    segs = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]
    feats = np.array([descriptor(grid_p[lo:hi]) for lo, hi in segs])
    labels = assign_frozen_k2(
        feats,
        np.asarray(clz["scaler_center"], dtype=np.float64),
        np.asarray(clz["scaler_scale"], dtype=np.float64),
        np.asarray(clz["centers"], dtype=np.float64))
    merged = []
    for (lo, hi), lab in zip(segs, labels):
        if merged and merged[-1][2] == int(lab) and merged[-1][1] == lo:
            merged[-1] = (merged[-1][0], hi, int(lab))
        else:
            merged.append((lo, hi, int(lab)))
    return merged


def terminal_split(cycle_id: str, grid: np.ndarray, merged, thr: float,
                   step_s: float, clz: dict) -> tuple | None:
    """Evaluate the frozen terminal rule on one activity's merged path.

    Returns (boundary, record) when it fires, else (None, reject_record).
    """
    lo, hi, lab = merged[-1]
    if lab != 1:
        return None, {"cycle_id": cycle_id, "rejected": "last_not_high"}
    below = grid[lo:hi] < thr
    k = hi
    while k > lo and below[k - 1 - lo]:
        k -= 1
    n_tail = hi - k
    if n_tail == 0:
        return None, {"cycle_id": cycle_id,
                      "rejected": "no_low_suffix"}
    if n_tail == hi - lo:
        return None, {"cycle_id": cycle_id,
                      "rejected": "suffix_covers_whole_segment"}
    if n_tail * step_s < D_MIN_S:
        return None, {"cycle_id": cycle_id, "rejected": "below_d_min_60s",
                      "tail_grid_seconds": float(n_tail * step_s)}
    tail = grid[k:hi]
    p95 = float(np.quantile(tail, 0.95))
    if not p95 < thr:
        return None, {"cycle_id": cycle_id, "rejected": "p95_guard",
                      "tail_p95_w": p95}
    tail_lab = int(assign_frozen_k2(
        np.array([descriptor(tail)]),
        np.asarray(clz["scaler_center"], dtype=np.float64),
        np.asarray(clz["scaler_scale"], dtype=np.float64),
        np.asarray(clz["centers"], dtype=np.float64))[0])
    if tail_lab != 0:
        return None, {"cycle_id": cycle_id, "rejected": "tail_k2_not_low",
                      "tail_k2": tail_lab}
    trunc = grid[lo:k]
    trunc_lab = int(assign_frozen_k2(
        np.array([descriptor(trunc)]),
        np.asarray(clz["scaler_center"], dtype=np.float64),
        np.asarray(clz["scaler_scale"], dtype=np.float64),
        np.asarray(clz["centers"], dtype=np.float64))[0])
    if trunc_lab != 1:
        return None, {"cycle_id": cycle_id,
                      "rejected": "truncated_high_k2_not_state1",
                      "trunc_k2": trunc_lab}
    if (k - lo) * step_s < MIN_SHAPE_S:
        return None, {"cycle_id": cycle_id,
                      "rejected": "truncated_below_original_min_shape",
                      "trunc_grid_seconds": float((k - lo) * step_s)}
    rec = {"cycle_id": cycle_id, "boundary_sample": int(k),
           "tail_cells": int(n_tail),
           "tail_grid_seconds": float(n_tail * step_s),
           "tail_p95_w": p95,
           "tail_median_w": float(np.median(tail)),
           "tail_max_w": float(tail.max()),
           "trunc_cells": int(k - lo),
           "trunc_grid_seconds": float((k - lo) * step_s),
           "tail_k2": tail_lab, "trunc_k2": trunc_lab,
           "path_len_before": len(merged),
           "path_len_after": len(merged) + 1}
    return (lo, k, hi), rec


def build_rows(train_ids, merged_by_id, grids, grid_ts, by_id,
               tag: str, oid: str, step_s: float):
    """Inventory rows + waveform parts, formulas byte-identical to
    t06k_common_pool_v2.build_train_state_library (labels taken as given —
    K2 is assigned by the frozen pipeline on shape_cuts segments; the
    terminal rule assigns K2 only to the two spans it creates)."""
    inv_rows, power_parts, offsets = [], [], []
    cursor = 0
    path_stats = {"n_activities": 0, "path_len_min": None,
                  "path_len_max": 0, "n_over_cap": 0, "over_cap_ids": []}
    roundtrip_ok = True
    for act_id in train_ids:
        grid_ts_a, grid_p = grid_ts[act_id], grids[act_id]
        merged = merged_by_id[act_id]
        path_stats["n_activities"] += 1
        n_path = len(merged)
        path_stats["path_len_min"] = (
            n_path if path_stats["path_len_min"] is None
            else min(path_stats["path_len_min"], n_path))
        path_stats["path_len_max"] = max(path_stats["path_len_max"], n_path)
        if n_path > MAX_PATH_STATES:
            path_stats["n_over_cap"] += 1
            path_stats["over_cap_ids"].append(act_id)
        cat = np.concatenate([grid_p[lo:hi] for lo, hi, _ in merged])
        if len(cat) != len(grid_p) or not np.array_equal(cat, grid_p):
            roundtrip_ok = False
        for lo, hi, lab in merged:
            wave = grid_p[lo:hi]
            power_parts.append(wave)
            offsets.append(cursor)
            cursor += len(wave)
            inv_rows.append({
                "state_block_id": int(len(inv_rows)),
                "state_scope_id": f"dsr1_t06k_{tag}_k2:state_{lab}",
                "state_label": int(lab),
                "dataset": oid,
                "source_partition": "train",
                "cycle_id": act_id,
                "source_activity_file": by_id[act_id]["file"],
                "start_sample": int(lo),
                "end_sample_exclusive": int(hi),
                "start_unix": float(grid_ts_a[lo]) / 1e9,
                "end_unix": float(grid_ts_a[hi - 1]) / 1e9 + step_s,
                "duration_seconds": float(len(wave) * step_s),
                "samples": int(len(wave)),
                "mean_power_w": float(wave.mean()),
                "std_power_w": float(wave.std()),
                "min_power_w": float(wave.min()),
                "max_power_w": float(wave.max()),
                "energy_wh": float(wave.sum() * step_s / 3600.0),
                "previous_state_label": "",
                "next_state_label": "",
                "source_feature_json": json.dumps(
                    [float(v) for v in descriptor(wave)]),
                "waveform_offset_start": int(offsets[-1]),
                "waveform_offset_end": int(offsets[-1] + len(wave)),
            })
    return {"inv_rows": inv_rows, "power_parts": power_parts,
            "offsets": offsets, "path_stats": path_stats,
            "roundtrip_ok": roundtrip_ok}


def path_table(merged_all):
    first, trans, lens = Counter(), Counter(), Counter()
    for merged in merged_all:
        first[merged[0][2]] += 1
        lens[len(merged)] += 1
        for a, b in zip(merged[:-1], merged[1:]):
            trans[(a[2], b[2])] += 1
    return first, trans, lens


def copy_tree_verbatim(src: Path, dst: Path) -> int:
    """Pure copy (no mirror semantics); per-file hash verified on both
    sides after the copy."""
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_dir():
            continue
        rel = p.relative_to(src)
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
        if digest(p) != digest(q):
            q.unlink()
            raise SystemExit(f"copy hash mismatch: {rel}")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path,
                    help="t06j extraction dir (raw cores, hash-checked)")
    ap.add_argument("--pool-v3", required=True, type=Path)
    ap.add_argument("--t06j-manifest", required=True, type=Path)
    ap.add_argument("--vocab-dir", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=("replica", "terminal"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--acceptance-out", type=Path)
    ap.add_argument("--crosscheck-json", type=Path,
                    help="independent_review terminal_diff_pool_v3.json")
    a = ap.parse_args()
    run, v3dir, out = a.run, a.pool_v3, a.out

    v3man = json.loads(
        (v3dir / "t06k_pool_manifest.json").read_text(encoding="utf-8"))
    assert v3man["protocol"] == BASE_PROTOCOL
    v3_sha = digest(v3dir / "t06k_pool_manifest.json")
    t06j = json.loads(a.t06j_manifest.read_text(encoding="utf-8"))
    assert v3man["source_policy_sha256"] == t06j["policy_sha256"], \
        "frozen policy mismatch"
    seg_cfg = t06j["policy"]["segmentation"]
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty {out}")
    out.mkdir(parents=True)
    if a.mode == "replica":
        (out / "state_library_m6").mkdir(parents=True)
        (out / "state_library_snm").mkdir(parents=True)

    xc = json.loads(a.crosscheck_json.read_text(encoding="utf-8")) \
        if a.crosscheck_json else None
    acceptance: dict = {"protocol": PROTOCOL, "mode": a.mode,
                        "pool_v3_manifest_sha256": v3_sha,
                        "code_sha256": digest(Path(__file__)),
                        "objects": {}}

    for tag in ("m6", "snm"):
        o3 = v3man["objects"][tag]
        oid = o3["object_id"]
        step_s = MODELING_STEP_S[tag]
        thr = float(o3["admission_threshold_w"])  # frozen field, verbatim
        exp = EXPECTED[tag]
        assert thr == exp["threshold_w"], \
            f"{tag}: threshold drifted from the frozen-rule expectation"
        clz_path = a.vocab_dir / f"clustering_{tag}.npz"
        assert digest(clz_path) == v3man["clustering_sha256"][tag], \
            f"{tag}: vocabulary mismatch"
        with np.load(clz_path) as z:
            clz = {k: z[k] for k in ("scaler_center", "scaler_scale",
                                     "centers")}
        by_id = {row["id"]: row for row in t06j["objects"][tag]["activities"]}

        # ---- raw re-derivation (imported t06k code path) ----
        results = [process_activity(row, run, step_s, thr, seg_cfg)
                   for row in t06j["objects"][tag]["activities"]
                   if row["role"] == "main_activity_candidate"]
        decisions = Counter(r["decision"] for r in results)
        assert dict(decisions) == o3["decision_counts"], \
            f"{tag}: admission decisions drifted from pool-v3"
        per_part = {part: [r for r in results if r["decision"] == "admitted"
                           and r["partition"] == part]
                    for part in ("train", "validation")}
        train_ids = sorted(r["activity_id"] for r in per_part["train"])
        assert train_ids == sorted(o3["admitted_train_activity_ids"])
        grids = {r["activity_id"]: r["grid_p"] for r in per_part["train"]}
        grid_ts = {r["activity_id"]: r["grid_ts"] for r in per_part["train"]}
        energy_max = max(r["energy_rel_diff"] for r in per_part["train"])

        # ---- baseline gate: rebuilt == shipped inventory ----
        shipped: dict[str, list[dict]] = {}
        with (v3dir / f"state_library_{tag}"
              / "state_inventory.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                shipped.setdefault(row["cycle_id"], []).append(row)
        base_merged = {}
        mismatches = 0
        for cid in train_ids:
            cfg = dict(seg_cfg)
            cfg["analysis_grid_seconds"] = step_s
            cuts, audit = shape_cuts(
                np.arange(len(grids[cid])) * step_s, grids[cid], cfg)
            assert audit["reason"] == "ok", f"{tag}/{cid}: {audit}"
            m = cuts_to_merged(cuts, grids[cid], clz)
            base_merged[cid] = m
            ship = shipped[cid]
            if len(ship) != len(m):
                mismatches += 1
                continue
            for row, (lo, hi, lab) in zip(ship, m):
                if (int(row["start_sample"]) != lo
                        or int(row["end_sample_exclusive"]) != hi
                        or int(row["state_label"]) != lab):
                    mismatches += 1
        assert mismatches == 0, \
            f"{tag}: baseline gate failed, {mismatches} activities"

        # ---- apply the frozen terminal rule (terminal mode only;
        # replica mode reproduces pool-v3 with the rule disabled) ----
        fired, rejected, new_merged = {}, [], {}
        if a.mode == "terminal":
            for cid in train_ids:
                rec = terminal_split(cid, grids[cid], base_merged[cid],
                                     thr, step_s, clz)
                if rec[0] is None:
                    rejected.append(rec[1])
                else:
                    lo, k, hi = rec[0]
                    fired[cid] = rec[1]
                    new_merged[cid] = base_merged[cid][:-1] + [
                        (lo, k, 1), (k, hi, 0)]
        new_merged.update(
            {c: base_merged[c] for c in train_ids if c not in new_merged})
        if xc is not None:
            xc_ids = set(xc["objects"][tag]["global_delta_d60"]
                         ["fired_cycle_ids"])
            assert set(fired) == xc_ids, \
                f"{tag}: fired set diverges from independent review"
        if a.mode == "terminal":
            assert len(fired) == exp["n_fired"], \
                f"{tag}: fired {len(fired)} != frozen expectation"
        dev_fired = []
        for r in sorted(per_part["validation"],
                        key=lambda x: x["activity_id"]):
            cfg = dict(seg_cfg)
            cfg["analysis_grid_seconds"] = step_s
            cuts, audit = shape_cuts(
                np.arange(len(r["grid_p"])) * step_s, r["grid_p"], cfg)
            if audit["reason"] != "ok":
                continue
            m = cuts_to_merged(cuts, r["grid_p"], clz)
            rec = terminal_split(r["activity_id"], r["grid_p"], m,
                                 thr, step_s, clz)
            if rec[0] is not None:
                dev_fired.append(rec[1])
            elif rec[1].get("rejected") not in ("last_not_high",
                                                "no_low_suffix",
                                                "suffix_covers_whole_segment",
                                                "below_d_min_60s"):
                dev_fired.append(rec[1])
        if a.mode == "terminal":
            assert len(dev_fired) == exp["n_dev_fired"], \
                f"{tag}: dev fired {len(dev_fired)} != frozen expectation"

        # ---- build libraries ----
        built = build_rows(train_ids, new_merged, grids, grid_ts, by_id,
                           tag, oid, step_s)
        assert built["roundtrip_ok"], f"{tag}: P roundtrip failed"
        power_cat = np.concatenate(built["power_parts"])
        v3npz = np.load(v3dir / f"state_library_{tag}"
                        / "state_waveforms.npz")
        assert np.array_equal(power_cat, v3npz["power_w"]), \
            f"{tag}: waveform concatenation diverges from pool-v3"

        # ---- descriptive stats ----
        lengths_old = np.array([hi - lo for c in train_ids
                                for lo, hi, _ in base_merged[c]])
        lengths_new = np.array([hi - lo for c in train_ids
                                for lo, hi, _ in new_merged[c]])
        mean_scale_old = float(np.quantile(
            [w.mean() for w in
             (grids[c][lo:hi] for c in train_ids
              for lo, hi, _ in base_merged[c])], 0.95))
        mean_scale_new = float(np.quantile(
            [w.mean() for w in built["power_parts"]], 0.95))
        old_first, old_trans, old_lens = path_table(
            [base_merged[c] for c in train_ids])
        new_first, new_trans, new_lens = path_table(
            [new_merged[c] for c in train_ids])
        if "buckets_v3" in exp:
            assert bucket_boundaries(lengths_old) == exp["buckets_v3"]
            assert abs(mean_scale_old
                       - exp["mean_power_scale_v3"]) < 1e-9
            if a.mode == "terminal":
                assert bucket_boundaries(lengths_new) == exp["buckets_v4"]
                assert abs(mean_scale_new
                           - exp["mean_power_scale_v4"]) < 1e-9
        per_cluster = {}
        for c in sorted({r["state_label"] for r in built["inv_rows"]}):
            sel = [r for r in built["inv_rows"]
                   if r["state_label"] == c]
            per_cluster[str(c)] = {
                "n_segments": len(sel),
                "activity_support": len({r["cycle_id"] for r in sel}),
                "median_w": float(np.median(
                    [r["mean_power_w"] for r in sel]))}

        obj_acc = {
            "n_train": len(train_ids),
            "n_dev": len(o3["admitted_dev_activity_ids"]),
            "baseline_gate_mismatches": 0,
            "admission_threshold_w_consumed": thr,
            "fired_train": sorted(fired),
            "n_fired_train": len(fired),
            "fired_records": [fired[c] for c in sorted(fired)],
            "rejected_near_misses": [
                r for r in rejected if r.get("rejected")
                not in ("last_not_high", "no_low_suffix")],
            "n_rejected_near_misses": len([
                r for r in rejected if r.get("rejected")
                not in ("last_not_high", "no_low_suffix")]),
            "dev_scan": {"n": len(o3["admitted_dev_activity_ids"]),
                         "fired": dev_fired},
            "n_segments": {"v3": len(v3npz["offsets"]),
                           "v4": len(built["inv_rows"])},
            "power_waveform_concat_bitwise_equal_v3": True,
            "path_stats": built["path_stats"],
            "first_state": {"v3": dict(old_first), "v4": dict(new_first)},
            "transitions": {
                "v3": {f"{x}->{y}": n for (x, y), n
                       in sorted(old_trans.items())},
                "v4": {f"{x}->{y}": n for (x, y), n
                       in sorted(new_trans.items())}},
            "path_len_hist": {
                "v3": {str(k): v for k, v in sorted(old_lens.items())},
                "v4": {str(k): v for k, v in sorted(new_lens.items())}},
            "length_bucket_boundaries": {
                "v3": bucket_boundaries(lengths_old),
                "v4": bucket_boundaries(lengths_new)},
            "mean_power_scale": {"v3": mean_scale_old,
                                 "v4": mean_scale_new},
            "clusters_v4": per_cluster,
            "energy_max_rel_diff_grid": energy_max,
        }
        # tail accounting per fired activity (grid support endpoint and
        # raw end-trim energy recorded separately, frozen rule §1.5)
        v3pa = {p["activity_id"]: p for p in o3["per_activity"]}
        u_rows = {}
        with (v3dir / f"u_real_library_{tag}"
              / "real_cycle_library.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                u_rows[row["cycle_id"]] = row
        tails_acc = []
        for cid in sorted(fired):
            f = fired[cid]
            pa = v3pa[cid]
            grid = grids[cid]
            lo, hi, _ = base_merged[cid][-1]
            k = f["boundary_sample"]
            e_old = float(grid[lo:hi].sum())
            e_new = float(grid[lo:k].sum()) + float(grid[k:hi].sum())
            tails_acc.append({
                **f,
                "boundary_unix": (float(u_rows[cid]["start_unix"])
                                  + f["boundary_sample"] * step_s),
                "grid_support_end_unix": float(u_rows[cid]["end_unix"]),
                "end_trim_s_v3": pa["end_trim_s"],
                "end_trim_energy_wh_v3": pa["end_trim_energy_wh"],
                "energy_split_rel_diff": abs(e_new - e_old)
                                         / max(abs(e_old), 1e-12),
            })
        obj_acc["fired_records_with_tail_accounting"] = tails_acc
        acceptance["objects"][tag] = obj_acc

        # ---- write / verify artifacts ----
        if a.mode == "replica":
            lib = out / f"state_library_{tag}"
            np.savez_compressed(lib / "state_waveforms.npz",
                                power_w=power_cat,
                                offsets=np.asarray(built["offsets"],
                                                   dtype=np.int64))
            with (lib / "state_inventory.csv").open(
                    "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=INVENTORY_COLUMNS)
                w.writeheader()
                w.writerows(built["inv_rows"])
            print(f"[{tag}] replica written: rows={len(built['inv_rows'])}",
                  flush=True)
            continue

        # terminal mode — SNM must be identical to v3 (0 fires): verify by
        # content then copy the v3 files verbatim (byte-level no-change).
        if len(fired) == 0:
            assert (len(built["inv_rows"]) == len(v3npz["offsets"]))
            (out / f"state_library_{tag}").mkdir(parents=True,
                                                 exist_ok=True)
            shutil.copy2(
                v3dir / f"state_library_{tag}" / "state_inventory.csv",
                out / f"state_library_{tag}" / "state_inventory.csv")
            shutil.copy2(
                v3dir / f"state_library_{tag}" / "state_waveforms.npz",
                out / f"state_library_{tag}" / "state_waveforms.npz")
            inv_sha = digest(
                v3dir / f"state_library_{tag}" / "state_inventory.csv")
            wav_sha = digest(
                v3dir / f"state_library_{tag}" / "state_waveforms.npz")
            assert inv_sha == o3["state_inventory_sha256"]
            assert wav_sha == o3["state_waveforms_sha256"]
            obj_acc["artifact_mode"] = "copied_verbatim_byte_identical_v3"
        else:
            lib = out / f"state_library_{tag}"
            lib.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(lib / "state_waveforms.npz",
                                power_w=power_cat,
                                offsets=np.asarray(built["offsets"],
                                                   dtype=np.int64))
            with (lib / "state_inventory.csv").open(
                    "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=INVENTORY_COLUMNS)
                w.writeheader()
                w.writerows(built["inv_rows"])
            inv_sha = digest(lib / "state_inventory.csv")
            wav_sha = digest(lib / "state_waveforms.npz")
            obj_acc["artifact_mode"] = "rebuilt_with_terminal_rule"

        # ---- U + eval verbatim copies with hash verification ----
        n_u = copy_tree_verbatim(v3dir / f"u_real_library_{tag}",
                                 out / f"u_real_library_{tag}")
        n_ev = copy_tree_verbatim(v3dir / "eval_csvs" / tag,
                                  out / "eval_csvs" / tag)
        u_csv_sha = digest(out / f"u_real_library_{tag}"
                           / "real_cycle_library.csv")
        assert u_csv_sha == o3["u_library_csv_sha256"]

        # ---- manifest ----
        obj_manifest = {
            "object_id": oid,
            "modeling_step_s": step_s,
            "admission_threshold_w": thr,
            "c1_median_w_frozen": o3["c1_median_w_frozen"],
            "decision_counts": o3["decision_counts"],
            "p95_verdict_flips_raw_vs_grid":
                o3["p95_verdict_flips_raw_vs_grid"],
            "n_train_main": o3["n_train_main"],
            "n_dev_main": o3["n_dev_main"],
            "n_state_segments_merged": len(built["inv_rows"]),
            "merge_stats": {
                "segments_before_merge":
                    o3["merge_stats"]["segments_before_merge"],
                "segments_after_merge": len(built["inv_rows"]),
                "terminal_exception_insertions": len(fired)},
            "path_stats": built["path_stats"],
            "max_path_states_cap": MAX_PATH_STATES,
            "energy_checks": {"max_rel_diff": energy_max},
            "roundtrip_p_concat_equals_u": built["roundtrip_ok"],
            "clusters": per_cluster,
            "state_library_dir": str(out / f"state_library_{tag}"),
            "u_real_library_dir": str(out / f"u_real_library_{tag}"),
            "eval_csv_dirs": {
                "train_main": str(out / "eval_csvs" / tag / "train_main"),
                "dev_main": str(out / "eval_csvs" / tag / "dev_main")},
            "state_inventory_sha256": inv_sha,
            "state_waveforms_sha256": wav_sha,
            "u_library_csv_sha256": u_csv_sha,
            "admitted_train_activity_ids":
                o3["admitted_train_activity_ids"],
            "admitted_dev_activity_ids": o3["admitted_dev_activity_ids"],
            "per_activity": o3["per_activity"],
            "terminal_revision": {
                "rule_protocol": PROTOCOL,
                "d_min_s": D_MIN_S,
                "threshold_source": "pool-v3 manifest "
                                    "admission_threshold_w (verbatim)",
                "applied_to": "train and dev, uniform, no id whitelist",
                "fired_train_ids": sorted(fired),
                "fired_train_boundary_sample":
                    {c: fired[c]["boundary_sample"] for c in sorted(fired)},
                "fired_dev_ids": [r["cycle_id"] for r in dev_fired],
                "conditions_guard_counts": {
                    "tail_k2_state0": sum(
                        1 for f in fired.values()
                        if f["tail_k2"] == 0),
                    "trunc_k2_state1": sum(
                        1 for f in fired.values()
                        if f["trunc_k2"] == 1),
                    "tail_p95_below_threshold": sum(
                        1 for f in fired.values()
                        if f["tail_p95_w"] < thr),
                    "tail_ge_60s": sum(
                        1 for f in fired.values()
                        if f["tail_grid_seconds"] >= D_MIN_S),
                    "trunc_ge_90s": sum(
                        1 for f in fired.values()
                        if f["trunc_grid_seconds"] >= MIN_SHAPE_S)},
            },
        }
        acceptance["objects"][tag]["files_copied"] = {
            "u_real_library": n_u, "eval_csvs": n_ev}

        # stash for manifest writing after both objects
        _write_obj_manifest(out, tag, obj_manifest)
        print(f"[{tag}] terminal rows={len(built['inv_rows'])} "
              f"fired={len(fired)} dev_fired={len(dev_fired)}",
              flush=True)

    if a.mode != "terminal":
        print("T06AU_REPLICA_DONE ->", out, flush=True)
        return

    # ---- assemble the pool manifest ----
    manifest = {
        "protocol": PROTOCOL,
        "base_protocol": BASE_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "derived_from": {
            "pool_v3_manifest_sha256": v3_sha,
            "note": "non-overwriting rebuild; pool-v3 and all downstream "
                    "results under the old identity remain in place"},
        "source_run": v3man["source_run"],
        "preannotation_dir": v3man["preannotation_dir"],
        "source_policy_sha256": v3man["source_policy_sha256"],
        "clustering_sha256": v3man["clustering_sha256"],
        "code_sha256": digest(Path(__file__)),
        "modeling_step_s": MODELING_STEP_S,
        "notes": {
            "terminal_rule": "last merged segment only, state 1 only; "
                             "maximal suffix strictly below the frozen "
                             "admission threshold; 60 s grid-support "
                             "minimum; p95 and frozen-K2 guards; boundary "
                             "at the suffix start (real grid coords); "
                             "engineering continuity convention, not a "
                             "validated physical threshold",
            "calibration": "unmodified t06k builder reproduced pool-v3 on "
                           "this machine (content-identical; CSV LF-normal "
                           "and npz zip timestamps are the only "
                           "serialization differences) before this rebuild",
            "waveform_concat": "power_w is the ordered grid concatenation "
                               "and is bitwise-identical to pool-v3 for "
                               "both objects; only offsets and inventory "
                               "rows change where the rule fired",
            "snm_zero_fires": "SNM train/dev fired 0; its library files "
                              "are byte-identical copies of pool-v3",
        },
        "objects": {tag: json.loads(
            (out / "_manifest_objects" / f"{tag}.json")
            .read_text(encoding="utf-8")) for tag in ("m6", "snm")},
    }
    (out / "t06k_pool_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1),
        encoding="utf-8")
    shutil.rmtree(out / "_manifest_objects")
    if a.acceptance_out:
        a.acceptance_out.parent.mkdir(parents=True, exist_ok=True)
        a.acceptance_out.write_text(
            json.dumps(acceptance, ensure_ascii=False, indent=1),
            encoding="utf-8")
    print("T06AU_TERMINAL_DONE ->", out, flush=True)


def _write_obj_manifest(out: Path, tag: str, obj: dict) -> None:
    d = out / "_manifest_objects"
    d.mkdir(exist_ok=True)
    (d / f"{tag}.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
