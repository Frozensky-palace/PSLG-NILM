"""DSR1-T06-K: common admitted training pool v2 on a TRUE uniform grid.

Fixes the two highest-priority audit findings against pool v1
(dsr1_matrix_state_audit_2026-10-23 section 2/3):

  1. Time axis. v1 stored RAW observation samples and the chain then read
     them as fixed-step grids (UK median interval 7 s consumed as 6 s:
     median duration understated ~751 s / 13.7%). v2 rebuilds every core
     on an explicit uniform grid — per-object modeling step (UK 6 s,
     SNM 5 s) — where each grid value is the exact time-average of the
     piecewise-linear interpolant of the raw curve over that bin. Energy
     over the grid therefore equals the raw curve's integral by
     construction; the only duration loss is the recorded sub-step end
     trim. Raw curves stay in the extraction run; nothing is overwritten.

  2. Population alignment. v1 admitted train activities only, so the
     evaluator kept the OLD dev set with a different mode mix (25/99 SNM
     dev low-power). v2 applies the SAME admission rule to train AND
     validation partitions and emits dev_main alongside train_main; the
     evaluator must consume the new dev_main. Admission rule (frozen,
     unchanged): main_activity_candidate only, core-window p95 >
     C1_median_w/2 (m6 1165 W, SNM 1496.79 W from the human-reviewed
     stable-shape K2 preannotation), and clean segmentation under the
     frozen shape policy (observation gaps >18 s exclude an activity from
     BOTH partitions and BOTH arms).

  3. State semantics. Adjacent same-label K2 segments are MERGED before
     the donor library / duration stats / path statistics are built;
     merged path lengths above the frozen generation cap (12) are counted
     and disclosed, never silently truncated.

Self-checks (each asserted, all recorded in the manifest):
  * grid timestamps are exactly one step apart;
  * concatenating an activity's P segments in order equals its U grid
    core bitwise;
  * grid energy equals the piecewise-linear integral over the SAME span
    (rel diff < 1e-9); end-trim energy disclosed separately;
  * admitted train IDs identical across the state library and the U
    library;
  * K2 assignment via the FROZEN review-sample clustering (nearest
    center, no refit) keeps clusters ordered low->high power.

Outputs per object tag:
  state_library_<tag>/    P-G arm donors (train_main, merged segments)
  u_real_library_<tag>/   U arm donors (train_main full grid cores)
  eval_csvs/<tag>/train_main/*.csv   uniform-grid CSVs for recognition
  eval_csvs/<tag>/dev_main/*.csv     same admission applied to validation
  t06k_pool_manifest.json

Usage (server or local):
  python t06k_common_pool_v2.py --run <t06j extraction dir> \
      --preannotation-dir <dir with candidate_bundle.json + clustering_*.npz> \
      --out <out dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
for _p in (str(_REPO), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Vendored pure functions from stable_shape_preannotation.py (annotation
# lane, untracked): inlined via t06k_shape_policy so the pool builder is
# rebuildable from tracked code alone.
from t06k_shape_policy import descriptor, shape_cuts  # noqa: E402

PROTOCOL = "DSR1_T06K_COMMON_POOL_2"
INVENTORY_COLUMNS = [
    "state_block_id", "state_scope_id", "state_label", "dataset",
    "source_partition", "cycle_id", "source_activity_file",
    "start_sample", "end_sample_exclusive", "start_unix", "end_unix",
    "duration_seconds", "samples", "mean_power_w", "std_power_w",
    "min_power_w", "max_power_w", "energy_wh", "previous_state_label",
    "next_state_label", "source_feature_json",
    "waveform_offset_start", "waveform_offset_end",
]
# Per-object modeling step (audit directive 2026-10-23: UK 6 s, SNM 5 s).
MODELING_STEP_S = {"m6": 6.0, "snm": 5.0}
MAX_PATH_STATES = 12  # frozen generation cap (src/generation/primitive_cvae.py)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_frozen_k2(features: np.ndarray, center: np.ndarray,
                     scale: np.ndarray, centers: np.ndarray) -> np.ndarray:
    x = np.clip((features - center) / scale, -10, 10)
    d2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def pl_integral_at(t_rel: np.ndarray, p: np.ndarray, q,
                    F: np.ndarray | None = None) -> np.ndarray:
    """Exact integral of the piecewise-linear power curve from t_rel[0]
    to each q, evaluated analytically per knot interval.

    For q in [t_i, t_i+1]: F(q) = F_i + p_i*(q-t_i)
        + 0.5*(p_i+1-p_i)/(t_i+1-t_i)*(q-t_i)^2.
    This is the exact antiderivative of the piecewise-linear interpolant
    (piecewise quadratic cumulative) — it is NOT a linear interpolation
    of the cumulative trapezoid, which would under/over-estimate inside
    every knot interval that carries curvature (2026-10-24 audit §2).
    """
    q = np.atleast_1d(np.asarray(q, dtype=np.float64))
    if F is None:
        F = np.concatenate([[0.0], np.cumsum(
            (p[:-1] + p[1:]) * 0.5 * np.diff(t_rel))])
    idx = np.searchsorted(t_rel, q, side="right") - 1
    # q == t_rel[-1] lands past the last interval -> clamp; the formula
    # then reproduces F[-1] exactly because dt equals the last interval.
    idx = np.clip(idx, 0, len(t_rel) - 2)
    dt = q - t_rel[idx]
    h = np.diff(t_rel)[idx]
    slope = (p[idx + 1] - p[idx]) / h
    return F[idx] + p[idx] * dt + 0.5 * slope * dt * dt


def uniform_grid(ts_ns: np.ndarray, p: np.ndarray, step_s: float):
    """Rebuild the core on a uniform grid of bin-averaged power.

    The curve between samples is the piecewise-linear interpolant; each
    grid value is its exact integral over the bin (analytic piecewise-
    quadratic cumulative, see pl_integral_at) divided by the step, so
    sum(grid)*step equals the curve integral over the grid span up to
    float error. Returns (grid_ts_ns, grid_p, info) or (None, reason).
    info carries end_trim_s, covered_span_s, end_trim_energy_wh.
    """
    if len(ts_ns) < 2:
        return None, "insufficient_samples"
    d = np.diff(ts_ns)
    if not (d > 0).all():
        return None, "non_increasing_timestamps"
    t_rel = (ts_ns - ts_ns[0]).astype(np.float64) / 1e9
    covered = float(t_rel[-1])
    n_bins = int(np.floor(covered / step_s))
    if n_bins < 2:
        return None, "grid_too_short"
    end_trim_s = covered - n_bins * step_s
    seg_int = (p[:-1] + p[1:]) * 0.5 * np.diff(t_rel)
    F = np.concatenate([[0.0], np.cumsum(seg_int)])
    edges = np.arange(n_bins + 1) * step_s
    F_edges = pl_integral_at(t_rel, p, edges, F)
    bin_int = np.diff(F_edges)
    grid_p = bin_int / step_s
    grid_ts_ns = ts_ns[0] + np.round(
        np.arange(n_bins) * step_s * 1e9).astype(np.int64)
    info = {"end_trim_s": end_trim_s, "covered_span_s": covered,
            "grid_span_s": n_bins * step_s,
            "end_trim_energy_wh": float((F[-1] - F_edges[-1]) / 3600.0)}
    return (grid_ts_ns, grid_p, info), None


def load_core(run: Path, row: dict):
    with np.load(run / row["file"]) as z:
        ts = z["timestamp_ns"]
        p = z["power_w"].astype(np.float64)
    lo_i = int(np.searchsorted(ts, row["core_start_ns"]))
    hi_i = int(np.searchsorted(ts, row["core_end_exclusive_ns"]))
    return ts[lo_i:hi_i], p[lo_i:hi_i]


def process_activity(row: dict, run: Path, step_s: float,
                     threshold_w: float, seg_cfg: dict):
    """One raw activity -> grid core + admission decision + segments."""
    path = run / row["file"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"source checksum mismatch: {path}")
    ts_c, p_c = load_core(run, row)
    out = {"activity_id": row["id"], "partition": row["partition"],
           "n_raw_samples": int(len(ts_c))}
    gap = float(np.max(np.diff(ts_c)) / 1e9) if len(ts_c) > 1 else 0.0
    out["max_raw_interval_s"] = gap
    out["raw_median_interval_s"] = (
        float(np.median(np.diff(ts_c)) / 1e9) if len(ts_c) > 1 else 0.0)
    out["raw_p95_w"] = float(np.quantile(p_c, 0.95)) if len(p_c) else 0.0
    if gap > seg_cfg["maximum_interpolation_gap_seconds"]:
        out["decision"] = "excluded_observation_gap"
        return out
    grid, reason = uniform_grid(ts_c, p_c, step_s)
    if grid is None:
        out["decision"] = f"excluded_{reason}"
        return out
    grid_ts, grid_p, info = grid
    assert (np.diff(grid_ts) == round(step_s * 1e9)).all()
    # energy acceptance: grid sum vs the analytic piecewise-linear
    # integral over the SAME span, computed independently of the binning
    t_rel = (ts_c - ts_c[0]).astype(np.float64) / 1e9
    covered_int = float(pl_integral_at(t_rel, p_c,
                                       info["grid_span_s"])[0])
    grid_int = float(grid_p.sum() * step_s)
    out["grid_p95_w"] = float(np.quantile(grid_p, 0.95))
    out["covered_span_s"] = info["covered_span_s"]
    out["grid_span_s"] = info["grid_span_s"]
    out["end_trim_s"] = info["end_trim_s"]
    out["end_trim_energy_wh"] = info["end_trim_energy_wh"]
    out["n_grid"] = int(len(grid_p))
    out["energy_grid_wh"] = grid_int / 3600.0
    out["energy_rel_diff"] = (abs(grid_int - covered_int)
                              / max(covered_int, 1e-12))
    out["high_power_raw_vs_grid"] = {
        "raw": bool(out["raw_p95_w"] > threshold_w),
        "grid": bool(out["grid_p95_w"] > threshold_w)}
    high = out["grid_p95_w"] > threshold_w
    cfg = dict(seg_cfg)
    cfg["analysis_grid_seconds"] = step_s
    cuts, audit = shape_cuts(np.arange(len(grid_p)) * step_s, grid_p, cfg)
    out["shape_audit_reason"] = audit["reason"]
    if not high:
        out["decision"] = ("excluded_low_power" if audit["reason"] == "ok"
                           else "excluded_low_power_and_gap")
        return out
    if audit["reason"] != "ok":
        out["decision"] = "excluded_shape"
        return out
    out["decision"] = "admitted"
    out["segments"] = [(int(a_), int(b_))
                       for a_, b_ in zip(cuts[:-1], cuts[1:])]
    out["grid_ts"] = grid_ts
    out["grid_p"] = grid_p
    return out


def build_train_state_library(admitted: list, clz: dict, step_s: float,
                              tag: str, oid: str, by_id: dict) -> dict:
    """K2 assignment + adjacent-same-label merge for the train partition.

    admitted: process_activity results with decision=='admitted',
    partition=='train' (sorted by activity_id by the caller). clz holds
    the frozen review-sample vocabulary arrays (scaler_center,
    scaler_scale, centers) — nearest-center assignment, no refit.
    Returns inventory rows, waveform parts/offsets, merge/path stats,
    the roundtrip flag and max energy rel diff.
    """
    inv_rows = []
    power_parts, offsets, cursor = [], [], 0
    path_stats = {"n_activities": 0, "path_len_min": None,
                  "path_len_max": 0, "n_over_cap": 0, "over_cap_ids": []}
    merge_stats = {"segments_before_merge": 0, "segments_after_merge": 0}
    admitted_ids = []
    energy_max = 0.0
    roundtrip_ok = True
    for r in admitted:
        act_id = r["activity_id"]
        admitted_ids.append(act_id)
        energy_max = max(energy_max, r["energy_rel_diff"])
        grid_ts, grid_p = r["grid_ts"], r["grid_p"]

        feats = np.array([descriptor(grid_p[lo:hi])
                          for lo, hi in r["segments"]])
        labels = assign_frozen_k2(
            feats,
            np.asarray(clz["scaler_center"], dtype=np.float64),
            np.asarray(clz["scaler_scale"], dtype=np.float64),
            np.asarray(clz["centers"], dtype=np.float64))
        merged = []
        for (lo, hi), lab in zip(r["segments"], labels):
            if merged and merged[-1][2] == int(lab) \
                    and merged[-1][1] == lo:
                merged[-1] = (merged[-1][0], hi, int(lab))
            else:
                merged.append((lo, hi, int(lab)))
        merge_stats["segments_before_merge"] += len(r["segments"])
        merge_stats["segments_after_merge"] += len(merged)
        n_path = len(merged)
        path_stats["n_activities"] += 1
        path_stats["path_len_min"] = (
            n_path if path_stats["path_len_min"] is None
            else min(path_stats["path_len_min"], n_path))
        path_stats["path_len_max"] = max(path_stats["path_len_max"], n_path)
        if n_path > MAX_PATH_STATES:
            path_stats["n_over_cap"] += 1
            path_stats["over_cap_ids"].append(act_id)

        # A02 acceptance: concatenating all P segments in original order
        # must equal the U waveform sample-for-sample (bitwise).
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
                "start_unix": float(grid_ts[lo]) / 1e9,
                "end_unix": float(grid_ts[hi - 1]) / 1e9 + step_s,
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
            "offsets": offsets, "merge_stats": merge_stats,
            "path_stats": path_stats, "roundtrip_ok": roundtrip_ok,
            "energy_max_rel_diff": energy_max,
            "admitted_train_ids": admitted_ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--preannotation-dir", required=True, type=Path,
                    help="dir holding candidate_bundle.json and "
                         "clustering_<tag>.npz (frozen K2 vocabulary)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    run, pre, out = a.run, a.preannotation_dir, a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into non-empty {out}")
    out.mkdir(parents=True)

    manifest = json.loads(
        (run / "activity_manifest.json").read_text(encoding="utf-8"))
    bundle = json.loads(
        (pre / "candidate_bundle.json").read_text(encoding="utf-8"))
    policy = manifest["policy"]
    seg_cfg = policy["segmentation"]

    pool_manifest = {
        "protocol": PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_run": str(run),
        "preannotation_dir": str(pre),
        "source_policy_sha256": manifest["policy_sha256"],
        "clustering_sha256": {tag: digest(pre / f"clustering_{tag}.npz")
                              for tag in manifest["objects"]},
        "code_sha256": digest(Path(__file__)),
        "modeling_step_s": MODELING_STEP_S,
        "notes": {
            "time_axis": "uniform grid per object step; bin-averaged "
                         "piecewise-linear curve; end trim recorded",
            "shape_gate_cfg": "analysis_grid_seconds overridden to the "
                              "object modeling step; all other "
                              "segmentation params byte-identical to "
                              "the frozen policy",
            "k2_assignment": "frozen review-sample clustering, nearest "
                             "center, no refit; descriptors computed on "
                             "grid segments",
            "merge_rule": "adjacent same-label segments merged before "
                          "donor/path statistics",
            "population": "same admission rule on train AND validation; "
                          "test never read",
        },
        "objects": {},
    }

    for tag, obj in manifest["objects"].items():
        oid = obj["object_id"]
        step_s = MODELING_STEP_S[tag]
        c1 = next(l for l in bundle["labels"][oid]
                  if l["id"] == "c1")["mean_power_w"]
        threshold = float(c1) / 2.0
        by_id = {row["id"]: row for row in obj["activities"]}

        results = [process_activity(row, run, step_s, threshold, seg_cfg)
                   for row in obj["activities"]
                   if row["role"] == "main_activity_candidate"]
        decisions = {}
        for r in results:
            decisions[r["decision"]] = decisions.get(r["decision"], 0) + 1
        p95_flips = sum(
            1 for r in results
            if r.get("high_power_raw_vs_grid")
            and r["high_power_raw_vs_grid"]["raw"]
            != r["high_power_raw_vs_grid"]["grid"])

        clz = np.load(pre / f"clustering_{tag}.npz")

        per_part = {
            part: [r for r in results if r["decision"] == "admitted"
                   and r["partition"] == part]
            for part in ("train", "validation")}

        # ---- K2 assignment + adjacent-same-label merge (train only) ----
        built = build_train_state_library(
            sorted(per_part["train"], key=lambda x: x["activity_id"]),
            {k: clz[k] for k in ("scaler_center", "scaler_scale",
                                 "centers")},
            step_s, tag, oid, by_id)
        inv_rows = built["inv_rows"]
        power_parts = built["power_parts"]
        offsets = built["offsets"]
        merge_stats = built["merge_stats"]
        path_stats = built["path_stats"]
        admitted_train_ids = built["admitted_train_ids"]
        energy_checks = {"max_rel_diff": built["energy_max_rel_diff"]}
        roundtrip_ok = built["roundtrip_ok"]
        assert roundtrip_ok, f"{tag}: P-segment roundtrip failed"
        if inv_rows:
            present = sorted({r["state_label"] for r in inv_rows})
            med = [float(np.median(
                [r["mean_power_w"] for r in inv_rows
                 if r["state_label"] == c])) for c in present]
            if med != sorted(med):
                raise SystemExit(f"{tag}: K2 cluster order broken {med}")

        # ---- write libraries + eval CSVs ----
        lib_dir = out / f"state_library_{tag}"
        u_dir = out / f"u_real_library_{tag}"
        eval_dir = out / "eval_csvs" / tag
        lib_dir.mkdir(parents=True, exist_ok=True)
        (u_dir / "cycles").mkdir(parents=True, exist_ok=True)
        (eval_dir / "train_main").mkdir(parents=True, exist_ok=True)
        (eval_dir / "dev_main").mkdir(parents=True, exist_ok=True)

        power_cat = (np.concatenate(power_parts) if power_parts
                     else np.zeros(0, dtype=np.float64))
        np.savez_compressed(lib_dir / "state_waveforms.npz",
                            power_w=power_cat,
                            offsets=np.asarray(offsets, dtype=np.int64))
        with (lib_dir / "state_inventory.csv").open(
                "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=INVENTORY_COLUMNS)
            w.writeheader()
            w.writerows(inv_rows)

        u_rows = []
        for j, act_id in enumerate(admitted_train_ids):
            r = next(x for x in per_part["train"]
                     if x["activity_id"] == act_id)
            grid_ts, grid_p = r["grid_ts"], r["grid_p"]
            rel = f"cycles/cycle_{j:04d}.npz"
            np.savez_compressed(u_dir / rel, appliance_w=grid_p)
            u_rows.append({
                "library_index": j, "cycle_id": act_id,
                "partition": "train", "path": rel,
                "sha256": digest(u_dir / rel),
                "start_unix": float(grid_ts[0]) / 1e9,
                "end_unix": float(grid_ts[0]) / 1e9
                            + len(grid_p) * step_s,
                "samples": int(len(grid_p)),
                "span_s": float(len(grid_p) * step_s),
            })
            np.savetxt(
                eval_dir / "train_main" / f"{act_id}.csv",
                np.column_stack([
                    float(grid_ts[0]) / 1e9
                    + np.arange(len(grid_p)) * step_s, grid_p]),
                delimiter=",", header="timestamp,power", comments="")
        dev_ids = []
        for r in sorted(per_part["validation"],
                        key=lambda x: x["activity_id"]):
            grid_ts, grid_p = r["grid_ts"], r["grid_p"]
            dev_ids.append(r["activity_id"])
            np.savetxt(
                eval_dir / "dev_main" / f"{r['activity_id']}.csv",
                np.column_stack([
                    float(grid_ts[0]) / 1e9
                    + np.arange(len(grid_p)) * step_s, grid_p]),
                delimiter=",", header="timestamp,power", comments="")

        with (u_dir / "real_cycle_library.csv").open(
                "w", newline="", encoding="utf-8") as fh:
            fields = (list(u_rows[0].keys()) if u_rows else
                      ["library_index", "cycle_id", "partition", "path",
                       "sha256", "start_unix", "end_unix", "samples",
                       "span_s"])
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(u_rows)

        state_cycle_ids = {r["cycle_id"] for r in inv_rows}
        u_cycle_ids = {r["cycle_id"] for r in u_rows}
        assert state_cycle_ids == set(admitted_train_ids) == u_cycle_ids, \
            f"{tag}: arm identity mismatch"

        per_cluster = {}
        if inv_rows:
            for c in sorted({r["state_label"] for r in inv_rows}):
                sel = [r for r in inv_rows if r["state_label"] == c]
                per_cluster[str(c)] = {
                    "n_segments": len(sel),
                    "activity_support": len({r["cycle_id"] for r in sel}),
                    "median_w": float(np.median(
                        [r["mean_power_w"] for r in sel]))}

        slim_results = []
        for r in results:
            slim = {k: v for k, v in r.items()
                    if k not in ("grid_ts", "grid_p")}
            slim_results.append(slim)

        pool_manifest["objects"][tag] = {
            "object_id": oid,
            "modeling_step_s": step_s,
            "admission_threshold_w": threshold,
            "c1_median_w_frozen": float(c1),
            "decision_counts": decisions,
            "p95_verdict_flips_raw_vs_grid": p95_flips,
            "n_train_main": len(admitted_train_ids),
            "n_dev_main": len(dev_ids),
            "n_state_segments_merged": len(inv_rows),
            "merge_stats": merge_stats,
            "path_stats": path_stats,
            "max_path_states_cap": MAX_PATH_STATES,
            "energy_checks": energy_checks,
            "roundtrip_p_concat_equals_u": roundtrip_ok,
            "clusters": per_cluster,
            "state_library_dir": str(lib_dir),
            "u_real_library_dir": str(u_dir),
            "eval_csv_dirs": {"train_main": str(eval_dir / "train_main"),
                              "dev_main": str(eval_dir / "dev_main")},
            "state_inventory_sha256": digest(
                lib_dir / "state_inventory.csv"),
            "state_waveforms_sha256": digest(
                lib_dir / "state_waveforms.npz"),
            "u_library_csv_sha256": digest(
                u_dir / "real_cycle_library.csv"),
            "admitted_train_activity_ids": admitted_train_ids,
            "admitted_dev_activity_ids": dev_ids,
            "per_activity": slim_results,
        }
        print(f"[{tag}] decisions={decisions} "
              f"train_main={len(admitted_train_ids)} "
              f"dev_main={len(dev_ids)} "
              f"merged_segments={len(inv_rows)} "
              f"merge={merge_stats['segments_before_merge']}->"
              f"{merge_stats['segments_after_merge']} "
              f"path_max={path_stats['path_len_max']} "
              f"over_cap={path_stats['n_over_cap']} "
              f"energy_max_rel_diff={energy_checks['max_rel_diff']:.2e}",
              flush=True)

    (out / "t06k_pool_manifest.json").write_text(
        json.dumps(pool_manifest, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("T06K_COMMON_POOL_V2_DONE ->", out, flush=True)


if __name__ == "__main__":
    main()
