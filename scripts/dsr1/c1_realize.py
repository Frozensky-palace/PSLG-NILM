#!/usr/bin/env python
"""C1: realize the frozen shared requests with R, P-G and U.

Freeze manifest: config/dataset_simulation/c1_generation_freeze_2026-10-30.json
(written before this ran; every hash below is re-checked against it).

Arms (same request IDs, same order of iteration):
  R   replay - the request's own donor waveform slices concatenated. No model,
      no decode, no clip: this is the training-free reference. Because the
      state library recomposes to the source grid exactly (R closure), the R
      output of a request equals that support activity's grid waveform.
  PG  request-conditioned primitive composition: one frozen
      PrimitiveComposer._decode_primitive call per state run, conditioned on
      (length, mean, energy, peak, state label) of that run's donor.
  U   request-conditioned full-cycle CVAE sample: one waveform conditioned on
      the pooled (length, mean, energy, peak) of the whole donor, decoded
      through the identical arithmetic as full_cycle_cvae.sample_cvae and
      then multiplied by the checkpoint's power_scale.

U cannot express a multi-run path by construction; that is a property of the
arm, measured here, not an assumption. Nothing is re-rolled: a per-request
gate (finite, max>0) gets up to MAX_ATTEMPTS closed-form seeds, and a final
failure is recorded and kept in the denominator.

Usage:
  python scripts/dsr1/c1_realize.py --limit 8      # engineering check only
  python scripts/dsr1/c1_realize.py                # full 600-request batch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "scripts/dsr1")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.generation.full_cycle_cvae import (  # noqa: E402
    ConditionalWaveformCVAE,
    LengthBucketizer,
    condition_vector,
    sample_cvae,
)
from src.generation.primitive_cvae import (  # noqa: E402
    PrimitiveComposer,
    fit_path_model,
    load_state_segments,
)
from c1_struct_readout import load_vocab, structure  # noqa: E402

CFG = _REPO / "config/dataset_simulation"
FREEZE = CFG / "c1_generation_freeze_2026-10-30.json"
REQ_ROOT = _REPO / "runs/dsr1/c1_requests_20261030"
POOL = _REPO / "runs/dsr1/c1_pool_20261030"
VOCAB = _REPO / "runs/dsr1/c1_vocab_20261030"
POLICY = CFG / "preannotation_policy.json"
OUT = _REPO / "runs/dsr1/c1_realized_20261030"
ARMS = ("R", "PG", "U")
MAX_ATTEMPTS = 3
INTERP_GAP_S = 60.0


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def decode_seed(arm: str, tag: str, rid: str, run_index: int = -1) -> int:
    key = f"{arm}|{tag}|s42|{rid}|{run_index}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def seg_cfg_for(step: float) -> dict:
    cfg = dict(json.loads(POLICY.read_text(encoding="utf-8"))["segmentation"])
    cfg["analysis_grid_seconds"] = step
    cfg["maximum_interpolation_gap_seconds"] = INTERP_GAP_S
    return cfg


# ----------------------------------------------------------------- models
def load_models(freeze: dict, tag: str) -> dict:
    out = {}
    arm_of = freeze["arm_instance"][tag]
    for arm in ("pg", "u"):
        iid = arm_of[arm]
        m = freeze["models"][iid]
        d = _REPO / m["dir"]
        if sha(d / "model.pt") != m["model_sha256"]:
            raise SystemExit(f"{iid}: model.pt != freeze pin")
        payload = torch.load(d / "model.pt", weights_only=False,
                             map_location="cpu")
        rec = {"instance_id": iid, "payload": payload, "meta": m}
        model = ConditionalWaveformCVAE(
            payload["wave_length"], payload["condition_dim"],
            latent_dim=payload["latent_dim"], width=payload["width"])
        model.load_state_dict(payload["model"])
        model.eval()
        rec["model"] = model
        out[arm] = rec
    return out


def pg_composer(payload: dict, tag: str, step: int) -> PrimitiveComposer:
    lib = POOL / tag / f"state_library_{tag}"
    waves, labels, inv = load_state_segments(lib)
    import csv
    rows = list(csv.DictReader((lib / "state_inventory.csv")
                               .open(encoding="utf-8")))
    pf = fit_path_model(rows)
    model = ConditionalWaveformCVAE(
        payload["wave_length"], payload["condition_dim"],
        latent_dim=payload["latent_dim"], width=payload["width"])
    model.load_state_dict(payload["model"])
    model.eval()
    return PrimitiveComposer(
        model,
        LengthBucketizer.from_dict(payload["bucketizer"]),
        waves, labels, pf, int(payload["n_states"]), payload["normalizer"],
        sample_seconds=int(step), device="cpu",
        power_scale=float(payload["power_scale"]),
        primitive_source="model",
        donor_block_ids=inv["state_block_ids"],
        donor_cycle_ids=inv["cycle_ids"])


# ----------------------------------------------------------------- decode
def decode_u(payload: dict, model, step: int, total: int,
             donor: np.ndarray, seed: int):
    """Mirror of full_cycle_cvae.sample_cvae for one request.

    Returns (wave, record). The arithmetic is deliberately the frozen one:
    manual_seed -> randn(1, latent) -> decode -> trim to
    min(length, bucket_length) -> clip(min=0) -> * power_scale.
    """
    bucketizer = LengthBucketizer.from_dict(payload["bucketizer"])
    cond = condition_vector(total, donor, int(step),
                            float(payload["mean_power_scale"]),
                            int(payload["length_scale"]))
    torch.manual_seed(int(seed))
    with torch.no_grad():
        c = torch.from_numpy(cond).unsqueeze(0)
        latent = torch.randn(1, model.latent_dim)
        decoded = model.decode(latent, c).cpu().numpy()[0, 0, :]
    bucket_length = bucketizer.bucket_length(bucketizer.encode(total))
    keep = min(int(total), int(bucket_length))
    raw = np.asarray(decoded[:keep], dtype=np.float64)
    raw_min, raw_max = float(raw.min()), float(raw.max())
    wave = np.clip(raw, 0.0, None) * float(payload["power_scale"])
    return wave, {"raw_min": raw_min, "raw_max": raw_max,
                  "keep_samples": keep, "bucket_length": int(bucket_length),
                  "truncated": bool(keep < int(total))}


# ----------------------------------------------------------------- arms
def realize_arm(arm: str, tag: str, step: int, reqs: list[dict],
                power: np.ndarray, freeze: dict, pool_cycles: dict,
                composer: PrimitiveComposer | None,
                u_pack: dict | None) -> dict:
    waves, ledger, records = {}, [], []
    for req in reqs:
        rid = req["request_id"]
        rec = {"request_id": rid}
        if arm == "R":
            parts = [power[r["donor_offset_start"]:r["donor_offset_end"]]
                     for r in req["runs"]]
            wave = np.concatenate(parts).astype(np.float64)
            ok = bool(wave.size == int(req["total_samples"])
                      and np.isfinite(wave).all() and wave.max() > 0.0)
            rec.update(attempts=1, seed=None, ok=ok)
            attempts = 1
        elif arm == "PG":
            parts, seeds = [], []
            for r in req["runs"]:
                donor = power[r["donor_offset_start"]:r["donor_offset_end"]]
                seed = decode_seed("PG", tag, rid, r["run_index"])
                seeds.append(seed)
                parts.append(composer._decode_primitive(
                    int(r["state_label"]), donor, rng_seed=seed))
            wave = np.concatenate(parts).astype(np.float64)
            ok = bool(wave.size == int(req["total_samples"])
                      and np.isfinite(wave).all() and wave.max() > 0.0)
            rec.update(attempts=1, seeds=seeds, ok=ok)
            attempts = 1
        else:  # U
            donor = np.concatenate(
                [power[r["donor_offset_start"]:r["donor_offset_end"]]
                 for r in req["runs"]]).astype(np.float64)
            rec["donor_quad"] = [int(req["total_samples"]),
                                 float(donor.mean()),
                                 float(donor.sum() * step / 3600.0),
                                 float(donor.max())]
            wave, ok, attempts, last = None, False, 0, None
            for attempt in range(MAX_ATTEMPTS):
                seed = decode_seed("U", tag, rid, attempt)
                w, info = decode_u(u_pack["payload"], u_pack["model"], step,
                                   int(req["total_samples"]), donor, seed)
                attempts = attempt + 1
                last = dict(info, seed=seed, attempt=attempt)
                if np.isfinite(w).all() and float(w.max()) > 0.0:
                    wave, ok = w, True
                    break
            rec.update(last)
            rec.update(attempts=attempts, ok=ok)
        status = "ok" if ok else "failed_final"
        rec["status"] = status
        if ok:
            waves[rid] = wave
        ledger.append({"request_id": rid, "arm": arm, "status": status,
                       "attempts": attempts,
                       "n_samples_requested": int(req["total_samples"]),
                       "n_samples_actual": int(wave.size) if ok else 0})
        records.append(rec)
    return {"waves": waves, "ledger": ledger, "records": records}


# ----------------------------------------------------------------- checks
def engineering_checks(arm: str, tag: str, step: int, reqs: list[dict],
                       res: dict, power: np.ndarray, clz: dict,
                       seg_cfg: dict, pool_cycles: dict,
                       composer=None, u_pack=None) -> dict:
    waves = res["waves"]
    ids = [r["request_id"] for r in reqs]
    chk = {
        "arm": arm, "tag": tag, "n_requests": len(ids),
        "n_outputs": len(waves),
        "file_correspondence": {
            "request_ids_unique": len(ids) == len(set(ids)),
            "no_unregistered_output": set(waves) <= set(ids),
            "ids_missing": [i for i in ids if i not in waves][:10],
            "n_missing": sum(1 for i in ids if i not in waves)},
        "length": {}, "finite": {}, "timeline": {},
        "structure_readout": {}, "condition_encoding": {},
    }
    lengths_req, lengths_act, finite_bad, timeline_bad = [], [], [], []
    max_dev = 0.0
    paths_hit, paths_all, runs_dev = 0, 0, []
    struct_mismatch: list[str] = []
    for req in reqs:
        rid = req["request_id"]
        if rid not in waves:
            continue
        w = waves[rid]
        lengths_req.append(int(req["total_samples"]))
        lengths_act.append(int(w.size))
        if not np.isfinite(w).all():
            finite_bad.append(rid)
        # timeline: the decoded pieces must concatenate to the requested span
        if arm in ("R", "PG"):
            got = sum(int(r["length_samples"]) for r in req["runs"])
            if got != int(req["total_samples"]):
                timeline_bad.append(rid)
        else:
            if int(w.size) > int(req["total_samples"]):
                timeline_bad.append(rid)
        # actual structure read from the output waveform only
        s = structure(w, step, seg_cfg, clz)
        paths_all += 1
        if s["order_path"] == req["order"]:
            paths_hit += 1
        runs_dev.append(s["n_runs"] - len(req["runs"]))
        if s["cut_reason"] != "ok":
            struct_mismatch.append(rid)
        # R must reproduce the support activity's grid exactly
        if arm == "R":
            ref = pool_cycles.get(req["support_activity_id"])
            if ref is not None:
                max_dev = max(max_dev, float(np.max(np.abs(w - ref))))
    req_a = np.asarray(lengths_req, dtype=np.int64)
    act_a = np.asarray(lengths_act, dtype=np.int64)
    chk["length"] = {
        "n_exact": int(np.sum(req_a == act_a)),
        "n_short": int(np.sum(act_a < req_a)),
        "n_long": int(np.sum(act_a > req_a)),
        "max_abs_diff": int(np.abs(req_a - act_a).max()) if act_a.size else 0,
    }
    chk["finite"] = {"n_nonfinite": len(finite_bad),
                     "ids": finite_bad[:10],
                     "min_power": float(min((float(w.min()) for w in
                                             waves.values()), default=0.0)),
                     "max_power": float(max((float(w.max()) for w in
                                             waves.values()), default=0.0))}
    chk["timeline"] = {"n_bad": len(timeline_bad), "ids": timeline_bad[:10]}
    chk["structure_readout"] = {
        "n_read": paths_all,
        "path_exact_hit": paths_hit,
        "path_exact_hit_rate": (paths_hit / paths_all) if paths_all else None,
        "cut_reason_not_ok": len(struct_mismatch),
        "run_count_delta_histogram": {str(k): v for k, v in
                                      Counter(runs_dev).most_common()},
        "note": "read from the OUTPUT waveform via the frozen K2 chain; the "
                "request path is a demand, this is what came out",
    }
    if arm == "R":
        chk["condition_encoding"] = {
            "R_has_no_condition": True,
            "r_closure_max_abs_vs_support_activity": max_dev}
    elif arm == "PG":
        # the decode condition is rebuilt from the donor slice; verify the
        # stored run quadruple equals the donor's own pooled quadruple
        devs = []
        for req in reqs:
            for r in req["runs"]:
                d = power[r["donor_offset_start"]:r["donor_offset_end"]]
                quad = [len(d), float(d.mean()),
                        float(d.sum() * step / 3600.0), float(d.max())]
                ref = [r["length_samples"], r["mean_w"], r["energy_wh"],
                       r["peak_w"]]
                devs.append(max(abs(a - b) / max(1.0, abs(b))
                                for a, b in zip(quad, ref)))
        chk["condition_encoding"] = {
            "max_rel_dev_run_quad_vs_donor": float(max(devs)) if devs else None,
            "normalizer": composer.normalizer if composer else None,
            "n_run_decodes": len(devs)}
    else:
        # U: the condition vector must be the pooled quad of the whole donor;
        # and the arithmetic must equal the frozen sample_cvae output.
        devs, bit_equal, bit_fail = [], 0, []
        payload = u_pack["payload"]
        for req in reqs:
            rid = req["request_id"]
            if rid not in waves:
                continue
            donor = np.concatenate(
                [power[r["donor_offset_start"]:r["donor_offset_end"]]
                 for r in req["runs"]]).astype(np.float64)
            quad = [len(donor), float(donor.mean()),
                    float(donor.sum() * step / 3600.0), float(donor.max())]
            ref = [req["total_samples"], req["mean_w"], req["energy_wh"],
                   req["peak_w"]]
            devs.append(max(abs(a - b) / max(1.0, abs(b))
                            for a, b in zip(quad, ref)))
            cond = condition_vector(int(req["total_samples"]), donor,
                                    int(step),
                                    float(payload["mean_power_scale"]),
                                    int(payload["length_scale"]))
            frozen = sample_cvae(
                u_pack["model"],
                LengthBucketizer.from_dict(payload["bucketizer"]),
                [cond], [int(req["total_samples"])],
                seed=decode_seed("U", tag, rid, 0), device="cpu")[0]
            mine = decode_u(payload, u_pack["model"], step,
                            int(req["total_samples"]), donor,
                            decode_seed("U", tag, rid, 0))[0]
            if frozen.shape == mine.shape and np.array_equal(
                    np.clip(frozen, 0, None) * float(payload["power_scale"]),
                    mine):
                bit_equal += 1
            else:
                bit_fail.append(rid)
        chk["condition_encoding"] = {
            "max_rel_dev_pooled_quad_vs_request": float(max(devs))
            if devs else None,
            "n_bitwise_equal_to_sample_cvae": bit_equal,
            "n_not_equal": len(bit_fail),
            "not_equal_ids": bit_fail[:10],
            "note": "the realizer must reproduce full_cycle_cvae.sample_cvae "
                    "bit for bit; any difference is a realizer bug"}
    return chk


# ----------------------------------------------------------------- main
def load_pool_cycles(tag: str) -> dict:
    import csv
    d = POOL / tag / f"u_real_library_{tag}"
    rows = list(csv.DictReader((d / "real_cycle_library.csv")
                               .open(encoding="utf-8")))
    out = {}
    for r in rows:
        with np.load(d / r["path"]) as z:
            out[r["cycle_id"]] = np.asarray(z["appliance_w"],
                                            dtype=np.float64)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="engineering check: only the first N requests "
                         "per channel")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out-root", default=str(OUT))
    a = ap.parse_args()
    out_root = Path(a.out_root)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    checks, summaries = [], []
    for ch, c in freeze["channels"].items():
        if a.only and ch not in a.only:
            continue
        tag, step = c["tag"], int(c["sample_seconds"])
        body = json.loads((REQ_ROOT / tag / "requests.json")
                          .read_text(encoding="utf-8"))
        reqs = body["requests"][:a.limit] if a.limit else body["requests"]
        lib = POOL / tag / f"state_library_{tag}"
        with np.load(lib / "state_waveforms.npz") as z:
            power = z["power_w"]
        clz = load_vocab(VOCAB, tag)
        seg_cfg = seg_cfg_for(step)
        packs = load_models(freeze, tag)
        composer = pg_composer(packs["pg"]["payload"], tag, step)
        pool_cycles = load_pool_cycles(tag)
        d = out_root / tag
        d.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            t0 = time.perf_counter()
            res = realize_arm(arm, tag, step, reqs, power, freeze,
                              pool_cycles, composer, packs.get("u"))
            dt = time.perf_counter() - t0
            ad = d / arm
            ad.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(ad / "outputs.npz", **res["waves"])
            n_ok = len(res["waves"])
            summ = {
                "protocol": freeze["protocol"], "channel": ch, "tag": tag,
                "arm": arm, "sample_seconds": step,
                "n_requests": len(reqs), "n_ok": n_ok,
                "n_failed_final": len(reqs) - n_ok,
                "total_attempts": sum(x["attempts"] for x in res["ledger"]),
                "elapsed_s": round(dt, 2),
                "freeze_sha256": sha(FREEZE),
                "requests_json_sha256": c["requests_json_sha256"],
                "request_ids_sha256": hashlib.sha256(
                    "\n".join(r["request_id"] for r in reqs).encode()
                ).hexdigest(),
                "outputs_npz_sha256": sha(ad / "outputs.npz"),
                "instance_id": (packs["pg"]["instance_id"] if arm == "PG"
                                else packs["u"]["instance_id"]
                                if arm == "U" else None),
                "decode": {
                    "R": "donor slices concatenated verbatim",
                    "PG": "one _decode_primitive per state run, condition "
                          "from that run's donor slice",
                    "U": "one sample_cvae-equivalent waveform per request, "
                         "condition = pooled donor quad",
                }[arm],
            }
            (ad / "summary.json").write_text(
                json.dumps(summ, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8", newline="\n")
            (ad / "ledger.json").write_text(
                json.dumps(res["ledger"], ensure_ascii=False, indent=1)
                + "\n", encoding="utf-8", newline="\n")
            (ad / "records.json").write_text(
                json.dumps(res["records"], ensure_ascii=False, indent=1)
                + "\n", encoding="utf-8", newline="\n")
            chk = engineering_checks(
                arm, tag, step, reqs, res, power, clz, seg_cfg, pool_cycles,
                composer=composer, u_pack=packs.get("u"))
            checks.append(chk)
            summaries.append(summ)
            print(f"{ch} {arm}: ok={n_ok}/{len(reqs)} "
                  f"len_exact={chk['length']['n_exact']} "
                  f"path_hit={chk['structure_readout']['path_exact_hit']}"
                  f"/{chk['structure_readout']['n_read']} "
                  f"{dt:.1f}s", flush=True)
    tag_run = "engineering" if a.limit else "full"
    p = out_root / f"c1_checks_{tag_run}.json"
    p.write_text(json.dumps({
        "protocol": freeze["protocol"], "stage": tag_run,
        "limit": a.limit, "freeze_sha256": sha(FREEZE),
        "checks": checks, "summaries": summaries,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
        newline="\n")
    try:
        shown = p.resolve().relative_to(_REPO)
    except ValueError:
        shown = p
    print("checks", shown, "sha16", sha(p)[:16])
    bad = [c for c in checks
           if c["file_correspondence"]["n_missing"]
           or c["finite"]["n_nonfinite"]
           or c["timeline"]["n_bad"]
           or c["length"]["n_short"] + c["length"]["n_long"]]
    print("engineering blockers:", len(bad))
    for c in bad:
        print("  ", c["arm"], c["tag"], c["file_correspondence"],
              c["length"], c["timeline"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
