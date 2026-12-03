#!/usr/bin/env python
"""Realise the P-G arm for the 24 Lane C checkpoints, one route at a time.

The decode arithmetic is NOT written here. It is imported from `c1_realize`,
the same module that produced the accepted coarse and layered batches, and the
only per-route change is rebinding that module's POOL / VOCAB / REQ_ROOT
globals - exactly what `c1_dw_realize.py` and `c1_dw_layered_realize.py` do.
The point of that discipline is that the instrument cannot drift with the arm:
if this script and those two disagree on a waveform, the difference is data,
not code.

R and U are NOT regenerated per checkpoint. They depend only on the request's
donor slices and the pooled donor quad, both of which the arm-A and arm-B
request tables share elementwise; the reuse is therefore re-verified here
against each route's own request table rather than assumed
(`--verify-reuse`), and the stored arrays must match exactly.

Every identity below is re-checked against the freeze before any output is
written. No training, no dev power read, no test power read.

Usage:
  python scripts/dsr1/c1c_realize.py --freeze <json> [--only KEY ...] \
      [--limit N] [--out-root DIR] [--verify-reuse] [--compare-npz]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "scripts"), str(_REPO / "scripts/dsr1")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c1_realize as Z  # noqa: E402

FREEZE = _REPO / "config/dataset_simulation" / \
    "c1c_lane_c_generation_freeze_2026-11-02.json"
OUT = _REPO / "runs/dsr1/c1_dw_controlled_realized_20261102"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def route_key(source: str, arm: str) -> str:
    return f"{source}|{arm}"


def bind_route(route: dict) -> None:
    """Point the imported decode module at this route's own material."""
    Z.POOL = _REPO / route["pool"]
    Z.VOCAB = _REPO / route["vocab"]
    Z.REQ_ROOT = _REPO / route["requests"]


def load_requests(route: dict, limit: int | None) -> tuple[list[dict], str]:
    tag = route["tag"]
    rp = Z.REQ_ROOT / tag / "requests.json"
    if sha(rp) != route["requests_json_sha256"]:
        raise SystemExit(f"{route_key(route['source'], route['arm'])}: "
                         f"requests.json != freeze pin")
    body = json.loads(rp.read_text(encoding="utf-8"))
    reqs = body["requests"]
    return (reqs[:limit] if limit else reqs), sha(rp)


def load_checkpoint(freeze: dict, iid: str) -> dict:
    m = freeze["models"][iid]
    d = _REPO / m["dir"]
    if sha(d / "model.pt") != m["model_sha256"]:
        raise SystemExit(f"{iid}: model.pt != freeze pin")
    payload = Z.torch.load(d / "model.pt", weights_only=False, map_location="cpu")
    model = Z.ConditionalWaveformCVAE(
        payload["wave_length"], payload["condition_dim"],
        latent_dim=payload["latent_dim"], width=payload["width"])
    model.load_state_dict(payload["model"])
    model.eval()
    return {"instance_id": iid, "payload": payload, "model": model, "meta": m}


def load_u_pack(freeze: dict, tag: str) -> dict:
    u = freeze["u_models"][tag]
    d = _REPO / u["dir"]
    if sha(d / "model.pt") != u["model_sha256"]:
        raise SystemExit(f"{tag}: reused U model.pt != freeze pin")
    payload = Z.torch.load(d / "model.pt", weights_only=False, map_location="cpu")
    model = Z.ConditionalWaveformCVAE(
        payload["wave_length"], payload["condition_dim"],
        latent_dim=payload["latent_dim"], width=payload["width"])
    model.load_state_dict(payload["model"])
    model.eval()
    return {"instance_id": u["instance_id"], "payload": payload, "model": model}


def compare_arrays(a_path: Path, b_path: Path, ids: list[str]) -> dict:
    """Compare two outputs.npz at the array level.

    File-level sha is NOT used: `np.savez_compressed` stamps each zip entry
    with the wall clock, so two byte-identical realisations produce different
    file bytes. The comparison that means something is per request array.
    """
    with np.load(a_path) as za, np.load(b_path) as zb:
        ka, kb = set(za.files), set(zb.files)
        rows = []
        for rid in ids:
            if rid not in ka or rid not in kb:
                rows.append({"request_id": rid, "status": "missing"})
                continue
            x, y = za[rid], zb[rid]
            rows.append({"request_id": rid,
                         "status": "equal" if (
                             x.shape == y.shape and
                             np.asarray(x, dtype=np.float64).tobytes() ==
                             np.asarray(y, dtype=np.float64).tobytes())
                         else "different",
                         "n_samples": int(x.size)})
    n_eq = sum(1 for r in rows if r["status"] == "equal")
    n_diff = sum(1 for r in rows if r["status"] == "different")
    return {"n_compared": len(rows), "n_equal": n_eq, "n_different": n_diff,
            "n_missing": len(rows) - n_eq - n_diff,
            "ids_extra_a": sorted(ka - set(ids))[:5],
            "ids_extra_b": sorted(kb - set(ids))[:5],
            "examples_different": [r["request_id"] for r in rows
                                   if r["status"] == "different"][:5]}


def verify_reuse(route: dict, freeze: dict, reqs: list[dict], power,
                 u_pack: dict) -> dict:
    """R and U must be reproducible from THIS route's own request table.

    The stored arrays were produced under the layered request table. If the
    coarse table gives the same donor slices and pooled quad, the arrays match;
    if it does not, reuse is void and this says so by count.
    """
    tag, step = route["tag"], int(route["sample_seconds"])
    stored = freeze["reuse"][tag]
    out = {}
    for arm in ("R", "U"):
        res = Z.realize_arm(arm, tag, step, reqs, power, freeze, {},
                            composer=None, u_pack=u_pack if arm == "U" else None)
        p = _REPO / stored[arm]["path"]
        with np.load(p) as z:
            same, diff, missing = 0, 0, 0
            for req in reqs:
                rid = req["request_id"]
                if rid not in res["waves"] or rid not in z.files:
                    missing += 1
                    continue
                x = np.asarray(res["waves"][rid], dtype=np.float64)
                y = np.asarray(z[rid], dtype=np.float64)
                if x.shape == y.shape and x.tobytes() == y.tobytes():
                    same += 1
                else:
                    diff += 1
        out[arm] = {"stored": stored[arm]["path"],
                    "n_compared": len(reqs), "n_equal": same,
                    "n_different": diff, "n_missing": missing,
                    "verdict": "reusable" if (same == len(reqs) and not
                                              diff and not missing) else "NOT reusable"}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze", default=str(FREEZE))
    ap.add_argument("--out-root", default=str(OUT))
    ap.add_argument("--only", nargs="*", default=None,
                    help="route keys 'D1|A' or instance ids")
    ap.add_argument("--limit", type=int, default=None,
                    help="engineering check: first N requests per route")
    ap.add_argument("--verify-reuse", action="store_true",
                    help="additionally re-derive R/U from each route's own table")
    ap.add_argument("--compare-npz", action="store_true",
                    help="transparency probe: compare to freeze['transparency']")
    a = ap.parse_args()

    fp = Path(a.freeze)
    freeze = json.loads(fp.read_text(encoding="utf-8"))
    adapter_pin = freeze["adapter"]["sha256"]
    if sha(Path(__file__).resolve()) != adapter_pin:
        raise SystemExit("this adapter's own sha256 != freeze pin")
    out_root = Path(a.out_root).resolve()

    wanted = set(a.only or [])
    # `--only` accepts instance ids or route keys ("D1|A"). A route key selects
    # every instance on that route, which is what the 3-seed runs need.
    ids = [iid for iid, m in freeze["models"].items()
           if not wanted or iid in wanted
           or f"{m['source']}|{m['arm']}" in wanted]
    unknown = wanted - set(ids) - {f"{m['source']}|{m['arm']}"
                                   for m in freeze["models"].values()}
    if unknown:
        raise SystemExit(f"unknown --only values: {sorted(unknown)}")

    summaries, checks = [], []
    for iid in ids:
        model = freeze["models"][iid]
        key = f"{model['source']}|{model['arm']}"
        route = freeze["routes"][key]
        tag, step = route["tag"], int(route["sample_seconds"])
        bind_route(route)
        reqs, req_sha = load_requests(route, a.limit)
        pack = load_checkpoint(freeze, iid)
        if int(pack["payload"]["n_states"]) != int(route["k_states"]):
            raise SystemExit(f"{iid}: n_states != registered K "
                             f"{route['k_states']}")
        u_pack = load_u_pack(freeze, tag)

        lib = Z.POOL / tag / f"state_library_{tag}"
        with np.load(lib / "state_waveforms.npz") as z:
            power = z["power_w"]
        clz = Z.load_vocab(Z.VOCAB, tag)
        seg_cfg = Z.seg_cfg_for(step)
        composer = Z.pg_composer(pack["payload"], tag, step)

        t0 = time.perf_counter()
        # pool_cycles is only read by the R arm's support-activity check; this
        # driver never realises R, so it is passed empty on purpose.
        res = Z.realize_arm("PG", tag, step, reqs, power, freeze, {},
                            composer, u_pack)
        dt = time.perf_counter() - t0

        d = out_root / iid / "PG"
        if (d / "outputs.npz").exists():
            raise SystemExit(
                f"{iid}: refusing to overwrite an existing outputs.npz at "
                f"{d}; a re-run needs a new --out-root")
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "outputs.npz", **res["waves"])
        chk = Z.engineering_checks("PG", tag, step, reqs, res, power, clz,
                                   seg_cfg, {}, composer=composer)
        chk.update(route_key=key, instance_id=iid,
                   representation=route.get("representation"))
        checks.append(chk)

        reuse = verify_reuse(route, freeze, reqs, power, u_pack) \
            if a.verify_reuse else None
        summ = {
            "protocol": freeze["protocol"], "route_key": key,
            "instance_id": iid, "source": route["source"],
            "arm": route["arm"], "tag": tag, "sample_seconds": step,
            "representation": route.get("representation"),
            "k_states": route["k_states"], "n_requests": len(reqs),
            "n_ok": len(res["waves"]),
            "n_failed_final": len(reqs) - len(res["waves"]),
            "total_attempts": sum(x["attempts"] for x in res["ledger"]),
            "elapsed_s": round(dt, 2),
            "freeze_sha256": sha(fp),
            "requests_json_sha256": req_sha,
            "model_sha256": pack["meta"]["model_sha256"],
            "decode_policy": freeze["seeds"],
            "reuse_check": reuse,
        }
        if a.compare_npz:
            ref = freeze["transparency"].get(iid)
            if ref is None:
                raise SystemExit(f"{iid}: --compare-npz but no freeze reference")
            summ["transparency"] = compare_arrays(
                d / "outputs.npz", _REPO / ref["path"],
                [r["request_id"] for r in reqs])
            if a.limit:
                summ["transparency"]["note"] = f"limited to first {a.limit} requests"
        (d / "summary.json").write_text(
            json.dumps(summ, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        (d / "ledger.json").write_text(
            json.dumps(res["ledger"], ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        (d / "records.json").write_text(
            json.dumps(res["records"], ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        summaries.append(summ)
        extra = ""
        if reuse:
            extra = " reuse=" + ",".join(
                f"{k}:{v['n_equal']}/{v['n_compared']}" for k, v in reuse.items())
        if a.compare_npz:
            t = summ["transparency"]
            extra += (f" transparent={t['n_equal']}/{t['n_compared']}"
                      f" diff={t['n_different']}")
        print(f"{key:6s} {iid:34s} ok={len(res['waves'])}/{len(reqs)} "
              f"len_exact={chk['length']['n_exact']} {dt:6.1f}s{extra}",
              flush=True)

    stage = "engineering" if a.limit else "full"
    p = out_root / f"c1c_checks_{stage}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "protocol": freeze["protocol"], "stage": stage,
        "freeze_sha256": sha(fp), "limit": a.limit, "only": a.only,
        "checks": checks, "summaries": summaries,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    blockers = [c for c in checks
                if c["file_correspondence"]["n_missing"]
                or c["finite"]["n_nonfinite"]
                or c["timeline"]["n_bad"]
                or c["length"]["n_short"] + c["length"]["n_long"]]
    print("wrote", p.relative_to(_REPO), "sha16", sha(p)[:16],
          "blockers:", len(blockers), flush=True)

    # The output manifest is the link the readout demands: freeze sha -> this
    # file -> each outputs.npz sha. It is written by the generation run itself,
    # not by the scoring run, so the scorer cannot bless its own inputs.
    man = {
        "protocol": freeze["protocol"], "stage": stage,
        "limit": a.limit, "freeze_sha256": sha(fp),
        "output_root": str(out_root),
        "outputs": {s["instance_id"]: {
            "path": f"{s['instance_id']}/PG/outputs.npz",
            "sha256": sha(out_root / s["instance_id"] / "PG" / "outputs.npz"),
            "n_arrays": s["n_ok"]} for s in summaries},
        "n_instances": len(summaries),
        "n_outputs": sum(s["n_ok"] for s in summaries),
        "blockers": len(blockers),
        "partial": bool(a.only or a.limit),
    }
    mp = out_root / "c1c_output_manifest.json"
    mp.write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n",
                  encoding="utf-8", newline="\n")
    print("wrote", mp, "sha16", sha(mp)[:16], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
