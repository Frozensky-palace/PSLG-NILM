#!/usr/bin/env python
"""REDD dishwasher new-source time partition (2026-11-02).

Registered in `docs/dataset_simulation/
C1_TARGETED_NEW_SOURCE_QUALIFICATION_DRAFT_2026-11-02.md` section 4.2 BEFORE
this runs. This script implements ONLY the time partition; it must complete
and write its manifest before any REDD training power is read.

Scope (section 4.2 of the draft, verbatim intent):
  - read the time index ONLY (no power values);
  - split the observation into contiguous regions: a region break occurs where
    the gap between two adjacent timestamps exceeds 3600 s;
  - build train/dev/test from an integer-nanosecond duration budget 70/15/15
    over the total eligible region span (sum of region spans, big gaps excluded);
  - keep a one-hour isolation band on each side of both partition cuts,
    applied in wall-clock timestamp space (consistent with the existing
    C1-Q2 scheme in `c1_candidate_qualification.py`);
  - write the partition manifest, every region's range, and prior access
    records to disk BEFORE any power value is touched.

Budget semantics (deterministic, documented so it can be reviewed before
freeze):
  - `total_span = sum(region.end_ns - region.start_ns)` — eligible region span,
    not full wall-clock span, so >3600 s gaps do not inflate dev/test.
    Gaps up to 3600 s inside a region still count under the T02 convention;
    this is not a count of measured sample seconds.
  - `cut_train = total_span * 70 // 100`,
    `cut_dev = total_span * 85 // 100`
    are positions in observed time; each maps back to a wall-clock timestamp
    by walking the regions in order and spending their spans.
  - `train = [t0, t_cut_train - 3600e9]`,
    `dev   = [t_cut_train + 3600e9, t_cut_dev - 3600e9]`,
    `test  = [t_cut_dev + 3600e9, t1]`.

The six REDD dishwasher channels are taken in ascending building order, all of
them, regardless of support (draft section 2). Their H5 path, physical column
and time axis come from the pre-existing P0 metadata inventory, not from this
script's own judgement. UK-DALE b2m12 reuses the C1-Q2 partition and is NOT
re-partitioned here (draft section 4.3).

Output is refused-overwrite: if the manifest already exists the script stops.
Any rerun with a changed policy needs a new versioned path. Access ledger entries are appended at level M
(time-index read only). No training, no generation, no scoring, no dev/test
power, no sealed waveform is touched.

Usage:
  PYTHONHASHSEED=0 python scripts/dsr1/c1_redd_partition.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]

PROTOCOL = "DSR1_C1_NEW_SOURCE_REDD_PARTITION_20261102"
CFG = _REPO / "config/dataset_simulation"
INV = CFG / "p0_metadata_inventory_2026-10-30.json"
LEDGER = CFG / "p0_access_ledger_2026-10-30.json"
OUT = CFG / "c1_redd_partition_2026-11-02.json"
REGISTRATION = ("docs/dataset_simulation/"
                "C1_TARGETED_NEW_SOURCE_QUALIFICATION_DRAFT_2026-11-02.md")

REDD_FILE = "datasets/redd.h5"
CHANNELS = [
    "building1/elec/meter6",
    "building2/elec/meter10",
    "building3/elec/meter9",
    "building4/elec/meter15",
    "building5/elec/meter20",
    "building6/elec/meter9",
]

REGION_GAP_NS = int(3600 * 1e9)   # region break where adjacent gap > 3600 s
TRAIN_FRAC, DEV_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
ISOLATION_NS = int(3600 * 1e9)    # one-hour isolation band, wall-clock


def iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def build_regions(ts: np.ndarray) -> list[dict]:
    """Split sorted int64-ns timestamps into regions at >3600 s gaps."""
    n = len(ts)
    if n == 0:
        return []
    breaks = np.where(np.diff(ts) > REGION_GAP_NS)[0]
    starts = [0] + [int(i) + 1 for i in breaks]
    ends = [int(i) for i in breaks] + [n - 1]
    regions = []
    for s, e in zip(starts, ends):
        regions.append({
            "index": len(regions),
            "start_ns": int(ts[s]),
            "end_ns": int(ts[e]),
            "n_rows": int(e - s + 1),
            "span_ns": int(ts[e]) - int(ts[s]),
        })
    return regions


def observed_to_ts(pos_ns: int, regions: list[dict]) -> int:
    """Map an observed-time position (ns) back to a wall-clock timestamp."""
    cum = 0
    for r in regions:
        if cum + r["span_ns"] >= pos_ns:
            return r["start_ns"] + (pos_ns - cum)
        cum += r["span_ns"]
    return regions[-1]["end_ns"]


def region_intersections(window: list[int], regions: list[dict]) -> list[dict]:
    """Return the actual eligible pieces inside a wall-clock window."""
    pieces = []
    for r in regions:
        lo = max(window[0], r["start_ns"])
        hi = min(window[1], r["end_ns"])
        if hi > lo:
            pieces.append({"region_index": r["index"],
                           "start_ns": lo, "end_ns": hi,
                           "span_ns": hi - lo})
    return pieces


def prior_exposure(channel: str, ledger: dict) -> list[dict]:
    """Return prior access-ledger entries for this channel (any level)."""
    hits = []
    for a in ledger.get("accesses", []):
        if str(a.get("channel", "")).lstrip("/") == channel \
                and a.get("dataset") == "REDD":
            hits.append(a)
    return hits


def main() -> int:
    if sys.argv[1:]:
        print("no command-line overrides; create a new versioned registration",
              file=sys.stderr)
        return 2
    if OUT.exists():
        print(f"refuse-overwrite: {OUT.relative_to(_REPO)} already exists; "
              f"create a new versioned registration to rerun",
              file=sys.stderr)
        return 2

    inv = json.loads(INV.read_text(encoding="utf-8"))["files"]["REDD"]["channels"]
    led = json.loads(LEDGER.read_text(encoding="utf-8"))

    read_rows: dict[str, int] = {}

    out = {
        "protocol": PROTOCOL,
        "registration": REGISTRATION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": ("REDD six dishwasher channels time partition only: no power "
                  "read, no training, no generation, no scoring, no dev/test "
                  "power, no sealed waveform"),
        "h5_file": REDD_FILE,
        "physical_column": {
            "timestamp": "index (int64 nanoseconds)",
            "power": "values_block_0, column 0 (unit [power, active])",
        },
        "budget": {
            "train_frac": TRAIN_FRAC, "dev_frac": DEV_FRAC,
            "test_frac": TEST_FRAC,
            "region_break_gap_s": 3600, "isolation_s": 3600,
            "note": ("70/15/15 over total observed span (sum of region "
                     "spans), not wall-clock; isolation bands in wall-clock"),
        },
        "channels": {},
    }

    for ch in CHANNELS:
        entry = inv[ch]
        with pd.HDFStore(_REPO / REDD_FILE, "r") as store:
            st = store.get_storer(ch)
            n = int(st.nrows)
            ts = np.asarray(st.table.col("index"), dtype=np.int64)
        if len(ts) != n or n < 2 or not np.all(np.diff(ts) > 0):
            raise ValueError(f"{ch}: time index length/order invalid")
        read_rows[ch] = int(len(ts))
        regions = build_regions(ts)
        total_span = sum(r["span_ns"] for r in regions)
        t0 = regions[0]["start_ns"]
        t1 = regions[-1]["end_ns"]
        cut_train = total_span * 70 // 100
        cut_dev = total_span * 85 // 100
        t_cut_train = observed_to_ts(cut_train, regions)
        t_cut_dev = observed_to_ts(cut_dev, regions)

        train = [t0, t_cut_train - ISOLATION_NS]
        dev = [t_cut_train + ISOLATION_NS, t_cut_dev - ISOLATION_NS]
        test = [t_cut_dev + ISOLATION_NS, t1]
        if not (train[0] < train[1] < dev[0] < dev[1]
                < test[0] < test[1]):
            raise ValueError(f"{ch}: isolation leaves an empty partition")
        pieces = {name: region_intersections(window, regions)
                  for name, window in (("train", train), ("dev", dev),
                                       ("test", test))}

        expo = prior_exposure(ch, led)
        t_level = [a for a in expo if a.get("level") == "T"]

        out["channels"][ch] = {
            "dataset": "REDD",
            "channel": ch,
            "appliance_label": [
                a.get("original_name")
                for a in entry.get("appliances", [])],
            "unit": entry.get("unit"),
            "n_rows": int(n),
            "rows_read_time_index": int(n),
            "n_regions": len(regions),
            "n_region_gaps_gt_3600s": len(regions) - 1,
            "total_observed_span_days": round(total_span / 1e9 / 86400, 3),
            "wall_clock_span_days": round((t1 - t0) / 1e9 / 86400, 3),
            "train_window": train,
            "dev_window": dev,
            "test_window": test,
            "train_iso": [iso(train[0]), iso(train[1])],
            "dev_iso": [iso(dev[0]), iso(dev[1])],
            "test_iso": [iso(test[0]), iso(test[1])],
            "region_span_days": {
                name: round(sum(p["span_ns"] for p in rows) / 1e9 / 86400, 3)
                for name, rows in pieces.items()},
            "partition_region_intervals": pieces,
            "regions": [
                {
                    "index": r["index"],
                    "start_ns": r["start_ns"],
                    "end_ns": r["end_ns"],
                    "start_iso": iso(r["start_ns"]),
                    "end_iso": iso(r["end_ns"]),
                    "n_rows": r["n_rows"],
                    "span_days": round(r["span_ns"] / 1e9 / 86400, 3),
                }
                for r in regions
            ],
            "historical_exposure": {
                "prior_power_reads": [
                    {"level": a.get("level"), "what": a.get("what"),
                     "utc": a.get("utc")}
                    for a in t_level
                ],
                "prior_access_records": [
                    {"level": a.get("level"), "what": a.get("what"),
                     "utc": a.get("utc")}
                    for a in expo
                ],
                "note": ("no prior T-level power read recorded on this "
                         "channel" if not t_level else
                         "prior T-level power read present; the whole channel "
                         "requires range-level exposure review before use"),
            },
        }
        print(f"{ch:24s} n={n:>7} regions={len(regions):>3} "
              f"span={total_span / 1e9 / 86400:6.2f}d "
              f"train={out['channels'][ch]['region_span_days']['train']}d "
              f"dev={out['channels'][ch]['region_span_days']['dev']}d "
              f"test={out['channels'][ch]['region_span_days']['test']}d "
              f"T-expo={len(t_level)}", flush=True)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8", newline="\n")

    for ch in CHANNELS:
        led["accesses"].append({
            "dataset": "REDD", "channel": ch, "level": "M",
            "what": "c1_new_source_time_index_partition",
            "rows": [0, read_rows[ch]],
            "utc": datetime.now(timezone.utc).isoformat(),
            "registration": REGISTRATION})
    LEDGER.write_text(json.dumps(led, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8", newline="\n")

    print("wrote", OUT.relative_to(_REPO), "sha256",
          hashlib.sha256(OUT.read_bytes()).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
