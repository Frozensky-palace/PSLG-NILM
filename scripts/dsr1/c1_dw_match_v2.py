#!/usr/bin/env python
"""A2: a reusable matching instrument, plus a full rescore of the existing
waveforms with it. No retraining, no new generation, no new power read.

Why this exists
---------------
The corrected scoring pass (`c1_dw_layered_contrast_rescore.py`) replaced the
original "a cut exists nearby" counter with an ordered one-to-one match, but
that match is a GREEDY nearest-neighbour walk and is not maximum. The review's
counterexample: targets [1, 2], predictions [0, 1], tolerance 1. The greedy
walk consumes prediction 1 for target 1 and then has nothing left for target 2,
so it reports 1 match, while two legal one-to-one matches exist. A greedy rule
can therefore under-count true positives on real data.

This script does not assume that it did. It (a) defines a maximum-cardinality
matcher, (b) tests it against the cases the review lists, (c) recomputes every
boundary, dwell, terminal-segment, trough and low-band field on the SAME
existing waveforms, and (d) reports, field by field, whether the greedy defect
changes the numbers this batch published. Old scores are left untouched.

DEFINITIONS (fixed here, before the run)
----------------------------------------
Given the outputs already existed, this is a post-hoc DEVELOPMENT diagnostic,
not a pre-registered confirmation. Nothing reads test; nothing re-reads the
REFIT sealed eval partition.

0. Request frame. Every comparison is made INSIDE one request id. Targets and
   predictions from different requests are never combined, never flattened
   into one coordinate list, never matched to each other. A request with no
   target boundaries contributes no precision/recall/F1 of its own; it is
   counted as such and never awarded a perfect score.

1. Boundary sets. A boundary is a run-start index, exactly as before
   (`[start of block i for i >= 1]`). Before matching, each set is cleaned:
   duplicate coordinates are collapsed (order preserved) and COUNTED; cuts at
   index 0, at index >= len(w), or whose two adjacent samples are not finite
   (missing/Unknown material) are removed and COUNTED. Cleaning is applied to
   targets and predictions alike; the counts are reported so the reader can see
   how much was removed.

2. Matching objective (the change from v1). For one request and one tolerance,
   find a one-to-one assignment that
     (i)  maximises the number of matched pairs,
     (ii) among those, minimises the total |position error| in cells,
     (iii) among those, uses a fixed tie-break: minimises the sum of
           (target_index * n_pred + pred_index) over matched pairs.
   Implemented as an exact assignment problem (`scipy.optimize.
   linear_sum_assignment`) on a padded square cost matrix: an allowed pair
   costs `|delta| * 10^6 + tiebreak`, a disallowed pair costs 10^12, and a
   dummy row costs 0 (an unmatched prediction). Because 10^12 dwarfs any
   reachable real cost, cardinality dominates, then distance, then tie-break.
   Counting rule: TP = matched pairs, FP = predictions not matched,
   FN = targets not matched. Precision is undefined when there are no
   predictions, recall undefined when there are no targets, and F1 undefined
   whenever either is undefined - so "no boundary" is never scored as perfect.

3. Tolerances. Two families are reported separately and never merged:
   - native cells: 1 and 5 cells (the previous family);
   - physical seconds: 30 s and 60 s, converted per source to
     ceil(seconds / sample_step) cells, i.e. never stricter than the physical
     tolerance requested. D4's grid is 1 s, so its second-based tolerances are
     30 and 60 cells while its cell-based ones are 1 and 5.

4. Boundary families. Three, reported separately:
   - `coarse`      the frozen K-state probe read-out (`c1_struct_readout.
                   readout_path`) against the coarse inventory targets;
   - `layer_anchored` the L1 rule applied with the activity's own L0 block
                   edges as an anchor (`LR.layer`). This is CONDITIONAL
                   EXECUTION evidence: the frames are given, so it measures
                   whether the stated detail path is executed inside known
                   frames. It is not an independent segmentation score.
   - `layer_unanchored` the same L1 rule with no target anchor
                   (`LR.absorb`), which is the independent read-out. The two
                   are never pooled and the anchored one is never quoted as
                   full segmentation accuracy.

5. Dwell. Two readings, both kept:
   - `aligned`   read-out run i <-> target run i, only when the two paths have
                 the same number of runs. |duration difference| in seconds is
                 reported over the aligned subset; the non-aligned requests
                 stay in the denominator and are counted in `n_unaligned`.
   - `run_count` the weaker reading: does the number of runs agree at all.
     Reported as a count, never as a dwell estimate.

6. Terminal low segments. THREE distinct definitions, each with its own
   denominator and its own identity:
   - `terminal_strict` the maximal run below threshold that touches the END of
     the curve (the old `terminal_low`);
   - `last_any`        the last run below threshold anywhere in the curve,
     whatever its duration (the old `last_low`);
   - `last_qualifying` NEW: first keep only runs below threshold lasting at
     least `TERMINAL_MIN_S`, then take the last of those. Filtering happens
     before "last" is taken, so it is not the same object as `last_any` and it
     does not rewrite any old denominator.
   For each: the donor's own segment defines the denominator; per arm we report
   whether the output has any such segment, whether it lasts >= 60 s, the start
   shift (cells and seconds), the distance of the segment start from the end of
   the curve (seconds), the duration (seconds), the depth (minimum watt) and
   the length ratio.

7. Troughs. Maximal runs below the source's frozen tau lasting at least
   `minimum_detail_duration_cells`. Matched one-to-one by maximum cardinality
   with two explicit criteria, reported separately:
   - `start_tol`  an allowed pair satisfies |start difference| <= that many
                  cells; among allowed pairs, maximise count, then minimise
                  total |start difference|, then index tie-break.
   - `overlap`    an allowed pair satisfies overlap >= 0.5 * min(len_donor,
                  len_out); among allowed pairs, maximise count, then maximise
                  total overlap, then minimise total |start difference|, then
                  index tie-break.
   The old report matched by start tolerance with the greedy rule while its
   text said "overlap"; both criteria are now computed and the text/no-text
   mismatch is closed by reporting both.

8. Low bands. Reported per request and pooled, separately:
   exactly 0 W; strictly between 0 and 10 W; below 10, 50, 100, 200 W; and
   below the source's frozen tau. Zero-share-of-low is pooled at sample level
   (count(w == 0) / count(w < 10)) over the whole source, never a ratio of two
   separately taken medians.

9. Impact table. For every (source, arm, family, tolerance) the greedy rule and
   the maximum rule are both computed on identical cleaned inputs. The table
   reports both TP/FP/FN, the difference, whether the answer changed, and how
   many individual requests changed - so the reader can see whether the defect
   actually moved this batch's numbers.

Usage:
  PYTHONHASHSEED=0 .venv/Scripts/python.exe scripts/dsr1/c1_dw_match_v2.py \
      [--only D4] [--limit N] [--self-test-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

_REPO = Path(__file__).resolve().parents[2]
for _p in (str(_REPO), str(_REPO / "scripts/dsr1"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c1_struct_readout import load_vocab, readout_path  # noqa: E402
from c1_adapted_b_build import THRESHOLD_W  # noqa: E402
import c1_realize as Z  # noqa: E402
import c1_dw_layered_representation as LR  # noqa: E402
from c1_dw_layered_contrast_readout import (  # noqa: E402
    ARM_B, CHANNELS, REPRESENTATION, labels_of, load_inventory, load_outputs,
    probe_layer, sha)

PROTOCOL = "DSR1_C1_MATCH_INSTRUMENT_V2_20261101"
OUT = _REPO / "runs/dsr1/c1_dw_match_v2_20261101"
OLD_RESCORE = (_REPO / "runs/dsr1/c1_dw_layered_contrast_rescore_20261101" /
               "c1_dw_layered_rescore.json")
OLD_READOUT = (_REPO / "runs/dsr1/c1_dw_layered_contrast_20261101" /
               "c1_dw_layered_contrast_readout.json")
ARMS = ["R", "PG_A_s17", "PG_A_s42", "PG_A_s73", "PG_B"]
BOUND_FAMILIES = ("coarse", "layer_anchored", "layer_unanchored")
NATIVE_TOLS = (1, 5)
PHYS_TOLS_S = (30.0, 60.0)
TERMINAL_MIN_S = 60.0
SECOND_TAIL_W = 200.0
LABEL_HIGH = 2
LOW_THRESHOLDS_W = (10.0, 50.0, 100.0, 200.0)

BIG = 10 ** 12          # exceeds any reachable real cost, well under 2**53
PAIR_SCALE = 10 ** 6    # distance dominates the index tie-break


# =========================================================== matching core
def dedupe_sorted(xs):
    """Collapse repeated coordinates, order preserved, and count the repeats."""
    out, dup = [], 0
    for x in sorted(int(v) for v in xs):
        if out and x == out[-1]:
            dup += 1
        else:
            out.append(x)
    return out, dup


def valid_cuts(bounds, w):
    """Drop cuts that are out of range or sit next to a non-finite sample."""
    n = len(w)
    finite = np.isfinite(np.asarray(w, dtype=np.float64))
    keep, dropped = [], 0
    for c in bounds:
        c = int(c)
        if c <= 0 or c >= n or not (finite[c - 1] and finite[c]):
            dropped += 1
            continue
        keep.append(c)
    return keep, dropped


def pack_bounds(bounds, w):
    raw = [int(v) for v in bounds]
    clean, dup = dedupe_sorted(raw)
    keep, dropped = valid_cuts(clean, w)
    return keep, {"n_raw": len(raw), "n_duplicate_dropped": dup,
                  "n_nonfinite_or_edge_dropped": dropped,
                  "n_used": len(keep)}


def max_match(targets, preds, tol):
    """Maximum-cardinality one-to-one matching inside ONE request.

    Ties: minimise total |position error|, then (target_index * n_pred +
    pred_index). Returns indices, not coordinates, so callers keep the mapping.
    """
    T = [int(x) for x in targets]
    P = [int(x) for x in preds]
    nt, npr = len(T), len(P)
    if nt == 0 or npr == 0:
        return {"pairs": [], "tp": 0,
                "fp": list(range(npr)), "fn": list(range(nt)),
                "dists": []}
    n = max(nt, npr)
    cost = np.zeros((n, n), dtype=np.float64)
    for i in range(nt):
        for j in range(npr):
            d = abs(P[j] - T[i])
            cost[i, j] = (d * PAIR_SCALE + (i * npr + j)) if d <= tol else BIG
        for j in range(npr, n):
            cost[i, j] = BIG            # target left unmatched
    # rows nt..n-1 (dummy targets) cost 0: a prediction left unmatched
    rows, cols = linear_sum_assignment(cost)
    pairs = sorted((int(i), int(j)) for i, j in zip(rows, cols)
                   if i < nt and j < npr and cost[i, j] < BIG)
    used_p = {j for _, j in pairs}
    used_t = {i for i, _ in pairs}
    return {"pairs": pairs, "tp": len(pairs),
            "fp": [j for j in range(npr) if j not in used_p],
            "fn": [i for i in range(nt) if i not in used_t],
            "dists": [abs(P[j] - T[i]) for i, j in pairs]}


def greedy_ordered_match(targets, preds, tol):
    """The superseded v1 rule, reproduced verbatim, for the impact table only.

    `c1_dw_layered_contrast_rescore.boundary_match_detail` walks targets in
    order and gives each the nearest still-unused prediction in the window.
    That walk is not maximum: targets [1, 2], preds [0, 1], tol 1 -> 1 match
    where 2 exist.
    """
    t = sorted(int(x) for x in targets)
    p = sorted(int(x) for x in preds)
    used = [False] * len(p)
    pairs, j = [], 0
    for x in t:
        while j < len(p) and p[j] < x - tol:
            j += 1
        k, best = j, None
        while k < len(p) and p[k] <= x + tol:
            if not used[k] and (best is None or abs(p[k] - x) < abs(p[best] - x)):
                best = k
            k += 1
        if best is not None:
            used[best] = True
            pairs.append((x, p[best]))
    fp = [p[i] for i in range(len(p)) if not used[i]]
    mt = {x for x, _ in pairs}
    fn = [x for x in t if x not in mt]
    return {"pairs": pairs, "tp": len(pairs), "fp": fp, "fn": fn}


def prf(tp, fp, fn):
    """Precision/recall/F1 with explicit undefined cases. None is never 1.0."""
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    if prec is None or rec is None or (prec + rec) == 0:
        f1 = None
    else:
        f1 = 2.0 * prec * rec / (prec + rec)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": prec, "recall": rec, "f1": f1,
            "defined": bool(f1 is not None)}


def score_pairs(pairs_per_request, tol):
    """Aggregate a list of (targets_i, preds_i) request frames.

    Requests are never mixed; `pairs_per_request` is the only way in.
    """
    tp = fp = fn = 0
    f1s, n_no_tgt, n_no_pred, n_clean = [], 0, 0, 0
    dists = []
    for tgt, prd in pairs_per_request:
        d = max_match(tgt, prd, tol)
        tp += d["tp"]
        fp += len(d["fp"])
        fn += len(d["fn"])
        dists.extend(d["dists"])
        if not tgt:
            n_no_tgt += 1
        if not prd:
            n_no_pred += 1
        if not tgt and not prd:
            n_clean += 1
        s = prf(d["tp"], len(d["fp"]), len(d["fn"]))
        if s["f1"] is not None:
            f1s.append(s["f1"])
    out = prf(tp, fp, fn)
    out.update({
        "request_macro_f1": float(np.mean(f1s)) if f1s else None,
        "n_requests_scored": len(f1s),
        "n_requests_with_no_target_boundary": n_no_tgt,
        "n_requests_with_no_pred_boundary": n_no_pred,
        "n_requests_with_neither": n_clean,
        "median_abs_pos_err_cells": float(np.median(dists)) if dists else None,
        "p90_abs_pos_err_cells": (float(np.percentile(dists, 90))
                                  if dists else None),
        "n_matched_pairs": len(dists),
    })
    return out


# ---------------------------------------------------------------- waveform
def runs_below(w, thr):
    m = np.asarray(w, dtype=np.float64) < thr
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(int), 0])
    return [(int(a), int(b)) for a, b in
            zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def terminal_strict(w, thr):
    """The run below thr that touches the END of the curve."""
    for a, b in reversed(runs_below(w, thr)):
        if b == len(w):
            return a, b
    return None


def last_any(w, thr):
    """The last run below thr anywhere, whatever its duration."""
    r = runs_below(w, thr)
    return r[-1] if r else None


def last_qualifying(w, thr, min_cells):
    """NEW identity: filter by duration FIRST, then take the last of those."""
    r = [(a, b) for a, b in runs_below(w, thr) if b - a >= min_cells]
    return r[-1] if r else None


def trough_runs(w, thr, min_cells):
    return [(a, b) for a, b in runs_below(w, thr) if b - a >= min_cells]


def max_match_intervals(donor, out, allowed, key):
    """Maximum-cardinality interval matching with an explicit allowed set.

    `allowed(i, j)` decides legality; `key(i, j)` is the secondary objective
    (a larger key is better). Ties fall back to (i * n_out + j).
    """
    nd, no = len(donor), len(out)
    if nd == 0 or no == 0:
        return {"pairs": [], "missed": nd, "extra": no}
    n = max(nd, no)
    cost = np.zeros((n, n), dtype=np.float64)
    for i in range(nd):
        for j in range(no):
            if allowed(i, j):
                # minimise: -key is a cost; keep it inside the low-order term
                cost[i, j] = max(0.0, 1.0e6 - float(key(i, j))) * 1.0e3 \
                    + (i * no + j) * 1.0e-3
            else:
                cost[i, j] = BIG
        for j in range(no, n):
            cost[i, j] = BIG
    rows, cols = linear_sum_assignment(cost)
    pairs = sorted((int(i), int(j)) for i, j in zip(rows, cols)
                   if i < nd and j < no and cost[i, j] < BIG)
    return {"pairs": pairs, "missed": nd - len(pairs),
            "extra": no - len(pairs)}


def match_troughs(donor, out, tol, mode):
    """Two explicit criteria, both maximum-cardinality."""
    if mode == "start_tol":
        allowed = lambda i, j: abs(out[j][0] - donor[i][0]) <= tol       # noqa: E731
        key = lambda i, j: -abs(out[j][0] - donor[i][0])                 # noqa: E731
    else:  # overlap
        def allowed(i, j):
            a0, a1 = donor[i]
            b0, b1 = out[j]
            ov = min(a1, b1) - max(a0, b0)
            return ov > 0 and ov >= 0.5 * min(a1 - a0, b1 - b0)

        def key(i, j):
            a0, a1 = donor[i]
            b0, b1 = out[j]
            return min(a1, b1) - max(a0, b0)
    return max_match_intervals(donor, out, allowed, key)


def low_band_counts(w, tau):
    w = np.asarray(w, dtype=np.float64)
    return {
        "n": int(w.size),
        "n_eq_zero": int(np.sum(w == 0.0)),
        "n_pos_lt_10": int(np.sum((w > 0.0) & (w < THRESHOLD_W))),
        **{f"n_lt_{t:g}": int(np.sum(w < t)) for t in LOW_THRESHOLDS_W},
        "n_lt_tau": int(np.sum(w < tau)),
    }


# ============================================================ self-tests
def self_test() -> dict:
    """Every case in the review's acceptance list, asserted, not eyeballed."""
    res = {}

    def ok(name, cond, detail=None):
        if not cond:
            raise AssertionError(f"self-test failed: {name} :: {detail}")
        res[name] = True

    # 1. the review's nearest-neighbour counterexample
    m = max_match([1, 2], [0, 1], 1)
    g = greedy_ordered_match([1, 2], [0, 1], 1)
    ok("nearest_neighbour_reproduced_greedy_gives_1", g["tp"] == 1, g)
    ok("nearest_neighbour_maximum_gives_2", m["tp"] == 2, m)
    ok("nearest_neighbour_no_false_negative", len(m["fn"]) == 0, m)

    # 2. one-to-many is not allowed
    m = max_match([10], [10, 11], 1)
    ok("one_to_many_tp_is_1", m["tp"] == 1, m)
    ok("one_to_many_leaves_1_fp", len(m["fp"]) == 1, m)

    # 3. cross-request matching is forbidden: swapped requests must score 0
    x = score_pairs([([10], [100]), ([100], [10])], 1)
    ok("cross_request_forbidden_tp_0", x["tp"] == 0, x)
    ok("cross_request_forbidden_fp_fn_2", (x["fp"], x["fn"]) == (2, 2), x)

    # 4. no boundaries never earns a full score
    e = score_pairs([([], [])], 1)
    ok("no_boundary_both_empty_f1_undefined", e["f1"] is None, e)
    e = score_pairs([([], [7])], 1)
    ok("no_target_f1_undefined", e["f1"] is None, e)
    ok("no_target_recall_undefined", e["recall"] is None, e)
    ok("no_target_precision_zero", e["precision"] == 0.0, e)

    # 5. duplicate coordinates are collapsed and counted
    kept, info = pack_bounds([30, 30], [1.0] * 100)
    ok("duplicate_collapsed", kept == [30] and info["n_duplicate_dropped"] == 1,
       info)

    # 6. Unknown / missing material is excluded, and counted
    w = np.full(50, 5.0)
    w[5] = np.nan
    kept, dropped = valid_cuts([5, 6, 10], w)
    ok("missing_excludes_adjacent_cuts", kept == [10] and dropped == 2,
       (kept, dropped))

    # 7. three terminal identities really are three different objects
    w = np.array([100.0, 5, 5, 5, 100, 5, 5])
    ok("terminal_strict_is_the_end_run",
       terminal_strict(w, 10) == (5, 7), terminal_strict(w, 10))
    ok("last_any_is_the_end_run_here", last_any(w, 10) == (5, 7), last_any(w, 10))
    ok("last_qualifying_filters_first",
       last_qualifying(w, 10, 3) == (1, 4), last_qualifying(w, 10, 3))
    ok("last_qualifying_can_be_none", last_qualifying(w, 10, 4) is None)

    # 8. an empty denominator is reported, not invented as zero error
    s = prf(0, 3, 0)
    ok("empty_target_precision_0_recall_undefined", s["precision"] == 0.0
       and s["recall"] is None, s)

    # 9. maximum matching also holds for intervals by overlap
    d = [(0, 10)]
    o = [(4, 14)]          # start differs by 4; overlap 6 >= 0.5 * 10
    r = match_troughs(d, o, tol=0, mode="start_tol")
    ok("start_tolerance_rejects_shifted_interval", r["pairs"] == [], r)
    r = match_troughs(d, o, tol=0, mode="overlap")
    ok("overlap_criterion_matches_when_start_tol_does_not",
       r["pairs"] == [(0, 0)], r)
    # a 50% rule is not the same as any overlap at all
    r = match_troughs(d, [(8, 18)], tol=0, mode="overlap")
    ok("overlap_below_half_is_not_a_match", r["pairs"] == [], r)
    return res


# ============================================================ one channel
def _pack_arm(w, runs3, step, family):
    """runs3 = [(start, end, label)] -> compact record for one arm/family."""
    bounds = [int(x[0]) for x in runs3[1:]]
    keep, info = pack_bounds(bounds, w)
    return {"bounds": keep, "bound_info": info,
            "path": [int(x[2]) for x in runs3],
            "dwell_s": [float((hi - lo) * step) for lo, hi, _ in runs3],
            "n_runs": len(runs3)}


def _terminal_block(w, thr, min_cells, step):
    out = {}
    for name, seg in (("terminal_strict", terminal_strict(w, thr)),
                      ("last_any", last_any(w, thr)),
                      ("last_qualifying", last_qualifying(w, thr, min_cells))):
        if seg is None:
            out[name] = None
            continue
        a, b = seg
        out[name] = {"start": int(a), "end": int(b),
                     "duration_s": float((b - a) * step),
                     "start_from_end_s": float((len(w) - a) * step),
                     "depth_w": float(np.min(w[a:b]))}
    return out


def run_channel(sid, c, rep, limit=None):
    tag, step = c["tag"], c["step"]
    coarse_inv = load_inventory(_REPO / c["coarse_pool"] / tag /
                                f"state_library_{tag}")
    layer_inv = load_inventory(_REPO / c["pool_b"] / tag /
                               f"state_library_{tag}")
    clz = load_vocab(_REPO / c["vocab"], tag)
    seg_cfg = Z.seg_cfg_for(step)
    rs = rep["sources"][sid]
    tau = float(rs["tau_w"])
    min_n = int(rs["minimum_detail_duration_cells"])
    label_of = {"trough": 0, "run": 1, "high": 2}

    reqs = json.loads((_REPO / "runs/dsr1/c1_dw_layered_requests_20261101" / tag
                       / "requests.json").read_text(encoding="utf-8"))["requests"]
    if limit:
        reqs = reqs[:limit]
    waves = {"R": load_outputs(_REPO / ARM_B, tag, "R"),
             "PG_B": load_outputs(_REPO / ARM_B, tag, "PG")}
    for sd_, (root, sub) in c["arm_a_seeds"].items():
        waves[f"PG_A_{sd_}"] = load_outputs(_REPO / root, tag, sub)

    tols = {}
    for t in NATIVE_TOLS:
        tols[f"cells_{t}"] = t
    for s in PHYS_TOLS_S:
        tols[f"sec_{s:g}"] = max(1, int(math.ceil(s / step)))

    rows = []
    for q in reqs:
        rid, act = q["request_id"], q["support_activity_id"]
        cblocks, lblocks = coarse_inv[act], layer_inv[act]
        wr = np.asarray(waves["R"][rid], dtype=np.float64)
        tgt_c, cinfo = pack_bounds([b[0] for b in cblocks[1:]], wr)
        tgt_l, linfo = pack_bounds([b[0] for b in lblocks[1:]], wr)
        rec = {"request_id": rid, "activity": act,
               "tgt": {"coarse": tgt_c, "layer": tgt_l,
                       "coarse_info": cinfo, "layer_info": linfo,
                       "coarse_path": labels_of(cblocks),
                       "layer_path": labels_of(lblocks),
                       "coarse_dwell_s": [float((hi - lo) * step)
                                          for lo, hi, _ in cblocks],
                       "layer_dwell_s": [float((hi - lo) * step)
                                         for lo, hi, _ in lblocks]},
               "arms": {}}
        for arm in ARMS:
            w = np.asarray(waves[arm][rid], dtype=np.float64)
            pc, _ = readout_path(w, step, seg_cfg, clz)
            pl_a = probe_layer(w, cblocks, tau, min_n, label_of, anchor=True)
            pl_u = probe_layer(w, cblocks, tau, min_n, label_of, anchor=False)
            rec["arms"][arm] = {
                "len_mismatch": int(w.size != q["total_samples"]),
                "coarse": _pack_arm(w, pc, step, "coarse"),
                "layer_anchored": _pack_arm(w, pl_a, step, "layer_anchored"),
                "layer_unanchored": _pack_arm(w, pl_u, step, "layer_unanchored"),
                "terminal": {f"{t:g}W": _terminal_block(w, t, min_n, step)
                             for t in (THRESHOLD_W, SECOND_TAIL_W)},
                "troughs": [[int(a), int(b), float(np.min(w[a:b])),
                             float((b - a) * step)]
                            for a, b in trough_runs(w, tau, min_n)],
                "low": low_band_counts(w, tau),
                "nonfinite": int(np.sum(~np.isfinite(w))),
            }
        rows.append(rec)

    # ---------------- boundary families, both matchers -------------------
    boundary, impact = {}, {}
    for fam in BOUND_FAMILIES:
        boundary[fam] = {}
        impact[fam] = {}
        for tname, tol in tols.items():
            per_arm = {}
            impact[fam][tname] = {}
            for arm in ARMS:
                frames_new, frames_old = [], []
                tp = fp = fn = 0
                f1s, dists = [], []
                n_changed = 0
                g_tp = g_fp = g_fn = 0
                for r in rows:
                    a = r["arms"][arm]
                    tgt = r["tgt"]["coarse" if fam == "coarse" else "layer"]
                    prd = a[fam]["bounds"]
                    d = max_match(tgt, prd, tol)
                    gd = greedy_ordered_match(tgt, prd, tol)
                    tp += d["tp"]
                    fp += len(d["fp"])
                    fn += len(d["fn"])
                    dists.extend(d["dists"])
                    g_tp += gd["tp"]
                    g_fp += len(gd["fp"])
                    g_fn += len(gd["fn"])
                    if (d["tp"], len(d["fp"]), len(d["fn"])) != \
                       (gd["tp"], len(gd["fp"]), len(gd["fn"])):
                        n_changed += 1
                    s = prf(d["tp"], len(d["fp"]), len(d["fn"]))
                    if s["f1"] is not None:
                        f1s.append(s["f1"])
                new = prf(tp, fp, fn)
                new.update({"request_macro_f1":
                            float(np.mean(f1s)) if f1s else None,
                            "n_requests_scored": len(f1s),
                            "median_abs_pos_err_cells":
                                float(np.median(dists)) if dists else None,
                            "median_abs_pos_err_s":
                                (float(np.median(dists)) * step) if dists else None,
                            "p90_abs_pos_err_cells":
                                (float(np.percentile(dists, 90))
                                 if dists else None),
                            "mean_abs_pos_err_cells":
                                float(np.mean(dists)) if dists else None,
                            "n_target_boundaries": sum(
                                len(r["tgt"]["coarse" if fam == "coarse"
                                            else "layer"]) for r in rows),
                            "n_output_boundaries": sum(
                                len(r["arms"][arm][fam]["bounds"]) for r in rows),
                            "n_requests_with_no_target_boundary": sum(
                                1 for r in rows
                                if not r["tgt"]["coarse" if fam == "coarse"
                                              else "layer"]),
                            "n_boundaries_cleaned_dup": sum(
                                r["arms"][arm][fam]["bound_info"]
                                ["n_duplicate_dropped"] for r in rows),
                            "n_boundaries_cleaned_nonfinite_edge": sum(
                                r["arms"][arm][fam]["bound_info"]
                                ["n_nonfinite_or_edge_dropped"] for r in rows),
                            "n_len_mismatch_requests": sum(
                                r["arms"][arm]["len_mismatch"] for r in rows),
                            })
                old = prf(g_tp, g_fp, g_fn)
                per_arm[arm] = new
                impact[fam][tname][arm] = {
                    "greedy": {"tp": g_tp, "fp": g_fp, "fn": g_fn,
                               "f1": old["f1"]},
                    "maximum": {"tp": tp, "fp": fp, "fn": fn,
                                "f1": new["f1"]},
                    "delta_tp": tp - g_tp,
                    "answer_changed": bool(
                        (new["f1"] is None) != (old["f1"] is None)
                        or (new["f1"] is not None and old["f1"] is not None
                            and abs(new["f1"] - old["f1"]) > 1e-12)),
                    "n_requests_matching_differs": n_changed,
                }
            boundary[fam][tname] = per_arm

    # ---------------- dwell (two readings) -------------------------------
    dwell = {}
    for fam, tkey in (("coarse", "coarse_dwell_s"),
                      ("layer_anchored", "layer_dwell_s")):
        dwell[fam] = {}
        for arm in ARMS:
            aligned = unaligned = 0
            errs = []
            for r in rows:
                tgt = r["tgt"][tkey]
                out = r["arms"][arm][fam]["dwell_s"]
                if len(out) == len(tgt):
                    aligned += 1
                    errs.extend(abs(x - y) for x, y in zip(out, tgt))
                else:
                    unaligned += 1
            dwell[fam][arm] = {
                "n_requests": len(rows),
                "n_requests_aligned": aligned,
                "n_requests_unaligned": unaligned,
                "n_segments_compared": len(errs),
                "median_abs_dwell_err_s": (float(np.median(errs))
                                           if errs else None),
                "p90_abs_dwell_err_s": (float(np.percentile(errs, 90))
                                        if errs else None),
                "run_count_only_n_requests_equal_run_count": aligned,
                "note": "error is conditional on run-count alignment; "
                        "unaligned requests stay in the denominator",
            }

    # ---------------- terminal segments (three identities) ---------------
    term = {}
    for tname in ("10W", "200W"):
        for ident in ("terminal_strict", "last_any", "last_qualifying"):
            for arm in ARMS:
                den = has = ge = 0
                shifts_c, shifts_s, ratios = [], [], []
                start_from_end, durations, depths = [], [], []
                for r in rows:
                    d = r["arms"]["R"]["terminal"][tname][ident]
                    if d is None or d["duration_s"] < TERMINAL_MIN_S:
                        continue
                    den += 1
                    o = r["arms"][arm]["terminal"][tname][ident]
                    if o is None:
                        continue
                    has += 1
                    if o["duration_s"] >= TERMINAL_MIN_S:
                        ge += 1
                    sh_c = (o["start"] - d["start"])
                    shifts_c.append(sh_c)
                    shifts_s.append(sh_c * step)
                    ratios.append(o["duration_s"] / d["duration_s"]
                                  if d["duration_s"] else float("nan"))
                    start_from_end.append(o["start_from_end_s"])
                    durations.append(o["duration_s"])
                    depths.append(o["depth_w"])
                term[f"{tname}|{ident}|{arm}"] = {
                    "denominator_donor_segment_ge_60s": den,
                    "output_has_segment": has,
                    "output_segment_ge_60s": ge,
                    "median_start_shift_cells": (float(np.median(shifts_c))
                                                 if shifts_c else None),
                    "median_start_shift_s": (float(np.median(shifts_s))
                                             if shifts_s else None),
                    "median_start_from_end_s": (float(np.median(start_from_end))
                                                if start_from_end else None),
                    "median_duration_s": (float(np.median(durations))
                                          if durations else None),
                    "median_depth_w": (float(np.median(depths))
                                       if depths else None),
                    "median_length_ratio_out_over_donor":
                        (float(np.median(ratios)) if ratios else None),
                }

    # ---------------- troughs (two criteria) -----------------------------
    trough = {}
    for mode in ("start_tol", "overlap"):
        trough[mode] = {}
        for arm in ARMS:
            dt = ot = mt = miss = extra = 0
            derr, werr = [], []
            n_changed = 0
            for r in rows:
                dv = [tuple(x[:2]) for x in r["arms"]["R"]["troughs"]]
                ov = [tuple(x[:2]) for x in r["arms"][arm]["troughs"]]
                dt += len(dv)
                ot += len(ov)
                res = match_troughs(dv, ov, min_n, mode)
                mt += len(res["pairs"])
                miss += res["missed"]
                extra += res["extra"]
                # the superseded v1 greedy only ever used the start rule, so
                # only the start_tol family has a like-for-like v1 reference
                if mode == "start_tol":
                    gm = _greedy_intervals(dv, ov, min_n)
                    if gm["matched"] != len(res["pairs"]):
                        n_changed += 1
                for i, j in res["pairs"]:
                    dd = r["arms"]["R"]["troughs"][i]
                    oo = r["arms"][arm]["troughs"][j]
                    derr.append(abs(dd[2] - oo[2]))
                    werr.append(abs(dd[3] - oo[3]))
            trough[mode][arm] = {
                "donor_troughs": dt, "output_troughs": ot,
                "matched": mt, "missed_donor_trough": miss,
                "extra_false_trough": extra,
                "median_abs_depth_err_w": (float(np.median(derr))
                                           if derr else None),
                "median_abs_width_err_s": (float(np.median(werr))
                                           if werr else None),
                "n_requests_matching_differs_vs_v1_greedy":
                    n_changed if mode == "start_tol" else None,
            }

    # ---------------- low bands ------------------------------------------
    low = {}
    for arm in ARMS:
        tot = Counter()
        for r in rows:
            for k, v in r["arms"][arm]["low"].items():
                tot[k] += v
        n = tot["n"]
        low[arm] = {
            "n_samples": int(n),
            "share_eq_zero": tot["n_eq_zero"] / n if n else None,
            "share_pos_lt_10W": tot["n_pos_lt_10"] / n if n else None,
            "share_lt_10W": tot["n_lt_10"] / n if n else None,
            "share_lt_50W": tot["n_lt_50"] / n if n else None,
            "share_lt_100W": tot["n_lt_100"] / n if n else None,
            "share_lt_200W": tot["n_lt_200"] / n if n else None,
            "share_lt_tau": tot["n_lt_tau"] / n if n else None,
            "pooled_zero_share_of_low_10W": (tot["n_eq_zero"] / tot["n_lt_10"]
                                             if tot["n_lt_10"] else None),
            "median_share_lt_10W_per_request": float(np.median(
                [r["arms"][arm]["low"]["n_lt_10"] / r["arms"][arm]["low"]["n"]
                 if r["arms"][arm]["low"]["n"] else 0.0 for r in rows])),
            "n_nonfinite_samples": int(sum(r["arms"][arm]["nonfinite"]
                                           for r in rows)),
        }

    # ---------------- segment counts and path match ----------------------
    path = {}
    for arm in ARMS:
        path[arm] = {}
        for fam, pkey in (("coarse", "coarse_path"),
                          ("layer_anchored", "layer_path"),
                          ("layer_unanchored", "layer_path")):
            exact = sum(1 for r in rows
                        if r["arms"][arm][fam]["path"] == r["tgt"][pkey])
            runs_equal = sum(1 for r in rows
                             if r["arms"][arm][fam]["n_runs"]
                             == len(r["tgt"][pkey]))
            path[arm][fam] = {
                "n_requests": len(rows),
                "path_exact": int(exact),
                "path_exact_rate": exact / len(rows) if rows else None,
                "n_requests_equal_run_count": int(runs_equal),
                "mean_abs_run_count_err": float(np.mean(
                    [abs(r["arms"][arm][fam]["n_runs"] - len(r["tgt"][pkey]))
                     for r in rows])),
            }

    return {"channel": sid, "tag": tag, "sample_seconds": step,
            "n_requests": len(rows), "n_distinct_donors":
                len({r["activity"] for r in rows}),
            "tolerances": {"cells": list(NATIVE_TOLS),
                           "seconds": list(PHYS_TOLS_S),
                           "resolved": tols,
                           "cell_rounding": "ceil(seconds / sample_step)"},
            "probe": {"tau_w": tau, "minimum_detail_duration_cells": min_n,
                      "high_w": LR.HIGH_W,
                      "coarse_vocab_k": int(len(clz["centers"])),
                      "layered_has_interior_boundary": bool(len(lblocks) > 1)},
            "boundary": boundary, "boundary_impact_vs_greedy": impact,
            "dwell": dwell, "terminal": term, "troughs": trough,
            "low_bands": low, "path": path, "rows": rows}


def _greedy_intervals(donor, out, tol):
    """v1's greedy interval match (start tolerance only), for the impact count."""
    used = [False] * len(out)
    n = 0
    for i, (a, _b) in enumerate(donor):
        best, bd = None, None
        for j, (c, _d) in enumerate(out):
            if used[j] or abs(c - a) > tol:
                continue
            if bd is None or abs(c - a) < bd:
                best, bd = j, abs(c - a)
        if best is not None:
            used[best] = True
            n += 1
    return {"matched": n}


# ============================================================ reproduction
def _close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is b
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))
    except (TypeError, ValueError):
        return a == b


def reproduce_unchanged(res, old, old_readout):
    """Fields whose definition did NOT change must reproduce the v1 numbers.

    Only the path-exact counts, the two terminal identities that already
    existed, and the pooled zero-share are checked here. Everything else in
    this script is either a new definition or one the v2 matcher is meant to
    change; those are reported in the impact table instead.
    """
    out, n_eq, n_diff = {}, 0, 0

    def note(chk, key, new, oldv, eq_fn):
        nonlocal n_eq, n_diff
        eq = bool(eq_fn(new, oldv))
        chk[key] = {"new": new, "old": oldv, "equal": eq}
        if eq:
            n_eq += 1
        else:
            n_diff += 1

    for sid, r0 in res.items():
        chk = {}
        for arm in ARMS:
            ro = old_readout.get(sid, {}).get(arm, {})
            for fam, rk in (("coarse", "coarse"), ("layer_anchored", "layer")):
                if rk in ro and "path_exact" in ro[rk]:
                    note(chk, f"{arm}|path_exact|{fam}",
                         r0["path"][arm][fam]["path_exact"],
                         ro[rk]["path_exact"], lambda x, y: int(x) == int(y))
            oc = old.get(sid, {})
            for tkey, okey in (("10W|terminal_strict", "10W"),
                               ("200W|terminal_strict", "200W"),
                               ("10W|last_any", "10W|last"),
                               ("200W|last_any", "200W|last")):
                v = oc.get("terminal_low", {}).get(f"{okey}|{arm}")
                if v is None:
                    continue
                note(chk, f"{arm}|{tkey}|output_ge_60s",
                     r0["terminal"][f"{tkey}|{arm}"]["output_segment_ge_60s"],
                     v["output_segment_ge_60s"], lambda x, y: int(x) == int(y))
            ol = oc.get("low_composition", {}).get(arm)
            if ol:
                note(chk, f"{arm}|pooled_zero_share_of_low",
                     r0["low_bands"][arm]["pooled_zero_share_of_low_10W"],
                     ol["pooled_zero_share_of_low"], _close)
        out[sid] = chk
    return {"n_equal": n_eq, "n_differ": n_diff, "rows": out}


# ================================================================== main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--out", default=str(OUT / "c1_dw_match_v2.json"))
    a = ap.parse_args()

    tests = self_test()
    print(f"self-test: {len(tests)} checks passed", flush=True)
    if a.self_test_only:
        print(json.dumps(tests, indent=1))
        return 0

    rep = json.loads(REPRESENTATION.read_text(encoding="utf-8"))
    old, old_readout = {}, {}
    if OLD_RESCORE.exists():
        old = json.loads(OLD_RESCORE.read_text(encoding="utf-8")) \
            .get("channels_result", {})
    if OLD_READOUT.exists():
        old_readout = json.loads(OLD_READOUT.read_text(encoding="utf-8")) \
            .get("channels_result", {})

    res = {}
    for sid, c in CHANNELS.items():
        if a.only and sid not in a.only:
            continue
        res[sid] = run_channel(sid, c, rep, a.limit)
        r0 = res[sid]
        imp = r0["boundary_impact_vs_greedy"]["coarse"]
        t = r0["terminal"]
        print(f"{sid} n={r0['n_requests']} donors={r0['n_distinct_donors']} "
              f"| coarse@cells_1 A42="
              f"{r0['boundary']['coarse']['cells_1']['PG_A_s42']['tp']}"
              f"/{r0['boundary']['coarse']['cells_1']['PG_A_s42']['n_output_boundaries']}"
              f" B={r0['boundary']['coarse']['cells_1']['PG_B']['tp']}"
              f"/{r0['boundary']['coarse']['cells_1']['PG_B']['n_output_boundaries']}"
              f" | impact@cells_1 changed_requests A42="
              f"{imp['cells_1']['PG_A_s42']['n_requests_matching_differs']}"
              f" B={imp['cells_1']['PG_B']['n_requests_matching_differs']}"
              f" | layer_bnds B@overlap_na="
              f"{r0['boundary']['layer_unanchored']['cells_1']['PG_B']['tp']}"
              f" | term200 strict B="
              f"{t['200W|terminal_strict|PG_B']['output_segment_ge_60s']}"
              f"/{t['200W|terminal_strict|PG_B']['denominator_donor_segment_ge_60s']}"
              f" | trough overlap B="
              f"{r0['troughs']['overlap']['PG_B']['matched']}"
              f"/{r0['troughs']['overlap']['PG_B']['donor_troughs']}",
              flush=True)

    repro = (reproduce_unchanged(res, old, old_readout)
             if (a.limit is None and (old or old_readout)) else {})
    if repro:
        print(f"reproduction of unchanged fields vs v1 rescore: "
              f"{repro['n_equal']} equal, {repro['n_differ']} differ",
              flush=True)

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "protocol": PROTOCOL,
        "status": "post-hoc development diagnostic; definitions fixed in the "
                  "module docstring before the run, but the wave-forms already "
                  "existed",
        "representation_id": rep.get("representation_id", "layered_v1"),
        "self_test_passed": sorted(tests),
        "n_self_tests": len(tests),
        "registration_sha256": sha(_REPO / "config/dataset_simulation" /
                                   "c1_dw_layered_training_registration_2026-11-01.json"),
        "representation_sha256": sha(REPRESENTATION),
        "superseded_greedy_script_sha256": sha(
            _REPO / "scripts/dsr1/c1_dw_layered_contrast_rescore.py"),
        "v2_script_sha256": sha(Path(__file__)),
        "limit": a.limit, "channels": a.only,
        "reproduction_of_unchanged_fields": repro,
        "channels_result": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                            for k, v in res.items()},
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    rp = p.with_name(p.stem + "_rows.json")
    rp.write_text(json.dumps({k: v["rows"] for k, v in res.items()},
                             ensure_ascii=False) + "\n",
                  encoding="utf-8", newline="\n")
    try:
        shown = p.resolve().relative_to(_REPO)
    except ValueError:
        shown = p
    print("wrote", shown, "sha16", sha(p)[:16],
          "| rows sha16", sha(rp)[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
