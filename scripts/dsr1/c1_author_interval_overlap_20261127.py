"""Describe interval agreement on the saved 44 training-side reviews."""
from collections import Counter
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

import c1_resource_bridge_20261119 as bridge
from c1_resource_bundle import ResourceBundle

ROOT = bridge.ROOT
OUT = ROOT / "artifacts_local/c1_two_level_author_review_20261127"
SNAP = OUT / "review_4db3ae7f5415.json"
FROZEN = ROOT / "artifacts_local/c1_two_level_fresh_train_20261119/results.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signature(q):
    return {k: q[k] for k in ("key", "start", "end", "kind", "status")}


def compare(activity, proposals, additions):
    rows = []
    scores = np.zeros((len(additions), len(proposals)))
    for i, manual in enumerate(additions):
        left, right = manual["start"], manual["end"]
        neighbors = []
        for j, candidate in enumerate(proposals):
            a, b = candidate["start"], candidate["end"]
            overlap = max(0, min(right, b) - max(left, a))
            if overlap:
                iou = overlap / (max(right, b) - min(left, a))
                scores[i, j] = iou
                neighbors.append(dict(key=candidate["key"], intersection=overlap, iou=iou,
                                      start_delta_cells=a-left, end_delta_cells=b-right))
        rows.append(dict(id=activity, manual=signature(manual), overlaps=neighbors))
    matches = {}
    for threshold in (.3, .5, .7):
        valid = scores >= threshold
        cost = valid * (1 + min(scores.shape) + scores)
        ii, jj = linear_sum_assignment(cost, maximize=True)
        matches[str(threshold)] = [(additions[i]["key"], proposals[j]["key"])
                                   for i, j in zip(ii, jj) if valid[i, j]]
    return rows, matches


def main():
    snap = load(SNAP)
    assert bridge.sha(SNAP).startswith("4db3ae7f5415")
    src = {r["id"]: r for r in load(FROZEN)["records"]}
    assert set(src) == {r["id"] for r in snap["records"]}
    for name, expected in snap["input_hashes"].items():
        assert bridge.sha(Path(name)) == expected
    stats = {}
    rows = []
    details = {}
    for rec in snap["records"]:
        aid = rec["id"]
        source = aid[:2]
        counts = stats.setdefault(source, Counter())
        manual = [q for q in rec["subshape"] if q["key"].startswith("manual-") and q["status"] in ("keep","adjust")]
        saved = {q["key"]: q for q in rec["subshape"]}
        proposals = [dict(q, key=f"s{i}", status=saved[f"s{i}"]["status"]) for i,q in enumerate(src[aid]["layers"]["subshape"])]
        assert all(q["candidate"] == saved[q["key"]]["candidate"] for q in proposals)
        comparisons, matches = compare(aid, proposals, manual)
        rows.extend(comparisons)
        details[aid] = dict(proposals=list(map(signature, proposals)), manual=list(map(signature, manual)), matches=matches)
        counts.update(dict(activities=1, proposals=len(proposals), manual=len(manual),
                           rejected=sum(q["status"]=="reject" for q in proposals)))
        for row in comparisons:
            neighbors = row["overlaps"]
            best = max((n["iou"] for n in neighbors), default=0)
            counts["none" if not neighbors else "below_half" if best<.5 else "half_plus"] += 1
            counts["multiple_overlaps"] += len(neighbors)>1
        for threshold, pairs in matches.items():
            counts["paired_"+threshold] += len(pairs)
    data = dict(snapshot_sha256=bridge.sha(SNAP), frozen_sha256=bridge.sha(FROZEN),
                definition="Positive overlap in same activity using [start,end). Matching maximizes count above IoU threshold then total IoU. All frozen internal proposals included.",
                source_counts=stats, activities=details, manual_overlap_rows=rows)
    (OUT/"interval_overlap.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(stats,ensure_ascii=False))
    bundle = ResourceBundle(ROOT/bridge.BUNDLE, ROOT, bridge.sha(bridge.BUNDLE))
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"axes.unicode_minus":False})
    fig, axes = plt.subplots(3,1,figsize=(11,8.8),layout="constrained")
    for ax, (aid, left, right, title) in zip(axes, [
        ("D3-act_0008",88,148,"同一段真实曲线：算法选中间，审核选中间两侧"),
        ("D3-act_0008",288,342,"同一活动的后段：人工标出一段，原建议无覆盖"),
        ("D3-act_0143",103,203,"另一条活动：有一对明显重叠，端点仍有偏差")]):
        activity=bundle.replay_activity("D3",aid[3:])
        assert activity["waveform_sha256"]==src[aid]["power_sha256"]
        dt=activity["step_s"]/60
        wave=activity["power_w"][left:right]
        ax.plot((np.arange(left,right)+.5)*dt,wave,color="#263444",lw=1.5)
        for layer,y,color,label in [("proposals",.92,"#c97724","原算法建议"),("manual",.81,"#187e83","人工补标")]:
            ax.text(.005,y,label,color=color,transform=ax.transAxes,va="center",fontsize=9,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.85))
            for index, q in enumerate(details[aid][layer]):
                if q["end"]>left and q["start"]<right:
                    ax.plot(np.array([q["start"],q["end"]])*dt,[y+.027*(index%3)]*2,transform=ax.get_xaxis_transform(),color=color,lw=5,solid_capstyle="butt")
        ax.set_xlim(left*dt,right*dt)
        ax.set_ylim(wave.min()-10,wave.max()+(wave.max()-wave.min())*.45+10)
        ax.set_title(f"{aid}    {title}",loc="left");ax.set_ylabel("功率 / W");ax.set_xlabel("活动内时间 / 分钟")
    fig.savefig(OUT/"refit_author_examples.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
