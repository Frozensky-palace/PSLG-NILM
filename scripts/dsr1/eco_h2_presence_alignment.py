"""Audit clocks only for published summer season and the frozen C1-Q1 train interval."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tables


OUT = Path("runs/dsr1/eco_h2_presence_alignment_20261202")
PARTITION = Path("config/dataset_simulation/c1_candidate_qualification_2026-10-30.json")
SECOND = 10**9


def lower_bound(table, key):
    lo, hi = 0, table.nrows
    while lo < hi:
        mid = (lo + hi) // 2
        if table.read(mid, mid + 1, field="index")[0] < key:
            lo = mid + 1
        else:
            hi = mid
    return int(lo)


def main():
    zone = "Europe/Zurich"
    begin, end = [pd.Timestamp(t, tz=zone) for t in ("2012-07-01", "2012-10-01")]
    train = json.loads(PARTITION.read_text(encoding="utf8"))["partitions"]["C1-Q1"]["train"]
    assert train[0] <= begin.value < end.value <= train[1]
    n = (end.value - begin.value) // SECOND
    present = np.ones(n, dtype=bool)
    meters = {1:"phase1", 2:"phase2", 3:"phase3", 5:"dishwasher", 10:"kettle"}
    windows = pd.DataFrame({"start_local": pd.date_range(begin, end, freq="30min", inclusive="left")})
    meta = {}
    with tables.open_file("datasets/eco.h5") as file:
        house = file.root.building2
        devices = house._v_attrs.metadata
        assert [(a["type"], a["meters"]) for a in devices["appliances"] if a["meters"] in ([5], [10])] == [("dish washer", [5]), ("kettle", [10])]
        for i, label in meters.items():
            if i <= 3:
                assert devices["elec_meters"][i]["site_meter"]
            node = file.get_node(f"/building2/elec/meter{i}")
            assert str(node._v_attrs.info["index"]["tz"]) == zone
            table = node.table
            lo, hi = lower_bound(table, begin.value), lower_bound(table, end.value)
            seen = np.zeros(n, dtype=bool)
            for start in range(lo, hi, 500_000):
                stamp = table.read(start, min(start + 500_000, hi), field="index")
                assert np.all((stamp >= begin.value) & (stamp < end.value)) and np.all(stamp % SECOND == 0)
                seen[(stamp - begin.value) // SECOND] = True
            windows[label + "_seconds"] = seen.reshape(-1, 1800).sum(axis=1)
            meta[label] = {"meter": i, "rows": [lo,hi], "unique_seconds": int(seen.sum())}
            present &= seen
    windows["all_seconds"] = present.reshape(-1, 1800).sum(axis=1)
    complete = windows.all_seconds == 1800
    activity_file = Path("runs/dsr1/c1_adapted_b_20261030/dw_eco_b2m5/activity_manifest.csv")
    starts = pd.read_csv(activity_file, usecols=["start_ns"]).start_ns
    inside = starts[(starts >= begin.value) & (starts < end.value)]
    windows["dw_extracted_starts"] = np.bincount((inside-begin.value)//(1800*SECOND), minlength=len(windows))
    meta["start_resource"] = {"sha256":hashlib.sha256(activity_file.read_bytes()).hexdigest(),
                              "summer":len(inside),"in_complete_windows":int(windows.loc[complete,"dw_extracted_starts"].sum())}
    by_day = complete.groupby(windows.start_local.dt.date).sum()
    meta.update(partition_sha256=hashlib.sha256(PARTITION.read_bytes()).hexdigest(), total=len(windows),
                all_complete=int(complete.sum()), partial=int(windows.all_seconds.between(1,1799).sum()),
                absent=int((windows.all_seconds == 0).sum()), days_any_complete=int(by_day.gt(0).sum()),
                days_all_complete=int(by_day.eq(48).sum()), days=len(by_day), occupancy_joined=None)
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT/"windows.csv", index=False)
    by_day.to_csv(OUT/"daily.csv", header=["complete_windows"])
    (OUT/"summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
