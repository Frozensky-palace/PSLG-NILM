"""Describe rejected backgrounds, using only exact rows already read for the score."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from schedule_household_dec03 import EPS, JOBS, NS, OUT


def read_meter(db, source, row, start, n, ledger):
    eco = source == "D4"
    channel = f"building2/elec/meter{row['meter']}" if eco else row["channel"]
    t = db.get_node("/" + channel + "/table")
    a, b = row["rows"]
    ts = t.read(a, b, field="index")
    assert row["train"][0] <= ts[0] <= ts[-1] <= row["train"][1]
    ledger.write(json.dumps(row) + "\n")
    ledger.flush()
    col = list(t._v_attrs.values_block_0_kind).index(("power", "active"))
    watts = t.read(a, b, field="values_block_0")[:, col].astype(float)
    if eco:
        assert np.array_equal(ts, start + NS * np.arange(n, dtype=np.int64))
        return watts
    sec = (ts - start) / NS
    edges = np.arange(n + 1) * 7
    assert sec[0] <= 0 and sec[-1] >= edges[-1]
    knots = np.union1d(edges, sec)
    values = np.interp(knots, sec, watts)
    area = np.r_[0., np.cumsum(np.diff(knots) * (values[1:] + values[:-1]) / 2)]
    return np.diff(area[np.searchsorted(knots, edges)]) / 7


def main():
    jobs = {(j["source"], j["activity"]): j for j in map(json.loads, JOBS.read_text().splitlines())}
    coverage = pd.read_csv(OUT / "coverage.csv")
    curves = {}
    results = []
    for sid, dataset in [("D3", "refit"), ("D4", "eco")]:
        records = {}
        for row in map(json.loads, (OUT / f"{sid}_score_access.jsonl").read_text().splitlines()):
            uid = row["activity"] if sid == "D4" else row["tag"][0]
            records.setdefault(uid, []).append(row)
        subset = coverage[coverage.source.eq(sid) & coverage.status.isin(["negative", "negative_background"])]
        with tables.open_file(f"datasets/{dataset}.h5") as db, (OUT / f"{sid}_residual_access.jsonl").open("w") as log:
            for r in subset.itertuples():
                job = jobs[sid, r.activity]
                dt = job["step_s"]
                keys = [x.get("meter", x.get("channel")) for x in records[r.activity]]
                expected = [1, 2, 3, 5] if sid == "D4" else ["building15/elec/meter1", "building15/elec/meter7"]
                assert keys == expected
                meters = [read_meter(db, sid, row, r.start_ns, job["samples"], log) for row in records[r.activity]]
                household = np.sum(meters[:-1], axis=0)
                device = meters[-1]
                bg = household - device
                mask = bg < (-EPS if sid == "D3" else 0)
                assert mask.any()
                curves[sid, r.activity] = (household, device, dt, np.argmin(bg))
                results.append(dict(source=sid, activity=r.activity, panel=r.panel, worst_deficit_w=-bg.min(),
                                    affected_s=mask.sum() * dt, affected_fraction=mask.mean(),
                                    deficit_wh=-bg[mask].sum() * dt / 3600, device_wh=device.sum() * dt / 3600))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "rejected_backgrounds.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), layout="constrained")
    for ax, (sid, group) in zip(axes, df.groupby("source")):
        r = group.loc[(group.worst_deficit_w - group.worst_deficit_w.median()).abs().idxmin()]
        total, dev, dt, i = curves[sid, r.activity]
        sl = slice(max(0, i - 120 // dt), min(len(dev), i + 120 // dt + 1))
        x = np.arange(len(dev))[sl] * dt / 60
        ax.plot(x, total[sl], label="Household meter(s)", color="#244a71")
        ax.plot(x, dev[sl], label="Dishwasher meter", color="#c66636")
        ax.fill_between(x,total[sl],dev[sl],where=dev[sl]>total[sl],color="#e08d42",alpha=.3)
        ax.set(title=f"{sid} {r.activity} | maximum deficit {r.worst_deficit_w:.1f} W", ylabel="Power (W)", xlabel="Minutes since start")
        ax.legend()
    fig.savefig(OUT / "rejected_backgrounds.png", dpi=145)
    plt.close(fig)
    print(df.groupby("source")[["worst_deficit_w","affected_s","affected_fraction","deficit_wh"]].median())


if __name__ == "__main__":
    main()
