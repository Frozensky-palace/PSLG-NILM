"""Intent-only planning, followed by independent native-grid replay readback."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import c1_resource_bridge_20261119 as B

ROOT=B.ROOT
LOCAL=ROOT/"artifacts_local"
PACK=LOCAL/"c1_dts_projection_fit_20261127"
OUT=ROOT/"runs/dsr1/two_stage_intent_20261201"
SOURCES={
    "D1":("c1_dw_four_source_20261031/dw_ukdale_h1m6",6),
    "D2":("c1_dw_snm_recovery_20261031/dw_snm_b01m1",5),
    "D3":("c1_dw_four_source_20261031/dw_refit_b15m7",7),
    "D4":("c1_adapted_b_20261030/dw_eco_b2m5",1)}


def readback(w,dt):
    edges=np.diff(np.r_[False,w>=1000,False].astype(int))
    lengths=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    n=(60+dt-1)//dt
    weights=np.full(n,dt);weights[0]=60-(n-1)*dt
    tail=float(np.average(w[-n:],weights=weights))
    return dict(seconds=len(w)*dt,count=int((lengths*dt>=60).sum()),
                end="low" if tail<=200 else "high" if tail>=1000 else "middle",tail_w=tail)


def wave(sid,uid):
    p=ROOT/"runs/dsr1"/SOURCES[sid][0]/"activities"/(uid+".npz")
    with np.load(p,allow_pickle=False) as z:return z["grid_power_w"].astype(float)


def passes(result,minutes,repeat,end):
    return abs(result["seconds"]-minutes*60)<=minutes*6 and result["count"]==repeat and result["end"]==end


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train=B.read(PACK/"training_ids.json")
    assert B.sha(PACK/"training_pack.npz")==train["sha"]
    ids=set(train["activities"])
    omitted={r["id"] for r in B.read(LOCAL/"c1_two_level_fresh_train_20261119/registration.json")["selected"]}
    assert len(ids)==796 and len(omitted)==44 and ids.isdisjoint(omitted)
    catalog={};rows=[]; plans={}
    for sid,(directory,dt) in SOURCES.items():
        frame=pd.read_csv(ROOT/B.INVENTORIES[sid])
        assert set(frame.source_partition)=={"train"}
        cards={}
        for uid,g in frame.groupby("cycle_id"):
            if sid+"-"+uid not in ids:continue
            g=g.sort_values("start_sample")
            l=g.start_sample.to_numpy();r=g.end_sample_exclusive.to_numpy()
            assert l[0]==0 and np.array_equal(l[1:],r[:-1]) and np.all(r>l)
            coarse=np.repeat(g.mean_power_w.to_numpy(),r-l)
            cards[uid]=readback(coarse,dt)
            catalog[sid+"-"+uid]=dict(slots=g[["start_sample","end_sample_exclusive","state_label","mean_power_w","max_power_w"]].to_dict("records"),dt=dt,**cards[uid])
        for minutes,repeat,end in itertools.product((60,90,120),(1,2,3),("low","high")):
            rid=f"{sid}-{minutes}m-{repeat}-{end}"
            by_duration=sorted((u for u,c in cards.items() if abs(c["seconds"]-minutes*60)<=minutes*6),
                               key=lambda u:(abs(cards[u]["seconds"]-minutes*60),u))
            exact=[u for u in by_duration if passes(cards[u],minutes,repeat,end)]
            for method,candidates in (("duration",by_duration),("structure",exact)):
                record=dict(source=sid,intent=rid,minutes=minutes,repeat=repeat,end=end,method=method,
                            duration_support=len(by_duration),joint_support=len(exact))
                if candidates:
                    uid=candidates[0]; c=cards[uid]
                    record.update(donor=sid+"-"+uid,status="accepted",plan_ok=passes(c,minutes,repeat,end))
                    plans[rid+"__"+method]=dict(activity=sid+"-"+uid,**catalog[sid+"-"+uid])
                else:
                    record.update(donor="",status="unsupported_structure" if by_duration else "unsupported_duration",plan_ok=False)
                rows.append(record)
    assert set(catalog)==ids and len(rows)==144
    # Freeze both plans before any native donor waveform readback.
    (OUT/"plans.json").write_text(json.dumps(plans,indent=1),encoding="utf8")
    for q in rows:
        q["replay_ok"]=False
        if not q["donor"]:continue
        sid=q["source"];uid=q["donor"][3:];w=wave(sid,uid)
        result=readback(w,SOURCES[sid][1]);plan=catalog[q["donor"]]
        assert len(w)==plan["slots"][-1]["end_sample_exclusive"]
        for s in plan["slots"]:
            native=w[s["start_sample"]:s["end_sample_exclusive"]]
            np.testing.assert_allclose([native.mean(),native.max()],[s["mean_power_w"],s["max_power_w"]],rtol=1e-6,atol=1e-6)
        q.update(replay_ok=passes(result,q["minutes"],q["repeat"],q["end"]),replay_count=result["count"],replay_end=result["end"],replay_tail_w=result["tail_w"])
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"requests.csv",index=False)
    print(frame.groupby(["source","method"]).agg(n=("intent","size"),accepted=("status",lambda s:(s=="accepted").sum()),plan_ok=("plan_ok","sum"),replay_ok=("replay_ok","sum")).to_string())


if __name__=="__main__":main()
