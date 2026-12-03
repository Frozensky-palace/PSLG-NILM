"""Rechoose a feasible measured prefix at identical total programme length."""
import json
from ast import literal_eval

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measured_piece_planner import Library, Meter, find_length, realize
from programme_at_launch import OUT, ROOT, SOURCES, features


def choose_prefix(lib, count, ending, size):
    pool=[uid for uid in lib.by_id if lib.ends[uid]==ending]
    exact=[uid for uid in pool if len(lib.highs[uid])==count]
    ref=exact or pool or list(lib.by_id)
    center=np.median([lib.highs[uid][0][0] for uid in ref])
    ordered=sorted(lib.pooled[0],key=lambda p:(abs(p.size-center),p.activity))
    tails=[p for p in lib.pooled[2] if lib.ends[p.activity]==ending]
    for prefix in ordered:
        seq=find_length([[prefix]]+[lib.pooled[1]]*(count-1)+[tails],size,size,size)
        if seq:
            return [p for p in seq if p.size], ref, center
    raise AssertionError("A witnessed exact total length should remain attainable")


def main():
    cases=pd.read_csv(OUT/"missing_cases.csv").query("status=='composed'")
    scores=pd.read_csv(OUT/"per_activity.csv")
    old_plans=json.loads((OUT/"missing_pieces.json").read_text())
    new_plans, new_waves, records = {}, {}, []
    with np.load(OUT/"missing_waveforms.npz") as before:
        for name,path,tz,dt in SOURCES:
            group=cases[cases.device==name]
            if group.empty:
                continue
            n=int(scores.loc[scores.device==name,"n_history"].iloc[0])
            base=ROOT/path
            hist=pd.read_csv(base/"activity_manifest.csv").sort_values("start_ns").iloc[:n]
            def load_wave(uid):
                with np.load(base/"activities"/(uid+".npz")) as f:
                    return f["grid_power_w"]
            lib=Library({uid:load_wave(uid) for uid in hist.activity_id}, Meter(dt,1000,60,60))
            for wavekey,subset in group.groupby("wavekey"):
                request=literal_eval(subset.truth.iloc[0])
                _,count,ending=request
                old=before[wavekey]
                size=len(old)
                pieces,ref,center=choose_prefix(lib,count,ending,size)
                new,positions,wh,steps=realize(lib,pieces)
                rc,energy,first=features(new,dt)
                assert len(new)==size and rc==request and np.isclose(energy,wh)
                assert positions==lib.meter.spans(new)
                new_plans[wavekey]=[[p.activity,p.start,p.stop] for p in pieces]
                new_waves[wavekey]=new
                for r in subset.itertuples():
                    real=load_wave(r.target)
                    rc2,ew,ef=features(real,dt)
                    assert rc2==request
                    records.append(dict(device=name,block=r.block,target=r.target,wavekey=wavekey,
                                        n_early_reference=len(ref),early_median_s=center*dt,
                                        first_before_s=features(old,dt)[2],first_after_s=first,first_real_s=ef,
                                        old_first_ae=r.first_ae,new_first_ae=abs(first-ef),
                                        old_wh_ae=r.wh_ae,new_wh_ae=abs(energy-ew),same_length=True))
                if name=="UK" and wavekey==sorted(group.wavekey.unique())[0]:
                    refid=subset.target.iloc[0]
                    fig,ax=plt.subplots(3,1,figsize=(8,5.6),sharex=True,layout="constrained")
                    for a,y,title in zip(ax,(load_wave(refid),old,new),
                                         ("Observed activity "+refid,"Length-only assembly","Historical first-platform preference")):
                        a.plot(np.arange(len(y))*dt/60,y,lw=.85)
                        a.set(ylabel="W",title=title)
                    ax[-1].set_xlabel("Minutes since launch")
                    fig.savefig(OUT/"uk_first_platform.png",dpi=150)
                    plt.close(fig)
    assert set(old_plans)==set(new_plans)
    (OUT/"first_platform_plans.json").write_text(json.dumps(new_plans,indent=2),encoding="utf-8")
    np.savez_compressed(OUT/"first_platform_waves.npz",**new_waves)
    df=pd.DataFrame(records)
    df.to_csv(OUT/"first_platform_cases.csv",index=False)
    print(df.groupby(["device","block"])[["old_first_ae","new_first_ae","old_wh_ae","new_wh_ae"]].mean().round(2))
    print(df.groupby("wavekey")[["n_early_reference","early_median_s","first_before_s","first_after_s"]].first())


if __name__=="__main__":
    main()
