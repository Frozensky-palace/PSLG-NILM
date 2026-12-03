"""Recover the original historical search pool and apply the same window before menu pruning."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

import kitchen_timing_dec03 as timing
from kitchen_dishwasher_dec03 import stats
from schedule_library_dec03 import select, stretch
from household_meter_peak_bounds_dec03 import gain_bounds
from dw_platform_windows_dec03 import SOURCE, HOUSE, digest, direction

OUT = Path("runs/dsr1/dw_window_pool_dec03")
FIVE = Path("runs/dsr1/dw_platform_windows_dec03")
REG = Path("docs/dataset_simulation/dw_window_pool_dec03.md")


def plan():
    OUT.mkdir(exist_ok=False)
    for p,h in json.loads((SOURCE/"dishwasher_lock.json").read_text()).items():
        assert digest(Path(p))==h
    earlier = pd.read_csv(SOURCE/"dishwasher_groups.csv").query("period=='early' and reason=='ok'")
    jobs=json.loads((SOURCE/"dishwasher_choices.json").read_text())
    five={r["activity"]:r for r in json.loads((FIVE/"choices.json").read_text()) if r["policy"]=="60s"}
    records=[]; exported={}
    with np.load(SOURCE/"dishwasher_measured.npz") as obs,np.load(SOURCE/"dishwasher_candidates.npz") as frozen:
        bank={r.activity:obs[r.activity] for r in earlier.itertuples()}
        sig={uid:stats(y) for uid,y in bank.items()}
        for j in jobs:
            t=j["target"];uid=t["activity"];n=t["stop"]-t["start"]
            allowed=[k for k in bank if k.startswith(t["home"]+"_") and k.split("_")[1]<t["day"] and
                     (sig[k]["platforms"],sig[k]["ending"])==(t["platforms"],t["ending"])]
            ordered=sorted(allowed,key=lambda k:(abs(np.log(len(bank[k])/n)),k))
            names=[];ys=[];states=[]
            for k in ordered[:25]:
                y=stretch(bank[k],n);s=stats(y)
                if (s["platforms"],s["ending"])==(t["platforms"],t["ending"]):
                    ys.append(y);names.append(k);states.append(s)
            ids=select([s["edges"] for s in states])["spread5"]
            assert len(allowed)==j["before"] and len(names)==j["valid"]
            assert [names[i] for i in ids]==[p["donor"] for p in j["options"]]
            for i,p in zip(ids,j["options"]):
                assert np.array_equal(ys[i],frozen[p["key"]])
            if not names:
                records.append(dict(home=t["home"],activity=uid,status="no_plan"));continue
            ref=np.asarray(states[0]["edges"])
            compatible=[i for i,s in enumerate(states) if np.abs(np.asarray(s["edges"])-ref).max(initial=0)*5<=60]
            small=[i for i in ids if i in compatible]
            old=ids[five[uid]["selected"]]
            assert old==min(small,key=lambda i:states[i]["wh"])
            best=min(compatible,key=lambda i:states[i]["wh"])
            assert states[best]["wh"]<=states[old]["wh"]+1e-6
            records.append(dict(home=t["home"],activity=uid,status="ok",pool=len(names),full_count=len(compatible),
                five_count=len(small),base=names[0],old=names[old],new=names[best],extra_wh=states[old]["wh"]-states[best]["wh"]))
            for key,i in (("base",0),("old",old),("new",best)):exported[uid+"_"+key]=ys[i]
    f=OUT/"selection.csv";pd.DataFrame(records).to_csv(f,index=False)
    z=OUT/"selected.npz";np.savez_compressed(z,**exported)
    inputs=[f,z,Path(__file__),REG,FIVE/"lock.json",FIVE/"choices.json",SOURCE/"dishwasher_lock.json"]
    (OUT/"lock.json").write_text(json.dumps({str(p):digest(p) for p in inputs},indent=2))


def score():
    for p,h in json.loads((OUT/"lock.json").read_text()).items():assert digest(Path(p))==h
    with tables.open_file("datasets/refit.h5") as db,(OUT/"train_read.jsonl").open("w") as log:
        days,_=timing.base.read_days(db,timing.source_rows("late"),"late",log)
    assert digest(OUT/"train_read.jsonl")==digest(SOURCE/"kitchen_late_read.jsonl")
    targets={j["target"]["activity"]:j["target"] for j in json.loads((SOURCE/"dishwasher_choices.json").read_text())}
    decisions=pd.read_csv(OUT/"selection.csv").query("status=='ok'")
    oldscore=pd.read_csv(FIVE/"starts.csv").query("policy=='60s' and status=='ok'").set_index("activity")
    rows=[];examples={}
    with np.load(SOURCE/"dishwasher_measured.npz") as obs,np.load(OUT/"selected.npz") as selected:
        for d in decisions.itertuples():
            uid=d.activity;t=targets[uid];a,b=t["start"],t["stop"];actual=obs[uid]
            grid=days[d.home,t["day"]]; kitchen=grid[1:].sum(axis=0,dtype=float)
            h=grid[0,a-3:b+3].astype(float)-kitchen[a-3:b+3]-np.r_[t["pre"],actual,t["post"]]
            bad=np.convolve((h < -1e-6).astype(int),np.ones(7,int),"valid")>0
            lo=np.where(bad,0,np.maximum(h[3:-3],0))+kitchen[a:b]
            hi=np.where(bad,grid[0,a:b],np.maximum(h[3:-3],0))+kitchen[a:b]
            y0=selected[uid+"_base"];s0=stats(y0)
            for arm in ("old","new"):
                y=selected[uid+"_"+arm];s=stats(y);lower,upper=gain_bounds(y0,y,lo,hi)
                edges=np.abs(np.asarray(t["edges"])-np.asarray(s["edges"]))
                err=edges.max()*5 if edges.size else np.nan
                saving=s0["wh"]-s["wh"]
                assert len(y)==len(actual) and (s["platforms"],s["ending"])==(t["platforms"],t["ending"])
                if arm=="old":
                    o=oldscore.loc[uid]
                    assert np.allclose([o.lower_w,o.upper_w,o.saved_wh],[lower,upper,saving],atol=1e-6,rtol=0)
                ref_err=abs(np.asarray(s0["edges"])-np.asarray(t["edges"])).max(initial=0)*5
                rows.append(dict(activity=uid,home=d.home,policy=arm,alternative=(d.five_count if arm=="old" else d.full_count)>1,
                    donor=getattr(d,arm),switched=getattr(d,arm)!=d.base,saved_wh=saving,hit60=err<=60,
                    lost=bool(ref_err<=60 and err>60),gained=bool(ref_err>60 and err<=60),edge_error_s=err,
                    energy_abs_wh=abs(s["wh"]-t["wh"]),valley_abs_s=abs(s["valley_s"]-t["valley_s"]),
                    gain_lo_w=lower,gain_hi_w=upper,dir=direction(lower,upper)))
            if d.home not in examples or d.extra_wh>examples[d.home][0]:
                examples[d.home]=(d.extra_wh,uid,actual,selected[uid+"_old"],selected[uid+"_new"])
    df=pd.DataFrame(rows);df.to_csv(OUT/"paired.csv",index=False)
    fig,axes=plt.subplots(3,1,figsize=(10,8),layout="constrained")
    for ax,(h,(wh,uid,*ys)) in zip(axes,sorted(examples.items())):
        for y,label in zip(ys,["Measured","Window after pruning","Window before pruning"]):
            ax.plot(np.arange(len(y))*5/60,y,lw=.9,label=label)
        ax.set(title=f"House {HOUSE[h]} | {uid} | additional saving {wh:.1f} Wh",ylabel="Power (W)",xlabel="Minutes from start")
        ax.legend(fontsize=8,ncol=3)
    fig.savefig(OUT/"curves.png",dpi=145);plt.close(fig)
    print(df.groupby(["home","policy"]).agg(n=("activity","size"),alternatives=("alternative","sum"),
        switches=("switched","sum"),wh=("saved_wh","sum"),hit=("hit60","sum"),lost=("lost","sum"),gained=("gained","sum"),
        valley=("valley_abs_s","mean"),energy=("energy_abs_wh","mean")).round(2))
    print(df.groupby(["home","policy","dir"]).size().unstack(fill_value=0))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["plan","score"]);a=p.parse_args()
    if a.stage=="plan":plan()
    else:
        if (OUT/"paired.csv").exists():raise FileExistsError(OUT/"paired.csv")
        score()
