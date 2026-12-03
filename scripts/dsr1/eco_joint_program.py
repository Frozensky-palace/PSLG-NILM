"""Select an intact dishwasher programme at launch, carry its identity thereafter."""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measured_piece_planner import Meter

BASE=Path("runs/dsr1/c1_adapted_b_20261030/dw_eco_b2m5")
OUT=Path("runs/dsr1/eco_joint_program_20261202")
METER=Meter(1,1000,60,60)
ARMS={"start_only":(),"duration":("bucket",),"shape":("platforms","ending"),
      "coarse":("bucket","platforms","ending")}


def properties(w):
    spans=METER.spans(w)
    return dict(bucket=len(w)//1800,platforms=len(spans),ending=METER.ending(w)[0],
                first=spans[0][0] if spans else None,peak=w.max(),wh=w.sum()/3600)


def select(catalogue,start_ns,request):
    ranked=sorted(catalogue,key=lambda k:hashlib.sha256(
        f"joint-program-v1|{start_ns}|{k}".encode()).digest())
    return [k for k in ranked if all(catalogue[k][f]==v for f,v in request.items())]


def render_window(wave,start_ns,window_ns,length_s):
    if (window_ns-start_ns)%10**9:
        raise ValueError("1 s grid requires whole-second offsets")
    left=(window_ns-start_ns)//10**9
    overlap_begin=max(left,0)
    overlap_end=min(len(wave),left+length_s)
    result=np.zeros(length_s,dtype=float)
    if overlap_end>overlap_begin:
        result[overlap_begin-left:overlap_end-left]=wave[overlap_begin:overlap_end]
    return result


def errors(pred,truth):
    return dict(wh_ae=abs(pred["wh"]-truth["wh"]),peak_ae=abs(pred["peak"]-truth["peak"]),
                platform_ae=abs(pred["platforms"]-truth["platforms"]),
                first_ae=abs(pred["first"]-truth["first"]) if None not in (pred["first"],truth["first"]) else np.nan,
                end_match=pred["ending"]==truth["ending"],request_match=all(pred[k]==truth[k] for k in ARMS["coarse"]))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(BASE/"activity_manifest.csv").sort_values("start_ns")
    cut=pd.Timestamp("2012-08-01",tz="Europe/Zurich").value
    end=pd.Timestamp("2012-10-01",tz="Europe/Zurich").value
    bank={};catalog={};saved={};records=[];alternatives=[];den=[]
    for r in table.itertuples():
        early=r.end_ns<=cut
        if not early and not (cut<=r.start_ns<r.end_ns<=end):
            continue
        with np.load(BASE/"activities"/(r.activity_id+".npz")) as storage:
            w=storage["grid_power_w"]
            assert storage["grid_start_ns"][0]==r.start_ns and len(w)*10**9==r.end_ns-r.start_ns
        true=properties(w)
        if early:
            bank[r.activity_id]=w;catalog[r.activity_id]=true
            continue
        saved[r.activity_id+"__real"]=w
        for arm,keys in ARMS.items():
            req={k:true[k] for k in keys}
            candidates=select(catalog,r.start_ns,req)
            rec=dict(target=r.activity_id,start_ns=r.start_ns,end_ns=r.end_ns,arm=arm,
                     donor=candidates[0] if candidates else "",status="ok" if candidates else "unsupported",
                     n=len(candidates),**{"request_"+k:v for k,v in req.items()})
            records.append(rec)
            if not candidates:
                rec["reason"]="; ".join(f"{k} alone supported by {sum(v[k]==req[k] for v in catalog.values())}" for k in keys)
                continue
            donor=candidates[0]
            y=bank[donor];saved[r.activity_id+"__"+arm]=y
            rec.update(errors(catalog[donor],true))
            parts=[render_window(y,r.start_ns,r.start_ns+i*10**9,min(1800,len(y)-i)) for i in range(0,len(y),1800)]
            np.testing.assert_array_equal(np.concatenate(parts),y)
            for d in candidates:
                alternatives.append(dict(target=r.activity_id,arm=arm,donor=d,**errors(catalog[d],true)))
    f=pd.DataFrame(records);a=pd.DataFrame(alternatives)
    f.to_csv(OUT/"mapping.csv",index=False);a.to_csv(OUT/"alternatives.csv",index=False)
    np.savez_compressed(OUT/"waves.npz",**saved)
    assert len(bank)==19 and f.target.nunique()==15
    common=set(f.query("arm=='coarse' and status=='ok'").target)
    for name,data in (("one",f[f.target.isin(common)]),("all_expected",a[a.target.isin(common)])):
        by=data.groupby(["target","arm"])[list(errors(true,true))].mean().groupby("arm").mean()
        by.to_csv(OUT/(name+".csv"));print(name,by.round(2).to_string())
    print(f.groupby(["arm","status"]).size().to_string())
    fig,ax=plt.subplots(2,1,figsize=(9,5.8),layout="constrained")
    for axis,uid in zip(ax,sorted(common)[:2]):
        for arm,c in [("real","#254455"),("start_only","#c77c2f"),("coarse","#30847a")]:
            y=saved[uid+"__"+arm]
            axis.plot(np.arange(len(y))/60,y,lw=.9,alpha=.85,color=c,label=arm)
        axis.set(title=uid,xlabel="Minutes after launch",ylabel="Dishwasher W");axis.legend(fontsize=8)
    fig.savefig(OUT/"examples.png",dpi=145);plt.close(fig)


if __name__=="__main__":main()
