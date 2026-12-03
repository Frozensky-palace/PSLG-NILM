"""Bundle fully observed same-home exit scenes on an exact second clock."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tables
from eco_multi_device_scene import runs
from eco_h2_presence_alignment import SECOND, lower_bound
from c1_redd_partition import build_regions, observed_to_ts

ROOT=Path("runs/dsr1")
OUT=ROOT/"eco_joint_metered_scene_20261202"
SRC=ROOT/"eco_multi_device_scene_20261202"
DW=ROOT/"c1_adapted_b_20261030/dw_eco_b2m5"
METERS={1:"p1",2:"p2",3:"p3",5:"dw",14:"tv"}


def mask_manual(tv,departure):
    altered=tv[10:].copy()
    lost=[]
    for i,j in runs(tv>=30):
        if i>=10+departure and j-i>=10 and (tv[i-10:i]<30).all():
            altered[i-10:j-10]=tv[i-10:i].mean()
            lost.append(i-10)
    return altered,lost


def fit_probability(g,hour,home):
    old=g[(~g.late)&g.idle&(g.lo==g.hi)]
    prior=(old.lo.sum()+.5)/(len(old)+1)
    h=old[old.hour==hour];k=h[h.home==home]
    clock=(h.lo.sum()+4*prior)/(len(h)+4)
    return (h.lo.sum()+4*clock)/(len(h)+4),(k.lo.sum()+4*clock)/(len(k)+4)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    exits=pd.read_csv(ROOT/"eco_h2_label_join_20261202/itinerary_exit_pairs.csv")
    activity=pd.read_csv(DW/"activity_manifest.csv")
    windows=pd.read_csv(SRC/"windows.csv")
    windows=windows[(windows.house==2)&(windows.device=="television")]
    reads=[];saved={};rows=[];audit=[]
    prior_tv=next(v for v in json.loads((SRC/"access.json").read_text()) if v["meter"]==14 and v["house"]==2)
    prior_dw=next(v for v in json.loads((ROOT/"eco_h2_label_join_20261202/access.json").read_text()) if v["channel"]==5)
    with tables.open_file("datasets/eco.h5") as db:
        nodes={m:db.get_node(f"/building2/elec/meter{m}/table") for m in METERS}
        bounds={5:prior_dw["train"],14:prior_tv["train"]}
        for m in (1,2,3):
            regs=build_regions(nodes[m].read(field="index"))
            bounds[m]=(regs[0]["start_ns"],observed_to_ts(sum(r["span_ns"] for r in regs)*6//10,regs)-3600*SECOND)
        for j,e in enumerate(exits.itertuples()):
            q=pd.Timestamp(e.earlier_exit);sid=f"e{j}";data={};start=q.value-10*SECOND;end=q.value+3600*SECOND
            for m,t in nodes.items():
                if start<bounds[m][0] or end>bounds[m][1]:continue
                i,k=lower_bound(t,start),lower_bound(t,end)
                if k-i!=3610:continue
                ts=t.read(i,k,field="index")
                if not np.array_equal(ts,np.arange(start,end,SECOND)):continue
                physical=list(t._v_attrs.values_block_0_kind).index(("power","active"))
                reads.append(dict(key=sid,meter=m,first=i,stop=k,train=list(map(int,bounds[m])),utc=str(pd.Timestamp.now(tz="UTC"))))
                (OUT/"access.json").write_text(json.dumps(reads))
                y=t.read(i,k,field="values_block_0")[:,physical].astype(float)
                if np.isfinite(y).all() and (y>=0).all():data[METERS[m]]=y
            audit.append(dict(key=sid,clock=e.clock,start=str(q),available="|".join(data),valid=len(data)==5))
            if len(data)!=5:continue
            mains=sum(data[x][10:] for x in ["p1","p2","p3"])
            dw=data["dw"][10:];tv=data["tv"][10:];res=mains-dw-tv
            base_tv,bstarts=mask_manual(data["tv"],1800)
            early_tv,estarts=mask_manual(data["tv"],0)
            dw_arms=[]
            cuts=[]
            active=activity[(activity.start_ns<end)&(activity.end_ns>q.value)]
            for t in [1800,0]:
                mod=dw.copy()
                for a in active.itertuples():
                    idx=(a.start_ns-q.value)//SECOND
                    if idx>=t:
                        past=data["dw"][idx:idx+10]
                        mod[idx:min(3600,(a.end_ns-q.value)//SECOND)]=past.mean()
                        if t==0 and idx<1800:cuts.append(a.activity_id)
                dw_arms.append(mod)
            arm_base=res+base_tv;arm_early=res+early_tv
            np.testing.assert_allclose(res+dw+tv,mains,atol=1e-9)
            subset=windows[windows.clock==e.clock]
            eligible=bool((data["tv"][:10]<30).all())
            const,p_home=fit_probability(subset,q.hour,1);_,p_away=fit_probability(subset,q.hour,0)
            late=q>=pd.to_datetime(subset.loc[subset.late,"start"],utc=True).min()
            rec=dict(scene_id=sid,clock=e.clock,earlier_exit=str(q),exit=e.observed_exit,late_tv=late,
                     tv_idle=eligible,p_const=const,p_home=p_home,p_away=p_away,
                     ids="|".join(active.activity_id),dw_ongoing=int((active.start_ns<q.value).sum()),dw_blocked="|".join(cuts),
                     tv_blocked="|".join(map(str,set(estarts)-set(bstarts))),residual_min=res.min(),
                     observed_wh=mains.sum()/3600,base_wh=(arm_base+dw_arms[0]).sum()/3600,early_wh=(arm_early+dw_arms[1]).sum()/3600)
            rows.append(rec)
            for k,v in dict(mains=mains,dw=dw,tv=tv,residual=res,tv_base=base_tv,tv_early=early_tv,
                             base_no_dw=arm_base,early_no_dw=arm_early,dw_base=dw_arms[0],dw_early=dw_arms[1]).items():
                saved[sid+"__"+k]=v
    f=pd.DataFrame(rows);f.to_csv(OUT/"scenes.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"coverage.csv",index=False)
    np.savez_compressed(OUT/"scenes.npz",**saved)
    print(f.groupby(["clock","late_tv"]).size(),f[f.ids!=""][["scene_id","clock","ids","dw_blocked"]].to_string(index=False))


if __name__=="__main__":run()
