"""Separate chronological donor availability, retrospective inventory and repeatability."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eco_joint_valley_planner import BASE, BASELINE, OUT as PRIOR, Bank, Cut, METER, code, fingerprint, solve

OUT = Path("runs/dsr1/eco_valley_donor_extension_20261203")
MODES = ("original_splices","joint","crop")


class Inventory(Bank):
    def __init__(self, ids, waves, limits):
        self.waves={uid:waves[uid] for uid in ids}
        self.codes={uid:code(w) for uid,w in self.waves.items()}
        self.platforms={uid:set(METER.spans(w)) for uid,w in self.waves.items()}
        self.lower,self.upper=limits


def read_training():
    mf=pd.read_csv(BASE/"activity_manifest.csv").set_index("activity_id").sort_values("start_ns")
    prior=json.loads((PRIOR/"provenance.json").read_text())
    plans=json.loads((BASELINE/"platform_edit_pieces.json").read_text())
    for path,expected in prior["inputs"].items():
        assert fingerprint(Path(path))==expected
    early=set(prior["donors"])
    targets={k.rsplit("_",1)[0] for k in plans}
    new=set(mf.index)-early-targets
    assert len(mf)==42 and len(early)==19 and len(targets)==15 and not early&targets
    inventory=mf[["start_ns","end_ns","start_utc","end_utc"]].copy()
    inventory["role"]=["early" if u in early else "request" if u in targets else "disjoint" for u in inventory.index]
    inventory["sha256"]=[fingerprint(BASE/"activities"/(u+".npz")) for u in inventory.index]
    for u,h in prior["donors"].items():
        assert inventory.at[u,"sha256"]==h
    inventory.to_csv(OUT/"training_inputs.csv")
    waves={}
    for uid in inventory.index:
        with np.load(BASE/"activities"/(uid+".npz")) as f:
            waves[uid]=f["grid_power_w"]
            assert int(f["grid_start_ns"][0])==mf.at[uid,"start_ns"]
    return mf,plans,waves,early,new,prior["range_w"]


def run_search(mf,plans,waves,early,new,limits):
    results=[]; joins=[]; coords=[]; arrays={}; cache={}; banks={}
    old_joins=pd.read_csv(PRIOR/"joins.csv")
    template_map=pd.read_csv(PRIOR/"per_request.csv").set_index("request").template
    with np.load(PRIOR/"waves.npz") as old:
        for req,plan in plans.items():
            uid=req.rsplit("_",1)[0]
            base=old[req+"__old"]
            old_splices=np.cumsum([b-a for _,a,b in plan])[:-1]
            historical=set(mf.index[mf.end_ns<=mf.at[uid,"start_ns"]])
            assert uid not in historical and early<=historical
            for lane,ids in (("early",early),("prior_only",historical),("disjoint_inventory",early|new)):
                ids=tuple(sorted(ids))
                bank=banks.setdefault(ids,None)
                if bank is None:
                    bank=banks[ids]=Inventory(ids,waves,limits)
                for mode in MODES:
                    key=ids,int(template_map[req]),mode
                    if key not in cache:
                        if len(old_splices):
                            y,pairs,_,chosen=solve(bank,plan,base,mode)
                        else:
                            y,pairs,chosen=base.copy(),[],[Cut(*p) for p in plan]
                        cache[key]=y,pairs,chosen
                    y,pairs,chosen=cache[key]
                    ref=old_joins[(old_joins.request==req)&(old_joins.arm==mode)].set_index("pos_s")
                    assert np.array_equal(base,np.concatenate([waves[u][a:b] for u,a,b in plan]))
                    assert np.array_equal(y,np.concatenate([bank.wave(c) for c in chosen]))
                    assert code(y)==code(base) and METER.ending(y)[0]==METER.ending(base)[0]
                    assert list(ref.index)==old_splices.tolist()
                    if lane=="early":
                        np.testing.assert_array_equal(y,old[req+"__"+mode])
                    for p in pairs:
                        prev=ref.loc[p["pos_s"]]
                        if lane=="early":
                            assert prev.status==p["status"] and prev.in_range_extendable_pairs==p["in_range_extendable_pairs"]
                        joins.append(dict(lane=lane,mode=mode,request=req,template=template_map[req],library=len(ids),
                             old_left_options=prev.left_candidates,old_right_options=prev.right_candidates,**p))
                    new_ids=sorted({c.uid for c in chosen}-early)
                    delta=max((abs((y[b]-y[b-1])-(base[b]-base[b-1])) for a,b in METER.spans(base) if b<len(y)),default=0.)
                    assert delta<=1e-8
                    results.append(dict(lane=lane,request=req,template=template_map[req],mode=mode,library=len(ids),
                        future_donors=sum(mf.at[u,"end_ns"]>mf.at[uid,"start_ns"] for u in ids),
                        joins=len(pairs),old_good=sum(p["old_excess_w"]==0 for p in pairs),
                        good=sum(p["new_excess_w"]==0 for p in pairs),rescued=sum(p["status"]=="rescued" for p in pairs),
                        partial=sum(0<p["new_excess_w"]<p["old_excess_w"]-1e-8 for p in pairs),
                        no_local=sum(p["status"]=="no_local_pair" for p in pairs),
                        not_extendable=sum(p["status"]=="not_extendable_to_full_request" for p in pairs),
                        conflict=sum(p["status"]=="conflict_with_other_rises" for p in pairs),
                        delta_wh=(y-base).sum()/3600,max_fall_delta_w=delta,
                        changed_s=int((y!=base).sum()),new_selected=",".join(new_ids)))
                    arrays[f"{lane}__{mode}__{req}"]=y
                    coords.extend(dict(lane=lane,mode=mode,request=req,part=i,donor=c.uid,start=c.a,stop=c.b)
                                  for i,c in enumerate(chosen))
    f=pd.DataFrame(results)
    f.to_csv(OUT/"requests.csv",index=False)
    pd.DataFrame(joins).to_csv(OUT/"joins.csv",index=False)
    pd.DataFrame(coords).to_csv(OUT/"coordinates.csv",index=False)
    np.savez_compressed(OUT/"outputs.npz",**arrays)
    print(f.groupby(["lane","mode"])[["joins","good","rescued","partial","no_local","not_extendable"]].sum().to_string())
    return f


def natural_falls(mf,waves,early,new):
    ref_uid="act_0015"
    rows=[]
    for uid,w in waves.items():
        spans=METER.spans(w)
        if len(spans)!=3:
            continue
        (a,b),(c,_)=spans[1:]
        if b-a<10 or c-b<10:
            continue
        pre=np.median(w[b-10:b]);post=np.median(w[b:b+10])
        rows.append(dict(uid=uid,role="early" if uid in early else "disjoint" if uid in new else "request",
            start_ns=mf.at[uid,"start_ns"],day=str(mf.at[uid,"start_utc"])[:10],fall_s=b,high_s=b-a,
            gap_s=c-b,pre_w=pre,post_w=post,fall_w=w[b]-w[b-1],ten_second_step=post-pre))
    frame=pd.DataFrame(rows).set_index("uid").sort_values("start_ns")
    ref=frame.loc[ref_uid]
    assert ref.fall_s==6128 and ref.gap_s==59 and abs(ref.fall_w+888.2225)<1e-6
    frame["similar_width"]=abs(frame.high_s-ref.high_s)<=.2*ref.high_s
    frame["similar_gap"]=abs(frame.gap_s-ref.gap_s)<=.2*ref.gap_s
    frame["similar_pre"]=abs(frame.pre_w-ref.pre_w)<=max(25,.05*abs(ref.pre_w))
    frame["similar_post"]=abs(frame.post_w-ref.post_w)<=max(25,.05*abs(ref.post_w))
    frame["strict"]=frame[["similar_width","similar_gap","similar_pre","similar_post"]].all(axis=1)
    frame["delta_to_reference"]=abs(frame.fall_w-ref.fall_w)
    frame.to_csv(OUT/"falls.csv")
    other=frame.drop(index=ref_uid)
    pairs=[];summary=[]
    for name,g in (("all_train",other),("disjoint",other[other.role=="disjoint"])):
        for k,s in (("same_ordinal",g),("strict_shape",g[g.strict])):
            paired=[]
            for i in range(0,len(s)-1,2):
                x,y=s.iloc[i],s.iloc[i+1]
                diff=abs(x.fall_w-y.fall_w)
                pairs.append(dict(group=name,match=k,uid_1=x.name,uid_2=y.name,absolute_difference_w=diff,
                                  ten_second_difference_w=abs(x.ten_second_step-y.ten_second_step)))
                paired.append(diff)
            summary.append(dict(group=name,match=k,events=len(s),pairs=len(paired),median_pair_w=np.median(paired) if paired else None,
                min_pair_w=min(paired,default=None),max_pair_w=max(paired,default=None),
                median_to_reference_w=s.delta_to_reference.median(),min_fall_w=s.fall_w.min(),max_fall_w=s.fall_w.max()))
    pd.DataFrame(summary).to_csv(OUT/"fall_summary.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"fall_pairs.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    return frame


def plot(frame,waves):
    fig,ax=plt.subplots(2,1,figsize=(9,6.8),layout="constrained")
    plt.rcParams["axes.unicode_minus"]=False
    for uid,r in frame.iterrows():
        if not r.strict:
            continue
        t=int(r.fall_s)
        label="Reference act_0015" if uid=="act_0015" else None
        ax[0].plot(np.arange(-6,7),waves[uid][t-6:t+7],color="black" if label else "#26879b",
                   lw=2 if label else 1,alpha=1 if label else .35,label=label,zorder=3 if label else 1)
    ax[0].set(title="Same meter, strictly matched native falls",xlabel="Seconds relative to fall",ylabel="Measured power (W)")
    ax[0].legend()
    others=frame.drop(index="act_0015").reset_index()
    for flag,col,lab in ((False,"#abb1b4","Ordinal only"),(True,"#16758a","Strict match")):
        sel=others.strict==flag
        ax[1].scatter(others.index[sel],others.loc[sel,"delta_to_reference"],c=col,label=lab)
    ax[1].axhline(3.1905,ls="--",color="#b45827",label="Rejected edit: 3.19 W")
    ax[1].set(title="Absolute difference from the reference one-second fall",xlabel="Training activities in time order",ylabel="Difference (W)",yscale="symlog")
    ax[1].legend()
    fig.savefig(OUT/"native_falls.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    mf,plans,waves,early,new,limits=read_training()
    print("Disjoint donors:",sorted(new))
    run_search(mf,plans,waves,early,new,limits)
    plot(natural_falls(mf,waves,early,new),waves)
