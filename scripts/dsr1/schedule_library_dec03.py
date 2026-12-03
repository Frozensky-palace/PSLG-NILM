"""Compare executable historical dishwasher schedules under three user constraints."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from history_valley_planner_dec03 import CONFIG, PLAN, OUT as PREV, Meter, material, previous_ids, stretch

OUT=PREV.parent/"schedule_library_dec03"
REG=Path("docs/dataset_simulation/schedule_library_dec03.md")
ARMS=("nearest","near5","spread5","all25")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(edges):
    n=len(edges)
    if not n:
        return {arm:[] for arm in ARMS}
    k=min(n,5)
    selected=[0]
    if len(edges[0]):
        timings=np.array(edges).reshape(n,-1)
        distances=np.abs(timings[:,None,:]-timings[None,:,:]).max(axis=2)
        while len(selected)<k:
            distance=distances[:,selected].min(axis=1)
            distance[selected]=-1
            selected.append(int(distance.argmax()))
    else:
        selected=list(range(k))
    return dict(nearest=[0],near5=list(range(k)),spread5=selected,all25=list(range(n)))


def mask(spans,n):
    y=np.zeros(n,dtype=bool)
    for a,b in spans:y[a:b]=True
    return y


def score(job,truth):
    rows=[];n=job["samples"];dt=job["step_s"]
    for arm,indices in job["selection"].items():
        r=dict(source=job["source"],activity=job["activity"],panel=job["panel"],arm=arm,platforms=len(truth),
               candidates=len(indices),seconds=n*dt)
        if indices:
            spans=[job["donors"][i]["spans"] for i in indices]
            probability=np.mean([mask(ed,n) for ed in spans],axis=0)
            r["platform_brier"]=np.mean(np.square(probability-mask(truth,n)))
            if truth:
                target=np.asarray(truth).reshape(-1)
                candidate=np.asarray(spans).reshape(len(indices),-1)
                err=(abs(candidate-target)*dt).max(axis=1)
                lower=candidate.min(axis=0);upper=candidate.max(axis=0)
                widths=(upper-lower)*dt
                r.update(best_max_error_s=int(err.min()),hit_60=int(err.min()<=60),hit_300=int(err.min()<=300),
                         entire_envelope=int(np.all((lower<=target)&(target<=upper))),
                         mean_width_s=widths.mean(),mean_width_fraction=widths.mean()/(n*dt))
        rows.append(r)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    config=json.loads(CONFIG.read_text())["routes"];plans=json.loads(PLAN.read_text())
    prior48=pd.read_csv(PREV/"cycle_predictions.csv").drop_duplicates(["source","activity"])
    prior711=PREV.parent/"history_valley_population_dec03/decisions.csv"
    pop=pd.read_csv(prior711).drop_duplicates(["source","activity"])
    file=OUT/"candidate_plans.jsonl"
    inputs=[CONFIG,PLAN,REG,Path(__file__),prior711,PREV/"cycle_predictions.csv"]
    choices=[];observations={};material_by_source={}
    for sid in sorted(pop.source.unique()):
        cfg=config[sid+"|B"];dt=cfg["sample_seconds"];m=Meter(dt,1000,60,60)
        waves,meta,_,_,book=material(cfg)
        material_by_source[sid]=waves
        inputs.extend([book/"state_waveforms.npz",book/"state_inventory.csv"])
        exclusion=Path("artifacts_local/c1_internal_condition_preflight_20261127")/(sid+".json")
        inputs.append(exclusion)
        audited=set(json.loads(exclusion.read_text())["excluded"])
        fixed=set(prior48.loc[prior48.source==sid,"activity"])
        existing=previous_ids(sid,plans)
        large=set(pop.loc[pop.source==sid,"activity"])
        assert large==set(meta.index)-audited-existing-fixed
        catalog={k:(len(v),len(m.spans(v)),m.ending(v)[0]) for k,v in waves.items()}
        for uid,g in meta.iterrows():
            if uid in large:
                panel="population711";available=large
            elif uid in fixed:
                panel="previous48";available=set(meta.index)-audited-fixed
            else:
                continue
            w=waves[uid];n=len(w)
            truth=m.spans(w); count=len(truth);tail=m.ending(w)[0]
            observations[sid,uid]=truth
            history=[k for k in meta.index[(meta.stop<g.start)&meta.index.isin(available)]
                     if catalog[k][1:]==(count,tail)]
            ordered=sorted(history,key=lambda k:(abs(np.log(catalog[k][0]/n)),k))[:25]
            donors=[]
            for k in ordered:
                y=stretch(waves[k],n);edge=m.spans(y)
                if len(edge)==count and m.ending(y)[0]==tail:
                    donors.append(dict(activity=k,spans=edge))
            choices.append(dict(source=sid,activity=uid,panel=panel,samples=n,step_s=dt,requested_count=count,
                               requested_tail=tail,history=len(history),inspected=len(ordered),donors=donors,
                               selection=select([d["spans"] for d in donors])))
    assert len(choices)==759 and len(observations)==759
    with file.open("w",encoding="utf-8") as stream:
        for job in choices:stream.write(json.dumps(job)+"\n")
    (OUT/"identity.json").write_text(json.dumps({str(p):digest(p) for p in inputs+[file]},indent=2))
    rows=[row for job in choices for row in score(job,observations[job["source"],job["activity"]])]
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"activities.csv",index=False)
    valid=result.dropna(subset=["hit_300"])
    tables=[]
    for names in [["panel","arm"],["panel","source","arm"]]:
        s=valid.groupby(names).agg(evaluated=("activity","size"),hit_60=("hit_60","sum"),hit_300=("hit_300","sum"),
                envelope=("entire_envelope","sum"),avg_width_s=("mean_width_s","mean"),avg_width_frac=("mean_width_fraction","mean"),
                best_error_s=("best_max_error_s","mean"),brier=("platform_brier","mean"))
        support=result.groupby(names).agg(total=("activity","size"),nonempty=("candidates",lambda a:(a>0).sum()))
        t=support.join(s);tables.append(t);t.to_csv(OUT/("summary.csv" if len(names)==2 else "devices.csv"))
    print(tables[0].round(3).to_string())
    compare=valid[valid.panel=="population711"].pivot(index=["source","activity"],columns="arm",values="hit_300")
    gaps=valid[(valid.panel=="population711")&(valid.arm=="spread5")&(valid.entire_envelope==1)&(valid.hit_300==0)]
    examples=[]
    for test in [(compare.near5<compare.spread5),(compare.near5>compare.spread5)]:
        if test.any():examples.append(test[test].index[0])
    if len(gaps):examples.append((gaps.iloc[0].source,gaps.iloc[0].activity))
    if not examples:examples=[compare.index[0]]
    fig,axes=plt.subplots(len(examples),1,figsize=(11,3.4*len(examples)),layout="constrained",squeeze=False)
    for ax,(sid,uid) in zip(axes[:,0],examples):
        job=next(j for j in choices if j["source"]==sid and j["activity"]==uid)
        x=np.arange(job["samples"])*job["step_s"]/60
        ax.plot(x,material_by_source[sid][uid],c="#263535",lw=.9,label="Measured target power")
        ax.set(xlabel="Minutes since start",ylabel="Power (W)",title=f"{sid} {uid}")
        ay=ax.twinx()
        for line,i in enumerate(job["selection"]["spread5"],1):
            for a,b in job["donors"][i]["spans"]:
                ay.plot(np.array([a,b])*job["step_s"]/60,[line,line],c="#d07c3b",lw=3)
        ay.set_ylim(0,6);ay.set_yticks(range(1,6));ay.set_ylabel("Candidate schedule")
        ax.legend(loc="upper left",fontsize=8)
    fig.savefig(OUT/"schedules.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    main()
