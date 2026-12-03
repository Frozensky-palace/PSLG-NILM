"""Offer a small set of observed dishwasher schedules as of a simulated start."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from history_valley_planner_dec03 import CONFIG, Meter, material, stretch
from schedule_library_dec03 import OUT as ARCHIVE, select, mask, digest

ROOT=ARCHIVE.parent
OUT=ROOT/"schedule_delivery_dec03"
REG=Path("docs/dataset_simulation/schedule_delivery_dec03.md")
LIBRARY=ROOT/"history_valley_population_dec03/decisions.csv"


def recommendations(job,arm):
    selected=job["selection"][arm]
    if not selected:return [],None
    all_edges=np.asarray([d["spans"] for d in job["donors"]]).reshape(len(job["donors"]),-1)
    distances=(np.abs(all_edges[:,None,:]-all_edges[selected][None,:,:]).max(axis=2)
               if all_edges.shape[1] else np.zeros((len(all_edges),len(selected))))
    shares=np.bincount(distances.argmin(axis=1),minlength=len(selected))/len(all_edges)
    default=selected[int(distances.mean(axis=0).argmin())]
    assert np.isclose(shares.sum(),1)
    return shares.tolist(),default


def load_source(source):
    cfg=json.loads(CONFIG.read_text())["routes"][source+"|B"]
    waves,meta,_,_,book=material(cfg)
    return waves,meta,Meter(cfg["sample_seconds"],1000,60,60),book


def backtest():
    OUT.mkdir(exist_ok=True)
    with (ARCHIVE/"candidate_plans.jsonl").open() as f:jobs=[json.loads(line) for line in f]
    for job in jobs:
        job["options"]={arm:recommendations(job,arm) for arm in ["near5","spread5"]}
    dest=OUT/"choices.jsonl"
    with dest.open("w") as f:
        for j in jobs:f.write(json.dumps(dict(source=j["source"],activity=j["activity"],options=j["options"]))+"\n")
    pins={str(p):digest(p) for p in [REG,Path(__file__),ARCHIVE/"candidate_plans.jsonl",dest]}
    (OUT/"identity.json").write_text(json.dumps(pins,indent=2))
    rows=[]
    for source in ["D1","D2","D3","D4"]:
        waves,_,meter,_=load_source(source)
        for j in (j for j in jobs if j["source"]==source):
            w=waves[j["activity"]];truth=meter.spans(w);y=mask(truth,len(w))
            for arm,(probs,default) in j["options"].items():
                r=dict(source=source,activity=j["activity"],panel=j["panel"],arm=arm,available=default is not None,platforms=len(truth))
                if default is not None:
                    spans=j["donors"][default]["spans"]
                    indices=j["selection"][arm]
                    masks=np.stack([mask(j["donors"][i]["spans"],len(w)) for i in indices])
                    weighted=np.sum(masks*np.array(probs)[:,None],axis=0)
                    assert np.all((weighted>=0)&(weighted<=1+1e-12))
                    r.update(brier=np.square(weighted-y).mean(),equal_brier=np.square(masks.mean(axis=0)-y).mean(),default=j["donors"][default]["activity"])
                    if truth:
                        delta=np.abs(np.asarray(truth)-spans).max()*meter.dt
                        r.update(error_s=delta,hit_60=int(delta<=60),hit_300=int(delta<=300))
                rows.append(r)
    scores=pd.DataFrame(rows);scores.to_csv(OUT/"scores.csv",index=False)
    valid=scores.dropna(subset=["hit_60"])
    summary=valid.groupby(["panel","arm"]).agg(n=("activity","size"),hit_60=("hit_60","sum"),hit_300=("hit_300","sum"),
                    error_s=("error_s","mean"),equal_brier=("equal_brier","mean"),weighted_brier=("brier","mean"))
    summary.to_csv(OUT/"summary.csv");print(summary.round(4).to_string())


def offer(source, seconds, platforms, tail, as_of, directory):
    stamp=pd.Timestamp(as_of)
    if stamp.tzinfo is None:raise ValueError("Include an explicit timezone in --as-of.")
    waves,meta,m,book=load_source(source)
    if seconds<60 or seconds%m.dt or platforms<0:raise ValueError(f"Duration must be at least 60 s and align to the {m.dt} s source grid; count must be nonnegative.")
    if directory.exists():raise FileExistsError(directory)
    n=seconds//m.dt
    population=pd.read_csv(LIBRARY)
    permitted=set(population.loc[population.source==source,"activity"])
    past=meta.index[(meta.stop<stamp.timestamp())&meta.index.isin(permitted)]
    eligible=[k for k in past if len(m.spans(waves[k]))==platforms and m.ending(waves[k])[0]==tail]
    keys=sorted(eligible,key=lambda k:(abs(np.log(len(waves[k])/n)),k))[:25]
    donors=[];signals={}
    for k in keys:
        w=stretch(waves[k],n);edges=m.spans(w)
        if len(edges)==platforms and m.ending(w)[0]==tail:
            donors.append(dict(activity=k,spans=edges));signals[k]=w
    job=dict(donors=donors,selection=select([d["spans"] for d in donors]))
    result=dict(source=source,seconds=seconds,platforms=platforms,tail=tail,as_of=stamp.isoformat(),step_s=m.dt,
                available_past=len(past),matching_before_warp=len(eligible),inspected=len(keys),valid_after_warp=len(donors),
                time_unit="seconds after start; intervals [start,end)",bank="eligible population711 train resources",
                status="ok" if donors else ("no_history" if not len(past) else "no_matching_history" if not eligible else "none_pass_after_scaling"),
                views={})
    kept={}
    for arm in ["near5","spread5"]:
        shares,default=recommendations(job,arm);opts=[]
        for idx,p in zip(job["selection"][arm],shares):
            d=donors[idx];k=d["activity"];y=signals[k];kept[k]=y
            opts.append(dict(donor=k,weight=p,default=idx==default,wh=float(y.sum()*m.dt/3600),
                             high_seconds=[[a*m.dt,b*m.dt] for a,b in d["spans"]]))
        result["views"][arm]=opts
    result["inputs"]={str(p):digest(p) for p in [CONFIG,LIBRARY,book/"state_inventory.csv",book/"state_waveforms.npz",Path(__file__)]}
    directory.mkdir(parents=True,exist_ok=False)
    (directory/"plans.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez_compressed(directory/"curves.npz",**kept)
    print(result["status"],"eligible",len(eligible),"returned",len(result["views"]["spread5"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    commands.add_parser("backtest")
    q=commands.add_parser("offer")
    q.add_argument("--source",choices=["D1","D2","D3","D4"],required=True)
    q.add_argument("--seconds",type=int,required=True);q.add_argument("--platforms",type=int,required=True)
    q.add_argument("--tail",choices=["low","middle","high"],required=True)
    q.add_argument("--as-of",required=True);q.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="backtest":backtest()
    else:offer(args.source,args.seconds,args.platforms,args.tail,args.as_of,args.output)
