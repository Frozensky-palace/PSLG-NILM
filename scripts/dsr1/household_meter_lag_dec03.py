"""Estimate a household meter alignment on early training starts and verify it later."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from schedule_household_dec03 import OUT as PRIOR, JOBS, EPS, NS, load_source, stretch
from schedule_household_residual_dec03 import read_meter

OUT = PRIOR.with_name("household_meter_lag_dec03")
REG = Path("docs/dataset_simulation/household_meter_lag_dec03.md")
LAGS = range(-14, 15)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate_grid(table, source, row, start, n, log, dt):
    # Read once per meter. All 29 offsets have equal access to the full cycle.
    margin = 60 if source == "D3" else 0
    left = start - (14 + margin) * NS
    right = start + (n * dt + 14 + margin) * NS
    lo, hi = row["train"]
    if not lo <= left < right <= hi:
        return None, "padding_outside_train"
    ids = table.get_where_list("(index>=left)&(index<right)",condvars=dict(left=np.int64(left),right=np.int64(right)),sort=True)
    if len(ids) < 2 or ids[-1] - ids[0] + 1 != len(ids):
        return None, "padding_incomplete"
    a,b = int(ids[0]),int(ids[-1])+1
    t = table.read(a,b,field="index")
    assert t[0] >= left and t[-1] < right
    if source == "D4":
        if not np.array_equal(t,np.arange(left,right,NS,dtype=np.int64)):
            return None,"padding_incomplete"
    else:
        ends = (start-14*NS, start+(n*dt+14)*NS)
        i = int(t.searchsorted(ends[0],"right"))-1
        j = int(t.searchsorted(ends[1]))+1
        if i<0 or j>len(t):return None,"padding_incomplete"
        a += i; t=t[i:j]; b=a+len(t)
        if (np.diff(t)<=0).any() or np.diff(t).max()>60*NS:return None,"padding_gap"
    col=list(table._v_attrs.values_block_0_kind).index(("power","active"))
    log.write(json.dumps(dict(input=row, rows=[a,b], start_ns=int(t[0]),last_ns=int(t[-1]),train=[lo,hi]))+"\n");log.flush()
    y=table.read(a,b,field="values_block_0")[:,col].astype(float)
    if not np.isfinite(y).all() or y.min()<0:return None,"padding_invalid"
    if source=="D4":return {l:y[l+14:l+14+n] for l in LAGS},"ok"
    seconds=(t-start)/NS
    grids={}
    for lag in LAGS:
        edges=np.arange(n+1)*dt+lag
        i=max(0,seconds.searchsorted(edges[0],"right")-1)
        j=seconds.searchsorted(edges[-1])+1
        sec,power=seconds[i:j],y[i:j]
        knots=np.union1d(sec,edges)
        v=np.interp(knots,sec,power)
        primitive=np.r_[0,np.cumsum(np.diff(knots)*(v[1:]+v[:-1])/2)]
        grids[lag]=np.diff(primitive[np.searchsorted(knots,edges)])/dt
    return grids,"ok"


def meters(db,r,job,rows,log):
    eco=r.source=="D4"
    keys=[x.get("meter",x.get("channel")) for x in rows]
    assert keys==([1,2,3,5] if eco else ["building15/elec/meter1","building15/elec/meter7"])
    n,dt=job["samples"],job["step_s"]
    all_phases=[]
    for row in rows[:-1]:
        channel=f"building2/elec/meter{row['meter']}" if eco else row["channel"]
        grids,status=aggregate_grid(db.get_node("/"+channel+"/table"),r.source,row,r.start_ns,n,log,dt)
        if grids is None:return None,None,status
        all_phases.append(grids)
    totals={l:np.sum([p[l] for p in all_phases],axis=0) for l in LAGS}
    device=read_meter(db,r.source,rows[-1],r.start_ns,n,log)
    return totals,device,"ok"


def choose(profiles):
    if profiles.empty:return 0
    scores=profiles.groupby("lag").loss.median()
    return int(min(scores.index,key=lambda l:(round(scores[l],8),abs(l),l)))


def residual(bg,device,dt,sid):
    neg=bg<(-EPS if sid=="D3" else 0)
    edges=np.flatnonzero(abs(np.diff(device))>=250)+1
    near=np.zeros(len(bg),bool)
    for e in edges:near[max(0,e-14//dt):e+14//dt+1]=True
    deficit=np.where(neg,-bg,0)*dt/3600
    return dict(ok=not neg.any(),seconds=int(neg.sum()*dt),max_w=max(0.,-bg.min()),
                deficit_wh=deficit.sum(),edge_wh=deficit[near].sum(),other_wh=deficit[~near].sum())


def inputs():
    cov=pd.read_csv(PRIOR/"coverage.csv").sort_values(["source","start_ns"])
    cov["part"]="late"
    for _,g in cov.groupby("source"):
        cov.loc[g.index[:len(g)//2],"part"]="early"
    jobs={(j["source"],j["activity"]):j for j in map(json.loads,JOBS.read_text().splitlines())}
    pins=[REG,Path(__file__),Path(__file__).with_name("schedule_household_residual_dec03.py"),JOBS,
          PRIOR/"choices.csv",PRIOR/"coverage.csv",PRIOR/"receipt.json"]
    for p,h in json.loads((PRIOR/"receipt.json").read_text()).items():assert sha(Path(p))==h
    return cov,jobs,pins+[PRIOR/f"{s}_score_access.jsonl" for s in ["D3","D4"]]


def run(part):
    OUT.mkdir(exist_ok=True)
    full,jobs,pins=inputs()
    receipt=OUT/"lock.json"
    if part=="late":
        lock=json.loads(receipt.read_text())
        for p,h in lock["sha"].items():assert sha(Path(p))==h
    profiles=[]; metrics=[]; household=[]; curves={};coverage=[]
    choices=pd.read_csv(PRIOR/"choices.csv").set_index(["source","activity","view"])
    subset=full[full.part==part]
    for sid,g in subset.groupby("source"):
        records={}
        for row in map(json.loads,(PRIOR/f"{sid}_score_access.jsonl").read_text().splitlines()):
            uid=row["activity"] if sid=="D4" else row["tag"][0]
            records.setdefault(uid,[]).append(row)
        src="refit" if sid=="D3" else "eco"
        if part=="late":waves,*_=load_source(sid)
        with tables.open_file(f"datasets/{src}.h5") as db,(OUT/f"{sid}_{part}_access.jsonl").open("w") as log:
            for r in g.itertuples():
                key=dict(source=sid,activity=r.activity,panel=r.panel,start_ns=r.start_ns)
                status=dict(**key,prior=r.status,stage=r.status)
                coverage.append(status)
                if r.status not in ["ok","negative","negative_background"]:continue
                job=jobs[sid,r.activity];dt=job["step_s"]
                totals,dev,status["stage"]=meters(db,r,job,records[r.activity],log)
                if dev is None:continue
                raw=residual(totals[0]-dev,dev,dt,sid)
                assert raw["ok"]==(r.status=="ok"),key
                d=np.diff(dev)
                for family,mask in [("both",abs(d)>=250),("rise",d>=250),("fall",d<=-250)]:
                    if not mask.any():continue
                    for lag,h in totals.items():
                        err=np.abs(np.diff(h)[mask]-d[mask])
                        profiles.append(dict(**key,family=family,lag=lag,n_edges=int(mask.sum()),loss=err.mean()))
                if part=="early":continue
                lag=lock["lags"][sid]
                bg=totals[lag]-dev
                aligned=residual(bg,dev,dt,sid)
                metrics.append(dict(**key,days=r.days,lag=lag,**{"raw_"+k:v for k,v in raw.items()},
                                    **{"fixed_"+k:v for k,v in aligned.items()}))
                curves[sid,r.activity]=(totals[0],totals[lag],dev,dt)
                for view in ["near5","spread5"]:
                    pick=choices.loc[sid,r.activity,view]
                    base=stretch(waves[pick.energy],len(dev))
                    for policy in ["historical","budget10","cautious"]:
                        y=stretch(waves[pick[policy]],len(dev))
                        energy=(y-base).sum()*dt/3600
                        for mode,back,valid in [("raw",totals[0]-dev,raw["ok"]),("fixed",bg,aligned["ok"])]:
                            if not valid:continue
                            back=np.maximum(back,0)
                            peak=(back+y).max(); base_pk=(back+base).max()
                            household.append(dict(**key,view=view,policy=policy,mode=mode,days=r.days,chosen=pick[policy],
                                                  peak_w=peak,baseline_peak_w=base_pk,gain_w=base_pk-peak,extra_wh=energy))
    coverage=pd.DataFrame(coverage); df=pd.DataFrame(profiles)
    coverage.to_csv(OUT/f"{part}_coverage.csv",index=False)
    df.to_csv(OUT/f"{part}_edges.csv",index=False)
    if part=="early":
        selections=[]
        for sid,g in subset.groupby("source"):
            for half,ids in [("all",g.activity),("early_half",g.activity.iloc[:len(g)//2]),("later_half",g.activity.iloc[len(g)//2:])]:
                for family in ["both","rise","fall"]:
                    f=df[(df.source==sid)&(df.family==family)&df.activity.isin(ids)]
                    selections.append(dict(source=sid,half=half,family=family,lag=choose(f),activities=f.activity.nunique()))
        sel=pd.DataFrame(selections)
        sel.to_csv(OUT/"estimates.csv",index=False)
        decision=sel[(sel.half=="all")&(sel.family=="both")].set_index("source").lag.to_dict()
        files=pins+[OUT/n for n in ["early_edges.csv","early_coverage.csv","estimates.csv"]]
        receipt.write_text(json.dumps(dict(lags=decision,sha={str(p):sha(p) for p in files}),indent=2))
        print(sel.to_string(index=False));return
    df=pd.DataFrame(metrics);df.to_csv(OUT/"late_events.csv",index=False)
    pd.DataFrame(household).to_csv(OUT/"late_choices.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,6),layout="constrained")
    for axrow,(sid,g) in zip(axes,df.groupby("source")):
        delta=g.raw_deficit_wh-g.fixed_deficit_wh
        for ax,idx in zip(axrow,[(delta-delta.median()).abs().idxmin(),g.fixed_deficit_wh.idxmax()]):
            r=g.loc[idx]
            raw,fixed,dev,dt=curves[sid,r.activity]
            i=np.argmax(dev-fixed) if (dev>fixed+EPS).any() else np.argmax(abs(np.diff(dev)))+1
            sl=slice(max(0,i-120//dt),min(len(dev),i+120//dt+1))
            x=np.arange(len(dev))[sl]*dt
            for y,label,style in [(raw,"Original household","-"),(fixed,"Aligned household","--"),(dev,"Dishwasher",":")]:
                ax.plot(x,y[sl],style,label=label,lw=1.6)
            ax.set(title=f"{sid} {r.activity} | shift {r.lag:+d} s",xlabel="Seconds from start",ylabel="W")
            ax.legend(fontsize=8)
    fig.savefig(OUT/"late_measured_edges.png",dpi=150);plt.close(fig)
    print(df.groupby("source")[["raw_ok","fixed_ok","raw_deficit_wh","fixed_deficit_wh"]].sum())


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["early","late"])
    run(parser.parse_args().stage)
