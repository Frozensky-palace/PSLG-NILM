"""Paired daily kitchen simulation, with distinct real donor days and frozen time strata."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

OUT=Path("runs/dsr1/kitchen_joint_scene_dec03")
DOC=Path("docs/dataset_simulation/kitchen_joint_scene_dec03.md")
CFG=Path("config/dataset_simulation")
META=CFG/"p0_metadata_inventory_2026-10-30.json"
WINDOWS=Path("runs/dsr1/dw_nilm_screened_homes_20261130/windows.json")
NAMES=("kettle","microwave","toaster")
SLOTS={"day":(0,24),"00-06":(0,6),"06-10":(6,10),"10-14":(10,14),"14-17":(14,17),"17-21":(17,21),"21-24":(21,24)}
HOUSES={"R2":2,"R3":3,"R4":5}
NS=10**9
STEP=5
EDGE=np.arange(0,86401,STEP)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calendar():
    meta=json.loads(META.read_text(encoding="utf8"))["files"]["REFIT"]["channels"]
    windows=json.loads(WINDOWS.read_text())
    parts=list(CFG.glob("p0_time_partitions*json"))
    table=[]
    for key,h in HOUSES.items():
        candidates=[(k,v) for k,v in meta.items() if k.startswith(f"building{h}/elec/")]
        channels=[f"building{h}/elec/meter1"]
        for name in NAMES:
            hits=[k for k,v in candidates if [a["type"] for a in v["appliances"]]==[name]]
            assert len(hits)==1
            channels+=hits
        assert all(meta[ch]["unit"]==[["power","active"]] for ch in channels)
        low,high=windows[key]["origin"],windows[key]["deadline"]
        for f in parts:
            p=json.loads(f.read_text(encoding="utf8"))["channels"]
            for ch in channels:
                if "REFIT|"+ch in p:
                    a,b=p["REFIT|"+ch]["train"];low=max(low,a);high=min(high,b)
        days=pd.date_range(pd.Timestamp(low,unit="ns",tz="Europe/London").normalize(),
                           pd.Timestamp(high,unit="ns",tz="Europe/London").normalize(),freq="D")
        rows=[]
        for start,stop in zip(days,days[1:]):
            if not low<=start.value-60*NS<stop.value+60*NS<=high:continue
            ordinary=stop.value-start.value==86400*NS
            rows.append(dict(home=key,day=start.date().isoformat(),start_ns=start.value,ordinary=ordinary,
                             stratum="weekend" if start.dayofweek>=5 else "weekday",
                             low=low,high=high,channels=channels))
        cut=len(rows)*2//3
        for i,r in enumerate(rows):r["period"]="early" if i<cut else "late"
        table+=rows
    (OUT/"calendar.json").write_text(json.dumps(table))
    return table,parts


def lower_bound(t,stamp):
    a,b=0,t.nrows
    while a<b:
        i=(a+b)//2
        if int(t.read(i,i+1,field="index")[0])<stamp:a=i+1
        else:b=i
    return a


def read_days(db,rows,stage,log):
    days={};coverage=[]
    for home,h in HOUSES.items():
        selected=[r for r in rows if r["home"]==home and r["period"]==stage]
        nodes=[]
        for ch in selected[0]["channels"]:
            t=db.get_node("/"+ch+"/table")
            start=selected[0]["start_ns"]-60*NS;end=selected[-1]["start_ns"]+25*3600*NS+60*NS
            a=lower_bound(t,max(start,selected[0]["low"]));b=lower_bound(t,min(end,selected[0]["high"]))
            ts=t.read(a,b,field="index")
            assert np.all(np.diff(ts)>=0)
            nodes.append((ch,t,ts,a))
        for r in selected:
            rec={k:r[k] for k in ["home","day","stratum","period","start_ns"]}
            rec["reason"]="ok" if r["ordinary"] else "DST"
            measurements=[]
            for ch,t,ts,offset in nodes:
                if rec["reason"]!="ok":break
                start=r["start_ns"];end=start+86400*NS
                i=ts.searchsorted(start,"right")-1;j=ts.searchsorted(end)+1
                if i<0 or j>len(ts):rec["reason"]="unbracketed";break
                times=ts[i:j];delta=np.diff(times)
                if delta.min()<=0 or delta.max()>60*NS:
                    rec["reason"]="time_gap_or_duplicate";break
                assert r["low"]<=times[0]<=start<end<=times[-1]<=r["high"]
                a=int(i+offset);b=int(j+offset)
                log.write(json.dumps(dict(home=home,day=r["day"],channel=ch,rows=[a,b],
                    first=int(times[0]),last=int(times[-1]),train=[r["low"],r["high"]]))+"\n");log.flush()
                col=list(t._v_attrs.values_block_0_kind).index(("power","active"))
                y=t.read(a,b,field="values_block_0")[:,col].astype(float)
                if not np.isfinite(y).all() or y.min()<0:rec["reason"]="invalid_power";break
                sec=(times-start)/NS;knots=np.union1d(EDGE,sec);power=np.interp(knots,sec,y)
                integ=np.r_[0,np.cumsum(np.diff(knots)*(power[1:]+power[:-1])/2)]
                x=np.diff(integ[np.searchsorted(knots,EDGE)])/STEP
                assert x.min()>=-1e-6
                measurements.append(x.astype(np.float32))
            coverage.append(rec)
            if rec["reason"]=="ok":days[home,r["day"]]=np.stack(measurements)
        print(stage,home,len([k for k in days if k[0]==home]),"/",len(selected),flush=True)
    return days,pd.DataFrame(coverage)


def pulses(y):
    delta=np.diff(np.r_[False,y>=500,False].astype(int))
    active=np.zeros(len(y),bool);events=[];last_stop=None
    for a,b in zip(np.flatnonzero(delta==1),np.flatnonzero(delta==-1)):
        if b-a<2:continue
        active[a:b]=True
        if a>0 and (last_stop is None or (a-last_stop)*STEP>30):events.append(a)
        last_stop=b
    return active,np.asarray(events,dtype=int)


def features(waves,device_events,lo,hi):
    kitchen=waves[0]+waves[1]+waves[2]
    n=len(kitchen);active=np.zeros(n,np.int8);close=np.zeros(n,bool);pair_times={}
    for mask,_ in device_events:active+=mask
    for a,b in [(0,1),(0,2),(1,2)]:
        ts=np.concatenate([device_events[a][1],device_events[b][1]])
        hits=[]
        for t in np.unique(ts):
            aa=device_events[a][1];bb=device_events[b][1]
            if ((t in aa and ((bb>=t-120)&(bb<=t)).any()) or
                (t in bb and ((aa>=t-120)&(aa<=t)).any())):hits.append(t)
        pair_times[a,b]=np.array(hits,dtype=int);close[hits]=True
    out=[]
    for slot,(begin,end) in SLOTS.items():
        a=begin*720;b=end*720;sl=slice(a,b)
        counts=[int(((starts>=a)&(starts<b)).sum()) for _,starts in device_events]
        row=dict(slot=slot,near=bool(close[sl].any()),concurrent=bool((active[sl]>=2).any()),
                 kitchen=float(kitchen[sl].max()),house_lo=float((kitchen[sl]+lo[sl]).max()),
                 house_hi=float((kitchen[sl]+hi[sl]).max()))
        for name,count in zip(NAMES,counts):row[name]=count
        for (i,j),times in pair_times.items():row[NAMES[i]+"_"+NAMES[j]]=bool(((times>=a)&(times<b)).any())
        out.append(row)
    return out


def actual(days,cov):
    rows=[]
    info=cov.set_index(["home","day"])
    for (home,date),w in days.items():
        r=info.loc[home,date];k=w[1:];zero=np.zeros(k.shape[1],dtype=np.float32)
        for f in features(k,[pulses(y) for y in k],zero,zero):
            a,b=SLOTS[f["slot"]];peak=float(w[0,a*720:b*720].max())
            f.update(home=home,day=date,stratum=r.stratum,house_lo=peak,house_hi=peak)
            rows.append(f)
    return pd.DataFrame(rows)


def simulate(days,cov):
    rng=np.random.default_rng(20261203);out=[]
    for (home,stratum),g in cov[cov.reason=="ok"].groupby(["home","stratum"],sort=True):
        dates=g.day.to_list();n=len(dates)
        if n<4:continue
        w=[days[home,d] for d in dates]
        tags=[[pulses(y) for y in v[1:]] for v in w]
        other=[]
        for v in w:
            bg=v[0]-v[1:].sum(axis=0);unc=np.convolve((bg< -1e-6).astype(np.int8),np.ones(7,np.int8),"same")>0
            other.append((np.where(unc,0,np.maximum(bg,0)),np.where(unc,v[0],np.maximum(bg,0))))
        for rep in range(12):
            sm,st,sb=rng.choice(np.arange(1,n),size=3,replace=False)
            for i in range(n):
                bg=(i+sb)%n
                for arm,ids in [("joint",[i,i,i]),("independent",[i,(i+sm)%n,(i+st)%n])]:
                    assert bg not in ids
                    for f in features([w[j][k+1] for k,j in enumerate(ids)],[tags[j][k] for k,j in enumerate(ids)],*other[bg]):
                        f.update(home=home,stratum=stratum,arm=arm,rep=rep,day=dates[i],
                                 mw_day=dates[ids[1]],toaster_day=dates[ids[2]],bg_day=dates[bg])
                        out.append(f)
        print("forecast",home,stratum,n,flush=True)
    return pd.DataFrame(out)


def train():
    rows,parts=calendar()
    with tables.open_file("datasets/refit.h5") as db,(OUT/"early_access.jsonl").open("w") as log:
        days,cov=read_days(db,rows,"early",log)
    cov.to_csv(OUT/"early_coverage.csv",index=False)
    actual(days,cov).to_csv(OUT/"early_real.csv",index=False)
    sims=simulate(days,cov);sims.to_csv(OUT/"forecast.csv.gz",index=False)
    files=[DOC,Path(__file__),WINDOWS,META,*parts,OUT/"calendar.json",OUT/"early_coverage.csv",OUT/"early_real.csv",OUT/"forecast.csv.gz"]
    (OUT/"lock.json").write_text(json.dumps({str(p):digest(p) for p in files},indent=2))


def evaluate():
    for f,h in json.loads((OUT/"lock.json").read_text()).items():assert digest(Path(f))==h
    rows=json.loads((OUT/"calendar.json").read_text())
    with tables.open_file("datasets/refit.h5") as db,(OUT/"late_access.jsonl").open("w") as log:
        days,cov=read_days(db,rows,"late",log)
    cov.to_csv(OUT/"late_coverage.csv",index=False)
    truth=actual(days,cov);truth.to_csv(OUT/"late_real.csv",index=False)
    sims=pd.read_csv(OUT/"forecast.csv.gz")
    estimates=[];spectra=[];frequency=[]
    for (home,slot),g in truth.groupby(["home","slot"]):
        for arm in ["joint","independent"]:
            gen=sims[(sims.home==home)&(sims.slot==slot)&(sims.arm==arm)]
            for st,obs in g.groupby("stratum"):
                pred=gen[gen.stratum==st]
                if pred.empty:continue
                for metric in ["near","concurrent","kitchen3","house6"]:
                    lo=pred[metric] if metric in ("near","concurrent") else pred.kitchen>=3000 if metric=="kitchen3" else pred.house_lo>=6000
                    hi=pred.house_hi>=6000 if metric=="house6" else lo
                    y=obs[metric] if metric in ("near","concurrent") else obs.kitchen>=3000 if metric=="kitchen3" else obs.house_lo>=6000
                    for day,target in zip(obs.day,y):
                        pmin,pmax=lo.mean(),hi.mean()
                        err=[(float(target)-p)**2 for p in (pmin,pmax)]
                        estimates.append(dict(home=home,slot=slot,arm=arm,stratum=st,day=day,metric=metric,
                                              y=int(target),p_lo=pmin,p_hi=pmax,brier_lo=min(err),brier_hi=max(err)))
                for target,lower,upper in [("kitchen","kitchen","kitchen"),("house","house_lo","house_hi")]:
                    # Empirical W1 via exact quantile breakpoints. Within-stratum distances
                    # are averaged over late days so group weights are identical for both arms.
                    n,m=len(obs),len(pred);edges=np.unique(np.r_[np.arange(n+1)/n,np.arange(m+1)/m])
                    mid=(edges[:-1]+edges[1:])/2;weights=np.diff(edges)
                    q=np.sort(obs[lower])[np.minimum(n-1,(mid*n).astype(int))]
                    a=np.sort(pred[lower])[np.minimum(m-1,(mid*m).astype(int))]
                    b=np.sort(pred[upper])[np.minimum(m-1,(mid*m).astype(int))]
                    spectra.append(dict(home=home,slot=slot,arm=arm,stratum=st,n=n,target=target,
                        w1_lo=weights@np.maximum(np.maximum(a-q,q-b),0),
                        w1_hi=weights@np.maximum(abs(a-q),abs(b-q))))
        for col in [*NAMES,"kettle_microwave","kettle_toaster","microwave_toaster"]:
            frequency.append(dict(home=home,slot=slot,appliance=col,n=len(g),days_active=(g[col]>0).sum(),count=g[col].sum()))
    df=pd.DataFrame(estimates);df.to_csv(OUT/"daily_scores.csv.gz",index=False)
    summary=df.groupby(["home","slot","arm","metric"]).agg(n=("y","size"),observed=("y","mean"),
        p_lo=("p_lo","mean"),p_hi=("p_hi","mean"),brier_lo=("brier_lo","mean"),brier_hi=("brier_hi","mean")).reset_index()
    summary.to_csv(OUT/"summary.csv",index=False);pd.DataFrame(spectra).to_csv(OUT/"w1.csv",index=False)
    pd.DataFrame(frequency).to_csv(OUT/"frequencies.csv",index=False)
    groups=list(truth[truth.slot=="day"].groupby("home"))
    fig,axes=plt.subplots(len(groups),1,figsize=(10,max(3,len(groups)*2.65)),squeeze=False,layout="constrained")
    for ax,(home,g) in zip(axes[:,0],groups):
        pool=g[g.concurrent];pool=pool if len(pool) else g
        r=pool.loc[(pool.kitchen-pool.kitchen.median()).abs().idxmin()]
        w=days[home,r.day];i=w[1:].sum(axis=0).argmax();sl=slice(max(0,i-180),min(w.shape[1],i+180))
        t=np.arange(w.shape[1])[sl]*STEP/3600
        for y,label,c in zip(w,["Household",*NAMES],["#575757","#1b7087","#bc612d","#6b873d"]):
            ax.plot(t,y[sl],label=label,color=c,lw=.95)
        ax.set(title=f"REFIT house {HOUSES[home]} | {r.day} | kitchen peak {r.kitchen:.0f} W",
               xlabel="Local hour",ylabel="Measured W");ax.legend(ncol=4,fontsize=8)
    fig.savefig(OUT/"measured_peaks.png",dpi=145);plt.close(fig)
    print(summary[(summary.slot=="day")&(summary.metric=="kitchen3")].round(3).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["early","late"])
    stage=parser.parse_args().stage;OUT.mkdir(exist_ok=True)
    if stage=="early":train()
    else:evaluate()
