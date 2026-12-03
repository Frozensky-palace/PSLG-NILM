"""Fixed training-only occupancy opportunities and paired real-exit replay."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables
from eco_kettle_replication import HOMES, read_labels
from eco_h2_label_join import ZONE,labels
from eco_h2_presence_alignment import SECOND,lower_bound
from c1_redd_partition import build_regions,observed_to_ts

OUT=Path("runs/dsr1/eco_multi_device_scene_20261202")
DEV={2:[(11,"lamp",10),(14,"television",30),(13,"stove",500),(7,"fridge",50),(10,"kettle",500)],
     1:[(9,"computer",30)],3:[(7,"computer",30),(8,"fridge",50)],5:[(10,"computer",30),(8,"fridge",50)]}

def runs(v):
    edges=np.flatnonzero(np.diff(np.r_[False,v,False].astype(int)))
    return edges.reshape(-1,2)

def read(t,h,m,logs):
    reg=build_regions(t.read(field="index"))
    a=reg[0]["start_ns"];b=observed_to_ts(sum(r["span_ns"] for r in reg)*6//10,reg)-3600*SECOND
    for f in Path("config/dataset_simulation").glob("p0_time_partitions*.json"):
        for obj in json.loads(f.read_text(encoding="utf8")).values():
            if isinstance(obj,dict):
                rec=obj.get(f"ECO|building{h}/elec/meter{m}",{})
                if "train" in rec:
                    a=max(a,rec["train"][0]);b=min(b,rec["train"][1])
    lo=max(pd.Timestamp(a,tz="UTC").tz_convert(ZONE),pd.Timestamp("2012-07-01",tz=ZONE)).ceil("30min")
    hi=min(pd.Timestamp(b,tz="UTC").tz_convert(ZONE),pd.Timestamp("2012-10-01",tz=ZONE)).floor("30min")
    if hi<=lo:return lo,hi,np.empty(0)
    i,j=lower_bound(t,lo.value),lower_bound(t,hi.value)
    logs.append(dict(house=h,meter=m,begin=i,end=j,left=str(lo),right=str(hi),train=[int(a),int(b)],utc=str(pd.Timestamp.now(tz="UTC"))))
    (OUT/"access.json").write_text(json.dumps(logs,indent=1))
    ts=t.read(i,j,field="index");p=t.read(i,j,field="values_block_0").reshape(-1)
    assert len(p)==len(ts) and (ts>=a).all() and (ts<b).all() and (ts%SECOND==0).all() and (np.diff(ts)>0).all()
    w=np.full((hi.value-lo.value)//SECOND,np.nan,dtype="float32");w[(ts-lo.value)//SECOND]=np.where(np.isfinite(p)&(p>=0),p,np.nan)
    return lo,hi,w

def windows(row,lo,hi,w,threshold,occ):
    days=sorted(d for d in occ if lo.date()<=d<=(hi-pd.Timedelta(seconds=1)).date())
    if len(days)<2:return []
    cut=pd.Timestamp(days[max(1,len(days)*6//10)],tz=ZONE)
    rows=[]
    for i,t in enumerate(pd.date_range(lo,hi,freq="30min",inclusive="left")):
        k=1800*i
        if k<10 or k+1809>len(w):continue
        hist=w[k-10:k];vec=w[k:k+1809];idle=(hist<threshold).all()
        measured=np.isfinite(vec);high=vec>=threshold
        possible=runs(high|~measured);seen=runs(high)
        lower=int((np.diff(seen,axis=1)>=10).any());upper=int((np.diff(possible,axis=1)>=10).any())
        for zone in (ZONE,"UTC"):
            u=t.tz_convert(zone); label=occ.get(u.date())
            if label is None:continue
            home=int(label[u.hour*3600+u.minute*60]);rows.append(dict(**row,start=str(t),clock=zone,hour=t.hour,home=home,late=t>=cut,
                idle=idle,history_complete=np.isfinite(hist).all(),strict=measured.all(),lo=lower,hi=upper))
    return rows

def score(f):
    out=[];detail=[]
    for (house,device,zone),g in f.groupby(["house","device","clock"]):
        g=g[g.idle]; tr=g[(~g.late)&(g.lo==g.hi)];ev=g[g.late]
        row=dict(house=house,device=device,clock=zone,early=len(tr),late=len(ev))
        out.append(row)
        if not len(tr) or not len(ev):continue
        preds=[]
        for r in ev.itertuples():
            prior=(tr.lo.sum()+.5)/(len(tr)+1);hour=tr[tr.hour==r.hour];s=hour[hour.home==r.home]
            p=(hour.lo.sum()+4*prior)/(len(hour)+4);c=(hour.lo.sum()+4*p)/(len(hour)+4);a=(s.lo.sum()+4*p)/(len(s)+4)
            preds.append([r.lo,r.hi,p,c,a]);detail.append(dict(house=house,device=device,clock=zone,start=r.start,home=r.home,lo=r.lo,hi=r.hi,p_clock=p,p_const=c,p_real=a))
        x=np.array(preds);y,Y,p,c,a=x.T;ok=y==Y
        row.update(positive=int(y[ok].sum()),certain=int(ok.sum()),strict=int(ev.strict.sum()),unknown=int((~ok).sum()),away=int((ev.home==0).sum()),home=int(ev.home.sum()),
                   pos_home=int(ev.loc[(ev.home==1)&(ev.lo==1),"lo"].sum()),pos_away=int(ev.loc[(ev.home==0)&(ev.lo==1),"lo"].sum()))
        for name,v in [("clock_brier",p),("constant",c),("presence",a)]:
            row[name]=np.mean((v[ok]-y[ok])**2) if ok.any() else np.nan
        d0=(a-y)**2-(c-y)**2;d1=(a-Y)**2-(c-Y)**2
        row.update(lower_diff=np.minimum(d0,d1).mean(),upper_diff=np.maximum(d0,d1).mean())
    pd.DataFrame(out).to_csv(OUT/"scores.csv",index=False);pd.DataFrame(detail).to_csv(OUT/"predictions.csv",index=False)
    return pd.DataFrame(out)

def scenes(series):
    exits=pd.read_csv(OUT.parent/"eco_h2_label_join_20261202/itinerary_exit_pairs.csv")
    rows=[];totals=[];saved={}
    for j,r in enumerate(exits.itertuples()):
        t=pd.Timestamp(r.earlier_exit);parts={}
        for name,(lo,w,threshold) in series.items():
            k=int((t-lo).total_seconds())
            if k<10 or k+3600>len(w):continue
            v=w[k-10:k+3600]
            if not np.isfinite(v).all():continue
            real=v[10:].copy();changed=real.copy();cuts=[];starts=[]
            for i,e in runs(v>=threshold):
                if i<10 or e-i<10 or not (v[i-10:i]<threshold).all():continue
                if i-10>=1800:continue
                starts.append(i-10)
                if name in ("lamp","television","kettle"):
                    changed[i-10:e-10]=v[i-10:i].mean();cuts.append(i-10)
            parts[name]=(real,changed,len(cuts),len(starts),bool((v[:11]>=threshold).all()))
        if len(parts)<2:continue
        key=f"e{j}"
        real=sum(v[0].astype(float) for v in parts.values());sim=sum(v[1].astype(float) for v in parts.values())
        # During the confirmed away period, the original scenario also forbids NEW manual starts;
        # those starts must be suppressed in both arms. Their difference still cancels.
        for name,(x,y,*_) in parts.items():
            if name not in ("lamp","television","kettle"):continue
            lo,w,thr=series[name];k=int((t-lo).total_seconds());v=w[k-10:k+3600]
            for i,e in runs(v>=thr):
                if i-10<1800 or e-i<10 or not (v[i-10:i]<thr).all():continue
                adjust=v[i-10:i].mean()-x[i-10:e-10]
                real[i-10:e-10]+=adjust;sim[i-10:e-10]+=adjust
        wh=float((real-sim).sum()/3600)
        for n,(x,y,c,s,busy) in parts.items():
            rows.append(dict(key=key,clock=r.clock,departure=r.observed_exit,device=n,starts_in_moved_period=s,suppressed=c,busy_at_early=busy,delta_wh=(x-y).sum()/3600))
        totals.append(dict(key=key,clock=r.clock,departure=r.observed_exit,devices="|".join(parts),n=len(parts),suppressed=sum(a[2] for a in parts.values()),delta_wh=wh,base_wh=real.sum()/3600,early_wh=sim.sum()/3600))
        saved[key+"__observed"]=sum(v[0].astype(float) for v in parts.values());saved[key+"__base"]=real;saved[key+"__early"]=sim
    d=pd.DataFrame(totals);d.to_csv(OUT/"scenes.csv",index=False);pd.DataFrame(rows).to_csv(OUT/"scene_devices.csv",index=False);np.savez_compressed(OUT/"scenes.npz",**saved)
    sub=d[d.clock==ZONE]
    if len(sub):
        fig,axes=plt.subplots(2,1,figsize=(9,6),layout="constrained")
        for ax,(_,r),label in zip(axes,sub.loc[[sub.index[0],sub.delta_wh.idxmax()]].iterrows(),["First observed exit","Largest simulated change"]):
            for arm,style in [("observed","k-"),("base","C0--"),("early","C1:")]:
                ax.plot(np.arange(60),saved[r.key+"__"+arm].reshape(60,60).mean(axis=1),style,label=arm)
            ax.axvline(30,color=".5");ax.set(title=f"{label} | {r.departure} | {r.devices}",ylabel="Submeter sum W",xlabel="Minutes since earlier departure");ax.legend()
        fig.savefig(OUT/"paired_scene.png",dpi=145);plt.close(fig)
    return d

def main():
    rows=[];logs=[];series={}
    with tables.open_file("datasets/eco.h5") as h5:
        for h,devices in DEV.items():
            occ=labels() if h==2 else read_labels(h,HOMES[h][1],"summer")
            for meter,dev,thr in devices:
                assert any(a["type"]==dev and a["meters"]==[meter] for a in h5.get_node(f"/building{h}")._v_attrs.metadata["appliances"])
                lo,hi,w=read(h5.get_node(f"/building{h}/elec/meter{meter}/table"),h,meter,logs)
                rows+=windows(dict(house=h,device=dev),lo,hi,w,thr,occ)
                if h==2:series[dev]=(lo,w,thr)
    df=pd.DataFrame(rows);df.to_csv(OUT/"windows.csv",index=False)
    s=score(df);print(s[s.clock==ZONE].round(5).to_string(index=False))
    d=scenes(series);print(d.groupby("clock").delta_wh.agg(["size","max","sum"]).to_string())
if __name__=="__main__":main()

