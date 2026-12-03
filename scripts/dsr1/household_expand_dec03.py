"""REFIT same-home dishwasher waveform replacement, exclusively on training windows."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

ROOT=Path("runs/dsr1")
OUT=ROOT/"household_expand_dec03"
REG=Path("docs/dataset_simulation/household_expand_dec03.md")
SRC=ROOT/"c1_dw_replication_20261031"
WINDOWS=ROOT/"dw_nilm_screened_homes_20261130/windows.json"
HOMES={"R1":"dw_refit_b1m7","R2":"dw_refit_b2m4"}
NS=10**9
DT=7
EPS=1e-8


def runs(mask):
    diff=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(diff==1),np.flatnonzero(diff==-1)))


def heat(w):
    out=np.zeros(len(w),bool)
    for a,b in runs(w>=1000):
        if b-a>=2:out[a:b]=True
    return out


def material(home):
    path=SRC/HOMES[home]
    activities=pd.read_csv(path/"activity_manifest.csv").sort_values("start_ns")
    pool=[]
    for r in activities.iloc[:20].itertuples():
        with np.load(path/"activities"/(r.activity_id+".npz")) as f:w=f["grid_power_w"].astype(float)
        assert abs(r.grid_span_s-len(w)*DT)<1e-6
        key=(int(len(w)*DT//1800),len(runs(heat(w))),bool(w[-1]>=1000))
        pool.append((r.activity_id,w,key))
    for j,(new,y,ky) in enumerate(pool):
        for old,x,kx in pool[:j]:
            if kx!=ky or not kx[1]:continue
            pairs=sorted(((old,x),(new,y)),key=lambda p:p[1].sum())
            n=max(len(x),len(y))
            a,b=[np.pad(w,(0,n-len(w))) for _,w in pairs]
            m,h=heat(a),heat(b)
            if not (m&h).any() or any(max([v-u for u,v in runs(t)],default=0)<9 for t in [m&~h,h&~m]):continue
            later=activities.iloc[20:36]
            assert activities.iloc[:20].end_ns.max()<later.start_ns.min()
            return later,(pairs[0][0],pairs[1][0]),a,b,m,h,kx
    raise RuntimeError(home+" lacks compatible pair")


def grid(db,channel,start,n,win,ledger,tag):
    stop=start+n*DT*NS
    l=start-60*NS;r=stop+60*NS
    if not win["origin"]<=l<r<=win["deadline"]:return None,"partition"
    t=db.get_node("/"+channel+"/table")
    coords=t.get_where_list("(index>=left)&(index<right)",condvars={"left":np.int64(l),"right":np.int64(r)},sort=True)
    if len(coords)<2:return None,"missing"
    a,b=int(coords[0]),int(coords[-1])+1
    ts=t.read(a,b,field="index")
    assert (ts>=l).all() and (ts<r).all()
    if ts[0]>start or ts[-1]<stop or (np.diff(ts)<=0).any():return None,"coverage"
    left=max(0,ts.searchsorted(start,'right')-1)
    right=ts.searchsorted(stop,'left')+1
    ts=ts[left:right];a+=left;b=a+len(ts)
    if np.diff(ts).max()>60*NS:return None,"gap"
    col=list(t._v_attrs.values_block_0_kind).index(("power","active"))
    ledger.write(json.dumps(dict(tag=tag,channel=channel,start=l,end=r,rows=[int(a),int(b)],train=[win["origin"],win["deadline"]]))+"\n");ledger.flush()
    w=t.read(a,b,field="values_block_0")[:,col].astype(float)
    if not np.isfinite(w).all() or w.min()<0:return None,"invalid"
    sec=(ts-start)/NS
    edges=np.arange(n+1)*DT
    knots=np.union1d(sec,edges)
    pw=np.interp(knots,sec,w)
    primitive=np.r_[0,np.cumsum(np.diff(knots)*(pw[1:]+pw[:-1])/2)]
    return np.diff(primitive[np.searchsorted(knots,edges)])/DT,"ok"


def background(db,win,start,n,log,tag):
    ch=win["channel"]
    vals=[]
    for channel in (ch.split("/")[0]+"/elec/meter1",ch):
        w,status=grid(db,channel,start,n,win,log,tag)
        if w is None:return None,channel+":"+status
        vals.append(w)
    bg=vals[0]-vals[1]
    if bg.min()<-EPS:return None,"negative"
    return np.maximum(bg,0),"ok"


def choose(g):
    return len(g)>=4 and np.sum(g>EPS)*2>len(g) and ((g.sum()-g)/(len(g)-1)).min()>EPS


def main(stage):
    OUT.mkdir(exist_ok=True)
    windows=json.loads(WINDOWS.read_text())
    choices=[];daily=[];result=[];curves={}
    if stage=="score":
        pins=json.loads((OUT/"receipt.json").read_text())
        for p,v in pins.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v
        fixed=pd.read_csv(OUT/"choices.csv").set_index(["home","activity"])
    with tables.open_file("datasets/refit.h5") as db,(OUT/(stage+"_access.jsonl")).open("w") as log:
        for home in HOMES:
            win=windows[home];ch=win["channel"]
            assert db.get_node("/"+ch.split("/")[0])._v_attrs.metadata["elec_meters"][1]["site_meter"]
            events,pair,a,b,m,h,key=material(home)
            print(home,pair,key,flush=True)
            signature=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()
            only_a=m&~h;only_b=h&~m
            for r in events.itertuples():
                day=pd.Timestamp(r.start_ns,tz="Europe/London")
                if stage=="select":
                    g=[];j=[]
                    for lag in range(1,8):
                        past=day-pd.DateOffset(days=lag)
                        assert past.value+len(a)*DT*NS<r.start_ns
                        bg,status=background(db,win,past.value,len(a),log,[home,r.activity_id,lag])
                        p=q=np.nan
                        if bg is not None:
                            p=bg[only_a].max()-bg[only_b].max()
                            q=(bg+a)[m|h].max()-(bg+b)[m|h].max()
                            g.append(p);j.append(q)
                        daily.append(dict(home=home,activity=r.activity_id,lag=lag,status=status,exclusive=p,joint=q))
                    choices.append(dict(home=home,activity=r.activity_id,start=str(day),a=pair[0],b=pair[1],days=len(g),
                                        hash=signature,exclusive=choose(np.array(g)),joint=choose(np.array(j))))
                else:
                    d=fixed.loc[(home,r.activity_id)]
                    assert d["hash"]==signature and [d.a,d.b]==list(pair)
                    bg,status=background(db,win,r.start_ns,len(a),log,[home,r.activity_id,0])
                    row=dict(home=home,activity=r.activity_id,start=str(day),days=d.days,status=status,
                             exclusive=d.exclusive,joint=d.joint,delta_wh=(b-a).sum()*DT/3600)
                    if bg is not None:
                        x,y=bg+a,bg+b
                        row.update(peak_a=x.max(),peak_b=y.max(),gain_b=x.max()-y.max(),common_peaks=int((m&h)[x.argmax()])+int((m&h)[y.argmax()]))
                        curves[home+"_"+r.activity_id]=bg
                    result.append(row)
            curves[home+"_A"]=a;curves[home+"_B"]=b
    if stage=="select":
        pd.DataFrame(choices).to_csv(OUT/"choices.csv",index=False);pd.DataFrame(daily).to_csv(OUT/"daily.csv",index=False)
        pins=[REG,Path(__file__),OUT/"choices.csv",OUT/"daily.csv"]
        (OUT/"receipt.json").write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in pins}))
    else:
        f=pd.DataFrame(result);f.to_csv(OUT/"scores.csv",index=False);np.savez_compressed(OUT/"waves.npz",**curves)
        summary=[];fig,axs=plt.subplots(2,1,figsize=(10,6),layout="constrained")
        for ax,(home,gg) in zip(axs,f.groupby("home")):
            z=gg[(gg.days>=4)&(gg.status=="ok")]
            for policy in ["exclusive","joint"]:
                s=z[policy];v=z.gain_b
                summary.append(dict(home=home,policy=policy,n=len(gg),history_short=int((gg.days<4).sum()),today_valid=int((gg.status=="ok").sum()),paired=len(z),
                                    switch=int(s.sum()),harm=int((v< -EPS).sum()),avoided=int(((v< -EPS)&~s).sum()),benefit=int((v>EPS).sum()),
                                    kept=int(((v>EPS)&s).sum()),extra_wh=(s*z.delta_wh).sum(),net_peak_mean_w=(s*v).mean(),common_peaks=z.common_peaks.sum()))
            if len(z):
                e=z.iloc[0];bg=curves[home+"_"+e.activity];t=np.arange(len(bg))*DT/60
                for wave,label,color in [(bg,"Measured background","#77938d"),(bg+curves[home+"_A"],"With A","#345e83"),(bg+curves[home+"_B"],"With B","#c56d42")]:
                    ax.plot(t,wave,lw=1,color=color,label=label)
                ax.set_title(home+" / "+e.activity+" / "+e.start);ax.legend(ncol=3)
            ax.set(xlabel="Minutes since launch",ylabel="Household W")
        fig.savefig(OUT/"curves.png",dpi=140)
        tab=pd.DataFrame(summary);tab.to_csv(OUT/"summary.csv",index=False);print(tab.to_string(index=False))
if __name__=="__main__":main(sys.argv[1])

