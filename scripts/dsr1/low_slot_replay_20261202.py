"""Leave-later-activities-out comparison of low-slot plans and a bounded width edit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from two_stage_intent import ROOT,SOURCES

OUT=ROOT/"runs/dsr1/low_slot_replay_20261202"

def spans(mask):
    d=np.diff(np.r_[False,mask,False].astype(np.int8))
    return np.c_[np.flatnonzero(d==1),np.flatnonzero(d==-1)]

def describe(w,dt):
    a=spans(w<10)
    b=spans(w>=30)
    if not len(a):
        return (False,False,0,0,-1,-1)
    widths=a[:,1]-a[:,0]
    left,right=a[np.argmax(widths)]
    deep=a[widths*dt>=20]
    bumps=0
    if len(deep)>=2 and len(b):
        bumps=int(np.sum((b[:,0]>=deep[0,1])&(b[:,1]<=deep[-1,0])&((b[:,1]-b[:,0])*dt>=10)))
    return (bool(len(deep)),bool(bumps),right-left,bumps,left,right)

def resize(w,n):
    if n==0:
        return w[:0]
    if n==len(w):
        return w
    i=np.rint(np.linspace(0,len(w)-1,n)).astype(int)
    return w[i]

def guarded(w,desired,dt):
    a=describe(w,dt)
    left,right=a[4:]
    if a[2]==0 or desired<=0 or desired>=len(w) or left==0 or right==len(w) or desired==a[2]:
        return w,"no_edit"
    n=len(w)-desired
    if n<2:
        return w,"no_room"
    prefix=int(np.clip(round(n*left/(len(w)-a[2])),1,n-1))
    z=np.r_[resize(w[:left],prefix),resize(w[left:right],desired),resize(w[right:],n-prefix)]
    props=describe(z,dt)
    if props[:2]!=a[:2] or props[3]!=a[3] or z[0]!=w[0] or z[-1]!=w[-1]:
        return w,"structure_guard"
    if abs(z.sum()-w.sum())>.05*w.sum():
        return w,"energy_guard"
    if abs(props[2]-desired)>=abs(a[2]-desired):
        return w,"width_guard"
    return z,"applied"

def choose(options,flags,width=None):
    def key(row):
        p=row[2]
        return (int(p[0]!=flags[0])+int(p[1]!=flags[1]),0 if width is None else abs(p[2]-width))
    return min(options,key=key)

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[];audit=[];saved={};examples={}
    for source,(folder,dt) in SOURCES.items():
        base=ROOT/"runs/dsr1"/folder
        index=pd.read_csv(base/"activity_manifest.csv").sort_values("start_ns")
        cut=int(len(index)*.6);clock=index.start_ns.iloc[cut]
        bank={}
        assert index.end_ns.iloc[:cut].max()<=clock
        for j,r in enumerate(index.itertuples()):
            uid=source+"-"+r.activity_id
            with np.load(base/"activities"/(r.activity_id+".npz")) as z:
                cycle=z["grid_power_w"]
            s=spans(cycle<200)
            left,right=max(s,key=lambda seg:seg[1]-seg[0],default=(0,0))
            x=cycle[left:right]
            ok=len(x)*dt>=60
            split="early" if j<cut else "late"
            audit.append(dict(source=source,activity=uid,split=split,start_ns=r.start_ns,
                              ok=ok,left=left,right=right,dt=dt))
            if not ok:continue
            if j<cut:
                bank[uid]=x.copy()
                continue
            target=describe(x,dt)
            ids=sorted(bank,key=lambda k:(abs(len(bank[k])-len(x)),k))[:20]
            options=[]
            for k in ids:
                w=resize(bank[k],len(x))
                options.append((k,w,describe(w,dt)))
            near=np.array([o[2][:3] for o in options[:5]])
            guess=(near[:,0].mean()>.5,near[:,1].mean()>.5)
            width=int(np.median(near[:,2]))
            typed=choose(options,target[:2])
            sized=choose(options,target[:2],target[2])
            auto=choose(options,guess,width)
            resulting=[]
            for arm,q,requested in [("length",options[0],None),("type",typed,None),("size",sized,None),
                                    ("guarded",sized,target[2]),("auto",auto,width)]:
                k,w,_=q
                y,why=(w,"no_edit") if requested is None else guarded(w,requested,dt)
                p=describe(y,dt)
                assert len(y)==len(x) and y.min()>=0 and y.max()<200 and k!=uid
                saved[uid+"__"+arm]=y
                resulting.append(y)
                rows.append(dict(source=source,activity=uid,arm=arm,donor=k,action=why,
                         low=target[0],bump=target[1],low_hit=p[0],bump_hit=p[1],
                         joint=p[:2]==target[:2],width_s_ae=abs(p[2]-target[2])*dt,
                         wh_ae=abs(y.sum()-x.sum())*dt/3600,mae_w=abs(y-x).mean(),
                         centre_s_ae=abs(sum(p[4:])-sum(target[4:]))*dt/2 if p[2] and target[2] else np.nan,
                         bump_count_ae=abs(p[3]-target[3]),low_fraction_ae=abs((y<10).mean()-(x<10).mean())))
            saved[uid+"__real"]=x
            if source not in examples or (target[1] and not examples[source][0]):
                examples[source]=(target[1],uid,dt)
    f=pd.DataFrame(rows);f.to_csv(OUT/"activities.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"eligibility.csv",index=False)
    np.savez_compressed(OUT/"waves.npz",**saved)
    cols=["joint","width_s_ae","wh_ae","mae_w","centre_s_ae","bump_count_ae","low_fraction_ae"]
    summary=f.groupby(["source","arm"])[cols].mean()
    summary.to_csv(OUT/"summary.csv")
    fig,axes=plt.subplots(len(examples),1,figsize=(10,9),layout="constrained")
    for ax,(source,(_,uid,dt)) in zip(axes,examples.items()):
        for arm,color in [("real","black"),("length","#cf8238"),("guarded","#257aad")]:
            w=saved[uid+"__"+arm];ax.plot(np.arange(len(w))*dt/60,w,label=arm,color=color,lw=.9)
        ax.legend(ncol=3,fontsize=8);ax.set(title=uid,ylabel="W",xlabel="Minutes within low interval")
    fig.savefig(OUT/"real_examples.png",dpi=145);plt.close(fig)
    print(summary.round(3).to_string())

if __name__=="__main__":
    main()
