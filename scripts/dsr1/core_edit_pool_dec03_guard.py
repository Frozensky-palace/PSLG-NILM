"""Preflight external slot subsets against issued platform edge coordinates."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from core_edit_pool_dec03 import valley_errors
from measured_piece_planner import Meter
from second_realizers_dec03 import low

OUT=Path("runs/dsr1/core_edit_pool_dec03")
PL=OUT.with_name("two_stage_composition_20261202")
SLOTS=OUT.with_name("second_realizers_dec03_edit")/"slots.csv"


def safe(w,m,target,protected,ending):
    edges=m.spans(w)
    if len(edges)!=len(target) or m.ending(w)[0]!=ending:return False
    return (np.asarray(edges)[protected]==target[protected]).all()


def route(neural,ext,intervals,m,edges,tail,mode):
    target=np.asarray(edges)
    base=np.asarray(m.spans(neural))
    assert base.shape==target.shape and m.ending(neural)[0]==tail
    mask=base==target
    trials=0
    sizes=[len(intervals),0] if mode=="whole" else range(len(intervals),-1,-1)
    for n in sizes:
        for keep in combinations(range(len(intervals)),n):
            w=neural.copy()
            for j in keep:
                a,b=intervals[j];w[a:b]=ext[a:b]
            trials+=1
            if safe(w,m,target,mask,tail):
                return w,keep,int(mask.sum()),trials
    raise AssertionError("baseline should pass")


def main():
    plans=json.loads((PL/"plans.json").read_text())
    jobs=pd.read_csv(PL/"requests.csv").query("realized and old=='unsupported'")
    donors=pd.read_csv(OUT/"donors.csv")
    slots=pd.read_csv(SLOTS)
    chosen={}; rows=[]
    with np.load(OUT/"curves.npz") as z:
        for job in jobs.itertuples():
            rid=job.request;p=plans[rid];dt=int(p['step_s']);m=Meter(dt,1000,60,60)
            sub=donors[donors.request==rid]
            intervals=list(zip(sub.a,sub.b))
            s=slots[slots.request==rid];cuts=np.cumsum((s.hi-s.lo).to_numpy())[:-1]
            neural=z[rid+'__neural'];edges=p["planned_edges"]
            for arm in ['coarse','with_band']:
                ext=z[rid+'__'+arm]
                for mode in ['whole','subset']:
                    w,keep,protected,trials=route(neural,ext,intervals,m,edges,job.tail,mode)
                    key=rid+'__'+arm+'__'+mode
                    chosen[key]=w
                    # Scoring starts after the plan and donor subset were selected.
                    ref=z[rid+'__plan'];got=m.spans(w)
                    secs=[low(w[a:b],dt) for a,b in intervals]
                    bins=np.searchsorted([20,60,180],secs,side='right')
                    rows.append(dict(request=rid,arm=arm,mode=mode,keep='|'.join(map(str,sub.slot.iloc[list(keep)])),n_external=len(keep),
                        n_rejected=len(sub)-len(keep),fully_rejected=bool(len(sub)>0 and len(keep)==0),protected_edges=protected,trials=trials,
                        exact=got==list(map(tuple,edges)),same_count=len(got)==job.plateaus,end_ok=m.ending(w)[0]==job.tail,
                        energy=abs(w.sum()*dt/3600-job.planned_wh),long_err_s=abs(low(w,dt)-low(ref,dt)),depth=valley_errors(ref,w,dt),
                        seam=max(abs(np.diff(w)[cuts-1]-np.diff(ref)[cuts-1]),default=np.nan),band_ok=int(sum(bins==sub.target_band)),
                        false_dip=int(sum((bins>0)&(sub.target_band==0))),miss_dip=int(sum((bins==0)&(sub.target_band>0)))))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'guard.csv',index=False)
    np.savez_compressed(OUT/'guard_curves.npz',**chosen)
    fig,axes=plt.subplots(2,1,figsize=(10,5.8),layout='constrained')
    with np.load(OUT/'curves.npz') as z:
        for ax,rid in zip(axes,('D3-60m-2-low','D4-60m-2-low')):
            step=plans[rid]['step_s']
            lines=[(z[rid+'__plan'],'Plan','#222222'),(z[rid+'__with_band'],'Band only','#c07a3c'),
                   (chosen[rid+'__with_band__subset'],'Band + edge guard','#198379')]
            for w,label,color in lines:
                ax.plot(np.arange(len(w))*step/60,w,label=label,lw=.9,color=color)
            ax.set_yscale('symlog',linthresh=10);ax.axhline(10,lw=.6,color='#888')
            ax.set(title=rid,xlabel='Minutes',ylabel='Power (W; symlog)')
            ax.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/'guard_examples.png',dpi=135);plt.close(fig)
    print(df.groupby(['arm','mode']).agg(dict(exact='sum',n_external='sum',n_rejected='sum',fully_rejected='sum',band_ok='sum',false_dip='sum',miss_dip='sum',long_err_s='mean',depth='mean',energy='mean',seam='mean')).to_string())
    print(df.query("mode=='subset' and arm=='with_band'")[['request','long_err_s','n_rejected']].to_string(index=False))


if __name__=='__main__':main()
