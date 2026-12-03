"""Compare pre-render energy bounds to independent native-grid readback."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from low_slot_replay_20261202 import OUT as OLD, describe, spans, guarded
from scene_low_slot_api import cap_long_runs

OUT=OLD.parent/"low_slot_feasibility_20261202"


def analyse(w, goal):
    low=spans(w<10)
    permitted=w[(w>=10)&(w<30)]
    soft=w.copy()
    lower=cost=0.
    for a,b in low:
        size=b-a
        if size<=goal:
            continue
        if a==0 and b==len(w):
            return np.inf,np.inf,w
        # Choose the kept block with the smallest original energy.
        # All released samples can then be raised to the threshold at minimum cost.
        prefix=np.r_[0.,np.cumsum(w[a:b],dtype=float)]
        options=prefix[goal:]-prefix[:-goal]
        retain=options[0] if a==0 else options[-1] if b==len(w) else options.min()
        lower+=10*(size-goal)-(prefix[-1]-retain)
        n=size-goal
        left=0 if a==0 else n if b==len(w) else n//2
        for start,stop,level in [(a,a+left,w[max(a-1,0)]),(b-(n-left),b,w[min(b,len(w)-1)])]:
            if stop>start:
                cost+=level*(stop-start)-w[start:stop].sum()
                soft[start:stop]=min(level,permitted.min()) if len(permitted) else level
    return lower,cost,soft


def main():
    OUT.mkdir(exist_ok=True)
    elig=pd.read_csv(OLD/"eligibility.csv").query("split=='late' and ok")
    old_ids=pd.read_csv(OLD/"activities.csv").query("arm=='length'").set_index("activity").donor
    rows=[];examples={}
    with np.load(OLD/"waves.npz") as z:
        for r in elig.itertuples():
            w=z[r.activity+"__length"]; initial=describe(w,r.dt)
            for seconds in (20,30,60,90):
                goal=int(np.ceil(seconds/r.dt))
                if initial[2]<=goal:
                    continue
                lower,cost,soft=analyse(w,goal)
                budget=.05*w.sum()
                predict=cost<=budget
                old=cap_long_runs(w,goal,r.dt)
                old_ok=describe(old,r.dt)[2]==goal
                # Earlier production also tries a time warp first.
                warp,_=guarded(w,goal,r.dt)
                legacy_ok=old_ok or describe(warp,r.dt)[2]==goal
                p=describe(soft,r.dt)
                vcount=lambda x: sum((b-a)*r.dt>=20 for a,b in spans(x<10))
                soft_ok=(p[:2]==initial[:2] and p[2]==goal and p[3]==initial[3] and
                         vcount(soft)==vcount(w) and np.array_equal(soft[[0,-1]],w[[0,-1]]) and
                         abs(soft.sum()-w.sum())<=budget)
                assert not ((old_ok or soft_ok) and lower>budget+1e-7)
                new=soft_ok and not legacy_ok
                rows.append(dict(source=r.source,request=r.activity,donor=old_ids[r.activity],
                    requested=seconds,grid_s=goal*r.dt,old_s=initial[2]*r.dt,
                    budget_wh=budget*r.dt/3600,min_wh=lower*r.dt/3600,adjacent_wh=cost*r.dt/3600,
                    possible=lower<=budget,predicted_cap=predict,observed_cap=old_ok,
                    legacy=legacy_ok,fallback=soft_ok,additional=new,
                    near10_s=int(((soft>=10)&(soft<11)&(w<10)).sum()*r.dt),
                    soft_wh=(soft-w).sum()*r.dt/3600))
                if (new or lower>budget) and seconds==30 and r.source=="D2":
                    examples.setdefault("new" if new else "blocked",(r,w.copy(),soft.copy(),lower,budget))
    f=pd.DataFrame(rows);f.to_csv(OUT/"requests.csv",index=False)
    f["false_accept"]=f.predicted_cap & ~f.observed_cap
    f["false_reject"]=~f.predicted_cap & f.observed_cap
    summary=f.groupby(["source","requested"]).agg(n=("request","size"),donors=("donor","nunique"),
               necessary=("possible","sum"),cap=("observed_cap","sum"),legacy=("legacy","sum"),
               extra=("additional","sum"),false_accept=("false_accept","sum"),false_reject=("false_reject","sum"))
    summary.to_csv(OUT/"summary.csv");print(summary)
    if examples:
        fig,axes=plt.subplots(len(examples),1,figsize=(9,3.2*len(examples)),squeeze=False,layout="constrained")
        for ax,(key,(r,w,soft,lo,bud)) in zip(axes[:,0],examples.items()):
            t=np.arange(len(w))*r.dt
            ax.plot(t,w,label="Real donor mapped to slot",lw=1.3)
            ax.plot(t,soft,"--",label="Proposed shoulder",lw=1)
            ax.axhline(10,color="grey",lw=.7)
            ax.set(title=f"{r.activity} | {key} | minimum {lo:.2f} Wh / budget {bud:.2f} Wh",ylabel="W",xlabel="Seconds")
            ax.legend()
        fig.savefig(OUT/"snm.png",dpi=150)
if __name__=="__main__":
    main()
