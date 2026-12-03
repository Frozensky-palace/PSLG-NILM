"""Provide same-home executable dishwasher options and replay them in paired kitchens."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import kitchen_timing_dec03 as timing
from household_meter_peak_bounds_dec03 import gain_bounds
from measured_piece_planner import Meter
from schedule_library_dec03 import select, stretch

OUT = timing.OUT
DT = timing.base.STEP
METER = Meter(DT, 1000, 60, 60)


def ranges(mask):
    diff=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(diff==1),np.flatnonzero(diff==-1)))


def stats(y):
    edges=METER.spans(y)
    return dict(wh=float(y.sum(dtype=float)*DT/3600),valley_s=int(max((b-a for a,b in ranges(y<10)),default=0)*DT),
                platforms=len(edges),ending=METER.ending(y)[0],edges=edges)


def day_groups(w):
    groups=[]
    for a,b in ranges(w>=10):
        if groups and (a-groups[-1][1])*DT<=900:
            groups[-1][1]=int(b)
        else:
            groups.append([int(a),int(b)])
    for a,b in groups:
        reason="ok"
        if min(a,len(w)-b)*DT<=900:reason="day_edge"
        elif (b-a)*DT<600:reason="short"
        yield a,b,reason


def plan():
    cycles={};events=[];jobs=[];plan_curves={};support=[]
    for period in ("early","late"):
        data=timing.load(period,"dw")
        for (h,day),dw in sorted(data.items()):
            for a,b,reason in day_groups(dw[0]):
                uid=f"{h}_{day}_{a:05d}"
                e=dict(home=h,day=day,start=a,stop=b,activity=uid,period=period,reason=reason)
                support.append(e)
                if reason!="ok":continue
                y=dw[0,a:b].astype(float)
                cycles[uid]=y
                events.append(dict(**e,**stats(y),pre=dw[0,a-3:a].tolist(),post=dw[0,b:b+3].tolist()))
    for target in (r for r in events if r["period"]=="late"):
        uid=target["activity"];n=len(cycles[uid])
        pool=[r for r in events if r["period"]=="early" and r["home"]==target["home"]
              and (r["platforms"],r["ending"])==(target["platforms"],target["ending"])]
        pool.sort(key=lambda r:(abs(np.log(len(cycles[r["activity"]])/n)),r["activity"]))
        options=[]
        for r in pool[:25]:
            assert r["day"]<target["day"]
            y=stretch(cycles[r["activity"]],n);s=stats(y)
            if (s["platforms"],s["ending"])!=(target["platforms"],target["ending"]):continue
            options.append((r["activity"],s,y))
        menu=select([s["edges"] for _,s,_ in options])["spread5"]
        selected=[]
        for i in menu:
            donor,s,y=options[i]; key=f"{uid}__{donor}"
            plan_curves[key]=y
            selected.append(dict(donor=donor,key=key,**s))
        jobs.append(dict(target=target,before=len(pool),valid=len(options),options=selected,
                         min_idx=int(np.argmin([d["wh"] for d in selected])) if selected else None))
    pd.DataFrame(support).to_csv(OUT/"dishwasher_groups.csv",index=False)
    np.savez_compressed(OUT/"dishwasher_measured.npz",**cycles)
    np.savez_compressed(OUT/"dishwasher_candidates.npz",**plan_curves)
    (OUT/"dishwasher_choices.json").write_text(json.dumps(jobs))
    files=[Path(__file__),timing.REG,Path(timing.__file__),OUT/"timing_lock.json",OUT/"dishwasher_choices.json",
           OUT/"dishwasher_candidates.npz",OUT/"dishwasher_measured.npz",OUT/"dishwasher_groups.csv"]
    files += [Path(__file__).with_name(f) for f in ("household_meter_peak_bounds_dec03.py","measured_piece_planner.py",
              "schedule_library_dec03.py","c1_generator_panel_20261127.py","kitchen_joint_scene_dec03.py")]
    (OUT/"dishwasher_lock.json").write_text(json.dumps({str(f):timing.base.digest(f) for f in files},indent=2))


def replay():
    for f,h in json.loads((OUT/"dishwasher_lock.json").read_text()).items():assert timing.base.digest(Path(f))==h
    jobs=json.loads((OUT/"dishwasher_choices.json").read_text())
    # Same frozen input; give this second access its own audit files.
    oldlog=OUT/"kitchen_late_read.jsonl"; oldcov=OUT/"kitchen_late_days.csv"
    first_hash=[timing.base.digest(p) for p in (oldlog,oldcov)]
    kitchens=timing.load("late","kitchen_replay")
    assert first_hash==[timing.base.digest(OUT/p) for p in ("kitchen_replay_late_read.jsonl","kitchen_replay_late_days.csv")]
    rows=[];cases=[];examples={}
    with np.load(OUT/"dishwasher_measured.npz") as truth,np.load(OUT/"dishwasher_candidates.npz") as plans:
        for j in jobs:
            r=j["target"];uid=r["activity"];home=r["home"];day=r["day"];opts=j["options"]
            sub=slice(r["start"],r["stop"]);grid=kitchens[home,day];k=grid[1:]
            a=truth[uid];actk=k[:,sub].sum(axis=0,dtype=float);total=grid[0,sub].astype(float)
            left=max(0,r["start"]-3);right=min(grid.shape[1],r["stop"]+3)
            halo=grid[0,left:right].astype(float)-grid[1:,left:right].sum(axis=0,dtype=float)-np.r_[r["pre"],a,r["post"]]
            raw=halo[3:-3]
            bad=np.convolve((halo< -1e-6).astype(int),np.ones(7,int),"valid")>0
            lo=np.where(bad,0,np.maximum(raw,0));hi=np.where(bad,total,lo)
            assert np.all((lo<=hi)&(lo>=0))
            if not opts:
                cases.append(dict(home=home,day=day,activity=uid,status="no_plan",options=0))
                continue
            y0=plans[opts[0]["key"]];ymin=plans[opts[j["min_idx"]]["key"]]
            lag=timing.lag_cells(k,30)
            contexts=[("measured",-1,actk)]
            for rep,rot in enumerate(timing.STEPS):
                z=timing.transformed(k,lag,rot)
                contexts.append(("separate",rep,z[:,sub].sum(axis=0,dtype=float)))
            slot_rows=[]
            for idx,d in enumerate(opts):
                y=plans[d["key"]];s=stats(y)
                assert len(y)==len(a) and (s["platforms"],s["ending"])==(r["platforms"],r["ending"])
                displacement=int(np.abs(np.asarray(s["edges"])-np.asarray(r["edges"])).max()*DT) if r["edges"] else None
                for scene,rep,kw in contexts:
                    floor,ceiling=lo+kw,hi+kw
                    low,high=gain_bounds(y0,y,floor,ceiling)
                    assert low<=high+1e-7
                    slot_rows.append(dict(home=home,day=day,activity=uid,n=len(a),scene=scene,rotation=rep,
                        donor=d["donor"],idx=idx,lowest_wh=idx==j["min_idx"],lag_s=lag*DT,valley_s=s["valley_s"],
                        measured_valley_s=r["valley_s"],platforms=s["platforms"],end=s["ending"],
                        max_edge_error_s=displacement,wh=s["wh"],measured_wh=r["wh"],measured_peak_w=total.max(),
                        peak_lo_w=(y+floor).max(),peak_hi_w=(y+ceiling).max(),gain_lo_w=low,gain_hi_w=high,
                        uncertain_s=int(bad.sum()*DT)))
            rows+=slot_rows
            obs=[row for row in slot_rows if row["scene"]=="measured"]
            saved=opts[0]["wh"]-opts[j["min_idx"]]["wh"]
            cases.append(dict(home=home,day=day,activity=uid,status="ok",options=len(opts),selected=j["min_idx"],
                measured_peak=total.max(),default_wh=opts[0]["wh"],min_wh=opts[j["min_idx"]]["wh"],
                default_valley_s=opts[0]["valley_s"],min_valley_s=opts[j["min_idx"]]["valley_s"],true_valley_s=r["valley_s"],
                saved_wh=saved,lo=obs[j["min_idx"]]["gain_lo_w"],hi=obs[j["min_idx"]]["gain_hi_w"],
                best_robust_w=max(t["gain_lo_w"] for t in obs),platforms=r["platforms"]))
            if len(opts)>1 and (home not in examples or saved>examples[home][0]):
                examples[home]=(saved,uid,a,y0,ymin,total,actk,lo,hi,contexts[1][2])
    pd.DataFrame(rows).to_csv(OUT/"dishwasher_options.csv.gz",index=False)
    pd.DataFrame(cases).to_csv(OUT/"dishwasher_starts.csv",index=False)
    fig,axes=plt.subplots(len(examples),2,figsize=(13,2.9*len(examples)),layout="constrained",squeeze=False)
    for ax,(h,(saved,uid,a,y0,ym,total,k,lo,hi,shift)) in zip(axes,sorted(examples.items())):
        x=np.arange(len(a))*DT/60
        for y,n in [(a,"Measured DW"),(y0,"Nearest plan"),(ym,"Lowest Wh plan")]:ax[0].plot(x,y,lw=.9,label=n)
        for y,n in [(total,"Measured mains"),(ym+k+lo,"Plan + measured kitchen"),(ym+shift+lo,"Plan + shifted kitchen")]:
            ax[1].plot(x,y,lw=.85,label=n)
        ax[1].fill_between(x,ym+k+lo,ym+k+hi,alpha=.14)
        for p in ax:p.set(xlabel="Minutes from observed start",ylabel="W");p.legend(fontsize=7)
        ax[0].set_title(f"House {timing.base.HOUSES[h]} | {uid} | difference {saved:.1f} Wh")
        ax[1].set_title("Same start, household paths (lower bounds)")
    fig.savefig(OUT/"dishwasher_scenes.png",dpi=145);plt.close(fig)
    print(pd.DataFrame(cases).groupby(["home","status"]).size())


if __name__=="__main__":
    pars=argparse.ArgumentParser();pars.add_argument("stage",choices=["plan","replay"])
    if pars.parse_args().stage=="plan":plan()
    else:replay()
