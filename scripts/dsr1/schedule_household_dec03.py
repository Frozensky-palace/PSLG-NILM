"""Replay three-field dishwasher schedules in verified, training-only household backgrounds."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from core_house_realizer_bridge_dec03 import NS, SOURCES
from dishwasher_schedule_options import load_source
from eco_exclusive_heat_transfer import Background, START
from history_valley_planner_dec03 import CONFIG, stretch
from household_expand_dec03 import background as refit_background
from schedule_library_dec03 import OUT as ARCHIVE, digest

ROOT=ARCHIVE.parent
OUT=ROOT/"schedule_household_dec03"
SPEC=Path("docs/dataset_simulation/schedule_household_dec03.md")
JOBS=ARCHIVE/"candidate_plans.jsonl"
EPS=1e-8
VIEWS=["near5","spread5"]
POLICIES=["energy","historical","budget10","cautious"]


def sample(db,eco,regions,start,job,lag,log):
    n=job["samples"]; step=job["step_s"]
    zone="Europe/Zurich" if eco is not None else "Europe/London"
    launch=pd.Timestamp(start,unit="ns",tz=zone)
    try:
        stamp=(launch-pd.DateOffset(days=lag)).value if lag else start
    except (ValueError,OverflowError) as err:
        return None,type(err).__name__
    if lag: assert stamp+(step*n+60)*NS<start
    if eco is not None:
        return eco.read(pd.Timestamp(stamp+START*NS,tz="UTC"),n,job["activity"],lag)
    window=next((r for r in regions if r["start_ns"]<=stamp-60*NS and stamp+(n*step+60)*NS<=r["end_ns"]),None)
    if window is None:return None,"outside_training_region"
    win=dict(origin=window["start_ns"],deadline=window["end_ns"],channel="building15/elec/meter7")
    return refit_background(db,win,stamp,n,log,[job["activity"],lag])


def choose(ids,wh,past):
    cheapest=min(ids,key=lambda i:wh[i])
    choices={k:cheapest for k in POLICIES}
    if len(past)<4:return choices
    avg=past.mean(axis=0)
    def best(pool):
        return min(pool,key=lambda i:(round(float(avg[i]),8),float(wh[i]),ids.index(i)))
    choices["historical"]=best(ids)
    choices["budget10"]=best([i for i in ids if wh[i]<=wh[cheapest]+10+EPS])
    safe=[cheapest]
    for i in ids:
        g=past[:,cheapest]-past[:,i]
        if g.min()>EPS and g.min()>=.5*np.median(g):safe.append(i)
    choices["cautious"]=best(safe)
    return choices


def run(stage):
    OUT.mkdir(exist_ok=True)
    jobs=[j for j in map(json.loads,JOBS.read_text().splitlines()) if j["source"] in SOURCES]
    keys=[SPEC,Path(__file__),JOBS,CONFIG]
    choices=[];histlog=[];scenes=[];options=[];performance=[];buffers={}
    if stage=="score":
        for p,h in json.loads((OUT/"receipt.json").read_text()).items():assert digest(Path(p))==h,p
        saved=pd.read_csv(OUT/"choices.csv").set_index(["source","activity","view"])
    for sid,path in SOURCES.items():
        manifest=path/"activity_manifest.csv";keys.append(manifest)
        events=pd.read_csv(manifest).set_index("activity_id")
        regions=[]
        if sid=="D3":
            coverage=path/"coverage.json";keys.append(coverage)
            regions=json.loads(coverage.read_text())["region_table"]
        waves,meta,m,book=load_source(sid)
        keys.extend([book/"state_inventory.csv",book/"state_waveforms.npz"])
        with tables.open_file("datasets/"+("eco" if sid=="D4" else "refit")+".h5") as db,(OUT/(sid+"_"+stage+"_access.jsonl")).open("w") as log:
            eco=Background(db,log) if sid=="D4" else None
            for j in (e for e in jobs if e["source"]==sid):
                uid=j["activity"];start=int(events.loc[uid,"start_ns"])
                base=dict(source=sid,activity=uid,panel=j["panel"],start_ns=start)
                names=[d["activity"] for d in j["donors"]]
                if not names:
                    if stage=="score":scenes.append(dict(**base,n_plans=0,status="no_plan",days=0))
                    continue
                ys=np.stack([stretch(waves[k],j["samples"]) for k in names])
                for k,y,d in zip(names,ys,j["donors"]):
                    assert meta.loc[k,"stop"]*NS<start
                    assert m.spans(y)==[tuple(pair) for pair in d["spans"]] and m.ending(y)[0]==j["requested_tail"]
                wh=ys.sum(axis=1,dtype=float)*m.dt/3600
                if stage=="select":
                    peaks=[]
                    for lag in range(1,8):
                        bg,status=sample(db,eco,regions,start,j,lag,log)
                        if bg is not None:peaks.append((ys+bg).max(axis=1))
                        histlog.append(dict(**base,lag=lag,status=status))
                    for view in VIEWS:
                        picks=choose(j["selection"][view],wh,np.asarray(peaks))
                        choices.append(dict(**base,view=view,days=len(peaks),**{p:names[i] for p,i in picks.items()}))
                    continue
                bg,status=sample(db,eco,regions,start,j,0,log)
                days=int(saved.loc[(sid,uid,"near5"),"days"])
                scenes.append(dict(**base,n_plans=len(ys),status=status,days=days))
                if bg is None:continue
                buffers[sid+"_"+uid]=bg
                actual=waves[uid]
                peak=float((bg+actual).max())
                pp=(ys+bg).max(axis=1)
                for view in VIEWS+["all25"]:
                    ids=j["selection"][view];reference=min(ids,key=lambda i:wh[i])
                    for i in ids:options.append(dict(**base,view=view,days=days,donor=names[i],wh=wh[i],peak_w=pp[i],actual_peak_w=peak))
                    if view=="all25":continue
                    d=saved.loc[(sid,uid,view)]
                    for p in POLICIES:
                        i=names.index(d[p]);assert i in ids
                        gain=pp[reference]-pp[i];cost=wh[i]-wh[reference]
                        assert cost>=-EPS and (p!="budget10" or cost<=10+EPS)
                        if days<4:assert i==reference
                        performance.append(dict(**base,view=view,days=days,policy=p,chosen=names[i],base_donor=names[reference],
                            switched=i!=reference,gain_w=gain,extra_wh=cost,oracle_gain_w=pp[reference]-pp[ids].min()))
    if stage=="select":
        dest=OUT/"choices.csv"
        pd.DataFrame(choices).to_csv(dest,index=False)
        pd.DataFrame(histlog).to_csv(OUT/"history_windows.csv",index=False)
        (OUT/"receipt.json").write_text(json.dumps({str(p):digest(p) for p in keys+[dest,OUT/"history_windows.csv"]},indent=2))
    else:
        pd.DataFrame(scenes).to_csv(OUT/"coverage.csv",index=False)
        pd.DataFrame(options).to_csv(OUT/"candidate_peaks.csv",index=False)
        pd.DataFrame(performance).to_csv(OUT/"strategies.csv",index=False)
        np.savez_compressed(OUT/"observed_backgrounds.npz",**buffers)
        summarize()


def summarize():
    cov=pd.read_csv(OUT/"coverage.csv");df=pd.read_csv(OUT/"candidate_peaks.csv");pol=pd.read_csv(OUT/"strategies.csv")
    r=df.groupby(["source","panel","activity","view"]).agg(low=("peak_w","min"),high=("peak_w","max"),truth=("actual_peak_w","first"),days=("days","first")).reset_index()
    r["width"]=r.high-r.low
    r["covered"]=(r.truth>=r.low-EPS)&(r.truth<=r.high+EPS)
    r.to_csv(OUT/"ranges.csv",index=False)
    perf=[]
    for scope,f in [("adequate",pol[pol.days>=4]),("all_valid",pol)]:
        for (sid,view,p),g in f.groupby(["source","view","policy"]):
            perf.append(dict(scope=scope,source=sid,view=view,policy=p,n=len(g),switch=g.switched.sum(),better=(g.gain_w>EPS).sum(),
                tied=(abs(g.gain_w)<=EPS).sum(),worse=(g.gain_w< -EPS).sum(),mean_gain_w=g.gain_w.mean(),
                median_gain_w=g.gain_w.median(),mean_extra_wh=g.extra_wh.mean(),mean_oracle_gain_w=g.oracle_gain_w.mean()))
    perf=pd.DataFrame(perf);perf.to_csv(OUT/"summary.csv",index=False)
    print(cov.groupby("source").agg(n=("activity","size"),candidate=("n_plans",lambda v:(v>0).sum()),observed=("status",lambda v:(v=="ok").sum())))
    print(perf[(perf.scope=="adequate")&(perf.view=="spread5")].round(2).to_string(index=False))
    print(r.groupby(["source","view"]).agg(n=("width","size"),width=("width","median"),cover=("covered","mean")).round(2))
    plot(df,pol)


def plot(df,pol):
    eligible=pol[(pol.view=="spread5")&(pol.policy=="historical")&(pol.days>=4)]
    picks=[]
    for sid,g in eligible.groupby("source"):
        switched=g[g.switched]
        if switched.empty:picks.append(g.iloc[0])
        else:picks.extend([switched.loc[switched.gain_w.idxmax()],switched.loc[switched.gain_w.idxmin()]])
    if not picks:return
    fig,axes=plt.subplots(len(picks),1,figsize=(10,len(picks)*2.75),layout="constrained",squeeze=False)
    with np.load(OUT/"observed_backgrounds.npz") as data:
        for ax,r in zip(axes[:,0],picks):
            waves,_,m,_=load_source(r.source)
            bg=data[r.source+"_"+r.activity];x=np.arange(len(bg))*m.dt/60
            ax.plot(x,bg,color="grey",lw=.65,label="Measured background")
            for k,col,label in [(r.base_donor,"#178178","Lowest energy"),(r.chosen,"#cf642e","Historical peak choice")]:
                y=stretch(waves[k],len(bg));ax.plot(x,bg+y,color=col,lw=1,alpha=.9,label=label+" + background")
            ax.set(title=f"{r.source} {r.activity} | peak saving {r.gain_w:.1f} W, extra {r.extra_wh:.1f} Wh",xlabel="Minutes since start",ylabel="Household W")
            ax.legend(fontsize=7,ncol=3)
    fig.savefig(OUT/"real_backgrounds.png",dpi=145);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["select","score","summarize"])
    arg=parser.parse_args().stage
    if arg=="summarize":summarize()
    else:run(arg)
