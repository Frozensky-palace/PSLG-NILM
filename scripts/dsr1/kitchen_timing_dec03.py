"""Balanced within-day timing perturbations and paired REFIT kitchen-peak scoring."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables
from scipy.stats import wasserstein_distance

import kitchen_joint_scene_dec03 as base

OUT = Path("runs/dsr1/kitchen_timing_dw_dec03")
REG = Path("docs/dataset_simulation/kitchen_timing_dw_dec03.md")
STEPS = tuple(itertools.permutations((-1, 0, 1)))
N = 86400 // base.STEP


def source_rows(period):
    records = json.loads((base.OUT / "calendar.json").read_text())
    old = pd.read_csv(base.OUT / f"{period}_coverage.csv")
    good = set(zip(old.loc[old.reason == "ok", "home"], old.loc[old.reason == "ok", "day"]))
    return [r for r in records if r["period"] == period and (r["home"], r["day"]) in good]


def load(period, name="kitchen"):
    rows = source_rows(period)
    if name == "dw":
        windows = json.loads(base.WINDOWS.read_text())
        parts = [json.loads(p.read_text(encoding="utf8"))["channels"] for p in base.CFG.glob("p0_time_partitions*json")]
        for r in rows:
            ch = windows[r["home"]]["channel"]
            r["channels"] = [ch]
            for p in parts:
                if "REFIT|" + ch in p:
                    lo, hi = p["REFIT|" + ch]["train"]
                    r["low"] = max(r["low"], lo)
                    r["high"] = min(r["high"], hi)
        within = [r for r in rows if r["low"] <= r["start_ns"]-60*base.NS and r["start_ns"]+(86400+60)*base.NS <= r["high"]]
        skipped = [dict(home=r["home"], day=r["day"], reason="outside_dw_train") for r in rows if r not in within]
        rows = within
    else:
        skipped = []
    all_days = {}
    counts = []
    with tables.open_file("datasets/refit.h5") as db, (OUT / f"{name}_{period}_read.jsonl").open("w") as log:
        # read_days expects a non-empty list for each registered house.
        assert set(r["home"] for r in rows) == set(base.HOUSES)
        all_days, counts = base.read_days(db, rows, period, log)
    pd.concat([counts, pd.DataFrame(skipped)],ignore_index=True).to_csv(OUT / f"{name}_{period}_days.csv", index=False)
    if name == "kitchen":
        assert len(all_days) == len(rows)
    return all_days


def lag_cells(kitchen, minutes):
    for m in (30, 15, 5, 1):
        if m > minutes:
            continue
        lag = m*60//base.STEP
        edge = lag + 35//base.STEP
        if np.max(kitchen[:, :edge]) < 500 and np.max(kitchen[:, -edge:]) < 500:
            return lag
    return 0


def observed(k):
    tags = [base.pulses(y) for y in k]
    overlap = np.sum([t[0] for t in tags],axis=0)>=2
    near = any(np.any(abs(a[:,None]-b[None,:])<=120)
               for a,b in itertools.combinations([t[1] for t in tags],2))
    total = k.sum(axis=0)
    return dict(peak=float(total.max()), concurrent=int(overlap.any()), overlap_s=int(overlap.sum()*5),
                near=int(near), kitchen3=int(total.max()>=3000)), [len(t[1]) for t in tags]


def transformed(kitchen, lag, rotation):
    return np.stack([np.roll(y, lag*s) for y,s in zip(kitchen,rotation)])


def measure(period):
    days = load(period)
    dates = {(r["home"],r["day"]):r["stratum"] for r in source_rows(period)}
    reference = pd.read_csv(base.OUT / f"{period}_real.csv").query("slot == 'day'").set_index(["home","day"])
    rows=[]; examples={}
    for (home,day),signals in days.items():
        k=signals[1:]; truth,counts=observed(k); fixed=reference.loc[home,day]
        assert abs(truth["peak"]-fixed.kitchen)<.002 and truth["concurrent"]==fixed.concurrent and truth["near"]==fixed.near
        assert counts==[fixed[n] for n in base.NAMES]
        for minutes in (5,30):
            lag=lag_cells(k, minutes)
            pairs=[]
            for rep,rotation in enumerate(STEPS):
                z=transformed(k,lag,rotation)
                scores,shifted=observed(z)
                assert shifted==counts
                assert np.allclose(k.sum(axis=1,dtype=float),z.sum(axis=1,dtype=float),rtol=1e-12) and np.array_equal(k.max(axis=1),z.max(axis=1))
                together=transformed(k,lag,[rotation[0]]*3)
                same,_=observed(together)
                assert same==truth or (same["near"]!=truth["near"] and all(same[i]==truth[i] for i in truth if i!="near"))
                for arm,score in [("separate",scores),("together",same)]:
                    rows.append(dict(home=home,day=day,stratum=dates[home,day],minutes=minutes,lag_s=lag*5,
                                     rep=rep,arm=arm,**dict(zip(base.NAMES,counts)),**score))
                pairs.append((scores["peak"],rotation))
            if minutes==30 and period=="late":
                delta=abs(truth["peak"]-np.mean([p for p,_ in pairs]))
                if home not in examples or delta>examples[home][0]:
                    peak,rot=min(pairs,key=lambda p:abs(p[0]-np.mean([x[0] for x in pairs])))
                    examples[home]=(delta,day,k.copy(),transformed(k,lag,rot),lag,rot)
    df=pd.DataFrame(rows)
    df.to_csv(OUT / f"{period}_timing.csv.gz",index=False)
    if examples:
        fig,axes=plt.subplots(3,2,figsize=(12,8),layout="constrained")
        for ax,(home,(_,day,k,z,lag,rot)) in zip(axes,sorted(examples.items())):
            center=k.sum(axis=0).argmax(); sl=slice(max(0,center-750),min(N,center+751))
            for a,w,title in zip(ax,[k,z],["Measured","Separate shifts"]):
                for y,n in zip(w,base.NAMES):a.plot(np.arange(sl.start,sl.stop)*5/3600,y[sl],lw=.9,label=n)
                a.plot(np.arange(sl.start,sl.stop)*5/3600,w.sum(axis=0)[sl],color="#252525",alpha=.65,lw=.8,label="Kitchen sum")
                a.set(title=f"House {base.HOUSES[home]} | {day} | {title} | daily peak {w.sum(axis=0).max():.0f} W",xlabel="Local hour",ylabel="W")
            ax[0].legend(fontsize=7,ncol=2)
        fig.savefig(OUT/"kitchen_timing.png",dpi=145);plt.close(fig)
    return df


def score():
    early=pd.read_csv(OUT/"early_timing.csv.gz")
    late=pd.read_csv(OUT/"late_timing.csv.gz")
    truth=pd.read_csv(base.OUT/"late_real.csv").query("slot=='day'")
    old=pd.read_csv(base.OUT/"forecast.csv.gz").query("slot=='day' and arm=='independent'").rename(columns={"kitchen":"peak"})
    old["kitchen3"]=old.peak>=3000
    truth=truth.assign(kitchen3=truth.kitchen>=3000)
    output=[]; scores=[]
    for (h,st),g in truth.groupby(["home","stratum"]):
        for arm,minutes in [("independent",0),("together",30),("separate",30),("together",5),("separate",5)]:
            pred=(old if not minutes else early[(early.arm==arm)&(early.minutes==minutes)])
            pred=pred[(pred.home==h)&(pred.stratum==st)]
            row=dict(home=h,stratum=st,arm=arm,minutes=minutes,n=len(g),w1_w=wasserstein_distance(g.kitchen,pred.peak))
            for label in ("near","concurrent","kitchen3"):
                p=pred[label].mean()
                error=(g[label].astype(float)-p)**2
                row[label+"_p"]=p
                row[label+"_brier"]=error.mean()
                scores.extend(dict(home=h,day=d,metric=label,arm=arm,minutes=minutes,actual=int(y),prob=p,brier=e)
                              for d,y,e in zip(g.day,g[label],error))
            output.append(row)
    pd.DataFrame(scores).to_csv(OUT/"late_forecast_scores.csv.gz",index=False)
    t=pd.DataFrame(output)
    summary=[]
    for (h,arm,minutes),g in t.groupby(["home","arm","minutes"]):
        summary.append(dict(home=h,arm=arm,minutes=minutes,n=g.n.sum(),**{c:np.average(g[c],weights=g.n) for c in t.columns[5:]}))
    pd.DataFrame(summary).to_csv(OUT/"timing_summary.csv",index=False)
    daily=late.groupby(["home","day","minutes","lag_s","arm"])[["peak","overlap_s","concurrent","kitchen3","near"]].mean().unstack("arm")
    daily.columns=["_".join(c) for c in daily.columns]
    daily.to_csv(OUT/"late_day_pairs.csv")
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["early","late"]);stage=p.parse_args().stage
    OUT.mkdir(exist_ok=True)
    for path,h in json.loads((base.OUT/"lock.json").read_text()).items():assert base.digest(Path(path))==h
    lock=OUT/"timing_lock.json"
    if stage=="early":
        measure(stage)
        lock.write_text(json.dumps({str(f):base.digest(f) for f in [REG,Path(__file__),base.OUT/"lock.json",OUT/"early_timing.csv.gz"]},indent=2))
    else:
        for path,h in json.loads(lock.read_text()).items():assert base.digest(Path(path))==h
        measure(stage);score()
