"""Audit low excursions at a programme splice and at partially observed low-slot joins."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from low_slot_replay_20261202 import SOURCES, ROOT, OUT as OLD, spans, resize, describe
from eco_joint_program import BASE

OUT = ROOT / "runs/dsr1/dw_valley_join_check_20261203"
BASELINE = OUT.parent / "eco_joint_program_20261202"
CONTEXT = OUT.parent / "eco_join_context_20261202"


def masks(w, dt):
    result = []
    for mask, threshold in [(w < 10, 20), ((w >= 30) & (w < 200), 10)]:
        qualified = np.zeros(len(w), dtype=bool)
        for a, b in spans(mask):
            if (b-a)*dt >= threshold:
                qualified[a:b] = True
        result.append(qualified)
    return np.array(result)


def discrepancies(actual, reference, dt):
    result = {}
    for i, name in enumerate(("deep", "raised")):
        for kind, mask in (("added", actual[i] & ~reference[i]), ("lost", reference[i] & ~actual[i])):
            result[f"{name}_{kind}_s"] = int(mask.sum()*dt)
            result[f"{name}_{kind}_runs"] = len(spans(mask))
    return result


def programme():
    records = []
    plans = json.loads((BASELINE/"platform_edit_pieces.json").read_text())
    seams = pd.read_csv(CONTEXT/"joins.csv")
    @lru_cache(None)
    def donor(uid):
        with np.load(BASE/"activities"/(uid+".npz")) as z:
            w = z["grid_power_w"]
        return w, masks(w,1)
    for arm, file in (("old", BASELINE/"platform_edits.npz"), ("context",CONTEXT/"edited.npz")):
        with np.load(file) as waves:
            for request, original in plans.items():
                pieces = [p.copy() for p in original]
                rows = seams[(seams.key==request)&(seams.arm==arm)]
                for s in rows.itertuples():
                    j = s.edge_number
                    pieces[j-1][2] -= s.offset
                    pieces[j][1] -= s.offset
                w = np.concatenate([donor(uid)[0][a:b] for uid,a,b in pieces])
                assert np.array_equal(w,waves[request])
                ref = np.concatenate([donor(uid)[1][:,a:b] for uid,a,b in pieces],axis=1)
                records.append(dict(arm=arm,request=request,joins=len(pieces)-1,
                                    **discrepancies(masks(w,1),ref,1)))
    return pd.DataFrame(records)


def continuation():
    records = []
    examples = {}
    eligibility = pd.read_csv(OLD/"eligibility.csv").query("ok")
    for source,(folder,dt) in SOURCES.items():
        bank = {}
        group = eligibility[eligibility.source==source].sort_values("start_ns")
        assert group.query("split=='early'").start_ns.max() < group.query("split=='late'").start_ns.min()
        for r in group.itertuples():
            uid = r.activity
            p = ROOT/"runs/dsr1"/folder/"activities"/(uid.split("-",1)[1]+".npz")
            with np.load(p) as z:
                x = z["grid_power_w"][r.left:r.right]
            assert max(x)<200
            if r.split=="early":
                bank[uid]=x
                continue
            k = len(x)//2
            ids = sorted(bank,key=lambda v:(abs(len(bank[v])-len(x)),v))[:5]
            choices = [resize(bank[v],len(x)) for v in ids]
            i0=max(0,k-int(np.ceil(30/dt)))
            rank = min(range(len(ids)), key=lambda i:np.abs(x[i0:k]-choices[i][i0:k]).mean())
            outcomes = []
            natural = x[k]-x[k-1]
            truth = masks(x,dt)
            for arm,i in (("length",0),("history",rank)):
                v = choices[i]
                y = np.r_[x[:k],v[k:]]
                observed = masks(y,dt)
                ref = np.c_[truth[:,:k],masks(v,dt)[:,k:]]
                records.append(dict(source=source,request=uid,arm=arm,donor=ids[i],rank=i+1,
                    native_jump=natural,jump=y[k]-y[k-1],jump_ae=abs(y[k]-y[k-1]-natural),
                    width_ae=abs(describe(y,dt)[2]-describe(x,dt)[2])*dt,
                    energy_ae=abs(y.sum()-x.sum())*dt/3600,
                    **discrepancies(observed,ref,dt)))
                outcomes.append(y)
            if rank and source not in examples:
                examples[source] = uid,k,dt,x,*outcomes
    fig, axes=plt.subplots(len(examples),1,figsize=(9,2.6*len(examples)),layout="constrained")
    for ax,(src,(uid,k,dt,x,y1,y2)) in zip(np.atleast_1d(axes),examples.items()):
        for label,y,color in (("Measured",x,"black"),("Length",y1,"#db8727"),("Prefix",y2,"#1b81a5")):
            ax.plot((np.arange(len(y))-k)*dt,y,label=label,alpha=.8,color=color)
        ax.axvline(0,color="gray",lw=.8)
        ax.set(title=uid,xlabel="Seconds from join",ylabel="W",xlim=(-90,180))
        ax.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/"curves.png",dpi=135)
    plt.close(fig)
    return pd.DataFrame(records)


if __name__=="__main__":
    programme().to_csv(OUT/"programme.csv",index=False)
    rows=continuation()
    rows.to_csv(OUT/"slots.csv",index=False)
    rows.groupby(["source","arm"]).agg(n=("request","size"),jump_mae=("jump_ae","mean"),
        width_mae=("width_ae","mean"),energy_mae=("energy_ae","mean"),deep_added=("deep_added_s","sum"),
        deep_lost=("deep_lost_s","sum"),raised_added=("raised_added_s","sum"),
        raised_lost=("raised_lost_s","sum")).to_csv(OUT/"summary.csv")
