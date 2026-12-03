"""Lock historical-window choices, then join archived kitchen scene scores."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path("runs/dsr1/kitchen_timing_dw_dec03")
PROTOCOL = Path("docs/dataset_simulation/dw_platform_windows_dec03.md")
LIMITS = {"exact": 0, "60s": 60, "300s": 300, "free": float("inf")}
HOUSE = {"R2": 2, "R3": 3, "R4": 5}
EPS = 1e-6


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(out):
    path = SOURCE / "dishwasher_choices.json"
    prior = json.loads((SOURCE / "dishwasher_lock.json").read_text())
    assert digest(path) == prior[str(path)]
    choices = []
    for job in json.loads(path.read_text()):
        activity = job["target"]["activity"]
        home = job["target"]["home"]
        plans = job["options"]
        for policy, limit in LIMITS.items():
            available = []
            if plans:
                reference = np.asarray(plans[0]["edges"], dtype=int)
                for idx, plan in enumerate(plans):
                    assert plan["donor"].startswith(home+"_") and plan["donor"].split("_")[1] < activity.split("_")[1]
                    edges = np.asarray(plan["edges"], dtype=int)
                    assert edges.shape == reference.shape
                    difference = np.max(np.abs(reference - edges), initial=0) * 5
                    if difference <= limit:
                        available.append(idx)
                assert 0 in available
            selected = min(available, key=lambda i: (plans[i]["wh"], i)) if available else None
            choices.append(dict(home=home, activity=activity, policy=policy, allowed=available, selected=selected))
    file = out / "choices.json"
    file.write_text(json.dumps(choices))
    pins = {str(p): digest(p) for p in (file, path, SOURCE/"dishwasher_lock.json", Path(__file__), PROTOCOL)}
    (out/"lock.json").write_text(json.dumps(pins,indent=2))


def direction(low, high):
    if low > EPS:
        return "lower"
    if high < -EPS:
        return "higher"
    if abs(low)<=EPS and abs(high)<=EPS:
        return "equal"
    return "unknown"


def score(out):
    for path, pin in json.loads((out/"lock.json").read_text()).items():
        assert digest(Path(path)) == pin
    archive = pd.read_csv(SOURCE/"dishwasher_options.csv.gz")
    assert len(archive)==5334 and not archive.duplicated(["activity","idx","rotation"]).any()
    scores = {(uid,rep): g.set_index("idx").sort_index() for (uid,rep),g in archive.groupby(["activity","rotation"])}
    choices = json.loads((out/"choices.json").read_text())
    events=[]; scenes=[]
    for job in choices:
        uid,policy,idx = job["activity"],job["policy"],job["selected"]
        rec=dict(home=job["home"],activity=uid,policy=policy,options=len(job["allowed"]),selected=idx)
        if idx is None:
            events.append(dict(**rec,status="no_plan"))
            continue
        measured=scores[uid,-1]; base,sel=measured.loc[0],measured.loc[idx]
        assert sel.wh<=base.wh+EPS
        signs=[]
        for rep in range(-1,6):
            g=scores[uid,rep];s=g.loc[idx];keep=g.loc[job["allowed"]]
            sign=direction(s.gain_lo_w,s.gain_hi_w);signs.append(sign)
            gain=float(keep.gain_lo_w.max())
            scenes.append(dict(**rec,rotation=rep,dir=sign,lower_w=s.gain_lo_w,upper_w=s.gain_hi_w,
                               best_guaranteed_w=gain,upper_opportunity_w=keep.gain_hi_w.max(),
                               peak_low_w=s.peak_lo_w,peak_high_w=s.peak_hi_w))
        usable=pd.notna(sel.max_edge_error_s)
        h0=usable and base.max_edge_error_s<=60
        h1=usable and sel.max_edge_error_s<=60
        events.append(dict(**rec,status="ok",donor=sel.donor,switched=idx!=0,saved_wh=base.wh-sel.wh,
            wh=sel.wh,energy_abs_wh=abs(sel.wh-sel.measured_wh),valley_abs_s=abs(sel.valley_s-sel.measured_valley_s),
            evaluated_edges=int(usable),max_edge_error_s=sel.max_edge_error_s,hit60=int(h1),lost=int(h0 and not h1),
            gained=int(h1 and not h0),platforms=int(sel.platforms),ending=sel.end,dir=signs[0],
            lower_w=sel.gain_lo_w,upper_w=sel.gain_hi_w,opportunity=bool(measured.loc[job["allowed"],"gain_lo_w"].max()>EPS),
            reverse=sum({a,signs[0]}=={"higher","lower"} for a in signs[1:])))
    e=pd.DataFrame(events);e.to_csv(out/"starts.csv",index=False)
    pd.DataFrame(scenes).to_csv(out/"scenes.csv.gz",index=False)
    v=e[e.status=="ok"].copy()
    old=pd.read_csv(SOURCE/"dishwasher_paired_starts.csv").set_index("activity")
    free=v[v.policy=="free"].set_index("activity").loc[old.index]
    assert (free.donor==old.cheap).all() and np.allclose(free.saved_wh,old.saved_wh,rtol=0,atol=EPS)
    summary=[]
    for (home,pol),g in v.groupby(["home","policy"]):
        ratio=g.saved_wh.sum()/free[free.home==home].saved_wh.sum()
        summary.append(dict(home=home,policy=pol,n=len(g),alternatives=(g.options>1).sum(),switched=g.switched.sum(),
            saved_wh_sum=g.saved_wh.sum(),saved_wh_mean=g.saved_wh.mean(),fraction_of_free=ratio,
            hit60=g.hit60.sum(),lost=g.lost.sum(),gained=g.gained.sum(),valley_mae_s=g.valley_abs_s.mean(),
            energy_mae_wh=g.energy_abs_wh.mean(),opportunities=g.opportunity.sum(),lower=(g.dir=="lower").sum(),
            higher=(g.dir=="higher").sum(),unknown=(g.dir=="unknown").sum(),reversals=(g.reverse>0).sum()))
    tab=pd.DataFrame(summary)
    tab.to_csv(out/"by_house.csv",index=False)
    figure(out,v,free)
    print(tab.round(3).to_string(index=False))


def figure(out,events,free):
    jobs={j["target"]["activity"]:j for j in json.loads((SOURCE/"dishwasher_choices.json").read_text())}
    fig,axes=plt.subplots(3,1,figsize=(10,8.2),layout="constrained")
    with np.load(SOURCE/"dishwasher_measured.npz") as measured, np.load(SOURCE/"dishwasher_candidates.npz") as curves:
        for (home,g),ax in zip(events[events.policy=="60s"].groupby("home"),axes):
            g=g.set_index("activity");loss=free.loc[g.index,"saved_wh"]-g.saved_wh
            uid=loss.sort_index().idxmax()
            j=jobs[uid];plans=j["options"]
            series=[(measured[uid],"Measured","#303536"),
                    (curves[plans[int(free.loc[uid,"selected"])]["key"]],"Lowest Wh, unrestricted","#c9733a"),
                    (curves[plans[int(g.loc[uid,"selected"])]["key"]],"Lowest Wh within 60 s","#176b85")]
            for a,b in plans[0]["edges"]:
                for i in (a,b):ax.axvspan((i*5-60)/60,(i*5+60)/60,color="#88a2a7",alpha=.20)
            for y,label,color in series:ax.plot(np.arange(len(y))*5/60,y,lw=.95,label=label,color=color)
            ax.set(title=f"REFIT house {HOUSE[home]} | {uid} | window costs {loss.loc[uid]:.1f} Wh vs unrestricted",
                   xlabel="Minutes from start",ylabel="Power (W)")
            ax.legend(fontsize=8,ncol=3)
    fig.savefig(out/"curves.png",dpi=150);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","score"))
    parser.add_argument("--output",type=Path,default=Path("runs/dsr1/dw_platform_windows_dec03"))
    args=parser.parse_args()
    if args.stage=="lock":
        args.output.mkdir(exist_ok=False)
        lock(args.output)
    else:
        if (args.output/"by_house.csv").exists():
            raise FileExistsError(args.output/"by_house.csv")
        score(args.output)
