"""Replay an explicit low-valley duration preference in frozen REFIT menus."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dw_window_replication_dec03 import HOUSE, OUT as PREVIOUS, SOURCE, digest, stats, stretch
from kitchen_dishwasher_dec03 import ranges

OUT = Path("runs/dsr1/dw_valley_preference_dec03")
PROTOCOL = Path("docs/dataset_simulation/dw_valley_preference_dec03.md")
SPECS = {"free": None, "ref0": 0, "ref15": 15, "ref30": 30, "ref60": 60,
         "ask0": 15, "ask60": 15, "ask180": 15}


def verify(lock):
    for path, expected in json.loads(lock.read_text()).items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Input identity mismatch: {path}")


def record_lock(root, name, paths):
    (root/name).write_text(json.dumps({str(p):digest(p) for p in paths},indent=2))


def menu(bank, signatures, r):
    n = r.stop-r.start
    signature = (r.platforms,r.ending)
    pool = [k for k in bank if signatures[k]==signature and
            k.split("_")[0]==r.home and k.split("_")[1]<r.day]
    picks = sorted(pool,key=lambda k:(abs(np.log(len(bank[k])/n)),k))[:25]
    result = []
    reference = None
    for rank,k in enumerate(picks):
        y = stretch(bank[k],n)
        s = stats(y)
        if (s["platforms"],s["ending"])!=signature:
            continue
        edges = np.asarray(s["edges"],dtype=int)
        if reference is None:
            reference = edges
        error = int(np.abs(edges-reference).max(initial=0)*5)
        if error<=60:
            result.append((dict(donor=k,rank=rank,wh=s["wh"],valley_s=s["valley_s"],
                                edge_error_to_request_s=error),y))
    return result


def plan(root):
    root.mkdir(parents=True,exist_ok=False)
    verify(PREVIOUS/"choices_lock.json")
    verify(SOURCE/"dishwasher_lock.json")
    req=pd.read_csv(PREVIOUS/"choices.csv")
    seeds=pd.read_csv(SOURCE/"dishwasher_groups.csv").query("period=='early' and reason=='ok'")
    with np.load(SOURCE/"dishwasher_measured.npz") as z:
        bank={k:z[k] for k in seeds.activity}
    signatures={}
    for k,y in bank.items():
        s=stats(y)
        signatures[k]=(s["platforms"],s["ending"])
    inputs=[PROTOCOL,Path(__file__),PREVIOUS/"choices_lock.json",SOURCE/"dishwasher_lock.json"]
    record_lock(root,"inputs.json",inputs)
    rows=[]; donors=[]; outputs={}
    with np.load(PREVIOUS/"plans.npz") as frozen:
        for r in req.itertuples():
            offers=menu(bank,signatures,r)
            assert bool(offers)==(r.status=="ok")
            if offers:
                assert len(offers)==r.full and offers[0][0]["donor"]==r.base
                cheapest=min(offers,key=lambda t:(t[0]["wh"],t[0]["rank"]))
                assert cheapest[0]["donor"]==r.new
                assert np.array_equal(cheapest[1],frozen[r.activity+"_new"])
            donors.extend(dict(activity=r.activity,home=r.home,**d) for d,_ in offers)
            for policy,tolerance in SPECS.items():
                row=dict(home=r.home,activity=r.activity,policy=policy,pool=len(offers))
                rows.append(row)
                goal=int(policy[3:]) if policy.startswith("ask") else offers[0][0]["valley_s"] if offers else None
                eligible=[(d,y) for d,y in offers if tolerance is None or abs(d["valley_s"]-goal)<=tolerance]
                row.update(target_s=goal,tolerance_s=tolerance,candidates=len(eligible))
                if not eligible:
                    row["status"]="no_valley_support" if offers else "no_base_plan"
                    continue
                selected,y=min(eligible,key=lambda t:(t[0]["wh"],t[0]["rank"]))
                row.update(status="ok",**selected)
                key=r.activity+"__"+selected["donor"]
                outputs.setdefault(key,y)
    pd.DataFrame(donors).to_csv(root/"menu.csv",index=False)
    pd.DataFrame(rows).to_csv(root/"choices.csv",index=False)
    np.savez_compressed(root/"selected.npz",**outputs)
    record_lock(root,"selection_lock.json",[root/p for p in ("inputs.json","menu.csv","choices.csv","selected.npz")])


def evaluate(root):
    verify(root/"selection_lock.json")
    verify(root/"inputs.json")
    verify(PREVIOUS/"choices_lock.json")
    rows=pd.read_csv(root/"choices.csv")
    previous=pd.read_csv(PREVIOUS/"paired.csv").set_index("activity")
    with np.load(PREVIOUS/"measured.npz") as source,np.load(root/"selected.npz") as waves:
        observations={k:stats(source[k][3:-3].astype(float)) for k in source.files}
        results=[]
        for r in rows.itertuples(index=False):
            result=r._asdict()
            results.append(result)
            if r.status!="ok":
                continue
            truth=observations[r.activity]
            old=previous.loc[r.activity]
            y=waves[r.activity+"__"+r.donor]
            s=stats(y)
            assert len(y)==old.stop-old.start and (s["platforms"],s["ending"])==(truth["platforms"],truth["ending"])
            assert np.isclose(r.wh,s["wh"],rtol=0,atol=1e-7) and r.valley_s==s["valley_s"]
            err=int(np.abs(np.asarray(s["edges"])-truth["edges"]).max()*5) if s["edges"] else None
            result.update(actual_edge_error_s=err,actual_valley_s=truth["valley_s"],
                          valley_mae_s=abs(s["valley_s"]-truth["valley_s"]),cost_wh=s["wh"]-old.new_wh,
                          saved_vs_five_wh=old.old_wh-s["wh"])
            assert result["cost_wh"]>=-1e-6
        d=pd.DataFrame(results)
        d.to_csv(root/"per_start.csv",index=False)
        fig,axes=plt.subplots(3,2,figsize=(13,8.2),layout="constrained",width_ratios=[2,1])
        base=d.query("policy=='free' and status=='ok'").set_index("activity")
        for (h,g), (ax,zoom) in zip(d.query("policy=='ref15' and status=='ok'").groupby("home"),axes):
            r=g.sort_values(["cost_wh","activity"],ascending=[False,True]).iloc[0]
            uid=r.activity
            previous_y=waves[uid+"__"+base.loc[uid,"donor"]]
            current_y=waves[uid+"__"+r.donor]
            ys=(source[uid][3:-3],previous_y,current_y)
            labels=("Measured","Lowest Wh","Valley constraint")
            colors=("#303536","#c37333","#087988")
            for y,label,color in zip(ys,labels,colors):
                t=np.arange(len(y))*5/60
                for panel in (ax,zoom):
                    panel.plot(t,y,label=label,color=color,linewidth=1)
            spans=[max(ranges(y<10),key=lambda p:p[1]-p[0],default=None) for y in ys]
            for i,(span,color) in enumerate(zip(spans,colors)):
                if span:
                    a,b=span
                    ax.plot([a*5/60,b*5/60],[.03+.033*i]*2,color=color,lw=3,transform=ax.get_xaxis_transform())
            center=spans[-1] or spans[1] or spans[0]
            if center:
                a,b=center
                zoom.set_xlim(max(0,a*5/60-1),min(len(current_y)*5/60,b*5/60+1))
            zoom.set_ylim(-2,90)
            zoom.axhline(10,color="#555555",ls=":",lw=1)
            ax.set_title(f"REFIT house {HOUSE[h]} | {uid} | cost {r.cost_wh:.1f} Wh")
            zoom.set_title(f"Low power detail | requested {r.target_s:.0f} s")
            for panel in (ax,zoom):
                panel.set(xlabel="Minutes since start",ylabel="Power (W)")
            ax.legend(ncol=3,fontsize=8)
        fig.savefig(root/"curves.png",dpi=150)
        plt.close(fig)
    pairs=[]
    for (h,p),g in d.groupby(["home","policy"]):
        ok=g[g.status=="ok"].copy()
        ref=base.loc[ok.activity]
        prev_err=ref.valley_mae_s.to_numpy()
        v=ok.valley_mae_s.to_numpy()
        hit=ok.actual_edge_error_s.to_numpy()<=60
        old_hit=ref.actual_edge_error_s.to_numpy()<=60
        pairs.append(dict(home=h,policy=p,total=len(g),valid=len(ok),no_plan=sum(g.status=="no_base_plan"),
                          no_valley=sum(g.status=="no_valley_support"),candidates=int(ok.candidates.sum()),
                          alternatives=sum(ok.candidates>=2),changed=int((ok.donor.to_numpy()!=ref.donor.to_numpy()).sum()),
                          total_extra_wh=ok.cost_wh.sum(),saved_vs_five_wh=ok.saved_vs_five_wh.sum(),
                          valley_mae_s=np.mean(v) if len(v) else None,improved=int((v<prev_err).sum()),
                          worse=int((v>prev_err).sum()),gained=int((hit&~old_hit).sum()),lost=int((old_hit&~hit).sum()),
                          hit=int(hit.sum()),window_ok=int(ok.edge_error_to_request_s.le(60).sum())))
    pd.DataFrame(pairs).to_csv(root/"by_house.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    root=p.parse_args().output
    plan(root)
    evaluate(root)
