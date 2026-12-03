"""Repeat the frozen window-first menu in disjoint REFIT training dates."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

import kitchen_joint_scene_dec03 as kitchen
from dw_platform_windows_dec03 import HOUSE, SOURCE, digest, direction
from household_meter_peak_bounds_dec03 import gain_bounds
from kitchen_dishwasher_dec03 import day_groups, ranges, stats
from schedule_library_dec03 import select, stretch

OUT = Path("runs/dsr1/dw_window_replication_dec03")
REG = Path("docs/dataset_simulation/dw_window_replication_dec03.md")
DAY = 17280
STEP = 5 * 10**9


def freeze():
    OUT.mkdir(exist_ok=False)
    cal = json.loads((kitchen.OUT / "calendar.json").read_text())
    used = {}
    for period in ("early", "late"):
        f = pd.read_csv(SOURCE / f"dw_{period}_days.csv").query("reason=='ok'")
        used[period] = set(zip(f.home, f.day))
    assert len(used["late"]) == 197
    dw = json.loads(kitchen.WINDOWS.read_text())
    parts = [json.loads(p.read_text(encoding="utf8"))["channels"]
             for p in kitchen.CFG.glob("p0_time_partitions*json")]
    prior = []
    new = []
    for r in cal:
        key = r["home"], r["day"]
        ch = dw[r["home"]]["channel"]
        r["channels"] = r["channels"] + [ch]
        for p in parts:
            if "REFIT|" + ch in p:
                lo, hi = p["REFIT|" + ch]["train"]
                r["low"], r["high"] = max(lo, r["low"]), min(hi, r["high"])
        if not r["ordinary"] or not r["low"] <= r["start_ns"]-60*10**9 < r["start_ns"]+(86400+60)*10**9 <= r["high"]:
            continue
        if r["period"] == "early" and key in used["early"]:
            prior.append(r)
        if r["period"] == "late" and key not in used["late"]:
            new.append(r)
    hist = [r for h in HOUSE for s in ("weekday", "weekend")
            for r in [d for d in prior if d["home"] == h and d["stratum"] == s][-7:]]
    assert all(r["day"] < n["day"] for r in hist for n in new if r["home"] == n["home"])
    design = SOURCE / "dishwasher_lock.json"
    for p, sha in json.loads(design.read_text()).items():
        assert digest(Path(p)) == sha, p
    (OUT / "dates.json").write_text(json.dumps(dict(history=hist, fresh=new)))
    (OUT / "protocol_lock.json").write_text(json.dumps({str(p): digest(p) for p in (
        REG, Path(__file__), design, OUT/"dates.json", Path(__file__).with_name("dw_window_pool_dec03.py"),
        SOURCE/"dw_late_days.csv", SOURCE/"dw_early_days.csv", kitchen.OUT/"calendar.json")}, indent=2))
    return hist, new


def grid(db, r, ch, log):
    """Only integrate bracketed five-second cells inside a contiguous training block."""
    t = db.get_node("/" + ch + "/table")
    t0 = r["start_ns"]
    first = kitchen.lower_bound(t, t0 - 60*10**9)
    last = kitchen.lower_bound(t, t0 + (86400+60)*10**9)
    ts = t.read(first, last, field="index")
    out = np.full(DAY, np.nan, dtype=np.float32)
    if len(ts) < 2:
        return out
    assert r["low"] <= ts.min() and ts.max() <= r["high"]
    log.write(json.dumps(dict(home=r["home"], day=r["day"], channel=ch, rows=[int(first), int(last)],
                              train=[r["low"],r["high"]], first_ns=int(ts.min()),last_ns=int(ts.max())))+"\n")
    log.flush()
    col = list(t._v_attrs.values_block_0_kind).index(("power", "active"))
    w = t.read(first, last, field="values_block_0")[:, col]
    d = np.diff(ts)
    breaks = np.r_[0,np.flatnonzero((d <= 0) | (d > 60*10**9))+1,len(ts)]
    for p,q in zip(breaks,breaks[1:]):
        sec = (ts[p:q]-t0)/1e9
        a = max(0, int(np.ceil(sec[0]/5)))
        b = min(DAY, int(np.floor(sec[-1]/5)))
        if b <= a or not np.all(np.isfinite(w[p:q]) & (w[p:q]>=0)):
            continue
        edge = np.arange(a,b+1)*5
        knots = np.union1d(edge,sec)
        y = np.interp(knots,sec,w[p:q])
        integral = np.r_[0,np.cumsum(np.diff(knots)*(y[1:]+y[:-1])/2)]
        out[a:b] = np.diff(integral[np.searchsorted(knots,edge)])/5
        # Mark both sides of a timestamp discontinuity as separate activity blocks,
        # including when repeated timestamps occur exactly on grid edges.
        if p and a < DAY:
            out[a] = np.nan
    return out


def background(chans):
    total = chans[0].astype(float)
    cooking = np.sum(chans[1:4],axis=0,dtype=float)
    residual = total - cooking - chans[4]
    bad = np.convolve((residual < -1e-6).astype(int),np.ones(7,int),"same")>0
    missing = np.convolve((~np.isfinite(residual)).astype(int),np.ones(7,int),"same")>0
    lo = np.where(bad,0,np.maximum(residual,0)) + cooking
    hi = np.where(bad,total,np.maximum(residual,0)) + cooking
    lo[missing] = hi[missing] = np.nan
    return lo,hi


def plans(bank, sig, home, day, n, platforms, ending):
    ids = [k for k in bank if k.startswith(home+"_") and k.split("_")[1] < day and
           (sig[k]["platforms"],sig[k]["ending"]) == (platforms,ending)]
    menu = []
    for k in sorted(ids,key=lambda k:(abs(np.log(len(bank[k])/n)),k))[:25]:
        y = stretch(bank[k],n)
        s = stats(y)
        if (s["platforms"],s["ending"]) == (platforms,ending):
            menu.append((k,y,s))
    if not menu:
        return None
    ref = np.asarray(menu[0][2]["edges"])
    full = [i for i,(_,_,s) in enumerate(menu) if np.abs(np.asarray(s["edges"])-ref).max(initial=0)*5 <= 60]
    five = [i for i in select([s["edges"] for _,_,s in menu])["spread5"] if i in full]
    return len(five),len(full),menu[0],menu[min(five,key=lambda i:menu[i][2]["wh"])],menu[min(full,key=lambda i:menu[i][2]["wh"])]


def run():
    hist, fresh = freeze()
    earlier = pd.read_csv(SOURCE/"dishwasher_groups.csv").query("period=='early' and reason=='ok'")
    with np.load(SOURCE/"dishwasher_measured.npz") as obs:
        bank = {k:obs[k] for k in earlier.activity}
    assert len(bank)==299
    sig = {k:stats(y) for k,y in bank.items()}
    prior, actual, choices, counts, waves = {}, {}, [], [], {}
    with tables.open_file("datasets/refit.h5") as db, (OUT/"training_reads.jsonl").open("x") as log:
        for r in hist:
            prior[r["home"],r["stratum"],r["day"]] = background([grid(db,r,ch,log) for ch in r["channels"]])
        for r in fresh:
            h,day = r["home"],r["day"]
            dw = grid(db,r,r["channels"][-1],log)
            counts.append(dict(home=h,day=day,valid_cells=int(np.isfinite(dw).sum()),edge=0,short=0,ok=0))
            for left,right in ranges(np.isfinite(dw)):
                for x,z,reason in day_groups(dw[left:right]):
                    counts[-1][{"day_edge":"edge","short":"short","ok":"ok"}[reason]] += 1
                    if reason != "ok":
                        continue
                    a,b = int(x+left),int(z+left)
                    uid = f"{h}_{day}_{a:05d}"
                    actual[uid] = dw[a-3:b+3].copy()
                    s = stats(dw[a:b].astype(float))
                    rec = dict(home=h,day=day,activity=uid,start=a,stop=b,platforms=s["platforms"],ending=s["ending"])
                    choices.append(rec)
                    offer = plans(bank,sig,h,day,b-a,s["platforms"],s["ending"])
                    if offer is None:
                        rec["status"]="no_plan"
                        continue
                    five,full,base,old,new=offer
                    rec.update(status="ok",five=five,full=full,base=base[0],old=old[0],new=new[0])
                    for label,opt in (("base",base),("old",old),("new",new)):
                        waves[uid+"_"+label]=opt[1]
                    votes=[]
                    for (hh,ss,date),(lo,hi) in prior.items():
                        if (hh,ss)!=(h,r["stratum"]) or not np.isfinite(hi[a:b]).all():
                            continue
                        assert date < day
                        votes.append(direction(*gain_bounds(old[1],new[1],lo[a:b],hi[a:b])))
                    rec.update(history_n=len(votes),history_up=votes.count("higher"),
                               risk=("insufficient" if len(votes)<3 else "flag" if votes.count("higher")*2>len(votes) else "clear"))
        pd.DataFrame(counts).to_csv(OUT/"coverage.csv",index=False)
        pd.DataFrame(choices).to_csv(OUT/"choices.csv",index=False)
        np.savez_compressed(OUT/"plans.npz",**waves)
        np.savez_compressed(OUT/"measured.npz",**actual)
        pins = {str(OUT/p):digest(OUT/p) for p in ("choices.csv","plans.npz","measured.npz","protocol_lock.json")}
        (OUT/"choices_lock.json").write_text(json.dumps(pins,indent=2))
        # The first target-day household reading is below the frozen choices.
        for r in fresh:
            events = [c for c in choices if (c["home"],c["day"],c["status"])==(r["home"],r["day"],"ok")]
            if not events:
                continue
            kitchen_day = [grid(db,r,ch,log) for ch in r["channels"][:-1]]
            for c in events:
                uid,a,b = c["activity"],c["start"],c["stop"]
                target = actual[uid]
                lo,hi = background([y[a-3:b+3] for y in kitchen_day]+[target])
                lo,hi = lo[3:-3],hi[3:-3]
                valid=np.isfinite(hi).all()
                truth = stats(target[3:-3].astype(float))
                for label in ("base","old","new"):
                    s = stats(waves[uid+"_"+label])
                    c[label+"_wh"]=s["wh"]
                    c[label+"_valley"]=s["valley_s"]
                    assert (s["platforms"],s["ending"])==(truth["platforms"],truth["ending"])
                    c[label+"_err_s"]=int(np.max(np.abs(np.asarray(s["edges"])-truth["edges"]))*5) if s["edges"] else None
                    c[label+"_ref_s"]=int(np.abs(np.asarray(s["edges"])-stats(waves[uid+"_base"])["edges"]).max(initial=0)*5)
                c.update(actual_wh=truth["wh"],actual_valley=truth["valley_s"],extra_wh=c["old_wh"]-c["new_wh"])
                assert c["extra_wh"]>=-1e-6 and c["new_ref_s"]<=60
                if valid:
                    low,high=gain_bounds(waves[uid+"_old"],waves[uid+"_new"],lo,hi)
                    c.update(gain_low_w=low,gain_high_w=high,outcome=direction(low,high))
                else:
                    c["outcome"]="missing"
    df=pd.DataFrame(choices)
    df.to_csv(OUT/"paired.csv",index=False)
    assert all(digest(Path(p))==v for p,v in pins.items())
    print(df.groupby(["home","status"]).size(),flush=True)
    plot(df,waves,actual)


def plot(df,waves,actual):
    examples=df[df.status=="ok"].sort_values(["extra_wh","activity"],ascending=[False,True]).groupby("home").head(1).sort_values("home")
    fig,axes=plt.subplots(len(examples),1,figsize=(10,2.9*len(examples)),layout="constrained",squeeze=False)
    for (ax,),r in zip(axes,examples.itertuples()):
        uid=r.activity
        for y,label in ((actual[uid][3:-3],"Measured"),(waves[uid+"_old"],"Menu of five"),(waves[uid+"_new"],"Window first")):
            ax.plot(np.arange(len(y))*5/60,y,label=label,lw=1)
        ax.set(title=f"REFIT house {HOUSE[r.home]} | {uid} | {r.extra_wh:.1f} Wh saved",ylabel="Power (W)",xlabel="Minutes since start")
        ax.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/"curves.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    run()
