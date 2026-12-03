"""Select from five launch-time programmes, then score on archived metered backgrounds."""
import argparse
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from eco_joint_metered_scene import mask_manual
from eco_same_request_replan import ROOT, PREV, Piece, digest, joined, masks, read_bank


HOUSE = ROOT / "eco_joint_metered_scene_20261202"
PRIOR = ROOT / "eco_household_plan_preferences_20261203"
OUT = ROOT / "eco_five_plan_peak_compare_20261203"
SCORES = ROOT / "eco_plan_time_energy_20261203"
N, START, SECOND = 7578, 900, 10**9


def before(table, ns, hi):
    lo = 0
    while lo < hi:
        mid = (lo+hi)//2
        if table.read(mid,mid+1,field="index")[0] < ns:
            lo = mid+1
        else:
            hi = mid
    return lo


def prior_background(db, day, launch, limits, reads, scene, *, horizon=N, ledger_path=None):
    a = day.value - (START+10)*SECOND
    b = a + (horizon+10)*SECOND
    assert b <= launch.value
    channels = {}
    for meter in (1,2,3,5,14):
        scope = limits[scene,meter]
        if not scope["train"][0] <= a < b <= scope["train"][1]:
            return None, f"outside training meter {meter}"
        table = db.get_node(f"/building2/elec/meter{meter}/table")
        # The archived first row is ten seconds before this launch's scene begins.
        end_row = scope["first"]
        lo,hi = before(table,a,end_row),before(table,b,end_row)
        if hi-lo != horizon+10:
            return None, f"incomplete seconds meter {meter}"
        ts = table.read(lo,hi,field="index")
        if not np.array_equal(ts,np.arange(a,b,SECOND)):
            return None, f"irregular seconds meter {meter}"
        col = list(table._v_attrs.values_block_0_kind).index(("power","active"))
        reads.append(dict(scene=scene,day=str(day),meter=meter,start_ns=a,end_ns=b,lo=lo,stop=hi,
                          train=scope["train"],column=col))
        (ledger_path or OUT/"historical_reads.json").write_text(json.dumps(reads))
        y = table.read(lo,hi,field="values_block_0")[:,col].astype(float)
        if not np.isfinite(y).all() or y.min()<0:
            return None,f"invalid power meter {meter}"
        channels[meter]=y
    tv,_ = mask_manual(channels[14],1800)
    bg=(channels[1]+channels[2]+channels[3]-channels[5]-channels[14])[10:]+tv
    if bg.min()<0:
        return None,"negative net background"
    return bg,"ok"


def preselect():
    f=pd.read_csv(SCORES/"plans.csv")
    members=pd.read_csv(PRIOR/"membership.csv")
    ledger=json.loads((HOUSE/"access.json").read_text())
    limits={(r["key"],r["meter"]):r for r in ledger}
    inventory=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    dispatch=pd.read_csv(PREV/"dispatch.csv").set_index("id")
    receipts={r["id"]:r for r in json.loads((PREV/"donor_plans.json").read_text())}
    decisions,days,reads,per_day=[],[],[],[]
    devices={}
    with tables.open_file("datasets/eco.h5") as db,np.load(HOUSE/"scenes.npz") as scenes:
        for scene in ("e4","e8"):
            g=f[(f.scene==scene)&f.sha256.isin(members.query("scene==@scene and both").sha256)].sort_values("energy_wh")
            assert len(g)==g.sha256.nunique()==5
            job=dispatch.loc[g.request_id.iloc[0]]
            launch=pd.Timestamp(job.local_time).tz_convert("Europe/Zurich")
            bank=read_bank(job,receipts[g.request_id.iloc[0]],inventory)
            prefix=scenes[scene+"__mains"][:START]-scenes[scene+"__dw"][:START]
            assert len(prefix)==START
            hist=[]
            for lag in range(1,8):
                day=launch-pd.DateOffset(days=lag)
                bg,reason=prior_background(db,day,launch,limits,reads,scene)
                days.append(dict(scene=scene,lag_days=lag,day=str(day),status=reason))
                if bg is not None:
                    hist.append((lag,bg[START:]))
            for i,r in enumerate(g.itertuples(),1):
                key=f"P{i}"
                w=joined(bank,[Piece(*p) for p in json.loads(r.recipe)])
                assert digest(w)==r.sha256 and abs(w.sum()/3600-r.energy_wh)<1e-8
                if key in devices:
                    np.testing.assert_array_equal(w,devices[key])
                devices[key]=w
                extended=np.pad(w,(0,N-START-len(w)))
                constant=max(prefix.max(),np.median(prefix)+w.max())
                peaks=[]
                for lag,bg in hist:
                    peak=max(prefix.max(),(bg+extended).max())
                    per_day.append(dict(scene=scene,plan=key,lag_days=lag,predicted_peak_w=peak))
                    peaks.append(peak)
                decisions.append(dict(scene=scene,launch=str(launch),plan=key,sha256=r.sha256,
                    seconds=len(w),deep_s=masks(w,1)[0].sum(),device_wh=r.energy_wh,device_peak_w=w.max(),
                    prefix_median_w=np.median(prefix),prefix_peak_w=prefix.max(),days=len(peaks),
                    constant_w=constant,history_w=np.mean(peaks) if peaks else constant))
    dec=pd.DataFrame(decisions)
    for col in ("device_wh","constant_w","history_w"):
        sort=list(dict.fromkeys([col,"device_wh","sha256"]))
        order=dec.sort_values(sort).groupby("scene").cumcount()+1
        dec[col+"_rank"]=order
    dec.to_csv(OUT/"launch_choices.csv",index=False)
    pd.DataFrame(days).to_csv(OUT/"history_days.csv",index=False)
    pd.DataFrame(per_day).to_csv(OUT/"historical_peak_scenarios.csv",index=False)
    np.savez_compressed(OUT/"device_waves.npz",**devices)
    print(dec[["scene","plan","days","device_wh","constant_w","history_w","history_w_rank"]].to_string(index=False))


def score():
    receipt=OUT/"launch_choices.csv"
    dec=pd.read_csv(receipt)
    rows=[]; traces={}
    with np.load(PRIOR/"meter_curves.npz") as archive,np.load(OUT/"device_waves.npz") as devices:
        for r in dec.itertuples():
            bg=archive[r.scene+"_background"]
            start_ns=int(archive[r.scene+"_start_utc_ns"])
            assert start_ns+START*SECOND==pd.Timestamp(r.launch).value and len(bg)==N
            w=devices[r.plan]
            assert digest(w)==r.sha256
            total=bg.copy()
            total[START:START+len(w)]+=w
            if r.plan=="P1":
                np.testing.assert_array_equal(total,archive[r.scene+"_both"])
            p=int(total.argmax())
            peak=total[p]
            assert abs((total-bg).sum()/3600-r.device_wh)<1e-8
            rows.append(dict(scene=r.scene,plan=r.plan,device_wh=r.device_wh,peak_w=peak,
                peak_device_w=(total-bg)[p],peak_background_w=bg[p],offset_s=p-START,
                peak_local=str(pd.Timestamp(start_ns+p*SECOND,tz="UTC").tz_convert("Europe/Zurich")),
                total_wh=total.sum()/3600))
            traces[r.scene+"_"+r.plan]=total
    actual=pd.DataFrame(rows)
    for scene,g in actual.groupby("scene"):
        y=np.stack([traces[scene+"_"+p] for p in g.plan])
        divergent=np.ptp(y,axis=0)>1e-8
        first=int(np.flatnonzero(divergent)[0])-START
        actual.loc[g.index,"first_divergence_s"]=first
        actual.loc[g.index,"peak_on_differing_seconds_w"]=y[:,divergent].max(axis=1)
    actual["peak_gap_w"]=actual.peak_w-actual.groupby("scene").peak_w.transform("min")
    actual["oracle_hit"]=actual.peak_gap_w<=1e-8
    outcomes=dec.merge(actual, on=["scene","plan"],validate="one_to_one",suffixes=("","_checked"))
    outcomes.to_csv(OUT/"outcomes.csv",index=False)
    (OUT/"choice_identity.txt").write_text(hashlib.sha256(receipt.read_bytes()).hexdigest()+"\n")
    np.savez_compressed(OUT/"household_waves.npz",**traces)
    plot(outcomes,traces)
    print(outcomes[["scene","plan","peak_w","peak_gap_w","peak_device_w","peak_background_w","peak_local","oracle_hit"]].to_string(index=False))


def plot(df,traces):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,2,figsize=(12,6.3),layout="constrained",gridspec_kw={"width_ratios":[2,1]})
    x=(np.arange(N)-START)/60
    colors=["#244f68","#db7b43","#5e9175","#966988","#8f843f"]
    for (ax,bx),(scene,g) in zip(axes,df.groupby("scene")):
        for c,r in zip(colors,g.itertuples()):
            w=traces[scene+"_"+r.plan]
            ax.plot(x,w,color=c,lw=1,alpha=.83,label=r.plan)
            ax.scatter([r.offset_s/60],[r.peak_w],s=16,color=c)
            bx.scatter(r.device_wh,r.peak_w,s=42,color=c)
            shift={"P2":(-6,9),"P3":(0,-17),"P4":(8,9)}.get(r.plan,(0,9))
            bx.annotate(r.plan,(r.device_wh,r.peak_w),xytext=shift,textcoords="offset points",ha="center",fontsize=8)
        ax.axvline(g.first_divergence_s.iloc[0]/60,color="#54646d",ls=":",lw=1)
        ax.annotate("开始分叉",(g.first_divergence_s.iloc[0]/60,0.47),xycoords=("data","axes fraction"),
                    xytext=(4,0),textcoords="offset points",fontsize=8,color="#43535c")
        top=g.iloc[0]
        ax.annotate("共同峰时",(top.offset_s/60,top.peak_w),xytext=(-34,-18),textcoords="offset points",fontsize=8)
        ax.set(title=scene+" · 五套计划的模拟家庭总表",xlabel="距启动（分钟）",ylabel="总表功率（W）")
        ax.legend(ncol=5,fontsize=8,loc="lower left")
        bx.margins(x=.13,y=.25)
        bx.set(title=scene+" · 设备电量与总表峰值",xlabel="设备周期电量（Wh）",ylabel="总表最大功率（W）")
    fig.savefig(OUT/"five_peak_curves.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["preselect","score"])
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (preselect if args.stage=="preselect" else score)()
