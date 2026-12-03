"""Render the launch-time finish/valley preferences on the same ECO H2 background."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from eco_joint_metered_scene import mask_manual
from eco_plan_time_energy import OUT as SCORES
from eco_same_request_replan import ROOT, PREV, OUT as SAVED, Piece, ProgrammeBank
from eco_same_request_replan import describe, digest, joined, masks, read_bank


OUT = ROOT / "eco_household_plan_preferences_20261203"
HOUSE = ROOT / "eco_joint_metered_scene_20261202"
SECOND = 10**9
START = 900


def background(db, archive, scene, launch, duration, bounds, ledger, *, ledger_path=None):
    """Extend the published one-hour array on the same clock and normal itinerary."""
    origin = launch.value - START*SECOND
    n = START+duration
    prefix = scene+"__"
    tails = {}
    for meter in (1,2,3,5,14):
        logged = bounds[scene,meter]
        node = db.get_node(f"/building2/elec/meter{meter}/table")
        i = logged["stop"]
        left, right = origin+3600*SECOND, origin+n*SECOND
        assert logged["train"][0]<=left<right<=logged["train"][1]
        # Fixed exact row interval, validated using index alone before any power read.
        j = i+n-3600
        times = node.read(i,j,field="index")
        np.testing.assert_array_equal(times,np.arange(left,right,SECOND,dtype="int64"),
                                      err_msg=f"{scene} meter {meter}: non-continuous second grid")
        column = list(node._v_attrs.values_block_0_kind).index(("power","active"))
        ledger.append(dict(scene=scene,meter=meter,rows=[i,j],train=logged["train"],
                           start_ns=left,stop_ns=right,physical_column=column))
        (ledger_path or OUT/"training_background_access.json").write_text(json.dumps(ledger,indent=2))
        tails[meter] = node.read(i,j,field="values_block_0")[:,column].astype(float)
        assert np.isfinite(tails[meter]).all() and (tails[meter]>=0).all(), f"{scene} meter {meter}: invalid observed power"
    mains = np.r_[archive[prefix+"mains"],tails[1]+tails[2]+tails[3]]
    dw = np.r_[archive[prefix+"dw"],tails[5]]
    tv = np.r_[archive[prefix+"tv"],tails[14]]
    # Ten leading values only affect tests for starts before departure (which is at 1800 s).
    tv_base,_ = mask_manual(np.r_[np.repeat(tv[0],10),tv],1800)
    np.testing.assert_array_equal(tv_base[:3600],archive[prefix+"tv_base"])
    bg = mains-dw-tv+tv_base
    np.testing.assert_allclose(bg[:3600],archive[prefix+"base_no_dw"],rtol=0,atol=1e-8)
    assert bg.min()>=0, f"{scene}: effective background minimum {bg.min():.3f} W"
    return bg,mains


def figure(data, choices):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,2,figsize=(12,6.6),layout="constrained",
                          gridspec_kw={"width_ratios":[1.9,1]})
    colors={"finish":"#216781","valleys":"#bd6631","both":"#477b4c"}
    titles={"finish":"保护结束时刻","valleys":"保护前导低谷","both":"两项同时保护"}
    for (ax,bx),scene in zip(axes,("e4","e8")):
        x=(np.arange(len(data[scene+"_background"]))-START)/60
        ax.plot(x,data[scene+"_background"],color="#a5a9a9",lw=.6,label="同一背景")
        previously={}
        for p in titles:
            w=data[scene+"_"+p]
            key=w.tobytes()
            if key in previously:
                line=previously[key]
                line.set_label(line.get_label()+" / "+titles[p])
                continue
            line,=ax.plot(x,w,lw=1,alpha=.8,color=colors[p],label=titles[p])
            previously[key]=line
        ax.axvline(0,color="#455052",lw=.8,ls=":")
        ax.set(title=scene+" · 模拟家庭总功率",xlabel="距洗碗机启动（分钟）",ylabel="总表功率（W）")
        ax.legend(fontsize=8)
        a=data[scene+"_finish"]; b=data[scene+"_valleys"]
        bx.plot(x,b-a,color="#70567b",lw=.8)
        bx.axhline(0,color="#888",lw=.6)
        bx.set(title="保护前导低谷 − 保护结束时刻",xlabel="距启动（分钟）",ylabel="同秒总表差（W）")
    fig.savefig(OUT/"household_curves.png",dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    f=pd.read_csv(SCORES/"plans.csv")
    inventory=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    dispatch=pd.read_csv(PREV/"dispatch.csv")
    receipts={p["id"]:p for p in json.loads((PREV/"donor_plans.json").read_text())}
    bounds={(r["key"],r["meter"]):r for r in json.loads((HOUSE/"access.json").read_text())}
    scenes=pd.read_csv(HOUSE/"scenes.csv").set_index("scene_id")
    ledger=[]; options=[]; rows=[]; saved={}
    with np.load(HOUSE/"scenes.npz") as archive, np.load(SAVED/"measured_replays.npz") as prior, tables.open_file("datasets/eco.h5") as db:
        for scene in ("e4","e8"):
            g=f[f.scene==scene].copy()
            assert len(g)==g.sha256.nunique()==43
            job=dispatch[dispatch.id==g.request_id.iloc[0]].iloc[0]
            launch=pd.Timestamp(job.local_time)
            scene_start=pd.Timestamp(scenes.at[scene,"earlier_exit"])
            assert job.trigger and job.schedule=="base" and launch==scene_start+pd.Timedelta(seconds=START)
            assert pd.Timestamp(scenes.at[scene,"exit"])==scene_start+pd.Timedelta(seconds=1800)
            receipt=receipts[job.id]
            bank=ProgrammeBank(read_bank(job,receipt,inventory),1)
            ref=prior[scene+"_original"]; booked=prior[scene+"_alternative"]
            refmask=masks(ref,1)[0][:3505]
            recipes={}
            for i,r in g.iterrows():
                parts=tuple(Piece(*p) for p in json.loads(r.recipe))
                w=joined(bank.waves,parts)
                assert digest(w)==r.sha256 and len(w)==r.seconds
                assert abs(w.sum()/3600-r.energy_wh)<1e-8
                g.at[i,"finish"]=abs(len(w)-len(booked))<=300
                g.at[i,"valleys"]=np.array_equal(masks(w,1)[0][:3505],refmask)
                recipes[r.sha256]=parts
            assert (g.valleys==g.original_first_valleys).all()
            g["both"]=g.finish & g.valleys
            options.append(g[["scene","sha256","seconds","energy_wh","finish","valleys","both"]])
            # Select before accessing household outcomes; energy of the old template is not a key.
            selected={p:g[g[p]==True].sort_values(["energy_wh","sha256"]).iloc[0] for p in ("finish","valleys","both")}
            bg,mains=background(db,archive,scene,launch,int(g.seconds.max()),bounds,ledger)
            saved[scene+"_background"]=bg
            saved[scene+"_measured_mains"]=mains
            saved[scene+"_start_utc_ns"]=np.int64(scene_start.value)
            for pref,r in selected.items():
                old=tuple(Piece(*p) for p in receipt["original"])
                d,_,w=describe(scene,pref,bank,recipes[r.sha256],old,(job.range_low_w,job.range_high_w))
                assert d["passed_rises"]==2 and d["deep_source_mismatch"]==d["raised_source_mismatch"]==0
                assert bank.shape(w)==receipt["preflight"]["request"] and r.verdict=="all_in_range"
                total=bg.copy()
                total[START:START+len(w)]+=w
                np.testing.assert_allclose((total-bg).sum()/3600,w.sum()/3600,rtol=0,atol=1e-8)
                saved[scene+"_"+pref]=total
                peak=int(np.argmax(total))
                subset=g[g[pref]==True]
                rows.append(dict(scene=scene,request=job.id,launch=str(launch),preference=pref,eligible=len(subset),
                    min_device_wh=subset.energy_wh.min(),max_device_wh=subset.energy_wh.max(),
                    scheduled_finish=str(launch+pd.Timedelta(seconds=len(booked))),
                    finish=str(launch+pd.Timedelta(seconds=len(w))),finish_offset_s=len(w)-len(booked),
                    prefix_mismatch_s=int(np.count_nonzero(masks(w,1)[0][:3505]!=refmask)),
                    seconds=len(w),energy_wh=d["energy_wh"],difference_from_old_wh=d["energy_wh"]-ref.sum()/3600,
                    deep_s=d["deep_s"],deep_runs=d["deep_runs"],platforms=d["platforms"],rises=d["rise_w"],
                    ending=d["ending"],final_mean_w=d["last60_mean_w"],recipe=r.recipe,sha256=r.sha256,
                    horizon_s=len(bg),bg_wh=bg.sum()/3600,total_wh=total.sum()/3600,peak_w=total[peak],
                    peak_at=str(scene_start+pd.Timedelta(seconds=peak)),first_hour_wh=total[:3600].sum()/3600))
    df=pd.DataFrame(rows)
    for scene,group in df.groupby("scene"):
        booked=saved[scene+"_finish"]
        refrow=group[group.preference=="finish"].iloc[0]
        for i,r in group.iterrows():
            diff=saved[scene+"_"+r.preference]-booked
            df.loc[i,["delta_total_wh","delta_peak_w","max_abs_delta_w","changed_seconds"]]=[
                diff.sum()/3600,r.peak_w-refrow.peak_w,np.max(np.abs(diff)),np.count_nonzero(diff)]
    pd.concat(options).to_csv(OUT/"membership.csv",index=False)
    df.to_csv(OUT/"preferences.csv",index=False)
    np.savez_compressed(OUT/"meter_curves.npz",**saved)
    figure(saved,df)
    print(df.drop(columns=["recipe","sha256","request","scheduled_finish"]).T.to_string())


if __name__=="__main__":
    main()
