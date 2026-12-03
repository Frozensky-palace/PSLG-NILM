"""Read-only diagnosis of frozen e40, e4 and e8 dispatch failures."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eco_joint_program import BASE, METER
from eco_joint_valley_planner import EPS, masks
from eco_six_seam_bottlenecks import low_windows

ROOT=Path("runs/dsr1")
PREV=ROOT/"eco_itinerary_plan_comparison_20261203"
OUT=ROOT/"eco_launch_edge_diagnosis_20261203"
FREEZE=pd.Timestamp("2012-08-01",tz="Europe/Zurich").value


def read_bank(row, receipt, inventory):
    ids=inventory.index[inventory.end_ns<=pd.Timestamp(row.time_utc).value]
    assert set(ids)==set(receipt["available_ids"]) and len(ids)==row.available
    waves={}
    for uid in ids:
        p=BASE/"activities"/(uid+".npz")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==inventory.at[uid,"sha256"]
        with np.load(p) as z:
            assert z["grid_start_ns"][0]==inventory.at[uid,"start_ns"]
            waves[uid]=z["grid_power_w"]
    return waves


def natural(waves, inventory):
    rows=[]
    for uid,w in waves.items():
        for ordinal,(a,b) in enumerate(METER.spans(w),1):
            if not a: continue
            rows.append(dict(uid=uid,ordinal=ordinal,a=a,b=b,width=b-a,start_ns=inventory.at[uid,"start_ns"]+a*10**9,
                             frozen=inventory.at[uid,"end_ns"]<=FREEZE,
                             previous_w=w[a-1],first_w=w[a],last_w=w[b-1],rise=w[a]-w[a-1],
                             before=np.median(w[a-11:a-1]) if a>=11 else np.nan,after=np.median(w[a+1:a+11])))
    return pd.DataFrame(rows).sort_values("start_ns")


def e40_analysis(row,y,receipt,waves,inventory):
    pos=2869
    a,b=next((a,b) for a,b in METER.spans(y) if a==pos)
    ordinal=METER.spans(y).index((a,b))+1
    obs=y[pos]-y[pos-1]; upper=row.range_high_w; delta=obs-upper
    before=np.median(y[a-11:a-1]); after=np.median(y[a+1:a+11])
    d=natural(waves,inventory)
    d["same_order"]=d.ordinal==ordinal
    d["width_close"]=abs(d.width-(b-a))<=.2*(b-a)
    d["background_close"]=abs(d.before-before)<=max(25,.05*abs(before))
    d["platform_close"]=abs(d.after-after)<=max(25,.05*abs(after))
    d["shape"]=d[["same_order","width_close","background_close","platform_close"]].all(axis=1)
    np.testing.assert_allclose([d[d.frozen].rise.min(),d[d.frozen].rise.max()],[row.range_low_w,upper],rtol=0,atol=EPS)
    summaries=[]; diffs=[]
    for name,g in [("all",d),("frozen",d[d.frozen]),("added_before_launch",d[~d.frozen]),
                   ("same_ordinal",d[d.same_order]),("matched_shape",d[d["shape"]])]:
        q=g.rise.quantile([.25,.50,.75])
        summaries.append(dict(group=name,edges=len(g),activities=g.uid.nunique(),minimum=g.rise.min(),
            p25=q[.25],median=q[.5],p75=q[.75],maximum=g.rise.max(),iqr=q[.75]-q[.25],over_gate=sum(g.rise>upper),
            at_or_above_request=sum(g.rise>=obs),gap_to_max_w=obs-g.rise.max()))
        if name in ("same_ordinal","matched_shape"):
            assert g.uid.is_unique
            for i in range(0,len(g)-1,2):
                x,z=g.iloc[i],g.iloc[i+1]
                diffs.append(dict(group=name,uid1=x.uid,uid2=z.uid,rise1=x.rise,rise2=z.rise,abs_delta=abs(z.rise-x.rise)))
    edges=receipt["original"]; boundaries=np.cumsum([j-i for _,i,j in edges])
    k=list(boundaries).index(pos)
    left,end=edges[k][0],edges[k][2];right,start=edges[k+1][:2]
    contexts=[]
    for label,uid,idx in (("left_continuation",left,end),("right_predecessor",right,start)):
        w=waves[uid]
        contexts.append(dict(context=label,uid=uid,position=idx,natural_platform_start=idx in {a for a,b in METER.spans(w)},
            pre_w=w[idx-1],first_w=w[idx],jump_w=w[idx]-w[idx-1],difference_to_splice_w=obs-(w[idx]-w[idx-1])))
    d.to_csv(OUT/"natural_edges.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"edge_summary.csv",index=False)
    pd.DataFrame(diffs).to_csv(OUT/"between_activity_pairs.csv",index=False)
    pd.DataFrame(contexts).to_csv(OUT/"source_neighbours.csv",index=False)
    plot_e40(y, pos, waves, d, contexts,upper)
    return pd.DataFrame(summaries),pd.DataFrame(diffs),dict(jump=obs,excess=delta,upper=upper)


def plot_e40(y,pos,waves,d,contexts,upper):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    colors=["#397796","#bf742b"]
    xx=np.arange(-5,7)
    for c,color in zip(contexts,colors):
        ax.plot(xx,waves[c["uid"]][c["position"]+xx],".-",lw=1.4,label=f'{c["uid"]} 自然延续',color=color)
    ax.plot(xx,y[pos+xx],"o--",mfc="none",color="#8e3651",lw=1.7,label="e40 原拼接")
    ax.set(title="两边各自在原活动中的走势",xlabel="相对第 2869 秒（秒）",ylabel="功率（W）");ax.legend(fontsize=8)
    for label,g,color in (("冻结库存",d[d.frozen],colors[0]),("启动前新增",d[~d.frozen],colors[1])):
        bx.scatter(pd.to_datetime(g.start_ns,unit="ns"),g.rise,s=19,label=label,color=color)
    bx.axhline(y[pos]-y[pos-1],label="e40 拼接",color="#8e3651",ls="--")
    bx.axhline(upper,label="冻结上限",color="#272727",lw=.9)
    bx.set(title="同电表、启动前的全部自然上升沿",ylabel="首秒减前一秒（W）",xlabel="原活动日期（UTC）");bx.tick_params(axis="x",rotation=25);bx.legend(fontsize=8)
    fig.savefig(OUT/"e40_edges.png",dpi=155);plt.close(fig)


def diagnose_donor(row,y,receipt,waves,inventory):
    seam=next(s for s in receipt["preflight"]["seams"] if s["pos_s"]==3505)
    spec=seam["donor_requirements"]
    pos=3505; lo=y[:pos]; width=spec["right_width_s"]; hi=y[pos:pos+width]
    assert METER.spans(y)[0]==(pos,pos+width)
    target=masks(lo,1); assert target[0,-1] and target[0,-51:].all()
    L=low_windows(waves,pos,True,target); H=natural(waves,inventory)
    assert len(H)==sum(len(METER.spans(w)) for w in waves.values()), "A platform starting at the activity edge needs separate accounting"
    lower,upper=row.range_low_w,row.range_high_w
    L["end_ok"]=(hi[0]-L["last"]).between(lower,upper)
    L["both_labels"]=L.deep & L.raised
    L["mismatch"]=L.deep_diff+L.raised_diff
    L["last_deep_run_preserved"]=False
    for uid,block in L.groupby("uid"):
        ends=block.a.to_numpy()+pos
        mask=masks(waves[uid],1)[0]
        prefix=np.r_[0,np.cumsum(mask,dtype=int)]
        L.loc[block.index,"last_deep_run_preserved"]=((prefix[ends]-prefix[ends-51])==51)
    H["width_ok"]=H.width==width
    H["start_ok"]=(H.first_w-lo[-1]).between(lower,upper)
    H["exit_err"]=abs(H.last_w-hi[-1])
    H["exit_ok"]=H.exit_err<=EPS
    H["width_err"]=H.width-width
    H["abs_width_err"]=abs(H.width_err)
    nearest_low=L[L.end_ok & L.deep_valid & L.raised_valid].sort_values(["mismatch","uid","a"]).iloc[0]
    nearest_high=H[H.start_ok].sort_values(["abs_width_err","exit_err","uid","a"]).iloc[0]
    matching_exit=H[H.exit_ok]
    nearest_exit=H[H.start_ok].sort_values(["exit_err","abs_width_err","uid","a"]).iloc[0]
    n=pos; w=waves[nearest_low.uid][nearest_low.a:nearest_low.a+n]
    np.testing.assert_array_equal((masks(w,1)!=target).sum(axis=1),[nearest_low.deep_diff,nearest_low.raised_diff])
    lo_min=max(0,hi[0]-upper); lo_max=min(METER.high,hi[0]-lower)
    assert lo_min>=10 and (L.end_ok&L.last_deep_run_preserved).sum()==0
    rec=dict(scene=row.scene,time_utc=row.time_utc,local_time=row.local_time,activities=len(waves),low_s=n,high_s=width,
             original_low_last_w=lo[-1],original_high_first_w=hi[0],original_high_last_w=hi[-1],
             jump_w=hi[0]-lo[-1],gate_w=upper,over_w=hi[0]-lo[-1]-upper,
             required_left_end_min=lo_min,required_left_end_max=lo_max,required_left_deep_below=10,
             right_min=max(1000,lo[-1]+lower),right_max=lo[-1]+upper,
             joint_right_first_max_exclusive=upper+10,low_windows=len(L),left_both_labels=int(L.both_labels.sum()),
             left_end_pass=int(L.end_ok.sum()),left_end_and_both=int((L.end_ok & L.both_labels).sum()),
             high_total=len(H),high_width=int(H.width_ok.sum()),high_start=int(H.start_ok.sum()),high_exit=int(H.exit_ok.sum()),
             high_width_start=int((H.width_ok & H.start_ok).sum()),high_start_exit=int((H.start_ok & H.exit_ok).sum()),
             high_width_exit=int((H.width_ok & H.exit_ok).sum()),high_all=int((H.width_ok & H.start_ok & H.exit_ok).sum()),
             near_left_uid=nearest_low.uid,near_left_start=nearest_low.a,near_left_deep_diff=nearest_low.deep_diff,
             near_left_raised_diff=nearest_low.raised_diff,near_left_last_w=w[-1],near_left_tail_changed=int((masks(w,1)[0,-51:]!=target[0,-51:]).sum()),
             near_high_uid=nearest_high.uid,near_high_start=nearest_high.a,near_high_width=nearest_high.width,
             near_high_first_w=nearest_high.first_w,near_high_last_w=nearest_high.last_w,near_high_exit_diff=nearest_high.exit_err,
             min_exit_error_if_start_pass=nearest_exit.exit_err,nearest_exit_width=nearest_exit.width,
             original_status=seam["status"],final_decision=receipt["preflight"]["status"])
    H.to_csv(OUT/(row.scene+"_high_candidates.csv"),index=False)
    if row.scene=="e4":
        fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
        for series,label,c in ((lo,"原低窗","#22556e"),(w,"末秒合格的最近低窗","#bf742b")):
            ax.plot(np.arange(-75,0),series[-75:],label=label,color=c,lw=1.4)
        ax.axhline(10,color="#777",ls=":",label="深谷 10 W")
        ax.axhline(lo_min,color="#8e3651",ls="--",label=f"接原高平台需 ≥{lo_min:.1f} W")
        ax.legend(fontsize=8);ax.set(xlabel="距第 3505 秒（秒）",ylabel="功率（W）",title="完整前导低窗的最后 75 秒")
        u=waves[nearest_high.uid][nearest_high.a:nearest_high.b]
        for series,label,c in ((hi,"原平台","#22556e"),(u,"起跳合格、宽度最近的平台","#bf742b")):
            bx.plot(series,label=f"{label} · {len(series)} 秒",color=c,lw=1.1)
            bx.scatter([0,len(series)-1],[series[0],series[-1]],color=c,s=18)
        bx.set(title="实测高平台首尾及原生宽度",xlabel="距各自平台起点（秒）",ylabel="功率（W）");bx.legend(fontsize=8)
        fig.savefig(OUT/"e4_e8_donors.png",dpi=155);plt.close(fig)
    return rec


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    df=pd.read_csv(PREV/"dispatch.csv")
    plans={p["id"]:p for p in json.loads((PREV/"donor_plans.json").read_text())}
    inventory=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    manifest=pd.read_csv(BASE/"activity_manifest.csv").set_index("activity_id")
    pd.testing.assert_frame_equal(manifest[["start_ns","end_ns"]].sort_index(),inventory[["start_ns","end_ns"]].sort_index())
    failed=df[df.trigger & df.scene.isin(["e40","e4","e8"]) & (df.selected=="seam_failed")]
    assert len(failed)==34 and failed[failed.scene=="e40"].seed.nunique()==32
    e40=None; donors=[]; ledger=[]
    with np.load(PREV/"measured_replays.npz") as saved:
        for row in failed.itertuples():
            p=plans[row.id]; w=saved[row.original_curve_sha]
            assert hashlib.sha256(w.astype("<f8").tobytes()).hexdigest()==row.original_curve_sha
            if row.scene=="e40" and e40 is not None:
                assert (row.original_curve_sha,row.time_utc,p["available_ids"],p["original"])==e40
            else:
                waves=read_bank(row,p,inventory)
                np.testing.assert_array_equal(w,np.concatenate([waves[u][a:b] for u,a,b in p["original"]]))
                if row.scene=="e40":
                    e40=(row.original_curve_sha,row.time_utc,p["available_ids"],p["original"])
                    summary,diffs,stats=e40_analysis(row,w,p,waves,inventory)
                else:
                    donors.append(diagnose_donor(row,w,p,waves,inventory))
            s=next(r for r in p["preflight"]["seams"] if r["pos_s"]==int(row.unmet_s))
            assert abs(s["new_excess_w"]-(s["old_w"]-row.range_high_w))<=EPS and row.selected=="seam_failed"
            ledger.append(dict(request_id=row.id,scene=row.scene,seed=row.seed,local_time=row.local_time,pos=s["pos_s"],
                start_triggered=row.trigger,original_curve_sha=row.original_curve_sha,bank_count=row.available,
                rise_w=s["old_w"],upper_w=row.range_high_w,excess_w=s["new_excess_w"],local_pairs=s["in_range_local_pairs"],
                complete_pairs=s["in_range_extendable_pairs"],status=row.selected))
    D=pd.DataFrame(donors)
    D.to_csv(OUT/"donor_requirements.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"per_dispatch.csv",index=False)
    print(summary.to_string(index=False))
    print(diffs.groupby("group").abs_delta.agg(["size","min","median","max"]))
    print(D.T.to_string())


if __name__=="__main__":main()
