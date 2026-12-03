"""Time/energy trade-offs among already accepted, launch-time ECO recipes."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eco_same_request_replan import OUT as SAVED, PREV, ROOT, Piece, ProgrammeBank
from eco_same_request_replan import describe, digest, joined, masks, piece_ids, read_bank, select_checked


OUT = ROOT / "eco_plan_time_energy_20261203"
MINUTES = (0, 1, 2, 3, 5)


def analyse(job, receipt, inventory, archived):
    scene = job.scene
    bank = ProgrammeBank(read_bank(job, receipt, inventory), 1)
    old_parts = tuple(Piece(*p) for p in receipt["original"])
    ref = joined(bank.waves, old_parts)
    np.testing.assert_array_equal(ref, archived[scene+"_original"])
    baseline = archived[scene+"_alternative"]
    request = dict(bucket=job.bucket, platforms=job.platforms, ending=job.ending)
    assert receipt["preflight"]["request"] == request
    limits = (job.range_low_w, job.range_high_w)
    recipes = pd.read_csv(SAVED / (scene+"_passing_recipes.csv"))
    assert len(recipes) == recipes.sha256.nunique() == 43
    rows, handoffs, waves = [], [], {}
    for r in recipes.itertuples():
        parts = tuple(Piece(*p) for p in json.loads(r.recipe))
        detail, seams, w = describe(scene, r.sha256[:10], bank, parts, old_parts, limits)
        assert detail["sha256"] == r.sha256 and len(w) == r.seconds
        assert abs(detail["energy_wh"]-r.energy_wh)<1e-8 and bank.shape(w)==request
        assert detail["deep_source_mismatch"]==detail["raised_source_mismatch"]==0
        record = dict(request=request, shape=request, pieces=piece_ids(parts),
                      seam_offsets=[0]*(len(parts)-1), status="ok")
        result, verdict = select_checked(bank, w, record, limits)
        assert verdict["status"] == "ok" and not verdict["unmet_s"] and detail["passed_rises"]==2
        np.testing.assert_array_equal(w,result)
        diff_t = len(w)-len(ref)
        diff_e = (w.sum()-ref.sum())/3600
        detail.update(request_id=job.id, launch=job.local_time, verdict=verdict["precheck"],
                      signed_s=diff_t, abs_s=abs(diff_t), signed_wh=diff_e, abs_wh=abs(diff_e),
                      extra_abs_s=abs(diff_t)-abs(len(baseline)-len(ref)),
                      change_from_baseline_s=abs(len(w)-len(baseline)),
                      original_first_valleys=np.array_equal(masks(w[:3505],1)[0],masks(ref[:3505],1)[0]))
        rows.append(detail)
        handoffs.extend(seams)
        waves[r.sha256]=w
    f=pd.DataFrame(rows)
    assert f.extra_abs_s.min()==0
    by_error=["abs_wh","abs_s","sha256"]
    ordered=f.sort_values(["abs_s","abs_wh","sha256"])
    front=ordered[ordered.abs_wh.lt(ordered.abs_wh.cummin().shift(fill_value=np.inf))].copy()
    assert front.iloc[0].sha256==digest(baseline)
    choices=[]
    for mode,metric in [("extra_absolute_error","extra_abs_s"),("actual_duration_change","change_from_baseline_s")]:
        for minutes in MINUTES:
            subset=f[f[metric]<=60*minutes]
            s=subset.sort_values(by_error).iloc[0].to_dict()
            s.update(mode=mode,budget_minutes=minutes,n_options=len(subset))
            choices.append(s)
    return f,front,pd.DataFrame(choices),pd.DataFrame(handoffs),waves,ref


def figure(all_rows, front, choices, waves, ref):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(4,1,figsize=(10,10),layout="constrained",
                         gridspec_kw={"height_ratios":[2,1,1,1]})
    ax=axes[0]
    ax.scatter(all_rows.extra_abs_s/60,all_rows.abs_wh,s=24,color="#87989d",label="启动时的 43 套计划")
    ax.step(front.extra_abs_s/60,front.abs_wh,where="post",color="#1a706f",label="该时长预算内最小电量差")
    ax.scatter(front.extra_abs_s/60,front.abs_wh,s=26,color="#1a706f")
    ax.set(xlabel="相对时长最近方案，多允许的绝对时长偏差（分钟）",ylabel="距模板电量的绝对差（Wh）")
    ax.legend(fontsize=9)
    scenarios=[("只选时长最近",front.iloc[0]),
               ("额外时长偏差预算 1–5 分钟",choices.query("mode=='extra_absolute_error' and budget_minutes==1").iloc[0]),
               ("43 套中电量最近",front.iloc[-1])]
    for ax,(label,r) in zip(axes[1:],scenarios):
        w=waves[r.sha256]
        ax.plot(np.arange(len(ref))/60,ref,color="#8b6753",alpha=.65,lw=1,label="原模板参照")
        ax.plot(np.arange(len(w))/60,w,color="#216578",lw=1.2,label="候选计划")
        for a,b in json.loads(r.deep_runs):
            ax.axvspan(a/60,b/60,color="#74ae80",alpha=.30,lw=0)
        ax.set(title=f"{label} · {r.seconds} 秒 · {r.energy_wh:.1f} Wh",ylabel="功率（W）",
               xlim=(0,max(all_rows.seconds.max(),len(ref))/60))
    axes[1].legend(fontsize=8,ncol=2,loc="upper left")
    axes[-1].set_xlabel("启动后时间（分钟） · 绿带为候选计划的深谷")
    fig.savefig(OUT/"time_energy_curves.png",dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    dispatch=pd.read_csv(PREV/"dispatch.csv")
    jobs=dispatch[dispatch.scene.isin(["e4","e8"]) & dispatch.trigger & (dispatch.unmet_s==3505)]
    receipts={r["id"]:r for r in json.loads((PREV/"donor_plans.json").read_text())}
    inventory=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    batch=[]
    with np.load(SAVED/"measured_replays.npz") as archive:
        for job in jobs.itertuples():
            batch.append(analyse(job,receipts[job.id],inventory,archive))
    assert len(batch)==2
    left,right=batch
    pd.testing.assert_frame_equal(left[0].drop(columns=["scene","launch","request_id"]),
                                  right[0].drop(columns=["scene","launch","request_id"]))
    for i,name in enumerate(["plans","frontier","budgets","handoffs"]):
        pd.concat([r[i] for r in batch]).to_csv(OUT/(name+".csv"),index=False)
    np.savez_compressed(OUT/"frontier_waves.npz",reference=left[5],
                        **{k:left[4][k] for k in left[1].sha256})
    figure(*left[:3],left[4],left[5])
    print(left[1][["seconds","extra_abs_s","energy_wh","signed_wh","deep_s","deep_runs","rise_w","last60_mean_w","original_first_valleys"]].to_string(index=False))
    print(left[2][["mode","budget_minutes","n_options","seconds","signed_s","signed_wh"]].to_string(index=False))


if __name__=="__main__":
    main()
