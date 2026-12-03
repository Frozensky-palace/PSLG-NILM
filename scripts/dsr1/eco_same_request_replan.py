"""Find native-piece alternatives to a failed template at the same ECO launch."""
import json
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dw_valley_join_check import masks, spans
from eco_itinerary_plan_comparison import digest
from eco_joint_program import BASE, METER
from eco_joint_valley_planner import EPS
from eco_launch_edge_diagnosis import PREV, ROOT, read_bank
from eco_scene_program_preflight import select_checked
from measured_piece_planner import Piece, realize
from scene_program_api import ProgrammeBank


OUT = ROOT / "eco_same_request_replan_20261203"


def coordinates(parts):
    offset = 0
    for p in parts:
        yield offset, offset+p.size, p
        offset += p.size


def unchanged_seconds(parts, old):
    return sum(max(0, min(b,d)-max(a,c))
               for a,b,p in coordinates(parts) for c,d,q in coordinates(old)
               if p.activity == q.activity and p.start-a == q.start-c)


def piece_ids(parts):
    return [[p.activity,p.start,p.stop] for p in parts]


def joined(waves, parts):
    return np.concatenate([waves[p.activity][p.start:p.stop] for p in parts])


def template_search(bank, request, old, limits):
    """Only direct joins at a measured platform start; ordered donor pieces are the counting unit."""
    lib = bank.library
    native_masks = {u:masks(w,1) for u,w in bank.waves.items()}
    full = [(Piece(u,0,len(bank.waves[u])),) for u,s in bank.classes.items() if s==request]
    tails = [p for p in lib.pooled[2] if lib.ends[p.activity]==request["ending"]]
    best = None
    candidates = []
    target = sum(p.size for p in old)
    groups = [("intact",full),("measured_pieces",product(lib.pooled[0],lib.pooled[1],tails))]
    for family,options in groups:
        for parts in options:
            seconds = sum(p.size for p in parts)
            if seconds//1800 != request["bucket"] or not all(p.size for p in parts):
                continue
            w,expected,wh,_ = realize(lib,parts)
            actual = METER.spans(w)
            if actual != expected or bank.shape(w)!=request or any(a==0 for a,b in actual):
                continue
            jumps = [w[a]-w[a-1] for a,b in actual]
            if not all(limits[0]<=j<=limits[1] for j in jumps):
                continue
            good_falls = True
            for start,stop in actual:
                if stop == len(w):
                    continue
                off,end,p = next(item for item in coordinates(parts) if item[0]<=stop-1<item[1])
                native_stop = p.start+stop-off
                if native_stop >= len(bank.waves[p.activity]):
                    good_falls = False
                    break
                source = bank.waves[p.activity]
                if abs((w[stop]-w[stop-1])-(source[native_stop]-source[native_stop-1]))>EPS:
                    good_falls = False
                    break
            if not good_falls:
                continue
            reference = np.concatenate([native_masks[p.activity][:,p.start:p.stop] for p in parts],axis=1)
            if not np.array_equal(masks(w,1),reference):
                continue
            np.testing.assert_allclose(w.sum()/3600,wh,atol=EPS,rtol=0)
            kept = unchanged_seconds(parts,old)
            rank = (family!="intact",abs(seconds-target),-kept,parts)
            if best is None or rank<best[0]:
                best = rank,parts
            candidates.append(dict(family=family,seconds=seconds,old_source_seconds=kept,
                recipe=json.dumps(piece_ids(parts)),sha256=digest(w),energy_wh=wh))
    return best[1] if best else None,pd.DataFrame(candidates)


def describe(scene,arm,bank,parts,old,limits):
    w = joined(bank.waves,parts)
    m = masks(w,1)
    vs_source = np.concatenate([masks(bank.waves[p.activity],1)[:,p.start:p.stop] for p in parts],axis=1)
    plats = METER.spans(w)
    jumps = [float(w[a]-w[a-1]) for a,b in plats]
    joins = []
    for (a,b,p),(_,_,q) in zip(coordinates(parts),list(coordinates(parts))[1:]):
        joins.append(dict(scene=scene,arm=arm,at_s=b,left=p.activity,right=q.activity,
            left_stop=p.stop,right_start=q.start,delta_w=w[b]-w[b-1],
            same_native_edge=p.activity==q.activity and p.stop==q.start,
            at_platform_start=b in [l for l,r in plats]))
    deep = spans(m[0])
    return dict(scene=scene,arm=arm,sha256=digest(w),seconds=len(w),energy_wh=w.sum()/3600,
        ending=METER.ending(w)[0],last60_mean_w=METER.ending(w)[1],
        platforms=json.dumps(plats),rise_w=json.dumps(jumps),passed_rises=sum(limits[0]<=j<=limits[1] for j in jumps),
        joins=len(joins),foreign_joins=sum(not j["same_native_edge"] for j in joins),
        deep_s=int(m[0].sum()),deep_runs=json.dumps(deep.tolist()),raised_s=int(m[1].sum()),
        deep_source_mismatch=int((vs_source[0]!=m[0]).sum()),raised_source_mismatch=int((vs_source[1]!=m[1]).sum()),
        old_source_seconds=unchanged_seconds(parts,old),recipe=json.dumps(piece_ids(parts))), joins, w


def compare_plot(old,new):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(3,1,figsize=(10,7.4),layout="constrained",height_ratios=[2.4,1.1,1.1])
    for w,label,color in [(old,"原模板（诊断曲线）","#8e5639"),(new,"替代计划","#246777")]:
        axes[0].plot(np.arange(len(w))/60,w,color=color,lw=1.15,label=label,alpha=.85)
    axes[0].set(title="e4、e8 的同一请求：原模板与替代计划",ylabel="功率（W）")
    axes[0].legend(loc="upper right")
    for ax,w,title,color in zip(axes[1:],(old,new),("原模板","替代计划"),("#8e5639","#246777")):
        x=np.arange(len(w))/60
        ax.plot(x,w,lw=.75,color=color)
        for a,b in spans(masks(w,1)[0]):
            ax.axvspan(a/60,b/60,color="#458561",alpha=.3,lw=0)
        ax.axhline(10,color="#505050",ls=":",lw=.8)
        ax.set(ylim=(-3,55),ylabel="功率（W）",title=title+"低功率放大 · 绿色为连续至少 20 秒低于 10 W")
    for ax in axes:
        ax.set_xlim(0,max(len(old),len(new))/60)
    axes[-1].set_xlabel("距模拟启动（分钟）")
    fig.savefig(OUT/"measured_plans.png",dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df=pd.read_csv(PREV/"dispatch.csv")
    plans={p["id"]:p for p in json.loads((PREV/"donor_plans.json").read_text())}
    idx=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    manifest=pd.read_csv(BASE/"activity_manifest.csv").set_index("activity_id")
    assert (manifest[["start_ns","end_ns"]].sort_index()==idx[["start_ns","end_ns"]].sort_index()).all().all()
    jobs=df[df.scene.isin(["e4","e8"]) & df.trigger & (df.unmet_s==3505)]
    assert len(jobs)==2 and jobs.scene.nunique()==2
    results, joins, starts, wavefiles = [],[],[],{}
    with np.load(PREV/"measured_replays.npz") as archived:
        for job in jobs.itertuples():
            receipt=plans[job.id]
            bank=ProgrammeBank(read_bank(job,receipt,idx),1)
            request=receipt["preflight"]["request"]
            assert request==dict(bucket=job.bucket,platforms=job.platforms,ending=job.ending)==dict(bucket=3,platforms=2,ending="low")
            limits=(job.range_low_w,job.range_high_w)
            old=tuple(Piece(*p) for p in receipt["original"])
            assert receipt["preflight"]["status"]=="unsupported"
            np.testing.assert_array_equal(joined(bank.waves,old),archived[job.original_curve_sha])
            chosen,options=template_search(bank,request,old,limits)
            options.to_csv(OUT/(job.scene+"_passing_recipes.csv"),index=False)
            count=len(options)
            starts.append(dict(scene=job.scene,request_id=job.id,launch=job.local_time,
                request=json.dumps(request),seed=job.seed,activities=len(bank.waves),
                intact=sum(s==request for s in bank.classes.values()),passing_recipes=count,
                unique_waves=options.sha256.nunique() if count else 0,
                exact_old_seconds=int((options.seconds==job.seconds).sum()) if count else 0,
                original=job.selected,alternative="complete" if chosen else "unsupported"))
            for arm,parts in [("original",old),("alternative",chosen)]:
                if parts is None:
                    continue
                detail,j,w=describe(job.scene,arm,bank,parts,old,limits)
                assert bank.shape(w)==request
                if arm=="alternative":
                    assert detail["passed_rises"]==2 and detail["deep_source_mismatch"]==detail["raised_source_mismatch"]==0
                    candidate=dict(request=request,shape=request,pieces=piece_ids(parts),
                                   seam_offsets=[0]*(len(parts)-1),status="ok")
                    replay, verdict=select_checked(bank,w,candidate,limits)
                    assert replay is not None and verdict["status"]=="ok" and not verdict["unmet_s"]
                    np.testing.assert_array_equal(replay,w)
                    detail["archived_preflight"]=verdict["precheck"]
                else:
                    detail["archived_preflight"]=receipt["preflight"]["precheck"]
                results.append(detail)
                joins.extend(j)
                wavefiles[job.scene+"_"+arm]=w
    pd.DataFrame(starts).to_csv(OUT/"launches.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"cycles.csv",index=False)
    pd.DataFrame(joins).to_csv(OUT/"handoffs.csv",index=False)
    np.savez_compressed(OUT/"measured_replays.npz",**wavefiles)
    if all(s["alternative"]=="complete" for s in starts):
        for arm in ("original","alternative"):
            np.testing.assert_array_equal(wavefiles["e4_"+arm],wavefiles["e8_"+arm])
        compare_plot(wavefiles["e4_original"],wavefiles["e4_alternative"])
    print(pd.DataFrame(starts).to_string(index=False))
    print(pd.DataFrame(results).query("scene=='e4'").T.to_string())


if __name__=="__main__":
    main()
