"""A time-gated paired comparison at previously saved ECO H2 itinerary opportunities."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eco_joint_program import BASE, METER, properties, select
from eco_joint_valley_planner import EPS, code
from eco_scene_program_preflight import frozen_limits, select_checked
from metered_household_scene import execute, serial
from scene_program_api import ProgrammeBank

ROOT=Path("runs/dsr1")
OUT=ROOT/"eco_itinerary_plan_comparison_20261203"
SIM=ROOT/"metered_household_batch_20261203"
HOUSE=ROOT/"eco_joint_metered_scene_20261202"
PROG=ROOT/"eco_joint_program_20261202"


def rises(w, info):
    if len(info["pieces"])==1: return []
    joins=np.cumsum([b-a for u,a,b in info["pieces"]])[:-1]
    points=joins+(info["seam_offsets"] or np.zeros(len(joins),dtype=int))
    assert list(points)==[a for a,b in METER.spans(w)]
    return [int(x) for x in points]


def digest(w):
    return hashlib.sha256(w.astype("<f8").tobytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    manifest=pd.read_csv(BASE/"activity_manifest.csv").set_index("activity_id")
    catalog=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    prior=(pd.Timestamp("2012-08-01",tz="Europe/Zurich")).value
    @lru_cache(None)
    def bank_for(ids):
        waves={}
        for u in ids:
            f=BASE/"activities"/(u+".npz")
            assert hashlib.sha256(f.read_bytes()).hexdigest()==catalog.at[u,"sha256"]
            with np.load(f) as z:
                assert int(z["grid_start_ns"][0])==manifest.at[u,"start_ns"]
                waves[u]=z["grid_power_w"]
        return ProgrammeBank(waves,1)

    rows=[]; seams=[]; source=[]; curves={}; plots=[]; decisions={}
    def investigate(key,cohort,scene,t,seed,schedule,request,trigger,ongoing=False,arch=None,arch_sha=None,preferred=None):
        ids=tuple(sorted(manifest[manifest.end_ns<=t.value].index))
        row=dict(id=key,cohort=cohort,scene=scene,time_utc=t.isoformat(),local_time=t.tz_convert("Europe/Zurich").isoformat(),
                 schedule=schedule,seed=seed,**request,trigger=trigger,ongoing=ongoing,available=len(ids))
        rows.append(row)
        if not trigger and not ongoing:
            row.update(original="blocked_at_start",selected="blocked_at_start",reason="away_at_scheduled_time")
            return
        bank=bank_for(ids)
        # Replay the saved coarse-selection policy if its request key is known.
        # Preserve the archived donor whenever eligible. Future donors are never read.
        if preferred is not None:
            ranked=select(bank.classes,preferred[0],request)
        else:
            ranked=[]
        if ranked:
            u=ranked[0]
            w,rec=ProgrammeBank({u:bank.waves[u]},1).plan(seed,request)
            row["same_as_archived_coarse"]=u==preferred[1]
        else:
            w,rec=bank.plan(seed,request,seam_context=True)
        if arch is not None:
            assert rec["pieces"]==arch["pieces"] and digest(w)==arch_sha
        if w is None:
            row.update(original="unsupported_structure",selected="unsupported_structure",reason=rec["reason"])
            return
        assert bank.shape(w)==request and all(u in ids for u,a,b in rec["pieces"])
        # Before the old August cutoff, estimate the same extreme-value rule on completed donors only.
        if t.value<prior:
            values=[bank.waves[u][a]-bank.waves[u][a-1] for u in ids for a,b in bank.library.highs[u] if a]
            limits=(min(values),max(values))
        else:
            limits=frozen_limits()
        points=rises(w,rec)
        old_bad=[p for p in points if not limits[0]<=w[p]-w[p-1]<=limits[1]]
        frozen_key=(ids,tuple(tuple(x) for x in rec["pieces"]),tuple(limits))
        if frozen_key not in decisions:
            decisions[frozen_key]=select_checked(bank,w,rec,limits)
        new,decision=decisions[frozen_key]
        row.update(original="seam_failed" if old_bad else "complete",selected="complete" if new is not None else "seam_failed",
                   reason=";".join(sorted({s["status"] for s in decision["seams"] if s["new_excess_w"]>0})),
                   seconds=len(w),platforms_read=len(METER.spans(w)),ending_read=METER.ending(w)[0],old_wh=w.sum()/3600,
                   old_unmet_s=" ".join(map(str,old_bad)),unmet_s=" ".join(map(str,decision["unmet_s"])),
                   introduced_rises=len(points),range_low_w=limits[0],range_high_w=limits[1],
                   original_curve_sha=digest(w))
        curves[digest(w)]=w
        if new is not None:
            assert bank.shape(new)==request and len(new)==len(w) and code(w)==code(new)
            assert all(u in ids for u,a,b in decision["pieces"])
            row.update(selected_curve_sha=digest(new),selected_wh=new.sum()/3600)
            curves[digest(new)]=new
        for s in decision["seams"]:
            seams.append(dict(id=key,**s))
        source.append(dict(id=key,original=rec["pieces"],preflight=decision,available_ids=ids))
        if (seed==0 and scene=="e40" and cohort=="archived" and trigger) or key=="e4_act_0023_base_-1":
            plots.append((key,w,decision,limits,points))

    # All explicit ECO H2 starts in the metered simulator. Width-edit branches are separate experiments.
    archives=[json.loads(line) for line in (SIM/"receipts.jsonl").read_text().splitlines()]
    for item in archives:
        req=item["request"]; rec=item["receipt"]
        if req["scene"] not in ("e33","e40") or not req.get("programme") or "low" in req: continue
        sched=item["id"].split("_")[1]
        active=rec["action"]=="start_planned"; ongoing=rec["action"]=="continue_planned"
        sec=rec["start_s"]; t=pd.Timestamp(rec["scene_start"])+pd.Timedelta(seconds=sec)
        assert active==(sec>=0 and any(a<=sec<b for a,b in req["home_intervals"]))
        investigate(item["id"],"archived",req["scene"],t,req["seed"],sched,req["programme"],active,ongoing,rec["programme"],rec.get("programme_sha256"))
        if req["seed"]==0:
            probe,arr=execute(dict(req,programme_preflight=True))
            if rows[-1]["selected"]=="complete":
                assert digest(arr["programme_w"])==rows[-1]["selected_curve_sha"]
            else: assert probe["action"] in ("unsupported","blocked_at_start")

    # Independent scenarios use exactly the saved local-clock, nonnegative household windows.
    scenes=pd.read_csv(HOUSE/"scenes.csv").set_index("scene_id")
    world=pd.read_csv(ROOT/"three_layer_joint_scenes_20261202/household_nonnegative.csv")
    world=world.query("clock=='Europe/Zurich' and start_s==900 and arm=='coarse'")
    assert len(world)==30 and world.target.nunique()==world.scene_id.nunique()==15
    mapped=pd.read_csv(PROG/"mapping.csv").query("arm=='coarse'").set_index("target")
    edit=pd.read_csv(PROG/"platform_edits.csv").set_index(["target","change"])
    for x in world.itertuples():
        t=pd.Timestamp(scenes.at[x.scene_id,"earlier_exit"])+pd.Timedelta(seconds=x.start_s)
        base=mapped.loc[x.target];req0=dict(bucket=int(base.request_bucket),platforms=int(base.request_platforms),ending=base.request_ending)
        for delta in [0,-1,1]:
            req=dict(req0,platforms=req0["platforms"]+delta)
            if delta:
                e=edit.loc[x.target,delta]
                assert (req["bucket"],req["platforms"],req["ending"])==(e.bucket,e.platforms,e.ending)
            key=f"{x.scene_id}_{x.target}_{x.scenario}_{delta:+d}"
            investigate(key,"scheduled_coarse" if delta==0 else "scheduled_edits",x.scene_id,t.tz_convert("UTC"),42,
                        x.scenario,req,bool(x.admitted),preferred=(int(base.start_ns),base.donor) if delta==0 else None)

    df=pd.DataFrame(rows)
    df.to_csv(OUT/"dispatch.csv",index=False)
    pd.DataFrame(seams).to_csv(OUT/"seams.csv",index=False)
    (OUT/"donor_plans.json").write_text(json.dumps(source,default=serial,ensure_ascii=False),encoding="utf-8")
    np.savez_compressed(OUT/"measured_replays.npz",**curves)
    print(df.groupby(["cohort","schedule","trigger","ongoing","original","selected"]).size().to_string())
    print(df.query("trigger and selected=='seam_failed'").groupby(["cohort","platforms","unmet_s","reason"]).size().to_string())
    plot(plots)
    report(df,pd.DataFrame(seams))


def plot(examples):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(3,2,figsize=(12,8.8),layout="constrained",gridspec_kw={"width_ratios":[2.3,1]})
    for (a,b),(key,w,r,limits,points) in zip(axes,examples,strict=True):
        room="e40" if key.startswith("e40_") else "e4"
        a.plot(np.arange(len(w))/60,w,lw=1,color="#205d78")
        for pos in r["unmet_s"]:
            a.axvline(pos/60,color="#ae4628",ls="--",label=f"未通过的起跳 · {pos} 秒")
        a.axvline(45,color="#666",ls=":",label="一小时场景窗口结束")
        a.set(title=f"{room} · {len(METER.spans(w))} 个平台 · "+("预检通过" if not r["unmet_s"] else "原计划诊断曲线，预检拒发"),
              ylabel="洗碗机功率（W）",xlabel="启动后（分钟）")
        a.legend(fontsize=9)
        pos=next(iter(r["unmet_s"]),METER.spans(w)[0][0])
        b.plot(range(-4,5),w[pos-4:pos+5],".-",color="#205d78")
        if r["unmet_s"]:
            b.scatter([0],[w[pos-1]+limits[1]],marker="_",s=220,color="#aa3428",label="从前一秒可达的上限")
            b.legend(fontsize=8)
        b.set(title=f"第 {pos} 秒 · 上升 {w[pos]-w[pos-1]:.2f} W",xlabel="距上升沿（秒）",ylabel="功率（W）")
    fig.savefig(OUT/"e40_programmes.png",dpi=150);plt.close(fig)


def report(df,seams):
    reqs=df[df.cohort.str.startswith("scheduled") & df.trigger].copy()
    reqs=reqs[["id","local_time","available","bucket","platforms","ending","seconds","original","selected","old_wh","selected_wh","unmet_s"]]
    reqs["original"]=reqs.original.map({"complete":"通过","seam_failed":"产生波形，接缝未过"})
    reqs["selected"]=reqs.selected.map({"complete":"完整输出","seam_failed":"拒发"})
    reqs.columns=["实例","计划启动（当地时间）","可用供体数","时长桶","平台数","末态","整周期秒数","原计划","预检后","原曲线 Wh","发出周期 Wh","未通过秒位"]
    # The original and selected arms are paired in every record, including withheld starts.
    assert ((df.original=="complete")== (df.selected=="complete")).all()
    passed=df[df.selected=="complete"]
    assert (passed.original_curve_sha==passed.selected_curve_sha).all()
    assert len(df.query("cohort=='scheduled_coarse' and trigger"))==15
    assert len(df.query("cohort=='scheduled_edits' and trigger"))==30
    fail=seams[seams.status.isin(["no_local_pair","not_extendable_to_full_request","conflict_with_other_rises"])]
    witnesses=fail[fail.id.isin(["e40_normal_0_plus_one","e4_act_0023_base_-1","e8_act_0027_base_-1"])].copy()
    offs=witnesses[["id","pos_s","old_w","new_w","in_range_local_pairs","in_range_extendable_pairs"]]
    offs.columns=["实例（e40 取种子 0）","周期内秒位","原起跳 W","预检最优仍差时的起跳 W","本处可用配对","可贯通的配对"]
    addr="../../runs/dsr1/"+OUT.name+"/"
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ECO 2 号户：行程触发后能否交付完整洗碗周期</title>
<style>body{{font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;color:#183c48;max-width:1140px;margin:36px auto;padding:0 20px}} section{{overflow:auto}}th,td{{padding:5px 8px;border-bottom:1px solid #dae1e3;text-align:left;white-space:nowrap}}table{{border-collapse:collapse;font-size:14px}}img{{max-width:100%}}a{{color:#176573}}</style><main>
<h1>行程触发以后，洗碗机能否拿到完整可执行的周期？</h1>
<p>场景在固定时刻先检查当时是否有人，再查同一电表已结束的真实活动。原方案可输出时长、平台数、末态均正确的波形；两臂在同一套接缝标准下比较。选计划时固定原方案精确秒长，整段深谷和中低电平标记逐秒相同，保住平台起止、相邻下降沿以及旧片段的交接位置。完整真实周期直接回放；组合周期用规划器搜索可替换的实测低窗与完整高平台，只有全部接缝合格才交付。每个低窗考察连续供体或原低窗，原低窗可跨旧交接。库存支持范围限于这类计划。</p>
<h2>家用模拟器的原请求</h2><p>e40 的预定启动是 2012-08-14 当地 06:45:09，窗口开始后 900 秒。原行程在家，提前离家行程在此时无人。每个程序请求有 32 个原种子。正常行程四平台与五平台分别触发 32 次：前者 32/32 完整，后者 0/32 完整；预检前后合格数相同。原方案为后者输出了结构正确的波形，预检拒发。两种请求合计 64 次仿真只对应一个启动钟点。提前离家 64 次均未触发。e33 在小时窗前已启动，两行程各 32 次均正常延续，不计新启动。</p>
<img src="{addr}e40_programmes.png" alt="e40 四、五平台及 e4 两平台的实测供体曲线和放大接缝">
<h2>另外 15 个固定场景时刻</h2><p>沿用已保存的当地时钟、非负背景、窗口第 15 分钟启动的训练期场景。原程序条件 15 个，另把同一请求族已有的 ±1 平台编辑逐一挂到这 15 个时刻，形成 30 个单独的情景对照。两个任务共用时刻。正常行程触发 15 和 30 次，提前离家分别为 0；正常行程两臂各通过 15/15 和 28/30。实测启动概率、用户现实选择概率不在本轮估计范围内。原粗请求按旧排序键从当时库存重选，15 次中 10 次仍取到旧记录的同一供体。编辑请求用场景当前的计划器和固定种子 42 生成原计划，另表检验，不把它们解释成原 30 条编辑成品在原日期上的重跑。用户时长字段是半小时桶，预检两臂还锁住了同一原计划的实际秒长。</p>
<h2>三个失败实例</h2><section>{offs.round(3).to_html(index=False)}</section>
<p>另按原供体交接时刻重新枚举上层连续实测片段方案。e40 第 2869–3431 秒有 17 个形态匹配片段，保住段内下降沿等条件后只剩 1 个；其余五段各 1 个。e4、e8 的三个原片段位置各只有 1 个。三例均没有能通过接缝约束的新整条路径。已通过的输出保留原供体，逐点核验相同。完整指本户库存、固定格位与这两类搜索路线下的完整周期。</p>
<p>e40 首个训练参考库在 8 月 1 日之前已经完整，冻结上限 1142.4957 W。两次 7 月的失败实例当时都只有 14 条历史活动，用当时已完成供体按同一规则求出的上限为 1134.0357 W。时间晚于启动的活动没有进入检索。低于窗口开始的已有周期另列延续。原来的 19/77 与 6/13 实验用不同的启动时间和计划，未并入统计。</p>
<h2>45 条正常行程配对</h2><section>{reqs.round(2).to_html(index=False,na_rep="—")}</section>
<p>每次在家/无人、两个场景的全部原种子、原及预检后的整周期能量、失败部位与逐秒供体坐标见明细。曲线展示的是实测供体构造的假设程序。实际离家或用户执行这些程序后的用电均未观测。</p>
<p><a href="{addr}dispatch.csv">全部逐次明细</a> · <a href="{addr}seams.csv">逐接缝可行性</a> · <a href="{addr}donor_plans.json">供体、时间资格与切片坐标</a> · <a href="{addr}measured_replays.npz">完整诊断曲线与合格输出（按功率指纹索引）</a></p></main></html>"""
    Path("reports/dataset_simulation/eco_itinerary_plan_comparison_2026-12-03.html").write_text(html,encoding="utf-8")


if __name__=="__main__": main()
