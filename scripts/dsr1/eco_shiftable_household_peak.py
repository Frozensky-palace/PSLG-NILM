"""Screen by programme timing, select on prior days, then score the locked choices."""
import argparse
import hashlib
import html
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from eco_five_plan_peak_compare import HOUSE, PRIOR, START, SECOND, prior_background
from eco_household_plan_preferences import background
from eco_same_request_replan import ROOT, PREV, METER, Piece, ProgrammeBank, joined, digest, read_bank
from dw_valley_join_check import spans


OUT=ROOT/"eco_shiftable_household_peak_20261203"


def witness(one,two):
    """At corresponding stages both plans must carry a minute of high load off the other's highs."""
    n=max(one[-1][1],two[-1][1])
    masks=[]
    for intervals in (one,two):
        mask=np.zeros(n,bool)
        for a,b in intervals:
            mask[a:b]=True
        masks.append(mask)
    for i,((a,b),(c,d)) in enumerate(zip(one,two,strict=True),1):
        if abs(a-c)<60: continue
        off1=max((y-x for x,y in spans(~masks[1][a:b])),default=0)
        off2=max((y-x for x,y in spans(~masks[0][c:d])),default=0)
        if min(off1,off2)>=60:
            return i,a,c,int(off1),int(off2)
    return None


def screen():
    dispatch=pd.read_csv(PREV/"dispatch.csv")
    jobs=dispatch[dispatch.trigger & dispatch.cohort.str.startswith("scheduled")].copy()
    assert len(jobs)==45 and jobs.scene.nunique()==15 and jobs.schedule.eq("base").all()
    receipts={r["id"]:r for r in json.loads((PREV/"donor_plans.json").read_text())}
    inv=pd.read_csv(ROOT/"eco_valley_donor_extension_20261203/training_inputs.csv").set_index("activity_id")
    prior=pd.read_csv(PRIOR/"membership.csv").query("both")
    plans=pd.read_csv(ROOT/"eco_plan_time_energy_20261203/plans.csv")
    screening=[]; members=[]; pairs=[]; curves={}
    for job in jobs.itertuples():
        receipt=receipts[job.id]
        bank=ProgrammeBank(read_bank(job,receipt,inv),1)
        request=dict(bucket=job.bucket,platforms=job.platforms,ending=job.ending)
        recipes=[]
        if job.scene in ("e4","e8") and job.platforms==2:
            keys=prior.loc[prior.scene==job.scene,"sha256"]
            for r in plans[(plans.scene==job.scene)&plans.sha256.isin(keys)].itertuples():
                recipes.append((r.sha256,json.loads(r.recipe),"five_approved"))
            assert len(recipes)==5
        else:
            for uid,w in bank.waves.items():
                if bank.shape(w)==request:
                    recipes.append((digest(w),[[uid,0,len(w)]],"intact"))
            earlier=jobs[(jobs.time_utc<=job.time_utc)&(jobs.selected=="complete")&
                         (jobs.bucket==job.bucket)&(jobs.platforms==job.platforms)&(jobs.ending==job.ending)]
            for r in earlier.itertuples():
                recipes.append((r.selected_curve_sha,receipts[r.id]["preflight"]["pieces"],r.id))
        valid={}
        for key,parts,source in recipes:
            if key in valid: continue
            w=joined(bank.waves,[Piece(*p) for p in parts])
            assert digest(w)==key and bank.shape(w)==request
            highs=METER.spans(w)
            if not all(a>0 and job.range_low_w<=w[a]-w[a-1]<=job.range_high_w for a,b in highs): continue
            valid[key]=highs
            curves[key]=w
            members.append(dict(request=job.id,scene=job.scene,plan=key,source=source,recipe=json.dumps(parts),
                                device_wh=w.sum()/3600,seconds=len(w),platform_intervals=json.dumps(highs)))
        proofs=[]
        for l,r in combinations(sorted(valid),2):
            matched=witness(valid[l],valid[r])
            if matched is not None:
                i,a,c,x,y=matched
                proofs.append(dict(request=job.id,left=l,right=r,stage=i,start_left=a,start_right=c,
                                   exclusive_left_s=x,exclusive_right_s=y))
        pairs.extend(proofs)
        screening.append(dict(request=job.id,scene=job.scene,launch=job.local_time,bucket=job.bucket,
            platforms=job.platforms,ending=job.ending,bank=len(bank.waves),candidates=len(valid),
            shiftable_pairs=len(proofs),status="shiftable" if proofs else "no_qualifying_pair"))
    pd.DataFrame(screening).to_csv(OUT/"screen.csv",index=False)
    pd.DataFrame(members).to_csv(OUT/"members.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"shift_witnesses.csv",index=False)
    np.savez_compressed(OUT/"device_curves.npz",**curves)
    print(pd.DataFrame(screening).groupby(["bucket","platforms","status"]).size())


def bounds():
    return {(r["key"],r["meter"]):r for r in json.loads((HOUSE/"access.json").read_text())}


def inputs():
    s=pd.read_csv(OUT/"screen.csv").query("status=='shiftable'")
    m=pd.read_csv(OUT/"members.csv")
    return s,m[m.request.isin(s.request)]


def forecasts():
    screen,members=inputs()
    choices=[]; scenarios=[]; reads=[]; ranks=[]
    limits=bounds()
    with tables.open_file("datasets/eco.h5") as db,np.load(OUT/"device_curves.npz") as device:
        for scene,group in members.groupby("scene",sort=False):
            launch=pd.Timestamp(screen.loc[screen.scene==scene,"launch"].iloc[0]).tz_convert("Europe/Zurich")
            n=START+int(group.seconds.max())
            hist=[]
            for k in range(1,8):
                day=launch-pd.DateOffset(days=k)
                bg,reason=prior_background(db,day,launch,limits,reads,scene,horizon=n,
                                            ledger_path=OUT/"historical_reads.json")
                scenarios.append(dict(scene=scene,lag=k,historical_start=str(day),status=reason))
                if bg is not None: hist.append(bg)
            for request,opt in group.groupby("request",sort=False):
                local=[]
                for r in opt.itertuples():
                    w=device[r.plan]
                    assert digest(w)==r.plan
                    add=np.pad(w,(START,n-START-len(w)))
                    peaks=[(bg+add).max() for bg in hist]
                    local.append(dict(request=request,plan=r.plan,wh=r.device_wh,
                        mean_w=np.mean(peaks) if peaks else np.nan,days=len(hist)))
                f=pd.DataFrame(local)
                cheap=f.sort_values(["wh","plan"]).iloc[0]
                forecast=f.sort_values(["mean_w","wh","plan"]).iloc[0] if hist else None
                choices.append(dict(request=request,scene=scene,launch=str(launch),horizon=n,days=len(hist),
                    min_energy=cheap.plan,historical=forecast.plan if hist else None))
                ranks.extend(local)
    pd.DataFrame(ranks).to_csv(OUT/"forecast_scores.csv",index=False)
    pd.DataFrame(scenarios).to_csv(OUT/"historical_days.csv",index=False)
    pd.DataFrame(choices).to_csv(OUT/"choices.csv",index=False)
    for name in ("screen.csv","members.csv","device_curves.npz","choices.csv"):
        print(name,hashlib.sha256((OUT/name).read_bytes()).hexdigest())
    (OUT/"frozen_inputs.json").write_text(json.dumps({name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()
        for name in ("screen.csv","members.csv","device_curves.npz","choices.csv","forecast_scores.csv")},indent=2))


def score():
    for name,pin in json.loads((OUT/"frozen_inputs.json").read_text()).items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==pin
    choices=pd.read_csv(OUT/"choices.csv")
    _,members=inputs()
    reads=[]; rows=[]; banks={}; scored=[]
    with tables.open_file("datasets/eco.h5") as db,np.load(HOUSE/"scenes.npz") as archive,np.load(OUT/"device_curves.npz") as devices:
        for scene,group in choices.groupby("scene",sort=False):
            first=group.iloc[0]
            launch=pd.Timestamp(first.launch)
            try:
                bg,_=background(db,archive,scene,launch,int(first.horizon)-START,bounds(),reads,
                                ledger_path=OUT/"outcome_reads.json")
            except AssertionError as e:
                for r in group.to_dict("records"):
                    rows.append(dict(**r,status="background_unavailable",reason=str(e)[:300]))
                continue
            banks[scene]=bg
            for r in group.to_dict("records"):
                if not r["days"]:
                    rows.append(dict(**r,status="no_history")); continue
                outcomes={}
                for cand in members[members.request==r["request"]].itertuples():
                    w=devices[cand.plan]
                    assert digest(w)==cand.plan
                    total=bg+np.pad(w,(START,len(bg)-START-len(w)))
                    assert abs((total-bg).sum()/3600-cand.device_wh)<1e-8
                    peak=float(total.max())
                    idx=int(total.argmax())-START
                    outcomes[cand.plan]=(peak,cand.device_wh,idx)
                    scored.append(dict(request=r["request"],plan=cand.plan,peak_w=peak,device_wh=cand.device_wh,peak_s=idx))
                p,wh,t=outcomes[r["min_energy"]]; q,wh2,u=outcomes[r["historical"]]
                assert wh2 >= wh-1e-8
                spread=max(v[0] for v in outcomes.values())-min(v[0] for v in outcomes.values())
                outcome=("tie" if abs(p-q)<=1e-8 else "lower" if p>q else "higher")
                rows.append(dict(**r,status="ok",energy_peak_w=p,history_peak_w=q,peak_saved_w=p-q,
                    added_wh=wh2-wh,energy_wh=wh,historical_wh=wh2,peak_energy_s=t,peak_historical_s=u,
                    outcome=outcome,same_plan=r["min_energy"]==r["historical"],all_peak_spread_w=spread,
                    best_available_w=min(v[0] for v in outcomes.values())))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"comparisons.csv",index=False)
    pd.DataFrame(scored).to_csv(OUT/"all_realized_peaks.csv",index=False)
    np.savez_compressed(OUT/"observed_backgrounds.npz",**banks)
    print(result.reindex(columns=["request","days","status","outcome","peak_saved_w","added_wh","same_plan","all_peak_spread_w"]).to_string(index=False))
    return result,banks


def draw(result,bgs):
    g=result[result.status=="ok"]
    if g.empty: return
    picks=[]
    for status in ["lower","higher","tie"]:
        subset=g[g.outcome==status]
        if not subset.empty:
            picks.append(subset.assign(mag=subset.peak_saved_w.abs()).sort_values(
                ["mag","same_plan","request"],ascending=[False,True,True]).iloc[0])
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axs=plt.subplots(len(picks),1,figsize=(10,2.8*len(picks)),layout="constrained",squeeze=False)
    with np.load(OUT/"device_curves.npz") as devices:
        for ax,r in zip(axs[:,0],picks):
            bg=bgs[r.scene]; x=(np.arange(len(bg))-START)/60
            ax.plot(x,bg,lw=.6,color="#abb3b0",label="实测背景")
            for key,c,name in [(r.min_energy,"#3b7891","设备最省电"),(r.historical,"#ba603c","历史背景选峰")]:
                w=devices[key]
                y=bg+np.pad(w,(START,len(bg)-START-len(w)))
                ax.plot(x,y,lw=1,label=name,color=c,alpha=.85)
                i=y.argmax();ax.scatter(x[i],y[i],color=c,s=19)
            ax.set(title=f"{r.request}  ·  削峰 {r.peak_saved_w:+.1f} W，设备电量变化 {r.added_wh:+.1f} Wh",
                   xlabel="距启动（分钟）",ylabel="总表功率（W）")
            ax.legend(fontsize=8,ncol=3)
    fig.savefig(OUT/"paired_curves.png",dpi=150);plt.close(fig)


def report(result,bgs):
    base="../../runs/dsr1/"+OUT.name+"/"
    catalog=pd.read_csv(OUT/"members.csv").set_index(["request","plan"])
    def label(request,key):
        parts=json.loads(catalog.at[(request,key),"recipe"])
        return " + ".join(f"{u}[{a},{b})" for u,a,b in parts)
    table=[]; panels=[]
    with np.load(OUT/"device_curves.npz") as devices:
        for r in result.itertuples():
            if r.status!="ok":
                table.append([r.scene,r.launch,r.days,"资料不足","—","—","—","—","—"])
                continue
            caption={"lower":"下降","higher":"升高","tie":"同峰"}[r.outcome]
            if r.same_plan: caption+="（同案）"
            table.append([r.scene,r.launch[11:19],r.days,caption,f"{r.energy_peak_w:.2f}",
                          f"{r.history_peak_w:.2f}",f"{r.peak_saved_w:+.2f}",f"{r.added_wh:+.2f}",
                          f"{r.all_peak_spread_w:.2f}"])
            bg=bgs[r.scene]
            fig,(ax,bx)=plt.subplots(2,1,figsize=(9.2,4.8),layout="constrained",
                                    gridspec_kw={"height_ratios":[2,1]})
            t=(np.arange(len(bg))-START)/60
            ax.plot(t,bg,color="#999",lw=.7,label="实测背景")
            waves=[]
            for key,name,c,style in [(r.min_energy,"设备最省电","#287695","-"),(r.historical,"按历史选峰","#b05534","--")]:
                w=devices[key]; y=bg+np.pad(w,(START,len(bg)-START-len(w)))
                waves.append(y)
                ax.plot(t,y,style,color=c,lw=1,alpha=.85,label=name)
                i=np.argmax(y);ax.plot(t[i],y[i],"o",color=c,ms=4)
            ax.legend(fontsize=8,ncol=3);ax.set(title=f"{r.scene} · {r.launch[11:19]} 启动",ylabel="总表（W）")
            bx.plot(t,waves[1]-waves[0],color="#705779",lw=.9)
            bx.set(ylabel="历史选法 − 省电（W）",xlabel="距启动（分钟）")
            file=f"{r.scene}_curves.png"
            fig.savefig(OUT/file,dpi=130);plt.close(fig)
            panels.append(f'<details><summary>{html.escape(r.request)} · {caption} · 削峰 {r.peak_saved_w:+.2f} W</summary>'
                          f'<p>省电计划 {label(r.request,r.min_energy)}，{r.energy_wh:.2f} Wh；历史选峰计划 '
                          f'{label(r.request,r.historical)}，{r.historical_wh:.2f} Wh。</p><img src="{base+file}" alt="该次模拟总表及差值"></details>')
    tab=pd.DataFrame(table,columns=["场景","当地启动","历史日","结果","省电峰 W","历史峰 W","削峰 W","额外 Wh","候选峰值全距 W"])
    g=result[result.status=="ok"]
    counts=g.outcome.value_counts()
    screen=pd.read_csv(OUT/"screen.csv")
    text=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>平台可错开时，启动前选峰的实际结果</title><style>body{{max-width:1100px;margin:32px auto;padding:0 18px;font:16px/1.65 system-ui;color:#223d46}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:5px 9px;border-bottom:1px solid #ddd;text-align:right}}img{{max-width:100%}}summary{{cursor:pointer;padding:7px}}section{{overflow-x:auto}}</style>
<h1>平台可错开时，启动前选峰的实际结果</h1>
<p>正常行程的 {len(screen)} 条原请求、15 个启动时刻。仅看当时可实现的设备计划，15 条通过平台错开筛选：13 条为 60 至不足 90 分钟四平台，2 条为 90 至不足 120 分钟三平台。均要求低态收尾。其余 30 条含只有一套既有合格计划的 28 条，以及 e4/e8 双偏好两平台的 2 条。e40 原门槛继续沿用。</p>
<p>按既有请求的时长桶、平台数、末态检索真实完整供体与此前通过的配方。同序平台起点至少错开 60 秒，且双方各有连续至少 60 秒处于另一方所有高平台之外才纳入。例如 e0 的一个合格组合末平台分别在启动后 3573 秒和 3513 秒开始，各自独占 74 秒和 60 秒。筛选表示候选有选择空间，实际两种策略可以选同案。</p>
<p>设备基线选周期 Wh 最小者；历史法将每套候选叠加到前七个日历日同钟点的有效实测背景，按日峰值均数选最小者，并列优先省电。历史窗已在该次启动前结束。规则和选择保存后，才读取当天背景。两法使用相同观察窗，从启动前 15 分钟至候选最长周期结束。实测三相背景按既有行程电视规则扣除原洗碗机，再加入候选周期。比较值为 1 秒最大功率，属于模拟家庭曲线；以省电法峰值减历史法峰值作为削峰量。</p>
<p>完整比较 {len(g)}/{len(result)} 条；下降 {counts.get("lower",0)}、同峰 {counts.get("tie",0)}、升高 {counts.get("higher",0)}。设备最省电与历史法选到同一方案 {int(g.same_plan.sum())} 次。相同的是请求字段，选中的完整周期还可能在幅值和平台宽度上有差异，因此配对结果衡量整套选法的影响。一个家庭、同一个正常行程规则，只有训练期探索性证据。未新增训练，未读取封存测试区。</p>
<section>{tab.to_html(index=False,border=0)}</section><h2>真实背景与实测供体曲线</h2>
<img src="{base}paired_curves.png" alt="按结果类别展示两种方法的总表"><p>上图按类别取绝对峰差最大者，同峰优先列不同方案；全部启动见下。</p>
{''.join(panels)}<p><a href="{base}screen.csv">45 条请求筛选</a> · <a href="{base}shift_witnesses.csv">错峰区间</a> · <a href="{base}choices.csv">事前选择</a> · <a href="{base}historical_days.csv">历史日有效性</a> · <a href="{base}comparisons.csv">逐次结果</a> · <a href="{base}all_realized_peaks.csv">全部候选事后峰值</a></p></html>"""
    Path("reports/dataset_simulation/eco_shiftable_household_peak_2026-12-03.html").write_text(text,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["screen","forecast","score"])
    stage=p.parse_args().stage
    OUT.mkdir(exist_ok=True)
    if stage=="screen": screen()
    elif stage=="forecast": forecasts()
    else:
        r,b=score()
        draw(r,b)
        report(r,b)
