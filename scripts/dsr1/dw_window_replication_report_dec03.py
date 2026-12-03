"""Verify paired replay results and render the per-house handoff tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dw_window_replication_dec03 import HOUSE, OUT, SOURCE, digest, plans, stats


def table(header,rows):
    return "\n".join(["| " + " | ".join(header)+" |", "|"+"---|"*len(header)] +
                     ["| "+" | ".join(map(str,row))+" |" for row in rows])


def main():
    for file in ("protocol_lock.json","choices_lock.json"):
        for p,h in json.loads((OUT/file).read_text()).items():
            assert digest(Path(p))==h,p
    f=pd.read_csv(OUT/"paired.csv").set_index("activity",drop=False)
    c=pd.read_csv(OUT/"choices.csv").set_index("activity",drop=False)
    pd.testing.assert_frame_equal(f[c.columns],c,check_dtype=False)
    coverage=pd.read_csv(OUT/"coverage.csv")
    assert not f.index.has_duplicates and coverage.ok.sum()==len(f)
    groups=pd.read_csv(SOURCE/"dishwasher_groups.csv")
    design_dates=set(map(tuple,groups[["home","day"]].values))
    dates=json.loads((OUT/"dates.json").read_text())
    assert not any((r["home"],r["day"]) in design_dates for r in dates["fresh"])
    history_dates={(r["home"],r["day"]) for r in dates["history"]}
    fresh_dates={(r["home"],r["day"]) for r in dates["fresh"]}
    logs=[json.loads(line) for line in (OUT/"training_reads.jsonl").read_text().splitlines()]
    assert all(r["train"][0]<=r["first_ns"]<=r["last_ns"]<=r["train"][1] and
               (r["home"],r["day"]) in history_dates|fresh_dates for r in logs)
    old=pd.read_csv("runs/dsr1/dw_window_pool_dec03/selection.csv").set_index("activity")
    jobs=json.loads((SOURCE/"dishwasher_choices.json").read_text())
    with np.load(SOURCE/"dishwasher_measured.npz") as z:
        bank={k:z[k] for k in groups.query("period=='early' and reason=='ok'").activity}
    sig={k:stats(y) for k,y in bank.items()}
    for j in jobs:
        r=j["target"]
        out=plans(bank,sig,r["home"],r["day"],r["stop"]-r["start"],r["platforms"],r["ending"])
        expected=old.loc[r["activity"]]
        if out is None:
            assert expected.status=="no_plan"
            continue
        small,full,base,before,after=out
        assert (small,full,base[0],before[0],after[0])==(expected.five_count,expected.full_count,expected.base,expected.old,expected.new)
        assert abs(before[2]["wh"]-after[2]["wh"]-expected.extra_wh)<1e-6
    v=f.query("status=='ok'").copy()
    assert (v.full>=v.five).all() and (v.new_ref_s<=60).all()
    v["old_hit"]=v.old_err_s<=60
    v["new_hit"]=v.new_err_s<=60
    v["old_valerr"]=(v.old_valley-v.actual_valley).abs()
    v["new_valerr"]=(v.new_valley-v.actual_valley).abs()
    rows=[]; quality=[]; risks=[]
    for home in [*HOUSE,"all"]:
        sub=f if home=="all" else f[f.home==home]
        g=v if home=="all" else v[v.home==home]
        name=HOUSE.get(home,"合计")
        cv=coverage if home=="all" else coverage[coverage.home==home]
        rows.append([name,len(cv),len(sub),len(g),f"{int(g.five.sum())} → {int(g.full.sum())}",
                     f"{sum(g.five>1)} → {sum(g.full>1)}",sum(g.extra_wh>1e-6),
                     f"{g.extra_wh.sum():,.1f}",f"{g.extra_wh.mean():.1f}"])
        quality.append([name,int(g.old_err_s.notna().sum()),f"{int(g.old_hit.sum())} → {int(g.new_hit.sum())}",
                        int((g.new_hit & ~g.old_hit).sum()),int((~g.new_hit & g.old_hit).sum()),
                        f"{g.old_valerr.mean():.1f} → {g.new_valerr.mean():.1f}",
                        f"{sum(g.new_valerr<g.old_valerr)} / {sum(g.new_valerr==g.old_valerr)} / {sum(g.new_valerr>g.old_valerr)}"])
        sw=g[g.extra_wh>1e-6]
        status=sw.outcome.value_counts()
        flagged=sw[sw.risk=="flag"]
        risks.append([name,len(sw)," / ".join(str(status.get(o,0)) for o in ("higher","lower","equal","unknown","missing")),
                      len(flagged),sum(flagged.outcome=="higher"),sum((sw.outcome=="higher")&(sw.risk!="flag")),
                      sum(flagged.outcome.isin(["lower","equal"])),sum(flagged.outcome.isin(["unknown","missing"])),
                      sum(sw.risk=="insufficient")])
    with np.load(OUT/"plans.npz") as z,np.load(OUT/"measured.npz") as truth:
        assert set(truth.files)==set(f.index) and len(z.files)==3*len(v)
        for r in v.itertuples():
            for arm in ("old","new"):
                y=z[r.activity+"_"+arm]
                assert len(y)==r.stop-r.start and (stats(y)["platforms"],stats(y)["ending"])==(r.platforms,r.ending)
    audit_examples=[]
    for h,g in v[v.extra_wh>1e-6].groupby("home"):
        for outcome in ("higher","lower"):
            group=g[g.outcome==outcome]
            if group.empty:
                continue
            r=(group.sort_values("gain_high_w") if outcome=="higher" else group.sort_values("gain_low_w",ascending=False)).iloc[0]
            audit_examples.append([HOUSE[h],r.activity,f"{r.extra_wh:.1f}",f"{-r.gain_high_w:+.1f} 至 {-r.gain_low_w:+.1f}",
                                   f"{int(r.history_up)}/{int(r.history_n)}","提示" if r.risk=="flag" else "未提示" if r.risk=="clear" else "历史不足"])
    report=Path("reports/dataset_simulation/dw_window_replication_dec03.md")
    link="../../runs/dsr1/dw_window_replication_dec03/"
    text=[
        "# 先筛平台时间窗再选最低电量，在 REFIT 三户另一批启动上的表现",
        f"原规则及两种菜单在设计批 {len(jobs)} 次启动上逐次回归一致。复验固定同户较早的 {len(bank)} 个真实供体，在原较晚训练日历中另外核对 {len(coverage)} 个普通日期。与原设计的日期和启动交集均为 0。部分日期有缺测，单个活动两端均需有超过 900 秒的连续观测。三项请求条件从真实启动提取，代表用户预先给定的时长、平台数和末态。生成的设备曲线回放到实测家庭背景，Wh 为模拟方案差值。",
        "## 合规选择与电量",
        table(["REFIT 房号","新日期","有效启动","有完整计划","合规候选总数 旧→新","有备选的启动 旧→新","额外省电的启动","累计少用 Wh","每次有方案平均少用 Wh"],rows),
        "每个启动各统计一次，可重复使用同一供体。旧菜单先分散采五套再筛窗。新菜单对同一历史池先筛窗再取最低 Wh。所有平台端点均在首个合规供体时间表的 ±60 秒内。表中“有备选”要求至少两个合规候选。",
        "## 实际平台和低谷",
        table(["房号","有实测平台","实测平台全部端点命中 旧→新","新获","丢旧","最长 <10 W 低谷绝对误差均值 s 旧→新","谷长误差改善 / 相同 / 变差"],quality),
        "实测平台命中需要每个起止距当天真实位置均 ≤60 秒。用于选择的参考时间表来自过去。低谷列衡量时长，可比样本也包含两方案均未出现深谷的情况。",
        "## 设备额外省电时，启动前能否提示家庭升峰",
        table(["房号","额外省电启动","事后 升 / 降 / 平 / 方向未定 / 背景缺失","事前提示","命中升峰","漏掉升峰","误报明确降或平","提示但实况未定或缺失","历史不足"],risks),
        "提示先按同户、同类日、同钟点最多七个历史背景模拟两套计划，只有超过半数出现稳健升峰才提示。实测峰值取本次周期内整户总表，方向考虑分表不同步。没有按提示更换计划。风险计数分母只含新菜单相对旧菜单额外省电的启动。",
        "各户可确定升峰与降峰的例子，各取保守变化幅度最大的一次。表内正数表示家庭峰升高。",
        table(["房号","启动 ID","设备少用 Wh","家庭峰变化范围 W","历史日稳健升峰数 / 可用日","启动前判断"],audit_examples),
        f"## 三户实测示例\n\n每户固定展示额外节电最大的一次。曲线分别是当天实测、旧菜单计划与新菜单计划。\n\n![三户实测和两套计划]({link}curves.png)",
        f"数据复核可从[逐启动表]({link}paired.csv)、[启动前选择与提示]({link}choices.csv)、[逐日覆盖]({link}coverage.csv)、[选择锁]({link}choices_lock.json)和[冻结规则](../../docs/dataset_simulation/dw_window_replication_dec03.md)进入。本次 {len(logs)} 次功率切片均核对到登记训练窗，只读部分日期的完整区段。训练期同户复验支持本批比较，不能据此估计新家庭收益。"
    ]
    report.write_text("\n\n".join(text)+"\n",encoding="utf8")
    print(report.read_text(encoding="utf8").encode("ascii","replace").decode()[:3400])


if __name__=="__main__":
    main()
