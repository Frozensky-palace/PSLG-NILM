"""Frozen-pair verification at later measured ECO dishwasher starts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from eco_shiftable_household_peak import OUT as OLD, START, bounds, spans, digest

OUT = OLD.with_name("eco_exclusive_heat_transfer_20261203")
DOC = Path("docs/dataset_simulation/ECO_EXCLUSIVE_HEAT_TRANSFER_2026-12-03.md")
REPORT = Path("reports/dataset_simulation/eco_exclusive_heat_transfer_2026-12-03.html")
SECOND, EPS = 10**9, 1e-8
METERS = (1, 2, 3, 5)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setup():
    old = pd.read_csv(OLD/"choices.csv")
    for name,pin in json.loads((OLD/"frozen_inputs.json").read_text()).items():
        assert sha(OLD/name)==pin
    e7 = old[old.scene=="e7"].iloc[0]
    keys = [e7.min_energy,e7.historical]
    inventory = pd.read_csv(OLD.parent/"eco_valley_donor_extension_20261203/training_inputs.csv")
    end = (pd.to_datetime(old.launch,utc=True)+pd.to_timedelta(old.horizon-START,unit="s")).max()
    jobs = inventory[pd.to_datetime(inventory.start_utc,utc=True)>=end+pd.Timedelta(days=7)].copy()
    assert jobs.start_ns.is_unique and jobs.activity_id.is_unique
    members = pd.read_csv(OLD/"members.csv").query("request == @e7.request").set_index("plan")
    with np.load(OLD/"device_curves.npz") as data:
        waves = [data[k] for k in keys]
    n = START + max(map(len,waves))
    masks=[]
    for key,w in zip(keys,waves):
        m=members.loc[key]
        assert key==digest(w) and abs(w.sum()/3600-m.device_wh)<EPS
        for uid,_,_ in json.loads(m.recipe):
            assert len(jobs) and inventory.set_index("activity_id").loc[uid,"end_ns"]<jobs.start_ns.min()
        mask=np.zeros(n,bool)
        highs=json.loads(m.platform_intervals)
        assert len(highs)==4
        for a,b in highs:
            mask[START+a:START+b]=True
        masks.append(mask)
    exclusive=[masks[0]&~masks[1],masks[1]&~masks[0]]
    assert all(max(b-a for a,b in spans(m))>=60 for m in exclusive)
    return jobs,keys,[np.pad(w,(START,n-START-len(w))) for w in waves],exclusive


class Background:
    def __init__(self,db,log):
        self.nodes={m:db.get_node(f"/building2/elec/meter{m}/table") for m in METERS}
        scopes=bounds()
        self.train={m:scopes["e7",m]["train"] for m in METERS}
        self.log=log

    def read(self,day,n,activity,lag):
        start=day.value-START*SECOND
        stop=start+n*SECOND
        channels={}
        for m,t in self.nodes.items():
            lo,hi=self.train[m]
            if not lo<=start<stop<=hi:
                return None,f"outside_training_m{m}"
            coords=t.get_where_list("(index >= left) & (index < right)",
                                    condvars={"left":np.int64(start),"right":np.int64(stop)},sort=True)
            if len(coords)!=n or coords[-1]-coords[0]!=n-1:
                return None,f"incomplete_m{m}"
            a,b=int(coords[0]),int(coords[-1])+1
            if not np.array_equal(t.read(a,b,field="index"),np.arange(start,stop,SECOND,dtype=np.int64)):
                return None,f"irregular_m{m}"
            col=list(t._v_attrs.values_block_0_kind).index(("power","active"))
            self.log.write(json.dumps(dict(activity=activity,lag=lag,meter=m,start_ns=start,
                                stop_ns=stop,rows=[a,b],train=[lo,hi],col=col))+"\n")
            self.log.flush()
            y=t.read(a,b,field="values_block_0")[:,col].astype(float)
            if not np.isfinite(y).all() or y.min()<0:
                return None,f"invalid_m{m}"
            channels[m]=y
        bg=channels[1]+channels[2]+channels[3]-channels[5]
        if bg.min()<0:
            return None,"negative_background"
        return bg,"ok"


def exposure(bg,masks):
    return [float(bg[m].max()) for m in masks]


def select():
    jobs,keys,waves,masks=setup()
    windows=[dict(plan=side,start_s=a-START,stop_s=b-START) for side,m in zip("AB",masks) for a,b in spans(m)]
    pd.DataFrame(windows).to_csv(OUT/"windows.csv",index=False)
    n=len(waves[0])
    cohort=jobs[["activity_id","start_ns","start_utc"]].assign(plan_a=keys[0],plan_b=keys[1])
    cohort.to_csv(OUT/"cohort.csv",index=False)
    daily=[]; decisions=[]
    with tables.open_file("datasets/eco.h5") as db,(OUT/"history_access.jsonl").open("w") as log:
        reader=Background(db,log)
        for r in jobs.itertuples():
            launch=pd.Timestamp(r.start_utc).tz_convert("Europe/Zurich")
            gains=[]
            for lag in range(1,8):
                day=launch-pd.DateOffset(days=lag)
                assert day.value+(n-START)*SECOND<launch.value
                bg,status=reader.read(day,n,r.activity_id,lag)
                row=dict(activity=r.activity_id,lag=lag,day=str(day),status=status)
                if bg is not None:
                    a,b=exposure(bg,masks)
                    gains.append(a-b)
                    row.update(a_window_bg=a,b_window_bg=b,diff_w=a-b)
                daily.append(row)
            g=np.asarray(gains)
            wins=int((g>EPS).sum())
            loo=min((g.sum()-g)/(len(g)-1)) if len(g)>1 else np.nan
            enough=len(g)>=4
            switch=bool(enough and wins*2>len(g) and loo>EPS)
            decisions.append(dict(activity=r.activity_id,launch=str(launch),days=len(g),history_ok=enough,
                                  lower_risk_days_b=wins,min_loo_w=loo,selected="B" if switch else "A"))
    pd.DataFrame(daily).to_csv(OUT/"daily.csv",index=False)
    pd.DataFrame(decisions).to_csv(OUT/"decisions.csv",index=False)
    pins=[DOC,Path(__file__),OLD/"choices.csv",OLD/"members.csv",OLD/"device_curves.npz",
          OUT/"cohort.csv",OUT/"windows.csv",OUT/"daily.csv",OUT/"decisions.csv"]
    (OUT/"receipt.json").write_text(json.dumps({str(p.resolve()):sha(p) for p in pins},indent=2))
    print(pd.DataFrame(decisions).groupby(["history_ok","selected"]).size())


def score():
    for name,pin in json.loads((OUT/"receipt.json").read_text()).items():
        assert sha(Path(name))==pin
    jobs,keys,(wa,wb),masks=setup()
    decisions=pd.read_csv(OUT/"decisions.csv").set_index("activity")
    assert decisions.index.tolist()==jobs.activity_id.tolist()
    diff_wh=(wb-wa).sum()/3600
    assert diff_wh>0
    rows=[]; traces={}
    with tables.open_file("datasets/eco.h5") as db,(OUT/"outcome_access.jsonl").open("w") as log:
        reader=Background(db,log)
        for r in jobs.itertuples():
            uid=r.activity_id
            d=decisions.loc[uid]
            bg,status=reader.read(pd.Timestamp(r.start_utc),len(wa),uid,0)
            row=dict(activity=uid,**d.to_dict(),outcome_status=status)
            if bg is not None:
                traces[uid]=bg
                y,z=bg+wa,bg+wb
                a,b=exposure(bg,masks)
                gain=float(y.max()-z.max())
                swap=d.selected=="B"
                row.update(a_peak_w=y.max(),b_peak_w=z.max(),a_peak_sec=int(y.argmax())-START,
                           b_peak_sec=int(z.argmax())-START,a_bg_exclusive_w=a,b_bg_exclusive_w=b,
                           b_gain_w=gain,chosen_gain_w=gain if swap else 0.,
                           added_wh=diff_wh if swap else 0.,avoided_wh=0. if swap else diff_wh)
            rows.append(row)
    res=pd.DataFrame(rows)
    res.to_csv(OUT/"results.csv",index=False)
    np.savez_compressed(OUT/"actual_curves.npz",A=wa,B=wb,**traces)
    report(res,traces,wa,wb,masks)
    print(res.to_string(index=False))


def report(res,traces,wa,wb,masks):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    base="../../runs/dsr1/"+OUT.name+"/"
    x=(np.arange(len(wa))-START)/60
    def plot(ax,r):
        bg=traces[r.activity]
        for m,c in zip(masks,["#4d98c0","#e49155"]):
            for a,b in spans(m):
                ax.axvspan(x[a],x[b-1]+1/60,color=c,alpha=.19,lw=0)
        for w,c,lab in [(bg,"#65786a","当天实测背景"),(bg+wa,"#145b83","背景＋A"),(bg+wb,"#c35b21","背景＋B")]:
            ax.plot(x,w,lw=.85,color=c,label=lab)
        ax.set(title=f"{r.activity} · 选 {r.selected} · 换 B 的整窗削峰 {r.b_gain_w:+.1f} W",
               xlabel="距启动（分钟）",ylabel="功率（W）")
        ax.legend(fontsize=8,ncol=3)
    ok=res[res.outcome_status=="ok"]
    valid=ok[ok.history_ok]
    highlights=[]
    for group in [valid[(valid.selected=="A")&(valid.b_gain_w<-EPS)],
                  valid[(valid.selected=="B")&(valid.b_gain_w>EPS)],
                  valid[(valid.selected=="A")&(valid.b_gain_w>EPS)],
                  valid[(valid.selected=="B")&(valid.b_gain_w<-EPS)]]:
        if len(group):highlights.append(group.loc[group.b_gain_w.abs().idxmax()])
    if not highlights and len(ok):highlights=[ok.iloc[0]]
    if highlights:
        fig,axs=plt.subplots(len(highlights),1,figsize=(10,2.7*len(highlights)),squeeze=False,layout="constrained")
        for ax,r in zip(axs[:,0],highlights):plot(ax,r)
        fig.savefig(OUT/"examples.png",dpi=140);plt.close(fig)
    cols=["activity","launch","days","selected","outcome_status","a_peak_w","b_peak_w","b_gain_w","chosen_gain_w","added_wh"]
    table=res.reindex(columns=cols).copy()
    table.columns=["活动","当地启动","有效历史日","选择","当天状态","A 峰 W","B 峰 W","固定换 B 削峰 W","实际选择削峰 W","多用 Wh"]
    table.loc[~res.history_ok,"选择"]="历史不足，回退 A"
    parts=['<meta charset="utf-8"><title>ECO 新启动的错峰复验</title><style>body{margin:28px auto;padding:0 1em;max-width:1100px;font:16px/1.6 system-ui}img{max-width:100%}td,th{padding:.3em}details{margin:8px 0}</style>',
           "<h1>当两套计划的加热时间不同，哪套更容易撞峰？</h1>",
           "<p>在 ECO 2 号户新的实测启动时刻重放相同的四平台请求。浅蓝和浅橙底色分别标出只有 A、只有 B 在加热的时间；线条是实测其他负载及叠加两个实测供体的模拟总表。正削峰为 A 的整窗峰值减所选计划的峰值。</p>",
           f"<p>登记 {len(res)} 次；历史足量且当天可核对 {len(valid)} 次。下表保留所有启动及缺数原因。有效日少于四天时以 A 保底，单列解释。</p>",
           table.round(2).to_html(index=False,na_rep="—",border=0)]
    if highlights:parts.append(f'<img src="{base}examples.png" alt="按判断对错展示实际背景与重放总表">')
    for r in ok.itertuples():
        fig,ax=plt.subplots(figsize=(9,3.1),layout="constrained");plot(ax,r)
        fig.savefig(OUT/(r.activity+".png"),dpi=120);plt.close(fig)
        parts.append(f'<details><summary>{r.activity} · {r.launch}</summary><img src="{base}{r.activity}.png"></details>')
    parts.append(f'<p><a href="{base}results.csv">逐次结果</a> · <a href="{base}daily.csv">逐历史日</a> · <a href="{base}windows.csv">独占窗口</a></p>')
    REPORT.write_text("\n".join(parts),encoding="utf-8")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=["select","score"])
    stage=arg.parse_args().stage
    OUT.mkdir(exist_ok=True)
    (select if stage=="select" else score)()
