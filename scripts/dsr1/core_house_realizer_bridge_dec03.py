"""Score the three saved edited-plan realizations in measured same-device backgrounds."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tables

from eco_exclusive_heat_transfer import Background, START, sha
from household_expand_dec03 import background as refit_background

ROOT=Path("runs/dsr1")
MATERIAL=ROOT/"second_realizers_dec03_edit"
OUT=ROOT/"core_house_realizer_bridge_dec03"
REG=Path("docs/dataset_simulation/core_house_realizer_bridge_dec03.md")
SOURCES={"D3":ROOT/"c1_dw_four_source_20261031/dw_refit_b15m7",
         "D4":ROOT/"c1_adapted_b_20261030/dw_eco_b2m5"}
ARMS=["Stitch","CVAE","Stitch+CVAE"]
NS=10**9


def deep_support(y,dt):
    changes=np.flatnonzero(np.diff(np.r_[False,y<10,False].astype(int))).reshape(-1,2)
    mask=np.zeros(len(y),bool)
    longest=0
    for i,j in changes:
        length=int((j-i)*dt)
        longest=max(longest,length)
        if length>=20: mask[i:j]=True
    return mask,longest


def main():
    OUT.mkdir(exist_ok=True)
    plan_file=ROOT/"two_stage_composition_20261202/plans.json"
    recipes=json.loads(plan_file.read_text())
    scores=pd.read_csv(MATERIAL/"paired.csv")
    catalog=[]; pins={}
    for sid,path in SOURCES.items():
        manifest=path/"activity_manifest.csv"
        pins[str(manifest)]=sha(manifest)
        events=pd.read_csv(manifest).sort_values("start_ns").set_index("activity_id")
        assert events.index.is_unique
        for r in scores[(scores.source==sid)&(scores.arm=="Stitch")].itertuples():
            ids={piece["activity"].split("-",1)[1] for piece in recipes[r.request]["pieces"]}
            last=int(events.loc[sorted(ids),"end_ns"].max())
            for e in events.itertuples():
                catalog.append(dict(source=sid,request=r.request,activity=e.Index,start_ns=e.start_ns,
                                    donor_end_ns=last,region=e.region_index if sid=="D3" else None,
                                    eligible=e.start_ns>last))
    jobs=pd.DataFrame(catalog)
    jobs.to_csv(OUT/"cohort.csv",index=False)
    for file in [REG,Path(__file__),MATERIAL/"curves.npz",MATERIAL/"paired.csv",plan_file,OUT/"cohort.csv"]:
        pins[str(file)]=sha(file)
    (OUT/"receipt.json").write_text(json.dumps(pins,indent=2))
    regions=json.loads((SOURCES["D3"]/"coverage.json").read_text())["region_table"]
    regions={r["region_index"]:r for r in regions}
    rows=[]; local=[]; examples={}
    with np.load(MATERIAL/"curves.npz") as data:
        for sid in SOURCES:
            eco=sid=="D4"
            dt=1 if eco else 7
            ids=sorted(jobs.loc[jobs.source==sid,"request"].unique())
            waves={k:[data[k+"__"+name] for name in ARMS] for k in ids}
            for rid,(ref,a,b) in waves.items():
                mask,length=deep_support(ref,dt)
                for arm,y in zip(ARMS,waves[rid]):
                    local.append(dict(source=sid,request=rid,arm=arm,valid_deep_s=int(mask.sum()*dt),
                                deep_mae_w=np.abs(y[mask]-ref[mask]).mean() if mask.any() else np.nan,
                                longest_abs_s=abs(deep_support(y,dt)[1]-length),
                                energy_abs_wh=abs((y-ref).sum()*dt/3600)))
            database="eco" if eco else "refit"
            with tables.open_file(f"datasets/{database}.h5") as db,(OUT/(sid+"_reads.jsonl")).open("w") as log:
                reader=Background(db,log) if eco else None
                for uid,g in jobs[(jobs.source==sid)&jobs.eligible].groupby("activity",sort=False):
                    start=int(g.start_ns.iloc[0])
                    # Longest successful full read supplies exact prefixes to shorter plans.
                    cached=None
                    for job in sorted(g.itertuples(),key=lambda j:-len(waves[j.request][0])):
                        rid=job.request
                        ys=waves[rid]; n=len(ys[0])
                        if cached is not None and len(cached)>=n:
                            bg,status=cached[:n],"ok"
                        elif eco:
                            day=pd.Timestamp(start+START*NS,tz="UTC")
                            bg,status=reader.read(day,n,uid+"__"+rid,0)
                        else:
                            r=regions[job.region]
                            window=dict(channel="building15/elec/meter7",origin=r["start_ns"],deadline=r["end_ns"])
                            bg,status=refit_background(db,window,start,n,log,[uid,rid])
                        row=dict(source=sid,request=rid,activity=uid,start_ns=start,status=status)
                        if bg is not None:
                            if cached is None or len(bg)>len(cached):cached=bg
                            totals=[bg+y for y in ys]
                            peaks=[t.max() for t in totals]
                            row.update(reference_peak_w=peaks[0],pure_error_w=abs(peaks[1]-peaks[0]),
                                       mixed_error_w=abs(peaks[2]-peaks[0]),pure_peak_w=peaks[1],mixed_peak_w=peaks[2])
                            for y,t in zip(ys,totals):
                                assert abs((t-bg).sum()-y.sum())<1e-6
                            if rid not in examples:examples[rid]=(uid,bg.copy())
                        rows.append(row)
    loc=pd.DataFrame(local);loc.to_csv(OUT/"device_metrics.csv",index=False)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"household_metrics.csv",index=False)
    np.savez_compressed(OUT/"example_backgrounds.npz",**{r:bg for r,(uid,bg) in examples.items()})
    summary=[]
    for (s,r),gg in jobs.groupby(["source","request"]):
        g=df[(df.request==r)&(df.status=="ok")]
        d=g.pure_error_w-g.mixed_error_w
        summary.append(dict(source=s,request=r,eligible=gg.eligible.sum(),ok=len(g),
                            peak_mae_pure=g.pure_error_w.mean(),peak_mae_mixed=g.mixed_error_w.mean(),
                            better=sum(d>1e-8),tied=sum(abs(d)<=1e-8),worse=sum(d< -1e-8),
                            example=examples[r][0] if r in examples else None))
    roll=pd.DataFrame(summary);roll.to_csv(OUT/"summary.csv",index=False)
    print(roll.round(2).to_string(index=False))
    draw(examples,roll)


def draw(examples,roll):
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    if not examples:return
    usable=roll[roll.ok>0].groupby("source",sort=False).first()
    fig,axes=plt.subplots(len(usable),2,figsize=(12,3.1*len(usable)),squeeze=False,layout="constrained")
    with np.load(MATERIAL/"curves.npz") as data:
        for (source,r),(ax,bx) in zip(usable.iterrows(),axes):
            uid,bg=examples[r.request]
            dt=7 if source=="D3" else 1
            x=np.arange(len(bg))*dt/60
            colors=["#333333","#bf663b","#117f80"]
            labels=["真实片段计划","CVAE","深谷真实＋CVAE"]
            ys=[data[r.request+"__"+k] for k in ARMS]
            ax.plot(x,bg,color="#a5aba0",lw=.7,label="同户实测背景")
            mask,_=deep_support(ys[0],dt)
            for idx,(y,c,label) in enumerate(zip(ys,colors,labels)):
                ax.plot(x,bg+y,color=c,lw=.8,alpha=.8,label=label)
                bx.plot(x,y,color=c,lw=.9,alpha=.8,label=label)
            bx.fill_between(x,0,1,where=mask,transform=bx.get_xaxis_transform(),color="#d5cf6b",alpha=.2)
            bx.set_ylim(-2,100)
            ax.set(title=f"{r.request} · {uid}",xlabel="启动后（分钟）",ylabel="模拟总表（W）")
            bx.set(title="相同周期的设备低功率细节",xlabel="启动后（分钟）",ylabel="设备（W，局部纵轴）")
            ax.legend(fontsize=7,ncol=2)
    fig.savefig(OUT/"bridge_examples.png",dpi=145);plt.close(fig)


if __name__=="__main__":main()
