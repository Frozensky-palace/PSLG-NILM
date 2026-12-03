"""Predict low-valley bands from three request fields; replay the frozen slot guard."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from c1_generator_panel_20261127 import stretch
from core_edit_pool_dec03 import band
from core_edit_pool_dec03_guard import route
from measured_piece_planner import Meter
from second_realizers_dec03 import low, sha

ROOT=Path("runs/dsr1")
OLD=ROOT/"core_edit_natural24_dec03"
OUT=ROOT/"history_valley_planner_dec03"
CONFIG=Path("config/dataset_simulation/c1c_lane_c_generation_freeze_2026-11-02.json")
PLAN=ROOT/"two_stage_composition_20261202/plans.json"


def vote(values):
    if not values:
        return -1,0,False
    counts=np.bincount(values,minlength=4)
    return int(np.argmax(counts)),int(counts.max()),len(values)==5 and counts.max()>=4


def material(route_config):
    book=Path(route_config["pool"])/route_config["tag"]/("state_library_"+route_config["tag"])
    inventory=pd.read_csv(book/"state_inventory.csv").sort_values(["cycle_id","start_sample"])
    assert inventory.source_partition.eq("train").all()
    with np.load(book/"state_waveforms.npz") as npz:
        samples=npz["power_w"]
    acts={}
    for key,slots in inventory.groupby("cycle_id"):
        assert slots.start_sample.iloc[0]==0
        assert np.array_equal(slots.end_sample_exclusive.iloc[:-1],slots.start_sample.iloc[1:])
        acts[key]=np.concatenate([samples[s.waveform_offset_start:s.waveform_offset_end] for s in slots.itertuples()])
    metadata=inventory.groupby("cycle_id").agg(start=("start_unix","min"),stop=("end_unix","max")).sort_values("start")
    return acts,metadata,inventory,samples,book


def previous_ids(source,plans):
    prior=set()
    for req,p in plans.items():
        if not req.startswith(source+"-") or not p.get("realized",True):continue
        prior.update(x["activity"].split("-",1)[1] for x in p.get("pieces",[]))
        legacy=p.get("legacy_plan",{})
        if legacy and "chosen" in legacy:
            prior.add(legacy["chosen"].split("-",1)[1])
            if "shape_donor" in legacy:prior.add(legacy["shape_donor"]["activity"].split("-",1)[1])
    return prior


def main():
    OUT.mkdir(exist_ok=True)
    freeze=json.loads(CONFIG.read_text())
    plans=json.loads(PLAN.read_text())
    old_scores=pd.read_csv(OLD/"scores.csv")
    old_slots=pd.read_csv(OLD/"slots.csv")
    old_curves=np.load(OLD/"curves.npz")
    prereg=Path("docs/dataset_simulation/history_valley_planner_dec03.md")
    pins={str(f):sha(f) for f in [CONFIG,PLAN,OLD/"scores.csv",OLD/"slots.csv",OLD/"curves.npz",prereg,Path(__file__)]}
    cycle_choices=[]; slot_choices=[]; final=[]; true_slots=[]; actual={}; rendered={}
    for source in ["D1","D2","D3","D4"]:
        cfg=freeze["routes"][source+"|B"];dt=cfg["sample_seconds"];meter=Meter(dt,1000,60,60)
        acts,meta,slots,lib,book=material(cfg)
        past=Path("artifacts_local/c1_internal_condition_preflight_20261127")/(source+".json")
        for fi in [past,book/"state_inventory.csv",book/"state_waveforms.npz"]:pins[str(fi)]=sha(fi)
        audited=set(json.loads(past.read_text())["excluded"])
        excluded=audited|previous_ids(source,plans)
        targets=meta.loc[~meta.index.isin(excluded)].tail(12)
        standard=set(old_scores.loc[old_scores.source.eq(source),"activity"])
        assert len(targets)==12 and set(targets.tail(6).index)==standard
        catalog={k:(len(w),len(meter.spans(w)),meter.ending(w)[0]) for k,w in acts.items()}
        for uid,t in targets.iterrows():
            rid=source+"-"+uid;panel="original24" if uid in standard else "earlier24"
            n,count,tail=catalog[uid]; actual[rid]=(acts[uid],dt)
            pool=meta.loc[(meta.stop<t.start)&~meta.index.isin(set(targets.index)|audited)].index
            ordered=sorted(pool,key=lambda k:(abs(np.log(catalog[k][0]/n)),k))
            own=[k for k in ordered if catalog[k][1:]==(count,tail)]
            # The majority prior uses native duration bands, independent of the target waveform.
            historical=[band(low(acts[k],dt)) for k in ordered]
            common=dict(source=source,activity=uid,panel=panel,seconds=n*dt,platforms=count,tail=tail)
            cycle_choices.append(dict(**common,arm="history_prior",n=len(ordered),guess=vote(historical)[0],agreed=vote(historical)[1],confident=False,ids=""))
            chosen_waves=[]
            for arm,keys in [("duration",ordered),("three_fields",own)]:
                ids=keys[:5];ys=[stretch(acts[k],n) for k in ids]
                bands=[band(low(y,dt)) for y in ys]
                guess,agreed,conf=vote(bands)
                cycle_choices.append(dict(**common,arm=arm,n=len(ids),guess=guess,agreed=agreed,confident=conf,ids="|".join(ids)))
                if arm=="three_fields":
                    chosen_waves=ys
                    if ys:rendered[rid+"__whole_history"]=ys[0]
            if panel!="original24":continue
            baseline=old_curves[rid+"__neural"]; edges=meter.spans(acts[uid])
            assert np.array_equal(acts[uid],old_curves[rid+"__plan"])
            intervals=list(old_slots[(old_slots.source==source)&(old_slots.activity==uid)][["a","b"]].itertuples(index=False,name=None))
            earlier_ids=set(meta.loc[meta.stop<t.start].index)-standard-audited
            # Lower layer reproduces the original per-request donor pool, held fixed across arms.
            options=slots[slots.state_label.eq(0)&slots.cycle_id.isin(earlier_ids)]
            ext={name:baseline.copy() for name in ["coarse","majority","consensus"]}
            use=[]
            for a,b in intervals:
                inferred,agree,conf=vote([band(low(y[a:b],dt)) for y in chosen_waves])
                width=b-a
                cand=options[(4*options.samples>=3*width)&(4*options.samples<=5*width)]
                ordered_slots=[]
                for s in cand.itertuples():
                    w=stretch(lib[s.waveform_offset_start:s.waveform_offset_end],width)
                    delta=(abs(w[0]-baseline[a-1]) if a else 0)+(abs(w[-1]-baseline[b]) if b<len(baseline) else 0)
                    order=(delta,abs(s.samples-width),s.cycle_id,s.start_sample)
                    ordered_slots.append((order,band(low(w,dt)),w))
                ordered_slots.sort(key=lambda v:v[0])
                options_same=[entry for entry in ordered_slots if entry[1]==inferred]
                if ordered_slots:
                    use.append((a,b))
                    for name in ext:
                        filtered=(name=="majority" and inferred>=0) or (name=="consensus" and conf)
                        val=options_same[0] if filtered and options_same else ordered_slots[0]
                        ext[name][a:b]=val[2]
                slot_choices.append(dict(**common,a=a,b=b,guess=inferred,agreed=agree,confident=conf,
                                         support=len(ordered_slots),same_support=len(options_same)))
                true_slots.append((rid,a,b))
            for arm,y in ext.items():
                z,keep,protected,_=route(baseline,y,use,meter,edges,tail,"subset")
                rendered[rid+"__"+arm]=z
                final.append(dict(**common,arm=arm,accepted=len(keep),protected=protected))
            np.testing.assert_array_equal(rendered[rid+"__coarse"],old_curves[rid+"__coarse_guard"])
    predictions=pd.DataFrame(cycle_choices)
    sp=pd.DataFrame(slot_choices)
    for name,df in [("cycle_predictions",predictions),("slot_predictions",sp)]:
        file=OUT/(name+".csv");df.to_csv(file,index=False);pins[str(file)]=sha(file)
    (OUT/"pins.json").write_text(json.dumps(pins,indent=2))
    # Reveal the target low bands only after all preceding decisions.
    predictions["truth"]=[band(low(*actual[s+"-"+u])) for s,u in zip(predictions.source,predictions.activity)]
    predictions["correct"]=predictions.guess==predictions.truth
    predictions.to_csv(OUT/"cycle_scores.csv",index=False)
    sp["truth"]=[band(low(actual[rid][0][a:b],actual[rid][1])) for rid,a,b in true_slots]
    sp["correct"]=sp.guess.eq(sp.truth)
    sp.to_csv(OUT/"slot_scores.csv",index=False)
    outcomes=[]
    for key,y in rendered.items():
        rid,arm=key.split("__");source,uid=rid.split("-",1);w,dt=actual[rid];m=Meter(dt,1000,60,60)
        interval=sp[(sp.source==source)&(sp.activity==uid)]
        bands=np.array([band(low(y[r.a:r.b],dt)) for r in interval.itertuples()])
        truth=interval.truth.to_numpy()
        outcomes.append(dict(source=source,activity=uid,panel="original24" if len(interval) else ("original24" if uid in set(old_scores.loc[old_scores.source==source,"activity"]) else "earlier24"),
                             arm=arm,low_ae=abs(low(y,dt)-low(w,dt)),energy_ae=abs((y-w).sum())*dt/3600,
                             count_ok=len(m.spans(y))==len(m.spans(w)),edge_ok=m.spans(y)==m.spans(w),end_ok=m.ending(y)[0]==m.ending(w)[0],
                             slots_ok=(truth==bands).sum(),false_dip=((truth==0)&(bands>0)).sum(),miss=((truth>0)&(bands==0)).sum()))
    result=pd.DataFrame(outcomes);result.to_csv(OUT/"wave_scores.csv",index=False)
    pd.DataFrame(final).to_csv(OUT/"guard.csv",index=False)
    np.savez_compressed(OUT/"rendered.npz",**rendered)
    print(predictions.groupby(["panel","arm"]).agg(n=("activity","size"),hit=("correct","sum"),cov=("confident","sum")))
    print(result.groupby(["panel","arm"])[["low_ae","energy_ae","edge_ok","count_ok","end_ok","slots_ok"]].mean().round(2))
    print(sp.groupby("source").agg(n=("activity","size"),hit=("correct","sum"),cov=("confident","sum")))
    plot(result,actual,rendered)


def plot(outcomes,actual,rendered):
    grp=outcomes[outcomes.arm.isin(["consensus","coarse"])].pivot(index=["source","activity"],columns="arm",values="low_ae")
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    for ax,(sid,uid) in zip(axes,[(grp.coarse-grp.consensus).idxmax(),(grp.coarse-grp.consensus).idxmin()]):
        rid=sid+"-"+uid;w,dt=actual[rid];x=np.arange(len(w))*dt/60
        for y,label,color in [(w,"Measured activity","#252e2f"),(rendered[rid+"__coarse"],"Coarse donor","#d28b58"),(rendered[rid+"__consensus"],"Historical 4/5 agreement","#107a72")]:
            ax.plot(x,y,label=label,alpha=.85,lw=1,color=color)
        ax.set_yscale("symlog",linthresh=10);ax.set(title=rid,xlabel="Minutes since startup",ylabel="W")
        ax.legend(fontsize=8,ncol=3)
    fig.savefig(OUT/"curves.png",dpi=150);plt.close(fig)


if __name__=="__main__":
    main()
