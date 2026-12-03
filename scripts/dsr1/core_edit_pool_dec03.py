"""Hold the external donor pool fixed, ablate a coarse low-duration request."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measured_piece_planner import Meter
from second_realizers_dec03 import low,runs,sha
from c1_generator_panel_20261127 import stretch

ROOT=Path("runs/dsr1")
OLD=ROOT/"second_realizers_dec03_edit"
OUT=ROOT/"core_edit_pool_dec03"
PL=ROOT/"two_stage_composition_20261202"


def band(seconds):
    return int(np.searchsorted([20,60,180],seconds,side="right"))


def valley_errors(ref,w,dt):
    deep=[(a,b) for a,b in runs(ref<10) if (b-a)*dt>=20]
    errs=[];margin=max(1,round(30/dt))
    for a,b in deep:
        def depth(y):
            flank=np.r_[y[max(0,a-margin):a],y[b:b+margin]]
            return np.median(flank)-np.quantile(y[a:b],.1)
        errs.append(abs(depth(ref)-depth(w)))
    return np.mean(errs) if errs else np.nan


def main():
    OUT.mkdir(exist_ok=True)
    f=json.loads(Path("config/dataset_simulation/c1c_lane_c_generation_freeze_2026-11-02.json").read_text())
    jobs=pd.read_csv(PL/"requests.csv").query("realized and old=='unsupported'")
    slots=pd.read_csv(OLD/"slots.csv")
    pins=json.loads((OLD/"input_pins.json").read_text())
    for ff,h in pins.items(): assert sha(Path(ff))==h
    allrows=[];scored=[];waves={};edge_rows=[]
    with np.load(OLD/"curves.npz") as prev:
        for sid,group in jobs.groupby("source"):
            route=f["routes"][sid+"|B"];tag=route["tag"];dt=route["sample_seconds"];meter=Meter(dt,1000,60,60)
            lib=Path(route["pool"])/tag/("state_library_"+tag)
            tab=pd.read_csv(lib/"state_inventory.csv")
            assert tab.source_partition.eq("train").all()
            audited=set(json.loads((Path('artifacts_local/c1_internal_condition_preflight_20261127')/(sid+'.json')).read_text())['excluded'])
            candidates=tab[tab.state_label.eq(0)&~tab.cycle_id.isin(audited)]
            assert candidates.state_scope_id.str.endswith("trough").all()
            ys=np.load(lib/"state_waveforms.npz")["power_w"]
            @lru_cache(maxsize=2048)
            def warp(a,b,n):
                return stretch(ys[a:b],n)
            for job in group.itertuples():
                rid=job.request;ref=prev[rid+'__Stitch'];cv=prev[rid+'__CVAE']
                g=slots[slots.request.eq(rid)].sort_values('slot');denied=set(g.activity)|audited
                subset=candidates[~candidates.cycle_id.isin(denied)]
                out={name:cv.copy() for name in ('coarse','with_band')}
                ss=0;cuts=[];targeted=[]
                for s in g.itertuples():
                    n=s.hi-s.lo;a,b=ss,ss+n;ss=b;cuts.append(b)
                    if s.state!=0:continue
                    targeted.append((a,b))
                    h=band(low(ref[a:b],dt));opts=[]
                    for v in subset[(subset.samples*4>=3*n)&(subset.samples*4<=5*n)].itertuples():
                        y=warp(v.waveform_offset_start,v.waveform_offset_end,n)
                        err=(abs(y[0]-cv[a-1]) if a else 0)+(abs(y[-1]-cv[b]) if b<len(cv) else 0)
                        opts.append(((err,abs(v.samples-n),v.cycle_id,v.start_sample),v,band(low(y,dt))))
                    opts.sort(key=lambda it:it[0]);same=[c for c in opts if c[2]==h]
                    rec=dict(source=sid,request=rid,slot=s.slot,a=a,b=b,target_band=h,n_candidates=len(opts),
                             n_same=len(same),n_activities=len({t[1].cycle_id for t in opts}),n_same_activity=len({t[1].cycle_id for t in same}))
                    for name,pool in [('coarse',opts),('with_band',same or opts)]:
                        if pool:
                            _,v,_=pool[0];assert v.cycle_id not in denied
                            out[name][a:b]=warp(v.waveform_offset_start,v.waveform_offset_end,n)
                            rec[name+'_donor']=v.cycle_id;rec[name+'_block']=v.start_sample
                        rec[name+'_seconds']=low(out[name][a:b],dt)
                        rec[name+'_band']=band(rec[name+'_seconds'])
                    allrows.append(rec)
                assert ss==len(ref)
                pieces={'plan':ref,'neural':cv,**out}
                for name,w in pieces.items():
                    waves[rid+'__'+name]=w
                    ed=meter.spans(w);idx=np.array(cuts[:-1])-1;exact=ed==meter.spans(ref);tail=meter.ending(w)[0]
                    if name!='plan' and len(ed)==len(meter.spans(ref)):
                        for j,(l,r) in enumerate(np.asarray(ed)-np.asarray(meter.spans(ref))):
                            edge_rows.append(dict(request=rid,arm=name,platform=j,left_err_cells=l,right_err_cells=r,dt=dt))
                    scored.append(dict(source=sid,request=rid,arm=name,n=len(w),correct_count=len(ed)==job.plateaus,
                        exact=exact,end_ok=tail==job.tail,all_ok=exact and tail==job.tail,
                        energy_wh=abs(w.sum()*dt/3600-job.planned_wh),long_s=low(w,dt),
                        long_err_s=abs(low(w,dt)-low(ref,dt)),depth_w=valley_errors(ref,w,dt),
                        max_seam_err_w=max(abs(np.diff(w)[idx]-np.diff(ref)[idx]),default=np.nan)))
                fig,(ax,bx)=plt.subplots(2,1,figsize=(9,5),layout='constrained',gridspec_kw={'height_ratios':[2,1]})
                x=np.arange(len(ref))*dt/60
                aa,bb=next(((a,b) for a,b in targeted if np.any(out['coarse'][a:b]!=out['with_band'][a:b])),targeted[0] if targeted else (0,len(ref)))
                for a,b in targeted:
                    ax.axvspan(a*dt/60,b*dt/60,color='#a6cbb5',alpha=.3)
                for name,color in [('plan','#252525'),('coarse','#c88345'),('with_band','#197976')]:
                    w=pieces[name];ax.plot(x,w,color=color,lw=.9,label=name)
                    rr=np.arange(max(0,aa-round(30/dt)),min(len(w),bb+round(30/dt)))
                    bx.plot(x[rr],w[rr],color=color,lw=1,label=name)
                ax.legend(ncol=3);ax.set(title=rid,ylabel='Watts');bx.set(xlabel='Minutes',ylabel='Watts',title='First changed trough slot, or first trough if unchanged')
                fig.savefig(OUT/(rid+'.png'),dpi=120);plt.close(fig)
            warp.cache_clear()
    d=pd.DataFrame(allrows);r=pd.DataFrame(scored)
    assert len(d)==59 and r.request.nunique()==19 and len(r)==76
    pd.DataFrame(edge_rows).to_csv(OUT/'boundary_offsets.csv',index=False)
    r.to_csv(OUT/'scores.csv',index=False);d.to_csv(OUT/'donors.csv',index=False);np.savez_compressed(OUT/'curves.npz',**waves)
    print(r.groupby('arm')[['correct_count','exact','end_ok','all_ok','energy_wh','long_err_s','depth_w','max_seam_err_w']].mean().round(3))
    print(d.groupby('source').agg(n=('slot','size'),broad=('n_candidates',lambda a:(a>0).sum()),same=('n_same',lambda a:(a>0).sum())))
    print(pd.crosstab(d.target_band,[d.coarse_band,d.with_band_band]))
    print(r.pivot(index='request',columns='arm',values='long_err_s').round(1))
    print('slot hits', (d.coarse_band==d.target_band).sum(),(d.with_band_band==d.target_band).sum())


if __name__=='__main__':main()
