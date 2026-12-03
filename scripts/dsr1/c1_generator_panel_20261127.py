"""Frozen-output family comparison, donor stitching, and a 512-bin timing audit."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np

import c1_interval_request_anchor_20261127 as anchor
from c1_frozen_interval_interface_20261127 import measurements

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT/'artifacts_local'
OUT = LOCAL/'c1_generator_panel_20261127'
BASE = LOCAL/'c1_resource_model_20261116/factorial'
GAN = LOCAL/'c1_predecessor_followup_20261116'
DTS = LOCAL/'c1_lowpower_representation_20261116/factorial'
PRE = anchor.prep.OUT
read = anchor.prep.prior.audit.load
save = anchor.prep.prior.write_once
sha = anchor.prep.bridge.sha


def stretch(wave, n):
    if len(wave) == n:
        return wave.copy()
    edges = np.linspace(0, len(wave), n+1)
    integral = np.interp(edges, np.arange(len(wave)+1), np.r_[0., np.cumsum(wave, dtype=float)])
    out = np.diff(integral) / np.diff(edges)
    assert np.isclose(out.mean(),wave.mean(), rtol=1e-8,atol=1e-8)
    return out


def summarise(rows):
    by = defaultdict(lambda:defaultdict(list))
    for row in rows:
        for name, value in row['errors'].items():
            by[name][row['activity']].append(value)
    return {k:float(np.mean([np.mean(vals) for vals in activities.values()])) for k,activities in by.items()}


def two_houses():
    package = read(BASE/'package.json')
    for path in (BASE,GAN,DTS):
        assert sha(path/'package.json')==sha(BASE/'package.json')
        assert sha(path/'arrays.npz')==package['arrays_sha256']
    receipts = {}
    for path,kind,name in [(DTS,'cvae_linear','CVAE'),(GAN,'wgan','WGAN-GP'),
                           (BASE,'ddpm','compact DDPM'),(DTS,'dts_linear','Diffusion-TS')]:
        for r in read(path/'generated/manifest.json')['rows']:
            if r['model_kind']==kind and r['step']==5000 and r['arm']=='H':
                p=path/'generated'/r['id']/'outputs.npz'
                assert sha(p)==r['output_sha256'] and r['ok']==r['registered']
                receipts[r['household'],name] = p
    assert len(receipts)==8
    rows=[]; cycles=[]; summary={}; examples={}; stitched={}; sources={}
    with np.load(BASE/'arrays.npz',allow_pickle=False) as pack:
        for house in ('U1','R1'):
            qs = [q for q in package['requests'] if q['household']==house]
            library=package['libraries'][house+'-H']['entries']
            train=set(package['houses'][house]['fit_ids'])
            assert all(v['activity_id'] in train for v in library)
            assert train.isdisjoint(q['activity_id'] for q in qs)
            feats=np.array([v['condition'][:4] for v in library])[:,[0,1,3]]
            scale=feats.std(axis=0);scale[scale==0]=1
            for q in qs:
                target=np.array(q['condition'])[ [0,1,3] ]
                eligible=[i for i,v in enumerate(library) if v['state_id']==q['state_id']]
                j=min(eligible,key=lambda i:(np.linalg.norm((feats[i]-target)/scale),library[i]['key']))
                sources[q['id']]=library[j]['key']
                stitched[q['id']]=stretch(pack[library[j]['key']],q['end']-q['start'])
            for method in ('CVAE','WGAN-GP','compact DDPM','Diffusion-TS','Stitch'):
                if method=='Stitch':
                    waves=stitched
                else:
                    with np.load(receipts[house,method],allow_pickle=False) as z:
                        waves={q['id']:z[q['id']] for q in qs}
                selected=[]
                for q in qs:
                    rid=q['id'];p=pack[rid];g=waves[rid];dt=q['step_s']
                    assert p.shape==g.shape==(q['end']-q['start'],) and np.isfinite(g).all()
                    if q['state_id'] not in ('h2','h3') or np.min(p)>=10:
                        continue
                    # Human-labelled low slot, evaluated as a whole; no internal gold boundaries here.
                    def vals(y):
                        lo,hi=np.quantile(y,[.1,.9])
                        return np.array([(np.flatnonzero(y<=lo).mean()+.5)*dt,hi-lo,(y<10).sum()*dt])
                    err=np.abs(vals(p)-vals(g))
                    selected.append(dict(house=house,method=method,request=rid,activity=q['activity_id'],
                                         errors=dict(zip(['bottom_position_s','amplitude_p90_p10_w','below10_s'],err.tolist()))))
                    if not examples.get(house) or examples[house]['request']==rid:
                        example=examples.setdefault(house,dict(request=rid,real=p,dt=dt))
                        example[method]=g
                en=[]
                for aid in sorted({q['activity_id'] for q in qs}):
                    parts=sorted([q for q in qs if q['activity_id']==aid],key=lambda q:q['start'])
                    assert parts[0]['start']==0 and all(l['end']==r['start'] for l,r in zip(parts,parts[1:]))
                    delta=sum(np.sum(waves[q['id']],dtype=float)-np.sum(pack[q['id']],dtype=float) for q in parts)
                    en.append(dict(house=house,method=method,activity=aid,errors=dict(energy_wh=abs(delta)*parts[0]['step_s']/3600)))
                rows.extend(selected);cycles.extend(en)
                summary[house+'|'+method]=dict(slots=len(selected),local_activities=len({r['activity'] for r in selected}),
                    cycles=len(en),**summarise(selected),**summarise(en))
    save(OUT/'two_house.json',dict(summary=summary,slots=rows,cycles=cycles,donors=sources,
        output_pins={k+'|'+m:sha(v) for (k,m),v in receipts.items()}))
    np.savez_compressed(OUT/'two_house_stitch.npz',**stitched)
    fig,axes=plt.subplots(2,1,figsize=(9,6.8),layout='constrained')
    for ax,(house,v) in zip(axes,examples.items()):
        for k,col in [('real','black'),('CVAE','#cc6600'),('WGAN-GP','#9653aa'),('compact DDPM','#7e8586'),('Diffusion-TS','#337dc0'),('Stitch','#198966')]:
            ax.plot((np.arange(len(v[k]))+.5)*v['dt'],v[k],color=col,label='Measured' if k=='real' else k,lw=2 if k=='real' else 1.2)
        ax.axhline(10,color='gray',ls=':',lw=.8)
        ax.set(title=v['request'],xlabel='Time in slot (s)',ylabel='Power (W)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.savefig(OUT/'paired_shapes.png',dpi=150);plt.close(fig)


def four_sources():
    packets=read(anchor.OUT/'requests_explicit.json')
    rb,_=anchor.prep.prior.fresh.helpers()
    scores={};gridrows=[];rows=[];cycles=[]; outputs={}
    for sid in rb.source_ids():
        idx=read(PRE/(sid+'.json'))
        assert sha(PRE/(sid+'.npz'))==idx['array_sha']
        seen=set(); cache={}
        for r in idx['requests']:
            rid=r['request'];aid=sid+'-'+r['donor'];pk=packets[aid];dt=pk['dt'];n=pk['n']
            parts=[]
            for slot in r['slots']:
                t=idx['train_slots'][slot['template_row']]
                uid=t['activity']
                assert uid not in idx['excluded']
                if uid not in cache:
                    cache[uid]=rb.replay_activity(sid,uid)
                w=cache[uid]
                assert w['waveform_sha256']==t['wave_sha']
                parts.append(stretch(w['power_w'][t['start']:t['end']],slot['n']))
            g=np.concatenate(parts); assert len(g)==n and np.isfinite(g).all()
            outputs[rid]=g
            if aid in seen:
                continue
            seen.add(aid)
            p=rb.replay_activity(sid,r['donor'])['power_w']
            centres=(np.arange(512)+.5)*n/512
            for q in anchor.decode(pk):
                a,b=q['start'],q['end']; cells=np.flatnonzero((centres>=a)&(centres<b))
                e=None if not len(cells) else [abs(cells[0]*n/512-a)*dt,abs((cells[-1]+1)*n/512-b)*dt]
                gridrows.append(dict(source=sid,activity=aid,key=q['key'],kind=q['kind'],bins=len(cells),edge_abs_s=e))
                if q['kind']=='dip':
                    x,y=[measurements(v,a,b,dt) for v in (p,g)]
                    rows.append(dict(source=sid,activity=aid,key=q['key'],errors={k:abs(x[k]-y[k]) for k in x if x[k] is not None}))
            cycles.append(dict(source=sid,activity=aid,errors=dict(energy_wh=abs(g.sum()-p.sum())*dt/3600)))
        group=[x for x in gridrows if x['source']==sid]
        scores[sid]=dict(stitch={**summarise([r for r in rows if r['source']==sid]),**summarise([r for r in cycles if r['source']==sid])},
            grid=dict(intervals=len(group),missing=sum(x['bins']==0 for x in group),at_most_one=sum(x['bins']<=1 for x in group),
                      max_boundary_error_s=float(np.max([x['edge_abs_s'] for x in group if x['bins']]))))
    assert len(outputs)==72 and len(gridrows)==137 and len(cycles)==40 and len(rows)==57
    np.savez_compressed(OUT/'four_source_stitch.npz',**outputs)
    save(OUT/'four_source.json',dict(summary=scores,intervals=gridrows,stitch_dips=rows,cycles=cycles))


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    save(OUT/'design.json',dict(code=sha(Path(__file__)),
        policy='No fits. Two-house H, linear watts, frozen step5000, identical package/arrays, full cycles and measured <10W in h2/h3. First qualifying slot per house for plots. Per-slot bottom-decile centroid, p90-p10 excursion, below-10 time; average within activity then between activities. Same-state nearest training donor on scaled length/mean/peak, area-mean stretched to slot, no amplitude repair. Four-source separately uses frozen nearest training slot per coarse run and previous reviewed-dip definition; fixed 512 equal phase cells, centre membership independently per interval, upper bound before type collision or VQ compression.'))
    two_houses()
    four_sources()


if __name__=='__main__':
    main()
