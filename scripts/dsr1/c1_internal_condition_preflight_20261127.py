"""Build paired, optimizer-free CVAE inputs on frozen training partitions."""
from collections import defaultdict
from pathlib import Path
import math
import sys
import numpy as np

import c1_review_generation_bridge_20261127 as link

prior=link.prior
bridge=link.bridge
OUT=bridge.ROOT/'artifacts_local/c1_internal_condition_preflight_20261127'
BINS=16


def coverage(mask,left,right):
    # Piecewise-constant cells; exact average on equal normalized-time bins.
    part=mask[left:right]
    boundaries=np.linspace(0,len(part),BINS+1)
    integral=np.interp(boundaries,np.arange(len(part)+1),np.r_[0,np.cumsum(part)])
    return np.diff(integral)*BINS/len(part)


def hints(n,intervals):
    masks=np.zeros((2,n))
    for q in intervals:
        masks[['dip','bump'].index(q['kind']),q['start']:q['end']]=1
    return masks


def common(n,dt,mean,peak,label):
    return np.array([np.log1p(n*dt),np.log1p(mean),np.log1p(peak),label])


def nearest_plan(features,train_x,train_h):
    eligible=np.flatnonzero(train_x[:,-1]==features[-1])
    if not len(eligible):
        raise ValueError('requested coarse state absent in training bank')
    distances=np.linalg.norm(train_x[eligible,:3]-features[:3],axis=1)
    j=int(eligible[np.argmin(distances)])
    return train_h[j],j,float(distances.min())


def conditions(x,h):
    a=np.column_stack([x,np.zeros_like(h)]).astype('float32')
    b=np.column_stack([x,h]).astype('float32')
    assert np.array_equal(a[:,:4],b[:,:4]) and np.all(a[:,4:]==0) and np.isfinite(b).all()
    return a,b


def build():
    OUT.mkdir(exist_ok=True,parents=True)
    pairs=prior.audit.load(link.out/'paired.json')['links']
    reviewed={r['id'] for r in prior.audit.load(prior.audit.SNAP)['records']}
    assert len(reviewed)==44 and len({v['aid'] for v in pairs.values()})==40
    rb,inv=prior.fresh.helpers()
    freeze=prior.audit.load(link.freeze)
    prior.write_once(OUT/'design.json',dict(script=bridge.sha(Path(__file__)),paired=bridge.sha(link.out/'paired.json'),
        bundle=bridge.sha(bridge.BUNDLE),review=bridge.sha(prior.audit.SNAP),freeze=bridge.sha(link.freeze),
        exclusion='all 44 reviewed donors, same-source temporal overlap and any matching whole-wave digest',
        encoding='coarse runs shared; common log duration/mean/peak standardized on train plus state, 2 x 16 occupancy bins for automatic dips and bumps. Frozen base plus paired-relief additions; no local right-end adjustment.',
        evaluation='training-template hints selected by nearest same coarse state in standardized request duration/mean/peak; no target internal masks or human labels used. Historical request conditions are donor-derived. Matched request length unsupported by train maximum is flagged.',
        proposed_budget='seed42 4 sources x 2 arms, 2000 updates per instance, batch 32 with replacement, identical sample and random streams per source; proposal only'))
    metas={sid:rb._load(sid)['activities'] for sid in rb.source_ids()}
    withheld=[(sid,u,a) for sid,items in metas.items() for u,a in items.items() if sid+'-'+u in reviewed]
    hashes={a['power_sha256'] for _,_,a in withheld}
    def span(a):return a['start_ns'],a['start_ns']+round(a['n_cells']*a['step_s']*1e9)
    summary={}
    for sid,items in metas.items():
        route=freeze['routes'][sid+'|A'];tag=route['tag'];rp=freeze['reuse'][tag]['R']
        reqfile=bridge.ROOT/route['requests']/tag/'requests.json'
        assert bridge.sha(reqfile)==route['requests_json_sha256'] and bridge.sha(bridge.ROOT/rp['path'])==rp['sha256_file']
        rs=defaultdict(list)
        for block in inv[sid]:rs[block['cycle_id']].append(block)
        metadata=[];pool=[];forms=[];windows=[];excluded={}
        for uid,a in sorted(items.items()):
            t0,t1=span(a)
            reasons=[]
            if sid+'-'+uid in reviewed:reasons.append('review')
            if a['power_sha256'] in hashes:reasons.append('identical_wave')
            if any(s==sid and max(t0,span(x)[0])<min(t1,span(x)[1]) for s,_,x in withheld):reasons.append('time_overlap')
            if reasons:
                excluded[uid]=reasons
                continue
            act,p,_,_,r=prior.fresh.calculate(rb,inv,sid,uid)
            old=prior.fresh.layers(act,r)['subshape']
            mask=hints(len(p),old+prior.additions(p,a['step_s'],old))
            cursor=0
            for part in sorted(rs[uid],key=lambda x:int(x['start_sample'])):
                l=int(part['start_sample']);h=int(part['end_sample_exclusive'])
                assert l==cursor and l<h<=len(p);cursor=h
                w=p[l:h]
                pool.append(common(h-l,a['step_s'],w.mean(),w.max(),int(part['state_label'])))
                forms.append(np.concatenate([coverage(m,l,h) for m in mask]))
                metadata.append(dict(activity=uid,start=l,end=h,wave_sha=a['power_sha256']))
            assert cursor==len(p)
        x=np.array(pool);features=np.array(forms);center=x[:,:3].mean(axis=0);scale=x[:,:3].std(axis=0)
        x[:,:3]=(x[:,:3]-center)/np.where(scale>0,scale,1)
        train_a,train_b=conditions(x,features)
        requests=[];ex=[];eh=[]
        with np.load(bridge.ROOT/rp['path'],allow_pickle=False) as replay:
            for q in prior.audit.load(reqfile)['requests']:
                rid=q['request_id']
                if rid not in pairs:continue
                uid=q['support_activity_id']; assert pairs[rid]['aid']==sid+'-'+uid
                request_slots=[];dt=q['sample_seconds']
                for slot in q['runs']:
                    n=slot['length_samples']
                    v=common(n,dt,slot['mean_w'],slot['peak_w'],slot['state_label'])
                    v[:3]=(v[:3]-center)/np.where(scale>0,scale,1)
                    hint,j,distance=nearest_plan(v,x,features)
                    assert metadata[j]['activity'] not in excluded
                    request_slots.append(dict(row=len(ex),n=n,template_row=j,distance=distance))
                    ex.append(v);eh.append(hint)
                # Target read only after the full request encoding is built.
                real=rb.replay_activity(sid,uid)
                assert real['waveform_sha256']==pairs[rid]['sha'] and real['step_s']==dt and real['grid_start_ns']==pairs[rid]['start_ns']
                offsets=np.cumsum([0]+[s['n'] for s in request_slots])
                assert offsets[-1]==len(real['power_w'])
                pieces=[real['power_w'][l:h] for l,h in zip(offsets[:-1],offsets[1:])]
                assert np.array_equal(np.concatenate(pieces),replay[rid])
                for piece,slot in zip(pieces,q['runs']):
                    assert np.isclose(piece.mean(),slot['mean_w'],rtol=1e-6,atol=1e-5) and np.isclose(piece.max(),slot['peak_w'],rtol=1e-6,atol=1e-5)
                requests.append(dict(request=rid,donor=uid,slots=request_slots))
        qa,qb=conditions(np.array(ex),np.array(eh))
        path=OUT/(sid+'.npz');arrays=dict(train_A=train_a,train_B=train_b,request_A=qa,request_B=qb,
                    center=center,scale=scale)
        if not path.exists():np.savez_compressed(path,**arrays)
        with np.load(path) as z:assert all(np.array_equal(z[k],v) for k,v in arrays.items())
        longest=max(s['end']-s['start'] for s in metadata)
        lengths=[s['n'] for r in requests for s in r['slots']]
        supported=sum(n<=longest for n in lengths)
        prior.write_once(OUT/(sid+'.json'),dict(excluded=excluded,train_slots=metadata,requests=requests,
            array_sha=bridge.sha(path),bank_scope='source-specific, historical coarse run states',source_files=rb.manifest['sources'][sid]['files']))
        summary[sid]=dict(train_activities=len(items)-len(excluded),held_out=len(excluded),train_slots=len(x),train_nonempty=int(np.any(features>1e-7,axis=1).sum()),
            requests=len(requests),donors=len({r['donor'] for r in requests}),slots=len(qa),nonempty=int(np.any(qb[:,4:]>1e-7,axis=1).sum()),max_train_n=longest,
            max_request_n=max(lengths),slots_longer_than_train=len(lengths)-supported,condition_dim=qa.shape[1])
        print(sid,summary[sid],flush=True)
    prior.write_once(OUT/'summary.json',summary)


if __name__=='__main__':build()
