"""Source-blind routing of existing suggestions. Never moves or deletes a cut."""
from copy import deepcopy
import numpy as np

PARAMETERS=dict(near_boundary_s=30,background_s=30,inner_max_s=30,inner_fraction=1/3,
    evidence_floor_w=3,evidence_amplitude_fraction=.1,evidence_noise_multiplier=2,
    nested_coverage=.8,nested_duration_ratio=1.5)
CATEGORIES=['missing_interval_candidate','boundary_alternative','internal_morphology']

def classify(power,step_s,base_cuts,intervals,prefixes):
    p=np.asarray(power,float);dt=float(step_s);cuts=list(base_cuts)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any() or not np.isfinite(dt) or dt<=0:
        raise ValueError('invalid waveform')
    if cuts!=sorted(set(cuts)) or any(not 0<x<len(p) for x in cuts):raise ValueError('invalid cuts')
    width=max(1,int(np.ceil(30/dt)));rows=[]
    for q in intervals:
        e=q['original'];a,b=int(e['start']),int(e['end'])
        if not 0<a<b<len(p) or e['kind'] not in ['dip','bump']:raise ValueError('invalid interval')
        inside=max(1,min(width,int(np.floor((b-a)/3))))
        evidence=None
        threshold=max(3.,.1*float(e['amplitude_w']),2*float(e['noise_w']))
        if a>=width and b+width<=len(p):
            left=float(np.median(p[a-width:a]));right=float(np.median(p[b:b+width]))
            quantile=.25 if e['kind']=='dip' else .75;sign=-1 if e['kind']=='dip' else 1
            inner_left=float(np.quantile(p[a:a+inside],quantile));inner_right=float(np.quantile(p[b-inside:b],quantile))
            dl=sign*(inner_left-left);dr=sign*(inner_right-right)
            evidence=dict(left_background_w=left,right_background_w=right,inner_left_w=inner_left,
                inner_right_w=inner_right,left_signed_change_w=dl,right_signed_change_w=dr,
                threshold_w=threshold,pass_pair=dl>=threshold and dr>=threshold)
        distance=[min(abs(x-c)*dt for c in cuts) if cuts else None for x in [a,b]]
        rows.append(dict(id=q['id'],original=deepcopy(q),start=a,end=b,distance_to_N_s=distance,
            near_N=[d is not None and d<=30 for d in distance],evidence=evidence,containing_intervals=[]))
    for r in rows:
        for outer in rows:
            if r is outer or not outer['evidence'] or not outer['evidence']['pass_pair']:continue
            length=r['end']-r['start'];other=outer['end']-outer['start']
            overlap=max(0,min(r['end'],outer['end'])-max(r['start'],outer['start']))
            if other>=1.5*length and overlap>=.8*length:r['containing_intervals'].append(outer['id'])
        if all(r['near_N']):
            cat='boundary_alternative';reason='both_ends_near_existing_cuts'
        elif not r['evidence'] or not r['evidence']['pass_pair']:
            cat='internal_morphology';reason='paired_edge_evidence_insufficient'
        elif r['containing_intervals']:
            cat='internal_morphology';reason='nested_in_larger_supported_interval'
        else:
            cat='missing_interval_candidate';reason='paired_edges_supported_and_at_least_one_end_missing'
        r.update(category=cat,reason=reason,accepted=False)
    missing_points=sorted({x for r in rows if r['category']=='missing_interval_candidate'
        for x,near in zip([r['start'],r['end']],r['near_N']) if not near})
    pref=[]
    for i,q in enumerate(prefixes):
        if not 0<q['new']<q['old']<len(p) or q['old'] not in cuts:raise ValueError('prefix identity')
        pref.append(dict(index=i,original=deepcopy(q),category='boundary_alternative',
                         reason='frozen_prefix_expansion_not_complete_interval',accepted=False))
    probes=dict(N=cuts,M=sorted(set(cuts)|set(missing_points)),
        MP=sorted(set(cuts)|set(missing_points)|{q['new'] for q in prefixes}))
    assert all(set(cuts)<=set(probes[a]) for a in probes)
    return dict(intervals=rows,prefixes=pref,new_missing_points=missing_points,probes=probes,resource_updated=False)

def selftest():
    def item(a,b,kind='dip',amp=100,name='q'):
        return dict(id=name,original=dict(start=a,end=b,kind=kind,amplitude_w=amp,noise_w=0),accepted=False)
    p=np.ones(600)*100;p[100:400]=0;full=item(100,400)
    tests=[]
    def check(name,truth):assert truth,name;tests.append(name)
    r=classify(p,1,[],[full],[])
    check('complete missing interval',r['intervals'][0]['category']=='missing_interval_candidate')
    check('paired new points',r['new_missing_points']==[100,400])
    r=classify(p,1,[101,399],[full],[])
    check('nearby ends position alternative',r['intervals'][0]['category']=='boundary_alternative')
    check('never snaps old point',r['probes']['MP']==[101,399])
    r=classify(p,1,[100],[full],[])
    check('one missing end only',r['new_missing_points']==[400])
    check('keeps existing matched end',r['probes']['M']==[100,400])
    r=classify(np.ones(600)*100,1,[],[full],[])
    check('flat not new segment',r['intervals'][0]['category']=='internal_morphology')
    p[200:260]=50
    r=classify(p,1,[],[full,item(200,260,'bump',50,'nested')],[])
    check('nested shape not promoted',r['intervals'][1]['category']=='internal_morphology')
    check('outer retained',r['intervals'][0]['category']=='missing_interval_candidate')
    r=classify(p,1,[140],[full],[dict(new=100,old=140)])
    check('prefix separately position alternative',r['prefixes'][0]['category']=='boundary_alternative')
    check('prefix cannot move old cut',140 in r['probes']['MP'] and 100 in r['probes']['MP'])
    p=np.ones(120)*100;p[20:80]=0
    r=classify(p,5,[],[item(20,80)],[])
    check('native five second geometry',r['new_missing_points']==[20,80])
    q=item(100,400);before=deepcopy(q)
    classify(np.ones(600)*100,1,[],[q],[])
    check('input immutable',q==before)
    r=classify(np.ones(20),1,[],[],[])
    check('empty safe',r['probes']['MP']==[])
    for name,arr,dt in [('nonfinite',np.array([1,np.nan]),1),('negative',np.array([1,-1]),1),('bad step',np.ones(4),0)]:
        try:classify(arr,dt,[],[],[])
        except ValueError:tests.append(name)
        else:raise AssertionError(name)
    return tests

if __name__=='__main__':print(selftest())
