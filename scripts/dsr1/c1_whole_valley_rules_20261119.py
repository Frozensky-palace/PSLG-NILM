"""Whole-interval valley evidence. No human input, new discovery, or cut movement."""
from copy import deepcopy
import numpy as np
import c1_interval_router_20261119 as OLD

PARAMETERS=dict(context_s=90,min_context_s=30,background_difference_floor_w=15,
 background_difference_fraction=.25,evidence_floor_w=3,amplitude_fraction=.1,
 noise_multiplier=2,low_fraction_min=.5,short_gap_s=10,largest_run_fraction_min=.5,
 internal_high_gap_s=20,internal_high_gap_fraction=.2,edge_grace_s=30,edge_grace_fraction=.35)

def runs(mask):
    x=np.asarray(mask,bool);diff=np.diff(np.r_[False,x,False].astype(int))
    return [(int(a),int(b)) for a,b in zip(np.flatnonzero(diff==1),np.flatnonzero(diff==-1))]

def evidence(power,dt,a,b,amplitude,noise):
    p=np.asarray(power,float);n=len(p);dt=float(dt)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or dt<=0 or not np.isfinite(dt) or not 0<a<b<n:
        raise ValueError('invalid input')
    width=int(np.ceil(90/dt));minimum=int(np.ceil(30/dt))
    before=p[max(0,a-width):a];after=p[b:min(n,b+width)]
    if len(before)<minimum or len(after)<minimum:return dict(supported=False,reasons=['insufficient_context'])
    left=float(np.median(before));right=float(np.median(after));background=min(left,right)
    threshold=max(3.,.1*float(amplitude),2*float(noise))
    agreement=max(15.,.25*max(abs(left),abs(right)))
    inner=p[a:b];low=inner<=background-threshold;fraction=float(np.mean(low));filled=low.copy()
    for x,y in runs(~low):
        if x>0 and y<len(low) and (y-x)*dt<=10:filled[x:y]=True
    rr=runs(filled);length=len(inner);span=length*dt
    maxrun=max((y-x for x,y in rr),default=0)*dt
    gap=max(((rr[i+1][0]-rr[i][1])*dt for i in range(len(rr)-1)),default=0.)
    lead=rr[0][0]*dt if rr else span;tail=(length-rr[-1][1])*dt if rr else span
    reasons=[]
    if abs(left-right)>agreement:reasons.append('outside_background_disagreement')
    if fraction<.5:reasons.append('insufficient_low_occupancy')
    if maxrun<span*.5:reasons.append('no_dominant_continuous_valley')
    if gap>max(20.,.2*span):reasons.append('separated_valleys_with_internal_high_gap')
    if max(lead,tail)>max(30.,.35*span):reasons.append('low_core_not_spanning_candidate')
    return dict(supported=not reasons,reasons=reasons,left_background_w=left,right_background_w=right,
      background_agreement_limit_w=agreement,low_threshold_w=background-threshold,depth_requirement_w=threshold,
      low_fraction=fraction,largest_low_run_s=maxrun,internal_high_gap_s=gap,leading_nonlow_s=lead,
      trailing_nonlow_s=tail,span_s=span,low_runs_core_cells=[[a+x,a+y] for x,y in rr])

def classify(power,step_s,base_cuts,intervals,prefixes):
    r=OLD.classify(power,step_s,base_cuts,intervals,prefixes)
    for q in r['intervals']:
        q['old_category']=q['category'];q['old_reason']=q['reason'];q['old_edge_evidence']=deepcopy(q['evidence'])
        e=q['original']['original'];q['whole_valley']=None
        if e['kind']=='dip':
            q['whole_valley']=evidence(power,step_s,q['start'],q['end'],e['amplitude_w'],e['noise_w'])
            q['supported_pair']=q['whole_valley']['supported']
        else:q['supported_pair']=bool(q['evidence'] and q['evidence']['pass_pair'])
    for q in r['intervals']:
        q['containing_intervals']=[]
        for outer in r['intervals']:
            if outer is q or not outer['supported_pair']:continue
            length=q['end']-q['start'];other=outer['end']-outer['start']
            overlap=max(0,min(q['end'],outer['end'])-max(q['start'],outer['start']))
            if other>=1.5*length and overlap>=.8*length:q['containing_intervals'].append(outer['id'])
        if all(q['near_N']):cat,reason='boundary_alternative','both_ends_near_existing_cuts'
        elif not q['supported_pair']:cat,reason='internal_morphology','whole_valley_unsupported' if q['whole_valley'] else 'paired_edge_evidence_insufficient'
        elif q['containing_intervals']:cat,reason='internal_morphology','nested_in_larger_supported_interval'
        else:cat,reason='missing_interval_candidate','whole_interval_supported_and_at_least_one_end_missing'
        q.update(category=cat,reason=reason,accepted=False)
    points=sorted({x for q in r['intervals'] if q['category']=='missing_interval_candidate' for x,near in zip([q['start'],q['end']],q['near_N']) if not near})
    r['new_missing_points']=points;r['probes']=dict(N=list(base_cuts),M=sorted(set(base_cuts)|set(points)),
        MP=sorted(set(base_cuts)|set(points)|{q['new'] for q in prefixes}))
    return r

def selftest():
    checks=[]
    def ok(name,cond):assert cond,name;checks.append(name)
    def ev(p,a=200,b=400):return evidence(p,1,a,b,100,0)
    p=np.ones(700)*100;p[200:400]=10
    ok('rectangular valley',ev(p)['supported'])
    p[200:260]=120
    ok('entry overshoot tolerated',ev(p)['supported'])
    q=dict(id='x',original=dict(start=200,end=400,kind='dip',amplitude_w=100,noise_w=0))
    old=OLD.classify(p,1,[],[q],[]);new=classify(p,1,[],[q],[])
    ok('old local gate rejects overshoot',old['intervals'][0]['category']=='internal_morphology')
    ok('whole gate rescues complete overshoot',new['intervals'][0]['category']=='missing_interval_candidate')
    p=np.ones(700)*100;p[150:200]=10;p[350:400]=10
    ok('cross fragment end to end rejected',not ev(p)['supported'])
    p=np.ones(700)*100;p[200:260]=10;p[340:400]=10
    ok('two valleys split by long high bridge rejected',not ev(p)['supported'])
    p=np.ones(700)*100;p[200:400]=10;p[290:295]=100
    ok('brief internal spike tolerated',ev(p)['supported'])
    p=np.ones(700)*100
    ok('flat background rejected',not ev(p)['supported'])
    p[200:400]=10;p[400:490]=200
    ok('unequal exterior backgrounds rejected',not ev(p)['supported'])
    p=np.ones(700)*100;p[200:400]=10
    before=deepcopy(q);r=classify(p,1,[201,399],[q],[])
    ok('position alternatives remain separate',r['intervals'][0]['category']=='boundary_alternative')
    ok('old cuts never move',r['probes']['MP']==[201,399])
    ok('proposal unchanged',q==before)
    ok('missing context uncertain',not evidence(p,1,10,40,100,0)['supported'])
    p=np.ones(140)*100;p[40:80]=10
    ok('native five second grid',evidence(p,5,40,80,100,0)['supported'])
    for name,arr,dt in [('nonfinite',np.array([1,np.nan,1]),1),('negative',np.array([1,-1,1]),1),('step',np.ones(4),0)]:
        try:evidence(arr,dt,1,2,100,0)
        except ValueError:checks.append(name)
        else:raise AssertionError(name)
    return checks

if __name__=='__main__':print(selftest())
