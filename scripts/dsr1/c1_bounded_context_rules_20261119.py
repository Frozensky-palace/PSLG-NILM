"""Stop external background at sustained large transitions; preserve all cuts."""
from copy import deepcopy
import numpy as np
import c1_whole_valley_rules_20261119 as OLD

PARAMETERS=dict(OLD.PARAMETERS,transition_floor_w=50,transition_noise_multiplier=6,
 transition_ratio=2,persistence_s=10,persistence_fraction=.8)

def bounded_context(p,dt,a,b,noise):
    width=int(np.ceil(90/dt));k=max(1,int(np.ceil(10/dt)))
    def scan(lo,hi,side):
        barriers=[];floor=max(50.,6*float(noise))
        for c in range(lo+1,hi):
            x,y=float(p[c-1]),float(p[c]);sign=1 if y>x else -1
            if abs(y-x)<floor or max(x,y)<2*max(min(x,y),1.):continue
            left=p[max(lo,c-k):c];right=p[c:min(hi,c+k)]
            l=float(np.median(left));r=float(np.median(right));mid=(l+r)/2
            if sign*(r-l)<floor or max(l,r)<2*max(min(l,r),1.):continue
            lf=float(np.mean(left<=mid if sign>0 else left>=mid))
            rf=float(np.mean(right>=mid if sign>0 else right<=mid))
            if min(lf,rf)<.8:continue
            barriers.append(dict(cell=c,left_median_w=l,right_median_w=r,left_support=lf,right_support=rf,
              left_samples=len(left),right_samples=len(right),direction='up' if sign>0 else 'down'))
        stop=max((x['cell'] for x in barriers),default=lo) if side=='left' else min((x['cell'] for x in barriers),default=hi)
        start,end=(stop,hi) if side=='left' else (lo,stop)
        return dict(original_start=lo,original_end=hi,start=start,end=end,duration_s=(end-start)*dt,
          clipped=start!=lo or end!=hi,barriers=barriers,
          nearest_barrier=next((x for x in barriers if x['cell']==stop),None))
    return dict(left=scan(max(0,a-width),a,'left'),right=scan(b,min(len(p),b+width),'right'))

def evidence(power,dt,a,b,amplitude,noise):
    p=np.asarray(power,float);dt=float(dt)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or not np.isfinite(dt) or dt<=0 or not 0<a<b<len(p):raise ValueError('invalid input')
    context=bounded_context(p,dt,a,b,noise);minimum=int(np.ceil(30/dt))
    before=p[context['left']['start']:context['left']['end']];after=p[context['right']['start']:context['right']['end']]
    if min(len(before),len(after))<minimum:
        return dict(supported=False,decision='pending_context',reasons=['insufficient_bounded_context'],context=context,
          left_background_w=float(np.median(before)) if len(before) else None,
          right_background_w=float(np.median(after)) if len(after) else None)
    left=float(np.median(before));right=float(np.median(after));background=min(left,right)
    threshold=max(3.,.1*float(amplitude),2*float(noise));agreement=max(15.,.25*max(abs(left),abs(right)))
    inner=p[a:b];low=inner<=background-threshold;fraction=float(np.mean(low));filled=low.copy()
    for x,y in OLD.runs(~low):
        if x>0 and y<len(low) and (y-x)*dt<=10:filled[x:y]=True
    rr=OLD.runs(filled);length=len(inner);span=length*dt;maxrun=max((y-x for x,y in rr),default=0)*dt
    gap=max(((rr[i+1][0]-rr[i][1])*dt for i in range(len(rr)-1)),default=0.)
    lead=rr[0][0]*dt if rr else span;tail=(length-rr[-1][1])*dt if rr else span
    reasons=[]
    if abs(left-right)>agreement:reasons.append('outside_background_disagreement')
    if fraction<.5:reasons.append('insufficient_low_occupancy')
    if maxrun<span*.5:reasons.append('no_dominant_continuous_valley')
    if gap>max(20.,.2*span):reasons.append('separated_valleys_with_internal_high_gap')
    if max(lead,tail)>max(30.,.35*span):reasons.append('low_core_not_spanning_candidate')
    return dict(supported=not reasons,decision='supported' if not reasons else 'unsupported',reasons=reasons,context=context,
      left_background_w=left,right_background_w=right,background_agreement_limit_w=agreement,
      low_threshold_w=background-threshold,depth_requirement_w=threshold,low_fraction=fraction,
      largest_low_run_s=maxrun,internal_high_gap_s=gap,leading_nonlow_s=lead,trailing_nonlow_s=tail,span_s=span,
      low_runs_core_cells=[[a+x,a+y] for x,y in rr])

def classify(power,step_s,base_cuts,intervals,prefixes):
    r=OLD.classify(power,step_s,base_cuts,intervals,prefixes)
    for q in r['intervals']:
        q['old_category']=q['category'];q['old_reason']=q['reason'];q['unbounded_valley']=deepcopy(q['whole_valley'])
        e=q['original']['original']
        if e['kind']=='dip':
            q['whole_valley']=evidence(power,step_s,q['start'],q['end'],e['amplitude_w'],e['noise_w'])
            q['supported_pair']=q['whole_valley']['supported']
    for q in r['intervals']:
        q['containing_intervals']=[]
        for outer in r['intervals']:
            if q is outer or not outer['supported_pair']:continue
            length=q['end']-q['start'];other=outer['end']-outer['start']
            overlap=max(0,min(q['end'],outer['end'])-max(q['start'],outer['start']))
            if other>=1.5*length and overlap>=.8*length:q['containing_intervals'].append(outer['id'])
        pending=q['whole_valley'] and q['whole_valley']['decision']=='pending_context'
        if all(q['near_N']):cat,reason='boundary_alternative','both_ends_near_existing_cuts'
        elif pending:cat,reason='context_pending','insufficient_context_not_negative'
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
    def ok(name,value):assert value,name;checks.append(name)
    p=np.ones(700)*100;p[200:400]=10
    def ev(p):return evidence(p,1,200,400,100,0)
    plain=ev(p);old=OLD.evidence(p,1,200,400,100,0)
    ok('no barrier equals previous evidence',all(plain[k]==v for k,v in old.items()))
    p[440:]=2000;r=ev(p)
    ok('right background stops before high platform',r['context']['right']['end']==440 and r['right_background_w']==100)
    ok('adequate clipped context rescues valley',r['supported'])
    p[:160]=2000;r=ev(p)
    ok('left context stops after high platform',r['context']['left']['start']==160 and r['supported'])
    p=np.ones(700)*100;p[200:400]=10;p[420:]=2000
    ok('short context becomes pending',ev(p)['decision']=='pending_context')
    q=dict(id='x',original=dict(start=200,end=400,kind='dip',amplitude_w=100,noise_w=0))
    r=classify(p,1,[],[q],[])
    ok('pending has explicit route',r['intervals'][0]['category']=='context_pending')
    ok('pending not automatically inserted',r['probes']['MP']==[])
    p=np.ones(700)*100;p[200:400]=10;p[440]=2000
    ok('one point spike does not truncate context',not ev(p)['context']['right']['clipped'])
    p=np.ones(700)*100;p[200:260]=120;p[260:400]=10
    ok('slow entry remains supported',ev(p)['supported'])
    p=np.ones(700)*100;p[150:200]=10;p[350:400]=10
    ok('cross fragment remains unsupported',not ev(p)['supported'])
    p=np.ones(700)*100;p[200:260]=10;p[340:400]=10
    ok('internal high bridge remains rejected',not ev(p)['supported'])
    p=np.ones(700)*100;p[200:400]=10;r=classify(p,1,[201,399],[q],[])
    ok('position alternatives separate',r['intervals'][0]['category']=='boundary_alternative')
    ok('old cuts unchanged',r['probes']['MP']==[201,399])
    ok('original interval unchanged',r['intervals'][0]['original']==q)
    p=np.ones(140)*100;p[40:80]=10;p[88:]=2000
    ok('five second grid',evidence(p,5,40,80,100,0)['context']['right']['end']==88)
    ok('source edge is pending',evidence(p,5,2,10,100,0)['decision']=='pending_context')
    for name,arr,dt in [('nan',np.array([1,np.nan,1]),1),('negative',np.array([1,-1,1]),1),('step',np.ones(4),0)]:
        try:evidence(arr,dt,1,2,100,0)
        except ValueError:checks.append(name)
        else:raise AssertionError(name)
    return checks

if __name__=='__main__':print(selftest())
