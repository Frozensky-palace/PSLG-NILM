"""Candidate-only waveform rules. No reference labels, source IDs or fitting."""
import numpy as np
from scipy.ndimage import grey_closing, grey_opening, median_filter

PARAMS = dict(context_s=30, excursion_window_s=360, min_duration_s=20,
              max_duration_s=360, bridge_s=10, snap_s=30, prefix_s=90,
              low_region_ceiling_w=500, noise_multiplier=4,
              strong_floor_w=10, strong_relative=0.12,
              flat_context_s=60, flat_range_w=5, flat_median_w=3,
              flat_step_w=3, protected_old_tolerance_cells=1)

def runs(mask):
    d=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(d==1).tolist(),np.flatnonzero(d==-1).tolist()))

def odd(seconds,dt):
    n=max(1,int(round(seconds/dt)))
    return n if n%2 else n+1

def propose(power,step_s,segments,old_cuts):
    p=np.asarray(power,dtype=float);n=len(p);dt=float(step_s)
    if p.ndim!=1 or n<1 or not np.isfinite(p).all() or (p<0).any() or not np.isfinite(dt) or dt<=0:
        raise ValueError('invalid waveform/grid')
    labels=np.empty(n,dtype='<U16');cursor=0
    for s in segments:
        a,b=int(s['start']),int(s['end'])
        if a!=cursor or not a<b<=n:raise ValueError('invalid partition')
        labels[a:b]=s['state_id'];cursor=b
    if cursor!=n:raise ValueError('incomplete partition')
    cuts=(np.flatnonzero(labels[1:]!=labels[:-1])+1).tolist()
    # These anchors are chosen without human answers. All old-library cuts count,
    # including its errors; this is deliberately conservative, not an accuracy claim.
    protected={c for c in cuts if any(abs(c-o)<=1 for o in old_cuts)
               or 'h1' in (labels[c-1],labels[c])}
    w=max(2,int(np.ceil(30/dt)));flatw=max(2,int(np.ceil(60/dt)))
    smooth=median_filter(p,size=odd(5,dt),mode='nearest')
    noise=float(1.4826*np.median(np.abs(np.diff(smooth)-np.median(np.diff(smooth))))/np.sqrt(2)) if n>1 else 0.
    candidates=[]
    for kind,base,sign in [('dip',grey_closing(smooth,size=odd(360,dt),mode='nearest'),-1),
                           ('bump',grey_opening(smooth,size=odd(360,dt),mode='nearest'),1)]:
        residual=sign*(smooth-base)
        strong=residual>np.maximum(np.maximum(10.,.12*np.maximum(base,1)),4*noise)
        for a,b in runs(~strong):
            if a>0 and b<n and (b-a)*dt<=10:strong[a:b]=True
        weak=residual>np.maximum(np.maximum(3.,.05*np.maximum(base,1)),2*noise)
        for a,b in runs(strong):
            if (b-a)*dt<20:continue
            while a>0 and weak[a-1]:a-=1
            while b<n and weak[b]:b+=1
            if not 20<=(b-a)*dt<=360 or a<w or b+w>n:continue
            left=smooth[a-w:a];right=smooth[b:b+w]
            bg=float((np.median(left)+np.median(right))/2)
            if abs(float(np.median(left)-np.median(right)))>max(10.,.15*max(bg,1)):continue
            if float(np.max(p[a-w:b+w]))>=500:continue
            amp=float(np.max(sign*(smooth[a:b]-bg)))
            if amp<max(10.,.12*max(bg,1),4*noise):continue
            # A low dip can be preceded by a short positive overshoot. Include
            # that departure only if it is contiguous with the dip, not a new label.
            if kind=='dip':
                q=a
                while q>max(w,a-w) and smooth[q-1]>bg+max(3.,2*noise):q-=1
                a=q
            candidates.append(dict(start=int(a),end=int(b),kind=kind,amplitude_w=amp,
                                   background_w=bg,noise_w=noise))
    # Exact duplicates from bridged strong runs are removed; nested dip/bump
    # candidates remain visible in the sidecar, rather than being silently hidden.
    candidates=list({(e['start'],e['end'],e['kind']):e for e in candidates}.values())
    candidates.sort(key=lambda e:(e['start'],e['end'],e['kind']))
    prefix=[]
    reach=max(1,int(np.floor(90/dt)))
    for c in cuts:
        if c in protected or labels[c-1]!='h0' or labels[c] not in ('h2','h3'):continue
        if c-reach-w<0 or c+w>n:continue
        bg=float(np.median(smooth[c-reach-w:c-reach]));low=float(np.median(smooth[c:c+w]))
        if not 0<bg<500 or bg-low<max(10.,.2*bg,4*noise):continue
        threshold=low+.8*(bg-low)
        q=c
        while q>c-reach and smooth[q-1]<threshold:q-=1
        if q==c-reach or (c-q)*dt<10 or q<w:continue
        if np.median(smooth[q-w:q])<threshold:continue
        if np.max(p[q-w:c+w])>=500:continue
        if any(q<=a<=c for a in protected):continue
        prefix.append(dict(old=c,new=q,kind='low_prefix',background_w=bg,low_w=low))
    removable=[]
    for c in cuts:
        if c in protected or {labels[c-1],labels[c]}!={'h2','h3'}:continue
        if c<flatw or c+flatw>n:continue
        q=p[c-flatw:c+flatw];a=p[c-flatw:c];b=p[c:c+flatw]
        if (float(q.max())<500 and float(q.max()-q.min())<5
            and abs(float(np.median(a)-np.median(b)))<3
            and float(np.max(np.abs(np.diff(q))))<3):
            removable.append(dict(cut=c,range_w=float(q.max()-q.min()),
                                   median_difference_w=abs(float(np.median(a)-np.median(b)))))
    def combine(clean):
        result=set(cuts);edits=[]
        if clean:
            for e in removable:result.remove(e['cut']);edits.append(dict(kind='flat_remove',**e))
        for e in prefix:
            if e['old'] in result and not any(abs(e['new']-x)<=1 for x in result if x!=e['old']):
                result.remove(e['old']);result.add(e['new']);edits.append(e.copy())
        for e in candidates:
            endpoints=[];actions=[]
            for x in (e['start'],e['end']):
                nearby=sorted([c for c in result if abs(c-x)*dt<=30],key=lambda c:(abs(c-x),c))
                if nearby:
                    c=nearby[0]
                    if c in protected:endpoints.append(c)
                    else:endpoints.append(x);actions.append(('move',c,x))
                else:endpoints.append(x);actions.append(('add',None,x))
            if endpoints[0]>=endpoints[1] or (endpoints[1]-endpoints[0])*dt<20:continue
            # Reject merging two existing boundaries or crossing a protected cut.
            if any(op=='move' and any(min(c,x)<z<max(c,x) for z in result) for op,c,x in actions):continue
            if len({c for op,c,x in actions if c is not None})!=sum(c is not None for op,c,x in actions):continue
            for op,c,x in actions:
                if c is not None:result.discard(c)
                result.add(x);edits.append(dict(kind='pair_'+op,old=c,new=x,envelope=e))
        assert protected<=result
        return sorted(result),edits
    paired,pe=combine(False);combined,ce=combine(True)
    clean=sorted(set(cuts)-{e['cut'] for e in removable})
    return dict(cuts=dict(N=cuts,P=paired,F=clean,PF=combined),protected=sorted(protected),
                candidates=candidates,prefix=prefix,flat=removable,edits=dict(P=pe,PF=ce))

def selftest():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    def seg(n,label='h0'):return [dict(start=0,end=n,state_id=label)]
    p=np.full(400,150.);p[150:250]=60
    r=propose(p,1,seg(400),[])
    check('dip endpoints paired',any(e['start']==150 and e['end']==250 for e in r['candidates']))
    p=np.full(400,30.);p[150:210]=100
    check('positive bump paired',any(e['start']==150 and e['end']==210 for e in propose(p,1,seg(400),[])['candidates']))
    check('flat no fabricated envelope',not propose(np.ones(400)*2,1,seg(400),[])['candidates'])
    ss=[dict(start=0,end=200,state_id='h2'),dict(start=200,end=400,state_id='h3')]
    check('flat split removed',propose(np.ones(400)*2,1,ss,[])['cuts']['F']==[])
    check('old anchor protected',propose(np.ones(400)*2,1,ss,[200])['cuts']['PF']==[200])
    p=np.ones(400)*2;p[195]=30
    check('single sample real spike protected from pruning',propose(p,1,ss,[])['cuts']['F']==[200])
    p=np.ones(400)*150;p[150:]=60
    check('nonreturning step not full envelope',not propose(p,1,seg(400),[])['candidates'])
    p=np.ones(400)*150;p[:50]=60
    check('core edge clipped not complete pair',not propose(p,1,seg(400),[])['candidates'])
    p=np.ones(400)*150;p[150:250]=60;p[145]=2000
    check('near high platform abstains',not propose(p,1,seg(400),[])['candidates'])
    check('zero trace safe',not propose(np.zeros(400),5,seg(400),[])['cuts']['PF'])
    p=np.ones(400)*150;p[150:250]=60
    check('5 second grid equivalent geometry',any(e['start']==30 and e['end']==50 for e in propose(p[::5],5,seg(80),[])['candidates']))
    ss=[dict(start=0,end=200,state_id='h1'),dict(start=200,end=400,state_id='h2')]
    check('high state anchor protected',200 in propose(p,1,ss,[])['cuts']['PF'])
    for name,p,dt in [('nonfinite',np.array([1,np.nan]),1),('negative',np.array([-1,2]),1),('zero step',np.ones(4),0)]:
        try:propose(p,dt,seg(len(p)),[])
        except ValueError:checks.append(name)
        else:raise AssertionError(name)
    return checks

if __name__=='__main__':print(selftest())
