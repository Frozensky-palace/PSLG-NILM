"""Immutable interval sidecars; no boundary movement, discovery, fitting or generation."""
from pathlib import Path
from copy import deepcopy
import json,sys,zipfile,hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
import c1_resource_bridge_20261119 as B
import c1_boundary_rule_contrast_20261119 as OLD

ROOT=B.ROOT
OUT=ROOT/'artifacts_local/c1_interval_suggestion_contrast_20261119'
DOC=ROOT/'docs/dataset_simulation/C1_INTERVAL_SUGGESTION_CONTRAST_2026-11-19.md'
REPORT=ROOT/'reports/dataset_simulation/dsr1_interval_suggestion_contrast_2026-11-19.md'
REG=OUT/'registration.json'
ARMS=['N','E','EP']

def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def sidecar(pr,start_ns):
    original=deepcopy(pr['cuts']['N']);n=int(pr['n_cells']);dt=float(pr['step_s'])
    if original!=sorted(set(original)) or any(not 0<c<n for c in original):raise ValueError('invalid frozen cuts')
    if not np.isfinite(dt) or dt<=0:raise ValueError('invalid step')
    intervals=[]
    for i,e in enumerate(pr['candidates']):
        a,b=int(e['start']),int(e['end'])
        if not 0<a<b<n:raise ValueError('invalid complete interval')
        intervals.append(dict(id=f"{pr['id']}:env:{i:03d}",original=deepcopy(e),
           start_ns=int(start_ns)+round(a*dt*1e9),end_ns=int(start_ns)+round(b*dt*1e9),accepted=False))
    prefixes=deepcopy(pr['prefix'])
    for e in prefixes:
        if not 0<e['new']<e['old']<n or e['old'] not in original:raise ValueError('invalid prefix provenance')
    ends={x for e in pr['candidates'] for x in [e['start'],e['end']]}
    cuts=dict(N=original,E=sorted(set(original)|ends),EP=sorted(set(original)|ends|{e['new'] for e in prefixes}))
    assert all(set(original)<=set(cuts[a]) for a in ARMS)
    return dict(id=pr['id'],source=pr['source'],step_s=dt,n_cells=n,core_start_ns=int(start_ns),
      power_sha256=pr['power_sha256'],base_cut_sha256=canonical(original),base_cuts=original,
      intervals=intervals,prefix_suggestions=prefixes,flat_suggestions_not_applied=deepcopy(pr['flat']),
      diagnostic_overlay_cuts=cuts,resource_updated=False)

def interval_match(human,candidates,tol):
    if not human or not candidates:return dict(tp=0,pairs=[],unmatched_human=list(range(len(human))),unmatched_candidates=list(range(len(candidates))))
    dist=np.array([[abs(h['start']-c['start'])+abs(h['end']-c['end']) for c in candidates] for h in human],float)
    ok=np.array([[abs(h['start']-c['start'])<=tol and abs(h['end']-c['end'])<=tol for c in candidates] for h in human],bool)
    cost=np.where(ok,dist,1e9)
    ii,jj=linear_sum_assignment(cost);pairs=[[int(i),int(j)] for i,j in zip(ii,jj) if ok[i,j]]
    return dict(tp=len(pairs),pairs=pairs,unmatched_human=[i for i in range(len(human)) if i not in {a for a,b in pairs}],
        unmatched_candidates=[j for j in range(len(candidates)) if j not in {b for a,b in pairs}])

def selftest():
    p=dict(id='X-a',source='X',n_cells=100,step_s=5,power_sha256='synthetic',cuts={'N':[20,60]},
           candidates=[dict(start=19,end=61,kind='dip'),dict(start=20,end=60,kind='dip')],
           prefix=[dict(new=10,old=20)],flat=[dict(cut=60)])
    before=canonical(p);r=sidecar(p,1000)
    assert canonical(p)==before
    assert r['base_cuts']==[20,60] and r['diagnostic_overlay_cuts']['E']==[19,20,60,61]
    assert r['diagnostic_overlay_cuts']['EP']==[10,19,20,60,61]
    assert r['flat_suggestions_not_applied']==p['flat'] and 60 in r['base_cuts']
    assert r['intervals'][0]['start_ns']==95000001000 and not r['intervals'][0]['accepted']
    h=[dict(start=20,end=60)]
    assert interval_match(h,[dict(start=20,end=40),dict(start=40,end=60)],1)['tp']==0
    assert interval_match(h,p['candidates'],1)['tp']==1
    assert interval_match(h*2,[dict(start=20,end=60)],1)['tp']==1
    assert interval_match([],[],1)['tp']==0
    q=deepcopy(p);q['candidates'][0]['end']=101
    try:sidecar(q,0)
    except ValueError:pass
    else:raise AssertionError('bad interval accepted')
    q=deepcopy(p);q['prefix'][0]['old']=21
    try:sidecar(q,0)
    except ValueError:pass
    else:raise AssertionError('bad prefix accepted')
    return ['input immutable','all original cuts retained','nearby points not snapped','prefix separate',
            'flat deletion not applied','absolute grid time','two suggestions cannot fake one full interval',
            'one-to-one candidates','one-to-one human','empty safe','out-of-range rejected','prefix provenance rejected']

def freeze():
    tests=selftest();old=OLD.verify();pins=dict(old['inputs'])
    for path in [OLD.REG,OLD.OUT/'proposals.json',OLD.OUT/'scores.json',OLD.OUT/'verification.json',
                 OLD.OUT/'delivery.json',DOC,Path(__file__)]:pins[B.rel(path)]=B.sha(path)
    # Preserve and check all previous delivery pieces, including annotations by inherited pins.
    for path,h in B.read(OLD.OUT/'delivery.json')['files'].items():
        assert B.sha(path)==h; pins[path]=h
    B.write(REG,dict(created_at=B.now(),inputs=pins,cohort=old['cohort'],synthetic_checks=tests,
        discovery='verbatim previous candidates/prefix; no new detection or thresholds',arms=ARMS,
        operational='N unchanged; E/EP are offline probes only; no flat deletion',
        reference='exposed assisted single-author development reference; not blind validation',
        examples='per source first strict interval hit, first previously lost boundary, first new interior unmatched cut',
        denied=['training','waveform generation','raw source','dev','test','sealed REFIT','annotation edits']))
    print('FROZEN',len(pins),'pins;',len(tests),'checks')

def verify_pins():
    reg=B.read(REG)
    for p,h in reg['inputs'].items():
        B.safe(p)
        if B.sha(p)!=h:raise ValueError('changed input '+p)
    return reg

def build():
    reg=verify_pins();old=B.read(OLD.OUT/'proposals.json');bundle=B.read(B.BUNDLE)
    metadata={sid:{a['id']:a for a in B.read(spec['files']['activities']['path'])} for sid,spec in bundle['sources'].items()}
    rows=[]
    for p in old['records']:
        a=metadata[p['source']][p['id'][3:]]
        assert a['power_sha256']==p['power_sha256'] and a['n_cells']==p['n_cells'] and a['step_s']==p['step_s']
        r=sidecar(p,a['start_ns']);assert canonical(r)==canonical(sidecar(p,a['start_ns']))
        assert [i['original'] for i in r['intervals']]==p['candidates'] and r['prefix_suggestions']==p['prefix']
        rows.append(r)
    B.write(OUT/'suggestions.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),
        source_proposals_sha256=B.sha(OLD.OUT/'proposals.json'),records=rows))
    verify_pins();print('SIDECARS',len(rows),'unchanged intervals',sum(len(r['intervals']) for r in rows),
        'separate prefixes',sum(len(r['prefix_suggestions']) for r in rows))

def locked_extension(human,base,union,tol):
    first=B.metrics(human,base,tol);remaining=sorted(set(human)-set(first['matched_human']))
    added=sorted(set(union)-set(base));extra=B.metrics(remaining,added,tol)
    return dict(tp=first['tp']+extra['tp'],base_pairs=first['pairs'],extra_pairs=extra['pairs'],
        gained=extra['matched_human'],matched_human=sorted(first['matched_human']+extra['matched_human']))

def aggregate(rows):
    g=dict(n=len(rows),arms={},intervals={},relation={})
    for arm in ARMS:
        aa={}
        for tol in ['exact','one_cell','30s']:
            mm=[r['metrics'][tol][arm] for r in rows];tp=sum(m['tp'] for m in mm);fp=sum(m['fp'] for m in mm);fn=sum(m['fn'] for m in mm)
            aa[tol]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                gained=sum(len(r['changes'][tol][arm]['gained']) for r in rows),
                lost=sum(len(r['changes'][tol][arm]['lost']) for r in rows))
        ee=[e for r in rows for e in r['envelopes'] if e['label']=='h2']
        aa['h2']=dict(n=len(ee),both=sum(e[arm]['both'] for e in ee),internal_cuts=sum(e[arm]['internal_cuts'] for e in ee),
           same_old_pf_both_retained=sum(e['old_PF_both'] and e[arm]['both'] for e in ee),
           old_pf_both=sum(e['old_PF_both'] for e in ee))
        aa['locked_tp_one_cell']=sum(r['locked'][arm]['tp'] for r in rows)
        aa['locked_h2_both']=sum(e[arm]['locked_both'] for e in ee)
        g['arms'][arm]=aa
    for tol in ['exact','one_cell','30s']:
        g['intervals'][tol]=dict(human_h2=sum(len(r['strict_h2']) for r in rows),
             candidates=sum(len(r['eligible_intervals']) for r in rows),
             matched=sum(r['interval_match'][tol]['tp'] for r in rows),
             unmatched_candidates=sum(len(r['interval_match'][tol]['unmatched_candidates']) for r in rows))
    new=[x for r in rows for x in r['new_cut_relations']]
    g['relation']={k:sum(x['category']==k for x in new) for k in ['within_one_cell','offset_1cell_to_30s','internal_over_30s','no_reference']}
    g['new_points']=len(new)
    g['new_unmatched_EP']=sum(len(r['new_unmatched_EP']) for r in rows)
    g['intervals_total']=sum(r['intervals_total'] for r in rows)
    g['intervals_excluded']=sum(r['intervals_excluded'] for r in rows)
    return g

def score():
    verify_pins();side={r['id']:r for r in B.read(OUT/'suggestions.json')['records']}
    old=B.read(OLD.OUT/'scores.json');aud={r['id']:r for r in B.read(B.AUDIT)['activities']};rows=[]
    with zipfile.ZipFile(ROOT/B.ZIP) as refs,np.load(ROOT/B.CURVES,allow_pickle=False) as cache:
        for prev in old['records']:
            aid=prev['id'];s=side[aid];a=aud[aid];lo=prev['core_start'];hi=prev['core_end'];step=prev['step_s']
            record=json.loads(refs.read('current/'+aid+'.json'));labels=B.label_array(record['segments'],a['n_cells'])
            t=cache[aid+'__time_s'];centers=(np.arange(len(labels))+.5)*step;missing=(centers<t[0])|(centers>t[-1])
            for i in np.flatnonzero(np.diff(t)>60):missing|=(centers>t[i])&(centers<t[i+1])
            valid=np.isin(labels,['h0','h1','h2'])&~missing;valid[:lo]=False;valid[hi:]=False
            h=B.edges(labels,valid);assert h==prev['human']
            cuts={arm:[c+lo for c in s['diagnostic_overlay_cuts'][arm] if valid[c+lo-1] and valid[c+lo]] for arm in ARMS}
            assert cuts['N']==prev['cuts']['N']
            rr=dict(id=aid,source=prev['source'],group=prev['group'],status=prev['status'],core_start=lo,core_end=hi,
                    step_s=step,human=h,cuts=cuts,metrics={},changes={},locked={},envelopes=[])
            for name,tol in [('exact',0),('one_cell',1),('30s',30/step)]:
                rr['metrics'][name]={arm:B.metrics(h,cuts[arm],tol) for arm in ARMS}
                assert rr['metrics'][name]['N']==prev['metrics'][name]['N']
                matched=set(rr['metrics'][name]['N']['matched_human'])
                rr['changes'][name]={arm:dict(gained=sorted(set(rr['metrics'][name][arm]['matched_human'])-matched),
                    lost=sorted(matched-set(rr['metrics'][name][arm]['matched_human']))) for arm in ARMS}
                assert all(rr['metrics'][name][arm]['tp']>=rr['metrics'][name]['N']['tp'] for arm in ARMS)
            rr['locked']={arm:locked_extension(h,cuts['N'],cuts[arm],1) for arm in ARMS}
            for e in prev['envelopes']:
                ee={k:e[k] for k in ['start','end','label']};ee['old_PF_both']=e['PF']['both']
                for arm in ARMS:
                    hits=set(rr['metrics']['one_cell'][arm]['matched_human']);locked=set(rr['locked'][arm]['matched_human'])
                    ee[arm]=dict(both=e['start'] in hits and e['end'] in hits,
                       locked_both=e['start'] in locked and e['end'] in locked,
                       internal_cuts=sum(e['start']<c<e['end'] for c in cuts[arm]))
                assert ee['N']['both']==e['N']['both'];rr['envelopes'].append(ee)
            hh=[e for e in rr['envelopes'] if e['label']=='h2'];intervals=[]
            for e in s['intervals']:
                x=deepcopy(e['original']);x['start']+=lo;x['end']+=lo;x['id']=e['id']
                if valid[x['start']-1] and valid[x['start']:x['end']+1].all():intervals.append(x)
            rr.update(strict_h2=hh,eligible_intervals=intervals,intervals_total=len(s['intervals']),
                intervals_excluded=len(s['intervals'])-len(intervals),interval_match={name:interval_match(hh,intervals,tol)
                for name,tol in [('exact',0),('one_cell',1),('30s',30/step)]})
            rr['new_cut_relations']=[]
            for c in sorted(set(cuts['EP'])-set(cuts['N'])):
                dist=min(abs(c-x) for x in h) if h else None
                category='no_reference' if dist is None else 'within_one_cell' if dist<=1 else 'offset_1cell_to_30s' if dist*step<=30 else 'internal_over_30s'
                rr['new_cut_relations'].append(dict(cell=c,category=category,nearest_human_s=dist*step if dist is not None else None))
            rr['new_unmatched_EP']=sorted(set(rr['metrics']['one_cell']['EP']['unmatched'])-set(cuts['N']))
            rows.append(rr)
    groups={sid+'_'+group:aggregate([r for r in rows if r['source']==sid and r['status']=='scored' and (group=='all' or r['group']==group)])
            for sid in ['D1','D2','D3','D4'] for group in ['all','random','hard']}
    examples=[];oldrows={r['id']:r for r in old['records']}
    for sid in ['D1','D2','D3','D4']:
        rr=sorted([r for r in rows if r['source']==sid and r['status']=='scored'],key=lambda r:r['id'])
        hits=[(r,i,j) for r in rr for i,j in r['interval_match']['one_cell']['pairs']]
        if hits:
            r,i,j=hits[0];h=r['strict_h2'][i];e=r['eligible_intervals'][j];examples.append(dict(id=r['id'],kind='same_interval_hit',start=h['start'],end=h['end'],suggestion_id=e['id']))
        lost=[(r,c) for r in rr for c in oldrows[r['id']]['changes']['one_cell']['PF']['lost']]
        if lost:
            r,c=lost[0];examples.append(dict(id=r['id'],kind='old_boundary_retained',start=c,end=c))
        extra=[(r,e) for r in rr for e in r['new_cut_relations'] if e['category']=='internal_over_30s' and e['cell'] in r['new_unmatched_EP']]
        if extra:
            r,e=extra[0];examples.append(dict(id=r['id'],kind='extra_internal_suggestion',start=e['cell'],end=e['cell']))
    B.write(OUT/'scores.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),suggestions_sha256=B.sha(OUT/'suggestions.json'),
             records=rows,groups=groups,examples=examples))
    verify_pins()
    for sid in ['D1','D2','D3','D4']:
        g=groups[sid+'_all'];print(sid,json.dumps(dict(arms=g['arms'],intervals=g['intervals']['one_cell'],new=g['new_points'],unmatched=g['new_unmatched_EP']),ensure_ascii=False))

def dp_count(h,p,tol):
    prev=np.zeros(len(p)+1,dtype=int)
    for x in h:
        cur=np.zeros_like(prev)
        for j,y in enumerate(p,1):cur[j]=max(prev[j],cur[j-1],prev[j-1]+int(abs(x-y)<=tol))
        prev=cur
    return int(prev[-1])

def independent_interval_count(h,p,tol):
    owner={}
    def augment(i,visited):
        for j,c in enumerate(p):
            if j in visited or abs(h[i]['start']-c['start'])>tol or abs(h[i]['end']-c['end'])>tol:continue
            visited.add(j)
            if j not in owner or augment(owner[j],visited):owner[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(h)))

def verify():
    reg=verify_pins();sc=B.read(OUT/'scores.json');side={r['id']:r for r in B.read(OUT/'suggestions.json')['records']}
    old={r['id']:r for r in B.read(OLD.OUT/'proposals.json')['records']};checks=0;ichecks=0;cuts=0;correct=0;competition=[]
    for r in sc['records']:
        s=side[r['id']];o=old[r['id']]
        assert s['base_cuts']==o['cuts']['N'] and s['base_cut_sha256']==canonical(o['cuts']['N'])
        assert [x['original'] for x in s['intervals']]==o['candidates'] and s['prefix_suggestions']==o['prefix']
        cuts+=len(s['base_cuts']);correct+=r['metrics']['one_cell']['N']['tp']
        for name,tol in [('exact',0),('one_cell',1),('30s',30/r['step_s'])]:
            for arm in ARMS:
                assert set(r['cuts']['N'])<=set(r['cuts'][arm])
                assert dp_count(r['human'],r['cuts'][arm],tol)==r['metrics'][name][arm]['tp'];checks+=1
            assert independent_interval_count(r['strict_h2'],r['eligible_intervals'],tol)==r['interval_match'][name]['tp'];ichecks+=1
        for arm in ARMS:
            assert set(r['metrics']['one_cell']['N']['matched_human'])<=set(r['locked'][arm]['matched_human'])
        for h in r['changes']['one_cell']['EP']['lost']:
            oldpred=dict(r['metrics']['one_cell']['N']['pairs'])[h]
            assert oldpred in r['cuts']['EP']
            competition.append(dict(id=r['id'],human=h,old_prediction=oldpred,reason='matching_reassignment_not_deleted'))
    B.write(OUT/'verification.json',dict(created_at=B.now(),all_pass=True,records=len(sc['records']),
        source_cuts_retained=cuts,baseline_correct_pairs_available=correct,independent_boundary_checks=checks,
        independent_interval_checks=ichecks,matched_identity_changes=competition,
        proposal_input_hash=B.sha(OLD.OUT/'proposals.json'),immutable_input_count=len(reg['inputs'])))
    print('VERIFIED',cuts,'original cuts;',correct,'correct pairs;',checks,ichecks,'independent checks;',len(competition),'reassignments')

if __name__=='__main__':globals()[sys.argv[1]]()
