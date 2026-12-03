"""Frozen routing of existing suggestions; training-cache-only, immutable outputs."""
from pathlib import Path
from collections import Counter
import sys
import c1_resource_bridge_20261119 as B
import c1_interval_suggestion_contrast_20261119 as P
import c1_interval_router_20261119 as RULE
from c1_resource_bundle import ResourceBundle

ROOT=B.ROOT
OUT=ROOT/'artifacts_local/c1_interval_routing_20261119'
REG=OUT/'registration.json'
DOC=ROOT/'docs/dataset_simulation/C1_INTERVAL_ROUTING_REGISTRATION_2026-11-19.md'
CATS=['missing_interval_candidate','boundary_alternative','internal_morphology']
ARMS=['N','ALL','M','MP']
TOLS=['exact','one_cell','30s']

def freeze():
    old=P.verify_pins();pins=dict(old['inputs']);tests=RULE.selftest()
    for path in [P.REG,P.OUT/'suggestions.json',P.OUT/'scores.json',P.OUT/'verification.json',
                 P.OUT/'delivery.json',DOC,Path(__file__),Path(RULE.__file__)]:pins[B.rel(path)]=B.sha(path)
    for path,h in B.read(P.OUT/'delivery.json')['files'].items():
        assert B.sha(path)==h;pins[path]=h
    B.write(REG,dict(created_at=B.now(),inputs=pins,parameters=RULE.PARAMETERS,synthetic_checks=tests,
      discovery='existing 170 complete intervals and 37 prefixes verbatim; no new discovery',
      semantics='candidate use categories, not functional states or independently verified missing intervals',
      arms=ARMS,reference='77 evaluable exposed assisted single-author training activities out of 80',
      output='sidecar only; no existing cuts/labels/resources edited',
      denied=['training','waveform generation','raw H5','dev/test power','sealed REFIT','annotation writes']))
    print('FROZEN',len(pins),'pins',len(tests),'synthetic checks')

def pins():
    reg=B.read(REG)
    for p,h in reg['inputs'].items():
        B.safe(p)
        if B.sha(p)!=h:raise ValueError('input changed '+p)
    return reg

def route():
    pins();rb=ResourceBundle(ROOT/B.BUNDLE,ROOT,B.sha(B.BUNDLE));rb.verify_all();rows=[]
    # Deliberately no human-reference input to the classifier.
    for s in B.read(P.OUT/'suggestions.json')['records']:
        aid=s['id'];a=rb._load(s['source'])['activities'][aid[3:]]
        assert a['power_sha256']==s['power_sha256'] and a['step_s']==s['step_s'] and a['n_cells']==s['n_cells']
        power=rb.replay_activity(s['source'],aid[3:])['power_w']
        r=RULE.classify(power,s['step_s'],s['base_cuts'],s['intervals'],s['prefix_suggestions'])
        assert P.canonical(r)==P.canonical(RULE.classify(power,s['step_s'],s['base_cuts'],s['intervals'],s['prefix_suggestions']))
        assert [x['original'] for x in r['intervals']]==s['intervals']
        assert [x['original'] for x in r['prefixes']]==s['prefix_suggestions']
        assert r['probes']['N']==s['base_cuts'] and set(r['probes']['MP'])<=set(s['diagnostic_overlay_cuts']['EP'])
        r.update(id=aid,source=s['source'],step_s=s['step_s'],n_cells=s['n_cells'],power_sha256=s['power_sha256'])
        rows.append(r)
    B.write(OUT/'routes.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),records=rows))
    pins();print('ROUTED',len(rows),dict(Counter(q['category'] for r in rows for q in r['intervals'])))

def aggregate(rows):
    result=dict(n=len(rows),arms={},categories={},prefixes=sum(r['prefixes'] for r in rows))
    for arm in ARMS:
        result['arms'][arm]={}
        for tol in TOLS:
            mm=[r['metrics'][tol][arm] for r in rows];tp=sum(m['tp'] for m in mm);fp=sum(m['fp'] for m in mm);fn=sum(m['fn'] for m in mm)
            result['arms'][arm][tol]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
              gained=sum(len(r['delta'][tol][arm]['gained']) for r in rows),lost=sum(len(r['delta'][tol][arm]['lost']) for r in rows),
              previous_gain_retained=sum(len(r['delta'][tol][arm]['previous_gain_retained']) for r in rows),
              previous_gain_removed=sum(len(r['delta'][tol][arm]['previous_gain_removed']) for r in rows))
        aa=result['arms'][arm];ee=[e for r in rows for e in r['envelopes'] if e['label']=='h2']
        aa.update(new_points=sum(len(set(r['cuts'][arm])-set(r['cuts']['N'])) for r in rows),
          new_unmatched=sum(len(set(r['metrics']['one_cell'][arm]['unmatched'])-set(r['cuts']['N'])) for r in rows),
          h2=dict(n=len(ee),both=sum(e[arm]['both'] for e in ee),internal_cuts=sum(e[arm]['internal_cuts'] for e in ee)),
          locked_tp=sum(r['locked'][arm]['tp'] for r in rows))
    for cat in CATS:
        result['categories'][cat]=dict(total=sum(r['category_total'][cat] for r in rows),
          eligible=sum(len(r['category_intervals'][cat]) for r in rows),
          strict_h2_matches={tol:sum(r['interval_matches'][tol][cat]['tp'] for r in rows) for tol in TOLS})
    return result

def score():
    pins();routes={r['id']:r for r in B.read(OUT/'routes.json')['records']};rows=[];regression=0
    for old in B.read(P.OUT/'scores.json')['records']:
        s=routes[old['id']];lo=old['core_start'];validpoints=set(old['cuts']['EP'])
        cuts=dict(N=old['cuts']['N'],ALL=old['cuts']['EP'])
        for arm in ['M','MP']:cuts[arm]=[c+lo for c in s['probes'][arm] if c+lo in validpoints]
        r={k:old[k] for k in ['id','source','group','status','core_start','core_end','step_s','human','strict_h2']}
        r.update(cuts=cuts,metrics={},delta={},locked={},envelopes=[],category_intervals={},category_total={},interval_matches={},prefixes=len(s['prefixes']))
        categories={q['id']:q['category'] for q in s['intervals']}
        for cat in CATS:
            r['category_total'][cat]=sum(q['category']==cat for q in s['intervals'])
            r['category_intervals'][cat]=[q for q in old['eligible_intervals'] if categories[q['id']]==cat]
        for tol,t in [('exact',0),('one_cell',1),('30s',30/r['step_s'])]:
            r['metrics'][tol]={arm:B.metrics(r['human'],cuts[arm],t) for arm in ARMS}
            for arm,prev in [('N','N'),('ALL','EP')]:
                assert r['metrics'][tol][arm]==old['metrics'][tol][prev];regression+=1
            base=set(r['metrics'][tol]['N']['matched_human']);prior=set(r['metrics'][tol]['ALL']['matched_human'])-base
            r['delta'][tol]={}
            for arm in ARMS:
                hit=set(r['metrics'][tol][arm]['matched_human'])
                r['delta'][tol][arm]=dict(gained=sorted(hit-base),lost=sorted(base-hit),
                  previous_gain_retained=sorted(prior&hit),previous_gain_removed=sorted(prior-hit))
            r['interval_matches'][tol]={cat:P.interval_match(r['strict_h2'],r['category_intervals'][cat],t) for cat in CATS}
        r['locked']={arm:P.locked_extension(r['human'],cuts['N'],cuts[arm],1) for arm in ARMS}
        for e in old['envelopes']:
            q={k:e[k] for k in ['start','end','label']}
            for arm in ARMS:
                hit=set(r['metrics']['one_cell'][arm]['matched_human'])
                q[arm]=dict(both=e['start'] in hit and e['end'] in hit,internal_cuts=sum(e['start']<c<e['end'] for c in cuts[arm]))
            assert q['N']['both']==e['N']['both'] and q['ALL']['both']==e['EP']['both']
            r['envelopes'].append(q)
        rows.append(r)
    groups={sid+'_'+group:aggregate([r for r in rows if r['source']==sid and r['status']=='scored' and (group=='all' or r['group']==group)])
            for sid in ['D1','D2','D3','D4'] for group in ['all','random','hard']}
    examples=[]
    for sid in ['D1','D2','D3','D4']:
        ordered=sorted([r for r in rows if r['source']==sid and r['status']=='scored'],key=lambda r:r['id'])
        for cat in CATS:
            found=[(r,q) for r in ordered for q in routes[r['id']]['intervals'] if q['category']==cat]
            if found:
                r,q=found[0];examples.append(dict(id=r['id'],kind=cat,suggestion_id=q['id'],start=q['start'],end=q['end']))
        lost=[(r,h) for r in ordered for h in r['delta']['one_cell']['MP']['previous_gain_removed']]
        if lost:
            r,h=lost[0];examples.append(dict(id=r['id'],kind='lost_previous_gain',start=h-r['core_start'],end=h-r['core_start']))
    B.write(OUT/'scores.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),routes_sha256=B.sha(OUT/'routes.json'),
      previous_metric_regressions=regression,groups=groups,records=rows,examples=examples))
    pins()
    for sid in ['D1','D2','D3','D4']:
        g=groups[sid+'_all'];print(sid,{a:dict(g['arms'][a]['one_cell'],new=g['arms'][a]['new_points'],new_unmatched=g['arms'][a]['new_unmatched'],h2=g['arms'][a]['h2']) for a in ARMS},g['categories'])

def verify():
    reg=pins();sc=B.read(OUT/'scores.json');routes={r['id']:r for r in B.read(OUT/'routes.json')['records']}
    old={r['id']:r for r in B.read(P.OUT/'suggestions.json')['records']};bc=ic=cuts=correct=0;competition=[]
    for r in sc['records']:
        s=routes[r['id']];p=old[r['id']]
        assert s['probes']['N']==p['base_cuts']
        assert [x['original'] for x in s['intervals']]==p['intervals']
        assert [x['original'] for x in s['prefixes']]==p['prefix_suggestions']
        cuts+=len(s['probes']['N']);correct+=r['metrics']['one_cell']['N']['tp']
        for tol,t in [('exact',0),('one_cell',1),('30s',30/r['step_s'])]:
            for arm in ARMS:
                assert set(r['cuts']['N'])<=set(r['cuts'][arm])
                assert P.dp_count(r['human'],r['cuts'][arm],t)==r['metrics'][tol][arm]['tp'];bc+=1
                assert set(r['metrics']['one_cell']['N']['matched_human'])<=set(r['locked'][arm]['matched_human'])
            for cat in CATS:
                assert P.independent_interval_count(r['strict_h2'],r['category_intervals'][cat],t)==r['interval_matches'][tol][cat]['tp'];ic+=1
        for arm in ['M','MP']:
            for h in r['delta']['one_cell'][arm]['lost']:
                pred=dict(r['metrics']['one_cell']['N']['pairs'])[h];assert pred in r['cuts'][arm]
                competition.append(dict(id=r['id'],arm=arm,human=h,retained_prediction=pred))
    B.write(OUT/'verification.json',dict(created_at=B.now(),pass_all=True,immutable_inputs=len(reg['inputs']),
      original_cuts_unchanged=cuts,baseline_correct_pairs_available=correct,independent_boundary_checks=bc,
      independent_interval_checks=ic,matching_identity_changes=competition,previous_metric_regressions=sc['previous_metric_regressions']))
    print('VERIFIED',cuts,correct,bc,ic,'matching changes',len(competition))

if __name__=='__main__':globals()[sys.argv[1]]()
