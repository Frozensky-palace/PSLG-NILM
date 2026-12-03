"""Registered, cache-only, no-training rule contrast on the existing 80 references."""
from pathlib import Path
import csv,json,sys,zipfile,hashlib
import numpy as np
import c1_resource_bridge_20261119 as B
import c1_boundary_context_rules_20261119 as R
from c1_resource_bundle import ResourceBundle

ROOT=B.ROOT
OUT=ROOT/'artifacts_local/c1_boundary_rule_contrast_20261119'
REG=OUT/'registration.json'
DOC=ROOT/'docs/dataset_simulation/C1_BOUNDARY_RULE_CONTRAST_2026-11-19.md'
ARMS=['N','P','F','PF']

def freeze():
    tests=R.selftest();prior=B.verify_pins()
    pins=dict(prior['inputs'])
    for p in [B.OUT/'scores.json',B.OUT/'identity.json',Path(R.__file__),Path(__file__),DOC]:
        pins[B.rel(p)]=B.sha(p)
    B.write(REG,dict(created_at=B.now(),inputs=pins,cohort=prior['cohort'],parameters=R.PARAMS,
        arms=dict(N='frozen current boundaries',P='paired envelopes + low prefix extension',
                  F='only conservative flat h2/h3 removal',PF='flat removal then paired envelopes/prefix'),
        selftests=tests,primary='maximum one-to-one matching within 1 native grid cell',
        auxiliary=['exact','30 seconds'],reference='exposed assisted single-author; 80 selected, 77 evaluable',
        grouping='source x random/hard; no cross-source ranking',
        protection='N boundary within 1 cell of any old S cut, or adjoining N h1: never moved/deleted',
        promotion='none: retain suggestions only; any N-correct loss rules out automatic replacement',
        examples='per source first complete-h2 gain, first N-correct loss, first removed flat boundary; also first SNM missed envelope if no gain',
        denied=['training','generation','raw H5','dev','test','REFIT sealed eval','annotation writes','parameter search']))
    print('FROZEN',len(pins),'pins;',len(tests),'synthetic checks')

def verify():
    reg=B.read(REG)
    for p,h in reg['inputs'].items():
        B.safe(p)
        if B.sha(p)!=h:raise ValueError('identity changed '+p)
    return reg

def candidates():
    reg=verify();rb=ResourceBundle(ROOT/B.BUNDLE,ROOT,reg['inputs'][B.BUNDLE])
    rb.verify_all();old={}
    for sid,path in B.INVENTORIES.items():
        with B.safe(path).open(encoding='utf-8-sig',newline='') as f:old[sid]=list(csv.DictReader(f))
    result=[]
    for aid in reg['cohort']:
        sid,uid=aid[:2],aid[3:];activity=rb._load(sid)['activities'][uid]
        p=rb.replay_activity(sid,uid)['power_w'];step=activity['step_s']
        ss=sorted([s for s in old[sid] if s['cycle_id']==uid],key=lambda s:int(s['start_sample']))
        oldcuts=[int(s['start_sample']) for k,s in enumerate(ss) if k>0 and s['state_label']!=ss[k-1]['state_label']]
        r=R.propose(p,step,activity['segments'],oldcuts)
        # Deterministic rerun is not a second setting or model run.
        assert r==R.propose(p,step,activity['segments'],oldcuts)
        result.append(dict(id=aid,source=sid,step_s=step,n_cells=len(p),
                           power_sha256=activity['power_sha256'],**r))
    B.write(OUT/'proposals.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),
        status='candidate_geometry_only_not_accepted_state_labels',records=result))
    verify();print('CANDIDATES',len(result),'no human boundaries consumed by rule function')

def aggregate(rows):
    result={}
    for arm in ARMS:
        result[arm]={}
        for tol in ['exact','one_cell','30s']:
            mm=[r['metrics'][tol][arm] for r in rows]
            tp=sum(m['tp'] for m in mm);fp=sum(m['fp'] for m in mm);fn=sum(m['fn'] for m in mm)
            result[arm][tol]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                gained=sum(len(r['changes'][tol][arm]['gained']) for r in rows),
                lost=sum(len(r['changes'][tol][arm]['lost']) for r in rows))
        for label in ['h1','h2']:
            es=[e for r in rows for e in r['envelopes'] if e['label']==label]
            result[arm][label]=dict(n=len(es),both=sum(e[arm]['both'] for e in es),
                one=sum(e[arm]['endpoint_hits']==1 for e in es),none=sum(e[arm]['endpoint_hits']==0 for e in es),
                internal_cuts=sum(e[arm]['internal_cuts'] for e in es))
        classes=[c for r in rows for c in r['unmatched_class'][arm]]
        result[arm]['unmatched_class']={k:sum(c['category']==k for c in classes) for k in ['offset_candidate','extra_near_matched','interior','no_reference']}
    return dict(n=len(rows),human_boundaries=sum(len(r['human']) for r in rows),arms=result)

def score():
    reg=verify();prop=B.read(OUT/'proposals.json');baseline=B.read(B.OUT/'scores.json')
    assert prop['registration_sha256']==B.sha(REG)
    proposals={r['id']:r for r in prop['records']};out=[];baseline_checks=0;protected_checks=0
    old={r['id']:r for r in B.read(B.AUDIT)['activities']}
    with zipfile.ZipFile(ROOT/B.ZIP) as z,np.load(ROOT/B.CURVES,allow_pickle=False) as cache:
        for br in baseline['records']:
            aid=br['id'];pr=proposals[aid];ar=old[aid];lo=ar['core_start'];hi=ar['core_end'];step=ar['step_s']
            record=json.loads(z.read('current/'+aid+'.json'));h=B.label_array(record['segments'],ar['n_cells'])
            t=cache[aid+'__time_s'];centers=(np.arange(len(h))+.5)*step
            missing=(centers<t[0])|(centers>t[-1])
            for k in np.flatnonzero(np.diff(t)>60):missing|=(centers>t[k])&(centers<t[k+1])
            valid=np.isin(h,['h0','h1','h2'])&~missing;valid[:lo]=False;valid[hi:]=False
            hb=B.edges(h,valid);assert hb==br['human']
            cuts={arm:[c+lo for c in pr['cuts'][arm] if 0<c<hi-lo and valid[c+lo-1] and valid[c+lo]] for arm in ARMS}
            assert cuts['N']==br['N'];baseline_checks+=1
            for arm in ARMS:
                assert set(pr['protected'])<=set(pr['cuts'][arm]);protected_checks+=1
            rr=dict(id=aid,source=br['source'],group=br['group'],status=br['status'],
                core_start=lo,core_end=hi,step_s=step,human=hb,cuts=cuts,metrics={},changes={},envelopes=[],unmatched_class={})
            for name,tol in [('exact',0),('one_cell',1),('30s',30/step)]:
                rr['metrics'][name]={arm:B.metrics(hb,cuts[arm],tol) for arm in ARMS}
                for field in ['tp','fp','fn','pairs']:assert rr['metrics'][name]['N'][field]==br['scores'][name]['N'][field]
                base=set(rr['metrics'][name]['N']['matched_human'])
                rr['changes'][name]={arm:dict(gained=sorted(set(rr['metrics'][name][arm]['matched_human'])-base),
                     lost=sorted(base-set(rr['metrics'][name][arm]['matched_human']))) for arm in ARMS}
            for e in br['envelopes']:
                er={k:e[k] for k in ['start','end','label']}
                for arm in ARMS:
                    matched=set(rr['metrics']['one_cell'][arm]['matched_human'])
                    hits=sum(x in matched for x in [e['start'],e['end']])
                    er[arm]=dict(both=hits==2,endpoint_hits=hits,internal_cuts=sum(e['start']<c<e['end'] for c in cuts[arm]))
                assert er['N']['both']==e['N']['both_endpoints'];rr['envelopes'].append(er)
            for arm in ARMS:
                mm=rr['metrics']['one_cell'][arm];unmatched_h=set(hb)-set(mm['matched_human']);cc=[]
                for c in mm['unmatched']:
                    near=[x for x in hb if abs(x-c)*step<=30]
                    cat='offset_candidate' if any(x in unmatched_h for x in near) else 'extra_near_matched' if near else 'interior' if hb else 'no_reference'
                    cc.append(dict(cell=c,category=cat))
                rr['unmatched_class'][arm]=cc
            out.append(rr)
    groups={}
    for sid in ['D1','D2','D3','D4']:
        for group in ['all','random','hard']:
            rows=[r for r in out if r['source']==sid and r['status']=='scored' and (group=='all' or r['group']==group)]
            groups[sid+'_'+group]=aggregate(rows)
    examples=[]
    for sid in ['D1','D2','D3','D4']:
        rows=sorted([r for r in out if r['source']==sid and r['status']=='scored'],key=lambda r:r['id'])
        gains=[(r,e) for r in rows for e in r['envelopes'] if e['label']=='h2' and e['PF']['both'] and not e['N']['both']]
        if gains:
            r,e=gains[0];examples.append(dict(id=r['id'],kind='paired_gain',start=e['start'],end=e['end']))
        elif sid=='D2':
            r,e=next((r,e) for r in rows for e in r['envelopes'] if e['label']=='h2' and not e['PF']['both'])
            examples.append(dict(id=r['id'],kind='still_missed',start=e['start'],end=e['end']))
        losses=[(r,c) for r in rows for c in r['changes']['one_cell']['PF']['lost']]
        if losses:
            r,c=losses[0];examples.append(dict(id=r['id'],kind='correct_boundary_lost',start=c,end=c))
        flats=[(r,e) for r in rows for e in proposals[r['id']]['flat']]
        if flats:
            r,e=flats[0];c=e['cut']+r['core_start'];examples.append(dict(id=r['id'],kind='flat_removed',start=c,end=c))
    B.write(OUT/'scores.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),proposals_sha256=B.sha(OUT/'proposals.json'),
         baseline_checks=baseline_checks,protected_arm_checks=protected_checks,records=out,groups=groups,examples=examples,
         decision='research_candidates_only; no automatic replacement'))
    verify()
    for sid in ['D1','D2','D3','D4']:
        g=groups[sid+'_all'];print(sid,{a:dict(f1=round(g['arms'][a]['one_cell']['f1'],4),
            gain=g['arms'][a]['one_cell']['gained'],lost=g['arms'][a]['one_cell']['lost'],
            h2=g['arms'][a]['h2']['both'],fp=g['arms'][a]['one_cell']['fp']) for a in ARMS})

if __name__=='__main__':globals()[sys.argv[1]]()
