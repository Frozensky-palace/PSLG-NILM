"""Whole-valley contrast and separately scored position suggestions, local cache only."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json
import c1_resource_bridge_20261119 as B
import c1_interval_routing_20261119 as BASE
import c1_whole_valley_rules_20261119 as RULE

ROOT=B.ROOT;OLD_OUT=BASE.OUT;OLD_REG=BASE.REG
OUT=ROOT/'artifacts_local/c1_whole_valley_20261119'
REG=OUT/'registration.json'
DOC=ROOT/'docs/dataset_simulation/C1_WHOLE_VALLEY_REGISTRATION_2026-11-19.md'

def setup():
    BASE.OUT=OUT;BASE.REG=REG;BASE.DOC=DOC;BASE.RULE=RULE

def check():
    for p,h in B.read(REG)['inputs'].items():
        B.safe(p);assert B.sha(p)==h,p

def freeze():
    pins=dict(B.read(OLD_REG)['inputs'])
    for p,h in B.read(OLD_OUT/'delivery.json')['files'].items():
        assert B.sha(p)==h;pins[p]=h
    for p in [OLD_REG,OLD_OUT/'delivery.json',DOC,Path(__file__),Path(RULE.__file__),Path(BASE.__file__)]:pins[B.rel(p)]=B.sha(p)
    for p,h in pins.items():assert B.sha(p)==h
    tests=RULE.selftest()
    B.write(REG,dict(created_at=B.now(),inputs=pins,synthetic_checks=tests,parameters=RULE.PARAMETERS,
      cohort='same 80 training activities; 77 evaluable exposed assisted single-author references',
      denied=['training','generation','raw H5','dev/test power','sealed REFIT','annotation/resource writes'],
      stage='development comparison after known examples, not independent confirmation',
      position='all deduplicated proposals, fixed nearest old cut and frozen 30s one-to-one old-reference correspondence; no move or oracle selection'))
    print('FROZEN',len(pins),len(tests))

def route():setup();BASE.route()
def score():setup();BASE.score()
def verify():setup();BASE.verify()

def position_summary(rows):
    scored=[x for x in rows if x['status']=='scored'];groups=defaultdict(list)
    for x in scored:groups[(x['id'],x['old_core'])].append(x)
    patterns=Counter()
    for vv in groups.values():
        better=any(x['direction']=='better' for x in vv);worse=any(x['direction']=='worse' for x in vv)
        patterns['mixed' if better and worse else 'improve_only' if better else 'worsen_only' if worse else 'equal_only']+=1
    return dict(proposals=len(rows),scored=len(scored),unassessed=len(rows)-len(scored),
      direction=dict(Counter(x['direction'] for x in scored)),
      unchanged_position=sum(x['old_core']==x['proposed_core'] for x in scored),
      old_wrong_to_correct=sum(not x['old_within_one_cell'] and x['proposed_within_one_cell'] for x in scored),
      old_correct_to_wrong=sum(x['old_within_one_cell'] and not x['proposed_within_one_cell'] for x in scored),
      unique_old_cut_groups=len(groups),group_patterns=dict(patterns))

def compare():
    check();sc=B.read(OUT/'scores.json');old={r['id']:r for r in B.read(OLD_OUT/'scores.json')['records']}
    prior_routes={r['id']:r for r in B.read(OLD_OUT/'routes.json')['records']}
    routes={r['id']:r for r in B.read(OUT/'routes.json')['records']};rows=[];positions=[];examples=[]
    for r in sc['records']:
        prev=old[r['id']];s=routes[r['id']];pr=prior_routes[r['id']]
        assert r['human']==prev['human'] and r['cuts']['N']==prev['cuts']['N']
        changes=[]
        for q,pq in zip(s['intervals'],pr['intervals']):
            assert q['original']==pq['original'] and [q['start'],q['end']]==[pq['start'],pq['end']]
            if q['category']!=pq['category']:changes.append(dict(id=q['id'],start=q['start'],end=q['end'],kind=q['original']['original']['kind'],old=pq['category'],new=q['category'],whole_valley=q['whole_valley']))
        rr=dict(id=r['id'],source=r['source'],group=r['group'],status=r['status'],changes=changes,deltas={})
        for tol in ['exact','one_cell','30s']:
            base=set(r['metrics'][tol]['N']['matched_human']);oldhit=set(prev['metrics'][tol]['MP']['matched_human']);newhit=set(r['metrics'][tol]['MP']['matched_human'])
            rr['deltas'][tol]=dict(added=sorted(newhit-oldhit),lost=sorted(oldhit-newhit),old_gain_retained=len((oldhit-base)&newhit),old_gain_lost=len((oldhit-base)-newhit))
        rr['old_mp']=prev['metrics']['one_cell']['MP'];rr['new_mp']=r['metrics']['one_cell']['MP']
        rr['old_strict']=prev['interval_matches']['one_cell']['missing_interval_candidate']['tp']
        rr['new_strict']=r['interval_matches']['one_cell']['missing_interval_candidate']['tp']
        rows.append(rr)
        linked={}
        for q in s['intervals']:
            for point in [q['start'],q['end']]:
                if not s['probes']['N']:continue
                near=min(s['probes']['N'],key=lambda c:(abs(c-point),c))
                if abs(near-point)*r['step_s']<=30:linked.setdefault(('interval',near,point),[]).append(q['id'])
        for q in s['prefixes']:
            p=q['original'];linked.setdefault(('prefix',p['old'],p['new']),[]).append('prefix:'+str(q['index']))
        mapping={p:h for h,p in r['metrics']['30s']['N']['pairs']};valid=set(r['cuts']['ALL']);lo=r['core_start'];dt=r['step_s']
        for (kind,oldpoint,point),origins in sorted(linked.items()):
            pos=dict(id=r['id'],source=r['source'],group=r['group'],kind=kind,old_core=oldpoint,proposed_core=point,origins=origins,step_s=dt,status='no_fixed_reference_correspondence')
            if oldpoint+lo not in r['cuts']['N'] or point+lo not in valid:pos['status']='outside_evaluable_reference'
            elif oldpoint+lo in mapping:
                h=mapping[oldpoint+lo];oe=abs(oldpoint+lo-h);ne=abs(point+lo-h)
                pos.update(status='scored',human_core=h-lo,old_error_s=oe*dt,proposed_error_s=ne*dt,
                  direction='better' if ne<oe else 'worse' if ne>oe else 'equal',old_within_one_cell=oe<=1,proposed_within_one_cell=ne<=1)
            positions.append(pos)
    groups={}
    for sid in ['D1','D2','D3','D4']:
        for group in ['all','random','hard']:
            rr=[r for r in rows if r['source']==sid and r['status']=='scored' and (group=='all' or r['group']==group)]
            groups[sid+'_'+group]=dict(n=len(rr),added=sum(len(r['deltas']['one_cell']['added']) for r in rr),
              lost=sum(len(r['deltas']['one_cell']['lost']) for r in rr),old_gain_retained=sum(r['deltas']['one_cell']['old_gain_retained'] for r in rr),
              strict_missing_old=sum(r['old_strict'] for r in rr),strict_missing_new=sum(r['new_strict'] for r in rr),
              category_changes=dict(Counter(q['old']+' -> '+q['new'] for r in rr for q in r['changes'])),
              positions={kind:position_summary([p for p in positions if p['source']==sid and p['kind']==kind and (group=='all' or p['group']==group)]) for kind in ['interval','prefix']})
    # Mandatory examples are previous observations, explicitly not independently selected.
    for aid in ['D2-act_0170','D2-act_0112']:
        q=routes[aid]['intervals'][0];examples.append(dict(id=aid,kind='known_case',start=q['start'],end=q['end'],candidate=q['id']))
    for sid in ['D1','D2','D3','D4']:
        changed=[(r,q) for r in sorted(rows,key=lambda r:r['id']) if r['source']==sid and r['status']=='scored' for q in r['changes']]
        if changed:
            r,q=changed[0];examples.append(dict(id=r['id'],kind='first_category_change',start=q['start'],end=q['end'],candidate=q['id']))
        for direction in ['better','worse']:
            pp=sorted([p for p in positions if p['source']==sid and p.get('direction')==direction],key=lambda p:(p['id'],p['kind'],p['old_core'],p['proposed_core']))
            if pp:
                p=pp[0];examples.append(dict(id=p['id'],kind='position_'+direction,start=min(p['old_core'],p['proposed_core']),end=max(p['old_core'],p['proposed_core']),position=p))
    B.write(OUT/'comparison.json',dict(created_at=B.now(),registration_sha256=B.sha(REG),records=rows,groups=groups,examples=examples))
    B.write(OUT/'positions.json',dict(created_at=B.now(),records=positions,summary={kind:position_summary([p for p in positions if p['kind']==kind]) for kind in ['interval','prefix']},
      disclosure='conditional on fixed old-cut/reference 30s match; no best-candidate selection, movement or applied accuracy claim'))
    check();print(json.dumps({sid:groups[sid+'_all'] for sid in ['D1','D2','D3','D4']},ensure_ascii=False,indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
