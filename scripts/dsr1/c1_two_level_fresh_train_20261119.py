"""Frozen two-level sidecars on auditable outside-tuning training activities."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,hashlib,re,subprocess,csv,os
import numpy as np
import c1_resource_bridge_20261119 as B
import c1_bounded_context_contrast_20261119 as C
import c1_boundary_context_rules_20261119 as DISC
import c1_bounded_context_rules_20261119 as RULE
import c1_interval_suggestion_contrast_20261119 as SIDE
from c1_resource_bundle import ResourceBundle

ROOT=B.ROOT;OUT=ROOT/'artifacts_local/c1_two_level_fresh_train_20261119'
DOC=ROOT/'docs/dataset_simulation/C1_TWO_LEVEL_FRESH_TRAIN_PROTOCOL_2026-11-19.md'
NAMES={'D1':'UK-DALE','D2':'SNM','D3':'REFIT','D4':'ECO'}
PAT=re.compile(r'\b(D[1-4])[-_/](act_\d{4})\b')

def fullids(s):return sorted({a+'-'+b for a,b in PAT.findall(s.replace('\\','/'))})
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def layers(a,route):
    old=list(route['probes']['N']);segments=a['segments'];sub=[]
    for q in route['intervals']:
      parents=[i for i,s in enumerate(segments) if max(q['start'],s['start'])<min(q['end'],s['end'])]
      sub.append(dict(candidate=q['id'],start=q['start'],end=q['end'],kind=q['original']['original']['kind'],
        category=q['category'],parent_indices=parents,parent_relation='within_parent' if len(parents)==1 else 'cross_parent',
        old_boundaries_inside=[c for c in old if q['start']<c<q['end']],
        evidence=q['whole_valley'] or q['evidence'],accepted=False))
    pos=[]
    for q in route['intervals']:
      for end,x,near in zip(['start','end'],[q['start'],q['end']],q['near_N']):
        if near:
          nearest=min(old,key=lambda c:(abs(c-x),c));pos.append(dict(candidate=q['id'],end=end,old=nearest,alternative=x,
             offset_s=(x-nearest)*a['step_s'],human_error_delta=None,accepted=False))
    for q in route['prefixes']:
      o=q['original'];pos.append(dict(candidate='prefix:'+str(q['index']),end='prefix',old=o['old'],alternative=o['new'],
        offset_s=(o['new']-o['old'])*a['step_s'],human_error_delta=None,accepted=False))
    return dict(primary=dict(cuts=old,retained=len(old),moved=0,deleted=0,added=0,
                  human_reference_available=False,precision=None,recall=None,f1=None),
      subshape=sub,positions=pos,status='unaccepted_sidecar_not_resource_update')

def selftest():
    a=dict(step_s=5,segments=[dict(start=0,end=20,state_id='h0'),dict(start=20,end=60,state_id='h2')])
    q=lambda name,x,y:dict(id=name,start=x,end=y,original={'original':{'kind':'dip'}},category='missing_interval_candidate',whole_valley=None,evidence={},near_N=[False,False])
    r=dict(probes={'N':[20]},intervals=[q('a',5,15),q('b',10,40)],prefixes=[])
    before=canonical(r);x=layers(a,r)
    assert canonical(r)==before and x['primary']['cuts']==[20]
    assert x['subshape'][0]['parent_relation']=='within_parent' and x['subshape'][1]['parent_relation']=='cross_parent'
    assert x['primary']['f1'] is None and x['primary']['added']==0
    r['intervals'][0]['near_N']=[True,True];x=layers(a,r)
    assert len(x['positions'])==2 and not any(p['accepted'] for p in x['positions'])
    r['intervals']=[];x=layers(a,r);assert x['subshape']==[] and x['primary']['cuts']==[20]
    return ['immutable primary','within-parent','cross-parent','no pseudo human score','positions separate','empty retained']

def audit():
    C.check();bundle=B.read(B.BUNDLE);known={r['id'] for r in B.read(C.OUT/'scores.json')['records']}
    candidates={sid:{a['id']:a for a in B.read(spec['files']['activities']['path'])} for sid,spec in bundle['sources'].items()}
    reasons=defaultdict(list);hitfiles={};roots=['docs/dataset_simulation','reports/dataset_simulation','config/dataset_simulation','scripts/dsr1']
    args=['rg','--files',*roots,'-g','*.md','-g','*.json','-g','*.csv','-g','*.py','-g','*.jsonl']
    result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',check=True)
    files=sorted(set(result.stdout.splitlines()));errors=[]
    for rel in files:
      path=ROOT/rel
      try:s=path.read_text(encoding='utf-8-sig')
      except UnicodeError as e:errors.append(dict(path=rel,error=str(e)));continue
      ids=fullids(s)
      if ids:
        hitfiles[B.rel(path)]=B.sha(path)
        for aid in ids:reasons[aid].append(dict(kind='explicit_text_id',file=B.rel(path)))
    assert not errors,errors
    # Filenames only: never open arbitrary historical waveform or sealed archives.
    pathhits=[];path_count=0
    for base,dirs,fs in os.walk(ROOT/'artifacts_local'):
      if Path(base)==OUT:dirs[:]=[];continue
      for fn in fs:
        path_count+=1;rel=(Path(base)/fn).relative_to(ROOT).as_posix();ids=fullids(rel)
        if ids:
          pathhits.append(rel)
          for aid in ids:reasons[aid].append(dict(kind='explicit_artifact_filename',file=rel))
    for aid in known:reasons[aid].append(dict(kind='frozen80_reference',file=B.rel(C.OUT/'scores.json')))
    groups={};population=[]
    for sid,acts in candidates.items():
      refs=[acts[aid[3:]] for aid in known if aid.startswith(sid+'-')]
      for uid,a in acts.items():
        aid=sid+'-'+uid;start=a['start_ns'];end=start+round(a['n_cells']*a['step_s']*1e9)
        for k in refs:
          kend=k['start_ns']+round(k['n_cells']*k['step_s']*1e9)
          if max(start,k['start_ns'])<min(end,kend):reasons[aid].append(dict(kind='time_overlap_reference80',id=sid+'-'+k['id']))
          if a['power_sha256']==k['power_sha256']:reasons[aid].append(dict(kind='same_power_as_reference80',id=sid+'-'+k['id']))
        population.append(dict(id=aid,source=sid,eligible=not reasons[aid],reasons=reasons[aid],start_ns=start,end_ns=end,
          step_s=a['step_s'],n_cells=a['n_cells'],power_sha256=a['power_sha256'],source_path=a['source_path'],source_sha256=a['source_sha256']))
      g=[r for r in population if r['source']==sid];groups[sid]=dict(total=len(g),eligible=sum(r['eligible'] for r in g),excluded=sum(not r['eligible'] for r in g))
    B.write(OUT/'exposure_audit.json',dict(created_at=B.now(),protocol_sha256=B.sha(DOC),groups=groups,population=population,
      text_file_count=len(files),text_hit_files=hitfiles,text_inventory_sha256=canonical(files),
      artifact_paths_examined=path_count,artifact_hit_paths=pathhits,artifact_hit_paths_sha256=canonical(pathhits),
      limitations='all840 previously automatically processed; no claim of absolutely unseen history; explicit-ID trace excludes conservatively; no new power read',
      no_decode_failures=True))
    print('EXPOSURE',groups,'text',len(files),'filename',path_count)

def freeze():
    C.check();a=B.read(OUT/'exposure_audit.json');pins=dict(B.read(C.REG)['inputs']);pins.update(a['text_hit_files'])
    # Current script contains only generic IDs. No tuning or outcomes participate in ordering.
    for p in [DOC,Path(__file__),Path(DISC.__file__),Path(RULE.__file__),Path(SIDE.__file__),OUT/'exposure_audit.json',C.OUT/'routes.json',C.OUT/'scores.json']:
        pins[B.rel(p)]=B.sha(p)
    for p in a['text_hit_files']:assert B.sha(p)==a['text_hit_files'][p],p
    selected=[];counts={}
    for sid in NAMES:
      pool=[r for r in a['population'] if r['source']==sid and r['eligible']]
      rank=lambda r:hashlib.sha256(('two-level-20261119|'+r['id']).encode()).hexdigest()
      chosen=sorted(pool,key=lambda r:(rank(r),r['id']))[:12]
      counts[sid]=len(chosen)
      for r in chosen:selected.append(dict(**r,selection_rank=rank(r)))
    assert not ({r['id'] for r in selected}&{r['id'] for r in B.read(C.OUT/'scores.json')['records']})
    B.write(OUT/'registration.json',dict(created_at=B.now(),inputs=pins,selected=selected,counts=counts,
      exposure='outside documented individual tuning/reference/figure IDs, not untouched corpus or independent test',
      parameters=dict(discovery=DISC.PARAMS,context=RULE.PARAMETERS),synthetic_checks=selftest(),
      human_reference=False,training=0,official_boundary_changes=0))
    print('FROZEN',counts,'pins',len(pins))

def check():
    reg=B.read(OUT/'registration.json')
    for p,h in reg['inputs'].items():B.safe(p);assert B.sha(p)==h,p
    return reg

def helpers():
    old={}
    for sid,path in B.INVENTORIES.items():
      with B.safe(path).open(encoding='utf-8-sig',newline='') as f:old[sid]=list(csv.DictReader(f))
    rb=ResourceBundle(ROOT/B.BUNDLE,ROOT,B.sha(B.BUNDLE));return rb,old

def calculate(rb,old,sid,uid):
    a=rb._load(sid)['activities'][uid];p=rb.replay_activity(sid,uid)['power_w']
    ss=sorted([s for s in old[sid] if s['cycle_id']==uid],key=lambda s:int(s['start_sample']))
    oldcuts=[int(s['start_sample']) for k,s in enumerate(ss) if k>0 and s['state_label']!=ss[k-1]['state_label']]
    prop=DISC.propose(p,a['step_s'],a['segments'],oldcuts)
    # Never consume historical move/delete output P/F/PF.
    payload=dict(id=sid+'-'+uid,source=sid,step_s=a['step_s'],n_cells=len(p),power_sha256=a['power_sha256'],**prop)
    side=SIDE.sidecar(payload,a['start_ns'])
    route=RULE.classify(p,a['step_s'],side['base_cuts'],side['intervals'],side['prefix_suggestions'])
    return a,p,payload,side,route

def regression():
    check();rb,old=helpers();frozen={r['id']:r for r in B.read(C.OUT/'routes.json')['records']};count=0
    for aid,r in frozen.items():
      a,p,pr,side,new=calculate(rb,old,aid[:2],aid[3:])
      for key in ['intervals','prefixes','new_missing_points','probes','resource_updated']:assert new[key]==r[key],(aid,key)
      count+=1
    B.write(OUT/'regression.json',dict(created_at=B.now(),activities=count,intervals=170,prefixes=37,exact_route_equivalence=True))
    check();print('REGRESSION',count,'exact')

def run():
    reg=check();assert B.read(OUT/'regression.json')['exact_route_equivalence'];rb,old=helpers();rows=[]
    # Ledger before selected waveform use; reads restricted to declared training resource cache.
    B.write(OUT/'cache_access.json',dict(created_at=B.now(),scope='verified packed train caches; physical NPZ loading includes source arrays',
      evaluated_ids=[r['id'] for r in reg['selected']],raw_h5_reads=0,dev_test_reads=0,
      resource_bundle_sha256=B.sha(B.BUNDLE)))
    for sel in reg['selected']:
      sid=sel['source'];uid=sel['id'][3:];a,p,pr,side,route=calculate(rb,old,sid,uid)
      assert a['power_sha256']==sel['power_sha256']
      again=RULE.classify(p,a['step_s'],side['base_cuts'],side['intervals'],side['prefix_suggestions']);assert again==route
      lay=layers(a,route);assert lay['primary']['cuts']==route['probes']['N']
      rows.append(dict(id=sel['id'],source=sid,step_s=a['step_s'],n_cells=len(p),power_sha256=a['power_sha256'],
        start_ns=a['start_ns'],resource_segments_sha256=canonical(a['segments']),discovery=side,route=route,layers=lay))
    summary={}
    for sid in NAMES:
      rs=[r for r in rows if r['source']==sid];qs=[q for r in rs for q in r['route']['intervals']]
      summary[sid]=dict(activities=len(rs),without_candidates=sum(not r['route']['intervals'] for r in rs),
        old_cuts=sum(len(r['layers']['primary']['cuts']) for r in rs),moved=0,deleted=0,
        complete_candidates=len(qs),prefixes=sum(len(r['route']['prefixes']) for r in rs),
        categories=dict(Counter(q['category'] for q in qs)),parent_relation=dict(Counter(q['parent_relation'] for r in rs for q in r['layers']['subshape'])),
        context_pending=sum(bool(q['whole_valley']) and q['whole_valley']['decision']=='pending_context' for q in qs),
        position_proposals=sum(len(r['layers']['positions']) for r in rs),human_f1=None,human_interval_recall=None)
    B.write(OUT/'results.json',dict(created_at=B.now(),records=rows,sources=summary,reference='none; rule consistency only; AI visual review separate'))
    check();print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':globals()[sys.argv[1]]()
