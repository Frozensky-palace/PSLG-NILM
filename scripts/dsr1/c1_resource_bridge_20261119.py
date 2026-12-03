"""Frozen author-reference/resource bridge. Cache-only; no learning or generation."""
from pathlib import Path
import ast, csv, hashlib, json, zipfile, sys
from datetime import datetime, timezone
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts_local/c1_resource_bridge_20261119'
REG = OUT / 'registration.json'
AUDIT = 'config/dataset_simulation/c1_dw_human_reference_audit_2026-11-01.json'
BUNDLE = 'config/dataset_simulation/c1_resource_bundle_2026-11-18.json'
FREEZE = 'artifacts_local/c1_dw_human_audit_20261101/collection_freeze.json'
ZIP = 'artifacts_local/c1_dw_human_audit_20261101/author_review_snapshot.zip'
META = 'artifacts_local/c1_assisted_review_20261101/author_feedback/display_metadata.json'
CURVES = 'artifacts_local/c1_assisted_review_20261101/author_feedback/display_curves.npz'
SELECT = 'config/dataset_simulation/c1_dw_annotation_selection_2026-10-31/selection_all.json'
MATCHER = 'scripts/dsr1/c1_dw_match_v2.py'
INVENTORIES = {
 'D1':'runs/dsr1/c1_dw_pool_20261031/dw_ukdale_h1m6/state_library_dw_ukdale_h1m6/state_inventory.csv',
 'D2':'runs/dsr1/c1_dw_d2_pool_20261031/dw_snm_b01m1/state_library_dw_snm_b01m1/state_inventory.csv',
 'D3':'runs/dsr1/c1_dw_pool_20261031/dw_refit_b15m7/state_library_dw_refit_b15m7/state_inventory.csv',
 'D4':'runs/dsr1/c1_pool_20261030/dw_eco_b2m5/state_library_dw_eco_b2m5/state_inventory.csv'}

def read(p): return json.loads((ROOT / p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
def now(): return datetime.now(timezone.utc).isoformat()
def rel(p): return Path(p).resolve().relative_to(ROOT).as_posix()
def safe(p):
    q=(ROOT / p).resolve()
    if not q.is_relative_to(ROOT) or q.suffix.lower() in {'.h5','.hdf5'} or 'datasets' in q.parts:
        raise ValueError('outside registered cache scope: '+str(p))
    return q

def load_matcher():
    # Import ONLY the frozen pure function, not the instrument's dataset loaders.
    tree=ast.parse((ROOT / MATCHER).read_text(encoding='utf-8'))
    fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='max_match')
    env=dict(np=np, linear_sum_assignment=linear_sum_assignment, BIG=10**12, PAIR_SCALE=10**6)
    exec(compile(ast.Module(body=[fun],type_ignores=[]),MATCHER,'exec'),env)
    return env['max_match']
MATCH=load_matcher()

def metrics(h,p,tol):
    m=MATCH(h,p,tol); tp=m['tp'];fp=len(m['fp']);fn=len(m['fn'])
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                matched_human=[h[i] for i,j in m['pairs']],
                pairs=[[h[i],p[j]] for i,j in m['pairs']],unmatched=[p[j] for j in m['fp']])

def label_array(segs,n):
    a=np.empty(n,dtype='<U16');cursor=0
    for s in segs:
        lo,hi=int(s['start']),int(s['end'])
        if lo!=cursor or not lo<hi<=n: raise ValueError('partition gap/overlap')
        a[lo:hi]=str(s['state_id']);cursor=hi
    if cursor!=n: raise ValueError('incomplete partition')
    return a

def edges(labels,valid):
    return (np.flatnonzero((labels[1:]!=labels[:-1]) & valid[1:] & valid[:-1])+1).tolist()

def integrate(t,p,q):
    """Independent piecewise-linear integral at integer-ns query edges."""
    origin=int(t[0]);x=(t-origin).astype(float)/1e9;y=(q-origin).astype(float)/1e9
    if y[0]<x[0] or y[-1]>x[-1]: raise ValueError('cache does not bracket grid')
    acc=np.r_[0,np.cumsum(np.diff(x)*(p[:-1]+p[1:])/2)]
    k=np.clip(np.searchsorted(x,y,side='right')-1,0,len(x)-2)
    dx=y-x[k]; slope=(p[k+1]-p[k])/(x[k+1]-x[k])
    v=acc[k]+p[k]*dx+slope*dx*dx/2
    return np.diff(v)/np.diff(y)

def register():
    cohort=read(AUDIT)['activities'];bundle=read(BUNDLE)
    pins=[AUDIT,BUNDLE,FREEZE,ZIP,META,CURVES,SELECT,MATCHER,rel(__file__),
          'scripts/dsr1/c1_resource_bundle.py',
          'docs/dataset_simulation/C1_NEXT_RESOURCE_BRIDGE_CONTRAST_2026-11-19.md',
          'docs/dataset_simulation/C1_RESOURCE_MODEL_LONG_GOAL_2026-11-16.md',
          'docs/dataset_simulation/C1_LOWPOWER_EXTERNAL_REVIEW_GUIDE_2026-11-12.md']+list(INVENTORIES.values())
    for sid,spec in bundle['sources'].items():
        pins += [f['path'] for f in spec['files'].values()]
        acts={a['id']:a for a in read(spec['files']['activities']['path'])}
        for row in cohort:
            if row['source']==sid:
                pins.append(rel(acts[row['id'][3:]]['source_path']))
    for p in pins: safe(p)
    normal=[r['id'] for r in cohort if r['boundary']['1']['fp']==0 and r['boundary']['1']['fn']==0 and len(r['human_shape_boundaries'])>0]
    write(REG,dict(created_at=now(),purpose='paired descriptive resource quality; no training',
        inputs={p:sha(p) for p in sorted(set(pins))},cohort=[r['id'] for r in cohort],
        normal_ids=normal,
        rules=dict(primary_tolerance='1 native grid cell',auxiliary=['0 cells','30 seconds exact; floor(30/step) cells'],
          matching='frozen max_match AST only; max cardinality then minimum distance',
          missing='frozen author protocol: cell centers within >60s observation gaps excluded',
          identity='raw displayed timestamp/power hash exact; internal raw points exact; grid arrays exact S/N; independent display integration <=1e-6 W',
          semantic='geometric boundaries only; old h2 near-zero/background, NOT new h2 shape equivalence',
          envelopes='maximal human h1/h2 intervals; both endpoints internal and valid; both must be in same global one-to-one matching; internal cuts descriptive',
          normal='old stored fp=fn=0 at 1 cell and nonempty human boundary set, fixed before new scoring',
          new_unmatched='unmatched N cut with no S cut within same tolerance, plus total unmatched N',
          examples='per source lexicographically first activity with gain, loss, new unmatched; union; no substitution',
          exposure='existing assisted single-author development reference; not blind/independent',
          denied=['training','generation','raw continuous inputs','dev','test','REFIT sealed eval'],
          acceptance='any old-correct loss or normal damage => retain candidate; no auto promotion')))
    print('REGISTERED',len(set(pins)),'pins;',len(normal),'normal records')

def verify_pins():
    r=read(REG)
    for p,h in r['inputs'].items():
        if sha(p)!=h: raise ValueError('pin mismatch '+p)
    return r

def identity():
    reg=verify_pins();f=read(FREEZE);meta=read(META);old=read(AUDIT);bundle=read(BUNDLE)
    for p,h in [(ZIP,f['snapshot_sha256']),(META,f['metadata_sha256']),(CURVES,f['curve_cache_sha256']),(SELECT,f['selection_sha256'])]:
        assert sha(p)==h,(p,'historical freeze')
    for sid,p in INVENTORIES.items(): assert sha(p)==f['inventory_sha256'][sid]
    with zipfile.ZipFile(ROOT / ZIP) as z:
        records={aid:json.loads(z.read('current/'+aid+'.json')) for aid in reg['cohort']}
        semantics=json.loads(z.read('reference_set.json'))['labels']
    from c1_resource_bundle import ResourceBundle
    rb=ResourceBundle(ROOT/BUNDLE,ROOT,reg['inputs'][BUNDLE]);rb.verify_all()
    acts={sid:{a['id']:a for a in read(s['files']['activities']['path'])} for sid,s in bundle['sources'].items()}
    results=[]
    with np.load(ROOT / CURVES,allow_pickle=False) as cache:
        for row in old['activities']:
            aid=row['id'];sid=row['source'];uid=aid[3:]; a=acts[sid][uid];i=meta['identities'][aid];r=records[aid]
            result=dict(id=aid,source=sid,group=row['group'],status='identity_blocked')
            try:
                assert i['partition']=='train'
                assert r['human_reviewed'] and r['phase']=='reviewed' and r['reviewer']
                assert r['project_fingerprint']==meta['fingerprint']==f['project_fingerprint']
                assert r['proposal']['source']['data_sha256']==i['data_sha256']
                step_ns=int(round(i['step_s']*1e9));lo=int(i['pre_context_cells']);n=i['n_grid']
                start=int(i['window_start_ns'])+lo*step_ns
                assert (start,n,i['step_s'])==(a['start_ns'],a['n_cells'],a['step_s'])
                assert (lo,lo+n)==(row['core_start'],row['core_end'])
                ts=int(i['window_start_ns'])+np.rint(cache[aid+'__time_s']*1e9).astype(np.int64)
                p=cache[aid+'__power_w'].astype('<f8')
                assert np.all(np.diff(ts)>0) and np.isfinite(p).all()
                assert hashlib.sha256(ts.astype('<i8').tobytes()+p.tobytes()).hexdigest()==i['data_sha256']
                path=rel(a['source_path']); assert sha(path)==a['source_sha256']
                with np.load(safe(path),allow_pickle=False) as src:
                    rt=src['raw_ts_ns'];rp=src['raw_power_w'];gp=src['grid_power_w']
                    assert int(src['grid_start_ns'][0])==start
                    internal=(rt>rt[0])&(rt<rt[-1]);pos=np.searchsorted(ts,rt[internal])
                    assert (pos<len(ts)).all() and np.array_equal(ts[pos],rt[internal])
                    assert np.array_equal(p[pos],rp[internal])
                    # Resource endpoint samples may be interpolated; verify against display interpolation.
                    endpoint_error=float(np.max(np.abs(np.interp((rt[[0,-1]]-start)/1e9,(ts-start)/1e9,p)-rp[[0,-1]])))
                    assert endpoint_error<=1e-6
                    new=rb.replay_activity(sid,uid)['power_w']
                    assert np.array_equal(gp,new)
                    grid=start+np.arange(n+1,dtype=np.int64)*step_ns
                    igrid=integrate(ts,p,grid);diff=float(np.max(np.abs(igrid-gp)))
                    assert diff<=1e-6,('display_grid_difference',diff)
                labels=label_array(r['segments'],row['n_cells'])
                t=cache[aid+'__time_s'];centers=(np.arange(len(labels))+.5)*i['step_s']
                missing=(centers<t[0])|(centers>t[-1])
                for k in np.flatnonzero(np.diff(t)>60): missing|=(centers>t[k])&(centers<t[k+1])
                valid=np.isin(labels,['h0','h1','h2']) & ~missing
                valid[:lo]=False;valid[lo+n:]=False
                hb=edges(labels,valid)
                assert hb==row['human_shape_boundaries'],'human boundary reproduction'
                result.update(status='verified',core_start_ns=start,core_end_ns=int(grid[-1]),step_s=i['step_s'],
                    core_grid_cells=n,core_raw_internal_samples=int(internal.sum()),
                    display_to_grid_max_w=diff,endpoint_max_w=endpoint_error,power_sha256=a['power_sha256'],
                    valid_cells=int(valid.sum()),unknown_core_cells=int(np.sum(labels[lo:lo+n]=='unknown')),
                    record_sha256=hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest())
            except (AssertionError,ValueError,IndexError,KeyError) as e:
                result['reason']=str(e) or 'identity assertion failed'
            results.append(result)
    write(OUT/'identity.json',dict(created_at=now(),registration_sha256=sha(REG),records=results,
          historical_labels=semantics,verified=sum(r['status']=='verified' for r in results),
          annotation_semantics='Only geometric positions and original h1/h2 envelopes; no cross-version state accuracy'))
    print('IDENTITY',sum(r['status']=='verified' for r in results),'/',len(results))
    for r in results:
        if r['status']!='verified':print(r['id'],r['reason'])

def score():
    reg=verify_pins();ids=read(OUT/'identity.json');good={r['id'] for r in ids['records'] if r['status']=='verified'}
    old=read(AUDIT);bundle=read(BUNDLE);rows=[]
    acts={sid:{a['id']:a for a in read(s['files']['activities']['path'])} for sid,s in bundle['sources'].items()}
    inventories={}
    for sid,path in INVENTORIES.items():
        with safe(path).open(encoding='utf-8-sig',newline='') as f: inventories[sid]=list(csv.DictReader(f))
    with zipfile.ZipFile(ROOT/ZIP) as z, np.load(ROOT/CURVES,allow_pickle=False) as cache:
        for oldr in old['activities']:
            aid=oldr['id'];sid=oldr['source'];n=oldr['n_cells'];lo=oldr['core_start'];hi=oldr['core_end'];step=oldr['step_s']
            row=dict(id=aid,source=sid,group=oldr['group'],old_normal=aid in reg['normal_ids'])
            if aid not in good:
                rows.append(dict(row,status='identity_blocked'));continue
            r=json.loads(z.read('current/'+aid+'.json'));h=label_array(r['segments'],n)
            t=cache[aid+'__time_s'];centers=(np.arange(n)+.5)*step
            missing=(centers<t[0])|(centers>t[-1])
            for k in np.flatnonzero(np.diff(t)>60):missing|=(centers>t[k])&(centers<t[k+1])
            valid=np.isin(h,['h0','h1','h2'])&~missing;valid[:lo]=False;valid[hi:]=False
            hb=edges(h,valid);assert hb==oldr['human_shape_boundaries']
            ss=sorted([s for s in inventories[sid] if s['cycle_id']==aid[3:]],key=lambda s:int(s['start_sample']))
            ssegs=[dict(start=int(s['start_sample']),end=int(s['end_sample_exclusive']),state_id=s['state_label']) for s in ss]
            sl=np.full(n,'ctx',dtype='<U16');sl[lo:hi]=label_array(ssegs,hi-lo)
            nl=np.full(n,'ctx',dtype='<U16');nl[lo:hi]=label_array(acts[sid][aid[3:]]['segments'],hi-lo)
            sb=edges(sl,valid);nb=edges(nl,valid);assert sb==oldr['automatic_shape_boundaries']
            row.update(status='scored' if valid.any() else 'no_valid_core',human=hb,S=sb,N=nb,
                       core_start=lo,core_end=hi,step_s=step,valid_cells=int(valid.sum()),scores={})
            for name,tol in [('exact',0),('one_cell',1),('30s',30/step)]:
                sm=metrics(hb,sb,tol);nm=metrics(hb,nb,tol);hs=set(sm['matched_human']);hn=set(nm['matched_human'])
                row['scores'][name]=dict(S=sm,N=nm,gained=sorted(hn-hs),lost=sorted(hs-hn),
                    still_missed=sorted(set(hb)-hn),
                    new_unmatched=[c for c in nm['unmatched'] if not any(abs(c-s)<=tol for s in sb)])
            # Consecutive equal author labels are treated as one envelope.
            starts=np.r_[0,np.flatnonzero(h[1:]!=h[:-1])+1];ends=np.r_[starts[1:],n]
            envelopes=[];excluded=[];matched={arm:set(row['scores']['one_cell'][arm]['matched_human']) for arm in ['S','N']}
            for a,b in zip(starts,ends):
                a=int(a);b=int(b);lab=str(h[a])
                if lab not in ['h1','h2'] or b<=lo or a>=hi:continue
                item=dict(start=a,end=b,label=lab)
                if a not in hb or b not in hb or not valid[a:b].all():
                    excluded.append(dict(item,reason='core_edge_or_unknown_or_observation_gap'));continue
                for arm,pred in [('S',sb),('N',nb)]:
                    item[arm]=dict(both_endpoints=a in matched[arm] and b in matched[arm],
                        internal_cuts=sum(a<c<b for c in pred),
                        crossed_by_block=not any(a<=c<=b for c in pred))
                envelopes.append(item)
            row.update(envelopes=envelopes,excluded_envelopes=excluded)
            rows.append(row)
    groups={}
    for sid in ['D1','D2','D3','D4']:
        for group in ['all','random','hard']:
            rr=[r for r in rows if r['source']==sid and (group=='all' or r['group']==group)]
            usable=[r for r in rr if r['status']=='scored'];g=dict(registered=len(rr),usable=len(usable),scores={})
            for tol in ['exact','one_cell','30s']:
                d={}
                for arm in ['S','N']:
                    sums={k:sum(r['scores'][tol][arm][k] for r in usable) for k in ['tp','fp','fn']}
                    a,b,c=sums.values();d[arm]=dict(sums,precision=a/(a+b) if a+b else None,recall=a/(a+c) if a+c else None,f1=2*a/(2*a+b+c) if 2*a+b+c else None)
                for k in ['gained','lost','still_missed','new_unmatched']: d[k]=sum(len(r['scores'][tol][k]) for r in usable)
                g['scores'][tol]=d
            g['envelopes']={}
            for lab in ['h1','h2']:
                ee=[e for r in usable for e in r['envelopes'] if e['label']==lab]
                g['envelopes'][lab]=dict(n=len(ee),excluded=sum(e['label']==lab for r in rr for e in r.get('excluded_envelopes',[])),
                    **{arm:dict(both=sum(e[arm]['both_endpoints'] for e in ee),internal_cuts=sum(e[arm]['internal_cuts'] for e in ee),crossed=sum(e[arm]['crossed_by_block'] for e in ee)) for arm in ['S','N']})
            normal=[r for r in usable if r['old_normal']]
            g['normal']=dict(n=len(normal),damaged_ids=[r['id'] for r in normal if r['scores']['one_cell']['N']['fp'] or r['scores']['one_cell']['N']['fn']])
            groups[sid+'/'+group]=g
    examples={}
    for sid in ['D1','D2','D3','D4']:
        examples[sid]={}
        for k in ['gained','lost','new_unmatched']:
            found=sorted(r['id'] for r in rows if r['source']==sid and r['status']=='scored' and r['scores']['one_cell'][k])
            examples[sid][k]=found[0] if found else None
    write(OUT/'scores.json',dict(created_at=now(),registration_sha256=sha(REG),identity_sha256=sha(OUT/'identity.json'),
        groups=groups,records=rows,examples=examples,decision='retain research candidate; no automatic promotion or training'))
    print(json.dumps({k:v['scores']['one_cell'] for k,v in groups.items() if k.endswith('/all')},ensure_ascii=False,indent=2))

def selftest():
    # Independent exhaustive search validates cardinality + minimum distance.
    import itertools
    cases=0
    for nt in range(4):
      for np_ in range(4):
       for t in itertools.combinations(range(5),nt):
        for p in itertools.combinations(range(5),np_):
         for tol in [0,1,1.5,2]:
          best=(0,0)
          def walk(i,used,n,d):
            nonlocal best
            if i==len(t):best=min(best,(-n,d));return
            walk(i+1,used,n,d)
            for j,y in enumerate(p):
                if j not in used and abs(t[i]-y)<=tol:walk(i+1,used|{j},n+1,d+abs(t[i]-y))
          walk(0,set(),0,0);m=MATCH(t,p,tol)
          assert (-m['tp'],sum(m['dists']))==best;cases+=1
    assert metrics([1],[3],0)['f1']==0
    assert metrics([],[],1)['f1'] is None
    assert metrics([0],[5],30/7)['tp']==0
    assert edges(np.array(['h0','h2','h0']),np.array([1,0,1],bool))==[]
    for segs in [[dict(start=1,end=2,state_id='h0')],[dict(start=0,end=1,state_id='h0')]]:
        try:label_array(segs,2)
        except ValueError:pass
        else:raise AssertionError('coverage guard')
    t=np.array([0,10,20],dtype=np.int64)*10**9;p=np.array([0.,10.,0.]);q=np.array([0,5,15,20],dtype=np.int64)*10**9
    assert np.allclose(integrate(t,p,q),[2.5,7.5,2.5])
    print('SELFTEST PASS',cases,'exhaustive matching cases + guards/integration')

if __name__=='__main__':
    {'register':register,'identity':identity,'score':score,'selftest':selftest}[sys.argv[1]]()
