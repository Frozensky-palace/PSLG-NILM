"""Measure pure encoding loss and donor-placement error at fixed template identity."""
import numpy as np
from collections import defaultdict
import c1_internal_condition_preflight_20261127 as prep


def resample(x,n):
    edges=np.linspace(0,len(x),n+1)
    return np.diff(np.interp(edges,np.arange(len(x)+1),np.r_[0,np.cumsum(x)]))*n/len(x)


def main():
    out=prep.OUT
    bundle,inv=prep.prior.fresh.helpers()
    references=prep.prior.audit.load(prep.prior.audit.SNAP)['records']
    human={r['id']:[q for q in r['subshape'] if q['status'] in ('keep','adjust')] for r in references}
    result={}
    for sid in bundle.source_ids():
        index=prep.prior.audit.load(out/(sid+'.json'));cache={};by_bins=defaultdict(list);seen=set()
        for req in index['requests']:
            uid=req['donor']
            if uid in seen:continue
            seen.add(uid)
            n=sum(s['n'] for s in req['slots']);target=np.zeros(n)
            for q in human[sid+'-'+uid]:target[q['start']:q['end']]=1
            for bins in (16,32,64):
                offset=0;planned=[];oracle=[]
                for slot in req['slots']:
                    donor=index['train_slots'][slot['template_row']]
                    src=donor['activity']
                    if src not in cache:
                        a,p,_,_,route=prep.prior.fresh.calculate(bundle,inv,sid,src)
                        base=prep.prior.fresh.layers(a,route)['subshape']
                        cache[src]=prep.hints(len(p),base+prep.prior.additions(p,a['step_s'],base))
                    piece=cache[src][:,donor['start']:donor['end']]
                    size=slot['n'];truth=target[offset:offset+size];offset+=size
                    encoded=np.max([resample(m,bins) for m in piece],axis=0)
                    planned.extend(resample(encoded,size))
                    oracle.extend(resample(resample(truth,bins),size))
                score=lambda v:float(np.minimum(target,v).sum()/np.maximum(target,v).sum())
                by_bins[bins].append(dict(donor=uid,template=score(planned),human_reconstruction=score(oracle)))
        result[sid]=by_bins
        print(sid,{bins:[round(np.mean([r[k] for r in rows]),3) for k in ('template','human_reconstruction')] for bins,rows in by_bins.items()})
    prep.prior.write_once(out/'resolution_probe.json',result)


if __name__=='__main__':main()
