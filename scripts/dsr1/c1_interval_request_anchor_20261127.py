"""On-grid explicit shape requests and a matched-template timing comparison."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import c1_internal_condition_preflight_20261127 as prep
from c1_internal_condition_resolution_20261127 import resample

OUT=prep.bridge.ROOT/'artifacts_local/c1_interval_request_anchor_20261127'


def encode(items,n,dt):
    records=[]
    for item in items:
        a,b=item['start'],item['end']
        if type(a) is not int or type(b) is not int or not 0<=a<b<=n:
            raise ValueError('bounds must be grid aligned')
        records.append(dict(key=item['key'],kind=item['kind'],start_s=a*dt,width_s=(b-a)*dt))
    return dict(n=n,dt=dt,intervals=records)


def decode(request):
    n,dt=request['n'],request['dt']
    rows=[]
    for item in request['intervals']:
        a=item['start_s']/dt; size=item['width_s']/dt
        if not float(a).is_integer() or not float(size).is_integer() or not 0<=a<a+size<=n:
            raise ValueError('explicit interval outside grid')
        rows.append(dict(key=item['key'],kind=item['kind'],start=int(a),end=int(a+size)))
    return rows


def describe(slots):
    lengths=np.array([s['n'] for s in slots]);means=np.array([s['mean'] for s in slots])
    high=means>=1000
    indices=np.flatnonzero(high[1:]!=high[:-1])+1
    signature=tuple(bool(high[j]) for j in [0,*indices])
    knots=np.r_[0,np.cumsum(lengths)[indices-1],lengths.sum()]
    common=np.log1p([lengths.sum(),np.average(means,weights=lengths),max(s['peak'] for s in slots)])
    return signature,knots,common


def warp(mask,src,dst):
    # Integrate the binary source cells over each mapped destination cell.
    x=np.interp(np.arange(dst[-1]+1),dst,src)
    integral=np.interp(x,np.arange(len(mask)+1),np.r_[0,np.cumsum(mask)])
    return np.clip(np.diff(integral)/np.diff(x),0,1)


def iou(real,pred):
    union=np.maximum(real,pred).sum()
    return float(np.minimum(real,pred).sum()/union) if union else None


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    prior=prep.prior;freeze=prior.audit.load(prep.link.freeze)
    snap=prior.audit.load(prior.audit.SNAP)
    refs={r['id']:[{k:q[k] for k in ('key','kind','start','end')} for q in r['subshape'] if q['status'] in ('keep','adjust')] for r in snap['records']}
    prior.write_once(OUT/'protocol.json',dict(code=prep.bridge.sha(Path(__file__)),snapshot=prep.bridge.sha(prior.audit.SNAP),
        design='Compare whole train-activity templates. Raw nearest on duration/mean/peak with train-only SD. For timed-slot requests prefer matching sequence of high/nonhigh coarse slot means (>=1000 W); nearest standardized distance then ID. Same selected template for global vs linear warp between corresponding internal high transitions; no anchors or incompatible topology -> same global warp. No raw target power for planning. Global-only requests cannot supply internal anchors.',
        score='soft union-occupancy IoU at original grid; equal donor weight. Indicative subset only. Explicit input is timed interval list with overlap, kind and identity; check exact grid roundtrip separately.'))
    rb,inv=prior.fresh.helpers()
    result={};explicit={};summary={};plots=[]
    for sid in rb.source_ids():
        index=prior.audit.load(prep.OUT/(sid+'.json'))
        route=freeze['routes'][sid+'|A']
        reqfile=prep.bridge.ROOT/route['requests']/route['tag']/'requests.json'
        assert prep.bridge.sha(reqfile)==route['requests_json_sha256']
        reqs={r['request_id']:r for r in prior.audit.load(reqfile)['requests']}
        bank=defaultdict(list)
        for row in inv[sid]:
            if row['cycle_id'] not in index['excluded']:
                bank[row['cycle_id']].append(dict(start=int(row['start_sample']),n=int(row['samples']),mean=float(row['mean_power_w']),peak=float(row['max_power_w'])))
        templates={uid:describe(sorted(v,key=lambda q:q['start'])) for uid,v in bank.items()}
        scale=np.std([v[2] for v in templates.values()],axis=0);scale[scale==0]=1
        cache={}
        def mask_for(uid):
            if uid not in cache:
                a,p,_,_,route_data=prior.fresh.calculate(rb,inv,sid,uid)
                base=prior.fresh.layers(a,route_data)['subshape']
                cache[uid]=np.max(prep.hints(len(p),base+prior.additions(p,a['step_s'],base)),axis=0)
            return cache[uid]
        unique={};requests=[]
        for entry in index['requests']:
            q=reqs[entry['request']]; uid=q['support_activity_id']; aid=sid+'-'+uid;dt=q['sample_seconds']
            slots=[dict(n=s['length_samples'],mean=s['mean_w'],peak=s['peak_w']) for s in q['runs']]
            signature,knots,features=describe(slots); n=int(knots[-1])
            rank=lambda u:(np.linalg.norm((features-templates[u][2])/scale),u)
            raw=min(templates,key=rank)
            compatible=[u for u,t in templates.items() if t[0]==signature]
            chosen=min(compatible,key=rank) if compatible else raw
            sk=templates[chosen][1]; mask=mask_for(chosen)
            assert len(mask)==sk[-1] and chosen not in index['excluded']
            whole=resample(mask,n);raw_pred=resample(mask_for(raw),n)
            has_anchor=bool(compatible and len(knots)>2)
            anchored=warp(mask,sk,knots) if has_anchor else whole.copy()
            # Human coordinates enter only after all three plans are computed.
            packet=encode(refs[aid],n,dt);decoded=decode(packet)
            assert decoded==refs[aid]
            explicit[aid]=packet;human=np.zeros(n)
            for r in decoded:human[r['start']:r['end']]=1
            historical_bins=[]
            for l,r in zip(np.r_[0,np.cumsum([s['n'] for s in slots])[:-1]],np.cumsum([s['n'] for s in slots])):
                piece=human[l:r];historical_bins.extend(resample(resample(piece,16),len(piece)))
            row=dict(activity=aid,raw_template=raw,selected=chosen,anchor_available=has_anchor,
                train_knots=sk.tolist(),requested_knots=knots.tolist(),plain=iou(human,raw_pred),matched_global=iou(human,whole),
                matched_anchor=iou(human,anchored),explicit16=iou(human,historical_bins),request=entry['request'])
            requests.append(row)
            if aid in unique:
                assert all(row[k]==unique[aid][k] for k in row if k!='request')
            else:
                unique[aid]=row
                if has_anchor:
                    plots.append((row['matched_anchor']-row['matched_global'],aid,rb.replay_activity(sid,uid)['power_w'],dt,human,whole,anchored,knots))
        values=list(unique.values())
        avg=lambda key:float(np.mean([r[key] for r in values]))
        changes=np.array([r['matched_anchor']-r['matched_global'] for r in values])
        summary[sid]=dict(requests=len(requests),activities=len(values),anchors=sum(r['anchor_available'] for r in values),
            explicit_intervals=sum(len(refs[r['activity']]) for r in values),global_only=avg('plain'),same_template_global=avg('matched_global'),
            same_template_anchored=avg('matched_anchor'),mean16=avg('explicit16'),gain=int(sum(changes>1e-9)),loss=int(sum(changes< -1e-9)))
        result[sid]=requests
    prior.write_once(OUT/'requests_explicit.json',explicit)
    prior.write_once(OUT/'results.json',dict(summary=summary,requests=result))
    print(summary)
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    for ax,(delta,aid,p,dt,h,g,z,k) in zip(axes,[max(plots,key=lambda v:v[0]),min(plots,key=lambda v:v[0])]):
        mins=np.arange(len(p))*dt/60
        ax.plot(mins,p,color='#37475b',lw=.8); ax.set_ylim(-max(p)*.1,max(p)*1.65)
        for y,m,col,name in [(.94,h,'#168070','人工区间'),(.84,g,'#a76828','全活动缩放'),(.74,z,'#3870b1','高平台对齐')]:
            active=m>=.5
            for i,(l,r) in enumerate(np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)):
                ax.plot(np.array([l,r])*dt/60,[y,y],transform=ax.get_xaxis_transform(),lw=4,color=col,label=name if i==0 else None,solid_capstyle='butt')
        for edge in k[1:-1]:ax.axvline(edge*dt/60,color='gray',lw=.8,ls=':')
        ax.set_title(f'{aid}    Δ IoU {delta:+.3f}',loc='left');ax.set_xlabel('活动内时间 / 分钟');ax.set_ylabel('功率 / W')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.savefig(OUT/'anchor_examples.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
