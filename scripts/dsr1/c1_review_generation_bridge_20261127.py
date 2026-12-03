"""Score archived Lane C outputs on matched author-reviewed training activities."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.signal import find_peaks, peak_widths
import matplotlib.pyplot as plt

import c1_paired_relief_contrast_20261127 as prior
from c1_resource_bundle import ResourceBundle

bridge=prior.fresh.B
root=bridge.ROOT
out=root/'artifacts_local/c1_review_generation_bridge_20261127'
run=Path('runs/dsr1/c1_dw_controlled_realized_20261102')
freeze=root/'config/dataset_simulation/c1c_lane_c_generation_freeze_2026-11-02.json'
manifest=root/run/'c1c_output_manifest.json'


def peaks(wave,dt):
    # Both sides of a peak have to be observed within the low-power run.
    result=[]
    for left,right in np.flatnonzero(np.diff(np.r_[False,wave<200,False])).reshape(-1,2):
        y=wave[left:right]
        idx,props=find_peaks(y,prominence=5)
        if len(idx):
            widths=peak_widths(y,idx,rel_height=.5)[0]*dt
            result.extend((int(left+i),float(h),float(w)) for i,h,w in zip(idx,props['prominences'],widths))
    return result


def flank(candidates,a,b,dt):
    options=[x for x in candidates if (x[0]<a or x[0]>=b) and min(abs(x[0]-a),abs(x[0]-(b-1)))*dt<=60]
    return min(options,key=lambda x:(min(abs(x[0]-a),abs(x[0]-(b-1))),-x[1],x[0]),default=None)


def avg(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def main():
    out.mkdir(exist_ok=True,parents=True)
    inputs=prior.audit.load(freeze); manifests=prior.audit.load(manifest)
    assert bridge.sha(freeze)==manifests['freeze_sha256']
    old_design=prior.audit.load(prior.OUT/'design.json')
    assert bridge.sha(prior.audit.SNAP)==old_design['snapshot'] and bridge.sha(prior.audit.FROZEN)==old_design['baseline']
    snap=prior.audit.load(prior.audit.SNAP)
    reviews={r['id']:r for r in snap['records']}
    originals={r['id']:r for r in prior.audit.load(prior.audit.FROZEN)['records']}
    prior.write_once(out/'protocol_v2.json',dict(code=bridge.sha(Path(__file__)),freeze=bridge.sha(freeze),manifest=bridge.sha(manifest),
        review=bridge.sha(prior.audit.SNAP),selection='all reviewed donors among all archived requests, no result filter',
        scope='exploratory reused training donors and same requests across historical models',
        metrics='Each accepted interval, including manual and other: true <10 W mask IoU when donor contains low; absolute low-duration error on all; low centroid error when both contain low. Adjacent peak: nearest donor peak outside interval within 60 s, prominence >=5 W in <200 W run; nearest same-side generated peak within 30 s of donor peak. Height=prominence, width=half-prominence. Missing peak stays in detection denominator. Energy absolute Wh per whole request.',
        weights='average intervals within request, then repeated requests within donor with equal seed counts, then equally weight eligible donors within source; conditional metrics omit undefined means.'))
    bundle=ResourceBundle(root/bridge.BUNDLE,root,bridge.sha(bridge.BUNDLE))
    rows=[];links={};examples=[];source_summary={}
    for sid in sorted(prior.fresh.NAMES):
        models={iid:m for iid,m in inputs['models'].items() if m['source']==sid}
        assert len(models)==6
        routes=[]; rids=[]
        for arm in ('A','B'):
            route=inputs['routes'][sid+'|'+arm];tag=route['tag']
            path=root/route['requests']/tag/'requests.json'
            assert bridge.sha(path)==route['requests_json_sha256']
            reqs=prior.audit.load(path)['requests']
            routes.append({q['request_id']:(q['support_activity_id'],q['sample_seconds'],q['total_samples']) for q in reqs})
            assert len(routes[-1])==len(reqs)==200
        assert routes[0]==routes[1]
        rp=inputs['reuse'][tag]['R'];assert bridge.sha(root/rp['path'])==rp['sha256_file']
        sources={'R':('R',None,root/rp['path'])}
        for iid,m in models.items():
            asset=manifests['outputs'][iid]; path=root/'artifacts_local/dsr1_c1_lane_c_20261102/tree'/run/asset['path']
            assert bridge.sha(path)==asset['sha256']
            sources[iid]=(m['arm'],m['seed'],path)
        waves={}
        for iid,(_,_,path) in sources.items():
            with np.load(path,allow_pickle=False) as z:
                assert set(z.files)==set(routes[0])
                waves[iid]={rid:z[rid] for rid,(uid,_,_) in routes[0].items() if sid+'-'+uid in reviews}
        for rid,(uid,dt,n) in routes[0].items():
            aid=sid+'-'+uid
            if aid not in reviews:continue
            rec=originals[aid]; replay=bundle.replay_activity(sid,uid); real=waves['R'][rid]
            assert np.array_equal(real,replay['power_w']) and real.shape==(n,)
            assert rec['step_s']==dt==replay['step_s'] and rec['start_ns']==replay['grid_start_ns'] and rec['power_sha256']==replay['waveform_sha256']
            links[rid]=dict(aid=aid,start_ns=rec['start_ns'],dt=dt,sha=rec['power_sha256'],n=n)
            refs=[q for q in reviews[aid]['subshape'] if q['status'] in ('keep','adjust')]
            realpeaks=peaks(real,dt)
            for iid,(arm,seed,_) in sources.items():
                wave=waves[iid][rid]
                assert wave.shape==real.shape and np.isfinite(wave).all()
                found=peaks(wave,dt); measurements=[]
                for q in refs:
                    a,b=q['start'],q['end']; low=real[a:b]<10; pred=wave[a:b]<10
                    d=flank(realpeaks,a,b,dt); g=None
                    if d:
                        eligible=[z for z in found if (z[0]<a if d[0]<a else z[0]>=b) and abs(z[0]-d[0])*dt<=30]
                        g=min(eligible,key=lambda z:(abs(z[0]-d[0]),-z[1],z[0]),default=None)
                    measurements.append(dict(key=q['key'],a=a,b=b,kind=q['kind'],true_low_s=int(low.sum()*dt),
                        generated_low_s=int(pred.sum()*dt),duration_abs_s=abs(int(low.sum())-int(pred.sum()))*dt,
                        iou=float((low&pred).sum()/(low|pred).sum()) if low.any() else None,
                        centroid_abs_s=abs(np.flatnonzero(low).mean()-np.flatnonzero(pred).mean())*dt if low.any() and pred.any() else None,
                        donor_peak=d,matched_peak=g,hit=int(bool(g)) if d else None,
                        height_abs_w=abs(d[1]-g[1]) if g else None,width_abs_s=abs(d[2]-g[2]) if g else None))
                rows.append(dict(source=sid,activity=aid,request=rid,arm=arm,seed=seed,
                    real_energy_wh=float(real.sum()*dt/3600),energy_abs_wh=float(abs(wave.sum()-real.sum())*dt/3600),intervals=measurements))
            if sid=='D3' and aid=='D3-act_0008' and not examples:
                ref=max(refs,key=lambda q:q['end'])
                for iid,(arm,seed,_) in sources.items():
                    if arm=='R' or seed==42:examples.append((arm,waves[iid][rid],dt,ref))
    for sid in prior.fresh.NAMES:
        for arm in ['R','A','B']:
            group=[r for r in rows if r['arm']==arm and r['source']==sid]
            donors=sorted({r['activity'] for r in group})
            stats=dict(donors=len(donors),requests=len({r['request'] for r in group}))
            for metric in ['iou','duration_abs_s','centroid_abs_s','hit','height_abs_w','width_abs_s','energy_abs_wh']:
                by=defaultdict(list)
                for r in group:
                    v=r[metric] if metric=='energy_abs_wh' else avg([z[metric] for z in r['intervals']])
                    by[r['activity']].append(v)
                values=[avg(v) for v in by.values()]
                stats[metric]=avg(values)
                stats[metric+'_n_donors']=sum(v is not None for v in values)
            source_summary[sid+arm]=stats
            if arm=='R':
                assert (stats['iou']==1 if stats['iou_n_donors'] else stats['iou'] is None) and stats['energy_abs_wh']==0 and stats['duration_abs_s']==0
    prior.write_once(out/'paired.json',dict(summary=source_summary,links=links,rows=rows))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for arm,wave,dt,q in sorted(examples,key=lambda z:z[0],reverse=True):
        a,b=q['start'],q['end'];l=max(0,a-10);h=min(len(wave),b+18)
        ax.plot((np.arange(l,h)+.5)*dt/60,wave[l:h],label={'R':'真实回放','A':'粗表示生成','B':'分层表示生成'}[arm])
    ax.axvspan(a*dt/60,b*dt/60,color='#318472',alpha=.13,label='人工内部区间')
    ax.axhline(10,color='grey',ls=':',label='10 W');ax.legend();ax.set_xlabel('活动内时间 / 分钟');ax.set_ylabel('功率 / W');ax.set_title('REFIT 0008 · 同请求、种子 42 的历史输出')
    fig.savefig(out/'refit.png',dpi=150);plt.close(fig)
    for key,s in source_summary.items():print(key, s['donors'],s['requests'],*[round(s[k],3) if s[k] is not None else None for k in ['iou','duration_abs_s','hit','height_abs_w','width_abs_s','energy_abs_wh']])


if __name__=='__main__':main()
