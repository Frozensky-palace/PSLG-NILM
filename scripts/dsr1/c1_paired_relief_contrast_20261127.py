"""One fixed, symmetric peak/valley proposal contrast on training-side replay."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, peak_widths
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import c1_two_level_fresh_train_20261119 as fresh
import c1_author_interval_overlap_20261127 as audit

OUT = fresh.ROOT / 'artifacts_local/c1_paired_relief_contrast_20261127'
SETTINGS = dict(low_ceiling_w=200, median_cells=3, min_prominence_w=15,
                relative_height=.8, min_span_s=12, duplicate_iou=.5)


def iou(a,b):
    intersection = max(0, min(a['end'],b['end']) - max(a['start'],b['start']))
    return intersection / (a['end']-a['start']+b['end']-b['start']-intersection)


def additions(power, dt, original):
    cfg=SETTINGS
    edges=np.flatnonzero(np.diff(np.r_[False,power<cfg['low_ceiling_w'],False]))
    options=[]
    for start,end in edges.reshape(-1,2):
        local=median_filter(power[start:end],size=cfg['median_cells'],mode='nearest')
        for sign,kind in [(1,'bump'),(-1,'dip')]:
            y=sign*local
            peaks,props=find_peaks(y,prominence=cfg['min_prominence_w'])
            if not len(peaks):
                continue
            widths=peak_widths(y,peaks,rel_height=cfg['relative_height'],
                               prominence_data=tuple(props[k] for k in ('prominences','left_bases','right_bases')))
            for left,right,height in zip(widths[2],widths[3],props['prominences']):
                a=int(start+math.floor(left)); b=int(start+math.ceil(right)+1)
                if (b-a)*dt>=cfg['min_span_s']:
                    options.append(dict(start=a,end=b,kind=kind,prominence_w=float(height)))
    accepted=[]
    for q in sorted(options,key=lambda x:(-x['prominence_w'],x['start'],x['end'])):
        if not any(iou(q,r)>=cfg['duplicate_iou'] for r in [*original,*accepted]):
            accepted.append(q)
    return sorted(accepted,key=lambda q:q['start'])


def match(pred,ref,threshold):
    score=np.array([[iou(p,r) for r in ref] for p in pred]).reshape(len(pred),len(ref))
    ok=score>=threshold
    ii,jj=linear_sum_assignment(ok*(1+min(score.shape)+score),maximize=True)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if ok[i,j]]


def write_once(file,data):
    text=json.dumps(data,ensure_ascii=False,indent=2)
    if file.exists():
        assert file.read_text(encoding='utf8')==text,file
    else:
        file.write_text(text,encoding='utf8')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old_rows={r['id']:r for r in audit.load(audit.FROZEN)['records']}
    snap=audit.load(audit.SNAP)
    assert fresh.B.sha(audit.SNAP).startswith('4db3ae7f5415')
    review={r['id']:r for r in snap['records']}
    assert set(old_rows)==set(review)
    pool=audit.load(fresh.OUT/'exposure_audit.json')['population']
    picks=[]
    for source in fresh.NAMES:
        choices=[r['id'] for r in pool if r['source']==source and r['eligible'] and r['id'] not in review]
        picks+=sorted(choices,key=lambda aid:hashlib.sha256(('relief-probe-v1|'+aid).encode()).digest())[:12]
    write_once(OUT/'design.json',dict(settings=SETTINGS,rule_sha=fresh.B.sha(Path(__file__)),primary_iou=.5,
        sensitivity=[.3,.7],snapshot=fresh.B.sha(audit.SNAP),baseline=fresh.B.sha(audit.FROZEN),
        transfer_ids=picks,review_ids=sorted(review),scope='additional training activities measure workload only',
        definition='one-to-one interval overlap; unmatched additions are review burden proxies; no location-dependent thresholds'))
    rb,inventory=fresh.helpers()
    totals={};rows={}; plotdata=[]
    for aid in sorted(review)+picks:
        sid,uid=aid[:2],aid[3:]
        wave=rb.replay_activity(sid,uid)
        p,dt=wave['power_w'],wave['step_s']
        if aid in review:
            assert wave['waveform_sha256']==old_rows[aid]['power_sha256']
            original=old_rows[aid]['layers']['subshape']
        else:
            a,_,_,_,route=fresh.calculate(rb,inventory,sid,uid)
            original=fresh.layers(a,route)['subshape']
        extra=additions(p,dt,original)
        block='review' if aid in review else 'transfer'
        c=totals.setdefault(block+sid,Counter())
        c.update(dict(activities=1,baseline=len(original),extra=len(extra)))
        row=dict(extra=extra,baseline=original,step_s=dt,wave_sha256=wave['waveform_sha256'])
        if aid in review:
            refs=[q for q in review[aid]['subshape'] if q['status'] in ('keep','adjust')]
            missing=[q for q in refs if q['key'].startswith('manual-') and not any(iou(q,r)>0 for r in original)]
            hits=match(extra,missing,.5)
            c.update(dict(missing=len(missing),recovered=len(hits),matched_extra=len(match(extra,refs,.5))))
            row['recovered']=[dict(extra=i,manual=missing[j]['key']) for i,j in hits]
            for threshold in (.3,.5,.7):
                c[f'before{threshold}']+=len(match(original,refs,threshold))
                c[f'after{threshold}']+=len(match(original+extra,refs,threshold))
            c['references']+=len(refs)
            if sid=='D3':
                tail=max((q for q in refs if q['key'].startswith('manual-')),key=lambda q:q['end'])
                if tail in missing:
                    c['missing_last_manual']+=1
                    c['recovered_last_manual']+=any(missing[j]==tail for _,j in hits)
            if aid=='D3-act_0008':
                plotdata=[p,dt,original,extra,refs]
        rows[aid]=row
    assert sum(c['missing'] for c in totals.values())==55
    write_once(OUT/'scores.json',dict(totals=totals,activities=rows))
    p,dt,old,new,ref=plotdata
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
    for ax,(lo,hi,title) in zip(axes,[(88,147,'活动中段的两侧低谷'),(288,340,'活动后段的低谷')]):
        axis=lambda x:np.asarray(x)*dt/60
        ax.plot(axis(np.arange(lo,hi)+.5),p[lo:hi],color='#263444')
        for y,qs,color,label in [(1.05,old,'#916532','原建议'),(.95,new,'#2c64a2','新增建议'),(.85,ref,'#208369','人工区间')]:
            ax.plot([],[],color=color,lw=4,label=label)
            for q in qs:
                if q['start']<hi and q['end']>lo:
                    ax.plot(axis([q['start'],q['end']]),[y,y],transform=ax.get_xaxis_transform(),lw=4,color=color,clip_on=False)
        ax.set_xlim(*axis([lo,hi])); ax.set_ylim(-5,max(p[lo:hi])*1.45+8)
        ax.set_ylabel('功率 / W');ax.set_xlabel('活动内时间 / 分钟');ax.set_title(title,loc='left',pad=14)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.suptitle('REFIT 洗碗机 0008 · 真实训练曲线');fig.legend(handles,labels,loc='outside lower center',ncol=3)
    fig.savefig(OUT/'refit_contrast.png',dpi=150);plt.close(fig)
    print(json.dumps(totals))


if __name__=='__main__':
    main()
