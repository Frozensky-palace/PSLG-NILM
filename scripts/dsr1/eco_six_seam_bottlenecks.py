"""Factor the six missing local donor pairs, keeping the original programme immutable."""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eco_joint_valley_planner import BASE, BASELINE, METER, EPS, fingerprint, masks, slots_of

ROOT=Path("runs/dsr1")
PRIOR=ROOT/"eco_valley_donor_extension_20261203"
OUT=ROOT/"eco_six_seam_bottlenecks_20261203"
GATES=("width","deep","raised","left_fall","right_fall")


def runs(x):
    edges=np.flatnonzero(np.diff(np.r_[False,x,False].astype("int8")))
    return edges[::2],edges[1::2]


def layer_metrics(mask,starts,wanted,minimum):
    """Compare clipped native runs with the frozen original label, in source coordinates."""
    n=len(wanted)
    a,b=runs(mask)
    ra,rb=runs(wanted)
    first=np.searchsorted(b,starts,side="right")
    stop=np.searchsorted(a,starts+n,side="left")
    count=stop-first
    duration=count==len(ra)
    valid=np.ones(len(starts),bool)
    if len(a):
        for ix in (first,stop-1):
            k=ix.clip(0,len(a)-1)
            retained=np.minimum(b[k],starts+n)-np.maximum(a[k],starts)
            valid &= (count==0)|(retained>=minimum)
        for j,expected in enumerate(rb-ra):
            k=(first+j).clip(0,len(a)-1)
            duration &= np.minimum(b[k],starts+n)-np.maximum(a[k],starts)==expected
    else:
        duration[:]=len(ra)==0
    c=np.r_[0,np.cumsum(mask,dtype=np.int32)]
    overlap=np.zeros(len(starts),np.int32)
    for left,right in zip(ra,rb):
        overlap+=c[starts+right]-c[starts+left]
    mismatch=c[starts+n]-c[starts]+int(wanted.sum())-2*overlap
    return mismatch,valid,duration&valid


def low_windows(waves,n,first_slot,target):
    chunks=[]
    for uid,w in waves.items():
        if len(w)<n:
            continue
        high=np.zeros(len(w),bool)
        for a,b in METER.spans(w):
            high[a:b]=True
        s=np.arange(len(w)-n+1)
        c=np.r_[0,np.cumsum(high)]
        possible=(c[s+n]==c[s])&(w[s+n-1]<1000)
        if not first_slot:
            possible &= w[s]<1000
        s=s[possible]
        values=dict(uid=uid,a=s,first=w[s],last=w[s+n-1])
        for lab,mask,orig,minimum in zip(("deep","raised"),masks(w,1),target,(20,10)):
            diff,valid,duration=layer_metrics(mask,s,orig,minimum)
            values[lab+"_diff"]=diff
            values[lab+"_valid"]=valid
            values[lab+"_duration"]=duration
            values[lab]=(diff==0)&valid
        chunks.append(pd.DataFrame(values))
    return pd.concat(chunks,ignore_index=True)


def count_pairs(low_last,high_first,lower,upper):
    ordered=np.sort(low_last)
    # Query by the same direct subtraction as the frozen implementation at endpoints.
    positions=[]
    for h in high_first:
        lo=np.searchsorted(ordered,h-upper,side="left")
        hi=np.searchsorted(ordered,h-lower,side="right")
        while lo>0 and h-ordered[lo-1]<=upper: lo-=1
        while lo<len(ordered) and h-ordered[lo]>upper: lo+=1
        while hi<len(ordered) and h-ordered[hi]>=lower: hi+=1
        while hi>0 and h-ordered[hi-1]<lower: hi-=1
        positions.append(max(0,hi-lo))
    return int(sum(positions))


def minimum_releases(counts,gates):
    found=[]
    for n in range(len(gates)+1):
        for drop in combinations(gates,n):
            d=frozenset(drop)
            if any(k<=d for k in found): continue
            if counts[frozenset(set(gates)-d)]:
                found.append(d)
    return ";".join("+".join(g for g in gates if g in d) or "none" for d in found) or "no_witness"


def best_by(df,cols):
    return None if df.empty else df.sort_values(cols+["uid","a"],kind="stable").iloc[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inventory=pd.read_csv(PRIOR/"training_inputs.csv").set_index("activity_id")
    keep=inventory[inventory.role.isin(["early","disjoint"])]
    waves={}
    for uid,r in keep.iterrows():
        path=BASE/"activities"/(uid+".npz")
        assert fingerprint(path)==r.sha256
        with np.load(path) as z:
            waves[uid]=z["grid_power_w"]
    plans=json.loads((BASELINE/"platform_edit_pieces.json").read_text())
    prev=ROOT/"eco_joint_valley_planner_20261203"
    bounds=json.loads((prev/"provenance.json").read_text())["range_w"]
    lower,upper=bounds
    j=pd.read_csv(PRIOR/"joins.csv").query("lane=='disjoint_inventory' and mode=='joint' and status=='no_local_pair'")
    assert len(j)==45
    high=pd.DataFrame([dict(uid=uid,a=a,b=b,width=b-a,first=w[a],last=w[b-1])
                       for uid,w in waves.items() for a,b in METER.spans(w)])
    rows=[]; factorial=[]; duration_rows=[]; witnesses=[]; curves={}
    for (template,pos),g in j.groupby(["template","pos_s"]):
        req=g.request.iloc[0]
        with np.load(prev/"waves.npz") as z: base=z[req+"__old"]
        slot=slots_of(plans[req],base)
        i=next(k for k,c in enumerate(slot) if c[0]==pos)
        begin,_,old_low,_=slot[i-1]
        _,stop,old_high,_=slot[i]
        lo=base[begin:pos];hi=base[pos:stop]
        assert np.array_equal(waves[old_low.uid][old_low.a:old_low.b],lo)
        assert np.array_equal(waves[old_high.uid][old_high.a:old_high.b],hi)
        target=masks(lo,1)
        low=low_windows(waves,len(lo),begin==0,target)
        for lane,ids in (("early19",keep.query("role=='early'").index),("expanded27",keep.index)):
            L=low[low.uid.isin(ids)].reset_index(drop=True)
            H=high[high.uid.isin(ids)].reset_index(drop=True)
            lf=np.ones(len(L),bool) if begin==0 else np.isclose(L["first"],lo[0],rtol=0,atol=EPS)
            rf=np.isclose(H["last"],hi[-1],rtol=0,atol=EPS)
            width=H.width.to_numpy()==len(hi)
            count_lookup={}
            for w,d,m,f,e in product([False,True],repeat=5):
                lok=np.ones(len(L),bool)
                hok=np.ones(len(H),bool)
                if d: lok &= L.deep
                if m: lok &= L.raised
                if f: lok &= lf
                if e: hok &= rf
                if w: hok &= width
                npair=count_pairs(L.loc[lok,"last"].to_numpy(),H.loc[hok,"first"].to_numpy(),lower,upper)
                active=frozenset(k for k,v in zip(GATES,(w,d,m,f,e)) if v)
                count_lookup[active]=npair
                factorial.append(dict(template=template,pos_s=pos,inventory=lane,width=w,deep=d,raised=m,
                    left_fall=f,right_fall=e,left_windows=int(lok.sum()),right_platforms=int(hok.sum()),
                    rise_valid_pairs=npair))
            for dl,ml in product(("off","duration","exact"),repeat=2):
                ok=np.ones(len(L),bool)
                for lab,lvl in (("deep",dl),("raised",ml)):
                    if lvl!="off":
                        ok &= L[lab if lvl=="exact" else lab+"_duration"]
                duration_rows.append(dict(template=template,pos_s=pos,inventory=lane,deep=dl,raised=ml,
                    left_windows=int(ok.sum()),distinct_activities=L[ok].uid.nunique(),
                    center=count_pairs(L.loc[ok,"last"],H.loc[width,"first"],lower,upper),
                    both_outer_falls=count_pairs(L.loc[ok&lf,"last"],H.loc[width&rf,"first"],lower,upper)))
            exact=L.deep&L.raised
            assert exact.sum()==width.sum()==1 and not count_lookup[frozenset(GATES)]
            wrose=(hi[0]-L["last"]).between(lower,upper)
            hrose=(H["first"]-lo[-1]).between(lower,upper)
            L=L.assign(mismatch=L.deep_diff+L.raised_diff,left_fall_error=0 if begin==0 else abs(L["first"]-lo[0]))
            H=H.assign(width_error=abs(H.width-len(hi)),right_fall_error=abs(H["last"]-hi[-1]))
            near_left=L[wrose&L.deep_valid&L.raised_valid]
            near_right=H[hrose]
            wid_right=best_by(near_right,["width_error","right_fall_error"])
            fit_right=best_by(H[hrose&rf],["width_error"])
            min_fall_right=best_by(near_right,["right_fall_error","width_error"])
            fit_left=best_by(L[wrose&L.deep_valid&L.raised_valid&lf],["mismatch"])
            keep_raised=best_by(L[wrose&L.deep_valid&L.raised&lf],["deep_diff"])
            alt_left=best_by(near_left,["mismatch","left_fall_error"])
            label=f"T{template}_{pos}"
            def witness(row,kind):
                if row is None: return
                side="left" if "left" in kind else "right"
                n=len(lo) if side=="left" else int(row.width)
                y=waves[row.uid][row.a:row.a+n]
                rise=hi[0]-y[-1] if side=="left" else y[0]-lo[-1]
                assert lower<=rise<=upper
                rec=dict(template=template,pos_s=pos,inventory=lane,kind=kind,uid=row.uid,start_s=row.a,
                    stop_s=row.a+n,rise_w=rise,first_w=y[0],last_w=y[-1])
                if side=="left":
                    dd,mm=(masks(y,1)!=target).sum(axis=1)
                    assert dd==row.deep_diff and mm==row.raised_diff
                    rec.update(deep_changed_s=dd,raised_changed_s=mm,outer_fall_error_w=row.left_fall_error)
                else: rec.update(width_delta_s=n-len(hi),outer_fall_error_w=row.right_fall_error)
                witnesses.append(rec)
                if lane=="expanded27":curves[label+"__"+kind]=y
            for cand,kind in ((wid_right,"right_nearest_width"),(min_fall_right,"right_nearest_exit"),(fit_right,"right_outer_exact"),
                              (keep_raised,"left_keep_raised"),
                              (alt_left,"left_nearest_mask"),(fit_left,"left_outer_exact")):
                witness(cand,kind)
            curves[label+"__original_left"]=lo
            curves[label+"__original_right"]=hi
            rows.append(dict(template=template,pos_s=pos,request_example=req,occurrences=len(g),inventory=lane,
                left_s=len(lo),right_s=len(hi),old_rise_w=hi[0]-lo[-1],
                old_left_first_w=lo[0],old_left_last_w=lo[-1],old_right_first_w=hi[0],old_right_last_w=hi[-1],
                required_left_last_min=max(0,hi[0]-upper),required_left_last_max=min(1000,hi[0]-lower),
                required_right_first_min=max(1000,lo[-1]+lower),required_right_first_max=lo[-1]+upper,
                protect_left_fall=begin!=0,deep_runs=len(runs(target[0])[0]),deep_seconds=int(target[0].sum()),
                raised_runs=len(runs(target[1])[0]),raised_seconds=int(target[1].sum()),
                deep_run_lengths_s=json.dumps((runs(target[0])[1]-runs(target[0])[0]).tolist()),
                raised_run_lengths_s=json.dumps((runs(target[1])[1]-runs(target[1])[0]).tolist()),
                all_low_windows=len(L),deep_exact_windows=int(L.deep.sum()),raised_exact_windows=int(L.raised.sum()),
                both_exact_windows=int(exact.sum()),all_high_platforms=len(H),width_exact=int(width.sum()),
                matching_right_rise=int(hrose.sum()),matching_right_rise_and_fall=int((hrose&rf).sum()),
                unchanged_right_min_mask_change=None if fit_left is None else int(fit_left.mismatch),
                unchanged_right_min_mask_any_start=None if alt_left is None else int(alt_left.mismatch),
                unchanged_left_min_width_change=None if wid_right is None else int(wid_right.width_error),
                unchanged_left_min_width_keep_fall=None if fit_right is None else int(fit_right.width_error),
                minimal_center_releases=minimum_releases(count_lookup,GATES[:3]),
                minimal_protected_releases=minimum_releases(count_lookup,GATES)))
    for name,data in (("positions",rows),("factorial",factorial),("duration",duration_rows),("near_witnesses",witnesses)):
        pd.DataFrame(data).to_csv(OUT/(name+".csv"),index=False)
    np.savez_compressed(OUT/"real_pieces.npz",**curves)
    consent=keep[["role","start_utc","end_utc","sha256"]]
    consent.to_csv(OUT/"inventory.csv")
    df=pd.DataFrame(rows).query("inventory=='expanded27'")
    print(df[["template","pos_s","left_s","right_s","deep_seconds","raised_seconds","minimal_center_releases","minimal_protected_releases",
              "unchanged_right_min_mask_change","unchanged_left_min_width_change","unchanged_left_min_width_keep_fall"]].to_string(index=False))


if __name__=="__main__": main()
