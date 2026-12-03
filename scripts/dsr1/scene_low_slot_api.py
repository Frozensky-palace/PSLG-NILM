"""Realize a low-power request inside a selected historical programme."""
from collections import Counter
import numbers
import numpy as np
from low_slot_replay_20261202 import describe, guarded, resize, spans
from low_slot_position_20261202 import move, third


def eligible_slots(w, dt):
    return [(int(a),int(b)) for a,b in spans(w<200) if (b-a)*dt>=60]


def cap_long_runs(w,goal,dt,diagnosis=None):
    def reject(reason):
        if diagnosis is not None:diagnosis.append(reason)
        return w
    before=describe(w,dt)
    if goal*dt<20 or goal>=before[2]:
        return reject("outside_edit_scope")
    y=w.copy()
    low=spans(w<10)
    for a,b in low:
        if b-a<=goal:continue
        if a==0 and b==len(w):return reject("no_adjacent_level")
        extra=b-a-goal
        left=0 if a==0 else extra if b==len(w) else extra//2
        right=extra-left
        if left:y[a:a+left]=w[a-1]
        if right:y[b-right:b]=w[b]
    after=describe(y,dt)
    old_count=sum((b-a)*dt>=20 for a,b in low)
    new_count=sum((b-a)*dt>=20 for a,b in spans(y<10))
    if (after[:2]!=before[:2] or after[2]!=goal or after[3]!=before[3]
        or old_count!=new_count or not np.array_equal(w[[0,-1]],y[[0,-1]])):
        return reject("structure_guard")
    if abs(y.sum()-w.sum())>.05*w.sum():return reject("energy_guard")
    return y


def render_cycle(base_w, donor_slots, request=None, dt=1, all_long_runs=False):
    """donor_slots maps activity IDs to a list of numeric low-slot arrays, or one array."""
    base=np.asarray(base_w)
    if dt<=0 or base.ndim!=1 or not len(base) or not np.isfinite(base).all() or base.min()<0:
        raise ValueError("Invalid base cycle")
    output=base.copy()
    meta=dict(status="fallback",reason="",donor=None,slot_index=None,left=None,right=None)
    def fail(reason):
        meta["reason"]=reason
        return output,meta
    bounds=eligible_slots(base,dt)
    if not bounds:return fail("no_eligible_slot")
    a,b=max(bounds,key=lambda pair:pair[1]-pair[0]);n=b-a
    meta.update(left=a,right=b)
    candidates=[]
    for uid,arrays in donor_slots.items():
        if isinstance(arrays,np.ndarray):arrays=[arrays]
        for index,w in enumerate(arrays):
            if not n/2<=len(w)<=2*n:continue
            candidates.append((abs(n-len(w)),uid,index,w))
    candidates.sort(key=lambda item:item[:3])
    if request is None:
        features=[];seen=set()
        for _,uid,_,arr in candidates:
            if uid in seen:continue
            seen.add(uid);features.append(describe(resize(arr,n),dt)[:3])
            if len(features)==5:break
        if not features:return fail("no_automated_estimate")
        f=np.array(features)
        request=dict(deep=bool(f[:,0].mean()>.5),bump=bool(f[:,1].mean()>.5),
                     width_s=int(np.median(f[:,2]))*dt)
        meta["estimate_donors"]=len(features)
    req=dict(request);meta["request"]=req
    if not {"deep","bump","width_s"}<=req.keys() or req.keys()-{"deep","bump","width_s","third"}:
        raise ValueError("Expected deep, bump, width_s and optional third")
    if not all(isinstance(req[k],(bool,np.bool_)) for k in ("deep","bump")):
        raise ValueError("Type flags must be booleans")
    width=req["width_s"]
    if not isinstance(width,numbers.Real) or not np.isfinite(width) or width<0 or width>n*dt or width/dt!=int(width/dt):
        return fail("unrepresentable_width")
    goal=int(width/dt)
    if req.get("third") not in (None,0,1,2) or (req.get("third") is not None and not req["deep"]) or req["deep"]!=(width>=20) or (req["bump"] and not req["deep"]):
        return fail("incompatible_fields")
    if not candidates:return fail("no_duration_support")
    energy=base.sum()
    band=np.digitize(base[[a,b-1]],[10,30])
    counts=Counter()
    for _,uid,index,w in candidates:
        mapped=resize(w,n)
        y,_=guarded(mapped,goal,dt)
        if all_long_runs and describe(y,dt)[2]!=goal:
            y=cap_long_runs(mapped,goal,dt)
        prop=describe(y,dt)
        if prop[:3]!=(req["deep"],req["bump"],goal):
            counts["type_or_width"]+=1;continue
        if req.get("third") is not None:
            y,_=move(y,dt,req["third"])
            if third(describe(y,dt),n)!=req["third"]:
                counts["third"]+=1;continue
        if not np.array_equal(band,np.digitize(y[[0,-1]],[10,30])):
            counts["endpoint_bands"]+=1;continue
        if abs(y.sum()-base[a:b].sum())>.05*energy:
            counts["energy"]+=1;continue
        output[a:b]=y
        meta.update(status="supported",reason="satisfied",donor=uid,slot_index=index)
        return output,meta
    meta["rejections"]=dict(counts)
    return fail("no_joint_support")
