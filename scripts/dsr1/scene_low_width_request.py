"""A consent-aware low-slot edit for a selected native-grid programme."""
import hashlib
import json
from numbers import Integral, Real

import numpy as np

from low_slot_energy_feasibility import analyse
from low_slot_replay_20261202 import describe, spans
from scene_low_slot_api import cap_long_runs, eligible_slots


def _effects(w, y, dt):
    shoulder=(w<10)&(y>=10)&(y<11)
    runs=spans(shoulder)
    return dict(actual_width_s=int(describe(y,dt)[2])*dt,
                delta_wh=float(np.sum(y-w,dtype=float)*dt/3600),
                new_shoulder_s=int(shoulder.sum())*dt,
                longest_new_shoulder_s=max((int(b-a)*dt for a,b in runs),default=0))


def _valid(w, y, k, dt):
    a,b=describe(w,dt),describe(y,dt)
    def deep_count(v):
        return sum((j-i)*dt>=20 for i,j in spans(v<10))
    return (b[2]==k and (a[0],a[1],a[3])==(b[0],b[1],b[3])
            and deep_count(w)==deep_count(y) and np.array_equal(w[[0,-1]],y[[0,-1]])
            and abs(y.sum()-w.sum()) <= .05*w.sum())


def apply_low_width(base_w, *, dt, slot, requested_s, programme_id, accept_offer=None):
    """Shorten the longest <10 W run in the specified full <200 W slot.

    Slots are half-open sample coordinates. The 5% energy budget is relative
    to the original slot. A preview never modifies the caller's array.
    """
    base=np.asarray(base_w)
    if (base.ndim!=1 or not len(base) or base.dtype.kind not in "fiu"
            or not np.isfinite(base).all() or np.min(base)<0):
        raise ValueError("Expected a finite nonnegative real power vector")
    if isinstance(dt,bool) or not isinstance(dt,Integral) or dt<=0:
        raise ValueError("Expected positive integer grid seconds")
    dt=int(dt)
    if (isinstance(requested_s,bool) or not isinstance(requested_s,Real)
            or not np.isfinite(requested_s) or requested_s<=0):
        raise ValueError("Expected finite positive request seconds")
    if not isinstance(programme_id,str) or not programme_id:
        raise ValueError("Missing programme ID")
    req=float(requested_s)
    output=base.copy()
    meta=dict(programme_id=programme_id,requested_s=req,dt=dt,status="unsupported",offer=None,delta_wh=0.)
    def refused(reason):
        if accept_offer is not None:
            raise ValueError("Offer does not match this programme and request")
        meta["reason"]=reason
        return output,meta
    if not isinstance(slot,(tuple,list)) or len(slot)!=2 or any(
        isinstance(i,bool) or not isinstance(i,Integral) for i in slot
    ):
        return refused("explicit_slot_required")
    a,b=map(int,slot)
    meta["slot"]=[a,b]
    if (a,b) not in eligible_slots(base,dt):
        return refused("not_a_complete_eligible_slot")
    w=base[a:b].astype(float)
    old=int(describe(w,dt)[2])
    meta.update(original_width_s=old*dt,actual_width_s=old*dt,
                energy_budget_wh=float(.05*w.sum()*dt/3600))
    if req<20 or req>old*dt:
        return refused("requires_deep_valley_shortening")
    k=int(np.ceil(req/dt))
    bound,_,_=analyse(w,k)
    meta["minimum_added_wh"]=float(bound*dt/3600) if np.isfinite(bound) else None
    candidate=cap_long_runs(w,k,dt)
    def deliver(y,status,reason):
        output[a:b]=y
        np.testing.assert_array_equal(output[a:b],y)
        meta.update(_effects(w,y,dt),status=status,reason=reason)
        return output,meta
    if req==k*dt and _valid(w,candidate,k,dt):
        if accept_offer is not None:
            raise ValueError("No offer required for this request")
        return deliver(candidate,"exact","native_width" if k==old else "adjacent_fill")
    if np.all(w<10):
        return refused("no_adjacent_level")
    budget=.05*w.sum()
    # Budget for nested, centred retained runs is monotone in their width.
    # Validate the proposed waveform separately, including both endpoints.
    lo,hi=k,old
    while lo<hi:
        mid=(lo+hi)//2
        _,_,soft=analyse(w,mid)
        if abs(soft.sum()-w.sum())<=budget:
            hi=mid
        else:
            lo=mid+1
    for width in range(lo,old+1):
        adj=cap_long_runs(w,width,dt)
        if _valid(w,adj,width,dt):
            y,method=adj,"adjacent_fill"
            break
        _,_,soft=analyse(w,width)
        if _valid(w,soft,width,dt):
            y,method=soft,"measured_shoulder"
            break
    else:
        return refused("no_valid_edit")
    if width==old:
        return refused("only_original_width_supported")
    effects=_effects(w,y,dt)
    digest=hashlib.sha256(base.astype("<f8").tobytes()).hexdigest()
    key=json.dumps([programme_id,digest,a,b,dt,req,method,width,
                    hashlib.sha256(y.astype("<f8").tobytes()).hexdigest()])
    token=hashlib.sha256(key.encode()).hexdigest()
    meta["offer"]=dict(id=token,method=method,**effects)
    meta["reason"]=("below_minimum_energy" if bound>budget else
                    "off_grid" if req!=k*dt else "guard_or_adjacent_cost")
    if accept_offer is None:
        meta["status"]="offered"
        return output,meta
    if accept_offer!=token:
        raise ValueError("Offer does not match this programme and request")
    return deliver(y,"accepted","explicit_acceptance")
