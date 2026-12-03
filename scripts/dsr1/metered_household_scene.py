"""Execute a schedule and native-grid appliance programme on a supported measured scene.

Run from the repository root. Pass a JSON request and a new output directory:
python scripts/dsr1/metered_household_scene.py REQUEST.json OUTPUT_DIR
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eco_itinerary_replay import normalize_intervals, render_scene
from scene_low_slot_api import eligible_slots
from scene_low_width_request import apply_low_width
from scene_program_api import ProgrammeBank


ROOT=Path("runs/dsr1")
SCENES={
    "h1e32":("wm_eco_b1m8","act_0094"),
    "e33":("dw_eco_b2m5","act_0019"),
    "e40":("dw_eco_b2m5",None),
}
HOUR=3600
SECOND=10**9


def serial(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


@lru_cache(maxsize=3)
def inputs(scene):
    resource, uid=SCENES[scene]
    if scene=="h1e32":
        directory=ROOT/"eco_exit_opportunity_20261202"
        rows=pd.read_csv(directory/"exits_devices.csv")
        q=pd.Timestamp(rows.loc[rows.id==scene,"q"].iloc[0]).value
        with np.load(directory/"positive_curves.npz") as z:
            mains=z[scene+"_mains"]
            meter=z[scene+"_long"]
    else:
        directory=ROOT/"eco_joint_metered_scene_20261202"
        rows=pd.read_csv(directory/"scenes.csv").set_index("scene_id")
        q=pd.Timestamp(rows.loc[scene,"earlier_exit"]).value
        with np.load(directory/"scenes.npz") as z:
            mains,meter=z[scene+"__mains"],z[scene+"__dw"]
            assert np.all(z[scene+"__tv"]==0)
    folder=ROOT/"c1_adapted_b_20261030"/resource
    manifest=pd.read_csv(folder/"activity_manifest.csv").set_index("activity_id").sort_values("start_ns")
    overlaps=manifest[(manifest.start_ns<q+HOUR*SECOND)&(manifest.end_ns>q)]
    assert list(overlaps.index)==([uid] if uid else [])
    return q,mains,meter,folder,manifest


@lru_cache(maxsize=12)
def early_bank(scene,start):
    q,_,_,folder,manifest=inputs(scene)
    hist=manifest[manifest.end_ns<=(q+start*SECOND)]
    waves={}
    for uid,row in hist.iterrows():
        with np.load(folder/"activities"/(uid+".npz")) as z:
            w=z["grid_power_w"]
            assert z["grid_start_ns"].tolist()==[row.start_ns] and len(w)==row.grid_span_s
            waves[uid]=w
    return ProgrammeBank(waves,1)


@lru_cache(maxsize=3)
def running_bank(scene,start):
    bank=early_bank(scene,start)
    return ProgrammeBank({uid:w for uid,w in bank.waves.items() if len(w)>-start},1)


@lru_cache(maxsize=24)
def manual_opportunities(scene,intervals):
    if scene!="h1e32":
        return np.zeros(HOUR),[]
    base=render_scene(scene,intervals)
    kettle=base["kettle_observed_w"]
    delta=np.zeros(HOUR)
    events=[e for e in base["timeline"] if e["device"]=="kettle"]
    for event in events:
        if event["action"]=="block_start":
            a,b=event["start_s"],event["stop_s"]
            delta[a:b]=base["kettle_scenario_w"][a:b]-kettle[a:b]
    return delta,events


def execute(request):
    allowed={"scene","home_intervals","mode","start_s","seed","programme","low","accept_offer","tv_policy","known_running","programme_preflight"}
    if set(request)-allowed:
        raise ValueError("Unknown scene request fields")
    scene=request["scene"]
    if scene not in SCENES:
        raise ValueError("Supported scene IDs: h1e32, e33, e40")
    intervals=normalize_intervals(request["home_intervals"])
    seed=request.get("seed",0)
    if type(seed) is not int or seed<0:
        raise ValueError("Seed must be a nonnegative integer")
    mode=request.get("mode","observed")
    if mode not in ("observed","planned"):
        raise ValueError("Choose observed or planned")
    if mode=="observed" and any(k in request for k in ("programme","low","start_s","accept_offer")):
        raise ValueError("Programme controls require planned mode")
    if "accept_offer" in request and "low" not in request:
        raise ValueError("An accepted offer requires its original low request")
    resource,uid=SCENES[scene]
    check_program=request.get("programme_preflight",False)
    if type(check_program) is not bool or (check_program and (resource!="dw_eco_b2m5" or
            mode!="planned" or "programme" not in request or "low" in request)):
        raise ValueError("Programme preflight requires an explicit ECO dishwasher programme without a further low-slot edit")
    known_running=request.get("known_running",False)
    if type(known_running) is not bool or (known_running and (uid is None or mode!="planned" or "programme" in request)):
        raise ValueError("known_running only initializes an unknown ongoing native programme")
    q,mains,old,folder,manifest=inputs(scene)
    delta,events=manual_opportunities(scene,tuple(intervals))
    television=None
    if "tv_policy" in request:
        if scene!="e40":
            raise ValueError("Television opportunity is supported only on the e40 idle-TV background")
        from metered_scene_tv import render_tv
        tv,television=render_tv(request["tv_policy"],intervals,seed,q)
        delta=delta+tv
    clock=np.arange(HOUR)
    old_mask=np.zeros(HOUR,dtype=bool)
    start=None
    if uid:
        if "start_s" in request:
            raise ValueError("Observed ongoing cycles keep the actual launch time")
        row=manifest.loc[uid]
        start=int(row.start_ns-q)//SECOND
        old_mask=(clock>=start)&(clock<start+row.grid_points)
    elif mode=="planned":
        start=request["start_s"]
        if type(start) is not int or not 0<=start<HOUR:
            raise ValueError("New launch must be an integer second within this hour")
    receipt=dict(scene=scene,resource=resource,grid_seconds=1,scene_start=str(pd.Timestamp(q,tz="UTC")),
                 intervals=intervals,observed_cycle=uid,start_s=start,mode=mode,short_events=events,
                 evidence="observed opportunity replay" if uid else "metered idle background",
                 programme=None,low=None,television=television)
    if check_program:
        receipt.update(programme_preflight=True,donor_cutoff_utc=str(pd.Timestamp(q+start*SECOND,tz="UTC")),
                       triggered_new_start=start>=0 and any(a<=start<b for a,b in intervals))
    replacement=np.zeros(HOUR)
    sampled=np.array([],dtype=float)
    if mode=="observed":
        action="continue_metered" if uid else "idle_metered"
    elif start>=0 and not any(a<=start<b for a,b in intervals):
        action="blocked_at_start"
    else:
        bank=early_bank(scene,start)
        total_donors=len(bank.waves)
        if known_running:
            bank=running_bank(scene,start)
        base,programme=bank.plan(seed,request.get("programme"),seam_context=resource=="dw_eco_b2m5")
        if check_program and base is not None:
            from eco_scene_program_preflight import select_checked, frozen_limits
            base,programme=select_checked(bank,base,programme,frozen_limits())
        receipt.update(programme=programme,n_early_donors=total_donors,
                       n_after_running_condition=len(bank.waves),known_running=known_running)
        if base is None:
            return dict(**receipt,action="unsupported",reason=programme["reason"],publishable=False,
                        complete=False,control_status="unsupported_programme"),{}
        pieces=programme["pieces"]
        np.testing.assert_array_equal(base,np.concatenate([bank.waves[d][a:b] for d,a,b in pieces]))
        sampled=base
        if "low" in request:
            low=request["low"]
            if not {"slot","width_s"}<=set(low) or set(low)-{"slot","width_s","list_alternatives"}:
                raise ValueError("Expected slot and width_s")
            if type(low.get("list_alternatives",False)) is not bool:
                raise ValueError("list_alternatives must be boolean")
            slot=low["slot"]
            if slot=="longest_below_200":
                feasible=eligible_slots(base,1)
                slot=max(feasible,key=lambda p:p[1]-p[0]) if feasible else None
            sampled,rec=apply_low_width(base,dt=1,slot=slot,requested_s=low["width_s"],
                                        programme_id=f"{scene}/{resource}/{start}/{seed}",
                                        accept_offer=request.get("accept_offer"))
            receipt["low"]=rec
            if rec["status"] in ("offered","unsupported"):
                np.testing.assert_array_equal(base,sampled)
                if low.get("list_alternatives",False):
                    choices=[]
                    for other in eligible_slots(base,1):
                        if list(other)==rec.get("slot"):
                            continue
                        _,info=apply_low_width(base,dt=1,slot=other,requested_s=low["width_s"],
                                               programme_id=rec["programme_id"])
                        if info["status"] in ("exact","offered"):
                            effects=info["offer"] if info["status"]=="offered" else info
                            choices.append(dict(slot=list(other),status=info["status"],
                                proposed_width_s=effects["actual_width_s"],delta_wh=effects["delta_wh"],
                                new_shoulder_s=effects["new_shoulder_s"]))
                    rec["alternative_slots"]=choices
            assert bank.shape(sampled)==programme["shape"]
        new_mask=(clock>=start)&(clock<start+len(sampled))
        union=old_mask|new_mask
        replacement[union]=-old[union]
        replacement[new_mask]+=sampled[clock[new_mask]-start]
        action=("finished_before_window" if start+len(sampled)<=0 else
                "continue_planned" if start<0 else "start_planned")
        receipt.update(elapsed_at_scene_start_s=max(-start,0),
                       visible_programme_seconds=int(new_mask.sum()),
                       visible_programme_wh=float(sampled[clock[new_mask]-start].sum()/3600),
                       full_programme_wh=float(sampled.sum()/3600),
                       programme_sha256=hashlib.sha256(sampled.astype("<f8").tobytes()).hexdigest())
    total=mains+delta+replacement
    minute=total.reshape(60,60).mean(axis=1)
    measured=mains.reshape(60,60).mean(axis=1)
    wh=(minute-measured).sum()/60
    assert np.isclose(wh,(delta+replacement).sum()/3600)
    valid=bool(minute.min()>=0)
    complete=television is None or television["status"]!="unknown_no_hour_state_examples"
    controls="none_requested"
    if "programme" in request or "low" in request:
        if action=="blocked_at_start":
            controls="not_applicable_blocked_start"
        elif receipt["low"] is None or receipt["low"]["status"]=="exact":
            controls="exact"
        else:
            controls={"offered":"alternative_pending","accepted":"alternative_accepted",
                      "unsupported":"original_width_retained"}[receipt["low"]["status"]]
    receipt.update(action=action,physical_minutes=valid,publishable=valid and complete,complete=complete,
                   control_status=controls,
                   negative_seconds=int((total<0).sum()),minimum_minute_w=float(minute.min()),
                   household_wh=float(minute.sum()/60),signed_change_wh=float(wh),
                   manual_change_wh=float(delta.sum()/3600),long_change_wh=float(replacement.sum()/3600),
                   minute_mae_to_meter_w=float(np.abs(minute-measured).mean()),
                   peak_change_w=float(minute.max()-measured.max()))
    return receipt,dict(candidate_minute_w=minute,measured_minute_w=measured,programme_w=sampled)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("request",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    req=json.loads(args.request.read_text(encoding="utf-8-sig"))
    receipt,arrays=execute(req)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/"request.json").write_text(json.dumps(req,indent=2),encoding="utf-8")
    (args.out/"receipt.json").write_text(json.dumps(receipt,default=serial,indent=2),encoding="utf-8")
    if arrays:
        np.savez_compressed(args.out/"curves.npz",**arrays)
    print(receipt["action"],receipt["publishable"],args.out)


if __name__=="__main__":
    main()
