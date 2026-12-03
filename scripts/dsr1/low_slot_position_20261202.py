"""Coarse-third input test on the frozen low-slot donor/width outputs."""
import numpy as np
import pandas as pd
from low_slot_replay_20261202 import OUT,SOURCES,ROOT,describe,resize,guarded

def centre(p,n):
    return (p[4]+p[5])/(2*n)

def third(p,n):
    return int(3*centre(p,n))

def move(y,dt,requested):
    p=describe(y,dt)
    left,right=p[4:]
    if third(p,len(y))==requested:return y,"already"
    if not left or right==len(y):return y,"edge_locked"
    starts=np.arange(1,len(y)-p[2])
    valid=starts[((starts+p[2]/2)*3/len(y)).astype(int)==requested]
    if not len(valid):return y,"no_room"
    new=valid[np.argmin(abs(valid-left))]
    z=np.r_[resize(y[:left],new),y[left:right],resize(y[right:],len(y)-new-p[2])]
    q=describe(z,dt)
    if q[:4]!=p[:4] or third(q,len(y))!=requested or z[0]!=y[0] or z[-1]!=y[-1]:return y,"shape_guard"
    if abs(z.sum()-y.sum())>.05*y.sum():return y,"energy_guard"
    return z,"applied"

def main():
    f=pd.read_csv(OUT/"eligibility.csv")
    records=[];saved={}
    with np.load(OUT/"waves.npz") as bank:
        for sid,(folder,dt) in SOURCES.items():
            donors={}
            for r in f[(f.source==sid)&(f.split=="early")&f.ok].itertuples():
                with np.load(ROOT/"runs/dsr1"/folder/"activities"/(r.activity[3:]+".npz")) as z:
                    donors[r.activity]=z["grid_power_w"][r.left:r.right]
            for r in f[(f.source==sid)&(f.split=="late")&f.ok].itertuples():
                uid=r.activity;x=bank[uid+"__real"];y=bank[uid+"__guarded"]
                truth=describe(x,dt);base=describe(y,dt)
                eligible=truth[0] and base[0]
                pool=sorted(donors,key=lambda k:(abs(len(donors[k])-len(y)),k))[:20]
                neighbors=pool[:5]
                near=[describe(resize(donors[k],len(y)),dt) for k in neighbors]
                positions=[centre(p,len(y)) for p in near if p[0]]
                for arm in ["fixed","auto_third","requested_third","alternate"]:
                    alternate=""
                    z,action=y,("no_common_deep" if not eligible else "baseline")
                    if arm!="fixed" and eligible:
                        if arm in ("requested_third","alternate") or len(positions):
                            slot=third(truth,len(x)) if arm!="auto_third" else int(3*np.median(positions))
                            z,action=move(y,dt,slot)
                            if arm=="alternate" and third(describe(z,dt),len(z))!=slot:
                                endpoint=np.digitize(y[[0,-1]],[10,30])
                                candidates=[]
                                for k in pool:
                                    candidate,_=guarded(resize(donors[k],len(y)),base[2],dt)
                                    prop=describe(candidate,dt)
                                    drift=abs(candidate.sum()-y.sum())
                                    if (prop[:4]==base[:4] and third(prop,len(y))==slot and
                                        drift<=.05*y.sum() and
                                        np.array_equal(np.digitize(candidate[[0,-1]],[10,30]),endpoint)):
                                        candidates.append((drift,k,candidate))
                                if candidates:
                                    _,alternate,z=min(candidates,key=lambda c:(c[0],c[1]))
                                    action="rerouted"
                        else:action="no_history"
                    prop=describe(z,dt)
                    assert prop[:4]==base[:4]
                    if not alternate:assert z[0]==y[0] and z[-1]==y[-1]
                    assert abs(z.sum()-y.sum())<=.05*y.sum()+1e-8
                    saved[uid+"__"+arm]=z
                    records.append(dict(source=sid,activity=uid,arm=arm,eligible=eligible,action=action,alternate=alternate,
                         endpoint_max_w=float(np.max(abs(z[[0,-1]]-y[[0,-1]]))),
                         third_hit=(third(prop,len(z))==third(truth,len(x))) if eligible else None,
                         centre_s_ae=abs(sum(prop[4:])-sum(truth[4:]))*dt/2 if eligible else np.nan,
                         wh_ae=abs(z.sum()-x.sum())*dt/3600,mae_w=abs(z-x).mean()))
    frame=pd.DataFrame(records);frame.to_csv(OUT/"position.csv",index=False)
    np.savez_compressed(OUT/"position_waves.npz",**saved)
    print(frame[frame.eligible].groupby(["source","arm"]).agg(n=("activity","size"),hit=("third_hit","sum"),
              centre=("centre_s_ae","mean"),wh=("wh_ae","mean")).to_string())
    print(pd.crosstab(frame.arm,frame.action))
if __name__=="__main__":main()
