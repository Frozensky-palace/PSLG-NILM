"""Peak differences with one shared, partially observed household background."""
import itertools
import json

import numpy as np
import pandas as pd
import tables

from household_meter_lag_dec03 import OUT, PRIOR, EPS, inputs, load_source, read_meter, stretch


def gain_bounds(a,b,lo,hi):
    # For a designated winner grid i, increasing just x_i cannot lower its advantage.
    def upper(first,second):
        floor=(second+lo).max()
        return float(np.max(first+hi-np.maximum(second+hi,floor)))
    return -upper(b,a),upper(a,b)


def verify_bounds():
    rng=np.random.default_rng(42)
    for _ in range(32):
        a,b,lo,slack=rng.integers(0,10,size=(4,5))
        hi=lo+slack; corners=[]
        for x in itertools.product(*zip(lo,hi)):
            corners.append(np.max(a+x)-np.max(b+x))
        assert gain_bounds(a,b,lo,hi)==(min(corners),max(corners))


def main():
    verify_bounds()
    cov,jobs,_=inputs()
    sub=pd.read_csv(OUT/"late_events.csv")
    choices=pd.read_csv(PRIOR/"choices.csv").set_index(["source","activity","view"])
    old=pd.read_csv(PRIOR/"strategies.csv").set_index(["source","activity","view","policy"])
    results=[]
    for sid,g in sub.groupby("source"):
        waves,*_=load_source(sid)
        records={}
        for row in map(json.loads,(PRIOR/f"{sid}_score_access.jsonl").read_text().splitlines()):
            uid=row["activity"] if sid=="D4" else row["tag"][0]
            records.setdefault(uid,[]).append(row)
        dataset="refit" if sid=="D3" else "eco"
        with tables.open_file(f"datasets/{dataset}.h5") as db,(OUT/f"{sid}_bounds_access.jsonl").open("w") as log:
            for r in g.itertuples():
                j=jobs[sid,r.activity]; n=j["samples"]; dt=j["step_s"]
                meters=[read_meter(db,sid,x,r.start_ns,n,log) for x in records[r.activity]]
                total=np.sum(meters[:-1],axis=0)
                raw=total-meters[-1]
                bad=raw<(-EPS if sid=="D3" else 0)
                assert bool(bad.any())!=r.raw_ok
                for margin in [0,14]:
                    k=margin//dt
                    uncertain=np.convolve(bad.astype(int),np.ones(2*k+1,int),"same")>0
                    lo=np.where(uncertain,0,np.maximum(0,raw))
                    hi=np.where(uncertain,total,lo)
                    assert np.all(hi>=lo)
                    for view in ["near5","spread5"]:
                        ch=choices.loc[(sid,r.activity,view)]
                        a=stretch(waves[ch.energy],n)
                        for policy in ["historical","budget10","cautious"]:
                            b=stretch(waves[ch[policy]],n)
                            low,high=gain_bounds(a,b,lo,hi)
                            assert low<=high+EPS
                            if r.raw_ok:
                                prev=old.loc[sid,r.activity,view,policy]
                                assert np.allclose([low,high],prev.gain_w,rtol=0,atol=1e-6)
                            sign=("lower_peak" if low>EPS else "higher_peak" if high< -EPS else
                                  "equal" if abs(low)<EPS and abs(high)<EPS else "undetermined")
                            results.append(dict(source=sid,activity=r.activity,panel=r.panel,days=r.days,
                                old_valid=r.raw_ok,view=view,policy=policy,margin_s=margin,
                                switched=ch.energy!=ch[policy],unknown_s=int(uncertain.sum()*dt),
                                gain_low_w=low,gain_high_w=high,sign=sign,extra_wh=(b-a).sum()*dt/3600))
    df=pd.DataFrame(results)
    df.to_csv(OUT/"late_peak_bounds.csv",index=False)
    f=df[df.days.ge(4)&df.switched&~df.old_valid&df.policy.eq("historical")]
    print(f.groupby(["source","view","margin_s","sign"]).size().to_string())


if __name__=="__main__":
    main()
