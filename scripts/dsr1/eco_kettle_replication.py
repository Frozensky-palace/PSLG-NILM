"""Transfer the H2 kettle opportunity model to every other summer-labelled kettle."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tables

from eco_h2_label_join import BEGIN, ZONE
from eco_h2_presence_alignment import SECOND, lower_bound
from c1_redd_partition import build_regions, observed_to_ts

OUT = Path("runs/dsr1/eco_kettle_replication_20261202")
HOMES = {1:(7,"cd97abfc6065abbd037ac34b798c95816594f701"),3:(9,"7822a12c98f60b255d7bac938fdce6ef10436029"),5:(11,"59a00220a5150193467980c23491a25bfb860095")}
def read_labels(h, expected, season):
    b = Path(f"artifacts_local/eco_presence_labels_20261202/{h:02d}_{season}.csv").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(b)).encode()+bytes([0])+b).hexdigest()==expected
    lines=b.splitlines()
    times=lines[0].decode().split(",")[1:]
    assert times==pd.date_range("2012-07-01",periods=86400,freq="s").strftime("'%H:%M:%S'").tolist()
    out={}
    for line in lines[1:]:
        day,v=line.split(b",",1)
        d=pd.to_datetime(day.decode(),format="%d-%b-%Y").date()
        a=np.fromstring(v,sep=",",dtype=np.int16)
        assert d not in out and len(a)==86400 and np.isin(a,[0,1]).all()
        out[d]=a
    return out

def score(f):
    a,b=f[~f.late],f[f.late].copy()
    if not len(a) or not len(b):
        return dict(train=len(a),evaluation=len(b),status="missing_split")
    prior=(a.y.sum()+.5)/(len(a)+1)
    for i,r in b.iterrows():
        hour=a[a.hour==r.hour]
        p=(hour.y.sum()+4*prior)/(len(hour)+4)
        same=hour[hour.home==r.home]
        b.loc[i,["clock","plus"]]=[p,(same.y.sum()+4*p)/(len(same)+4)]
    s=dict(train=len(a),train_positive=int(a.y.sum()),evaluation=len(b),positive=int(b.y.sum()),status="scored")
    for arm in ["clock","plus"]:
        p=b[arm]
        s[arm+"_brier"]=((p-b.y)**2).mean()
        s[arm+"_logloss"]=-(b.y*np.log(p)+(1-b.y)*np.log1p(-p)).mean()
        s[arm+"_expected"]=p.sum()
    for val,tag in [(0,"away"),(1,"home")]:
        t=b[b.home==val];s[tag+"_n"]=len(t);s[tag+"_positive"]=int(t.y.sum())
    return s

def main(season, device):
    if season=="winter":
        hashes={1:"4d43841f8578e2c45d090b2547edc56f2cc54072",3:"a1c994f7b5d705e3b94d9803827014ad12b0377c",5:"308fa3a1f505a52722242bdd1ebff40b322a15f5"}
    else:
        hashes={h:b for h,(_,b) in HOMES.items()}
    prefix=("" if device=="kettle" else "coffee_")+("" if season=="summer" else "winter_")
    inventory=[]; allrows=[]; results=[]; access=[]
    with tables.open_file("datasets/eco.h5") as h5:
        for h,(m,blob) in HOMES.items():
            if device=="coffee":
                m={1:6,3:6,5:5}[h]
            blob=hashes[h]
            data=read_labels(h,blob,season)
            tab=h5.get_node(f"/building{h}/elec/meter{m}/table")
            metadata=h5.get_node(f"/building{h}")._v_attrs.metadata
            assert any(z["meters"]==[m] and z["type"]==("kettle" if device=="kettle" else "coffee maker") for z in metadata["appliances"])
            regs=build_regions(tab.read(field="index"))
            a=regs[0]["start_ns"];b=observed_to_ts(sum(r["span_ns"] for r in regs)*6//10,regs)-3600*SECOND
            for file in Path("config/dataset_simulation").glob("p0_time_partitions*.json"):
                for v in json.loads(file.read_text(encoding="utf8")).values():
                    if isinstance(v,dict):
                        record=v.get(f"ECO|building{h}/elec/meter{m}",{})
                        if "train" in record:
                            a=max(a,record["train"][0]);b=min(b,record["train"][1])
            begin=BEGIN if season=="summer" else pd.Timestamp(min(data),tz=ZONE)
            end=pd.Timestamp("2012-10-01",tz=ZONE) if season=="summer" else pd.Timestamp(max(data),tz=ZONE)+pd.DateOffset(days=1,hours=2)
            left=max(begin,pd.Timestamp(a,tz="UTC").tz_convert(ZONE)).ceil("30min")
            right=min(end,pd.Timestamp(b,tz="UTC").tz_convert(ZONE)).floor("30min")
            days=sorted(d for d in data if left.date()<=d<right.date())
            q=dict(house=h,meter=m,blob=blob,label_days=len(data),label_begin=min(data),label_end=max(data),train_start=a,train_end=b,window_start=str(left),window_end=str(right),overlap_label_days=len(days))
            inventory.append(q)
            if not days:continue
            cut=pd.Timestamp(days[max(1,len(days)*6//10)],tz=ZONE) if len(days)>=2 else right
            q["extended_cut"]=str(cut)
            lo,hi=lower_bound(tab,left.value),lower_bound(tab,right.value)
            access.append(dict(house=h,meter=m,train=[a,b],start=lo,stop=hi,begin=str(left),end=str(right),time=str(pd.Timestamp.now(tz="UTC"))))
            (OUT/(prefix+"access.json")).write_text(json.dumps(access,indent=2,default=int))
            stamp=tab.read(lo,hi,field="index")
            vals=tab.read(lo,hi,field="values_block_0").reshape(-1)
            assert len(stamp)==len(vals) and np.all(stamp>=a) and np.all(stamp<b) and np.all(np.diff(stamp)>0)
            w=np.full((right.value-left.value)//SECOND,np.nan,dtype=np.float32)
            w[(stamp-left.value)//SECOND]=np.where(np.isfinite(vals)&(vals>=0),vals,np.nan)
            rows=[]
            for k,t in enumerate(pd.date_range(left,right,freq="30min",inclusive="left")):
                s=k*1800;end=s+1809
                valid=s>=10 and end<=len(w) and np.isfinite(w[s-10:end]).all()
                idle=bool((w[s-10:s]<500).all()) if valid else False
                y=int(np.convolve((w[s:end]>=500).astype(int),np.ones(10,int),mode="valid").max()==10) if idle else None
                for tz in [ZONE,"UTC"]:
                    u=t.tz_convert(tz);arr=data.get(u.date())
                    sec=u.hour*3600+u.minute*60
                    home=None if arr is None else int(arr[sec])
                    rows.append(dict(house=h,tz=tz,start=t,hour=t.hour,valid=valid,idle=idle,y=y,home=home,late=t>=cut))
            allrows+=rows
            frame=pd.DataFrame(rows)
            for tz in [ZONE,"UTC"]:
                eligible=frame[(frame.tz==tz)&frame.valid&frame.idle&frame.home.notna()]
                short=eligible[eligible.start<pd.Timestamp("2012-07-16",tz=ZONE)].copy()
                short["late"]=short.start>=pd.Timestamp("2012-07-10",tz=ZONE)
                for window,sel in [("jul1_15",short),("extended",eligible)]:
                    if season=="winter" and window=="jul1_15":continue
                    results.append(dict(house=h,tz=tz,window=window,**score(sel)))
    pd.DataFrame(allrows).to_csv(OUT/(prefix+"windows.csv"),index=False)
    pd.DataFrame(inventory).to_csv(OUT/(prefix+"inventory.csv"),index=False)
    df=pd.DataFrame(results)
    df.to_csv(OUT/(prefix+"scores.csv"),index=False)
    print(pd.DataFrame(inventory).to_string(index=False))
    print(df.to_string(index=False))

if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else "summer",sys.argv[2] if len(sys.argv)>2 else "kettle")
