"""ECO second-level label mirror joined to training-only half-hour opportunities."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import tables
from eco_h2_presence_alignment import lower_bound, SECOND, PARTITION
from c1_redd_partition import build_regions, observed_to_ts

OUT = Path("runs/dsr1/eco_h2_label_join_20261202")
LABEL = Path("artifacts_local/eco_presence_labels_20261202/02_summer.csv")
ZONE = "Europe/Zurich"
BEGIN = pd.Timestamp("2012-07-01", tz=ZONE)
ACT = Path("runs/dsr1/c1_adapted_b_20261030/dw_eco_b2m5/activity_manifest.csv")

def labels():
    blob=LABEL.read_bytes()
    assert hashlib.sha256(blob).hexdigest()=="ff30856db4c6d1cbfa514ef8e45c67cfbd09b5b3060b3e2b6052227c18b0aa72"
    lines=blob.splitlines()
    times=lines[0].decode().split(",")[1:]
    assert times==pd.date_range("2012-07-01",periods=86400,freq="s").strftime("'%H:%M:%S'").tolist()
    out={}
    for line in lines[1:]:
        day,values=line.split(b",",1)
        data=np.fromstring(values,sep=",",dtype=np.int16)
        assert len(data)==86400 and np.isin(data,[0,1]).all()
        key=pd.to_datetime(day.decode(),format="%d-%b-%Y").date()
        assert key not in out
        out[key]=data
    return out

def run():
    occ=labels()
    acts=pd.read_csv(ACT)
    out=[]
    logs=[]
    with tables.open_file("datasets/eco.h5") as h5:
        for dev,mid,end,cut in [("dishwasher",5,"2012-10-01","2012-08-01"),("kettle",10,"2012-07-16","2012-07-10")]:
            tab=h5.get_node(f"/building2/elec/meter{mid}/table")
            stop=pd.Timestamp(end,tz=ZONE)
            if mid==5:
                train=json.loads(PARTITION.read_text(encoding="utf8"))["partitions"]["C1-Q1"]["train"]
            else:
                regions=build_regions(tab.read(field="index"))
                train=(regions[0]["start_ns"],observed_to_ts(sum(r["span_ns"] for r in regions)*6//10,regions)-3600*SECOND)
            assert train[0]<=BEGIN.value and stop.value<train[1]
            lo,hi=lower_bound(tab,BEGIN.value),lower_bound(tab,stop.value)
            logs.append(dict(level="T",device=dev,channel=mid,start=lo,stop=hi,train=[int(t) for t in train],begin=str(BEGIN),end=str(stop),recorded_before_read_utc=str(pd.Timestamp.now(tz="UTC"))))
            (OUT/"access.json").write_text(json.dumps(logs,indent=2))
            stamp=tab.read(lo,hi,field="index")
            val=tab.read(lo,hi,field="values_block_0").reshape(-1)
            assert len(stamp)==len(val) and np.all(np.diff(stamp)>0) and np.all(stamp%SECOND==0)
            w=np.full((stop.value-BEGIN.value)//SECOND,np.nan,dtype=np.float32)
            w[(stamp-BEGIN.value)//SECOND]=val
            w[(w<0)|~np.isfinite(w)]=np.nan
            for k,t in enumerate(pd.date_range(BEGIN,stop,freq="30min",inclusive="left")):
                s=k*1800; pad=10 if mid==10 else 1; right=s+1800+(9 if mid==10 else 0)
                g=w[max(0,s-pad):right]
                valid=s>=pad and right<=len(w) and np.isfinite(g).all()
                idle=None;y=None
                if valid and mid==5:
                    idle=w[s-1]<10 and not ((acts.start_ns<t.value)&(acts.end_ns>=t.value)).any()
                    y=int(((acts.start_ns>=t.value)&(acts.start_ns<t.value+1800*SECOND)).any())
                if valid and mid==10:
                    idle=(w[s-10:s]<500).all()
                    high=(w[s:right]>=500).astype(int)
                    y=int((np.convolve(high,np.ones(10,dtype=int),mode="valid")==10).any())
                for tz in (ZONE,"UTC"):
                    u=t.tz_convert(tz)
                    day=occ.get(u.date())
                    sec=u.hour*3600+u.minute*60
                    label=None if day is None else int(day[sec])
                    mixed=None if day is None else bool(day[sec:sec+1800].min()!=day[sec:sec+1800].max())
                    out.append(dict(device=dev,tz=tz,start=str(t),hour=t.hour,late=t>=pd.Timestamp(cut,tz=ZONE),valid=valid,idle=idle,y=y,present=label,mixed=mixed))
    df=pd.DataFrame(out)
    df.to_csv(OUT/"windows.csv",index=False)
    eligible=df[df.valid & df.idle.eq(True) & df.present.notna()].copy()
    counts=eligible.groupby(["device","tz","late","present"]).y.agg(["size","sum"])
    counts.to_csv(OUT/"counts.csv")
    rows=[]
    for (dev,tz),group in eligible.groupby(["device","tz"]):
        early=group[~group.late];late=group[group.late].copy()
        prior=(early.y.sum()+.5)/(len(early)+1)
        for i,r in late.iterrows():
            sample=early[early.hour==r.hour]
            ph=(sample.y.sum()+4*prior)/(len(sample)+4)
            subset=sample[sample.present==r.present]
            late.loc[i,"clock"]=ph
            late.loc[i,"home"]=(subset.y.sum()+4*ph)/(len(subset)+4)
        for arm in ("clock","home"):
            rows.append(dict(device=dev,tz=tz,model=arm,n_train=len(early),n=len(late),positive=late.y.sum(),expected=late[arm].sum(),brier=np.mean((late[arm]-late.y)**2),logloss=-np.mean(late.y*np.log(late[arm])+(1-late.y)*np.log1p(-late[arm]))))
    pd.DataFrame(rows).to_csv(OUT/"scores.csv",index=False)
    print(counts.to_string());print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__":run()
