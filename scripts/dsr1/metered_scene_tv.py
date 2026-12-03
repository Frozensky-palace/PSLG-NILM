"""Add an optional empirical television opportunity to the idle e40 scene."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd



ROOT=Path("runs/dsr1")
TV=ROOT/"eco_tv_opportunity_render_20261203"


@lru_cache(maxsize=1)
def catalogue():
    rows=pd.read_csv(TV/"donors.csv").dropna(subset=["uid"]).reset_index(drop=True)
    with np.load(TV/"donors.npz") as z:
        assert set(z.files)==set(rows.uid)
        waves={k:z[k] for k in z.files}
    g=pd.read_csv(ROOT/"eco_multi_device_scene_20261202/windows.csv").query(
        "house==2 and device=='television' and clock=='Europe/Zurich'")
    eligible=g[(~g.late)&g.idle&(g.lo==g.hi)].copy()
    return rows,waves,g,eligible


def render_tv(policy,intervals,seed,start_ns):
    if policy not in ("supported_only","smoothed","require_person"):
        raise ValueError("Expected supported_only, smoothed or require_person for tv_policy")
    cat,waves,g,eligible=catalogue()
    start=pd.Timestamp(start_ns,tz="UTC").tz_convert("Europe/Zurich")
    assert cat.end_ns.max()<=start_ns and (pd.to_datetime(eligible.start,utc=True)+pd.Timedelta(seconds=1809)).max()<=start
    home_at_open=any(a==0 for a,b in intervals)
    subset=eligible[(eligible.hour==start.hour)&(eligible.home==int(home_at_open))]
    if start!=pd.Timestamp("2012-08-14 06:30:09",tz="Europe/Zurich"):
        raise ValueError("Frozen television probabilities apply to e40 only")
    estimates=pd.read_csv(TV/"scenarios.csv")
    arm="given_home" if home_at_open else "given_away"
    probs=estimates.loc[estimates.arm==arm,"probability"].unique()
    assert len(probs)==1
    p=float(probs[0])
    available=len(subset)>0
    r=dict(policy=policy,p_home_state_at_open=float(p),n_hour_state=len(subset),
           n_positive=int(subset.lo.sum()),n_donors=len(cat),home_at_open=home_at_open,
           exact_stratum_observed=available)
    res=np.zeros(3600)
    if not available and policy=="supported_only":
        return res,dict(**r,status="unknown_no_hour_state_examples",expected_wh=None)
    rng=np.random.default_rng(np.random.SeedSequence([seed,0x5456]))
    u=float(rng.random())
    picked=cat.iloc[int(rng.integers(len(cat)))]
    expected=[]
    for row in cat.itertuples():
        offset=int(row.offset_s)
        permit=policy!="require_person" or any(a<=offset<b for a,b in intervals)
        expected.append(waves[row.uid][:3600-offset].sum()/3600 if permit else 0.)
    offset=int(picked.offset_s)
    permit=policy!="require_person" or any(a<=offset<b for a,b in intervals)
    admitted=u<p and permit
    if admitted:
        y=waves[picked.uid][:3600-offset]
        res[offset:offset+len(y)]=y
    return res,dict(**r,status="started" if admitted else "no_start",draw=u,
                    donor=picked.uid,onset_if_started_s=offset,permitted=permit,
                    expected_wh=float(p*np.mean(expected)),realized_wh=float(res.sum()/3600))
