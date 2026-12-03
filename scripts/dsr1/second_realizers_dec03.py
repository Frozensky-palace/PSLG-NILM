"""Frozen second-layer routing over identical coarse requests, four training resources."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("artifacts_local")
RUNS = Path("runs/dsr1")
OUT = RUNS / "second_realizers_dec03"
PANEL = SRC / "c1_generator_panel_20261127"
DIFF = SRC / "c1_dts_projection_fit_20261127"
ARM = Path("c1_dw_controlled_realized_20261102")
CV = SRC / "dsr1_c1_lane_c_20261102/tree/runs/dsr1" / ARM


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def low(w, dt):
    return max((b-a for a,b in runs(w<10)),default=0)*dt


def highs(w, dt):
    return sum((b-a)*dt>=60 for a,b in runs(w>=1000))


def main():
    OUT.mkdir(exist_ok=True)
    freeze = read(Path("config/dataset_simulation/c1c_lane_c_generation_freeze_2026-11-02.json"))
    outputs = read(RUNS/ARM/"c1c_output_manifest.json")["outputs"]
    packets = read(SRC/"c1_interval_request_anchor_20261127/requests_explicit.json")
    paths = [PANEL/"four_source_stitch.npz", DIFF/"outputs.npz"]
    assert sha(paths[1])==read(DIFF/"inference.json")["outputs_sha"]
    receipts={str(p):sha(p) for p in paths}
    rows=[]; new={}; examples={}
    with np.load(paths[0]) as real, np.load(paths[1]) as diffusion:
        for sid in ("D1","D2","D3","D4"):
            route=freeze["routes"][sid+"|A"];tag=route["tag"];dt=route["sample_seconds"]
            f=Path(route["requests"])/tag/"requests.json"
            assert sha(f)==route["requests_json_sha256"]
            allq={q["request_id"]:q for q in read(f)["requests"]}
            r=freeze["reuse"][tag]["R"];m=outputs[f"c1c-{tag}-a-s42"]
            p=Path(r["path"]); c=CV/m["path"]
            assert sha(p)==r["sha256_file"] and sha(c)==m["sha256"]
            receipts.update({str(f):sha(f),str(p):sha(p),str(c):sha(c)})
            with np.load(p) as targets,np.load(c) as cv:
                for rid in sorted(set(real.files)&set(allq)):
                    q=allq[rid]; aid=sid+"-"+q["support_activity_id"]; ref=targets[rid]
                    pack=packets[aid]; assert pack["n"]==len(ref) and pack["dt"]==dt
                    slots=np.r_[0,np.cumsum([t["length_samples"] for t in q["runs"]])]
                    assert slots[-1]==len(ref)
                    truth_high=highs(ref,dt)
                    bounds=[(int(i["start_s"]//dt),int((i["start_s"]+i["width_s"])//dt))
                            for i in pack["intervals"] if i["kind"]=="dip"]
                    stitch=real[rid]; wcv=cv[rid]; wd=diffusion[rid+"__coarse"]
                    ds=[low(stitch[a:b],dt)>=20 for a,b in zip(slots,slots[1:])]
                    mask=np.repeat(ds,np.diff(slots))
                    waves={"Stitch":stitch,"CVAE":wcv,"Diffusion-TS":wd,
                           "Stitch+CVAE":np.where(mask,stitch,wcv),"Stitch+Diffusion-TS":np.where(mask,stitch,wd)}
                    for name,w in waves.items():
                        assert w.shape==ref.shape and np.isfinite(w).all()
                        if "+" in name:new[rid+"__"+name]=w
                        cut=slots[1:-1]
                        seam=max(abs((w[cut]-w[cut-1])-(ref[cut]-ref[cut-1])),default=np.nan)
                        err=[abs(low(w[a:b],dt)-low(ref[a:b],dt)) for a,b in bounds]
                        rows.append(dict(source=sid,request=rid,activity=aid,arm=name,
                            platform_ok=int(highs(w,dt)==truth_high),energy_wh=abs((w-ref).sum()*dt/3600),
                            low_s=np.mean(err) if err else np.nan,seam_w=seam,dips=len(bounds),slots=len(ds),donor_slots=sum(ds)))
                    mixed=any(ds) and not all(ds)
                    if sid not in examples or (mixed and not examples[sid][0]):
                        examples[sid]=(mixed,rid,ref,waves,dt,slots,ds)
    df=pd.DataFrame(rows)
    assert df.request.nunique()==72 and df.activity.nunique()==40 and len(df)==360
    df.to_csv(OUT/"paired.csv",index=False)
    cols=["platform_ok","energy_wh","low_s","seam_w"]
    acts=df.groupby(["source","activity","arm"])[cols].mean().reset_index()
    acts.groupby(["source","arm"])[cols].mean().to_csv(OUT/"by_source.csv")
    (OUT/"source_pins.json").write_text(json.dumps(receipts,indent=2))
    np.savez_compressed(OUT/"routed_curves.npz",**new)
    fig,axes=plt.subplots(4,1,figsize=(11,10),layout="constrained")
    for ax,(sid,(_,rid,ref,waves,dt,slots,ds)) in zip(axes,examples.items()):
        t=np.arange(len(ref))*dt/60
        for a,b,pick in zip(slots,slots[1:],ds):
            if pick:ax.axvspan(a*dt/60,b*dt/60,color="#a9d8ac",alpha=.3)
        for w,label,color in [(ref,"Measured","#252525"),(waves["Diffusion-TS"],"Diffusion-TS","#a7492d"),
                              (waves["Stitch+Diffusion-TS"],"Routed","#197f85")]:
            ax.plot(t,w,lw=.85,label=label,color=color)
        ax.set(title=f"{sid}  |  {rid}",xlabel="Minutes",ylabel="Watts")
        ax.legend(ncol=3,fontsize=8)
    fig.savefig(OUT/"curves.png",dpi=140);plt.close(fig)


if __name__=="__main__":
    main()
