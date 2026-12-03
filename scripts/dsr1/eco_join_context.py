"""Compare original hard joins with measured pre-rise context for ECO edits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eco_joint_program import BASE, OUT as EARLIER, METER, properties

OUT = Path("runs/dsr1/eco_join_context_20261202")


def choose(left, end, right, start, length):
    options = []
    for offset in [0, *range(3, 31)]:
        a, b = end-offset, start-offset
        if min(length-offset, a, b) < 3 or min(len(left)-a, len(right)-b) < 3:
            continue
        if offset and max(left[a:end].max(), right[b:start].max()) >= METER.high:
            continue
        cost = np.abs(left[a-3:a+3]-right[b-3:b+3]).mean()
        options.append((cost, offset))
    return min(options)[1] if options else 0


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = pd.read_csv(BASE/"activity_manifest.csv")
    cutoff = pd.Timestamp("2012-08-01", tz="Europe/Zurich").value
    train_ids = manifest.loc[manifest.end_ns <= cutoff, "activity_id"].tolist()
    bank = {}
    natural = []
    references = pd.read_csv(EARLIER/"mapping.csv").target.unique().tolist()
    for uid in train_ids+references:
        with np.load(BASE/"activities"/(uid+".npz")) as z:
            w = z["grid_power_w"]
        if uid in train_ids:
            bank[uid] = w
        for a, b in METER.spans(w):
            if a>0:
                natural.append(dict(activity=uid, start_s=a, jump_w=w[a]-w[a-1],
                                    group="early" if uid in train_ids else "later"))
    ref = pd.DataFrame(natural)
    ref.to_csv(OUT/"natural_edges.csv", index=False)
    plans = json.loads((EARLIER/"platform_edit_pieces.json").read_text())
    joins, summaries, waves = [], [], {}
    sample = None
    with np.load(EARLIER/"platform_edits.npz") as old:
        for r in pd.read_csv(EARLIER/"platform_edits.csv").itertuples():
            key = f"{r.target}_{r.change:+}"
            plan = plans[key]
            assert set(x[0] for x in plan)<=set(train_ids)
            base = old[key]
            new = base.copy()
            pos = 0
            for j in range(1,len(plan)):
                u, lo, end = plan[j-1]
                v, start, _ = plan[j]
                pos += end-lo
                left, right = bank[u], bank[v]
                off = choose(left,end,right,start,end-lo)
                if off:
                    new[pos-off:pos] = right[start-off:start]
                for arm, signal, d in (("old",base,0),("context",new,off)):
                    idx = pos-d
                    a,b = end-d,start-d
                    step = signal[idx]-signal[idx-1]
                    native_r = right[b]-right[b-1]
                    native_l = left[a]-left[a-1]
                    joins.append(dict(key=key, edge_number=j, arm=arm, pos=pos,
                        left=u, right=v, offset=d, rise_w=signal[pos]-signal[pos-1],
                        join_w=step, discrepancy_w=max(abs(step-native_l),abs(step-native_r)),
                        native_left=native_l,native_right=native_r))
                if sample is None and off and j and r.change==1:
                    sample = (pos, key, off, right[start-35:start+8])
            assert len(new)==len(base) and METER.spans(new)==METER.spans(base)
            props = properties(new)
            assert props["bucket"]==r.bucket and props["ending"]==r.ending and props["platforms"]==r.platforms
            assert np.isclose(base.sum()/3600,r.energy_wh)
            summaries.append(dict(key=key,route=r.route,plan=json.dumps(plan),
                changed_s=np.count_nonzero(new!=base),energy_before_wh=base.sum()/3600,
                energy_difference_wh=(new-base).sum()/3600,peak_difference_w=new.max()-base.max()))
            waves[key]=new
        if sample:
            pos,key,d,original=sample
            fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
            x=np.arange(-35,8)
            for y,lab,style in [(old[key][pos-35:pos+8],"Original join","--"),
                                 (waves[key][pos-35:pos+8],"Context join","-"),
                                 (original,"Right donor",":")]:
                ax.plot(x,y,style, label=lab)
            ax.axvline(-d,color="0.55",lw=1)
            ax.set(xlabel="Seconds relative to platform onset",ylabel="Power (W)",title=key)
            ax.legend()
            fig.savefig(OUT/"join.png",dpi=160)
            plt.close(fig)
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/"requests.csv",index=False)
    result=pd.DataFrame(joins)
    result.to_csv(OUT/"joins.csv",index=False)
    np.savez_compressed(OUT/"edited.npz",**waves)
    print("native",ref.groupby("group").jump_w.describe(percentiles=[.05,.5,.95]))
    print(summary.groupby("route").energy_difference_wh.describe())
    for name, subset in result.groupby("arm"):
        print(name,subset.shape,subset.discrepancy_w.describe(),subset.rise_w.describe(),
              subset.offset.value_counts().to_dict())
        for refid,q in ref.groupby("group"):
            l,h=q.jump_w.quantile([.05,.95])
            print(refid, ((subset.rise_w<l)|(subset.rise_w>h)).sum(),
                  ((subset.rise_w<q.jump_w.min())|(subset.rise_w>q.jump_w.max())).sum())
    print(summary.groupby("route").plan.nunique())


if __name__ == "__main__":
    main()
