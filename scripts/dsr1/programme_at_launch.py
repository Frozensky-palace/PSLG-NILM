"""Score prospective programme choice given the planned launch times."""
from pathlib import Path
from datetime import timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measured_piece_planner import Meter


ROOT = Path("runs/dsr1")
OUT = ROOT / "programme_at_launch_20261202"
SOURCES = [
    ("ECO", "c1_adapted_b_20261030/dw_eco_b2m5", "Europe/Zurich", 1),
    ("UK", "c1_dw_four_source_20261031/dw_ukdale_h1m6", "Europe/London", 6),
    ("SNM", "c1_dw_snm_recovery_20261031/dw_snm_b01m1", "UTC", 5),
    ("REFIT", "c1_dw_four_source_20261031/dw_refit_b15m7", "Europe/London", 7),
]


def clock_hour(timestamp):
    return timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600


def donor_weights(launch, previous, history, previous_gaps):
    """The three prospective arms have no current-cycle data as input."""
    gap = (launch - previous) / timedelta(days=1)
    hours = np.array([clock_hour(s) for s in history])
    delta = np.abs(hours - clock_hour(launch))
    circular = np.minimum(delta, 24 - delta) / 12
    gaps = np.abs(np.log1p(previous_gaps) - np.log1p(gap))
    combined = circular + np.minimum(gaps, 1)
    combined[~np.isfinite(previous_gaps)] = np.inf
    uniform = np.ones(len(history)) / len(history)
    arms = {"prior": uniform}
    for name, distance in (("hour", circular), ("hour_gap", combined)):
        top = np.argsort(distance, kind="stable")[:5]
        assert np.all(np.isfinite(distance[top]))
        p = uniform / 2
        p[top] += 0.5 / len(top)
        arms[name] = p
    return arms


def features(w, dt):
    meter = Meter(dt, 1000, 60, 60)
    high = meter.spans(w)
    return (len(w)*dt//1800, len(high), meter.ending(w)[0]), w.sum()*dt/3600, (high[0][0]*dt if high else np.nan)


def run_device(name, source, timezone, dt):
    folder = ROOT / source
    manifest = pd.read_csv(folder/"activity_manifest.csv").sort_values("start_ns").reset_index(drop=True)
    times = pd.to_datetime(manifest.start_ns, utc=True).dt.tz_convert(timezone)
    n = len(manifest)
    split = int((times < pd.Timestamp("2012-08-01", tz=timezone)).sum()) if name == "ECO" else n//2
    middle = int((times < pd.Timestamp("2012-10-01", tz=timezone)).sum()) if name == "ECO" else split+(n-split)//2
    assert manifest.end_ns.iloc[:split].max() <= manifest.start_ns.iloc[split]
    arrays = []
    for row in manifest.itertuples():
        with np.load(folder/"activities"/(row.activity_id+".npz")) as f:
            assert f["grid_start_ns"].tolist()==[row.start_ns]
            assert len(f["grid_power_w"])==row.grid_points and row.grid_points*dt==row.grid_span_s
            arrays.append(f["grid_power_w"])
    properties = [features(w, dt) for w in arrays]
    classes = [str(p[0]) for p in properties]
    vocab = sorted(set(classes[:split]))
    hist_classes = np.array(classes[:split])
    energy = np.array([p[1] for p in properties[:split]])
    onset = np.array([p[2] for p in properties[:split]])
    gaps = times.diff().dt.total_seconds().to_numpy()/86400
    rows, weights = [], []
    for i in range(split, n):
        arms = donor_weights(times.iloc[i], times.iloc[i-1], times.iloc[:split], gaps[:split])
        support = hist_classes == classes[i]
        arms["explicit"] = support / support.sum() if support.any() else np.zeros(split)
        for arm, p in arms.items():
            probs = {key: p[hist_classes == key].sum() for key in vocab}
            rec = dict(device=name, block=1 if i<middle else 2, target=manifest.activity_id.iloc[i],
                       truth=classes[i], arm=arm, supported=bool(p.any()), n_history=split)
            if p.any():
                assert np.isclose(p.sum(), 1)
                best = max(vocab, key=probs.get)
                mass = np.isfinite(onset) & np.isfinite(properties[i][2])
                scored_mass = p[mass].sum()
                rec.update(brier=sum(v*v for v in probs.values())+1-2*probs.get(classes[i],0),
                           p_truth=probs.get(classes[i],0),mode=best,correct=int(best==classes[i]),
                           wh_ae=p @ np.abs(energy-properties[i][1]),first_mass=scored_mass,
                           first_ae=(p[mass] @ np.abs(onset[mass]-properties[i][2])/scored_mass
                                     if scored_mass>0 else np.nan))
                weights.extend(dict(device=name, target=rec["target"], arm=arm, donor=d, probability=prob)
                               for d,prob in zip(manifest.activity_id.iloc[:split],p) if prob>0)
            rows.append(rec)
    if name == "ECO":
        i=split
        fig, axs=plt.subplots(2,1,figsize=(8,5),layout="constrained")
        for ax,j in zip(axs,(i,middle)):
            probs=donor_weights(times.iloc[j],times.iloc[j-1],times.iloc[:split],gaps[:split])
            idx=np.flatnonzero(probs["hour_gap"]==probs["hour_gap"].max())[0]
            for k,style in [(j,"k-"),(idx,"C1-")]:
                ax.plot(np.arange(len(arrays[k]))*dt/60, arrays[k],style,lw=0.9,
                        label=("Measured target " if k==j else "Earlier candidate ")+manifest.activity_id.iloc[k])
            ax.set(xlabel="Minutes from launch",ylabel="W")
            ax.legend(fontsize=8)
        fig.savefig(OUT/"eco_examples.png",dpi=150)
        plt.close(fig)
    return rows, weights


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows, weights = [], []
    for source in SOURCES:
        r,w = run_device(*source)
        rows.extend(r)
        weights.extend(w)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"per_activity.csv",index=False)
    pd.DataFrame(weights).to_csv(OUT/"donor_weights.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    group=df.groupby(["device","block","arm"])
    tab=group.agg(n=("target","size"),supported=("supported","sum"),correct=("correct","sum"),
                  brier=("brier","mean"),wh_ae=("wh_ae","mean"),first_ae=("first_ae","mean"),
                  first_mass=("first_mass","mean"))
    tab.to_csv(OUT/"summary.csv")
    print(tab.round(3).to_string())


if __name__=="__main__":
    main()
