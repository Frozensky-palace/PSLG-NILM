"""Look up supported low-valley lengths in a previously frozen dishwasher plan menu."""
import argparse
import csv
import json
import math
from pathlib import Path


def lookup(menu, activity, seconds, tolerance):
    if seconds < 0 or tolerance < 0 or not all(map(math.isfinite,(seconds,tolerance))):
        raise ValueError("Seconds and tolerance must be finite, non-negative values")
    candidates=[]
    with Path(menu).open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            if r["activity"]==activity:
                candidates.append(dict(donor=r["donor"],rank=int(r["rank"]),valley_s=int(r["valley_s"]),
                                       wh=float(r["wh"]),edge_error_to_request_s=int(r["edge_error_to_request_s"])))
    if not candidates:
        return dict(activity=activity,status="no_menu_entry",candidate_count=0)
    levels=sorted({r["valley_s"] for r in candidates})
    intervals=[]
    for level in levels:
        lo=max(0,level-tolerance)
        hi=level+tolerance
        if intervals and lo<=intervals[-1][1]:
            intervals[-1][1]=max(intervals[-1][1],hi)
        else:
            intervals.append([lo,hi])
    valid=[c for c in candidates if abs(c["valley_s"]-seconds)<=tolerance]
    price=lambda r:(r["wh"],r["rank"])
    answer=dict(activity=activity,target_s=seconds,tolerance_s=tolerance,candidate_count=len(valid),
                menu_count=len(candidates),attainable_s=levels,request_intervals_s=intervals)
    if valid:
        best=min(valid,key=price)
        return dict(**answer,status="ok",plan=best,cost_over_unconstrained_wh=best["wh"]-min(candidates,key=price)["wh"])
    offset=min(abs(v-seconds) for v in levels)
    return dict(**answer,status="unsupported",distance_to_nearest_s=offset,
                nearest_attainable_s=[v for v in levels if abs(v-seconds)==offset])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("menu",type=Path,help="Frozen derived menu.csv")
    parser.add_argument("activity",help="Historical request ID (house, date, 5-second start cell)")
    parser.add_argument("seconds",type=float,help="Requested longest continuous period below 10 W, in seconds")
    parser.add_argument("--tolerance",type=float,default=15,help="Absolute duration tolerance in seconds")
    args=parser.parse_args()
    print(json.dumps(lookup(args.menu,args.activity,args.seconds,args.tolerance),indent=2,allow_nan=False))
