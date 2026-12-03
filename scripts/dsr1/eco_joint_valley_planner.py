"""Select unmodified ECO training pieces on a fixed, fully annotated programme grid."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dw_valley_join_check import BASE, BASELINE, CONTEXT, masks
from eco_joint_program import METER

OUT = Path("runs/dsr1/eco_joint_valley_planner_20261203")
EPS = 1e-8


@dataclass(frozen=True, order=True)
class Cut:
    uid: str
    a: int
    b: int


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code(w):
    deep, raised = masks(w, 1)
    labels = deep.astype("uint8") + 2*raised.astype("uint8")
    for a,b in METER.spans(w):
        labels[a:b] = 4
    return labels.tobytes()


class Bank:
    def __init__(self):
        mf = pd.read_csv(BASE/"activity_manifest.csv")
        self.files = {}
        self.waves = {}
        cutoff = pd.Timestamp("2012-08-01",tz="Europe/Zurich").value
        for uid in mf.loc[mf.end_ns<=cutoff,"activity_id"]:
            path = BASE/"activities"/(uid+".npz")
            with np.load(path) as f:
                self.waves[uid] = f["grid_power_w"]
            self.files[uid] = fingerprint(path)
        assert len(self.waves)==19
        self.codes = {u:code(w) for u,w in self.waves.items()}
        self.platforms = {u:set(METER.spans(w)) for u,w in self.waves.items()}
        jumps = [w[a]-w[a-1] for u,w in self.waves.items() for a,b in sorted(self.platforms[u]) if a]
        frozen = pd.read_csv(CONTEXT/"natural_edges.csv").query("group=='early'")
        np.testing.assert_allclose(sorted(jumps),sorted(frozen.jump_w),atol=EPS,rtol=0)
        self.lower, self.upper = min(jumps), max(jumps)

    def wave(self,c):
        return self.waves[c.uid][c.a:c.b]

    def distance(self,rise):
        return max(0.,self.lower-rise,rise-self.upper)

    @lru_cache(maxsize=None)
    def options(self,orig,high,first,last,ending):
        ref = self.wave(orig)
        wanted = code(ref)
        n = len(ref)
        items = []
        for uid,labels in self.codes.items():
            if high:
                starts = [a for a,b in sorted(self.platforms[uid]) if b-a==n]
            else:
                starts = []
                a = labels.find(wanted)
                while a != -1:
                    starts.append(a)
                    a = labels.find(wanted,a+1)
            for a in starts:
                cut = Cut(uid,a,a+n)
                w = self.wave(cut)
                if not high and ((not first and w[0]>=METER.high) or (not last and w[-1]>=METER.high)):
                    continue
                if last and METER.ending(w)[0]!=ending:
                    continue
                if labels[a:a+n]==wanted and code(w)==wanted:
                    items.append(cut)
        assert orig in items
        return items

    @lru_cache(maxsize=None)
    def compatible_high_crops(self,n,drop,low_starts,kind):
        """A crop unable to retain its next falling edge cannot lie on any valid path."""
        feasible=[]
        low_starts=np.array(low_starts)
        for uid,spans in self.platforms.items():
            w=self.waves[uid]
            for a,b in sorted(spans):
                if b-a<n:
                    continue
                starts=np.array([a]) if kind=="prefix" else np.arange(a,b-n+1)
                last=w[starts+n-1]
                match=np.zeros(len(last),dtype=bool)
                for v in low_starts:
                    match |= abs((v-last)-drop)<=EPS
                feasible.extend(Cut(uid,int(s),int(s+n)) for s in starts[match])
        return feasible


def slots_of(plan, baseline):
    loc = 0
    cells = []
    for uid,a,b in plan:
        visit = baseline[loc:loc+b-a]
        points = sorted({0,len(visit),*(k for span in METER.spans(visit) for k in span)})
        for l,r in zip(points,points[1:]):
            cells.append((loc+l,loc+r,Cut(uid,a+l,a+r),bool(np.all(visit[l:r]>=METER.high))))
        loc+=b-a
    assert loc==len(baseline) and all(c[3]!=d[3] for c,d in zip(cells,cells[1:]))
    return cells


def _select_path(bank, plan, baseline, mode):
    cells = slots_of(plan,baseline)
    ending = METER.ending(baseline)[0]
    options, penalties = [], []
    for j,(l,r,orig,high) in enumerate(cells):
        opts = bank.options(orig,high,j==0,j==len(cells)-1,ending)
        if (mode=="left_only" and high) or (mode=="right_only" and not high):
            opts = [orig]
        options.append(opts)
    if mode in ("prefix","crop"):
        for j,(l,r,orig,high) in enumerate(cells):
            if high:
                assert j+1<len(cells)
                drop=baseline[r]-baseline[r-1]
                low_starts=tuple(sorted({float(bank.wave(c)[0]) for c in options[j+1]}))
                options[j]=bank.compatible_high_crops(r-l,float(drop),low_starts,mode)
                assert orig in options[j]
    for (l,r,orig,_),opts in zip(cells,options):
        original_sum=baseline[l:r].sum()
        penalties.append([(int(o!=orig), abs(bank.wave(o).sum()-original_sum)/3600) for o in opts])
    # Path costs are lexicographic. Keep the original when tied on range gain and watt excess.
    costs = [(0,0.,*p) for p in penalties[0]]
    parents = []
    edge_sets = []
    for j in range(1,len(cells)):
        pos,_,_,rise = cells[j]
        before=baseline[pos]-baseline[pos-1]
        distance=bank.distance(before)
        current = [None]*len(options[j])
        previous = [-1]*len(current)
        edges=[]
        for i,left in enumerate(options[j-1]):
            for k,right in enumerate(options[j]):
                step = float(bank.waves[right.uid][right.a]-bank.waves[left.uid][left.b-1])
                excess = bank.distance(step) if rise else 0.
                if rise:
                    if excess>distance+EPS or (distance==0 and excess>0):
                        continue
                elif abs(before-step)>EPS:
                    continue
                elif mode=="original_splices" and not (left.uid==right.uid and left.b==right.a):
                    continue
                edges.append((i,k,excess))
                if costs[i] is None:
                    continue
                n,e,m,wh=costs[i]
                changed,delta=penalties[j][k]
                score=(n-int(rise and distance>0 and excess==0),e+excess,m+changed,wh+delta)
                if current[k] is None or score<current[k]:
                    current[k]=score
                    previous[k]=i
        edge_sets.append(edges)
        parents.append(previous)
        costs=current
    last=min((c,k) for k,c in enumerate(costs) if c is not None)[1]
    choice=[last]
    for prev in reversed(parents):
        choice.append(prev[choice[-1]])
    chosen=[opts[k] for opts,k in zip(options,reversed(choice))]
    # Check if any full path can use a particular in-range transition, independent of chosen optimum.
    left_reach=[set(range(len(options[0])))]
    for edges in edge_sets:
        left_reach.append({k for i,k,e in edges if i in left_reach[-1]})
    right_reach=[set() for _ in cells]
    right_reach[-1]=set(range(len(options[-1])))
    for j in reversed(range(len(edge_sets))):
        right_reach[j]={i for i,k,e in edge_sets[j] if k in right_reach[j+1]}
    pairs=[]
    for j in range(1,len(cells)):
        pos,_,_,rise=cells[j]
        old=baseline[pos]-baseline[pos-1]
        new=bank.wave(chosen[j])[0]-bank.wave(chosen[j-1])[-1]
        if not rise:
            assert abs(new-old)<=EPS
            continue
        good=[(i,k) for i,k,exc in edge_sets[j-1] if exc==0]
        full=sum(i in left_reach[j-1] and k in right_reach[j] for i,k in good)
        orig_exc=bank.distance(old)
        exc=bank.distance(new)
        reason=("already_in_range" if orig_exc==0 else "rescued" if exc==0 else
                "conflict_with_other_rises" if full else "not_extendable_to_full_request" if good else "no_local_pair")
        pairs.append(dict(pos_s=pos,old_w=old,new_w=new,old_excess_w=orig_exc,new_excess_w=exc,
                          left_candidates=len(options[j-1]),right_candidates=len(options[j]),
                          in_range_local_pairs=len(good),in_range_extendable_pairs=full,status=reason,
                          left_id=chosen[j-1].uid,left_stop=chosen[j-1].b,
                          right_id=chosen[j].uid,right_start=chosen[j].a))
    return pairs,cells,chosen


def donor_requirements(bank, baseline, cells, i):
    """Two sufficient one-sided repairs. Pair feasibility still uses the full donor graph."""
    begin, pos, left, _ = cells[i-1]
    _, stop, right, _ = cells[i]
    low = baseline[begin:pos]
    high = baseline[pos:stop]
    def intervals(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype("int8")))
        return edges.reshape(-1, 2).tolist()
    deep, raised = masks(low, 1)
    return dict(left_reference=vars(left), right_reference=vars(right),
                left_width_s=len(low), left_first_w=float(low[0]) if begin else None,
                left_final_min_w=float(max(0, high[0]-bank.upper)),
                left_final_max_w=float(min(METER.high, high[0]-bank.lower)),
                left_max_exclusive=bool(high[0]-bank.lower>=METER.high),
                deep_intervals_s=intervals(deep), raised_intervals_s=intervals(raised),
                right_width_s=len(high), right_first_min_w=float(max(METER.high,low[-1]+bank.lower)),
                right_first_max_w=float(low[-1]+bank.upper),
                right_final_w=float(high[-1]) if stop<len(baseline) else None,
                outer_power_tolerance_w=EPS)


def preflight(bank, plan, baseline, mode="joint"):
    """Select donors and explain feasibility before building an output waveform."""
    if len(plan)==1:
        cut=Cut(*plan[0])
        if not np.array_equal(bank.wave(cut),baseline):
            raise ValueError("Intact request differs from its reference donor")
        return dict(status="no_splice_required", seams=[], chosen=[cut])
    pairs,cells,chosen=_select_path(bank,plan,baseline,mode)
    indices={c[0]:i for i,c in enumerate(cells)}
    for pair in pairs:
        if pair["status"]=="no_local_pair":
            pair["donor_requirements"]=donor_requirements(bank,baseline,cells,indices[pair["pos_s"]])
    status="all_in_range" if all(p["new_excess_w"]==0 for p in pairs) else "cannot_meet_all_seams"
    return dict(status=status,seams=pairs,chosen=chosen)


def solve(bank, plan, baseline, mode):
    pairs,cells,chosen=_select_path(bank,plan,baseline,mode)
    y=np.concatenate([bank.wave(c) for c in chosen])
    assert code(y)==code(baseline) and METER.ending(y)[0]==METER.ending(baseline)[0]
    assert b"".join(bank.codes[c.uid][c.a:c.b] for c in chosen)==code(baseline)
    return y,pairs,cells,chosen


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    bank=Bank()
    paths=BASELINE/"platform_edit_pieces.json"
    plans=json.loads(paths.read_text())
    archived=pd.read_csv(CONTEXT/"joins.csv").query("arm=='old'")
    catalog=pd.read_csv(BASELINE/"platform_edits.csv")
    manifest=pd.read_csv(BASE/"activity_manifest.csv").set_index("activity_id")
    pair_rows,requests,receipts,waves=[],[],[],{}
    templates={}
    modes=("original_splices","left_only","right_only","joint","prefix","crop")
    computed={}
    with np.load(BASELINE/"platform_edits.npz") as old:
        for req,plan in plans.items():
            signature=json.dumps(plan)
            tid=templates.setdefault(signature,len(templates)+1)
            baseline=np.concatenate([bank.wave(Cut(*p)) for p in plan])
            np.testing.assert_array_equal(baseline,old[req])
            archived_rows=archived[archived.key==req].sort_values("edge_number")
            rises=np.cumsum([b-a for _,a,b in plan],dtype=int)[:-1]
            np.testing.assert_array_equal(rises,archived_rows.pos)
            np.testing.assert_allclose(baseline[rises]-baseline[rises-1],archived_rows.rise_w,rtol=0,atol=EPS)
            uid,edit=req.rsplit("_",1)
            assert max(manifest.loc[list(bank.waves),"end_ns"])<=manifest.at[uid,"start_ns"]
            rec=catalog[(catalog.target==uid)&(catalog.change==int(edit))].iloc[0]
            assert (rec.length_s,rec.platforms,rec.ending)==(len(baseline),len(METER.spans(baseline)),METER.ending(baseline)[0])
            waves[req+"__old"]=baseline
            for mode in modes:
                if not len(rises):
                    chosen=[Cut(*p) for p in plan]
                    y=baseline
                    pairs=[]
                else:
                    if (tid,mode) not in computed:
                        computed[tid,mode]=solve(bank,plan,baseline,mode)
                    y,pairs,_,chosen=computed[tid,mode]
                assert [p["pos_s"] for p in pairs]==rises.tolist()
                waves[req+"__"+mode]=y
                pair_rows.extend(dict(request=req,template=tid,arm=mode,**p) for p in pairs)
                requests.append(dict(request=req,template=tid,arm=mode,joins=len(pairs),
                    old_in_range=sum(p["old_excess_w"]==0 for p in pairs),new_in_range=sum(p["new_excess_w"]==0 for p in pairs),
                    rescued=sum(p["status"]=="rescued" for p in pairs),partial=sum(0<p["new_excess_w"]<p["old_excess_w"]-EPS for p in pairs),
                    no_full_witness=sum(p["old_excess_w"]>0 and p["in_range_extendable_pairs"]==0 for p in pairs),
                    all_in_range=all(p["new_excess_w"]==0 for p in pairs),
                    old_wh=baseline.sum()/3600,new_wh=y.sum()/3600,delta_wh=(y-baseline).sum()/3600,peak_delta_w=y.max()-baseline.max(),
                    platform_edges_equal=METER.spans(y)==METER.spans(baseline),ending=METER.ending(y)[0],
                    deep_seconds_changed=int(np.sum(masks(y,1)[0]!=masks(baseline,1)[0])),
                    raised_seconds_changed=int(np.sum(masks(y,1)[1]!=masks(baseline,1)[1])),
                    max_fall_diff_w=max((abs((y[b]-y[b-1])-(baseline[b]-baseline[b-1])) for a,b in METER.spans(y) if b<len(y)),default=0.)))
                offset=0
                for c in chosen:
                    spans=bank.platforms[c.uid]
                    receipts.append(dict(request=req,arm=mode,from_s=offset,to_s=offset+c.b-c.a,
                         donor=c.uid,donor_from=c.a,donor_to=c.b,native_cycle_start=c.a==0,native_cycle_end=c.b==len(bank.waves[c.uid]),
                         starts_after_native_high=any(b==c.a for a,b in spans),ends_before_native_high=any(a==c.b for a,b in spans)))
                    offset+=c.b-c.a
    f=pd.DataFrame(requests)
    j=pd.DataFrame(pair_rows)
    assert len(plans)==30 and all(g.joins.sum()==77 and g.old_in_range.sum()==19 for _,g in f.groupby("arm"))
    f.to_csv(OUT/"requests.csv",index=False)
    j.to_csv(OUT/"joins.csv",index=False)
    pd.DataFrame(receipts).to_csv(OUT/"donor_coordinates.csv",index=False)
    np.savez_compressed(OUT/"waves.npz",**waves)
    info={"donors":bank.files,"inputs":{str(p):fingerprint(p) for p in (paths,BASELINE/"platform_edits.npz",BASE/"activity_manifest.csv",CONTEXT/"joins.csv",CONTEXT/"natural_edges.csv")},
          "range_w":[bank.lower,bank.upper],"templates":templates}
    (OUT/"provenance.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(f.groupby("arm")[["joins","old_in_range","new_in_range","rescued","partial","no_full_witness"]].sum())
    print(j.groupby(["arm","status"]).size())


if __name__=="__main__":
    run()
