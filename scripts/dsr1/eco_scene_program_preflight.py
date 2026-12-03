"""Select a complete, native-seconds programme at a scheduled ECO launch."""
from functools import lru_cache

import numpy as np

from eco_joint_valley_planner import Cut, EPS, METER, code, preflight
from eco_valley_donor_extension import Inventory


def source_pieces(plan, a, b):
    """Flatten the reference plan on [a,b), retaining archived donor boundaries."""
    cursor=0
    out=[]
    for uid,start,stop in plan:
        end=cursor+stop-start
        l,r=max(a,cursor),min(b,end)
        if r>l:
            out.append([uid,start+l-cursor,start+r-cursor])
        cursor=end
    assert sum(r-l for _,l,r in out)==b-a
    return out


class FixedCuts(Inventory):
    """A fixed reference slot can itself contain an older, frozen handoff."""
    def __init__(self, waves, limits, baseline, parts):
        super().__init__(sorted(waves),waves,limits)
        self.waves["reference"]=baseline
        self.parts=parts
        self.handoffs=np.cumsum([b-a for _,a,b in parts])[:-1]

    def options(self,orig,high,first,last,ending):
        ref=self.wave(orig)
        target=code(ref)
        n=len(ref)
        cuts=self.handoffs[(orig.a<self.handoffs)&(self.handoffs<orig.b)]-orig.a
        opts=[orig]
        provenance=source_pieces(self.parts,orig.a,orig.b)
        for uid,native in self.codes.items():
            if high:
                starts=[a for a,b in sorted(self.platforms[uid]) if b-a==n]
            else:
                starts=[]
                a=native.find(target)
                while a>=0:
                    starts.append(a);a=native.find(target,a+1)
            for a in starts:
                if len(provenance)==1 and provenance[0]==[uid,a,a+n]:
                    continue
                w=self.waves[uid][a:a+n]
                if (not high and ((not first and w[0]>=1000) or (not last and w[-1]>=1000))):
                    continue
                if last and METER.ending(w)[0]!=ending:
                    continue
                if len(cuts) and not np.all(np.abs((w[cuts]-w[cuts-1])-(ref[cuts]-ref[cuts-1]))<=EPS):
                    continue
                if native[a:a+n]==target and code(w)==target:
                    opts.append(Cut(uid,a,a+n))
        return opts


def choose_whole_piece_plan(bank, reference, original, limits):
    """Search upper-layer recipes on the frozen handoff grid, keeping each piece contiguous."""
    cuts=np.r_[0,np.cumsum([b-a for _,a,b in original["pieces"]])]
    spans=METER.spans(reference)
    rise={a for a,b in spans if a}
    fall={b for a,b in spans if b<len(reference)}
    labels=code(reference)
    native={u:code(w) for u,w in bank.waves.items()}
    options=[]
    counts=[]
    for j,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
        n=int(hi-lo)
        want=labels[lo:hi]
        # The original is legal source material even if cropping changes the native boundary label.
        pieces={tuple(original["pieces"][j])}
        for u,full in native.items():
            a=full.find(want)
            while a>=0:
                pieces.add((u,a,a+n))
                a=full.find(want,a+1)
        ok=[]
        for u,a,b in sorted(pieces):
            w=bank.waves[u]
            if any(not limits[0]<=w[a+p-lo]-w[a+p-lo-1]<=limits[1] for p in rise if lo<p<hi):
                continue
            if any(abs((w[a+p-lo]-w[a+p-lo-1])-(reference[p]-reference[p-1]))>EPS for p in fall if lo<p<hi):
                continue
            ok.append((u,a,b))
        counts.append(dict(begin_s=int(lo),end_s=int(hi),available_pieces=len(pieces),internally_valid=len(ok)))
        options.append(ok)
    inspected=0
    def find(path):
        nonlocal inspected
        j=len(path)
        if j==len(options):
            inspected+=1
            w=np.concatenate([bank.waves[u][a:b] for u,a,b in path])
            if code(w)==labels and bank.shape(w)==original["shape"]:
                return w,path
            return None
        p=cuts[j]
        for piece in options[j]:
            u,a,b=piece
            if path:
                v,_,end=path[-1]
                step=bank.waves[u][a]-bank.waves[v][end-1]
                if p in rise:
                    if not limits[0]<=step<=limits[1]: continue
                elif abs(step-(reference[p]-reference[p-1]))>EPS: continue
            result=find(path+[piece])
            if result is not None:return result
        return None
    result=find([])
    return result,dict(slots=counts,complete_paths_examined=inspected)


def select_checked(bank, baseline, original, limits):
    """Return a renderable receipt only when all introduced platform rises pass."""
    parts=original["pieces"]
    np.testing.assert_array_equal(baseline,np.concatenate([bank.waves[u][a:b] for u,a,b in parts]))
    if len(parts)==1:
        return baseline,dict(original,status="ok",precheck="native_cycle",seams=[],unmet_s=[])
    spans=METER.spans(baseline)
    rises=[a for a,b in spans if a]
    offsets=original["seam_offsets"] or [0]*(len(parts)-1)
    requested_rises=(np.cumsum([b-a for _,a,b in parts])[:-1]+np.asarray(offsets)).tolist()
    if rises!=requested_rises:
        raise ValueError("Archived handoffs cannot be mapped one-to-one to programme rises")
    cuts=sorted({0,len(baseline),*(v for pair in spans for v in pair)})
    fixed=FixedCuts(bank.waves,limits,baseline,parts)
    receipt=preflight(fixed,[["reference",a,b] for a,b in zip(cuts,cuts[1:])],baseline)
    source=[]
    for c,l,r in zip(receipt["chosen"],cuts[:-1],cuts[1:],strict=True):
        if c.uid=="reference":
            source+=source_pieces(parts,l,r)
        else:
            boundaries=[l,*fixed.handoffs[(fixed.handoffs>l)&(fixed.handoffs<r)].tolist(),r]
            source.extend([[c.uid,c.a+a-l,c.a+b-l] for a,b in zip(boundaries,boundaries[1:])])
    seams=receipt["seams"]
    failed=[row["pos_s"] for row in seams if row["new_excess_w"]>0]
    rec=dict(original,precheck=receipt["status"],unmet_s=failed,seams=seams,reference_pieces=parts,
             candidate_pieces=source)
    if failed:
        alternate,search=choose_whole_piece_plan(bank,baseline,original,limits)
        rec["whole_piece_search"]=search
        if alternate is not None:
            wave,path=alternate
            assert METER.spans(wave)==spans and len(wave)==len(baseline)
            for seam in seams:
                p=seam["pos_s"]
                seam["slot_plan_status"]=seam["status"]
                seam.update(new_w=float(wave[p]-wave[p-1]),new_excess_w=0.,
                            status="rescued_by_whole_piece_plan" if p in failed else seam["status"])
            rec.update(precheck="alternative_complete",unmet_s=[],pieces=path,candidate_pieces=path,
                       energy_wh=wave.sum()/3600,peak_w=wave.max())
            return wave,rec
        rec.update(status="unsupported",reason="cannot_meet_all_seams",pieces=[],energy_wh=None,peak_w=None)
        return None,rec
    wave=np.concatenate([bank.waves[u][a:b] for u,a,b in source])
    assert len(wave)==len(baseline) and bank.shape(wave)==original["shape"]
    assert code(wave)==code(baseline) and spans==METER.spans(wave)
    assert set(fixed.handoffs).issubset(np.cumsum([b-a for _,a,b in source]))
    assert all(abs((wave[b]-wave[b-1])-(baseline[b]-baseline[b-1]))<=EPS for _,b in spans if b<len(wave))
    rec.update(pieces=source,energy_wh=wave.sum()/3600,peak_w=wave.max())
    return wave,rec


@lru_cache(maxsize=1)
def frozen_limits():
    import json
    from eco_joint_valley_planner import OUT
    return tuple(json.loads((OUT/"provenance.json").read_text())["range_w"])
