"""Dispatch an explicit or unspecified dishwasher programme from an earlier donor bank."""
from numbers import Integral

import numpy as np

from eco_join_context import choose
from measured_piece_planner import Library, Meter, Piece, find_length
from programme_first_platform_prior import choose_prefix


class ProgrammeBank:
    def __init__(self, donors, dt):
        if not isinstance(dt, Integral) or dt < 1:
            raise ValueError("native dt must be a positive integer number of seconds")
        self.dt = int(dt)
        self.meter = Meter(self.dt, 1000, 60, 60)
        self.waves = {}
        self.classes = {}
        for uid, values in sorted(donors.items()):
            w = np.asarray(values, dtype=float).copy()
            if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w < 0):
                raise ValueError(f"Invalid measured donor {uid}")
            w.flags.writeable = False
            self.waves[uid] = w
            self.classes[uid] = self.shape(w)
        self.library = Library(self.waves, self.meter)

    def shape(self, w):
        return dict(bucket=len(w)*self.dt//1800, platforms=len(self.meter.spans(w)),
                    ending=self.meter.ending(w)[0])

    def plan(self, seed, request=None, *, seam_context=False):
        if request is not None:
            if set(request) != {"bucket","platforms","ending"} or request["ending"] not in {"low","middle","high"}:
                raise ValueError("Use bucket, platforms and ending for a coarse programme request")
            if any(not isinstance(request[k], Integral) or request[k]<0 for k in ("bucket","platforms")):
                raise ValueError("bucket and platforms must be nonnegative integers")
        if seam_context and self.dt != 1:
            raise ValueError("Measured pre-rise seam selection was validated only at 1 second")
        rec = dict(dt=self.dt, seed=int(seed), request=request, status="unsupported", route=None,
                   reason=None, pieces=[], donor=None, shape=None, energy_wh=None, seam_offsets=[])
        matches = [uid for uid, spec in self.classes.items() if request is None or spec==request]
        rec["n_intact"] = len(matches)
        if matches:
            uid = matches[np.random.default_rng(seed).integers(len(matches))]
            parts = [Piece(uid,0,len(self.waves[uid]))]
            rec.update(donor=uid,route="history_frequency" if request is None else "intact")
        else:
            if not self.waves:
                rec["reason"]="empty_history"
                return None,rec
            bucket,count,ending=request["bucket"],request["platforms"],request["ending"]
            lib=self.library
            tails=[p for p in lib.pooled[2] if lib.ends[p.activity]==ending]
            lo=(1800*bucket+self.dt-1)//self.dt
            hi=(1800*(bucket+1)-1)//self.dt
            if count==0 or not tails or (count>1 and not lib.pooled[1]):
                rec["reason"]="no_zero_platform_witness" if count==0 else ("no_terminal_piece" if not tails else "no_interplatform_piece")
                return None,rec
            if count*60>(bucket+1)*1800:
                rec["reason"]="platforms_exceed_time_budget"
                return None,rec
            groups=[lib.pooled[0]]+[lib.pooled[1]]*(count-1)+[tails]
            cap=sum(max(p.size for p in g) for g in groups)
            if lo>cap:
                rec["reason"]="length_unreachable"
                return None,rec
            witness=find_length(groups,lo,min(hi,cap),(lo+hi)//2)
            if not witness:
                rec["reason"]="length_unreachable"
                return None,rec
            parts,refs,center=choose_prefix(lib,count,ending,sum(p.size for p in witness))
            rec.update(route="prefix_pieces",early_first_s=float(center*self.dt),first_reference_ids=refs)
        original=list(parts)
        if seam_context:
            for j,(left,right) in enumerate(zip(original,original[1:])):
                shift=choose(self.waves[left.activity],left.stop,self.waves[right.activity],right.start,left.size)
                if shift:
                    parts[j]=Piece(left.activity,parts[j].start,left.stop-shift)
                    parts[j+1]=Piece(right.activity,right.start-shift,right.stop)
                rec["seam_offsets"].append(shift)
        w=np.concatenate([self.waves[p.activity][p.start:p.stop] for p in parts])
        shape=self.shape(w)
        if request is not None and shape!=request:
            rec.update(reason="waveform_readback_mismatch",shape=shape)
            return None,rec
        rec.update(status="ok",pieces=[[p.activity,p.start,p.stop] for p in parts],shape=shape,
                   energy_wh=float(w.sum()*self.dt/3600),peak_w=float(w.max()))
        return w,rec


def plan_program(donors, dt, seed, request=None, *, seam_context=False):
    """Callers supply only donors ended before launch; opt in to seams for ECO at 1 s."""
    return ProgrammeBank(donors,dt).plan(seed,request,seam_context=seam_context)
