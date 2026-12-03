"""Compose unchanged, native-grid training pieces at an observed rising edge."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import ceil, floor

import numpy as np


@dataclass(frozen=True, order=True)
class Piece:
    activity: str
    start: int
    stop: int

    @property
    def size(self):
        return self.stop - self.start


@dataclass(frozen=True)
class Meter:
    dt: int
    high: float
    min_high_s: int
    tail_s: int
    low: float = 200.

    def spans(self, w):
        edges = np.diff(np.r_[False, w >= self.high, False].astype(int))
        return [(int(a), int(b)) for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1))
                if (b-a)*self.dt >= self.min_high_s]

    def ending(self, w):
        width = ceil(self.tail_s/self.dt)
        if len(w) < width:
            raise ValueError("incomplete tail observation")
        weights = np.full(width,self.dt)
        weights[0] = self.tail_s - (width-1)*self.dt
        watts = float(np.average(w[-width:], weights=weights))
        return ("low" if watts <= self.low else "high" if watts >= self.high else "middle"), watts


class Library:
    def __init__(self, waves, meter):
        self.waves = waves
        self.meter = meter
        self.by_id = {}
        self.ends = {}
        self.highs = {}
        self.motifs = {}
        sep = ceil(meter.min_high_s/meter.dt)
        for uid,w in sorted(waves.items()):
            if not np.isfinite(w).all() or w.ndim != 1:
                raise ValueError(uid)
            runs = meter.spans(w)
            self.highs[uid] = runs
            self.ends[uid] = meter.ending(w)[0]
            self.motifs[uid] = [(a,b+sep) for a,b in runs if b+sep<=len(w) and (w[b:b+sep]<meter.high).all()]
            if runs:
                starts = [a for a,_ in runs]
                self.by_id[uid] = ([Piece(uid,0,starts[0])],
                    [Piece(uid,a,b) for a,b in zip(starts,starts[1:])],
                    [Piece(uid,starts[-1],len(w))])
        groups = list(self.by_id.values())
        self.pooled = [[p for g in groups for p in g[i]] for i in range(3)]

    def candidates(self, minutes, count, end):
        if count < 1 or minutes <= 0 or end not in ("low","high"):
            raise ValueError("request needs positive duration, at least one high interval and low/high ending")
        target = minutes*60/self.meter.dt
        lower,upper = ceil(target*.9-1e-9),floor(target*1.1+1e-9)
        tails = [p for p in self.pooled[2] if self.ends[p.activity]==end]
        evidence = dict(observed_terminal_activities=len(tails), internal_blocks=len(self.pooled[1]),
                        native_duration_activities=sum(lower<=len(w)<=upper for w in self.waves.values()),
                        same_tail_all_activities=sum(v==end for v in self.ends.values()))
        def normalize(pieces):
            return [p for p in pieces if p.size]
        native, repeats = [], []
        for uid,w in sorted(self.waves.items()):
            if self.ends[uid]!=end:
                continue
            n = len(self.highs[uid])
            if n==count and lower<=len(w)<=upper:
                native.append((abs(len(w)-target),uid,[Piece(uid,0,len(w))]))
            adds = count-n
            if n==0 or not 1<=adds<=2:
                continue
            for choice in combinations_with_replacement(self.motifs[uid],adds):
                size = len(w)+sum(b-a for a,b in choice)
                if not lower<=size<=upper:
                    continue
                pos, parts = 0,[]
                for a,b in choice:
                    parts.extend([Piece(uid,pos,b), Piece(uid,a,b)])
                    pos=b
                parts.append(Piece(uid,pos,len(w)))
                repeats.append((adds,abs(size-target),uid,choice,parts))
        if native:
            return "native",normalize(min(native)[-1]),evidence
        if repeats:
            n,_,uid,choices,parts=min(repeats)
            first=self.motifs[uid][0]
            code = ("first_repeat" if choices==(first,) else "alternate_single" if n==1
                    else "repeat_twice_first" if all(x==first for x in choices) else "repeat_twice_other")
            return code,normalize(parts),evidence
        if not tails:
            return "no_measured_ending",[],evidence
        same = []
        for uid,(p,m,s) in self.by_id.items():
            if self.ends[uid]!=end:
                continue
            parts = find_length([p]+[m]*(count-1)+[s],lower,upper,target)
            if parts:
                same.append((abs(sum(x.size for x in parts)-target),uid,parts))
        if same:
            return "within_activity_blocks",normalize(min(same)[-1]),evidence
        if count>1 and not self.pooled[1]:
            return "no_measured_interplatform_block",[],evidence
        mixed = find_length([self.pooled[0]]+[self.pooled[1]]*(count-1)+[tails],lower,upper,target)
        if mixed:
            return "across_activity_blocks",normalize(mixed),evidence
        # Include all same-activity repetition plans in this attainable range,
        # even when shorter or longer than the request. Endpoint from an
        # unaltered terminal piece is required by both grammars.
        families=[self.pooled[0]]+[self.pooled[1]]*(count-1)+[tails]
        reachable=1
        for group in families:
            prev,reachable=reachable,0
            for size in {p.size for p in group}:
                reachable |= prev<<size
        for uid,w in self.waves.items():
            if self.ends[uid]!=end:
                continue
            adds=count-len(self.highs[uid])
            if adds==0:
                reachable |= 1<<len(w)
            elif 1<=adds<=2 and self.highs[uid]:
                for choice in combinations_with_replacement(self.motifs[uid],adds):
                    reachable |= 1<<(len(w)+sum(b-a for a,b in choice))
        assert not ((reachable>>lower)&((1<<(upper-lower+1))-1))
        below=reachable&((1<<lower)-1)
        above=reachable>>(upper+1)
        evidence["nearest_shorter_s"]=(below.bit_length()-1)*self.meter.dt if below else None
        evidence["nearest_longer_s"]=(upper+(above&-above).bit_length())*self.meter.dt if above else None
        return "unreachable_duration",[],evidence


def find_length(groups, lower, upper, target):
    """Exact integer subset-sum for ordered stages, with a reproducible witness."""
    mask = (1 << (upper+1))-1
    levels = [1]
    lookups = []
    for group in groups:
        options = {}
        for p in group:
            if p.size<=upper:
                options.setdefault(p.size,p)
        reached = 0
        for length in options:
            reached |= levels[-1]<<length
        reached &= mask
        if not reached:
            return None
        levels.append(reached)
        lookups.append(options)
    sizes = [n for n in range(lower,upper+1) if (levels[-1]>>n)&1]
    if not sizes:
        return None
    left = min(sizes,key=lambda n:(abs(n-target),n))
    seq = []
    for options,prior in zip(reversed(lookups),reversed(levels[:-1])):
        length = next(n for n in sorted(options) if n<=left and ((prior>>(left-n))&1))
        seq.append(options[length])
        left -= length
    assert left == 0
    return list(reversed(seq))


def realize(lib, pieces):
    """Plan edges and energy from source coordinates before reading the joined output."""
    expected, segments, joins = [],[],[]
    offset,wh = 0,0.
    for p in pieces:
        w=lib.waves[p.activity]
        part=w[p.start:p.stop]
        if segments:
            joins.append(float(abs(part[0]-segments[-1][-1])))
        for a,b in lib.highs[p.activity]:
            if p.start<=a and b<=p.stop:
                expected.append((offset+a-p.start,offset+b-p.start))
            elif max(a,p.start)<min(b,p.stop):
                raise ValueError("plan clipped an observed high interval")
        offset += p.size
        wh += float(part.sum()*lib.meter.dt/3600)
        segments.append(part)
    return np.concatenate(segments),expected,wh,joins
