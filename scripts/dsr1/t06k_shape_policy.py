"""Vendored shape-policy functions for the pool-v2 builder.

``descriptor`` and ``shape_cuts`` are copied VERBATIM from
scripts/dsr1/stable_shape_preannotation.py (the annotation lane's
deliverable, currently untracked). They are vendored here so that
t06k_common_pool_v2.py is rebuildable from tracked code alone — the audit
(2026-10-23 §7) flagged that the r1 pool could not be rebuilt remotely
because its builder imported the untracked file. The upstream file remains
the annotation lane's artifact; any semantic change there must be
re-vendored here with a new protocol identity.

Only PrimGLRModel is imported from the tracked src tree.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from models.time_segmentation.prim_glr import PrimGLRModel  # noqa: E402


def descriptor(p):
    """Duration-free robust physical descriptors; no semantic appliance names."""
    # Ignore the outer 20% when describing persistent shape. Raw spikes and
    # dips stay visible in the waveform and in later simulation evaluation.
    q=np.quantile(p,[.2,.25,.5,.75,.8]); med=q[2]
    delta=np.diff(p)
    return [med,q[0],q[4],q[4]-q[0],np.median(np.abs(p-med)),
            np.quantile(abs(delta),.8) if len(delta) else 0.,
            float(np.mean(p>1000.))]


def shape_cuts(t, p, cfg):
    """GLR proposals plus robust raw evidence; original sample indices returned."""
    step = cfg['analysis_grid_seconds']
    if len(t)<2: return [0,len(t)], {'reason':'insufficient_samples'}
    if np.max(np.diff(t)) > cfg['maximum_interpolation_gap_seconds']:
        return [0,len(t)], {'reason':'observation_gap_requires_review'}
    grid = np.arange(t[0],t[-1]+.001,step)
    x = np.interp(grid,t,p)
    n=len(x); w=max(3, min(round(cfg['glr_window_seconds']/step),n//10))
    features=PrimGLRModel._build_features(x,w)
    cs=np.vstack([np.zeros((1,features.shape[1])),np.cumsum(features,axis=0)])
    cq=np.vstack([np.zeros((1,features.shape[1])),np.cumsum(features**2,axis=0)])
    ix=np.arange(w,n-w)
    lm=(cs[ix]-cs[ix-w])/w; rm=(cs[ix+w]-cs[ix])/w
    lv=np.maximum(0,(cq[ix]-cq[ix-w])/w-lm**2)
    rv=np.maximum(0,(cq[ix+w]-cq[ix])/w-rm**2)
    score=np.zeros(n); score[ix]=np.sum((lm-rm)**2/(lv/w+rv/w+1e-12),axis=1)
    proposals=PrimGLRModel._pick_boundaries(score,.8,round(cfg['glr_candidate_gap_seconds']/step))
    width=max(5,round(cfg['local_evidence_seconds']/step))
    raw=np.zeros(n)
    if n>2*width:
        wins=np.lib.stride_tricks.sliding_window_view(x,width)
        left=wins[:n-2*width];right=wins[width:n-width]
        split=width//2
        lm=np.stack([np.median(left[:,:split],axis=1),np.median(left[:,split:],axis=1)])
        rm=np.stack([np.median(right[:,:split],axis=1),np.median(right[:,split:],axis=1)])
        scale=np.maximum(abs(np.median(left,axis=1)),abs(np.median(right,axis=1)))
        separation=np.maximum(0,np.maximum(rm.min(0)-lm.max(0),lm.min(0)-rm.max(0)))
        level=separation/np.maximum(cfg['evidence_level_floor_w'],cfg['evidence_level_relative']*scale)
        def spreads(z):
            return np.stack([np.diff(np.quantile(z[:,:split],[.25,.75],axis=1),axis=0)[0],
                             np.diff(np.quantile(z[:,split:],[.25,.75],axis=1),axis=0)[0]])
        ls,rs=spreads(left),spreads(right)
        change=np.maximum(0,np.maximum(rs.min(0)-ls.max(0),ls.min(0)-rs.max(0)))
        spread=change/np.maximum(cfg['evidence_spread_floor_w'],cfg['evidence_spread_relative']*scale)
        ratio=np.maximum(ls.min(0),rs.min(0))/np.maximum(5.,np.minimum(ls.min(0),rs.min(0)))
        spread[ratio<cfg['minimum_spread_ratio']]=0
        raw[width:n-width]=np.maximum(level,spread)
    # Direct evidence can recover a true edge masked by a window-feature halo.
    peaks=find_peaks(raw,height=1.,distance=max(1,round(cfg['minimum_shape_seconds']/step)))[0]
    all_proposals=sorted(set(proposals.tolist()+peaks.tolist()))
    radius=round(cfg['boundary_refine_seconds']/step)
    accepted={}
    for cp in all_proposals:
        lo=max(width,cp-radius); hi=min(n-width,cp+radius+1)
        if hi<=lo:continue
        best=float(np.max(raw[lo:hi]))
        tied=np.flatnonzero(raw[lo:hi]>=best*.99)+lo
        pos=int(max(tied,key=lambda j:abs(x[j]-x[j-1])))
        if raw[pos]>=1.:accepted[pos]=float(raw[pos])
    minshape=cfg['minimum_shape_seconds']
    chosen=[]
    for i in sorted(accepted,key=lambda z:accepted[z],reverse=True):
        when=grid[i]
        if when-t[0]<minshape or t[-1]+step-when<minshape:continue
        if all(abs(when-grid[j])>=minshape for j in chosen):chosen.append(i)
    cuts=sorted({0,len(t)}|{int(np.searchsorted(t,grid[i])) for i in chosen})
    return cuts, {'reason':'ok','glr_proposals':len(proposals),'raw_evidence_peaks':len(peaks),
                  'retained_boundaries':len(cuts)-2,'analysis_step_s':step}
