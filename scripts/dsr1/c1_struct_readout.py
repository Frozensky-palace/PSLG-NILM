#!/usr/bin/env python
"""C1 structure-layer (S) readout: waveform -> state path -> structure.

Registration: docs/dataset_simulation/C1_C1_DEV... -> see
`docs/dataset_simulation/C1_DEV_EVALUATION_PROTOCOL_2026-10-30.md` §2.3.
The S layer is read from the ACTUAL OUTPUT WAVEFORM, never from the request
that asked for it: the request path is a demand, the readout path is what the
generator produced.

Chain (all frozen pieces reused verbatim):
  shape_cuts (frozen policy) -> descriptor (7-dim, duration-free)
  -> RobustScaler centre/scale + nearest centre (frozen K2 vocabulary)
  -> cuts_to_merged (adjacent same-state merge rule)
  -> structure quantities.

Undefined handling follows the registration: a cut fallback counts as one
segment (never dropped); no-high-run leaves the high dwell as NaN; an empty
waveform is a read failure, not a silent zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for p in (str(_REPO), str(_REPO / "scripts" / "dsr1")):
    if p not in sys.path:
        sys.path.insert(0, p)

from t06au_common_pool_v4_terminal import cuts_to_merged  # noqa: E402
from t06k_shape_policy import shape_cuts  # noqa: E402

PROTOCOL = "DSR1_C1_STRUCT_READOUT_20261030"


def load_vocab(vocab_dir: Path, tag: str) -> dict:
    with np.load(Path(vocab_dir) / tag / f"clustering_{tag}.npz",
                 allow_pickle=False) as z:
        return {k: z[k] for k in ("scaler_center", "scaler_scale", "centers")}


def readout_path(grid_p, step_s: float, seg_cfg: dict, clz: dict) -> list:
    """Output waveform -> merged state path [(lo, hi, label), ...]."""
    grid_p = np.asarray(grid_p, dtype=np.float64)
    if grid_p.size == 0:
        raise ValueError("empty waveform")
    t = np.arange(grid_p.size, dtype=np.float64) * step_s
    cuts, audit = shape_cuts(t, grid_p, seg_cfg)
    merged = cuts_to_merged([int(c) for c in cuts], grid_p, clz)
    merged = [(int(lo), int(hi), int(lab)) for lo, hi, lab in merged]
    return merged, audit


def structure(grid_p, step_s: float, seg_cfg: dict, clz: dict) -> dict:
    """The S-layer quantities, read from the waveform only."""
    merged, audit = readout_path(grid_p, step_s, seg_cfg, clz)
    labels = [lab for _, _, lab in merged]
    dwell = [(hi - lo) * step_s for lo, hi, _ in merged]
    high = [d for d, lab in zip(dwell, labels) if lab == 1]
    nonhigh = [d for d, lab in zip(dwell, labels) if lab == 0]
    return {
        "n_runs": len(merged),
        "n_high_runs": len(high),
        "repetition": len(high),
        "high_run_dwell_median_s": (float(np.median(high)) if high
                                    else float("nan")),
        "nonhigh_run_dwell_median_s": (float(np.median(nonhigh)) if nonhigh
                                       else float("nan")),
        "end_condition": "ends_high" if labels[-1] == 1 else "back_to_low",
        "order_path": "-".join(str(v) for v in labels),
        "path_length": len(merged),
        "cut_reason": audit["reason"],
        "dwell_s": [float(d) for d in dwell],
    }
