"""
dataset.py
==========
Turn a capture (simulated or real) into model-ready arrays.

    D = build(sessions)          # from any list of sessions
    D = simulated(seed, n)       # simulator -> sessions -> arrays

Every array is aligned row-for-row (one row per labelled message):
    X          protocol-agnostic features
    y          message type (str)
    vendor     ground-truth vendor (evaluation bookkeeping only)
    sess       global session id (for grouping / smoothing)
    scenario   simulator scenario id (for grouped CV; None for real data)
    saw_start  did the capture see the session start (SYN)?
    Xsig       VENDOR-SIGNATURE baseline features: server port, first 8
               payload bytes, payload length. Exactly what a per-vendor
               signature uses, and what the agnostic model is forbidden.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from augment import augment_sessions
from features import build_feature_matrix
from sessionize import sessionize
from simnet.scenarios import generate_dataset


def _sig_row(p) -> list:
    srv = p.dst_port if p.direction == 1 else p.src_port
    b = p.payload[:8].ljust(8, b"\x00")
    return [float(srv), float(p.direction or 1), *map(float, b), float(len(p.payload))]


def build(sessions: List[list], labels_override=None, keep_unlabelled=False) -> Dict:
    X, y, v, names, meta = build_feature_matrix(sessions, labels_override)
    y = np.array(y, dtype=object)
    keep = np.ones(len(y), bool) if keep_unlabelled else np.array([l is not None for l in y])
    rows = [m for m, k in zip(meta, keep) if k]
    Xsig = np.array([_sig_row(sessions[m["session"]][m["pkt"]]) for m in rows],
                    dtype=np.float32).reshape(-1, 11)
    return dict(
        X=X[keep], y=np.array([str(l) for l in y[keep]]), names=names,
        vendor=np.array([str(x) for x in np.array(v, dtype=object)[keep]]),
        sess=np.array([m["session"] for m in rows], dtype=np.int64),
        pkt=np.array([m["pkt"] for m in rows], dtype=np.int64),
        scenario=np.array([str(m["scenario"]) for m in rows]),
        saw_start=X[keep][:, names.index("saw_session_start")] > 0.5,
        Xsig=Xsig, meta=rows,
    )


def simulated(seed: int = 11, n: int = 24, augment: bool = True,
              aug_seed: Optional[int] = None) -> Dict:
    sessions = sessionize(generate_dataset(scenarios_per_vendor=n, seed=seed))
    D = build(sessions)
    D["sessions"] = sessions
    if augment:
        A = build(augment_sessions(sessions, copies=1,
                                   seed=seed * 7 + 1 if aug_seed is None else aug_seed))
        D["aug"] = dict(X=A["X"], y=A["y"], vendor=A["vendor"])
    return D


def subset(D: Dict, mask: np.ndarray) -> Dict:
    keys = ("X", "y", "vendor", "sess", "pkt", "scenario", "saw_start", "Xsig")
    return {k: D[k][mask] for k in keys} | {"names": D["names"]}
