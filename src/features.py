"""
features.py
===========
Protocol-agnostic feature extraction.

A packet is described ONLY by observable, vendor-neutral quantities. No
vendor message is parsed, no function code is read, no port number is used.
Every feature belongs to one of the four families the brief names:

  A. LENGTH   - payload size, and the size of the segment train it belongs to
                (recovers application PDU size whatever the MSS)
  B. CONTENT  - byte-value distribution: entropy, compressibility, printable
                and zero ratios, runs. Computed on the whole payload and on
                its "tail" (past the first 16 bytes, where headers live)
  C. TIMING   - inter-arrival, request->response turnaround, regularity, and
                TEMPLATE PERIODICITY: how regularly a same-direction,
                same-length message recurs, and how byte-similar it is to its
                previous occurrence. (Polling = the same message again and
                again; logic download = never the same bytes twice.)
  R. RELATIVE - length and timing re-expressed relative to the session's own
                median (scale-free: a 5 s DNP3 poll and a 50 ms Modbus poll
                both look "typical" for their session)
  D. CONTEXT  - direction, who initiated, same-direction runs, the paired
                request/response size ratio, windowed
                neighbourhood statistics, and position (only meaningful when
                the capture saw the session start, which is also a feature)

Only payload-bearing packets ("messages") get feature rows and labels.
Pure ACK / SYN / FIN packets mark the session start but are not classified.

Deliberately EXCLUDED (found to be shortcuts under leave-one-vendor-out):
transport identity (TCP vs UDP) and pure-ACK counts. Both encode the
vendor's transport stack rather than the message's job. In training, UDP
traffic happened to be mostly EtherNet/IP implicit I/O, so a model given
`is_udp` labelled every Omron FINS (UDP) packet io_transfer (macro-F1 0.01).

Output of build_feature_matrix(sessions):
    X        float32 [n_messages, n_features]
    y        list of ground-truth labels (None where unknown)
    vendors  list of ground-truth vendors (None where unknown)
    names    feature names
    meta     per-row bookkeeping (session index, packet index, flow, ts, dir)
"""

from __future__ import annotations

import math
import zlib
from typing import List, Optional

import numpy as np

from packet import Packet

FEATURE_FAMILY = {}


def _fam(family: str, *names: str) -> List[str]:
    for n in names:
        FEATURE_FAMILY[n] = family
    return list(names)


FEATURE_NAMES = (
    _fam("length", "log_len", "len_bucket_small", "len_bucket_bulk",
         "train_count", "log_train_bytes", "pos_in_train", "len_vs_window_max")
    + _fam("content", "entropy", "hi_nibble_entropy", "distinct_ratio",
           "printable_ratio", "zero_ratio", "max_run_ratio", "byte_std",
           "compress_ratio", "tail_entropy", "tail_printable", "tail_zero")
    + _fam("timing", "log_dt_prev", "log_dt_next", "log_turnaround",
           "regularity_window", "log_template_period", "template_period_cv",
           "template_count_window", "template_similarity",
           "max_similarity_recent")
    + _fam("relative", "rel_log_len", "len_rank", "rel_dt_prev",
           "rel_turnaround", "rel_template_period", "rel_train_bytes")
    + _fam("context", "direction", "server_initiated",
           "log_same_dir_run", "log_pair_ratio", "log_pair_len",
           "client_byte_frac_window",
           "bulk_frac_window", "mean_entropy_window", "mean_log_len_window",
           "dir_switch_rate_window", "prev_log_len", "next_log_len",
           "prev_entropy", "next_entropy", "prev_dir_same", "next_dir_same",
           "saw_session_start", "log_msg_index", "log_time_in_session")
)

W = 8                 # neighbourhood half-width (messages)
TRAIN_GAP = 0.0012    # same-direction segments closer than this form a train
_PRINTABLE = np.zeros(256, dtype=bool)
_PRINTABLE[32:127] = True
_PRINTABLE[[9, 10, 13]] = True


def _content(payload: bytes):
    n = len(payload)
    arr = np.frombuffer(payload, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    nz = counts[counts > 0] / n
    ent = float(-(nz * np.log2(nz)).sum()) / 8.0
    hc = np.bincount(arr >> 4, minlength=16)
    hz = hc[hc > 0] / n
    hent = float(-(hz * np.log2(hz)).sum()) / 4.0
    distinct = float((counts > 0).sum()) / min(n, 256)
    printable = float(counts[_PRINTABLE].sum()) / n
    zero = float(counts[0]) / n
    if n > 1:
        change = np.flatnonzero(arr[1:] != arr[:-1])
        bounds = np.concatenate(([-1], change, [n - 1]))
        max_run = float(np.diff(bounds).max()) / n
    else:
        max_run = 1.0
    std = float(arr.std()) / 128.0
    comp = (len(zlib.compress(payload, 1)) / n) if n >= 16 else 1.0
    if n > 32:
        tail = arr[16:]
        tc = np.bincount(tail, minlength=256)
        tz = tc[tc > 0] / tail.size
        t_ent = float(-(tz * np.log2(tz)).sum()) / 8.0
        t_pr = float(tc[_PRINTABLE].sum()) / tail.size
        t_zero = float(tc[0]) / tail.size
    else:
        t_ent, t_pr, t_zero = ent, printable, zero
    return (ent, hent, distinct, printable, zero, max_run, std, min(comp, 1.5),
            t_ent, t_pr, t_zero)


def _similarity(a: bytes, b: bytes) -> float:
    """Fraction of identical bytes at identical offsets (same-length msgs)."""
    if not a or len(a) != len(b):
        return 0.0
    x = np.frombuffer(a, dtype=np.uint8)
    y = np.frombuffer(b, dtype=np.uint8)
    return float((x == y).mean())


def _lg(x: float) -> float:
    return math.log1p(max(0.0, x))


def _session_features(session: List[Packet]):
    n_all = len(session)
    if n_all == 0:
        return None
    t0 = session[0].ts
    saw_start = 1.0 if (session[0].proto == "tcp"
                        and session[0].tcp_flags & 0x02) else 0.0

    msg_idx = [i for i, p in enumerate(session) if p.payload]
    m = len(msg_idx)
    if m == 0:
        return None
    msgs = [session[i] for i in msg_idx]
    plen = np.array([len(p.payload) for p in msgs], dtype=np.float64)
    ts = np.array([p.ts for p in msgs])
    dirs = np.array([p.direction or 1 for p in msgs], dtype=np.int64)
    logl = np.log1p(plen)

    content = np.array([_content(p.payload) for p in msgs])
    ent = content[:, 0]

    # --- segment trains: consecutive same-direction messages, tiny gaps -----
    train_id = np.zeros(m, dtype=np.int64)
    tid = 0
    for i in range(1, m):
        if not (dirs[i] == dirs[i - 1] and ts[i] - ts[i - 1] < TRAIN_GAP):
            tid += 1
        train_id[i] = tid
    tr_count = np.bincount(train_id).astype(np.float64)
    tr_bytes = np.bincount(train_id, weights=plen)
    pos_in_train = np.zeros(m)
    for i in range(1, m):
        if train_id[i] == train_id[i - 1]:
            pos_in_train[i] = pos_in_train[i - 1] + 1

    # --- same-direction runs (in messages) ----------------------------------
    run = np.ones(m)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and dirs[j + 1] == dirs[i]:
            j += 1
        run[i:j + 1] = j - i + 1
        i = j + 1

    # --- template recurrence: same direction + same length -------------------
    last_seen = {}                 # (dir,len) -> list of (ts, payload)
    t_period = np.full(m, -1.0)
    t_cv = np.full(m, -1.0)
    t_sim = np.zeros(m)
    recent_same_dir = {1: [], -1: []}
    max_sim = np.zeros(m)
    for i, p in enumerate(msgs):
        key = (dirs[i], int(plen[i]))
        hist = last_seen.get(key)
        if hist:
            t_period[i] = ts[i] - hist[-1][0]
            t_sim[i] = _similarity(p.payload, hist[-1][1])
            if len(hist) >= 3:
                gaps = np.diff([h[0] for h in hist[-6:]] + [ts[i]])
                mu = gaps.mean()
                t_cv[i] = min(3.0, gaps.std() / mu) if mu > 0 else 0.0
        last_seen.setdefault(key, []).append((ts[i], p.payload))
        if len(last_seen[key]) > 8:
            last_seen[key].pop(0)
        rec = recent_same_dir[dirs[i]]
        best = 0.0
        for q in rec:
            if len(q) == len(p.payload):
                best = max(best, _similarity(p.payload, q))
        max_sim[i] = best
        rec.append(p.payload)
        if len(rec) > 8:
            rec.pop(0)

    lens_int = plen.astype(np.int64)

    # --- session-relative scales (make timing / size vendor-scale-free) ----
    dts = np.diff(ts)
    med_dt = float(np.median(dts[dts > 0])) if (dts > 0).any() else 1e-3
    turns = [ts[i] - ts[i - 1] for i in range(1, m) if dirs[i] != dirs[i - 1]]
    turns = np.array([t for t in turns if t > 0])
    med_turn = float(np.median(turns)) if turns.size else med_dt
    per = t_period[t_period > 0]
    med_per = float(np.median(per)) if per.size else med_dt
    med_logl = float(np.median(logl))
    med_trb = float(np.median(np.log1p(tr_bytes)))
    order = np.argsort(np.argsort(plen, kind="stable"), kind="stable")
    rank = order / max(1, m - 1)

    def rel(x, scale):
        return math.log((x + 1e-6) / (scale + 1e-6)) if x >= 0 else -9.0

    rows = []
    for i in range(m):
        p = msgs[i]
        lo, hi = max(0, i - W), min(m, i + W + 1)
        win = slice(lo, hi)
        wl = plen[win]
        wd = dirs[win]

        dt_prev = ts[i] - ts[i - 1] if i > 0 else -1.0
        dt_next = ts[i + 1] - ts[i] if i < m - 1 else -1.0
        # turnaround: time since the previous OPPOSITE-direction message
        turn = -1.0
        if i > 0 and dirs[i - 1] != dirs[i]:
            turn = ts[i] - ts[i - 1]
        # server-initiated: server speaks without a client message just before
        srv_init = 1.0 if (dirs[i] == -1 and (i == 0 or dirs[i - 1] == -1)
                           and pos_in_train[i] == 0) else 0.0

        # regularity of message starts in the window
        wts = ts[win]
        if wts.size >= 4:
            g = np.diff(wts)
            g = g[g > 0]
            reg = 1.0 / (1.0 + g.std() / g.mean()) if g.size >= 3 else 0.0
        else:
            reg = 0.0

        # template count in window (same dir + same len)
        tcount = float(((lens_int[win] == lens_int[i]) & (wd == dirs[i])).sum())

        # paired message: next opposite (for client) / previous opposite
        pair_len = -1.0
        if dirs[i] == 1:
            for j in range(i + 1, min(m, i + 6)):
                if dirs[j] != dirs[i]:
                    pair_len = tr_bytes[train_id[j]]
                    break
        else:
            for j in range(i - 1, max(-1, i - 6), -1):
                if dirs[j] != dirs[i]:
                    pair_len = tr_bytes[train_id[j]]
                    break
        my_bytes = tr_bytes[train_id[i]]
        pair_ratio = (math.log1p(my_bytes) - math.log1p(pair_len)) if pair_len >= 0 else 0.0

        # window aggregates
        cb = wl[wd == 1].sum()
        cbf = float(cb / wl.sum()) if wl.sum() > 0 else 0.5
        bulk = float((wl >= 400).mean())
        sw = float((np.diff(wd) != 0).mean()) if wd.size > 1 else 0.0

        c = content[i]
        relrow = [logl[i] - med_logl, rank[i], rel(dt_prev, med_dt),
                  rel(turn, med_turn), rel(t_period[i], med_per),
                  math.log1p(my_bytes) - med_trb]
        rows.append([
            # A length
            logl[i], 1.0 if plen[i] <= 64 else 0.0, 1.0 if plen[i] >= 400 else 0.0,
            min(tr_count[train_id[i]], 50.0), math.log1p(my_bytes),
            min(pos_in_train[i], 50.0), plen[i] / wl.max(),
            # B content
            *c,
            # C timing
            _lg(dt_prev * 1000) if dt_prev >= 0 else -1.0,
            _lg(dt_next * 1000) if dt_next >= 0 else -1.0,
            _lg(turn * 1000) if turn >= 0 else -1.0,
            reg,
            _lg(t_period[i] * 1000) if t_period[i] >= 0 else -1.0,
            t_cv[i], tcount, t_sim[i], max_sim[i],
            # relative
            *relrow,
            # D context
            float(dirs[i]), srv_init, math.log1p(run[i]),
            pair_ratio, math.log1p(pair_len) if pair_len >= 0 else -1.0,
            cbf, bulk,
            float(ent[win].mean()), float(logl[win].mean()), sw,
            logl[i - 1] if i > 0 else -1.0, logl[i + 1] if i < m - 1 else -1.0,
            ent[i - 1] if i > 0 else -1.0, ent[i + 1] if i < m - 1 else -1.0,
            float(dirs[i - 1] == dirs[i]) if i > 0 else -1.0,
            float(dirs[i + 1] == dirs[i]) if i < m - 1 else -1.0,
            saw_start, math.log1p(i), _lg(ts[i] - t0),
        ])
    X = np.asarray(rows, dtype=np.float32)
    return X, msg_idx, msgs


def build_feature_matrix(sessions: List[List[Packet]],
                         labels_override: Optional[List[List[Optional[str]]]] = None):
    """Feature rows for every payload-bearing packet of every session.

    `labels_override` (one list per session, aligned with packets) replaces
    the packets' own .label, e.g. with labels produced by the rule sets.
    """
    Xs, y, vendors, meta = [], [], [], []
    for si, sess in enumerate(sessions):
        out = _session_features(sess)
        if out is None:
            continue
        X, msg_idx, msgs = out
        Xs.append(X)
        for k, (pi, p) in enumerate(zip(msg_idx, msgs)):
            lab = labels_override[si][pi] if labels_override is not None else p.label
            y.append(lab)
            vendors.append(p.vendor)
            meta.append(dict(session=si, pkt=pi, flow_id=p.flow_id, ts=p.ts,
                             direction=int(p.direction or 1),
                             scenario=p.scenario))
    X = np.vstack(Xs) if Xs else np.zeros((0, len(FEATURE_NAMES)), np.float32)
    assert X.shape[1] == len(FEATURE_NAMES), (X.shape, len(FEATURE_NAMES))
    return X, y, vendors, list(FEATURE_NAMES), meta


if __name__ == "__main__":
    import time
    from simnet.scenarios import generate_dataset
    from sessionize import sessionize
    t = time.time()
    pk = generate_dataset(scenarios_per_vendor=6, seed=3)
    ss = sessionize(pk)
    X, y, v, names, meta = build_feature_matrix(ss)
    print("X", X.shape, "in %.1fs" % (time.time() - t),
          "NaN:", bool(np.isnan(X).any()), "inf:", bool(np.isinf(X).any()))
