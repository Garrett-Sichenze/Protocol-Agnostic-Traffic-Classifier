"""
modbus_cluster
==============
The Modbus/TCP + HDBSCAN pipeline from the "Clustering Modbus/TCP with
HDBSCAN" brief, end to end:

    capture (.pcap)
      -> pcap_reader + sessionize          packets -> TCP conversations
      -> transactions.extract_transactions step 1+2: MBAP parsed from bytes on
                                           any port; one row per request/response
      -> normalize.TransactionNormalizer   one-hot codes, log1p, robust scaling,
                                           missing indicators, ids/values left out
      -> normalize.reduce_keep_codes       UMAP/PCA on the continuous columns only;
                                           code one-hots kept intact
      -> cluster.run_hdbscan               step 3: HDBSCAN, several min_cluster_size
      -> cluster.summarize_clusters        step 4: noise first, named by function

    from modbus_cluster import cluster_capture
    result = cluster_capture("plant.pcap")        # min_cluster_size auto (~0.5% of rows)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from modbus_cluster.cluster import run_hdbscan, summarize_clusters
from modbus_cluster.normalize import TransactionNormalizer, reduce, reduce_keep_codes
from modbus_cluster.transactions import Transaction, extract_transactions


def auto_min_cluster_size(n: int) -> int:
    """~0.5% of transactions, at least 15: on simulated Modbus/UMAS this range
    (15-50 for ~10k transactions) surfaced every exception and write while
    keeping over-splitting moderate. Sweep around it on real data."""
    return max(15, int(round(0.005 * n)))


def operation_key(t: Transaction) -> tuple:
    """What a transaction DOES: function code, UMAS sub-function, MEI type,
    and whether it failed (Modbus exception / UMAS error)."""
    return (t.fc, t.umas_subfn, t.mei, bool(t.exception), t.umas_error == 1)


def _stratified_hdbscan(txs, Zc, min_cluster_size, min_samples):
    """Operation first, then density.

    Transactions are split by operation_key; HDBSCAN runs on the continuous
    (size / timing / address) coordinates WITHIN each operation. Consequences:
      * an operation seen fewer than min_cluster_size times is noise by
        construction, so a rare command can never be swept into a big cluster;
      * one operation can never be absorbed into another operation's cluster;
      * within an operation, HDBSCAN still separates different rhythms,
        sizes and address blocks, and flags timing outliers as noise.
    Found necessary on a real UMAS capture: with one joint HDBSCAN at
    min_cluster_size=50, STOP/START PLC were absorbed into release-reservation
    clusters (similar size and timing; the code distance was outvoted by
    HDBSCAN's coarse density estimate)."""
    labels = np.full(len(txs), -1, dtype=np.int64)
    groups: Dict[tuple, List[int]] = {}
    for i, t in enumerate(txs):
        groups.setdefault(operation_key(t), []).append(i)
    next_id = 0
    for key, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < min_cluster_size:
            continue                                   # rare operation -> noise
        idx = np.array(idx)
        Zg = Zc[idx]
        if np.allclose(Zg.std(axis=0), 0):             # all identical: one cluster
            sub = np.zeros(len(idx), dtype=np.int64)
        else:
            # one operation is often one homogeneous behaviour: let HDBSCAN say
            # so, instead of forcing a split and dumping the rest into noise
            sub = run_hdbscan(Zg, min_cluster_size, min_samples, allow_single_cluster=True)
        for c in sorted(set(sub.tolist()) - {-1}):
            labels[idx[sub == c]] = next_id
            next_id += 1
    return labels


def guard_minority_operations(txs: List[Transaction], labels: np.ndarray,
                              min_cluster_size: int) -> tuple:
    """Absorption guard (runs after HDBSCAN).

    In each cluster, an operation that is NOT the cluster's dominant operation
    and has fewer than min_cluster_size rows there is moved to noise. A rare
    command (STOP PLC, an undocumented sub-function, a refused request) can
    then never hide inside a big cluster of something else, while sizeable
    mixtures (e.g. reservations that succeed and fail at the same rate) stay.
    Returns (new_labels, number_of_rows_moved)."""
    from collections import Counter
    lab = labels.copy()
    moved = 0
    for c in set(lab.tolist()) - {-1}:
        idx = np.flatnonzero(lab == c)
        ops = Counter(operation_key(txs[i]) for i in idx)
        dominant = ops.most_common(1)[0][0]
        for i in idx:
            k = operation_key(txs[i])
            if k != dominant and ops[k] < min_cluster_size:
                lab[i] = -1
                moved += 1
    return lab, moved


def _unit_scale(Z: np.ndarray) -> np.ndarray:
    """Put reduced coordinates on the same scale as the code columns.
    UMAP's output units are arbitrary (often spanning 10-20), which made the
    fixed code separation look small; rescale by one global factor (shape
    preserved) so the median inter-quartile range is 1."""
    q = np.percentile(Z, 75, axis=0) - np.percentile(Z, 25, axis=0)
    s = float(np.median(q[q > 1e-9])) if (q > 1e-9).any() else 1.0
    return (Z - np.median(Z, axis=0)) / s


def cluster_transactions(txs: List[Transaction], min_cluster_size: Optional[int] = None,
                         min_samples: Optional[int] = None, reducer: str = "auto",
                         n_components: int = 5, include_ids: bool = False,
                         raw_registers: bool = False, use_address: bool = True,
                         seed: int = 0, strategy: str = "guarded") -> Dict:
    """strategy:
      "guarded"    (default) one HDBSCAN over codes + continuous features,
                   reduced coordinates rescaled to the code scale, then the
                   absorption guard (guard_minority_operations)
      "joint"      the same without rescaling and guard (original design)
      "stratified" operation first, HDBSCAN within each operation
                   (zero absorption by construction, but over-reports noise
                   on routine traffic; kept for comparison)"""
    from .cluster import learn_umas_roles
    learn_umas_roles(txs)   # name unnamed UMAS codes by behaviour before describing
    from modbus_cluster.cluster import merge_by_function
    if min_cluster_size is None:
        min_cluster_size = auto_min_cluster_size(len(txs))
    norm = TransactionNormalizer(include_ids=include_ids, raw_registers=raw_registers,
                                 use_address=use_address)
    X = norm.fit_transform(txs)
    if strategy == "stratified":
        Zc, used = (X[:, :norm.n_continuous], "none") if reducer == "none" else \
            reduce(X[:, :norm.n_continuous], reducer, n_components, seed)
        labels = _stratified_hdbscan(txs, Zc, min_cluster_size, min_samples)
        merged = merge_by_function(txs, labels)
        return dict(labels=labels, merged=merged, X=X, Z=Zc, reducer=used + "/by-operation",
                    columns=norm.columns, min_cluster_size=min_cluster_size,
                    summary=summarize_clusters(txs, labels),
                    merged_summary=summarize_clusters(txs, merged))
    if reducer == "all":                       # old behaviour: reduce codes too
        Z, used = reduce(X, "auto", n_components, seed)
    elif reducer == "none":
        Z, used = X, "none"
    else:
        Z, used = reduce_keep_codes(X, norm.n_continuous, reducer, n_components, seed)
    moved = 0
    if strategy == "guarded" and reducer not in ("all",):
        nc = Z.shape[1] - (X.shape[1] - norm.n_continuous)     # reduced continuous width
        if reducer != "none":
            Z = np.hstack([_unit_scale(Z[:, :nc]), Z[:, nc:]])
        labels = run_hdbscan(Z, min_cluster_size, min_samples)
        labels, moved = guard_minority_operations(txs, labels, min_cluster_size)
        used += "+guard"
    else:
        labels = run_hdbscan(Z, min_cluster_size, min_samples)
    merged = merge_by_function(txs, labels)
    return dict(labels=labels, merged=merged, X=X, Z=Z, reducer=used, columns=norm.columns,
                min_cluster_size=min_cluster_size, guard_moved=moved,
                summary=summarize_clusters(txs, labels),
                merged_summary=summarize_clusters(txs, merged))


def cluster_capture(path: str, **kw) -> Dict:
    from pcap_reader import read_pcap
    from sessionize import sessionize
    sessions = sessionize(read_pcap(path))
    txs, n_modbus = extract_transactions(sessions)
    if not txs:
        return dict(transactions=[], n_modbus_sessions=0, summary=[])
    res = cluster_transactions(txs, **kw)
    res.update(transactions=txs, n_modbus_sessions=n_modbus)
    return res
