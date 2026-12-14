"""
modbus_cluster/cluster.py
=========================
Slides step 3b (HDBSCAN, several min_cluster_size values) and step 4
(review noise first, name clusters by function and address range).

HDBSCAN builds a density hierarchy and keeps the most stable clusters, so no
cluster count is chosen. Points that fit no cluster get label -1 (noise).
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (adjusted_rand_score, completeness_score,
                             homogeneity_score)

from labelers.rules import ModbusRules
from modbus_cluster.transactions import Transaction

FC_NAMES = {1: "read coils", 2: "read discrete inputs", 3: "read holding regs",
            4: "read input regs", 5: "write single coil", 6: "write single reg",
            15: "write multiple coils", 16: "write multiple regs", 23: "read/write regs",
            43: "device identification", 0x5A: "UMAS", 0x64: "scattered read (FC100)",
            8: "diagnostics"}
# public names (lirasenlared UMAS series, Kaspersky ICS CERT 2022); codes not
# listed print as hex and are suggested as "unknown"
UMAS_NAMES = {0x01: "init comm", 0x02: "read id", 0x03: "read project info",
              0x04: "read PLC info/status", 0x06: "read card info", 0x0A: "repeat",
              0x10: "take reservation", 0x11: "release reservation", 0x12: "keep-alive",
              0x20: "read memory block", 0x22: "read variables", 0x23: "write variables",
              0x24: "read coils/registers", 0x25: "write coils/registers",
              0x26: "data dictionary", 0x30: "init upload (PC->PLC)",
              0x31: "upload block (PC->PLC)", 0x32: "end upload (PC->PLC)",
              0x33: "init download (PLC->PC)", 0x34: "download block (PLC->PC)",
              0x35: "end download (PLC->PC)", 0x39: "read eth master data",
              0x40: "start PLC", 0x41: "stop PLC", 0x50: "monitor PLC", 0x58: "check PLC",
              0x6E: "0x6E (sim: nonce exchange)", 0x70: "read IO object",
              0x71: "write IO object", 0x73: "get status module"}


def run_hdbscan(Z: np.ndarray, min_cluster_size: int = 5,
                min_samples: Optional[int] = None,
                allow_single_cluster: bool = False) -> np.ndarray:
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                   allow_single_cluster=allow_single_cluster, copy=True).fit_predict(Z)


# Sub-functions with no public name whose role was worked out from the bytes of
# this capture (learn_umas_roles). Filled per run; empty until then.
INFERRED_UMAS: Dict[int, str] = {}


def _read_shaped(t: Transaction) -> bool:
    """Request ends in a 2-byte little-endian length N and the OK reply carries
    that same N followed by exactly N bytes: a block read."""
    q, r = t.req_data, t.resp_data
    if t.umas_error != 0 or len(q) < 2 or len(r) < 2:
        return False
    n = int.from_bytes(q[-2:], "little")
    return n > 0 and int.from_bytes(r[:2], "little") == n and len(r) == n + 2


def _write_shaped(t: Transaction) -> bool:
    """Request carries a length N followed by N data bytes and the OK reply
    carries no data: a block write."""
    q, r = t.req_data, t.resp_data
    if t.umas_error != 0 or len(q) < 4 or len(r) > 2:
        return False
    for off in range(0, min(len(q) - 2, 8) + 1):
        n = int.from_bytes(q[off:off + 2], "little")
        if n > 0 and len(q) == off + 2 + n:
            return True
    return False


def learn_umas_roles(txs: List[Transaction], min_share: float = 0.9) -> Dict[int, str]:
    """Name UMAS sub-functions that have no public name by how they behave.
    A sub-function is called a read (or write) only if at least `min_share`
    of its successful transactions have that shape, so one odd packet can't
    rename it. Codes that fit neither stay "no public name"."""
    INFERRED_UMAS.clear()
    by_sub: Dict[int, List[Transaction]] = {}
    for t in txs:
        if t.fc == 0x5A and t.umas_subfn >= 0 and t.umas_subfn not in UMAS_NAMES \
                and t.has_request and t.has_response and t.umas_error == 0:
            by_sub.setdefault(t.umas_subfn, []).append(t)
    for sub, T in by_sub.items():
        if sum(map(_read_shaped, T)) >= min_share * len(T):
            INFERRED_UMAS[sub] = "read"
        elif sum(map(_write_shaped, T)) >= min_share * len(T):
            INFERRED_UMAS[sub] = "write"
    return dict(INFERRED_UMAS)


def umas_name(sub: int) -> str:
    if sub in UMAS_NAMES:
        return UMAS_NAMES[sub]
    role = INFERRED_UMAS.get(sub)
    if role == "read":
        return f"0x{sub:02X} memory read (no public name)"
    if role == "write":
        return f"0x{sub:02X} memory write (no public name)"
    return f"0x{sub:02X} (no public name)"


def suggest_type(t: Transaction) -> str:
    """Name a transaction by its function code with the Modbus rule table.
    This is the 'label clusters by function' step done mechanically."""
    if t.fc == 0x5A and t.umas_subfn >= 0:
        lab = ModbusRules.umas_label(t.umas_subfn)
        if lab != "unknown":
            return lab
        role = INFERRED_UMAS.get(t.umas_subfn)
        return {"read": ModbusRules.UMAS[0x20], "write": ModbusRules.UMAS[0x23]}.get(role, "unknown")
    return ModbusRules.FC.get(t.fc, "unknown")


def describe(t: Transaction) -> str:
    s = FC_NAMES.get(t.fc, f"FC {t.fc}")
    if not t.has_request:
        return s + " (reply only, request not captured)"
    if t.fc == 0x5A and t.umas_subfn >= 0:
        s += " / " + umas_name(t.umas_subfn)
    if t.exception:
        s += f" -> EXCEPTION {t.exception:02d}"
    if t.umas_error == 1:
        s += " -> UMAS ERROR"
    return s


def summarize_clusters(txs: List[Transaction], labels: np.ndarray) -> List[Dict]:
    """One summary per cluster, NOISE FIRST, then smallest clusters first
    (rare behaviour is reviewed before bulk polling)."""
    groups: Dict[int, List[int]] = {}
    for i, c in enumerate(labels):
        groups.setdefault(int(c), []).append(i)
    order = sorted(groups, key=lambda c: (c != -1, len(groups[c])))
    out = []
    n = len(txs)
    for c in order:
        idx = groups[c]
        T = [txs[i] for i in idx]
        what = Counter(describe(t) for t in T)
        addrs = [t.addr for t in T if t.addr == t.addr]
        counts = [t.count for t in T if t.count == t.count]
        per = [t.period_ms for t in T if t.period_ms == t.period_ms]
        rt = [t.resp_time_ms for t in T if t.resp_time_ms == t.resp_time_ms]
        sugg = Counter(suggest_type(t) for t in T).most_common(1)[0][0]
        row = dict(
            cluster=c, size=len(T), share=round(len(T) / n, 4),
            contents="; ".join(f"{k} ({v / len(T):.0%})" for k, v in what.most_common(3)),
            address_range=f"{int(min(addrs))}-{int(max(addrs))}" if addrs else "",
            count_range=f"{int(min(counts))}-{int(max(counts))}" if counts else "",
            median_period_ms=round(float(np.median(per)), 1) if per else None,
            median_resp_ms=round(float(np.median(rt)), 2) if rt else None,
            exceptions=sum(1 for t in T if t.exception),
            umas_errors=sum(1 for t in T if t.umas_error == 1),
            sessions=len({t.session for t in T}),
            suggested_type=sugg,
        )
        truth = [t.label for t in T if t.label]
        if truth:
            top, k = Counter(truth).most_common(1)[0]
            row["true_majority"] = top
            row["purity"] = round(k / len(truth), 3)
        out.append(row)
    return out


def score(txs: Sequence[Transaction], labels: np.ndarray, key: str = "label") -> Dict:
    """Agreement of clusters with ground truth (evaluation only).

    Noise points are scored as one extra 'cluster' for ARI / homogeneity, and
    separately reported per class as the share that landed in noise."""
    truth = np.array([getattr(t, key) or "?" for t in txs])
    lab = np.asarray(labels)
    res = dict(n=int(len(lab)), n_clusters=int(len(set(lab)) - (1 if -1 in lab else 0)),
               noise_frac=float((lab == -1).mean()),
               ari=float(adjusted_rand_score(truth, lab)),
               homogeneity=float(homogeneity_score(truth, lab)),
               completeness=float(completeness_score(truth, lab)))
    nz = lab != -1
    if nz.any():
        # purity over clustered points: share whose cluster majority = own type
        maj = {}
        for c in set(lab[nz]):
            maj[c] = Counter(truth[lab == c]).most_common(1)[0][0]
        res["purity_clustered"] = float(np.mean([maj[c] == y for c, y in zip(lab[nz], truth[nz])]))
    else:
        maj = {}
    # per type: grouped with its own kind / flagged as noise / ABSORBED into a
    # cluster dominated by a different behaviour (the failure the brief warns about)
    per = {}
    for y in sorted(set(truth)):
        m = truth == y
        own = np.array([c != -1 and maj.get(c) == y for c in lab[m]])
        noise = lab[m] == -1
        per[y] = dict(n=int(m.sum()), own_cluster=float(own.mean()),
                      in_noise=float(noise.mean()),
                      absorbed=max(0.0, float(1.0 - own.mean() - noise.mean())),
                      clusters=int(sum(1 for c, mj in maj.items() if mj == y)))
    res["per_type"] = per
    res["macro_absorbed"] = float(np.mean([p["absorbed"] for p in per.values()]))
    res["macro_own_cluster"] = float(np.mean([p["own_cluster"] for p in per.values()]))
    return res


def rare_rows_surfaced(txs: Sequence[Transaction], labels: np.ndarray,
                       small_frac: float = 0.01) -> Dict:
    """Do writes, exceptions, diagnostics and engineering commands end up in
    noise or small clusters (the slides' outcome #2)?"""
    lab = np.asarray(labels)
    sizes = Counter(lab.tolist())
    n = len(lab)
    small = {c for c, k in sizes.items() if c != -1 and k / n < small_frac}
    cats = {
        "exceptions": lambda t: t.exception != 0,
        "writes (FC 5/6/15/16)": lambda t: t.fc in (5, 6, 15, 16) and not t.exception,
        "device id (FC 43)": lambda t: t.fc == 43,
        "UMAS engineering": lambda t: t.fc == 0x5A,
        "scattered read (FC 100)": lambda t: t.fc == 0x64,
        "routine reads (FC 1-4)": lambda t: t.fc in (1, 2, 3, 4) and not t.exception,
    }
    out = {}
    for name, f in cats.items():
        idx = [i for i, t in enumerate(txs) if f(t)]
        if not idx:
            continue
        in_noise = sum(lab[i] == -1 for i in idx)
        in_small = sum(lab[i] in small for i in idx)
        out[name] = dict(n=len(idx), in_noise=in_noise / len(idx),
                         in_noise_or_small=(in_noise + in_small) / len(idx))
    return out


def merge_by_function(txs: Sequence[Transaction], labels: np.ndarray) -> np.ndarray:
    """The slides' "merge clusters on review", done mechanically: clusters whose
    dominant operation (function code + UMAS sub-function + exception) is the
    same are merged. Noise stays noise. Over-splitting by register range,
    polling rate or device disappears; behaviourally different groups don't
    merge."""
    lab = np.asarray(labels)
    sig = {}
    for c in set(lab.tolist()):
        if c == -1:
            continue
        idx = np.flatnonzero(lab == c)
        sig[c] = Counter((txs[i].fc, txs[i].umas_subfn, bool(txs[i].exception))
                         for i in idx).most_common(1)[0][0]
    ids = {s: k for k, s in enumerate(sorted(set(sig.values()), key=str))}
    return np.array([-1 if c == -1 else ids[sig[c]] for c in lab.tolist()])


def client_summary(txs: Sequence[Transaction]) -> List[Dict]:
    """One row per client IP: who talks to the PLC, how, and how often.
    Usually the first table an analyst wants (and the clearest slide)."""
    by: Dict[str, List[Transaction]] = {}
    for t in txs:
        by.setdefault(t.client.split(":")[0], []).append(t)
    rows = []
    for ip, T in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ops = Counter(describe(t) for t in T)
        sub = Counter(t.umas_subfn for t in T if t.fc == 0x5A)
        rows.append(dict(
            client_ip=ip, servers=";".join(sorted({t.server for t in T})),
            tcp_connections=len({t.client for t in T}), transactions=len(T),
            first_ts=round(min(t.ts for t in T), 3), last_ts=round(max(t.ts for t in T), 3),
            top_operations="; ".join(f"{k} ({v})" for k, v in ops.most_common(4)),
            reservations_taken=sub.get(0x10, 0), stop_plc=sub.get(0x41, 0),
            start_plc=sub.get(0x40, 0), upload_blocks_pc_to_plc=sub.get(0x31, 0),
            writes=sum(1 for t in T if t.fc in (5, 6, 15, 16, 23) or
                       (t.fc == 0x5A and t.umas_subfn in (0x23, 0x25, 0x71))),
            umas_errors=sum(1 for t in T if t.umas_error == 1),
            modbus_exceptions=sum(1 for t in T if t.exception),
            undocumented_umas=sum(v for k, v in sub.items() if k >= 0 and k not in UMAS_NAMES),
        ))
    return rows
