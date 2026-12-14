"""
modbus_cluster/evaluate.py
==========================
Tests the brief's claims on labelled (simulated) Modbus/TCP + UMAS traffic.
Results go to artifacts/cluster_metrics.json and artifacts/cluster_*.png.

  C1  default pipeline, min_cluster_size sweep, 3 datasets: raw clusters and
      the merged-on-review view
  C2  what the in-between step buys. Same HDBSCAN, different inputs:
        raw fields, unscaled                (no normalisation at all)
        default normalisation               (the program)
        default without register address
        default + raw 16-bit register values (slides: "split one float...")
        default + unit id / IP octets        (slides: shortcut test)
        protocol-agnostic packet features    (no Modbus parsing)
  C3  Modbus found on a non-standard port

Ground truth = message type from the simulator (cross-checked against the
Modbus rule table). Clustering never sees it.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import replace

import numpy as np
from sklearn.metrics import completeness_score, homogeneity_score

from modbus_cluster import cluster_transactions
from modbus_cluster.cluster import merge_by_function, rare_rows_surfaced, run_hdbscan, score
from modbus_cluster.normalize import reduce
from modbus_cluster.transactions import extract_transactions
from sessionize import sessionize
from simnet.scenarios import generate_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "..", "artifacts")
SEEDS = (11, 12, 13)
N_SCEN = 40
SWEEP = (5, 15, 50, 150)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def data(seed, n=N_SCEN):
    pk = generate_dataset(vendors=["schneider_umas"], scenarios_per_vendor=n, seed=seed)
    ss = sessionize(pk)
    txs, nm = extract_transactions(ss)
    return pk, ss, txs, nm


def brief(sc):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sc.items() if k != "per_type"}


def raw_unscaled_matrix(txs):
    def z(x):
        return 0.0 if x != x else float(x)
    return np.array([[t.fc, t.umas_subfn, t.exception, z(t.addr), z(t.count), t.req_len,
                      t.resp_len, z(t.resp_time_ms), z(t.period_ms)] for t in txs], dtype=float)


def main():
    os.makedirs(ART, exist_ok=True)
    M = {"config": dict(seeds=SEEDS, scenarios=N_SCEN, sweep=SWEEP, vendor="schneider_umas")}
    # ---------------- C1 ----------------
    M["C1"] = {}
    for seed in SEEDS:
        pk, ss, txs, nm = data(seed)
        log(f"C1 seed {seed}: {nm} Modbus sessions, {len(txs)} transactions")
        entry = dict(n_transactions=len(txs), n_sessions=nm,
                     type_counts=dict(Counter(t.label for t in txs)),
                     fc_counts={str(k): v for k, v in Counter(t.fc for t in txs).items()})
        for mcs in SWEEP:
            r = cluster_transactions(txs, min_cluster_size=mcs)
            entry[f"mcs_{mcs}"] = dict(
                reducer=r["reducer"], raw=brief(score(txs, r["labels"])),
                merged=brief(score(txs, r["merged"])),
                per_type=score(txs, r["labels"])["per_type"],
                rare=rare_rows_surfaced(txs, r["labels"]))
            log(f"  mcs={mcs}: {entry[f'mcs_{mcs}']['raw']['n_clusters']} clusters, "
                f"noise {entry[f'mcs_{mcs}']['raw']['noise_frac']:.2f}, "
                f"absorbed {entry[f'mcs_{mcs}']['raw']['macro_absorbed']:.3f}, "
                f"merged ARI {entry[f'mcs_{mcs}']['merged']['ari']:.3f}")
            if seed == SEEDS[0] and mcs == 15:
                M["example_summary"] = r["summary"][:25]
                M["example_merged_summary"] = r["merged_summary"]
        M["C1"][f"seed_{seed}"] = entry
    # ---------------- C2 ----------------
    log("C2 variants")
    pk, ss, txs, nm = data(SEEDS[0])
    sess = np.array([t.session for t in txs])
    V = {}

    def record(name, labels, txs_=txs, sess_=sess):
        sc = score(txs_, labels)
        mg = merge_by_function(txs_, labels) if txs_ is txs else labels
        V[name] = dict(raw=brief(sc), merged=brief(score(txs_, mg)), per_type=sc["per_type"],
                       homogeneity_wrt_session=float(homogeneity_score(sess_, labels)),
                       completeness_wrt_type=float(completeness_score(
                           [t.label or "?" for t in txs_], labels)))
        log(f"  {name}: clusters {sc['n_clusters']}, noise {sc['noise_frac']:.2f}, "
            f"absorbed {sc['macro_absorbed']:.3f}, own {sc['macro_own_cluster']:.3f}, "
            f"by-session {V[name]['homogeneity_wrt_session']:.2f} | "
            + ", ".join(f"{k[:6]}:{v['absorbed']:.2f}" for k, v in sc["per_type"].items()))

    Xr = raw_unscaled_matrix(txs)
    record("no normalisation (raw fields)", run_hdbscan(reduce(Xr, "pca", 8)[0], 15))
    record("normalised, codes reduced with the rest", cluster_transactions(txs, 15, reducer="all")["labels"])
    record("program: normalised, codes kept", cluster_transactions(txs, 15)["labels"])
    record("normalised, no address", cluster_transactions(txs, 15, use_address=False)["labels"])
    record("+ raw 16-bit register values", cluster_transactions(txs, 15, raw_registers=True)["labels"])
    record("+ unit id and IP octets", cluster_transactions(txs, 15, include_ids=True)["labels"])
    # protocol-agnostic packet features: client-side messages of Modbus sessions
    from features import build_feature_matrix
    mod_sessions = sorted({t.session for t in txs})
    sub = [ss[i] for i in mod_sessions]
    X, y, v, names, meta = build_feature_matrix(sub)
    keep = np.array([m["direction"] == 1 and lab is not None for m, lab in zip(meta, y)])
    Xa = X[keep]
    from sklearn.preprocessing import RobustScaler
    Za = reduce(np.clip(RobustScaler().fit_transform(Xa), -8, 8), "pca", 8)[0]
    la = run_hdbscan(Za, 15)

    class _T:
        def __init__(self, lab):
            self.label = lab
    ta = [_T(l) for l, k in zip(y, keep) if k]
    record("protocol-agnostic features (no parsing)", la, ta,
           np.array([m["session"] for m, k in zip(meta, keep) if k]))
    M["C2"] = V
    # ---------------- C4 ----------------
    log("C4 reduction strategy robustness (3 datasets x 4 sizes x 2 seeds)")
    from sklearn.metrics import homogeneity_score as hs
    C4 = {}
    sets = {s: data(s) for s in SEEDS}
    for red, nice in (("all", "reduce everything (codes too)"),
                      ("auto", "program: reduce continuous, keep codes"),
                      ("none", "no reduction")):
        rows = []
        for seed in SEEDS:
            txs_ = sets[seed][2]
            sess_ = [t.session for t in txs_]
            for mcs in SWEEP:
                for rs in (0, 1):
                    l = cluster_transactions(txs_, mcs, reducer=red, seed=rs)["labels"]
                    s = score(txs_, l)
                    rr = rare_rows_surfaced(txs_, l)
                    rows.append(dict(seed=seed, mcs=mcs, rs=rs, absorbed=s["macro_absorbed"],
                                     own=s["macro_own_cluster"], k=s["n_clusters"],
                                     noise=s["noise_frac"], by_session=float(hs(sess_, l)),
                                     auth_absorbed=s["per_type"].get("authentication", {}).get("absorbed", 0.0),
                                     exceptions_surfaced=rr.get("exceptions", {}).get("in_noise_or_small"),
                                     writes_surfaced=rr.get("writes (FC 5/6/15/16)", {}).get("in_noise_or_small")))
        agg = {}
        for mcs in SWEEP:
            a = [r for r in rows if r["mcs"] == mcs]
            agg[str(mcs)] = {k: float(np.mean([r[k] for r in a if r[k] is not None]))
                             for k in ("k", "noise", "absorbed", "own", "by_session",
                                       "auth_absorbed", "exceptions_surfaced", "writes_surfaced")}
        C4[nice] = dict(absorbed_mean=float(np.mean([r["absorbed"] for r in rows])),
                        absorbed_max=float(np.max([r["absorbed"] for r in rows])),
                        auth_absorbed_mean=float(np.mean([r["auth_absorbed"] for r in rows])),
                        auth_absorbed_max=float(np.max([r["auth_absorbed"] for r in rows])),
                        by_mcs=agg)
        log(f"  {nice}: absorbed {C4[nice]['absorbed_mean']:.3f} (max {C4[nice]['absorbed_max']:.3f})")
    M["C4_reduction"] = C4
    # ---------------- C5 ----------------
    log("C5 clustering strategy: joint vs guarded vs operation-first")
    C5 = {}
    for strat in ("joint", "guarded", "stratified"):
        rows = []
        for seed in SEEDS:
            txs_ = sets[seed][2]
            for mcs in SWEEP:
                l = cluster_transactions(txs_, mcs, reducer="pca", strategy=strat)["labels"]
                s = score(txs_, l)
                rr = rare_rows_surfaced(txs_, l)
                rows.append(dict(mcs=mcs, absorbed=s["macro_absorbed"], noise=s["noise_frac"],
                                 own=s["macro_own_cluster"],
                                 exceptions_surfaced=rr.get("exceptions", {}).get("in_noise_or_small"),
                                 writes_surfaced=rr.get("writes (FC 5/6/15/16)", {}).get("in_noise_or_small")))
        C5[strat] = dict(
            absorbed_mean=float(np.mean([r["absorbed"] for r in rows])),
            absorbed_max=float(np.max([r["absorbed"] for r in rows])),
            by_mcs={str(m): {k: float(np.mean([r[k] for r in rows if r["mcs"] == m and r[k] is not None]))
                             for k in ("absorbed", "noise", "own", "exceptions_surfaced", "writes_surfaced")}
                    for m in SWEEP})
        log(f"  {strat}: absorbed {C5[strat]['absorbed_mean']:.3f} (max {C5[strat]['absorbed_max']:.3f})")
    M["C5_strategy"] = C5
    # ---------------- C3 ----------------
    moved = [replace(p, dst_port=1502 if p.dst_port == 502 else p.dst_port,
                     src_port=1502 if p.src_port == 502 else p.src_port) for p in pk]
    txs2, nm2 = extract_transactions(sessionize(moved))
    M["C3_any_port"] = dict(port_502=dict(sessions=nm, transactions=len(txs)),
                            port_1502=dict(sessions=nm2, transactions=len(txs2)))
    log("C3", M["C3_any_port"])
    with open(os.path.join(ART, "cluster_metrics.json"), "w") as fh:
        json.dump(M, fh, indent=1, default=float)
    plot(M)
    log("done")


def plot(M):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import BLUE, GRAY, INK, ORANGE  # shared validated palette + style
    V = M["C2"]
    names = list(V)
    pur = [V[n]["raw"]["macro_own_cluster"] for n in names]
    hom_s = [V[n]["homogeneity_wrt_session"] for n in names]
    ari_m = [V[n]["raw"]["macro_absorbed"] for n in names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    h = 0.26
    ax.barh(y - h, pur, h, color=BLUE, label="grouped with own behaviour (higher = better)")
    ax.barh(y, ari_m, h, color=ORANGE, label="absorbed into another behaviour (lower = better)")
    ax.barh(y + h, hom_s, h, color=GRAY, label="clusters track sessions/devices (lower = better)")
    for yi, a, b, c in zip(y, pur, ari_m, hom_s):
        ax.text(a + 0.01, yi - h, f"{a:.2f}", va="center", fontsize=8, color=INK)
        ax.text(b + 0.01, yi, f"{b:.2f}", va="center", fontsize=8, color=INK)
        ax.text(c + 0.01, yi + h, f"{c:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_title("Same HDBSCAN, different inputs (Modbus/UMAS, one dataset, min_cluster_size=15)",
                 loc="left", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART, "cluster_comparison.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
