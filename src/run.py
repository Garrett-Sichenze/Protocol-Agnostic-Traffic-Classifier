#!/usr/bin/env python3
"""
run.py -- command-line entry point.

  evaluate   run every experiment (evaluate.py) and render the figures
  train      fit the deployable model on all simulated vendors (+augmentation)
  predict    classify every packet of a .pcap/.pcapng (optionally alongside
             the protocol-aware rules, for protocols that have them)
  label      ground-truth a capture with the protocol-aware rules only
  dataset    export a simulated multi-vendor capture (.pcap + labels .csv)
  cluster    Modbus/TCP + HDBSCAN pipeline (the clustering brief): parse MBAP
             on any port, one row per transaction, normalise, reduce, HDBSCAN,
             review table with noise first
  demo       end-to-end check on a capture the model has never seen:
             simulate -> write .pcap -> read it back -> classify, and score
             the model against the RULE labels (no simulator labels used)

Examples
  python run.py evaluate
  python run.py train
  python run.py predict --pcap plant.pcap --csv out.csv --rules
  python run.py label   --pcap plant.pcap --csv truth.csv
  python run.py dataset --out ../data/multivendor.pcap
  python run.py cluster --pcap plant.pcap --out ../cluster_out [--sweep]
  python run.py review            (reprint the last cluster run's review list)
  python run.py umas-training-csv (UMAS training data + coverage -> data/)
  python run.py demo
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "artifacts")
DATA = os.path.join(HERE, "..", "data")
MODEL_PATH = os.path.join(ART, "classifier.joblib")



def _short_contents(contents: str, limit: int = 3) -> str:
    """'UMAS / take reservation -> UMAS ERROR (33%)' -> 'take reservation, refused 33%'.
    Keeps whole names (no mid-word cut) so the review list stays readable."""
    parts = []
    for item in contents.split("; ")[:limit]:
        name, _, pct = item.rpartition(" (")
        name = name.replace("UMAS / ", "").replace(" -> UMAS ERROR", ", refused")
        parts.append(f"{name} {pct.rstrip(')')}")
    return " | ".join(parts)


def print_review(summary, clients, n_rows: int = 12) -> None:
    """Print the review list (noise first) and the client table as aligned columns."""
    rows = summary[:n_rows]
    show_addr = any(r.get("address_range") for r in rows)
    print("\nreview order (noise first, then smallest clusters):")
    print(f"  {'cluster':>7}  {'rows':>5}  {'suggested type':<15} contents" + ("  [addresses]" if show_addr else ""))
    for r in rows:
        line = f"  {r['cluster']:>7}  {r['size']:>5}  {r['suggested_type']:<15} {_short_contents(r['contents'])}"
        if show_addr and r.get("address_range"):
            line += f"  [{r['address_range']}]"
        print(line)
    print("\nclients (who talks to the PLC):")
    print(f"  {'client':<16}{'conns':>7}{'transactions':>14}{'reservations':>14}{'stop/start':>12}"
          f"{'refused':>9}{'undocumented':>14}")
    for c in clients[:8]:
        print(f"  {c['client_ip']:<16}{c['tcp_connections']:>7}{c['transactions']:>14}{c['reservations_taken']:>14}"
              f"{str(c['stop_plc']) + '/' + str(c['start_plc']):>12}{c['umas_errors']:>9}{c['undocumented_umas']:>14}")

def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cmd_evaluate(a):
    import evaluate
    import plots
    import sys
    sys.argv = ["evaluate.py"] + (["--fresh"] if a.fresh else [])
    evaluate.main()
    print("figures:", ", ".join(plots.render_all()))


def cmd_train(a):
    import numpy as np
    import dataset as DS
    from model import MessageTypeClassifier
    Xs, ys, vs, ss, XA, yA, vA = [], [], [], [], [], [], []
    offset = 0
    for seed in a.seeds:
        D = DS.simulated(seed=seed, n=a.scenarios, augment=True)
        Xs.append(D["X"]); ys.append(D["y"]); vs.append(D["vendor"])
        ss.append(D["sess"] + offset); offset += int(D["sess"].max()) + 1
        XA.append(D["aug"]["X"]); yA.append(D["aug"]["y"]); vA.append(D["aug"]["vendor"])
        names = D["names"]
    m = MessageTypeClassifier(alpha=0.3).fit(
        np.vstack(Xs), np.concatenate(ys), np.concatenate(vs), np.concatenate(ss), names,
        X_extra=np.vstack(XA), y_extra=np.concatenate(yA), v_extra=np.concatenate(vA))
    os.makedirs(ART, exist_ok=True)
    m.save(MODEL_PATH, extra=dict(train_seeds=list(a.seeds), scenarios_per_vendor=a.scenarios))
    print(f"trained on {sum(len(x) for x in Xs)} messages (+{sum(len(x) for x in XA)} augmented)")
    print("model ->", os.path.normpath(MODEL_PATH))


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("no trained model yet -> training (one-off)...")
        cmd_train(argparse.Namespace(seeds=[11, 12, 13], scenarios=24))


def cmd_predict(a):
    from pipeline import classify_capture
    _ensure_model()
    rows = classify_capture(a.pcap, MODEL_PATH, with_rules=a.rules)
    if not rows:
        print("no payload-bearing TCP/UDP packets found")
        return
    c = Counter(r["message_type"] for r in rows)
    print(f"classified {len(rows)} messages in {len(set(r['session'] for r in rows))} sessions")
    for k, n in c.most_common():
        print(f"  {k:<16}{n:8d}  ({100 * n / len(rows):5.1f}%)")
    print(f"mean confidence {sum(r['confidence'] for r in rows) / len(rows):.3f}")
    if a.rules:
        lab = [r for r in rows if r["rule_label"]]
        if lab:
            agree = sum(r["rule_label"] == r["message_type"] for r in lab) / len(lab)
            print(f"rule coverage {len(lab)}/{len(rows)}; model agrees with rules on {agree:.1%}")
    if a.csv:
        _write_csv(a.csv, rows)
        print("->", a.csv)


def cmd_label(a):
    from labelers import label_sessions
    from pcap_reader import read_pcap
    from sessionize import sessionize
    ss = sessionize(read_pcap(a.pcap))
    labs, rep = label_sessions(ss)
    rows = []
    for si, (s, l) in enumerate(zip(ss, labs)):
        for p, lab in zip(s, l):
            if p.payload:
                rows.append(dict(ts=round(p.ts, 6), src=f"{p.src_ip}:{p.src_port}",
                                 dst=f"{p.dst_ip}:{p.dst_port}", proto=p.proto,
                                 payload_len=len(p.payload), session=si, rule_label=lab))
    print("sessions per rule set:", dict(rep))
    print("labels:", dict(Counter(r["rule_label"] for r in rows)))
    if a.csv:
        _write_csv(a.csv, rows)
        print("->", a.csv)


def _umas_rows(pk, extra=None):
    """Packet rows with the UMAS sub-function of each Modbus/TCP packet
    (replies take their request's), so coverage can be checked in the CSV."""
    from sessionize import sessionize
    from umas_eval import umas_subfn_per_packet
    from labelers.rules import ModbusRules
    from modbus_cluster.cluster import UMAS_NAMES
    sub_of = {}
    for s in sessionize(list(pk)):
        for p, sub in zip(s, umas_subfn_per_packet(s)):
            if sub is not None:
                sub_of[id(p)] = sub
    rows = []
    for i, p in enumerate(pk):
        sub = sub_of.get(id(p))
        r = dict(extra or {})
        r.update(idx=i, ts=round(p.ts, 6), src=f"{p.src_ip}:{p.src_port}",
                 dst=f"{p.dst_ip}:{p.dst_port}", proto=p.proto, payload_len=len(p.payload),
                 vendor=p.vendor, scenario=p.scenario,
                 umas_subfn="" if sub is None else f"0x{sub:02X}",
                 umas_name="" if sub is None else UMAS_NAMES.get(
                     sub, {0x28: "0x28 memory read (no public name)",
                           0x29: "0x29 memory write (no public name)"}.get(
                         sub, f"0x{sub:02X} (no public name)")),
                 label=p.label or "")
        rows.append(r)
    return rows


def cmd_umas_training_csv(a):
    """Write the UMAS part of the training data (run.py train's seeds and
    scenario count) to a CSV, plus a per-sub-function coverage summary."""
    from simnet.scenarios import generate_dataset
    from labelers.rules import ModbusRules
    os.makedirs(DATA, exist_ok=True)
    rows = []
    for seed in a.seeds:
        pk = generate_dataset(vendors=["schneider_umas"], scenarios_per_vendor=a.scenarios, seed=seed)
        rows += [r for r in _umas_rows(pk, dict(seed=seed)) if r["umas_subfn"]]
    out = a.out or os.path.join(DATA, "umas_training_labels.csv")
    _write_csv(out, rows)
    cov = Counter((r["umas_subfn"], r["umas_name"], r["label"]) for r in rows)
    needed = {f"0x{k:02X}" for k in set(ModbusRules.UMAS) | set(ModbusRules.UMAS_OBSERVED)}
    have = {r["umas_subfn"] for r in rows}
    summ = [dict(umas_subfn=k[0], umas_name=k[1], label=k[2], packets=v) for k, v in sorted(cov.items())]
    _write_csv(os.path.splitext(out)[0] + "_coverage.csv", summ)
    print(f"{len(rows)} UMAS packets from seeds {list(a.seeds)} -> {out}")
    print(f"sub-functions covered: {len(have & needed)}/{len(needed)}"
          + ("" if needed <= have else "   MISSING: " + ", ".join(sorted(needed - have))))


def cmd_dataset(a):
    import pcap_writer
    from simnet.scenarios import generate_dataset
    os.makedirs(DATA, exist_ok=True)
    pk = generate_dataset(scenarios_per_vendor=a.scenarios, seed=a.seed)
    out = a.out or os.path.join(DATA, "multivendor.pcap")
    pcap_writer.write_pcap(out, pk)
    _write_csv(os.path.splitext(out)[0] + "_labels.csv", _umas_rows(pk))
    print(f"{len(pk)} packets -> {out}")
    print("by vendor:", dict(Counter(p.vendor for p in pk)))


def cmd_cluster(a):
    from modbus_cluster import cluster_transactions, auto_min_cluster_size
    from modbus_cluster.cluster import client_summary, describe, suggest_type
    from modbus_cluster.transactions import extract_transactions
    from pcap_reader import read_pcap
    from sessionize import sessionize
    sessions = sessionize(read_pcap(a.pcap))
    txs, n_mb = extract_transactions(sessions)
    print(f"{len(sessions)} conversations, {n_mb} speak Modbus/TCP (any port), "
          f"{len(txs)} transactions")
    if not txs:
        return
    sizes = ([5, 15, 50, 150, auto_min_cluster_size(len(txs))] if a.sweep
             else [a.min_cluster_size or auto_min_cluster_size(len(txs))])
    for mcs in sorted(set(sizes)):
        r = cluster_transactions(txs, min_cluster_size=mcs, reducer=a.reducer, strategy=a.strategy)
        lab = r["labels"]
        n_cl = len(set(lab.tolist())) - (1 if -1 in lab else 0)
        print(f"min_cluster_size={mcs:<4} reducer={r['reducer']:<16} clusters={n_cl:<4} "
              f"noise={(lab == -1).mean():.1%}  merged-on-review={len(set(r['merged'].tolist())) - (1 if -1 in r['merged'] else 0)}"
              f"  guard moved {r.get('guard_moved', 0)} rare rows to noise")
    chosen = a.min_cluster_size or auto_min_cluster_size(len(txs))
    if a.sweep or chosen != mcs:
        r = cluster_transactions(txs, min_cluster_size=chosen, reducer=a.reducer, strategy=a.strategy)
    print(f"files below use min_cluster_size={chosen}")
    out = a.out or os.path.join(DATA, "cluster_out")
    os.makedirs(out, exist_ok=True)
    rows = []
    for t, c, m in zip(txs, r["labels"], r["merged"]):
        rows.append(dict(ts=round(t.ts, 6), client=t.client, server=t.server, unit=t.unit,
                         fc=t.fc, umas_subfn=t.umas_subfn if t.umas_subfn >= 0 else "",
                         operation=describe(t), address="" if t.addr != t.addr else int(t.addr),
                         count="" if t.count != t.count else int(t.count),
                         n_scattered=t.n_scattered, exception=t.exception,
                         umas_error="" if t.umas_error < 0 else t.umas_error,
                         resp_time_ms="" if t.resp_time_ms != t.resp_time_ms else round(t.resp_time_ms, 3),
                         period_ms="" if t.period_ms != t.period_ms else round(t.period_ms, 1),
                         has_request=t.has_request, has_response=t.has_response,
                         cluster=int(c), merged_cluster=int(m), suggested_type=suggest_type(t),
                         true_label=t.label or ""))
    _write_csv(os.path.join(out, "transactions.csv"), rows)
    _write_csv(os.path.join(out, "clusters.csv"), r["summary"])
    _write_csv(os.path.join(out, "clusters_merged.csv"), r["merged_summary"])
    clients = client_summary(txs)
    _write_csv(os.path.join(out, "clients.csv"), clients)
    # noise, rarest operation first: noise also holds routine reads (first
    # request of each loop, short sessions), so surface the unusual rows on top
    freq = Counter(x["operation"] for x in rows)
    noise = sorted((x for x in rows if x["cluster"] == -1),
                   key=lambda x: (freq[x["operation"]], x["ts"]))
    for x in noise:
        x["operation_frequency"] = freq[x["operation"]]
    _write_csv(os.path.join(out, "noise.csv"), noise)
    print_review(r["summary"], clients)
    print("->", os.path.normpath(out),
          "(transactions.csv, clusters.csv, clusters_merged.csv, noise.csv, clients.csv)")


def cmd_review(a):
    """Reprint the review list and client table from the last cluster run's CSVs
    (instant, no re-clustering)."""
    import csv
    out = a.out or os.path.join(DATA, "cluster_out")
    with open(os.path.join(out, "clusters.csv"), newline="") as f:
        summary = list(csv.DictReader(f))
    with open(os.path.join(out, "clients.csv"), newline="") as f:
        clients = list(csv.DictReader(f))
    for r in summary:
        r["cluster"], r["size"] = int(r["cluster"]), int(r["size"])
    noise = sum(r["size"] for r in summary if r["cluster"] == -1)
    total = sum(r["size"] for r in summary)
    print(f"{total} transactions   clusters={len(summary) - (noise > 0)}   noise={100 * noise / total:.1f}%")
    print_review(summary, clients)
    print("->", os.path.normpath(out))


def cmd_demo(a):
    """Unseen capture, full file path, scored against the RULES only."""
    import pcap_writer
    from pipeline import classify_capture
    from simnet.scenarios import generate_dataset
    from sklearn.metrics import f1_score
    _ensure_model()
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "unseen_capture.pcap")
    pk = generate_dataset(scenarios_per_vendor=a.scenarios, seed=a.seed)
    pcap_writer.write_pcap(path, pk)
    rows = classify_capture(path, MODEL_PATH, with_rules=True)
    lab = [r for r in rows if r["rule_label"]]
    yt = [r["rule_label"] for r in lab]
    yp = [r["message_type"] for r in lab]
    present = sorted(set(yt))
    res = dict(capture=os.path.basename(path), packets=len(pk), messages=len(rows),
               rule_labelled=len(lab),
               agreement=sum(t == p for t, p in zip(yt, yp)) / len(lab),
               macro_f1_vs_rules=float(f1_score(yt, yp, labels=present, average="macro")),
               note="model trained on all six simulated vendors (seeds 11-13); this tests the "
                    "pcap file path and generalisation to unseen sessions, NOT unseen vendors")
    by_rule = {}
    for r in lab:
        d = by_rule.setdefault(r["rule_set"], [0, 0])
        d[0] += r["rule_label"] == r["message_type"]
        d[1] += 1
    res["agreement_by_rule_set"] = {k: v[0] / v[1] for k, v in by_rule.items()}
    with open(os.path.join(ART, "pcap_demo.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description="Protocol-agnostic ICS message-type classifier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("--fresh", action="store_true"); p.set_defaults(f=cmd_evaluate)
    p = sub.add_parser("train"); p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    p.add_argument("--scenarios", type=int, default=24); p.set_defaults(f=cmd_train)
    p = sub.add_parser("predict"); p.add_argument("--pcap", required=True); p.add_argument("--csv")
    p.add_argument("--rules", action="store_true"); p.set_defaults(f=cmd_predict)
    p = sub.add_parser("label"); p.add_argument("--pcap", required=True); p.add_argument("--csv")
    p.set_defaults(f=cmd_label)
    p = sub.add_parser("dataset"); p.add_argument("--out"); p.add_argument("--seed", type=int, default=99)
    p.add_argument("--scenarios", type=int, default=8); p.set_defaults(f=cmd_dataset)
    p = sub.add_parser("umas-training-csv"); p.add_argument("--out")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    p.add_argument("--scenarios", type=int, default=24); p.set_defaults(f=cmd_umas_training_csv)
    p = sub.add_parser("cluster"); p.add_argument("--pcap", required=True); p.add_argument("--out")
    p.add_argument("--min-cluster-size", type=int, default=None)
    p.add_argument("--reducer", default="auto", choices=["auto", "pca", "umap", "none", "all"])
    p.add_argument("--strategy", default="guarded", choices=["guarded", "joint", "stratified"])
    p.add_argument("--sweep", action="store_true"); p.set_defaults(f=cmd_cluster)
    p = sub.add_parser("review"); p.add_argument("--out"); p.set_defaults(f=cmd_review)
    p = sub.add_parser("demo"); p.add_argument("--seed", type=int, default=99)
    p.add_argument("--scenarios", type=int, default=8); p.set_defaults(f=cmd_demo)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
