"""
umas_eval.py
============
How well does the protocol-agnostic model label UMAS traffic, one UMAS
sub-function at a time?

    python umas_eval.py --pcap capture.pcapng [--model artifacts/classifier.joblib]

The reference labels come from the protocol-aware rules (labelers/rules.py,
ModbusRules), which decode the UMAS sub-function. Each Modbus/TCP packet is
tagged with the sub-function of its message (replies inherit it from their
request through the transaction id), so the score is reported per
sub-function, not just overall. A sub-function the model never saw in
training shows up here as a row with low agreement.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Heavy imports (numpy, joblib, the model) live inside evaluate(), so
# umas_subfn_per_packet can be used without them (run.py umas-training-csv).

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "artifacts", "classifier.joblib")


def umas_subfn_per_packet(session) -> List[Optional[int]]:
    """UMAS sub-function for each packet of a Modbus/TCP session (None for
    non-UMAS / no payload). Replies take their request's sub-function."""
    out: List[Optional[int]] = []
    pending: Dict[bytes, int] = {}
    for p in session:
        d = p.payload or b""
        sub = None
        if len(d) >= 8 and d[2:4] == b"\x00\x00" and d[7] & 0x7F == 0x5A:
            tid = d[0:2]
            if p.direction == 1 and len(d) >= 10:
                sub = d[9]
                pending[tid] = sub
            elif p.direction != 1:
                sub = pending.pop(tid, None)
        out.append(sub)
    return out


def evaluate(pcap: str, model_path: str = MODEL) -> Dict:
    import numpy as np
    from features import build_feature_matrix
    from labelers.rules import rules_for
    from model import MessageTypeClassifier
    from packet import MESSAGE_TYPES
    from pcap_reader import read_pcap
    from sessionize import sessionize
    model = MessageTypeClassifier.load(model_path)
    sessions = sessionize(read_pcap(pcap))
    X, _, _, names, meta = build_feature_matrix(sessions)
    sess = np.array([m["session"] for m in meta])
    idx = model.predict_idx(X, sess, P=model.predict_proba(X))
    rule_lab = {}
    subs = {}
    for si, s in enumerate(sessions):
        r = rules_for(s)
        if r is None or r.name != "modbus_umas":
            continue
        rule_lab[si] = r.label_session(s)
        subs[si] = umas_subfn_per_packet(s)
    by = defaultdict(lambda: [0, 0, defaultdict(int), None])
    for i, m in enumerate(meta):
        si, pi = m["session"], m["pkt"]
        if si not in subs or subs[si][pi] is None:
            continue
        sub, ref = subs[si][pi], rule_lab[si][pi]
        if not ref:
            continue
        pred = MESSAGE_TYPES[idx[i]]
        e = by[sub]
        e[0] += pred == ref
        e[1] += 1
        e[2][pred] += 1
        e[3] = ref
    rows = {f"0x{k:02X}": dict(packets=v[1], rule_label=v[3], agreement=round(v[0] / v[1], 4),
                               predicted=dict(sorted(v[2].items(), key=lambda kv: -kv[1])))
            for k, v in sorted(by.items())}
    n = sum(v[1] for v in by.values())
    ok = sum(v[0] for v in by.values())
    macro = float(np.mean([v[0] / v[1] for v in by.values()])) if by else 0.0
    return dict(capture=os.path.basename(pcap), model=os.path.basename(model_path),
                umas_packets=n, packet_agreement=round(ok / max(n, 1), 4),
                mean_agreement_per_subfunction=round(macro, 4),
                subfunctions=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = evaluate(a.pcap, a.model)
    print(f"{res['umas_packets']} UMAS packets   agreement {res['packet_agreement']:.1%}   "
          f"mean per sub-function {res['mean_agreement_per_subfunction']:.1%}")
    print(f"  {'sub':<5}{'packets':>8}  {'rules say':<15}{'agree':>7}   model predicted")
    for k, v in res["subfunctions"].items():
        pred = ", ".join(f"{a} {b}" for a, b in list(v["predicted"].items())[:3])
        print(f"  {k:<5}{v['packets']:>8}  {v['rule_label']:<15}{v['agreement']:>7.1%}   {pred}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
