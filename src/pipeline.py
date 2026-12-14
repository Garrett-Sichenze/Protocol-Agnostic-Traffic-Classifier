"""
pipeline.py
===========
The deployment path: raw capture -> per-packet message types.

    from pipeline import classify_capture
    rows = classify_capture("plant.pcap", "artifacts/classifier.joblib")

Uses exactly the reader -> sessionizer -> feature extractor -> model chain
the evaluation uses. No vendor needs to be known or supported. Optionally the
protocol-aware rules are run alongside (`with_rules=True`) so you can see,
for protocols that HAVE rules, how far the agnostic model agrees with them.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from features import build_feature_matrix
from model import MessageTypeClassifier
from packet import MESSAGE_TYPES, Packet
from pcap_reader import read_pcap
from sessionize import sessionize


def classify_packets(packets: List[Packet], model: MessageTypeClassifier,
                     with_rules: bool = False) -> List[dict]:
    if not packets:
        return []
    sessions = sessionize(packets)
    X, _, _, names, meta = build_feature_matrix(sessions)
    if len(X) == 0:
        return []
    if model.feature_names and names != model.feature_names:
        raise ValueError("feature set differs from the one the model was trained on")
    sess = np.array([m["session"] for m in meta])
    P = model.predict_proba(X)
    idx = model.predict_idx(X, sess, P=P)
    rule_labels, rule_name = None, {}
    if with_rules:
        from labelers.rules import rules_for
        rule_labels = []
        for s in sessions:
            r = rules_for(s)
            rule_labels.append(r.label_session(s) if r else [None] * len(s))
            rule_name[id(s)] = r.name if r else None
    rows = []
    for i, m in enumerate(meta):
        p = sessions[m["session"]][m["pkt"]]
        row = dict(ts=round(p.ts, 6), src=f"{p.src_ip}:{p.src_port}",
                   dst=f"{p.dst_ip}:{p.dst_port}", proto=p.proto,
                   direction="c2s" if m["direction"] == 1 else "s2c",
                   payload_len=len(p.payload), session=m["session"],
                   message_type=MESSAGE_TYPES[idx[i]],
                   confidence=round(float(P[i, idx[i]]), 4))
        if with_rules:
            row["rule_label"] = rule_labels[m["session"]][m["pkt"]]
            row["rule_set"] = rule_name[id(sessions[m["session"]])]
        rows.append(row)
    return rows


def classify_capture(path: str, model_path: str, with_rules: bool = False) -> List[dict]:
    return classify_packets(read_pcap(path), MessageTypeClassifier.load(model_path), with_rules)
