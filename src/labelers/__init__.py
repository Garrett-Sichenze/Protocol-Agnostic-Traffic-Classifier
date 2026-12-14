"""
labelers
========
Protocol-aware labelling rules (ground truth for real captures).

    from labelers import label_sessions
    labels, report = label_sessions(sessions)

`labels` is a list (one per packet, in session order) of a message type or
None (no payload / protocol not covered). `report` counts sessions per rule.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

from labelers.rules import ALL_RULES, rules_for


def label_sessions(sessions) -> Tuple[List[List[Optional[str]]], Counter]:
    out, report = [], Counter()
    for s in sessions:
        r = rules_for(s)
        if r is None:
            out.append([None] * len(s))
            report["<no rule>"] += 1
            continue
        report[r.name] += 1
        out.append(r.label_session(s))
    return out, report
