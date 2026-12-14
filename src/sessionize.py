"""
sessionize.py
=============
Group raw packets into bidirectional flows/sessions and annotate each packet
with the context the classifier may use:

  * flow_id        : canonical bidirectional 5-tuple (order-independent)
  * direction      : +1 client->server, -1 server->client
  * seq_in_session : 0-based index within its session

Client/server is inferred WITHOUT protocol knowledge, in decreasing order of
reliability:

  1. A bare TCP SYN marks the initiator (client).
  2. Port asymmetry: if one side uses an ephemeral port (>= 1024) higher
     than the other side's, the lower port is the service (server). This is
     the standard flow-meter heuristic and needs no list of ICS ports.
  3. Otherwise the first talker is the client.

Rule 2 matters for real captures, which usually start mid-connection: there
is no SYN, and the first packet captured is as likely a response as a request.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from packet import Packet


def canonical_flow_id(p: Packet) -> str:
    a = (p.src_ip, p.src_port)
    b = (p.dst_ip, p.dst_port)
    lo, hi = sorted([a, b])
    return f"{p.proto}|{lo[0]}:{lo[1]}|{hi[0]}:{hi[1]}"


def _infer_client(pkts: List[Packet]) -> Tuple[str, int]:
    for p in pkts:
        if p.proto == "tcp" and (p.tcp_flags & 0x02) and not (p.tcp_flags & 0x10):
            return (p.src_ip, p.src_port)
    first = pkts[0]
    a, b = (first.src_ip, first.src_port), (first.dst_ip, first.dst_port)
    if a[1] != b[1]:
        lo, hi = (a, b) if a[1] < b[1] else (b, a)
        if hi[1] >= 1024:
            return hi                       # higher (ephemeral) port = client
    return a


def sessionize(packets: List[Packet],
               idle_split_seconds: float = 120.0) -> List[List[Packet]]:
    """Annotate packets in place; return sessions (time-ordered packet lists).
    A flow is split into a new session after an idle gap."""
    pkts = sorted(packets, key=lambda p: p.ts)
    flows: Dict[str, List[Packet]] = {}
    for p in pkts:
        p.flow_id = canonical_flow_id(p)
        flows.setdefault(p.flow_id, []).append(p)

    sessions: List[List[Packet]] = []
    for fid, fpkts in flows.items():
        cip, cport = _infer_client(fpkts)
        cur: List[Packet] = []
        last = None
        for p in fpkts:
            p.direction = 1 if (p.src_ip == cip and p.src_port == cport) else -1
            if last is not None and p.ts - last > idle_split_seconds and cur:
                sessions.append(cur)
                cur = []
            cur.append(p)
            last = p.ts
        if cur:
            sessions.append(cur)

    for s in sessions:
        for i, p in enumerate(s):
            p.seq_in_session = i
    sessions.sort(key=lambda s: s[0].ts)
    return sessions
