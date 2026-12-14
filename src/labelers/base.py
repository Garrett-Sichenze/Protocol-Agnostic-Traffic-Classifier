"""
labelers/base.py
================
Shared machinery for the protocol-aware labelling rules.

What the rules are for
----------------------
The classifier is protocol-agnostic. To TRAIN or EVALUATE it on real
captures you still need ground truth, and for known protocols that ground
truth can be derived mechanically from the protocol itself (function codes,
service codes, object groups). The per-vendor rule sets in `rules.py` do
exactly that. They are the "application to different vendors": one
compact table per protocol mapping protocol operations -> the five message
types.

The rules are NEVER used as classifier input. They produce labels; the model
learns to reproduce those labels from observable behaviour alone, and is then
applied to vendors that have no rule set at all.

Pipeline per flow
-----------------
  1. per-direction TCP stream reassembly (seq-ordered, retransmissions
     de-duplicated, gaps cause a resync)
  2. protocol framing -> PDUs (each PDU knows which segments carry it)
  3. PDUs from both directions merged in time order and fed to a stateful
     protocol classifier, which can pair responses with requests
  4. each payload-bearing packet gets the label of the PDU that starts in it
     or covers its first byte
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from packet import Packet


@dataclass
class PDU:
    direction: int
    data: bytes
    ts: float
    seg_idx: List[int] = field(default_factory=list)   # indices into session
    label: Optional[str] = None
    parsable: bool = True      # False: bytes skipped while resynchronising


FrameFn = Callable[[bytes, int], Optional[int]]   # (buf, off) -> pdu length


def _reassemble(session: List[Packet], direction: int, frame_len: FrameFn,
                datagram: bool) -> List[PDU]:
    """Frame one direction of a session into PDUs."""
    idx = [i for i, p in enumerate(session)
           if p.direction == direction and p.payload]
    pdus: List[PDU] = []
    if datagram:
        for i in idx:
            p = session[i]
            pdus.append(PDU(direction, p.payload, p.ts, [i]))
        return pdus

    buf = bytearray()
    owners: List[int] = []      # owners[k] = session index owning byte k
    rels: List[int] = []        # rels[k] = relative stream offset of byte k
    spans: List = []            # (rel_start, rel_end, pdu) for retransmits
    base = None
    covered = 0                 # bytes of stream seen (relative seq)

    def junk(a: int, b: int):
        """Bytes [a,b) of buf could not be framed: keep them, unlabelled."""
        pdus.append(PDU(direction, bytes(buf[a:b]), session[owners[a]].ts,
                        sorted(set(owners[a:b])), parsable=False))
        spans.append((rels[a], rels[b - 1] + 1, pdus[-1]))

    def drain(final: bool = False):
        off = 0
        while off < len(buf):
            n = frame_len(bytes(buf[off:off + 32]), 0)
            if n is None or n <= 0:
                have = len(buf) - off
                if have >= 32 or final:
                    # not at a frame boundary (capture loss mid-PDU):
                    # scan forward for the next plausible frame header
                    k = off + 1
                    while k < len(buf) - 3:
                        m = frame_len(bytes(buf[k:k + 32]), 0)
                        if m and m > 0 and (k + m == len(buf) or (
                                k + m < len(buf) and
                                frame_len(bytes(buf[k + m:k + m + 32]), 0))):
                            break
                        k += 1
                    else:
                        k = len(buf) if final else off
                    if k > off:
                        junk(off, k)
                        off = k
                        continue
                break
            if off + n > len(buf):
                break
            segs = []
            for k in range(off, off + n):
                if not segs or segs[-1] != owners[k]:
                    segs.append(owners[k])
            pdus.append(PDU(direction, bytes(buf[off:off + n]),
                            session[owners[off]].ts, segs))
            spans.append((rels[off], rels[off + n - 1] + 1, pdus[-1]))
            off += n
        del buf[:off]
        del owners[:off]
        del rels[:off]

    dup_of: Dict[int, int] = {}
    for i in idx:
        p = session[i]
        seq = p.tcp_seq
        if seq is None:
            buf.extend(p.payload)
            owners.extend([i] * len(p.payload))
            rels.extend(range(covered, covered + len(p.payload)))
            covered += len(p.payload)
            drain()
            continue
        if base is None:
            base = seq
        rel = (seq - base) & 0xFFFFFFFF
        end = rel + len(p.payload)
        if end <= covered:          # pure retransmission
            dup_of[i] = rel
            continue
        if rel > covered:           # capture gap -> resync at this segment
            if buf:
                junk(0, len(buf))
            buf.clear()
            owners.clear()
            rels.clear()
            covered = rel
        trim = covered - rel        # partial overlap
        data = p.payload[trim:]
        buf.extend(data)
        owners.extend([i] * len(data))
        rels.extend(range(covered, end))
        covered = end
        drain()
    drain(final=True)

    # retransmitted segments inherit the label of the PDU covering the same
    # stream bytes they duplicate
    for i, rel in dup_of.items():
        for a, b, pdu in spans:
            if a <= rel < b:
                pdu.seg_idx.append(i)
                break
    return pdus


class ProtocolRules:
    """Base class: subclasses define framing and the semantic mapping."""

    name = "base"
    datagram = False          # UDP protocols: one datagram == one PDU

    def matches(self, session: List[Packet]) -> bool:
        raise NotImplementedError

    def frame_len(self, buf: bytes, off: int) -> Optional[int]:
        raise NotImplementedError

    def classify(self, pdus: List[PDU]) -> None:
        """Set .label on each PDU (time-ordered, both directions)."""
        raise NotImplementedError

    # -----------------------------------------------------------------
    def label_session(self, session: List[Packet]) -> List[Optional[str]]:
        pdus = (_reassemble(session, 1, self.frame_len, self.datagram)
                + _reassemble(session, -1, self.frame_len, self.datagram))
        pdus.sort(key=lambda u: u.ts)
        self.classify([u for u in pdus if u.parsable])
        labels: List[Optional[str]] = [None] * len(session)
        for u in pdus:
            if not u.parsable:
                continue
            for i in u.seg_idx:
                if labels[i] is None:
                    labels[i] = u.label
        return labels


class PairingState:
    """Remembers the label of outstanding requests so responses that do not
    repeat the operation code can inherit it."""

    def __init__(self):
        self.by_key: Dict = {}
        self.last: Optional[str] = None

    def put(self, key, label):
        self.by_key[key] = label
        self.last = label

    def get(self, key, default=None):
        if key in self.by_key:
            return self.by_key.pop(key)
        return self.last if default is None else default
