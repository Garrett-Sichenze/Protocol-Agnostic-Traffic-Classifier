"""
modbus_cluster/transactions.py
==============================
Slides step 1 ("parse from bytes") and step 2 ("one row per transaction").

1. Find Modbus/TCP on ANY port, by checking whether a TCP conversation's
   byte stream frames cleanly as MBAP (protocol id 0, sane length, plausible
   function code). Port 502 isn't required.
2. Reassemble each direction's TCP stream (retransmissions removed, resync
   after capture loss), cut it into ADUs, and decode what Wireshark leaves as
   raw data:
     * address / quantity for standard reads and writes (FC 1-6, 15, 16, 23)
     * the UMAS sub-function inside FC 90 (0x5A)
     * the register address LIST inside FC 100 (0x64, Schneider scattered read:
    data length, sub-function 0x04, transmission number, addresses)
     * MEI type for FC 43
     * exception responses (FC | 0x80) and their exception code
     * the UMAS reply status (0xFE success / 0xFD error): failed reservations
       and refused commands show up here, not as Modbus exceptions
3. Join each request with its response by (conversation, transaction id), so
   the response row gets back the address and count it doesn't carry itself.
   Requests with no response, and responses whose request was not captured,
   are kept and flagged rather than dropped.

Register VALUES are deliberately not decoded: the packet never says whether
two registers form a float, a UINT32 or two UINT16s (see the slides). They are
only kept as raw bytes for the comparison experiment.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from labelers.base import _reassemble
from packet import Packet

MBAP_LEN = 7


def mbap_frame_len(buf: bytes, off: int = 0) -> Optional[int]:
    """Length of the Modbus/TCP ADU starting at buf[0], or None if the bytes
    there don't look like an MBAP header."""
    if len(buf) < 8 or buf[2:4] != b"\x00\x00":
        return None
    n = struct.unpack("!H", buf[4:6])[0]
    if not 2 <= n <= 254:
        return None
    fc = buf[7]
    if fc == 0 or fc == 0x80:
        return None
    return 6 + n


def is_modbus_session(session: List[Packet], min_adus: int = 3, min_frac: float = 0.9) -> bool:
    """True if the conversation's bytes frame as MBAP (port-independent)."""
    if not session or session[0].proto != "tcp":
        return False
    good = total = 0
    for d in (1, -1):
        for u in _reassemble(session, d, mbap_frame_len, False):
            total += len(u.data)
            if u.parsable:
                good += len(u.data)
    return total > 0 and good / total >= min_frac and good >= min_adus * 8


@dataclass
class ADU:
    ts: float
    direction: int
    tid: int
    unit: int
    fc: int                       # function code with the exception bit removed
    exception: int = 0            # exception code (0 = none)
    raw: bytes = b""
    seg_idx: List[int] = field(default_factory=list)
    # decoded request fields
    addr: Optional[int] = None
    count: Optional[int] = None
    umas_subfn: Optional[int] = None
    mei: Optional[int] = None
    addr_list: Optional[List[int]] = None
    data_bytes: bytes = b""       # register payload (values), not interpreted
    umas_status: int = -1         # UMAS reply status byte: 0xFE ok, 0xFD error


def decode_adu(data: bytes, ts: float, direction: int, seg_idx) -> Optional[ADU]:
    if len(data) < 8:
        return None
    tid, _pid, _ln, unit, fc_raw = struct.unpack("!HHHBB", data[:8])
    pdu = data[7:]
    a = ADU(ts=ts, direction=direction, tid=tid, unit=unit, fc=fc_raw & 0x7F,
            raw=data, seg_idx=list(seg_idx))
    if fc_raw & 0x80:
        a.exception = pdu[1] if len(pdu) > 1 else -1
        return a
    fc = fc_raw
    try:
        if direction == 1:                                   # request
            if fc in (1, 2, 3, 4) and len(pdu) >= 5:
                a.addr, a.count = struct.unpack("!HH", pdu[1:5])
            elif fc in (5, 6) and len(pdu) >= 5:
                a.addr, a.count = struct.unpack("!H", pdu[1:3])[0], 1
                a.data_bytes = pdu[3:5]
            elif fc in (15, 16) and len(pdu) >= 6:
                a.addr, a.count = struct.unpack("!HH", pdu[1:5])
                a.data_bytes = pdu[6:]
            elif fc == 23 and len(pdu) >= 10:
                a.addr, a.count = struct.unpack("!HH", pdu[1:5])        # read part
                a.data_bytes = pdu[10:]
            elif fc == 43 and len(pdu) >= 2:
                a.mei = pdu[1]
            elif fc == 0x5A and len(pdu) >= 3:
                a.umas_subfn = pdu[2]
                a.data_bytes = pdu[3:]
            elif fc == 0x64 and len(pdu) >= 2:
                # Schneider FC 100: data length, [sub-function 0x04,
                # transmission number,] then 16-bit addresses
                bc = pdu[1]
                lst = pdu[2:2 + bc]
                if len(lst) >= 2 and lst[0] == 0x04 and len(lst) % 2 == 0:
                    lst = lst[2:]
                a.addr_list = [struct.unpack("!H", lst[i:i + 2])[0]
                               for i in range(0, len(lst) - 1, 2)]
                if a.addr_list:
                    a.addr, a.count = min(a.addr_list), len(a.addr_list)
        else:                                                # response
            if fc in (1, 2, 3, 4, 23, 0x64) and len(pdu) >= 2:
                a.data_bytes = pdu[2:2 + pdu[1]]
            elif fc == 0x5A and len(pdu) >= 3:
                a.umas_status = pdu[2]          # 0xFE success / 0xFD error
                a.data_bytes = pdu[3:]
    except struct.error:
        pass
    return a


@dataclass
class Transaction:
    session: int
    client: str
    server: str
    unit: int
    ts: float
    fc: int
    umas_subfn: int = -1
    mei: int = -1
    addr: float = float("nan")
    count: float = float("nan")
    n_scattered: int = 0
    addr_span: float = 0.0
    exception: int = 0
    umas_error: int = -1                 # 1 = UMAS reply 0xFD (error), 0 = 0xFE (ok), -1 n/a
    req_len: int = 0
    resp_len: int = 0
    resp_time_ms: float = float("nan")
    period_ms: float = float("nan")      # since the previous identical request
    has_request: int = 1
    has_response: int = 1
    req_data: bytes = b""
    resp_data: bytes = b""
    label: Optional[str] = None          # ground truth (evaluation only)
    vendor: Optional[str] = None


def session_transactions(si: int, session: List[Packet],
                         labels: Optional[List[Optional[str]]] = None) -> List[Transaction]:
    """All transactions of one Modbus conversation, in time order."""
    adus: List[ADU] = []
    for d in (1, -1):
        for u in _reassemble(session, d, mbap_frame_len, False):
            if not u.parsable:
                continue
            a = decode_adu(u.data, u.ts, d, u.seg_idx)
            if a:
                adus.append(a)
    adus.sort(key=lambda a: a.ts)
    first = session[0]
    cli = next((p for p in session if p.direction == 1), first)
    client = f"{cli.src_ip}:{cli.src_port}"
    server = f"{cli.dst_ip}:{cli.dst_port}"

    def truth(a: ADU):
        if not a.seg_idx:
            return None
        i = a.seg_idx[0]
        return labels[i] if labels is not None else session[i].label

    pending: Dict[int, ADU] = {}
    rows: List[Transaction] = []

    def make(req: Optional[ADU], resp: Optional[ADU]) -> Transaction:
        a = req or resp
        t = Transaction(session=si, client=client, server=server, unit=a.unit,
                        ts=a.ts, fc=a.fc, vendor=first.vendor)
        if req is not None:
            t.req_len = len(req.raw)
            t.req_data = req.data_bytes
            t.umas_subfn = req.umas_subfn if req.umas_subfn is not None else -1
            t.mei = req.mei if req.mei is not None else -1
            if req.addr is not None:
                t.addr = float(req.addr)
                t.count = float(req.count)
            if req.addr_list:
                t.n_scattered = len(req.addr_list)
                t.addr_span = float(max(req.addr_list) - min(req.addr_list))
            t.label = truth(req)
        else:
            t.has_request = 0
        if resp is not None:
            t.resp_len = len(resp.raw)
            t.resp_data = resp.data_bytes
            t.exception = resp.exception
            if resp.umas_status in (0xFE, 0xFD):
                t.umas_error = 1 if resp.umas_status == 0xFD else 0
            if req is not None:
                t.resp_time_ms = (resp.ts - req.ts) * 1000.0
            if t.label is None:
                t.label = truth(resp)
        else:
            t.has_response = 0
        return t

    for a in adus:
        if a.direction == 1:
            if a.tid in pending:                    # earlier request never answered
                rows.append(make(pending.pop(a.tid), None))
            pending[a.tid] = a
        else:
            req = pending.pop(a.tid, None)
            rows.append(make(req, a))
    for req in pending.values():
        rows.append(make(req, None))
    rows.sort(key=lambda t: t.ts)

    # polling period: time since the previous request with the same template
    last: Dict[tuple, float] = {}
    for t in rows:
        if not t.has_request:
            continue
        key = (t.fc, t.umas_subfn, t.addr, t.count, t.n_scattered)
        if key in last:
            t.period_ms = (t.ts - last[key]) * 1000.0
        last[key] = t.ts
    return rows


def extract_transactions(sessions: List[List[Packet]], labels_override=None):
    """Transactions from every conversation that frames as Modbus/TCP."""
    out: List[Transaction] = []
    n_modbus = 0
    for si, s in enumerate(sessions):
        if not is_modbus_session(s):
            continue
        n_modbus += 1
        lab = labels_override[si] if labels_override is not None else None
        out += session_transactions(si, s, lab)
    return out, n_modbus
