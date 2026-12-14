"""
Siemens S7comm over ISO-on-TCP (TCP/102): TPKT + COTP + S7 PDU.

Behavioural signature (what makes this vendor different from the others):
  * Setup is a COTP Connection Request/Confirm followed by an S7 "Setup
    Communication" that negotiates the PDU size (240 / 480 / 960 bytes), then
    SZL reads that identify the CPU (order number, ASCII).
  * Authentication (when the CPU is protected) is a userdata/security
    "PLC password" message: 8 scrambled bytes.
  * Logic download is driven by the PLC. The engineering station asks to
    download ("Request download" 0x1A), then the PLC issues "Download block"
    (0x1B) jobs and the station answers each with up to one PDU of MC7 code.
    So code flows client->server, but inside RESPONSES to server-initiated
    jobs, and the direction strictly alternates. Ends with 0x1C plus a PI
    service (_INSE) that activates the block.
  * Polling is ReadVar (0x04) with a fixed item list, repeated each HMI cycle.
  * I/O transfer is WriteVar (0x05) of process values and setpoints.
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, CLIENT, SERVER, jitter
from simnet import payloads as P

PORT = 102
TRANSPORT = "tcp"
ARCHETYPES = ("hmi", "engineering", "engineering")


def _tpkt(cotp_and_data: bytes) -> bytes:
    return struct.pack("!BBH", 3, 0, 4 + len(cotp_and_data)) + cotp_and_data


COTP_DT = b"\x02\xf0\x80"


def _s7(rosctr: int, pdu_ref: int, param: bytes, data: bytes = b"",
        err: bool = False) -> bytes:
    hdr = struct.pack("!BBHHHH", 0x32, rosctr, 0, pdu_ref & 0xFFFF,
                      len(param), len(data))
    if err:  # ack_data carries a 2-byte error class/code
        hdr += b"\x00\x00"
    return _tpkt(COTP_DT + hdr + param + data)


def _cotp_cr(src_ref: int, tsap_dst: int) -> bytes:
    body = (b"\xe0\x00\x00" + struct.pack("!H", src_ref) + b"\x00"
            + b"\xc0\x01\x0a" + b"\xc1\x02\x01\x00"
            + b"\xc2\x02" + struct.pack("!H", tsap_dst))
    return _tpkt(bytes([len(body)]) + body)


def _cotp_cc(src_ref: int, dst_ref: int, tsap_dst: int) -> bytes:
    body = (b"\xd0" + struct.pack("!HH", dst_ref, src_ref) + b"\x00"
            + b"\xc0\x01\x0a" + b"\xc1\x02\x01\x00"
            + b"\xc2\x02" + struct.pack("!H", tsap_dst))
    return _tpkt(bytes([len(body)]) + body)


def _item(db: int, addr: int, nbytes: int, area: int = 0x84) -> bytes:
    return (b"\x12\x0a\x10\x02" + struct.pack("!HH", nbytes, db)
            + bytes([area]) + struct.pack("!I", addr << 3)[1:])


class _S7:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.ref = rng.randint(1, 3000)
        self.pdu = rng.choice((240, 480, 960))
        self.cycle = rng.uniform(0.002, 0.03)     # PLC scan / comm load
        self.bank = P.RegisterBank(rng, 600)
        self.dialect = rng.randint(0, 3)

    def _r(self) -> int:
        self.ref += 1
        return self.ref

    def proc(self) -> float:
        return jitter(self.rng, self.cycle, 0.5)

    # ---- phases --------------------------------------------------------
    def setup(self):
        c, rng = self.c, self.rng
        sref = rng.randint(1, 0xFFFF)
        tsap = rng.choice((0x0102, 0x0101, 0x0300))
        c.exchange(_cotp_cr(sref, tsap), _cotp_cc(sref, rng.randint(1, 0xFFFF), tsap),
                   "session_setup", 0.0008)
        c.wait(rng.uniform(0.0005, 0.003))
        r = self._r()
        param = b"\xf0\x00" + struct.pack("!HHH", 1, 1, self.pdu)
        c.exchange(_s7(1, r, param), _s7(3, r, param, err=True),
                   "session_setup", self.proc())
        # SZL identification reads (userdata, CPU functions group)
        for szl in (0x0011, 0x001C)[: rng.randint(1, 2)]:
            c.wait(rng.uniform(0.002, 0.02))
            r = self._r()
            req_p = b"\x00\x01\x12\x04\x11\x44\x01\x00"
            req_d = b"\xff\x09\x00\x04" + struct.pack("!HH", szl, 0)
            ident = P.ascii_ident(rng, P.MODEL_NAMES["s7"], 20)
            rec = (ident + b"\x00" * 8 + rng.randbytes(4)) * rng.randint(2, 5)
            resp_d = (b"\xff\x09" + struct.pack("!H", 8 + len(rec))
                      + struct.pack("!HHHH", szl, 0, 28, len(rec) // 28) + rec)
            c.exchange(_s7(7, r, req_p, req_d),
                       _s7(7, r, b"\x00\x01\x12\x08\x12\x84\x01\x01\x00\x00\x00\x00",
                           resp_d), "session_setup", self.proc())

    def password(self):
        c, rng = self.c, self.rng
        r = self._r()
        pw = rng.choice((b"admin123", b"plc2024!", b"s7secret", b"Linie3__"))
        scr = bytearray(len(pw))
        for i, ch in enumerate(pw):           # S7 legacy scrambling
            scr[i] = ch ^ 0x55 ^ (scr[i - 2] if i >= 2 else 0)
        req = _s7(7, r, b"\x00\x01\x12\x04\x11\x45\x01\x00",
                  b"\xff\x09\x00\x08" + bytes(scr))
        resp = _s7(7, r, b"\x00\x01\x12\x08\x12\x85\x01\x00\x00\x00\x00\x00",
                   b"\x0a\x00\x00\x00")
        c.exchange(req, resp, "authentication", self.proc())

    def poll_cycle(self, items):
        r = self._r()
        param = b"\x04" + bytes([len(items)]) + b"".join(
            _item(db, a, n) for db, a, n in items)
        self.bank.tick()
        data = b""
        for k, (db, a, n) in enumerate(items):
            chunk = self.bank.words(a, (n + 1) // 2)[:n]
            data += b"\xff\x04" + struct.pack("!H", n * 8) + chunk
            if n % 2 and k < len(items) - 1:
                data += b"\x00"
        self.c.exchange(_s7(1, r, param),
                        _s7(3, r, b"\x04" + bytes([len(items)]), data, err=True),
                        "polling", self.proc())

    def write(self):
        rng = self.rng
        r = self._r()
        n = rng.choice((2, 4, 4, 8, 16, 32, 64, 120))
        db, a = rng.randint(1, 50), rng.randint(0, 400)
        param = b"\x05\x01" + _item(db, a, n)
        data = b"\x00\x04" + struct.pack("!H", n * 8) + self.bank.words(a, (n + 1) // 2)[:n]
        self.c.exchange(_s7(1, r, param, data),
                        _s7(3, r, b"\x05\x01", b"\xff", err=True),
                        "io_transfer", self.proc())

    def download(self):
        c, rng = self.c, self.rng
        lab = "logic_download"
        # optional STOP via PI service (PLC must be in STOP for some blocks)
        if rng.random() < 0.5:
            r = self._r()
            c.exchange(_s7(1, r, b"\x29\x00\x00\x00\x00\x00\x09P_PROGRAM"),
                       _s7(3, r, b"\x29", err=True), lab, self.proc() + 0.05)
            c.wait(rng.uniform(0.05, 0.3))
        for _ in range(rng.randint(1, 6)):            # several blocks
            btype = rng.choice((b"0B", b"0C", b"0A"))   # OB / FC / DB
            name = b"_" + btype + b"%05d" % rng.randint(1, 999) + b"P"
            size = rng.choice((rng.randint(200, 1500), rng.randint(1500, 12000)))
            r = self._r()
            fname = bytes([len(name)]) + name
            lens = b"\x0d1" + b"%06d" % size + b"%06d" % (size // 3)
            c.exchange(_s7(1, r, b"\x1a\x00\x01\x00\x00\x00\x00\x00" + fname + lens),
                       _s7(3, r, b"\x1a", err=True), lab, self.proc())
            sent = 0
            chunk_max = self.pdu - 32
            while sent < size:
                n = min(chunk_max, size - sent)
                sent += n
                more = 1 if sent < size else 0
                rr = self._r()
                job = _s7(1, rr, b"\x1b\x00\x01\x00\x00\x00\x00\x00" + fname)
                body = struct.pack("!HH", n, 0x00FB) + P.compiled_code(rng, n, self.dialect)
                ack = _s7(3, rr, bytes([0x1b, more]), body, err=True)
                c.wait(jitter(rng, 0.002, 0.5))
                c.server_exchange(job, ack, lab, jitter(rng, 0.0015, 0.6))
            rr = self._r()
            c.wait(jitter(rng, 0.002, 0.5))
            c.server_exchange(_s7(1, rr, b"\x1c\x00\x01\x00\x00\x00\x00\x00" + fname),
                              _s7(3, rr, b"\x1c", err=True), lab, 0.001)
            r = self._r()
            pi = (b"\x28\x00\x00\x00\x00\x00\x00\xfd\x00\x0a\x01\x00"
                  + btype + b"%05d" % 1 + b"P" + b"\x05_INSE")
            c.exchange(_s7(1, r, pi), _s7(3, r, b"\x28", err=True), lab,
                       self.proc() + rng.uniform(0.01, 0.08))
            c.wait(rng.uniform(0.01, 0.2))
        if rng.random() < 0.5:   # warm restart -> RUN
            r = self._r()
            c.exchange(_s7(1, r, b"\x28\x00\x00\x00\x00\x00\x00\xfd\x00\x00\x09P_PROGRAM"),
                       _s7(3, r, b"\x28", err=True), lab, self.proc() + 0.1)


def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                        (ctx["client_ip"], rng.randint(49152, 65000)),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=ctx["rtt"])
    s = _S7(conv, rng)
    conv.open()
    s.setup()
    if arche == "engineering" and rng.random() < 0.6:
        conv.wait(rng.uniform(0.01, 0.1))
        s.password()

    # monitoring item list is fixed per session -> byte-identical requests
    # respect the negotiated PDU: request = 2 + 12/item, response = 4+n /item
    items, req_sz, resp_sz = [], 2, 2
    for _ in range(rng.randint(1, 20)):
        it = (rng.randint(1, 40), rng.randint(0, 300), rng.choice((2, 4, 8, 16, 32)))
        if req_sz + 12 > s.pdu - 20 or resp_sz + 5 + it[2] > s.pdu - 20:
            break
        items.append(it)
        req_sz += 12
        resp_sz += 5 + it[2]
    period = rng.choice((0.1, 0.2, 0.25, 0.5, 1.0)) if arche == "hmi" \
        else rng.choice((0.2, 0.5, 1.0))
    n_cycles = rng.randint(60, 260) if arche == "hmi" else rng.randint(20, 120)
    did_dl = not (arche == "engineering" and rng.random() < 0.75)
    for k in range(n_cycles):
        s.poll_cycle(items)
        if rng.random() < (0.06 if arche == "hmi" else 0.04):
            conv.wait(rng.uniform(0.005, 0.05))
            s.write()
        if not did_dl and k > n_cycles // 4 and rng.random() < 0.08:
            conv.wait(rng.uniform(0.05, 0.5))
            s.download()
            did_dl = True
        conv.wait(jitter(rng, period, 0.04))
    conv.close()
    return conv.packets
