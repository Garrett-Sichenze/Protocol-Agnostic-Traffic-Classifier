"""
DNP3 over TCP (TCP/20000): SCADA master <-> outstation (RTU / IED).

Behavioural signature:
  * Every link frame is 0x05 0x64 + header + CRC, and the user data is cut
    into 16-byte blocks EACH followed by a 2-byte CRC. Those CRCs push byte
    entropy up even for boring, highly structured payloads, so entropy alone
    is less informative for this vendor than for any other.
  * Setup: link-layer Reset Link States, Disable Unsolicited, clear the
    Device Restart IIN (write g80v1), read device attributes (g0).
  * Authentication: Secure Authentication v5. Session-key status / change at
    session start, and a challenge (g120v1, outstation->master) / reply
    (g120v2 HMAC, master->outstation) before every critical request. So auth
    messages appear in the MIDDLE of sessions, not only at the head.
  * Polling is SLOW: class 1/2/3 event polls every 1-10 s, integrity polls
    (g60v1) less often. Integrity responses can be large (multi-fragment).
  * I/O transfer: Direct Operate / Select-Operate of CROBs (g12v1) and
    analog outputs (g41), plus UNSOLICITED responses pushed by the
    outstation (server-initiated) that the master confirms.
  * Logic download = configuration/logic file transfer (g70): open, write
    blocks, close. Content is 50/50 compressed binary or PLAIN TEXT (XML or
    IEC 61131 structured text). A printable, low-entropy logic download.
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, CLIENT, SERVER, jitter
from simnet import payloads as P

PORT = 20000
TRANSPORT = "tcp"
ARCHETYPES = ("scada", "scada", "engineering")

# --- DNP3 CRC-16 (poly 0x3D65, reflected 0xA6BC, final complement) --------
_CRC_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0xA6BC if _c & 1 else _c >> 1
    _CRC_TABLE.append(_c)


def dnp3_crc(data: bytes) -> bytes:
    crc = 0
    for b in data:
        crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ b) & 0xFF]
    return struct.pack("<H", (~crc) & 0xFFFF)


def link_frame(ctrl: int, dst: int, src: int, user: bytes) -> bytes:
    hdr = struct.pack("<BBBBHH", 0x05, 0x64, 5 + len(user), ctrl, dst, src)
    out = hdr + dnp3_crc(hdr)
    for i in range(0, len(user), 16):
        blk = user[i:i + 16]
        out += blk + dnp3_crc(blk)
    return out


class _DNP3:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.master = rng.randint(1, 10)
        self.outst = rng.randint(10, 1000)
        self.tseq = {CLIENT: rng.randint(0, 63), SERVER: rng.randint(0, 63)}
        self.aseq = rng.randint(0, 15)
        self.useq = rng.randint(0, 15)
        self.bank = P.RegisterBank(rng, 300)
        self.npts = rng.randint(16, 200)
        self.nbin = rng.randint(8, 120)
        self.csq = rng.getrandbits(32)
        self.user = 1
        self.sav5 = rng.random() < 0.65      # many outstations run without SA
        self.dialect = 30 + rng.randint(0, 3)

    def apdu_to_frames(self, direction: int, apdu: bytes) -> bytes:
        """Transport-fragment an APDU into link frames (<=249 B user data)."""
        dst, src = ((self.outst, self.master) if direction == CLIENT
                    else (self.master, self.outst))
        ctrl = 0xC4 if direction == CLIENT else 0x44
        out = b""
        chunks = [apdu[i:i + 249] for i in range(0, len(apdu), 249)] or [b""]
        for k, ch in enumerate(chunks):
            th = (0x40 if k == 0 else 0) | (0x80 if k == len(chunks) - 1 else 0) | self.tseq[direction]
            self.tseq[direction] = (self.tseq[direction] + 1) & 0x3F
            out += link_frame(ctrl, dst, src, bytes([th]) + ch)
        return out

    def req(self, fc: int, objs: bytes, same_seq: bool = False) -> bytes:
        if not same_seq:
            self.aseq = (self.aseq + 1) & 0x0F
        return self.apdu_to_frames(CLIENT, bytes([0xC0 | self.aseq, fc]) + objs)

    def resp(self, objs: bytes, fc: int = 0x81, con: bool = False, iin=b"\x00\x00",
             seq=None) -> bytes:
        s = self.aseq if seq is None else seq
        ac = 0xC0 | (0x20 if con else 0) | s
        return self.apdu_to_frames(SERVER, bytes([ac, fc]) + iin + objs)

    def proc(self, base=0.01):
        return jitter(self.rng, base, 0.6)

    # ---- phases --------------------------------------------------------
    def setup(self):
        c, rng = self.c, self.rng
        lab = "session_setup"
        c.exchange(link_frame(0xC0, self.outst, self.master, b""),
                   link_frame(0x00, self.master, self.outst, b""), lab, 0.003)
        c.exchange(self.req(0x15, b"\x3c\x02\x06\x3c\x03\x06\x3c\x04\x06"),
                   self.resp(b"", iin=b"\x90\x00"), lab, self.proc())
        c.exchange(self.req(0x02, b"\x50\x01\x00\x07\x07\x00"),
                   self.resp(b""), lab, self.proc())
        if rng.random() < 0.6:
            name = P.ascii_ident(rng, P.MODEL_NAMES["dnp3"])
            attrs = (b"\x00\xf2\x00\x00\x00" + bytes([len(name)]) + name
                     + b"\x00\xf0\x00\x00\x00" + struct.pack("<H", 1)
                     + b"\x00\xfc\x00\x00\x00" + rng.randbytes(12))
            c.exchange(self.req(0x01, b"\x00\xfe\x06"), self.resp(attrs), lab, self.proc())

    def key_status(self):
        """SAv5 session key status request / response / key change."""
        c, rng = self.c, self.rng
        lab = "authentication"
        c.exchange(self.req(0x20, b"\x78\x04\x07\x01" + struct.pack("<H", self.user)),
                   self.resp(b"\x78\x05\x5b\x01" + struct.pack("<HIHBBB", 0, self.csq, self.user, 4, 1, 0)
                             + struct.pack("<H", 4) + rng.randbytes(rng.choice((4, 16, 32)))
                             + rng.randbytes(16), fc=0x83), lab, self.proc(0.02))
        self.csq += 1
        wrapped = rng.randbytes(rng.choice((40, 48, 56)))
        c.exchange(self.req(0x20, b"\x78\x06\x5b\x01" + struct.pack("<HIH", len(wrapped) + 6, self.csq, self.user)
                            + wrapped),
                   self.resp(b"\x78\x05\x5b\x01" + struct.pack("<HIHBBB", 0, self.csq, self.user, 4, 1, 1)
                             + struct.pack("<H", 4) + rng.randbytes(4) + rng.randbytes(16), fc=0x83),
                   lab, self.proc(0.03))

    def challenge(self):
        """Outstation challenges a critical request; master replies with HMAC."""
        c, rng = self.c, self.rng
        lab = "authentication"
        self.csq += 1
        ch = rng.randbytes(rng.choice((4, 16, 32)))
        c.wait(self.proc(0.008))
        c.send(SERVER, self.resp(b"\x78\x01\x5b\x01" + struct.pack("<HIHBB", 8 + len(ch), self.csq, self.user, 4, 1)
                                 + ch, fc=0x83), lab)
        c.wait(c.rtt + self.proc(0.004))
        mac = rng.randbytes(rng.choice((10, 16)))
        c.send(CLIENT, self.req(0x20, b"\x78\x02\x5b\x01" + struct.pack("<HIH", 6 + len(mac), self.csq, self.user)
                                + mac, same_seq=True), lab)

    def class_poll(self, integrity: bool):
        c, rng = self.c, self.rng
        objs = b"\x3c\x02\x06\x3c\x03\x06\x3c\x04\x06" + (b"\x3c\x01\x06" if integrity else b"")
        self.bank.tick()
        if integrity:
            body = (b"\x01\x02\x00\x00" + struct.pack("<B", self.nbin - 1)
                    + bytes(rng.choice((0x01, 0x81)) for _ in range(self.nbin))
                    + b"\x1e\x01\x00\x00" + struct.pack("<B", min(255, self.npts) - 1)
                    + b"".join(b"\x01" + self.bank.words(i * 2, 2, little=True)
                               for i in range(min(255, self.npts))))
        else:
            nev = rng.choice((0, 0, 0, 1, 2, 5))
            body = b""
            if nev:
                body = b"\x20\x03\x28" + struct.pack("<H", nev) + b"".join(
                    struct.pack("<H", rng.randint(0, self.npts)) + b"\x01"
                    + self.bank.words(rng.randint(0, 200), 2, little=True) + rng.randbytes(6)
                    for _ in range(nev))
        c.exchange(self.req(0x01, objs), self.resp(body, con=bool(body)),
                   "polling", self.proc(0.015 if not integrity else 0.05))
        if body:   # application confirm
            c.wait(self.proc(0.003))
            c.send(CLIENT, self.apdu_to_frames(CLIENT, bytes([0xC0 | self.aseq, 0x00])), "polling")

    def operate(self):
        c, rng = self.c, self.rng
        lab = "io_transfer"
        if rng.random() < 0.6:
            obj = b"\x0c\x01\x28\x01\x00" + struct.pack("<H", rng.randint(0, 31)) + bytes(
                [rng.choice((0x41, 0x81, 0x03))]) + b"\x01" + struct.pack("<II", 1000, 0) + b"\x00"
        else:
            obj = b"\x29\x02\x28\x01\x00" + struct.pack("<H", rng.randint(0, 15)) + self.bank.words(5, 1, little=True) + b"\x00"
        sbo = rng.random() < 0.4
        fcs = (0x03, 0x04) if sbo else (0x05,)
        for i, fc in enumerate(fcs):
            r = self.req(fc, obj)
            c.send(CLIENT, r, lab)
            if self.sav5 and i == 0:
                self.challenge()
            c.wait(c.rtt + self.proc(0.01))
            c.send(SERVER, self.resp(obj), lab)
            c.wait(self.proc(0.02))

    def unsolicited(self):
        c, rng = self.c, self.rng
        self.useq = (self.useq + 1) & 0x0F
        nev = rng.randint(1, 8)
        body = b"\x02\x02\x28" + struct.pack("<H", nev) + b"".join(
            struct.pack("<H", rng.randint(0, self.nbin)) + bytes([rng.choice((0x01, 0x81))]) + rng.randbytes(6)
            for _ in range(nev))
        c.send(SERVER, self.apdu_to_frames(SERVER, bytes([0xF0 | self.useq, 0x82]) + b"\x00\x00" + body),
               "io_transfer")
        c.wait(c.rtt + self.proc(0.004))
        c.send(CLIENT, self.apdu_to_frames(CLIENT, bytes([0xD0 | self.useq, 0x00])), "io_transfer")

    def file_download(self):
        c, rng = self.c, self.rng
        lab = "logic_download"
        text = rng.random() < 0.5
        fname = rng.choice((b"/cfg/points.xml", b"/logic/main.st", b"settings.cid",
                            b"/app/logic.bin", b"rtu_config.dat"))
        size = rng.randint(4_000, 80_000)
        r = self.req(0x19, b"\x46\x03\x5b\x01" + struct.pack("<HHH", 26 + len(fname), 26, len(fname))
                     + rng.randbytes(8) + struct.pack("<IHHH", size, 0x01FF, 1, 2) + struct.pack("<H", 1) + fname)
        c.send(CLIENT, r, lab)
        if self.sav5:
            self.challenge()
        c.wait(c.rtt + self.proc(0.05))
        handle = rng.getrandbits(32)
        c.send(SERVER, self.resp(b"\x46\x04\x5b\x01\x0d\x00" + struct.pack("<IIHB", handle, size, 1024, 0)), lab)
        blk, sent = 0, 0
        bs = rng.choice((512, 1024, 2048))
        while sent < size:
            n = min(bs, size - sent)
            data = P.source_text(rng, n, xml=fname.endswith(b".xml")) if text else P.compiled_code(rng, n, self.dialect)
            last = 0x80000000 if sent + n >= size else 0
            c.wait(self.proc(0.005))
            c.exchange(self.req(0x02, b"\x46\x05\x5b\x01" + struct.pack("<HII", 8 + n, handle, blk | last) + data),
                       self.resp(b""), lab, self.proc(0.02))
            blk += 1
            sent += n
        c.wait(self.proc(0.01))
        c.exchange(self.req(0x1A, b"\x46\x04\x5b\x01\x0d\x00" + struct.pack("<IIHB", handle, 0, 0, 0)),
                   self.resp(b"\x46\x04\x5b\x01\x0d\x00" + struct.pack("<IIHB", handle, 0, 0, 0)), lab, self.proc(0.1))
        # activate configuration (cold restart)
        c.exchange(self.req(0x0D, b""), self.resp(b"\x34\x02\x07\x01" + struct.pack("<H", 5000)), lab, self.proc(0.05))


def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    rtt = ctx["rtt"] * rng.choice((1, 1, 20, 100))     # some over WAN / radio
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                        (ctx["client_ip"], rng.randint(49152, 65000)),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=rtt,
                        ack_delay=rng.choice((0.04, 0.2)))
    d = _DNP3(conv, rng)
    conv.open()
    d.setup()
    if d.sav5:
        conv.wait(rng.uniform(0.01, 0.1))
        d.key_status()
    poll_every = rng.choice((1.0, 2.0, 5.0, 10.0))
    integ_every = rng.randint(5, 20)
    n_polls = rng.randint(40, 160)
    do_dl = arche == "engineering" and rng.random() < 0.8
    dl_at = rng.randint(n_polls // 4, max(n_polls // 4 + 1, n_polls - 5))
    for k in range(n_polls):
        d.class_poll(integrity=(k % integ_every == 0))
        if rng.random() < 0.08:
            conv.wait(rng.uniform(0.05, 0.5))
            d.operate()
        if rng.random() < 0.10:
            conv.wait(rng.uniform(0.1, poll_every * 0.8))
            d.unsolicited()
        if d.sav5 and rng.random() < 0.02:
            d.key_status()
        if do_dl and k == dl_at:
            d.file_download()
        conv.wait(jitter(rng, poll_every, 0.02))
    conv.close()
    return conv.packets
