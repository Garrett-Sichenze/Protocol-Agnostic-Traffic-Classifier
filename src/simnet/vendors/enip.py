"""
Rockwell EtherNet/IP + CIP (TCP/44818 explicit, UDP/2222 implicit I/O).

Behavioural signature:
  * Setup: ListIdentity (product name ASCII), RegisterSession, then a CIP
    Forward Open / Large Forward Open via SendRRData. All session_setup.
  * No authentication in classic EtherNet/IP: the class is absent for this
    vendor. (CIP Security wraps things in TLS on another port; not modelled.)
  * Polling: SendUnitData carrying CIP Read Tag (0x4C) or Multiple Service
    Packet (0x0A) bundling several symbolic reads (ASCII tag names in the
    request).
  * I/O transfer has TWO forms:
      - explicit Write Tag (0x4D) over TCP;
      - implicit "Class 1" I/O over UDP/2222: both directions stream I/O
        images at a fixed RPI (2-100 ms) with tiny jitter. This is the MOST
        periodic traffic in the dataset, and it is not polling. A classifier
        that maps "periodic" to "polling" fails here, as it should.
  * Logic download: proprietary program-transfer services over the connected
    session, in large chunks (Large Forward Open allows ~4000-byte messages,
    which then span several TCP segments), each answered by a short reply.
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, CLIENT, SERVER, jitter
from simnet import payloads as P

PORT = 44818
IO_PORT = 2222
TRANSPORT = "tcp"
ARCHETYPES = ("hmi", "engineering", "io_scanner")

TAGS = [b"Motor1_Speed", b"Tank_Level", b"Valve_3_Pos", b"Line_Running",
        b"Alarm_Word", b"Batch_Count", b"Temp_PV", b"Temp_SP", b"Pump2_Amps",
        b"Program:MainProgram.Seq_Step", b"Conv_Fault", b"Flow_Rate_Total"]


def _encap(cmd: int, session: int, data: bytes, ctx: bytes) -> bytes:
    return struct.pack("<HHII8sI", cmd, len(data), session, 0, ctx, 0) + data


def _sym_path(tag: bytes) -> bytes:
    p = b"\x91" + bytes([len(tag)]) + tag
    if len(tag) % 2:
        p += b"\x00"
    return p


def _cip_req(service: int, path: bytes, data: bytes = b"") -> bytes:
    return bytes([service, len(path) // 2]) + path + data


class _EIP:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.session = 0
        self.ctx = rng.randbytes(8)
        self.conn_id = rng.getrandbits(32)
        self.seqc = rng.randint(0, 0xFFFF)
        self.cycle = rng.uniform(0.002, 0.015)
        self.bank = P.RegisterBank(rng, 400)
        self.dialect = 20 + rng.randint(0, 3)
        self.large = rng.random() < 0.5

    def rr(self, cip: bytes) -> bytes:       # SendRRData, unconnected
        cpf = (struct.pack("<IHH", 0, 10, 2) + b"\x00\x00\x00\x00"
               + struct.pack("<HH", 0xB2, len(cip)) + cip)
        return _encap(0x6F, self.session, cpf, self.ctx)

    def unit(self, cip: bytes) -> bytes:     # SendUnitData, connected
        self.seqc = (self.seqc + 1) & 0xFFFF
        body = struct.pack("<H", self.seqc) + cip
        cpf = (struct.pack("<IHH", 0, 0, 2)
               + struct.pack("<HHI", 0xA1, 4, self.conn_id)
               + struct.pack("<HH", 0xB1, len(body)) + body)
        return _encap(0x70, self.session, cpf, self.ctx)

    def x(self, req: bytes, resp: bytes, label: str, extra: float = 0.0):
        self.c.exchange(req, resp, label, jitter(self.rng, self.cycle, 0.6) + extra)

    def setup(self):
        rng = self.rng
        lab = "session_setup"
        if rng.random() < 0.6:
            name = P.ascii_ident(rng, P.MODEL_NAMES["enip"])
            item = (struct.pack("<HH", 1, 0) + b"\x00\x02\xaf\x12" + rng.randbytes(4)
                    + b"\x00" * 8 + struct.pack("<HHHBB", 1, 14, 0x60, 32, 11)
                    + struct.pack("<HI", 0x0030, rng.getrandbits(32))
                    + bytes([len(name)]) + name + b"\x03")
            resp = _encap(0x63, 0, struct.pack("<HHH", 1, 0x0C, len(item)) + item, self.ctx)
            self.x(_encap(0x63, 0, b"", self.ctx), resp, lab)
        self.x(_encap(0x65, 0, b"\x01\x00\x00\x00", self.ctx),
               _encap(0x65, (s := rng.getrandbits(32)), b"\x01\x00\x00\x00", self.ctx), lab)
        self.session = s
        svc = 0x5B if self.large else 0x54
        fo = (b"\x0a\x0e" + rng.randbytes(8) + struct.pack("<HHI", rng.getrandbits(16), 0x1D, rng.getrandbits(32))
              + b"\x03\x00\x00\x00" + struct.pack("<I", 2_000_000) + b"\x43\xf4"
              + struct.pack("<I", 2_000_000) + b"\x43\xf4" + b"\xa3\x02\x20\x02\x24\x01")
        self.x(self.rr(_cip_req(svc, b"\x20\x06\x24\x01", fo)),
               self.rr(bytes([svc | 0x80, 0, 0, 0]) + struct.pack("<II", self.conn_id, rng.getrandbits(32))
                       + rng.randbytes(16)), lab)

    def read_tags(self, tags):
        self.bank.tick()
        if len(tags) == 1:
            req = _cip_req(0x4C, _sym_path(tags[0]), b"\x01\x00")
            resp = b"\xcc\x00\x00\x00\xc4\x00" + self.bank.words(3, 2, little=True)
        else:
            subs = [_cip_req(0x4C, _sym_path(t), b"\x01\x00") for t in tags]
            offs, o = [], 2 + 2 * len(subs)
            for s_ in subs:
                offs.append(o)
                o += len(s_)
            req = (b"\x0a\x02\x20\x02\x24\x01" + struct.pack("<H", len(subs))
                   + b"".join(struct.pack("<H", x) for x in offs) + b"".join(subs))
            replies = [b"\xcc\x00\x00\x00\xc4\x00" + self.bank.words(7 * i, 2, little=True)
                       for i in range(len(subs))]
            roffs, o = [], 2 + 2 * len(replies)
            for r_ in replies:
                roffs.append(o)
                o += len(r_)
            resp = (b"\x8a\x00\x00\x00" + struct.pack("<H", len(replies))
                    + b"".join(struct.pack("<H", x) for x in roffs) + b"".join(replies))
        self.x(self.unit(req), self.unit(resp), "polling")

    def write_tag(self):
        rng = self.rng
        tag = rng.choice(TAGS)
        n = rng.choice((1, 1, 2, 10, 50))
        req = _cip_req(0x4D, _sym_path(tag), b"\xc4\x00" + struct.pack("<H", n)
                       + self.bank.words(rng.randint(0, 300), 2 * n, little=True))
        self.x(self.unit(req), self.unit(b"\xcd\x00\x00\x00"), "io_transfer")

    def download(self):
        rng = self.rng
        lab = "logic_download"
        # mode change to PROGRAM, open program-transfer object, stream, commit
        self.x(self.unit(_cip_req(0x07, b"\x20\x8e\x24\x01")), self.unit(b"\x87\x00\x00\x00"), lab, 0.05)
        self.x(self.unit(_cip_req(0x4B, b"\x20\xac\x24\x01", rng.randbytes(12))),
               self.unit(b"\xcb\x00\x00\x00" + rng.randbytes(4)), lab, 0.02)
        size = rng.choice((rng.randint(10_000, 60_000), rng.randint(60_000, 200_000)))
        chunk = rng.randint(3800, 3990) if self.large else rng.randint(440, 476)
        sent, off = 0, 0
        while sent < size:
            n = min(chunk, size - sent)
            data = struct.pack("<II", off, n) + P.compiled_code(rng, n, self.dialect)
            self.x(self.unit(_cip_req(0x4E, b"\x20\x6c\x24\x01", data)),
                   self.unit(b"\xce\x00\x00\x00" + struct.pack("<I", off)), lab)
            sent += n
            off += n
            self.c.wait(jitter(rng, 0.001, 0.6))
        self.x(self.unit(_cip_req(0x4C, b"\x20\xac\x24\x01", b"\x01\x00")),
               self.unit(b"\xcc\x00\x00\x00" + rng.randbytes(8)), lab, 0.3)
        self.x(self.unit(_cip_req(0x06, b"\x20\x8e\x24\x01")), self.unit(b"\x86\x00\x00\x00"), lab, 0.05)


def _implicit_io(rng, ctx, t0: float, duration: float) -> list:
    """Class-1 implicit I/O over UDP/2222.

    Originator->target and target->originator are two INDEPENDENT producer
    streams, each at its own RPI with its own phase. There's no request /
    response relationship: the target produces whether or not it just
    received anything. (This is what tells cyclic I/O apart from polling.)
    """
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "udp",
                        (ctx["client_ip"], IO_PORT), (ctx["server_ip"], IO_PORT),
                        t0, rtt=ctx["rtt"])
    rpis = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
    rpi_o = rng.choice(rpis)
    rpi_t = rpi_o if rng.random() < 0.5 else rng.choice(rpis)
    o2t = P.IOImage(rng, rng.choice((4, 8, 16, 32, 64, 128)))
    t2o = P.IOImage(rng, rng.choice((4, 8, 16, 32, 64, 248, 496)))
    cid = {CLIENT: rng.getrandbits(32), SERVER: rng.getrandbits(32)}
    seq = {CLIENT: 0, SERVER: 0}
    span = min(duration, rng.uniform(3.0, 12.0))
    # build the two producer timelines, then emit them interleaved in time
    events = []
    for d, rpi in ((CLIENT, rpi_o), (SERVER, rpi_t)):
        t = t0 + rng.uniform(0, rpi)
        count = 0
        while t < t0 + span and count < 400:
            events.append((t, d))
            t += max(1e-5, jitter(rng, rpi, 0.01))
            count += 1
    events.sort()
    for t, d in events:
        conv.t = max(conv.t, t)
        seq[d] += 1
        img = o2t.tick(0.01) if d == CLIENT else t2o.tick(0.02)
        hdr32 = struct.pack("<I", 1) if d == CLIENT else b""    # run/idle header
        body = struct.pack("<H", seq[d] & 0xFFFF) + hdr32 + img
        pkt = (struct.pack("<H", 2) + struct.pack("<HHII", 0x8002, 8, cid[d], seq[d])
               + struct.pack("<HH", 0xB1, len(body)) + body)
        conv.send(d, pkt, "io_transfer")
    return conv.packets


def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                        (ctx["client_ip"], rng.randint(49152, 65000)),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=ctx["rtt"])
    e = _EIP(conv, rng)
    conv.open()
    e.setup()
    pkts = []
    if arche == "io_scanner":
        # scanner: forward open over TCP, then the I/O stream lives on UDP
        conv.wait(rng.uniform(0.005, 0.05))
        pkts += _implicit_io(rng, ctx, conv.t, rng.uniform(5, 30))
        for _ in range(rng.randint(2, 8)):            # occasional explicit reads
            conv.wait(rng.uniform(0.5, 3.0))
            e.read_tags([rng.choice(TAGS)])
        conv.close()
        return pkts + conv.packets

    tags = rng.sample(TAGS, rng.randint(1, 8))
    period = rng.choice((0.1, 0.25, 0.5, 1.0))
    n_cycles = rng.randint(50, 220) if arche == "hmi" else rng.randint(20, 100)
    do_dl = arche == "engineering" and rng.random() < 0.75
    dl_at = rng.randint(n_cycles // 4, max(n_cycles // 4 + 1, n_cycles - 5))
    for k in range(n_cycles):
        e.read_tags(tags)
        if rng.random() < 0.06:
            e.write_tag()
        if do_dl and k == dl_at:
            e.download()
        conv.wait(jitter(rng, period, 0.04))
    conv.close()
    return pkts + conv.packets
