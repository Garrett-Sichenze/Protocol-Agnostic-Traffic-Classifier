"""
Omron FINS over UDP (UDP/9600).

Behavioural signature:
  * UDP: no handshake, no ACKs, no transport-level session at all. The first
    datagram of the flow decides who the "client" is.
  * Setup: Controller Data Read (0x0501, ~90-byte response with the CPU model
    in ASCII) and sometimes Controller Status Read (0x0601).
  * Authentication: FINS has no real authentication. The closest job is
    ACCESS RIGHT ACQUIRE (0x0C01), which takes exclusive write access and is
    labelled authentication (access-level control). Many sessions skip it.
  * Logic download: STOP (0x0402), PROGRAM AREA WRITE (0x0307) in ~1 KB
    chunks, each acknowledged, then RUN (0x0401). Chunks stay under the
    Ethernet MTU, so there's no IP fragmentation.
  * Polling: MEMORY AREA READ (0x0101) of DM/CIO words, or MULTIPLE MEMORY
    AREA READ (0x0104).
  * I/O transfer: MEMORY AREA WRITE (0x0102).
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, jitter
from simnet import payloads as P

PORT = 9600
TRANSPORT = "udp"
ARCHETYPES = ("hmi", "hmi", "engineering")


class _FINS:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.sid = rng.randint(0, 255)
        self.da1 = rng.randint(1, 126)
        self.sa1 = rng.randint(1, 126)
        self.bank = P.RegisterBank(rng, 3000)
        self.cycle = rng.uniform(0.003, 0.02)
        self.dialect = 40 + rng.randint(0, 3)

    def hdr(self, resp: bool) -> bytes:
        if resp:
            return bytes([0xC0, 0, 2, 0, self.sa1, 0, 0, self.da1, 0, self.sid])
        return bytes([0x80, 0, 2, 0, self.da1, 0, 0, self.sa1, 0, self.sid])

    def x(self, mrc_src: bytes, req_data: bytes, resp_data: bytes, label: str,
          extra: float = 0.0, end=b"\x00\x00"):
        self.sid = (self.sid + 1) & 0xFF
        self.c.exchange(self.hdr(False) + mrc_src + req_data,
                        self.hdr(True) + mrc_src + end + resp_data, label,
                        jitter(self.rng, self.cycle, 0.6) + extra)

    def setup(self):
        rng = self.rng
        model = P.ascii_ident(rng, P.MODEL_NAMES["fins"], 20)
        ver = b"%02d.%02d" % (rng.randint(1, 4), rng.randint(0, 9))
        self.x(b"\x05\x01", b"\x00", model + ver.ljust(20, b" ") + b"\x00" * 40
               + rng.randbytes(12), "session_setup")
        if rng.random() < 0.5:
            self.x(b"\x06\x01", b"", bytes([rng.choice((0, 1, 4)), 2]) + b"\x00" * 6
                   + b" " * 16, "session_setup")

    def access_right(self):
        self.x(b"\x0c\x01", b"\xff\xff", b"", "authentication", 0.01)

    def release(self):
        self.x(b"\x0c\x03", b"\xff\xff", b"", "session_setup")

    def read(self, area: int, addr: int, count: int):
        self.bank.tick()
        self.x(b"\x01\x01", struct.pack("!BHBH", area, addr, 0, count),
               self.bank.words(addr, count), "polling")

    def multi_read(self, addrs):
        self.bank.tick()
        req = b"".join(struct.pack("!BHB", 0x82, a, 0) for a in addrs)
        resp = b"".join(b"\x82" + self.bank.words(a, 1) for a in addrs)
        self.x(b"\x01\x04", req, resp, "polling")

    def write(self):
        rng = self.rng
        n = rng.choice((1, 2, 4, 10, 50, 200))
        a = rng.randint(0, 2800)
        self.x(b"\x01\x02", struct.pack("!BHBH", 0x82, a, 0, n) + self.bank.words(a, n),
               b"", "io_transfer")

    def download(self):
        rng = self.rng
        lab = "logic_download"
        self.x(b"\x04\x02", b"\xff\xff", b"", lab, 0.05)            # STOP
        size = rng.randint(8_000, 64_000)
        chunk = rng.choice((996, 1000, 1024))
        off = 0
        while off < size:
            n = min(chunk, size - off)
            last = 0x8000 if off + n >= size else 0
            self.x(b"\x03\x07", struct.pack("!HIH", 0xFFFF, off, n | last)
                   + P.compiled_code(rng, n, self.dialect),
                   struct.pack("!HIH", 0xFFFF, off, n | last), lab, 0.004)
            off += n
            self.c.wait(jitter(rng, 0.002, 0.5))
        self.x(b"\x04\x01", b"\xff\xff\x02", b"", lab, 0.08)         # RUN


def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "udp",
                        (ctx["client_ip"], rng.choice((PORT, rng.randint(49152, 65000)))),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=ctx["rtt"])
    f = _FINS(conv, rng)
    if arche == "engineering" or rng.random() < 0.5:
        f.setup()
    acquired = arche == "engineering" and rng.random() < 0.7
    if acquired:
        f.access_right()
    use_multi = rng.random() < 0.3
    reads = [(0x82, rng.randint(0, 2800), rng.randint(1, 200)) for _ in range(rng.randint(1, 4))]
    addrs = rng.sample(range(0, 2900), rng.randint(3, 30))
    period = rng.choice((0.05, 0.1, 0.2, 0.5, 1.0))
    n_cycles = rng.randint(60, 240) if arche == "hmi" else rng.randint(20, 120)
    do_dl = arche == "engineering" and rng.random() < 0.75
    dl_at = rng.randint(n_cycles // 4, max(n_cycles // 4 + 1, n_cycles - 5))
    for k in range(n_cycles):
        if use_multi:
            f.multi_read(addrs)
        else:
            for area, a, n in reads:
                f.read(area, a, n)
        if rng.random() < 0.06:
            f.write()
        if do_dl and k == dl_at:
            f.download()
        conv.wait(jitter(rng, period, 0.05))
    if acquired:
        f.release()
    return conv.packets
