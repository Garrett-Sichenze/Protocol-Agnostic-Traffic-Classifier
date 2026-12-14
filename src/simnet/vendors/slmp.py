"""
Mitsubishi SLMP / MC protocol, 3E binary frame (TCP/5007).

Behavioural signature:
  * Request: subheader 0x5000, network, PC, I/O, station, length, monitoring
    timer, command (LE), subcommand (LE). Response: 0xD000 ... end code.
  * Setup: Read CPU Model (0x0101, ASCII model name). Loopback Test (0x0619)
    is used as a keep-alive during long engineering sessions (session_setup).
  * Authentication: Remote Password UNLOCK (0x1630) sends the password in
    PLAIN ASCII. So for this vendor authentication is printable and
    LOW entropy, the opposite of the DNP3 / UMAS hash-style auth. Lock
    (0x1631) is also authentication.
  * Logic download: Remote STOP (0x1002), file Open (0x1827), file Write
    (0x1829) in ~960-1900-byte chunks (multi-segment over TCP), Close
    (0x182A), Remote RUN (0x1001).
  * Polling: Batch Read words (0x0401) of D / M devices.
  * I/O transfer: Batch Write (0x1401), Random Write (0x1402).
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, jitter
from simnet import payloads as P

PORT = 5007
TRANSPORT = "tcp"
ARCHETYPES = ("hmi", "hmi", "engineering")


class _SLMP:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.bank = P.RegisterBank(rng, 4000)
        self.cycle = rng.uniform(0.002, 0.015)
        self.dialect = 50 + rng.randint(0, 3)
        self.last_ka = conv.t

    def req(self, cmd: int, sub: int, data: bytes) -> bytes:
        body = struct.pack("<HHH", 0x0010, cmd, sub) + data
        return struct.pack("<HBBHBH", 0x0050, 0, 0xFF, 0x03FF, 0, len(body)) + body

    def resp(self, data: bytes = b"", end: int = 0) -> bytes:
        body = struct.pack("<H", end) + data
        return struct.pack("<HBBHBH", 0x00D0, 0, 0xFF, 0x03FF, 0, len(body)) + body

    def x(self, cmd, sub, data, rdata, label, extra=0.0):
        self.c.exchange(self.req(cmd, sub, data), self.resp(rdata), label,
                        jitter(self.rng, self.cycle, 0.6) + extra)

    def setup(self):
        model = P.ascii_ident(self.rng, P.MODEL_NAMES["slmp"], 16)
        self.x(0x0101, 0, b"", model + struct.pack("<H", self.rng.choice((0x4800, 0x0368, 0x4A21))),
               "session_setup")

    def keepalive_if_due(self, every):
        if self.c.t - self.last_ka > every:
            payload = b"ABCDE"[: self.rng.randint(1, 5)]
            self.x(0x0619, 0, struct.pack("<H", len(payload)) + payload,
                   struct.pack("<H", len(payload)) + payload, "session_setup")
            self.last_ka = self.c.t

    def unlock(self):
        pw = self.rng.choice((b"1234", b"MELSEC01", b"plant_pw_2023", b"Q03UD-secret!",
                              b"abcdefghijkl0987"))
        self.x(0x1630, 0, struct.pack("<H", len(pw)) + pw, b"", "authentication", 0.01)

    def lock(self):
        pw = b"MELSEC01"
        self.x(0x1631, 0, struct.pack("<H", len(pw)) + pw, b"", "authentication", 0.01)

    def batch_read(self, dev: int, addr: int, n: int):
        self.bank.tick()
        self.x(0x0401, 0, struct.pack("<I", addr)[:3] + bytes([dev]) + struct.pack("<H", n),
               self.bank.words(addr, n, little=True), "polling")

    def write(self):
        rng = self.rng
        if rng.random() < 0.6:
            n = rng.choice((1, 2, 8, 32, 100, 480))
            a = rng.randint(0, 3500)
            self.x(0x1401, 0, struct.pack("<I", a)[:3] + b"\xa8" + struct.pack("<H", n)
                   + self.bank.words(a, n, little=True), b"", "io_transfer")
        else:
            k = rng.randint(1, 10)
            pts = b"".join(struct.pack("<I", rng.randint(0, 3500))[:3] + b"\xa8"
                           + self.bank.words(rng.randint(0, 3500), 1, little=True) for _ in range(k))
            self.x(0x1402, 0, bytes([k]) + pts, b"", "io_transfer")

    def download(self, ka_every):
        rng = self.rng
        lab = "logic_download"
        self.x(0x1002, 0, b"\x01\x00\x00\x00", b"", lab, 0.05)               # remote STOP
        fname = rng.choice(("MAIN.PRG", "MAIN.QPG", "PARAM.QPA", "SFC01.PRG"))
        fn = fname.encode("utf-16-le")
        self.x(0x1827, 4, b"\x00\x00" + b"\x00" * 6 + struct.pack("<H", len(fname)) + fn,
               struct.pack("<H", rng.randint(0, 15)), lab, 0.02)
        size = rng.randint(10_000, 120_000)
        chunk = rng.choice((960, 1440, 1900))
        off = 0
        while off < size:
            n = min(chunk, size - off)
            self.x(0x1829, 0, struct.pack("<HIH", 1, off, n) + P.compiled_code(rng, n, self.dialect),
                   struct.pack("<H", n), lab, 0.006)
            off += n
            self.c.wait(jitter(rng, 0.0015, 0.5))
            self.keepalive_if_due(ka_every)
        self.x(0x182A, 0, struct.pack("<H", 1), b"", lab, 0.05)
        self.x(0x1001, 0, b"\x01\x00\x00\x00", b"", lab, 0.05)               # remote RUN


def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                        (ctx["client_ip"], rng.randint(49152, 65000)),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=ctx["rtt"])
    s = _SLMP(conv, rng)
    conv.open()
    if arche == "engineering" or rng.random() < 0.4:
        s.setup()
    locked = arche == "engineering" and rng.random() < 0.6
    if locked:
        s.unlock()
    ka_every = rng.uniform(2.0, 8.0)
    reads = [(rng.choice((0xA8, 0x90, 0x9C)), rng.randint(0, 3500), rng.randint(1, 240))
             for _ in range(rng.randint(1, 4))]
    period = rng.choice((0.05, 0.1, 0.2, 0.5, 1.0))
    n_cycles = rng.randint(60, 240) if arche == "hmi" else rng.randint(20, 120)
    do_dl = arche == "engineering" and rng.random() < 0.75
    dl_at = rng.randint(n_cycles // 4, max(n_cycles // 4 + 1, n_cycles - 5))
    for k in range(n_cycles):
        for dev, a, n in reads:
            s.batch_read(dev, a, n)
        if rng.random() < 0.06:
            s.write()
        if do_dl and k == dl_at:
            s.download(ka_every)
        conv.wait(jitter(rng, period, 0.04))
        if arche == "engineering":
            s.keepalive_if_due(ka_every)
    if locked:
        s.lock()
    conv.close()
    return conv.packets
