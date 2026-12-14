"""
Schneider Electric Modbus/TCP (TCP/502) with UMAS (function code 0x5A).

Behavioural signature:
  * Plain HMI sessions have NO application-level setup and NO authentication:
    straight into FC3 polling and FC16 writes. (So for many Modbus flows these
    classes simply do not exist.)
  * Engineering (Unity / EcoStruxure) sessions use UMAS:
      0x01 INIT_COMM, 0x02 READ_ID, 0x03 READ_PROJECT_INFO  -> session_setup
      0x6E (modelled here as a nonce exchange: an ASSUMPTION, not taken from
      public documentation) + 0x10 TAKE_PLC_RESERVATION carrying a 32-byte
      password-derived hash                                 -> authentication
      0x12 KEEP_ALIVE every few seconds while reserved      -> session_setup
      (session maintenance; tiny and periodic, so it looks like polling)
      0x41 STOP_PLC, 0x30 INITIALIZE_UPLOAD, 0x31 UPLOAD_BLOCK x N,
      0x32 END_STRATEGY_UPLOAD, 0x40 START_PLC             -> logic_download
      (Schneider calls PC->PLC transfer "upload"; it's what this project
      calls logic download, i.e. new logic written TO the PLC)
      0x22 READ_VARIABLES (animation tables)                -> polling
      0x23 WRITE_VARIABLES                                  -> io_transfer
  * Added for UMAS coverage (every sub-function the rules know, plus the
    unnamed ones seen in the CS480 capture). Byte layouts of the CS480 codes
    follow that capture; layouts of documented codes CS480 doesn't contain
    are approximate (right size class and direction of data flow):
      0x04 READ_PLC_INFO, 0x24 READ_COILS_REGISTERS, 0x74   -> polling
          (monitor sessions: status + registers + 0x74 every 500 ms)
      0x28 memory read  [offset][block][07][len] -> [len][data] -> polling
          (scheduled bursts; and the reserve -> read -> release loop)
      0x29 memory write; while the PLC is stopped        -> logic_download,
          otherwise                                       -> io_transfer
      0x80 / 0x81 bracket a stopped-PLC write, then 0x36, 0x42 -> logic_download
      0x6D 5-byte request after the reservation, refused  -> authentication
      0x72 once per connection setup                      -> session_setup
      0x06, 0x0A, 0x26, 0x39, 0x58 diagnostics/setup      -> session_setup
      0x20, 0x50, 0x70, 0x73 reads                        -> polling
      0x25, 0x71 writes                                   -> io_transfer
      0x33/0x34/0x35 logic read-out (PLC -> PC)           -> logic_download
      refusals (0xFD) on reservations and privileged commands
  * The Modbus PDU is capped at 253 bytes, so a program download is hundreds
    of small (<=~240 B), individually acknowledged blocks: a very different
    size/rhythm from S7 or EtherNet/IP downloads.
"""

from __future__ import annotations

import struct

from simnet.core import Conversation, jitter
from simnet import payloads as P

PORT = 502
TRANSPORT = "tcp"
ARCHETYPES = ("hmi", "hmi", "engineering", "engineering", "umas_monitor", "memory_backup",
              "reservation_loop", "stopped_write", "stopped_write", "maintenance")


class _MB:
    def __init__(self, conv: Conversation, rng):
        self.c = conv
        self.rng = rng
        self.tid = rng.randint(0, 0xFFFF)
        self.unit = rng.choice((0x01, 0xFF, 0x00))
        self.bank = P.RegisterBank(rng, 2000)
        self.sess = 0x00
        self.cycle = rng.uniform(0.003, 0.02)
        self.dialect = 10 + rng.randint(0, 3)
        self.last_ka = None

    def frame(self, pdu: bytes, tid=None) -> bytes:
        t = self.tid if tid is None else tid
        return struct.pack("!HHHB", t, 0, len(pdu) + 1, self.unit) + pdu

    def x(self, req_pdu: bytes, resp_pdu: bytes, label: str, extra: float = 0.0):
        self.tid = (self.tid + 1) & 0xFFFF
        self.c.exchange(self.frame(req_pdu), self.frame(resp_pdu), label,
                        jitter(self.rng, self.cycle, 0.6) + extra)

    def umas(self, fc: int, data: bytes = b"") -> bytes:
        return bytes([0x5A, self.sess, fc]) + data

    def umas_ok(self, data: bytes = b"") -> bytes:
        return bytes([0x5A, self.sess, 0xFE]) + data

    # ---- plain Modbus ---------------------------------------------------
    def _maybe_exception(self, fc: int, resp: bytes, p: float) -> bytes:
        """Occasionally the server answers with an exception: FC|0x80 + code
        (02 illegal address, 03 illegal value, 04 device failure, 06 busy)."""
        if self.rng.random() < p:
            return bytes([fc | 0x80, self.rng.choice((0x02, 0x02, 0x03, 0x04, 0x06))])
        return resp

    def fc3(self, addr: int, count: int):
        self.bank.tick()
        resp = struct.pack("!BB", 3, 2 * count) + self.bank.words(addr, count)
        self.x(struct.pack("!BHH", 3, addr, count),
               self._maybe_exception(3, resp, 0.003), "polling")

    def fc16(self):
        rng = self.rng
        n = rng.choice((1, 2, 4, 10, 20, 60, 120))
        addr = rng.randint(0, 1800)
        data = self.bank.words(addr, n)
        self.x(struct.pack("!BHHB", 16, addr, n, 2 * n) + data,
               self._maybe_exception(16, struct.pack("!BHH", 16, addr, n), 0.04),
               "io_transfer")

    def fc6(self):
        addr = self.rng.randint(0, 1800)
        val = self.bank.words(addr, 1)
        req = struct.pack("!BH", 6, addr) + val
        self.x(req, self._maybe_exception(6, req, 0.04), "io_transfer")

    def fc100(self, addrs):
        """Schneider FC 100 (0x64) scattered holding-register read, per
        Schneider FAQ000241252: FC, data length, sub-function 0x04,
        transmission number, then a LIST of 16-bit register addresses (2-100).
        The reply echoes sub-function and transmission number, then values."""
        self.bank.tick()
        self.txn = (getattr(self, "txn", 0) + 1) & 0xFF
        body = bytes([0x04, self.txn]) + b"".join(struct.pack("!H", a) for a in addrs)
        req = struct.pack("!BB", 0x64, len(body)) + body
        vals = bytes([0x04, self.txn]) + b"".join(self.bank.words(a, 1) for a in addrs)
        resp = struct.pack("!BB", 0x64, len(vals)) + vals
        self.x(req, self._maybe_exception(0x64, resp, 0.003), "polling")

    def fc43(self):
        """Read Device Identification (FC 43 / MEI 14): vendor, product, rev."""
        rng = self.rng
        objs = [b"Schneider Electric", P.ascii_ident(rng, P.MODEL_NAMES["umas"]),
                b"v%d.%d" % (rng.randint(1, 4), rng.randint(0, 9))]
        body = b"".join(bytes([i, len(o)]) + o for i, o in enumerate(objs))
        self.x(b"\x2b\x0e\x01\x00",
               b"\x2b\x0e\x01\x01\x00\x00" + bytes([len(objs)]) + body, "session_setup")

    # ---- UMAS -----------------------------------------------------------
    def setup(self):
        rng = self.rng
        self.x(self.umas(0x01, b"\x00"),
               self.umas_ok(struct.pack("<H", 1018) + rng.randbytes(4) + b"\x00\x02"),
               "session_setup")
        ident = P.ascii_ident(rng, P.MODEL_NAMES["umas"])
        # READ_ID / READ_PROJECT_INFO replies are mostly fixed fields and zero
        # padding around an ASCII name (layout as in the CS480 capture)
        self.x(self.umas(0x02),
               self.umas_ok(b"\x14\x30\x87\x07" + b"\x00" * 4 + b"\x01\x00\x06\x01\x01\x00\x07\x00"
                            + b"\x00\x00\xff\xff\x00\x00" + bytes([len(ident)]) + ident
                            + b"\x00" * 4 + rng.randbytes(2) + b"\xff\x01\x87\x00"), "session_setup")
        proj = P.ascii_ident(rng, P.PROJECT_NAMES)
        self.x(self.umas(0x03, b"\x00"),
               self.umas_ok(b"\x10\x00\x00\x00\x06\x01" + b"\x00" * 23 + b"\x01\x00\x00\x00\x21"
                            + proj[:36].ljust(36, b"\x00") + b"\x09\x00\x00" + rng.randbytes(1)
                            + b"\x00" * 6), "session_setup")

    def reserve(self):
        rng = self.rng
        if rng.random() < 0.7:   # newer firmware: nonce exchange first
            self.x(self.umas(0x6E, b"\x02" + rng.randbytes(32)),
                   self.umas_ok(b"\x02" + rng.randbytes(32)), "authentication")
        host = rng.choice((b"ENG-WS01", b"LAPTOP-7F3K", b"UNITY-PC", b"EWS-02"))
        if rng.random() < 0.15:     # occasionally refused first (wrong hash / already reserved)
            self.x(self.umas(0x10, b"\x00\x00" + bytes([len(host)]) + host + rng.randbytes(32)),
                   bytes([0x5A, self.sess, 0xFD]) + b"\x82\x00", "authentication")
        self.x(self.umas(0x10, b"\x00\x00" + bytes([len(host)]) + host + rng.randbytes(32)),
               self.umas_ok(bytes([rng.randint(1, 0xFE)])), "authentication")
        self.sess = rng.randint(1, 0xFE)
        self.last_ka = self.c.t

    def keepalive_if_due(self, every: float):
        if self.last_ka is not None and self.c.t - self.last_ka > every:
            self.x(self.umas(0x12), self.umas_ok(), "session_setup")
            self.last_ka = self.c.t

    def read_vars(self, var_list: bytes, nbytes: int):
        self.bank.tick()
        self.x(self.umas(0x22, var_list),
               self.umas_ok(self.bank.words(nbytes, nbytes // 2)), "polling")

    def write_vars(self):
        rng = self.rng
        n = rng.choice((2, 4, 8, 16))
        self.x(self.umas(0x23, b"\x00\x01" + rng.randbytes(4) + self.bank.words(10, n)),
               self.umas_ok(), "io_transfer")

    def download(self, ka_every: float):
        rng = self.rng
        lab = "logic_download"
        self.x(self.umas(0x41, b"\xff\x00"), self.umas_ok(), lab, 0.05)   # STOP_PLC
        size = rng.choice((rng.randint(4_000, 20_000), rng.randint(20_000, 60_000)))
        self.x(self.umas(0x30, b"\x01\x00" + struct.pack("<I", size)),
               self.umas_ok(struct.pack("<H", 1)), lab, 0.03)
        blk = 0
        sent = 0
        chunk = rng.choice((236, 238, 240))
        while sent < size:
            n = min(chunk, size - sent)
            body = struct.pack("<HH", blk, n) + P.compiled_code(rng, n, self.dialect)
            self.x(self.umas(0x31, body), self.umas_ok(struct.pack("<H", blk)), lab)
            sent += n
            blk += 1
            self.c.wait(jitter(rng, 0.0015, 0.5))
            self.keepalive_if_due(ka_every)
        self.x(self.umas(0x32, b"\x01\x00" + struct.pack("<H", blk)), self.umas_ok(), lab, 0.2)
        self.x(self.umas(0x40, b"\xff\x00"), self.umas_ok(), lab, 0.05)   # START_PLC

    def release(self):
        self.x(self.umas(0x11), self.umas_ok(), "session_setup")
        self.sess = 0


    # ---- UMAS coverage: codes from the CS480 capture and the rest of the table
    def umas_err(self, code: int = 0x82) -> bytes:
        return bytes([0x5A, self.sess, 0xFD, code])

    def plc_status(self):
        self.x(self.umas(0x04), self.umas_ok(b"\x03\x0a\x80\x03" + self.rng.randbytes(14)), "polling")

    def read_coils_regs(self):
        """0x24: CS480 request sizes 61/31/43/7 bytes -> reply 40/16/29/~10."""
        rng = self.rng
        qn, rn = rng.choice(((61, 40), (31, 16), (43, 29), (7, 10)))
        body = b"\x0a" + bytes([max(1, (qn - 1) // 10)])
        while len(body) < qn:
            body += struct.pack("<BHHB", 1, rng.randint(0, 600), 1, rng.choice((1, 2, 4)))
        self.bank.tick()
        self.x(self.umas(0x24, body[:qn]),
               self.umas_ok(b"\x0a" + self.bank.words(rng.randint(0, 900), rn // 2)[:rn - 1]), "polling")

    def write_coils_regs(self, stopped: bool = False):
        rng = self.rng
        n = rng.choice((2, 4, 8, 20))
        body = b"\x0a\x01" + struct.pack("<BHH", 1, rng.randint(0, 600), n // 2) + self.bank.words(5, n // 2)
        self.x(self.umas(0x25, body), self.umas_ok(),
               "logic_download" if stopped else "io_transfer")

    def op74(self):
        rng = self.rng
        req = b"\x02\x81\x00\x00\x00\x01" if rng.random() < 0.97 else \
            b"\x02\x81\x00\x00\x00\x01\x81\x00\x00\x01\x01"
        self.x(self.umas(0x74, req), self.umas_ok(b"\x02\x00" + bytes([rng.choice((3, 3, 3, 1))])), "polling")

    def mem_read(self, offset: int, n: int, block: int = 1):
        """0x28: request names a location and a length; reply returns exactly n bytes."""
        self.bank.tick()
        data = (self.bank.words(offset % 1500, n // 2) + self.rng.randbytes(n))[:n]
        self.x(self.umas(0x28, struct.pack("<HBBH", offset, block, 0x07, n)),
               self.umas_ok(struct.pack("<H", n) + data), "polling")

    def mem_write(self, offset: int, data: bytes, stopped: bool, block: int = 1):
        """0x29: same addressing as 0x28 plus the data; empty OK reply."""
        self.x(self.umas(0x29, struct.pack("<HBBH", offset, block, 0x07, len(data)) + data),
               self.umas_ok(), "logic_download" if stopped else "io_transfer")

    def op6d_refused(self):
        self.x(self.umas(0x6D, b"\x08" + self.rng.randbytes(4)), self.umas_err(0x83), "authentication")

    def op72(self):
        self.x(self.umas(0x72, b"\x01\x00"), self.umas_ok(b"\x00\x01\x87\x00\xff\xff"), "session_setup")

    def reserve_cs480(self, refused: bool = False):
        """CS480-style reservation: fixed 36-byte request, 1-byte reply."""
        req = self.umas(0x10, b"\x00" * 36)          # CS480: 36 zero bytes, no hash
        if refused:
            self.x(req, bytes([0x5A, self.sess, 0xFD, 0x81]), "authentication")
            return False
        self.x(req, self.umas_ok(bytes([self.rng.randint(1, 0xFE)])), "authentication")
        self.sess = self.rng.randint(1, 0xFE)
        self.last_ka = self.c.t
        return True

    def release_refused(self):
        self.x(self.umas(0x11), bytes([0x5A, self.sess, 0xFD, 0x81]), "session_setup")

    def stop(self, refused: bool = False):
        self.x(self.umas(0x41, b"\xff\x00"), self.umas_err(0x81) if refused else self.umas_ok(),
               "logic_download", 0.05)

    def start(self, refused: bool = False):
        self.x(self.umas(0x40, b"\xff\x00"), self.umas_err(0x81) if refused else self.umas_ok(),
               "logic_download", 0.05)

    def stopped_memory_write(self, size: int, base: int = 0x8000):
        """CS480 .164: STOP is already done. 0x80, N x 0x29 (236-byte chunks),
        0x81 (reply carries 4 checksum-like bytes), 0x36, 0x42."""
        rng = self.rng
        lab = "logic_download"
        self.x(self.umas(0x80), self.umas_ok(), lab, rng.uniform(0.3, 1.1))
        off, left = base, size
        code = P.compiled_code(rng, size, self.dialect)
        while left > 0:
            n = min(236, left)
            self.mem_write(off & 0xFFFF, code[size - left:size - left + n], stopped=True)
            off += n
            left -= n
            self.c.wait(jitter(rng, 0.003, 0.4))
        self.x(self.umas(0x81, b"\x00\x00\x00\x00"), self.umas_ok(b"\x02" + rng.randbytes(4)), lab)
        self.x(self.umas(0x36, b"\x01\x03"), self.umas_ok(), lab)
        self.x(self.umas(0x42, b"\x00\x00"), self.umas_ok(), lab, rng.uniform(0.3, 1.0))

    def logic_readout(self):
        """0x33 / 0x34 x N / 0x35: the PLC's logic read OUT to the PC."""
        rng = self.rng
        lab = "logic_download"
        size = rng.randint(3_000, 15_000)
        self.x(self.umas(0x33, b"\x01\x00"), self.umas_ok(struct.pack("<HI", 1, size)), lab, 0.03)
        blk, got = 0, 0
        while got < size:
            n = min(rng.choice((236, 240)), size - got)
            self.x(self.umas(0x34, b"\x01" + struct.pack("<H", blk)),
                   self.umas_ok(struct.pack("<HH", blk, n) + P.compiled_code(rng, n, self.dialect)), lab)
            got += n
            blk += 1
            self.c.wait(jitter(rng, 0.0015, 0.5))
            self.keepalive_if_due(4.0)
        self.x(self.umas(0x35, b"\x01\x00"), self.umas_ok(), lab, 0.1)

    def diagnostics(self):
        """Documented setup / diagnostic codes an engineering tool sends."""
        rng = self.rng
        ops = [
            (0x06, b"\x00", self.umas_ok(P.ascii_ident(rng, P.MODEL_NAMES["umas"]) + rng.randbytes(rng.randint(20, 50))), "session_setup"),
            (0x0A, None, None, "session_setup"),
            (0x26, b"\x01\x00", self.umas_ok(b"\x01"), "session_setup"),
            (0x39, b"\x00", self.umas_ok(rng.randbytes(rng.randint(24, 40))), "session_setup"),
            (0x58, b"", self.umas_ok(rng.randbytes(8)), "session_setup"),
            (0x73, b"\x00\x01", self.umas_ok(rng.randbytes(rng.randint(16, 28))), "polling"),
        ]
        rng.shuffle(ops)
        for sub, q, r, lab in ops:
            if sub == 0x0A:                       # REPEAT: echo
                q = rng.randbytes(rng.randint(4, 32))
                r = self.umas_ok(q)
            self.x(self.umas(sub, q), r, lab)

    def misc_reads(self):
        rng = self.rng
        n = rng.choice((32, 64, 128, 200))
        self.x(self.umas(0x20, b"\x01" + struct.pack("<HHHH", 1, rng.randint(0, 4000), 0, n)),
               self.umas_ok(struct.pack("<BH", 1, n) + rng.randbytes(n)), "polling")
        k = rng.randint(2, 12)
        self.x(self.umas(0x50, b"\x15" + bytes([k]) + rng.randbytes(4 * k)),
               self.umas_ok(self.bank.words(rng.randint(0, 900), 2 * k)), "polling")
        self.x(self.umas(0x70, b"\x00\x01" + rng.randbytes(6)),
               self.umas_ok(rng.randbytes(rng.randint(20, 60))), "polling")

    def misc_writes(self, stopped: bool = False):
        rng = self.rng
        self.x(self.umas(0x71, b"\x00\x01" + rng.randbytes(6) + rng.randbytes(rng.choice((4, 8, 16)))),
               self.umas_ok(), "logic_download" if stopped else "io_transfer")
        self.write_coils_regs(stopped)

def generate(rng, ctx) -> list:
    arche = ctx["archetype"]
    conv = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                        (ctx["client_ip"], rng.randint(49152, 65000)),
                        (ctx["server_ip"], PORT), ctx["t0"], rtt=ctx["rtt"])
    m = _MB(conv, rng)
    conv.open()

    if arche == "hmi":
        if rng.random() < 0.3:          # some HMIs identify the device first
            m.fc43()
            conv.wait(rng.uniform(0.01, 0.1))
        # a fixed set of register blocks, read every scan
        blocks = [(rng.randint(0, 1800), rng.randint(2, 125))
                  for _ in range(rng.randint(1, 5))]
        scattered = (sorted(rng.sample(range(0, 2000), rng.randint(3, 20)))
                     if rng.random() < 0.25 else None)
        period = rng.choice((0.1, 0.25, 0.5, 1.0, 2.0))
        for _ in range(rng.randint(40, 200)):
            for a, n in blocks:
                m.fc3(a, n)
                conv.wait(rng.uniform(0.0005, 0.004))
            if scattered:
                m.fc100(scattered)
            if rng.random() < 0.07:
                m.fc16() if rng.random() < 0.6 else m.fc6()
            conv.wait(jitter(rng, period, 0.03))
        conv.close()
        return conv.packets

    if arche == "umas_monitor":           # CS480 .130 from 15:55: status/registers/0x74
        m.setup()
        m.reserve_cs480()
        m.op72()
        for _ in range(rng.randint(60, 240)):
            m.plc_status()
            for _ in range(rng.choice((1, 2, 4))):
                m.read_coils_regs()
            m.op74()
            conv.wait(jitter(rng, 0.5, 0.02))
            m.keepalive_if_due(4.5)
        m.release()
        conv.close()
        return conv.packets

    if arche == "memory_backup":          # CS480 .130: scheduled 0x28 bursts
        m.setup()
        m.reserve_cs480()
        size = rng.choice((236, 236, 80, 20, 144))
        for burst in range(rng.randint(1, 3)):
            for k in range(rng.randint(150, 600)):
                m.mem_read((0x8000 + k * size) & 0xFFFF, size, block=rng.choice((1, 1, 5)))
                conv.wait(jitter(rng, 0.002, 0.3))
            m.keepalive_if_due(4.5)
            conv.wait(rng.uniform(5, 30))
            m.keepalive_if_due(4.5)
        m.release()
        conv.close()
        return conv.packets

    if arche == "reservation_loop":       # CS480 .121: reserve -> 0x28 -> release, new TCP each time
        out = []
        t = ctx["t0"]
        port = rng.randint(49152, 60000)
        for _ in range(rng.randint(25, 90)):
            c2 = Conversation(rng, ctx["vendor"], ctx["scenario"], "tcp",
                              (ctx["client_ip"], port), (ctx["server_ip"], PORT), t, rtt=ctx["rtt"])
            port = port + 1 if port < 65000 else 49152
            mm = _MB(c2, rng)
            c2.open()
            conflict = rng.random() < 0.28          # another client holds the reservation
            mm.reserve_cs480(refused=conflict)
            for _ in range(rng.randint(1, 3)):
                mm.mem_read(rng.choice((0x8000, 0xD400, 0x9190)), rng.choice((80, 20, 236)))
            if conflict:
                mm.release_refused()
            else:
                mm.release()
            c2.close()
            out += c2.packets
            t = c2.t + jitter(rng, 0.2, 0.3)
        return out

    if arche == "stopped_write":          # CS480 .164: STOP, write memory, START
        m.setup()
        m.reserve_cs480()
        m.op6d_refused()
        m.op72()
        for _ in range(rng.randint(3, 10)):
            m.plc_status()
            m.read_coils_regs()
            conv.wait(jitter(rng, 0.5, 0.1))
        for cycle in range(rng.randint(1, 3)):  # CS480 repeated it 4 times
            m.plc_status()
            m.stop(refused=rng.random() < 0.1)
            m.stopped_memory_write(rng.randint(8_000, 16_000))
            if rng.random() < 0.3:              # other writes while stopped
                m.misc_writes(stopped=True)
            for _ in range(rng.randint(5, 30)): # PLC stopped: keep watching
                m.plc_status()
                m.read_coils_regs()
                conv.wait(jitter(rng, 0.5, 0.1))
                m.keepalive_if_due(4.5)
            m.start()
            for _ in range(rng.randint(3, 10)):
                m.plc_status()
                m.read_coils_regs()
                conv.wait(jitter(rng, 0.5, 0.1))
                m.keepalive_if_due(4.5)
            if rng.random() < 0.5:
                m.op6d_refused()
        m.release()
        conv.close()
        return conv.packets

    if arche == "maintenance":            # documented codes CS480 doesn't contain
        m.setup()
        m.diagnostics()
        m.reserve()
        for k in range(rng.randint(10, 40)):
            m.misc_reads()
            if rng.random() < 0.15:
                m.misc_writes()
            if rng.random() < 0.1:
                m.mem_write(rng.randint(0, 0xFFFF), rng.randbytes(rng.choice((8, 16, 64))), stopped=False)
            conv.wait(jitter(rng, rng.choice((0.2, 0.5)), 0.05))
            m.keepalive_if_due(4.0)
        m.logic_readout()
        m.diagnostics()
        m.release()
        conv.close()
        return conv.packets

    # engineering session
    ka_every = rng.uniform(1.5, 5.0)
    m.setup()
    conv.wait(rng.uniform(0.02, 0.2))
    m.reserve()
    var_list = b"\x00" + bytes([rng.randint(1, 10)]) + rng.randbytes(rng.randint(8, 60))
    nbytes = rng.choice((16, 32, 64, 120, 200))
    period = rng.choice((0.2, 0.5, 1.0))
    n_cycles = rng.randint(20, 120)
    do_dl = rng.random() < 0.75
    dl_at = rng.randint(n_cycles // 4, max(n_cycles // 4 + 1, n_cycles - 5))
    for k in range(n_cycles):
        m.read_vars(var_list, nbytes)
        if rng.random() < 0.05:
            m.write_vars()
        if do_dl and k == dl_at:
            m.download(ka_every)
        conv.wait(jitter(rng, period, 0.05))
        m.keepalive_if_due(ka_every)
    m.release()
    conv.close()
    return conv.packets
