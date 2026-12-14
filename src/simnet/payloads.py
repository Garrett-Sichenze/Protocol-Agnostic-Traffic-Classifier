"""
simnet/payloads.py
==================
Generators for the *content* carried inside protocol frames.

Content character differs by job, and these generators shape it on purpose,
while making sure no message type can be told apart by one trivial
statistic:

  * compiled_code   : machine code / MC7 / bytecode. Skewed opcode alphabet,
                      so entropy is ~6.3-7.5 bits/byte, not a clean 8.0.
  * random_blob     : compressed or encrypted payloads, ~8 bits/byte.
  * source_text     : structured text / IEC 61131 ST / XML configuration.
                      Printable and low entropy, yet it is a logic download.
  * RegisterBank    : process values that drift slowly between polls
                      (16-bit big/little endian words, many zero high bytes).
  * IOImage         : packed digital I/O bits that rarely change.
  * ascii_ident     : order numbers, model strings, project names.
"""

from __future__ import annotations

import random
import struct
from typing import List

_OPC_CACHE: dict = {}


def _opcode_table(seed: int) -> List[int]:
    """A per-'compiler' skewed byte alphabet (deterministic per seed)."""
    if seed not in _OPC_CACHE:
        r = random.Random(seed)
        common = r.sample(range(256), 48)
        _OPC_CACHE[seed] = common
    return _OPC_CACHE[seed]


def compiled_code(rng: random.Random, n: int, dialect: int = 0) -> bytes:
    """Bytecode-like bytes: Zipf-weighted opcodes interleaved with operands."""
    if n <= 0:
        return b""
    table = _opcode_table(dialect)
    weights = [1.0 / (i + 1) ** 0.9 for i in range(len(table))]
    out = bytearray()
    while len(out) < n:
        op = rng.choices(table, weights)[0]
        out.append(op)
        k = rng.choice((0, 1, 1, 2, 2, 4))   # operand bytes
        for _ in range(k):
            if rng.random() < 0.35:
                out.append(0)                # small operands / offsets
            else:
                out.append(rng.getrandbits(8))
    return bytes(out[:n])


def random_blob(rng: random.Random, n: int) -> bytes:
    return rng.randbytes(max(0, n))


_ST_TOKENS = (
    "IF", "THEN", "ELSE", "END_IF", ":=", ";", "AND", "OR", "NOT", "TON(",
    "IN:=", "PT:=T#", "ms", ")", "(", "CASE", "OF", "END_CASE", "FOR", "TO",
    "DO", "END_FOR", "<", ">", "=", "+", "-", "*", "TRUE", "FALSE", "\n",
    "\n    ", "Motor_", "Valve_", "Pump_", "Level_", "Alarm_", "Setpoint_",
    "Start", "Stop", "Run", "Fault", "Hi", "Lo", ".Q", ".ET", "Timer_",
)
_XML_TAGS = ("<Tag Name=\"", "\" Type=\"", "DINT", "REAL", "BOOL", "\"/>\n",
             "<Point Index=\"", "\" Class=\"", "<Setting Key=\"", "\" Value=\"",
             "</Group>\n", "<Group Name=\"", "Analog", "Binary", "Counter")


def source_text(rng: random.Random, n: int, xml: bool = False) -> bytes:
    toks = _XML_TAGS if xml else _ST_TOKENS
    out = []
    size = 0
    while size < n:
        t = rng.choice(toks)
        if rng.random() < 0.25:
            t += str(rng.randint(0, 999))
        out.append(t)
        size += len(t) + 1
    return " ".join(out).encode("ascii")[:n]


def ascii_ident(rng: random.Random, choices, pad_to: int = 0) -> bytes:
    s = rng.choice(choices).encode("ascii")
    if pad_to:
        s = s[:pad_to].ljust(pad_to, b" ")
    return s


class RegisterBank:
    """A PLC's process image: values drift slowly between successive reads,
    so repeated polls return near-identical bytes, which is how it really
    looks on the wire."""

    def __init__(self, rng: random.Random, n: int = 512):
        self.rng = rng
        self.v = [rng.choice((0, 0, 0, 1, rng.randint(0, 100),
                              rng.randint(0, 4000), rng.randint(0, 65535)))
                  for _ in range(n)]
        self.dynamic = set(rng.sample(range(n), max(1, n // 8)))

    def tick(self) -> None:
        for i in self.dynamic:
            if self.rng.random() < 0.3:
                self.v[i] = (self.v[i] + self.rng.randint(-3, 3)) & 0xFFFF

    def words(self, start: int, count: int, little: bool = False) -> bytes:
        fmt = "<" if little else ">"
        n = len(self.v)
        vals = [self.v[(start + i) % n] for i in range(count)]
        return struct.pack(fmt + "%dH" % count, *vals)

    def floats(self, start: int, count: int, little: bool = False) -> bytes:
        fmt = "<" if little else ">"
        vals = [self.v[(start + i) % len(self.v)] / 10.0 for i in range(count)]
        return struct.pack(fmt + "%df" % count, *vals)


class IOImage:
    """Packed digital I/O: mostly constant bits, a few toggling."""

    def __init__(self, rng: random.Random, nbytes: int):
        self.rng = rng
        self.b = bytearray(rng.choice((0x00, 0x00, 0xFF, rng.getrandbits(8)))
                           for _ in range(nbytes))

    def tick(self, p: float = 0.02) -> bytes:
        for i in range(len(self.b)):
            if self.rng.random() < p:
                self.b[i] ^= 1 << self.rng.randrange(8)
        return bytes(self.b)


MODEL_NAMES = {
    "s7": ["6ES7 516-3AN02-0AB0", "6ES7 315-2EH14-0AB0", "6ES7 214-1AG40-0XB0",
           "6ES7 1511-1AK02-0AB0"],
    "umas": ["BMX P34 2020", "BME P58 4040", "TSX P57 4634M", "M580 BMEH586040"],
    "enip": ["1756-L83E/B", "1769-L33ER/A", "5069-L320ER", "1756-L73/B LOGIX5573"],
    "fins": ["CJ2M-CPU31", "CS1G-CPU44H", "CP1L-EM40DT-D", "NJ501-1300"],
    "slmp": ["Q03UDVCPU", "R04CPU", "FX5U-32MR/ES", "L02CPU-P"],
    "dnp3": ["SEL-3530 RTAC", "GE D20MX", "ABB RTU560", "SCADAPack 470"],
}

PROJECT_NAMES = ["Line3_Packaging", "WTP_Filter_Ctrl", "Boiler_House_2",
                 "Conveyor_Main", "Lift_Station_7", "Mixer_Batch_A",
                 "Substation_North", "HVAC_BldgC"]
