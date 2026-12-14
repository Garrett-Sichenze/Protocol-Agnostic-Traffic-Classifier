"""
augment.py
==========
Training-time domain randomisation.

Under leave-one-vendor-out, the unseen vendor differs from the training
vendors in ways that have nothing to do with message semantics: its absolute
time scale (a DNP3 master polling every 5 s over a radio link versus a Modbus
HMI polling every 100 ms on a LAN) and its typical packet sizes (a 7-byte
MBAP header versus a 24-byte EtherNet/IP encapsulation header).

So each training session also gets copies that keep the SAME labels and the
SAME packet order but with:
  * all timestamps stretched or compressed by a random factor
    (log-uniform, default x0.1 .. x20), and
  * optionally, a random fixed number of opaque bytes prepended to every
    payload (simulates a different header length; content statistics shift
    accordingly).

Features are then computed on the copies exactly as on real traffic. This is
only ever applied to TRAINING data; evaluation data is never augmented.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import List

from packet import Packet


def time_scaled(session: List[Packet], factor: float) -> List[Packet]:
    t0 = session[0].ts
    return [replace(p, ts=t0 + (p.ts - t0) * factor) for p in session]


def header_shifted(session: List[Packet], rng: random.Random,
                   max_extra: int = 20) -> List[Packet]:
    k = rng.randint(2, max_extra)
    prefix = bytes(rng.choice((0, 0, 0, 1, 2, rng.getrandbits(8))) for _ in range(k))
    return [replace(p, payload=(prefix + p.payload) if p.payload else b"",
                    wire_len=p.wire_len + (k if p.payload else 0))
            for p in session]


def augment_sessions(sessions: List[List[Packet]], copies: int = 1,
                     seed: int = 0, lo: float = 0.1, hi: float = 20.0,
                     header_prob: float = 0.5) -> List[List[Packet]]:
    rng = random.Random(seed)
    out = []
    for s in sessions:
        if not s:
            continue
        for _ in range(copies):
            f = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            a = time_scaled(s, f)
            if rng.random() < header_prob:
                a = header_shifted(a, rng)
            out.append(a)
    return out
