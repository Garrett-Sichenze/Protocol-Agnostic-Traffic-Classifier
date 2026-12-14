"""
simnet/scenarios.py
===================
Assemble a labelled multi-vendor capture from the vendor modules.

Each scenario is one realistic interaction (an HMI polling a PLC, an
engineering workstation downloading logic, a SCADA master polling an RTU, an
I/O scanner...). Capture-side artifacts are applied per scenario:

  * mid_capture: with probability `p_mid`, the capture starts part-way into
    the scenario, so the session's setup/authentication may not be in the
    trace at all. Real captures usually look like this: connections to PLCs
    live for days and you tap in whenever.
  * loss: a small random fraction of packets never reaches the capture.
"""

from __future__ import annotations

import random
from typing import Dict, List

from packet import Packet
from simnet.vendors import s7, modbus_umas, enip, dnp3, fins, slmp

VENDOR_MODULES = {
    "siemens_s7": s7,
    "schneider_umas": modbus_umas,
    "rockwell_enip": enip,
    "dnp3_scada": dnp3,
    "omron_fins": fins,
    "mitsubishi_slmp": slmp,
}
VENDORS = list(VENDOR_MODULES)


def generate_dataset(vendors: List[str] | None = None,
                     scenarios_per_vendor: int = 24,
                     seed: int = 1337,
                     p_mid: float = 0.35,
                     loss: float = 0.002) -> List[Packet]:
    vendors = vendors or VENDORS
    rng = random.Random(seed)
    out: List[Packet] = []
    for vi, vname in enumerate(vendors):
        mod = VENDOR_MODULES[vname]
        # vendor index offsets keep address space distinct; ensure every
        # archetype the vendor supports appears, then sample the rest
        archs = list(mod.ARCHETYPES)
        plan = [archs[i % len(archs)] for i in range(scenarios_per_vendor)]
        rng.shuffle(plan)
        for si, arche in enumerate(plan):
            srng = random.Random(rng.getrandbits(64))
            ctx = dict(
                vendor=vname, scenario=f"{vname}#{si}", archetype=arche,
                client_ip=f"10.{10 + vi}.{si // 200}.{10 + si % 200}",
                server_ip=f"10.{10 + vi}.250.{1 + si % 50}",
                t0=srng.uniform(0, 600),
                rtt=srng.choice((0.0002, 0.0005, 0.001, 0.003)),
            )
            pkts = mod.generate(srng, ctx)
            pkts.sort(key=lambda p: p.ts)
            if pkts and srng.random() < p_mid:
                t_lo, t_hi = pkts[0].ts, pkts[-1].ts
                cut = t_lo + srng.uniform(0.1, 0.6) * (t_hi - t_lo)
                pkts = [p for p in pkts if p.ts >= cut]
            if loss > 0:
                pkts = [p for p in pkts if srng.random() >= loss]
            out += pkts
    out.sort(key=lambda p: p.ts)
    return out


def scenario_summary(pkts: List[Packet]) -> Dict:
    from collections import Counter, defaultdict
    by_v = defaultdict(Counter)
    for p in pkts:
        by_v[p.vendor][p.label or "<no payload>"] += 1
    return {v: dict(c) for v, c in by_v.items()}


if __name__ == "__main__":
    import time
    t = time.time()
    pk = generate_dataset(scenarios_per_vendor=6, seed=1)
    print(len(pk), "packets in %.1fs" % (time.time() - t))
    for v, c in scenario_summary(pk).items():
        print(f"{v:18s}", c)
