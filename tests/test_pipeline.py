"""
Tests for the properties the project's claims depend on.

Run:  cd traffic_classifier && python -m pytest -q tests     (or python tests/test_pipeline.py)
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
from collections import Counter
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from features import FEATURE_NAMES, build_feature_matrix          # noqa: E402
from labelers import label_sessions                                # noqa: E402
from pcap_reader import read_pcap                                  # noqa: E402
from pcap_writer import write_pcap                                 # noqa: E402
from sessionize import sessionize                                  # noqa: E402
from simnet.scenarios import VENDORS, generate_dataset             # noqa: E402

_PK = None


def packets():
    global _PK
    if _PK is None:
        _PK = generate_dataset(scenarios_per_vendor=4, seed=2024)
    return [replace(p) for p in _PK]


def test_every_vendor_and_class_present():
    pk = packets()
    assert {p.vendor for p in pk} == set(VENDORS)
    assert {p.label for p in pk if p.payload} >= {"polling", "io_transfer", "session_setup"}


def test_pcap_round_trip_is_lossless():
    pk = sorted(packets(), key=lambda p: p.ts)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.pcap")
        write_pcap(path, pk)
        back = read_pcap(path)
    assert len(back) == len(pk)
    for a, b in zip(pk, back):
        assert a.payload == b.payload
        assert (a.src_ip, a.dst_ip, a.src_port, a.dst_port, a.proto) == \
               (b.src_ip, b.dst_ip, b.src_port, b.dst_port, b.proto)
        assert abs(a.ts - b.ts) < 2e-6
        if a.proto == "tcp":
            assert a.tcp_seq == b.tcp_seq and a.tcp_flags == b.tcp_flags


def test_features_ignore_ports_and_addresses():
    """The protocol-agnostic claim, tested directly: remap every port and IP
    to arbitrary values (consistently, keeping which side is ephemeral) and the
    feature matrix must not change by a single bit."""
    pk = packets()
    X1, *_ = build_feature_matrix(sessionize(pk))
    rng = random.Random(0)
    port_map, ip_map = {}, {}

    def mp(port):
        if port not in port_map:
            # keep the ephemeral/service ordering the sessionizer relies on
            port_map[port] = rng.randint(50000, 65000) if port >= 49152 else rng.randint(1024, 9999)
        return port_map[port]

    def mi(ip):
        if ip not in ip_map:
            ip_map[ip] = f"192.168.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
        return ip_map[ip]

    pk2 = [replace(p, src_port=mp(p.src_port), dst_port=mp(p.dst_port),
                   src_ip=mi(p.src_ip), dst_ip=mi(p.dst_ip)) for p in pk]
    X2, *_ = build_feature_matrix(sessionize(pk2))
    assert X1.shape == X2.shape
    assert np.array_equal(X1, X2)


def test_features_finite_and_named():
    X, y, v, names, meta = build_feature_matrix(sessionize(packets()))
    assert names == list(FEATURE_NAMES)
    assert np.isfinite(X).all()
    assert len(X) == sum(1 for p in packets() if p.payload)


def test_rules_agree_with_simulator():
    """Independent protocol parsers reproduce the simulator's labels."""
    ss = sessionize(packets())
    labs, _ = label_sessions(ss)
    ok, tot = Counter(), Counter()
    for s, l in zip(ss, labs):
        for p, r in zip(s, l):
            if p.payload:
                tot[p.vendor] += 1
                ok[p.vendor] += (r == p.label)
    for v in tot:
        assert ok[v] / tot[v] > 0.99, (v, ok[v] / tot[v])


def test_direction_inference_without_syn():
    """Captures that start mid-connection still get client/server right."""
    pk = [p for p in packets() if not (p.tcp_flags & 0x02)]   # drop all SYNs
    wrong = 0
    total = 0
    for s in sessionize(pk):
        for p in s:
            truth = 1 if p.dst_port in (102, 502, 44818, 20000, 9600, 5007, 2222) and \
                p.src_port != p.dst_port else None
            if truth is not None:
                total += 1
                wrong += (p.direction != truth)
    assert total > 0 and wrong / total < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
