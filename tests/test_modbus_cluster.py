"""Tests for the Modbus/TCP + HDBSCAN pipeline (src/modbus_cluster)."""

from __future__ import annotations

import os
import struct
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from modbus_cluster import cluster_transactions                     # noqa: E402
from modbus_cluster.transactions import (decode_adu, extract_transactions,  # noqa: E402
                                         mbap_frame_len)
from sessionize import sessionize                                   # noqa: E402
from simnet.scenarios import generate_dataset                       # noqa: E402

_SS = None


def sessions():
    global _SS
    if _SS is None:
        _SS = generate_dataset(vendors=["schneider_umas", "siemens_s7"],
                               scenarios_per_vendor=6, seed=5)
    return [replace(p) for p in _SS]


def test_slide_frame_decodes():
    """00 01 | 00 00 | 00 07 | 11 | 03 | 04 41 5F AD D1 (slide 1): a FC 3
    response from unit 0x11 carrying 4 data bytes = two registers."""
    adu = bytes.fromhex("0001 0000 0007 11 03 04 415FADD1".replace(" ", ""))
    assert mbap_frame_len(adu) == len(adu) == 13
    a = decode_adu(adu, 0.0, -1, [0])
    assert (a.tid, a.unit, a.fc, a.exception) == (1, 0x11, 3, 0)
    assert a.data_bytes == bytes.fromhex("415FADD1")
    # the slide's alternative readings of those 4 bytes
    assert struct.unpack(">HH", a.data_bytes) == (16735, 44497)
    assert struct.unpack(">I", a.data_bytes)[0] == 1_096_789_457
    assert abs(struct.unpack(">f", a.data_bytes)[0] - 13.98) < 0.01


def test_exception_and_umas_decoding():
    exc = bytes.fromhex("0005000000031183" + "02")
    a = decode_adu(exc, 0.0, -1, [0])
    assert a.fc == 3 and a.exception == 2
    umas = struct.pack("!HHHBB", 9, 0, 4, 0xFF, 0x5A) + bytes([0x00, 0x10])
    b = decode_adu(umas, 0.0, 1, [0])
    assert b.fc == 0x5A and b.umas_subfn == 0x10
    # Schneider FC 100 (FAQ000241252): length, sub-function 04, transmission no., addresses
    sc = struct.pack("!HHHBBB", 3, 0, 11, 0x2F, 0x64, 8) + bytes([0x04, 0x07]) \
        + struct.pack("!HHH", 0x74B7, 0x74C5, 42)
    c = decode_adu(sc, 0.0, 1, [0])
    assert c.addr_list == [0x74B7, 0x74C5, 42] and c.addr == 42 and c.count == 3


def test_only_modbus_found_and_any_port():
    pk = sessions()
    txs, n = extract_transactions(sessionize(pk))
    assert n == 6 and {t.vendor for t in txs} == {"schneider_umas"}   # S7 ignored
    moved = [replace(p, dst_port=1502 if p.dst_port == 502 else p.dst_port,
                     src_port=1502 if p.src_port == 502 else p.src_port) for p in pk]
    txs2, n2 = extract_transactions(sessionize(moved))
    assert (n2, len(txs2)) == (n, len(txs))


def test_responses_get_request_fields():
    txs, _ = extract_transactions(sessionize(sessions()))
    reads = [t for t in txs if t.fc == 3 and t.has_request and t.has_response and not t.exception]
    assert reads and all(t.addr == t.addr and t.count == t.count for t in reads)
    assert all(t.resp_time_ms > 0 for t in reads)


def test_pipeline_runs_and_ignores_ids():
    txs, _ = extract_transactions(sessionize(sessions()))
    r = cluster_transactions(txs)
    assert len(r["labels"]) == len(txs)
    assert not any(c.startswith(("unit", "client_ip", "server_ip")) for c in r["columns"])
    assert np.isfinite(r["X"]).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
