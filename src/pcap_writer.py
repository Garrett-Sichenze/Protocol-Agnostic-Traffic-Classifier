"""
pcap_writer.py
==============
Serialize Packet objects to a classic libpcap (.pcap) file with Ethernet +
IPv4 + TCP/UDP headers synthesized around each payload.

Why this exists: the synthetic generator produces Packet objects in memory.
By writing them to a real .pcap and reading them back with pcap_reader, we
prove the ingest path handles genuine on-disk capture bytes end-to-end -- the
exact same code path a real PLC capture would take. It also makes the dataset
inspectable in Wireshark.
"""

from __future__ import annotations

import struct
from typing import List

from packet import Packet


def _ip_to_bytes(ip: str) -> bytes:
    parts = ip.split(".")
    if len(parts) == 4:
        return bytes(int(p) & 0xFF for p in parts)
    return b"\x7f\x00\x00\x01"  # fallback 127.0.0.1


def _checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    s = sum(struct.unpack("!%dH" % (len(data) // 2), data))
    s = (s >> 16) + (s & 0xFFFF)
    s += s >> 16
    return (~s) & 0xFFFF


def _build_ipv4(src: str, dst: str, proto: int, payload: bytes) -> bytes:
    total = 20 + len(payload)
    hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0x00, total, 0, 0x4000, 64, proto, 0,
        _ip_to_bytes(src), _ip_to_bytes(dst))
    chk = _checksum(hdr)
    hdr = hdr[:10] + struct.pack("!H", chk) + hdr[12:]
    return hdr + payload


def _build_tcp(sport: int, dport: int, flags: int, payload: bytes,
               seq: int = 1, ack: int = 0) -> bytes:
    # minimal 20-byte TCP header; checksum left 0 (fine for offline analysis;
    # Wireshark flags it only if checksum validation is switched on)
    return struct.pack("!HHIIBBHHH",
                       sport & 0xFFFF, dport & 0xFFFF,
                       (seq or 0) & 0xFFFFFFFF, (ack or 0) & 0xFFFFFFFF,
                       0x50, flags & 0xFF, 0xFFFF, 0, 0) + payload


def _build_udp(sport: int, dport: int, payload: bytes) -> bytes:
    length = 8 + len(payload)
    return struct.pack("!HHHH", sport & 0xFFFF, dport & 0xFFFF,
                       length, 0) + payload


def _build_eth(net: bytes) -> bytes:
    return (b"\x02\x00\x00\x00\x00\x02" + b"\x02\x00\x00\x00\x00\x01"
            + b"\x08\x00" + net)


def write_pcap(path: str, packets: List[Packet]) -> None:
    with open(path, "wb") as fh:
        # global header: magic, v2.4, tz=0, sigfigs=0, snaplen, linktype=EN10MB
        fh.write(struct.pack("!IHHIIII",
                             0xA1B2C3D4, 2, 4, 0, 0, 262144, 1))
        for p in packets:
            if p.proto == "tcp":
                l4 = _build_tcp(p.src_port, p.dst_port, p.tcp_flags, p.payload,
                                p.tcp_seq if p.tcp_seq is not None else 1,
                                p.tcp_ack if p.tcp_ack is not None else 0)
                net = _build_ipv4(p.src_ip, p.dst_ip, 6, l4)
            else:
                l4 = _build_udp(p.src_port, p.dst_port, p.payload)
                net = _build_ipv4(p.src_ip, p.dst_ip, 17, l4)
            frame = _build_eth(net)
            ts_us = int(round(p.ts * 1e6))
            ts_sec, ts_usec = divmod(ts_us, 1_000_000)
            fh.write(struct.pack("!IIII", ts_sec, ts_usec,
                                 len(frame), len(frame)))
            fh.write(frame)
