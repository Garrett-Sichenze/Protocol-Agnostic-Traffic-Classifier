"""
pcap_reader.py
==============
A dependency-free reader for classic libpcap (.pcap) and PcapNG (.pcapng)
capture files. No scapy, no dpkt, no tshark required -- just the stdlib.

It parses only down to the transport layer (Ethernet -> IP/IPv6 -> TCP/UDP)
and hands back `Packet` objects with the application payload left opaque.
That is deliberate: the classifier must work from observable features, so the
reader intentionally stops parsing at L4.

Supported link types: Ethernet (1), raw IPv4/IPv6 (101/228/229), Linux SLL
(113). Supported network: IPv4, IPv6 (no extension-header chasing beyond the
common case). Supported transport: TCP, UDP.

This is the path a real capture takes into the system:

    from pcap_reader import read_pcap
    packets = read_pcap("plc_capture.pcap")

Anything the reader cannot decode (ARP, non-IP, malformed) is skipped, with a
count returned so callers know how much was dropped.
"""

from __future__ import annotations

import struct
from typing import List, Tuple

from packet import Packet


# ---------------------------------------------------------------------------
# low-level header parsing
# ---------------------------------------------------------------------------

def _parse_ipv4(data: bytes) -> Tuple[str, str, int, bytes] | None:
    if len(data) < 20:
        return None
    ihl = (data[0] & 0x0F) * 4
    if ihl < 20 or len(data) < ihl:
        return None
    proto = data[9]
    # IP fragments: only the first fragment carries the L4 header. Later
    # fragments would be mis-read as TCP/UDP, so skip them.
    frag_off = struct.unpack("!H", data[6:8])[0] & 0x1FFF
    if frag_off != 0:
        return None
    src = ".".join(str(b) for b in data[12:16])
    dst = ".".join(str(b) for b in data[16:20])
    total_len = struct.unpack("!H", data[2:4])[0]
    # trust total_len when sane, else take the rest of the buffer
    payload = data[ihl:total_len] if 0 < total_len <= len(data) else data[ihl:]
    return src, dst, proto, payload


def _fmt_ipv6(addr: bytes) -> str:
    groups = struct.unpack("!8H", addr)
    return ":".join(f"{g:x}" for g in groups)


def _parse_ipv6(data: bytes) -> Tuple[str, str, int, bytes] | None:
    if len(data) < 40:
        return None
    next_hdr = data[6]
    src = _fmt_ipv6(data[8:24])
    dst = _fmt_ipv6(data[24:40])
    # Common case only: no extension-header walking. If the next header is not
    # TCP/UDP we simply report it and let the caller skip it.
    return src, dst, next_hdr, data[40:]


def _parse_tcp(data: bytes) -> Tuple[int, int, int, bytes] | None:
    if len(data) < 20:
        return None
    sport, dport = struct.unpack("!HH", data[0:4])
    data_off = (data[12] >> 4) * 4
    if data_off < 20 or len(data) < data_off:
        return None
    flags = data[13]
    seq, ack = struct.unpack("!II", data[4:12])
    return sport, dport, flags, data[data_off:], seq, ack


def _parse_udp(data: bytes) -> Tuple[int, int, int, bytes] | None:
    if len(data) < 8:
        return None
    sport, dport, length = struct.unpack("!HHH", data[0:6])
    payload = data[8:length] if 8 <= length <= len(data) else data[8:]
    return sport, dport, 0, payload, None, None


def _parse_l3_l4(net: bytes, ethertype: int) -> Tuple | None:
    """Given a network-layer buffer, return 5-tuple + flags + payload."""
    if ethertype == 0x0800:          # IPv4
        ip = _parse_ipv4(net)
    elif ethertype == 0x86DD:        # IPv6
        ip = _parse_ipv6(net)
    else:
        return None
    if ip is None:
        return None
    src, dst, proto, l4 = ip

    if proto == 6:                   # TCP
        t = _parse_tcp(l4)
        if t is None:
            return None
        sport, dport, flags, payload, seq, ack = t
        return src, dst, sport, dport, "tcp", flags, payload, seq, ack
    if proto == 17:                  # UDP
        u = _parse_udp(l4)
        if u is None:
            return None
        sport, dport, flags, payload, seq, ack = u
        return src, dst, sport, dport, "udp", flags, payload, seq, ack
    return None


def _strip_link(frame: bytes, linktype: int) -> Tuple[bytes, int] | None:
    """Remove the link layer, returning (network_bytes, ethertype)."""
    if linktype == 1:                # Ethernet
        if len(frame) < 14:
            return None
        ethertype = struct.unpack("!H", frame[12:14])[0]
        off = 14
        # single 802.1Q VLAN tag
        if ethertype == 0x8100 and len(frame) >= 18:
            ethertype = struct.unpack("!H", frame[16:18])[0]
            off = 18
        return frame[off:], ethertype
    if linktype in (101,):           # raw IP (guess by version nibble)
        if not frame:
            return None
        ver = frame[0] >> 4
        return frame, 0x0800 if ver == 4 else 0x86DD if ver == 6 else 0
    if linktype in (228,):           # raw IPv4
        return frame, 0x0800
    if linktype in (229,):           # raw IPv6
        return frame, 0x86DD
    if linktype == 113:              # Linux cooked (SLL)
        if len(frame) < 16:
            return None
        ethertype = struct.unpack("!H", frame[14:16])[0]
        return frame[16:], ethertype
    return None


# ---------------------------------------------------------------------------
# classic pcap
# ---------------------------------------------------------------------------

def _read_classic_pcap(raw: bytes) -> Tuple[List[Packet], int]:
    magic = raw[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4"):
        nano = False
    elif magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
        nano = True
    else:
        raise ValueError("not a classic pcap file")

    little = raw[0] in (0xD4, 0x4D)
    endian = "<" if little else ">"
    linktype = struct.unpack(endian + "I", raw[20:24])[0]
    tsdiv = 1e9 if nano else 1e6

    packets: List[Packet] = []
    skipped = 0
    off = 24
    n = len(raw)
    while off + 16 <= n:
        ts_sec, ts_frac, cap_len, orig_len = struct.unpack(
            endian + "IIII", raw[off:off + 16])
        off += 16
        if off + cap_len > n:
            break
        frame = raw[off:off + cap_len]
        off += cap_len
        ts = ts_sec + ts_frac / tsdiv

        stripped = _strip_link(frame, linktype)
        if stripped is None:
            skipped += 1
            continue
        net, ethertype = stripped
        parsed = _parse_l3_l4(net, ethertype)
        if parsed is None:
            skipped += 1
            continue
        src, dst, sport, dport, proto, flags, payload, seq, ack = parsed
        packets.append(Packet(
            ts=ts, src_ip=src, dst_ip=dst, src_port=sport, dst_port=dport,
            proto=proto, payload=payload, wire_len=orig_len, tcp_flags=flags,
            tcp_seq=seq, tcp_ack=ack,
        ))
    return packets, skipped


# ---------------------------------------------------------------------------
# pcapng (minimal: SHB, IDB, EPB/SPB)
# ---------------------------------------------------------------------------

def _read_pcapng(raw: bytes) -> Tuple[List[Packet], int]:
    packets: List[Packet] = []
    skipped = 0
    off = 0
    n = len(raw)
    endian = "<"
    linktypes: List[int] = []
    tsresol = 1e6

    while off + 12 <= n:
        block_type = struct.unpack(endian + "I", raw[off:off + 4])[0]
        if block_type == 0x0A0D0D0A:  # Section Header Block -> sets endianness
            bom = raw[off + 8:off + 12]
            endian = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
        block_len = struct.unpack(endian + "I", raw[off + 4:off + 8])[0]
        if block_len < 12 or off + block_len > n:
            break
        body = raw[off + 8:off + block_len - 4]

        if block_type == 0x00000001:      # Interface Description Block
            lt = struct.unpack(endian + "H", body[0:2])[0]
            linktypes.append(lt)
        elif block_type == 0x00000006:    # Enhanced Packet Block
            iface, th, tl, cap_len, orig_len = struct.unpack(
                endian + "IIIII", body[0:20])
            frame = body[20:20 + cap_len]
            ts_raw = (th << 32) | tl
            ts = ts_raw / tsresol
            lt = linktypes[iface] if iface < len(linktypes) else 1
            stripped = _strip_link(frame, lt)
            if stripped is None:
                skipped += 1
            else:
                net, ethertype = stripped
                parsed = _parse_l3_l4(net, ethertype)
                if parsed is None:
                    skipped += 1
                else:
                    s, d, sp, dp, pr, fl, pl, sq, ak = parsed
                    packets.append(Packet(
                        ts=ts, src_ip=s, dst_ip=d, src_port=sp, dst_port=dp,
                        proto=pr, payload=pl, wire_len=orig_len, tcp_flags=fl,
                        tcp_seq=sq, tcp_ack=ak))
        elif block_type == 0x00000003:    # Simple Packet Block
            orig_len = struct.unpack(endian + "I", body[0:4])[0]
            frame = body[4:4 + orig_len]
            lt = linktypes[0] if linktypes else 1
            stripped = _strip_link(frame, lt)
            if stripped is None:
                skipped += 1
            else:
                net, ethertype = stripped
                parsed = _parse_l3_l4(net, ethertype)
                if parsed is None:
                    skipped += 1
                else:
                    s, d, sp, dp, pr, fl, pl, sq, ak = parsed
                    packets.append(Packet(
                        ts=0.0, src_ip=s, dst_ip=d, src_port=sp, dst_port=dp,
                        proto=pr, payload=pl, wire_len=orig_len, tcp_flags=fl,
                        tcp_seq=sq, tcp_ack=ak))
        off += block_len
    return packets, skipped


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def read_pcap(path: str) -> List[Packet]:
    """Read a .pcap or .pcapng file into a list of Packet objects."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 4:
        return []
    if raw[:4] == b"\x0a\x0d\x0d\x0a":
        pkts, _ = _read_pcapng(raw)
    else:
        pkts, _ = _read_classic_pcap(raw)
    return pkts


def read_pcap_verbose(path: str) -> Tuple[List[Packet], int]:
    """Same as read_pcap but also returns how many frames were skipped."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 4:
        return [], 0
    if raw[:4] == b"\x0a\x0d\x0d\x0a":
        return _read_pcapng(raw)
    return _read_classic_pcap(raw)
