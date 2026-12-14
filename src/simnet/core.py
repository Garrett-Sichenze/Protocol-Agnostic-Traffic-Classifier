"""
simnet/core.py
==============
Transport-layer emulation for the traffic simulator.

Vendor modules describe a conversation as a sequence of APPLICATION messages
("client sends this 812-byte PDU labelled logic_download"). This module turns
that into the packets a capture point actually sees:

  * TCP 3-way handshake and FIN teardown (no payload -> unlabelled)
  * MSS segmentation: a PDU larger than the MSS becomes several segments,
    each carrying the PDU's label
  * delayed ACKs: a receiver that has nothing to send back emits a pure ACK
    after ~40-200 ms, or immediately after every second full segment
  * piggy-backed ACKs when a response follows quickly (no pure ACK then)
  * occasional retransmissions (duplicate segment after an RTO)
  * UDP datagrams (no handshake, no ACKs)

Getting this right matters for the evaluation: real captures are full of
payload-less ACKs and split PDUs, and a classifier evaluated on clean
one-packet-per-message traffic would look better than it is.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from packet import Packet

TCP_SYN, TCP_ACK, TCP_PSH, TCP_FIN = 0x02, 0x10, 0x08, 0x01
ETH_IP_TCP = 54     # 14 Ethernet + 20 IPv4 + 20 TCP
ETH_IP_UDP = 42     # 14 Ethernet + 20 IPv4 + 8 UDP

CLIENT, SERVER = 1, -1


class Conversation:
    """One bidirectional transport conversation between a client and server.

    Time only moves forward through `send()` (serialization) and `wait()`.
    All emitted packets are collected in `self.packets` (not necessarily in
    time order: delayed ACKs are back-filled; callers sort at the end).
    """

    def __init__(self, rng: random.Random, vendor: str, scenario: str,
                 proto: str, client: Tuple[str, int], server: Tuple[str, int],
                 t0: float, rtt: float = 0.0006, mss: int = 1460,
                 retrans_prob: float = 0.002, ack_delay: float = 0.04,
                 link_bps: float = 100e6):
        self.rng = rng
        self.vendor = vendor
        self.scenario = scenario
        self.proto = proto
        self.ep = {CLIENT: client, SERVER: server}
        self.t = t0
        self.rtt = rtt
        self.mss = mss
        self.retrans_prob = retrans_prob
        self.ack_delay = ack_delay
        self.link_bps = link_bps
        self.packets: List[Packet] = []
        self.seq = {CLIENT: rng.getrandbits(32), SERVER: rng.getrandbits(32)}
        # segments each endpoint has RECEIVED but not yet acknowledged
        self._unacked = {CLIENT: 0, SERVER: 0}
        self._pending_since = {CLIENT: None, SERVER: None}

    # ------------------------------------------------------------------ util
    def _emit(self, direction: int, payload: bytes, flags: int,
              label: Optional[str], ts: float) -> Packet:
        src, dst = self.ep[direction], self.ep[-direction]
        hdr = ETH_IP_TCP if self.proto == "tcp" else ETH_IP_UDP
        p = Packet(ts=ts, src_ip=src[0], dst_ip=dst[0], src_port=src[1],
                   dst_port=dst[1], proto=self.proto, payload=payload,
                   wire_len=hdr + len(payload),
                   tcp_flags=flags if self.proto == "tcp" else 0,
                   vendor=self.vendor, label=label if payload else None,
                   scenario=self.scenario)
        if self.proto == "tcp":
            p.tcp_seq = self.seq[direction]
            p.tcp_ack = self.seq[-direction]
            adv = len(payload) + (1 if flags & (TCP_SYN | TCP_FIN) else 0)
            self.seq[direction] = (self.seq[direction] + adv) & 0xFFFFFFFF
        self.packets.append(p)
        return p

    def _flush_delayed_acks(self, until: float) -> None:
        """Emit pure ACKs whose delayed-ACK timer expires before `until`."""
        if self.proto != "tcp":
            return
        for d in (CLIENT, SERVER):
            since = self._pending_since[d]
            if self._unacked[d] > 0 and since is not None:
                fire = since + self.ack_delay
                if fire <= until:
                    self._emit(d, b"", TCP_ACK, None, fire)
                    self._unacked[d] = 0
                    self._pending_since[d] = None

    # ------------------------------------------------------------- lifecycle
    def open(self) -> None:
        """TCP 3-way handshake (no-op for UDP)."""
        if self.proto != "tcp":
            return
        half = self.rtt / 2
        self._emit(CLIENT, b"", TCP_SYN, None, self.t)
        self.t += self.rtt
        self._emit(SERVER, b"", TCP_SYN | TCP_ACK, None, self.t)
        self.t += half * self.rng.uniform(0.05, 0.3)
        self._emit(CLIENT, b"", TCP_ACK, None, self.t)
        self.t += self.rng.uniform(0.0005, 0.004)

    def close(self) -> None:
        if self.proto != "tcp":
            return
        self._flush_delayed_acks(self.t)
        self._emit(CLIENT, b"", TCP_FIN | TCP_ACK, None, self.t)
        self.t += self.rtt
        self._emit(SERVER, b"", TCP_FIN | TCP_ACK, None, self.t)
        self.t += self.rtt * 0.2
        self._emit(CLIENT, b"", TCP_ACK, None, self.t)

    # ------------------------------------------------------------------ data
    def send(self, direction: int, pdu: bytes, label: str) -> None:
        """Send one application PDU from `direction`'s endpoint, now."""
        self._flush_delayed_acks(self.t)
        if self.proto == "udp":
            self._emit(direction, pdu[:1472], 0, label, self.t)
            self.t += (len(pdu) + ETH_IP_UDP) * 8 / self.link_bps
            return

        # sending data piggy-backs any ACK this endpoint owed
        self._unacked[direction] = 0
        self._pending_since[direction] = None

        chunks = [pdu[i:i + self.mss] for i in range(0, len(pdu), self.mss)]
        receiver = -direction
        for k, chunk in enumerate(chunks):
            last = (k == len(chunks) - 1)
            flags = TCP_ACK | (TCP_PSH if last else 0)
            seq_before = self.seq[direction]
            self._emit(direction, chunk, flags, label, self.t)
            self.t += (len(chunk) + ETH_IP_TCP) * 8 / self.link_bps
            self.t += self.rng.uniform(5e-6, 40e-6)

            # occasional retransmission of this segment
            if self.rng.random() < self.retrans_prob:
                rto = self.rng.uniform(0.2, 0.3)
                dup = Packet(ts=self.t + rto, src_ip=self.ep[direction][0],
                             dst_ip=self.ep[receiver][0],
                             src_port=self.ep[direction][1],
                             dst_port=self.ep[receiver][1], proto="tcp",
                             payload=chunk, wire_len=ETH_IP_TCP + len(chunk),
                             tcp_flags=flags, tcp_seq=seq_before,
                             tcp_ack=self.seq[receiver], vendor=self.vendor,
                             label=label, scenario=self.scenario)
                self.packets.append(dup)

            # receiver ACK behaviour: immediate ACK every 2nd segment
            self._unacked[receiver] += 1
            if self._pending_since[receiver] is None:
                self._pending_since[receiver] = self.t
            if self._unacked[receiver] >= 2:
                self._emit(receiver, b"", TCP_ACK, None,
                           self.t + self.rng.uniform(2e-5, 1.5e-4))
                self._unacked[receiver] = 0
                self._pending_since[receiver] = None

    def wait(self, dt: float) -> None:
        """Let `dt` seconds pass (delayed ACK timers may fire)."""
        dt = max(0.0, dt)
        self._flush_delayed_acks(self.t + dt)
        self.t += dt

    # ------------------------------------------------------------- patterns
    def exchange(self, req: bytes, resp: Optional[bytes], label: str,
                 proc: float, resp_label: Optional[str] = None) -> None:
        """Client request -> server processing -> server response.

        Timing is as seen from a capture point near the client: the response
        appears one RTT plus the server's processing time after the request.
        """
        self.send(CLIENT, req, label)
        if resp is None:
            return
        self.wait(self.rtt + max(0.0, proc))
        self.send(SERVER, resp, resp_label or label)

    def server_exchange(self, req: bytes, resp: Optional[bytes], label: str,
                        proc: float, resp_label: Optional[str] = None) -> None:
        """Server-initiated request -> client response (e.g. S7 download
        blocks requested by the PLC, DNP3 unsolicited + confirm)."""
        self.send(SERVER, req, label)
        if resp is None:
            return
        self.wait(self.rtt + max(0.0, proc))
        self.send(CLIENT, resp, resp_label or label)


def jitter(rng: random.Random, base: float, rel: float) -> float:
    """base * (1 +/- rel), gaussian, never negative."""
    return max(0.0, rng.gauss(base, base * rel))
