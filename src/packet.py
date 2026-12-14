"""
packet.py
=========
Canonical, protocol-neutral representation of one captured packet.

Everything downstream (sessionizer, feature extractor, model, labelling rules)
speaks in terms of this object. A packet read from a real .pcap and a packet
produced by the simulator look identical here, so the same pipeline runs on
both without changes.

Design rule: the CLASSIFIER never parses anything above the transport header.
The application payload is kept as opaque bytes, and the classifier only sees
observable properties of it (length, byte statistics, timing, context).
The separate labelling rules in `labelers/` are allowed to parse protocols,
because their job is to produce ground truth, not to classify.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# Semantic message classes. These are vendor-INDEPENDENT: every industrial
# control protocol has to do these jobs, each with different bytes on the wire.
MESSAGE_TYPES = [
    "session_setup",   # session management: connect, identify, keep-alive, release
    "authentication",  # login, password, challenge/response, access-right acquire
    "logic_download",  # program / control-logic / config block transfer + its
                       # mode changes (stop/run) and commit
    "polling",         # cyclic scan-time reads of tags / registers / event classes
    "io_transfer",     # process data movement: writes, control outputs, implicit
                       # cyclic I/O, unsolicited data reports
]

MESSAGE_TYPE_INDEX = {name: i for i, name in enumerate(MESSAGE_TYPES)}

# Packets that carry no application payload (pure TCP ACK / SYN / FIN) are not
# application messages, so they get no message type. They are still used as
# context (timing / direction), but never scored.
NO_LABEL = None


@dataclass
class Packet:
    """One transport-layer segment / datagram."""

    # --- capture metadata ---
    ts: float                 # capture timestamp, seconds
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: str                # "tcp" / "udp"

    # --- payload (opaque to the classifier) ---
    payload: bytes = b""      # application-layer bytes only
    wire_len: int = 0         # full on-wire frame length

    # --- transport fields: protocol-agnostic and cheap to read ---
    tcp_flags: int = 0        # raw TCP flag bits (0 for UDP)
    tcp_seq: Optional[int] = None
    tcp_ack: Optional[int] = None

    # --- ground truth / bookkeeping (evaluation only, never a feature) ---
    vendor: Optional[str] = None
    label: Optional[str] = None
    scenario: Optional[str] = None   # id of the simulated scenario it came from

    # --- filled in by the sessionizer ---
    flow_id: Optional[str] = None
    direction: Optional[int] = None  # +1 client->server, -1 server->client
    seq_in_session: Optional[int] = None

    def payload_len(self) -> int:
        return len(self.payload)

    def is_message(self) -> bool:
        """True if the packet carries application payload."""
        return len(self.payload) > 0
