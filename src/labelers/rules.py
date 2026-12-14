"""
labelers/rules.py
=================
Per-vendor labelling rules: protocol operation -> semantic message type.

Each class below is a compact rule table for one protocol family. These are
the "rules for application to different vendors". They are written from the
public protocol structure (as decoded by e.g. Wireshark dissectors), not from
the simulator, and they are used to:

  * produce ground truth for REAL captures of known protocols, so the
    agnostic model can be trained / evaluated on real traffic;
  * independently cross-check the simulator's labels (tests/).

Adding a vendor means adding one class with `matches`, `frame_len` and
`classify`. The classifier itself needs NO change. That separation is the
point: rules are per-vendor and labelling-time only, the model is universal.
"""

from __future__ import annotations

import struct
from typing import List, Optional

from labelers.base import PDU, PairingState, ProtocolRules

SETUP, AUTH, DL, POLL, IO = ("session_setup", "authentication",
                             "logic_download", "polling", "io_transfer")


def _server_port(session) -> int:
    for p in session:
        if p.direction == 1:
            return p.dst_port
    return session[0].dst_port


def _uses_port(session, port: int) -> bool:
    p = session[0]
    return port in (p.src_port, p.dst_port)


# ---------------------------------------------------------------------------
# Siemens S7comm (TPKT / COTP / S7)
# ---------------------------------------------------------------------------
class S7Rules(ProtocolRules):
    name = "s7comm"
    # S7 job / ack_data function codes
    FUNC = {0xF0: SETUP, 0x04: POLL, 0x05: IO,
            0x1A: DL, 0x1B: DL, 0x1C: DL,            # request / block / end download
            0x1D: DL, 0x1E: DL, 0x1F: DL,            # upload (logic transfer)
            0x29: DL}                                # PLC stop (pre-download)
    # userdata function groups (low nibble of type/group byte)
    UD_GROUP = {0x4: SETUP,    # CPU functions (SZL identification)
                0x5: AUTH,     # security (PLC password)
                0x2: POLL,     # cyclic data subscriptions
                0x7: SETUP,    # time functions
                0x1: DL,       # programmer commands
                0x3: DL}       # block functions

    def matches(self, s):
        return any(p.payload[:2] == b"\x03\x00" for p in s if p.payload)

    def frame_len(self, buf, off):
        if len(buf) < 4 or buf[0] != 3 or buf[1] != 0:
            return None
        n = struct.unpack("!H", buf[2:4])[0]
        return n if n >= 7 else None

    def classify(self, pdus):
        st = PairingState()
        for u in pdus:
            d = u.data
            if len(d) < 7:
                u.label = SETUP
                continue
            cotp_type = d[5] & 0xF0
            if cotp_type in (0xE0, 0xD0, 0x80, 0xC0):      # CR / CC / DR / DC
                u.label = SETUP
                continue
            s7 = d[7:]
            if len(s7) < 10 or s7[0] != 0x32:
                u.label = SETUP
                continue
            rosctr = s7[1]
            ref = struct.unpack("!H", s7[4:6])[0]
            hdr = 12 if rosctr in (2, 3) else 10
            param = s7[hdr:]
            if rosctr in (2, 3) and ref in st.by_key:   # ack / ack_data
                u.label = st.get(ref)
                continue
            if rosctr == 7 and len(param) > 5 and param[5] & 0xF0 == 0x80 \
                    and ref in st.by_key:                 # userdata response
                u.label = st.get(ref)
                continue
            if rosctr == 7:                                # userdata
                grp = param[5] & 0x0F if len(param) > 5 else 0
                u.label = self.UD_GROUP.get(grp, SETUP)
                st.put(ref, u.label)
            elif param:
                f = param[0]
                if f == 0x28:                              # PI service
                    u.label = DL if (b"_INSE" in param or b"_DELE" in param
                                     or b"P_PROGRAM" in param) else IO
                else:
                    u.label = self.FUNC.get(f, IO)
                if rosctr == 1:
                    st.put(ref, u.label)
            else:
                u.label = SETUP


# ---------------------------------------------------------------------------
# Modbus/TCP incl. Schneider UMAS (FC 0x5A)
# ---------------------------------------------------------------------------
class ModbusRules(ProtocolRules):
    name = "modbus_umas"
    FC = {1: POLL, 2: POLL, 3: POLL, 4: POLL, 0x18: POLL,
          0x64: POLL,                      # Schneider scattered register read
          5: IO, 6: IO, 15: IO, 16: IO, 22: IO, 23: IO,
          43: SETUP,                       # read device identification
          8: SETUP}                        # diagnostics
    # UMAS sub-functions. Names follow public reverse-engineering write-ups
    # (lirasenlared "The Unity (UMAS) protocol" parts I-V; Kaspersky ICS CERT
    # 2022). The second block (UMAS_OBSERVED) holds codes with NO public name
    # that occur in real captures (CS480 142728_162728.pcapng); their labels
    # come from how they behave there, see UMAS_OBSERVED. Codes in neither
    # table are reported as unknown, never guessed.
    UMAS = {0x01: SETUP,            # INIT_COMM
            0x02: SETUP,            # READ_ID
            0x03: SETUP,            # READ_PROJECT_INFO
            0x04: POLL,             # READ_PLC_INFO / GetPlcStatus (polled ~0.3 s)
            0x06: SETUP,            # READ_CARD_INFO
            0x0A: SETUP,            # REPEAT (echo)
            0x10: AUTH,             # TAKE_PLC_RESERVATION
            0x11: SETUP,            # RELEASE_PLC_RESERVATION
            0x12: SETUP,            # KEEP_ALIVE
            0x20: POLL,             # READ_MEMORY_BLOCK
            0x22: POLL,             # READ_VARIABLES
            0x23: IO,               # WRITE_VARIABLES
            0x24: POLL,             # READ_COILS_REGISTERS
            0x25: IO,               # WRITE_COILS_REGISTERS
            0x26: SETUP,            # ENABLE/DISABLE DATA DICTIONARY
            0x30: DL, 0x31: DL, 0x32: DL,   # INITIALIZE_UPLOAD / UPLOAD_BLOCK / END (PC -> PLC)
            0x33: DL, 0x34: DL, 0x35: DL,   # strategy download (PLC -> PC: logic READ OUT)
            0x39: SETUP,            # READ_ETH_MASTER_DATA
            0x40: DL, 0x41: DL,     # START_PLC / STOP_PLC
            0x50: POLL,             # MONITOR_PLC
            0x58: SETUP,            # CHECK_PLC (diagnostics)
            0x6E: AUTH,             # simulator assumption (nonce exchange), unverified
            0x70: POLL,             # READ_IO_OBJECT
            0x71: IO,               # WRITE_IO_OBJECT
            0x73: POLL}             # GET_STATUS_MODULE

    # No public name; label from observed behaviour (CS480 capture):
    UMAS_OBSERVED = {
        0x28: POLL,   # memory read: [offset u16][block][0x07][len u16] -> [len][len bytes]
        0x29: IO,     # memory write, same addressing + data; empty OK reply.
                      #   While the PLC is stopped it is a program transfer -> DL (see below)
        0x36: DL,     # sent after 0x81 while the PLC is stopped
        0x42: DL,     # sent after 0x36, just before release, PLC still stopped
        0x6D: AUTH,   # 5-byte request (0x08 + 4 bytes) right after the reservation,
                      #   before STOP; refused (0xFD) every time it was seen
        0x72: SETUP,  # once per connection in the post-reservation setup burst
        0x74: POLL,   # periodic (every 500 ms) in a monitoring session with 0x24/0x04
        0x80: DL,     # opens the stopped-PLC memory write
        0x81: DL,     # closes it; reply carries 4 bytes (checksum-like)
    }
    # Writes inside a STOP ... START window are a program transfer.
    WRITES_WHEN_STOPPED = {0x29: DL, 0x23: DL, 0x25: DL, 0x71: DL}

    @classmethod
    def umas_label(cls, sub: int, stopped: bool = False) -> str:
        if stopped and sub in cls.WRITES_WHEN_STOPPED:
            return cls.WRITES_WHEN_STOPPED[sub]
        return cls.UMAS.get(sub) or cls.UMAS_OBSERVED.get(sub) or "unknown"

    def matches(self, s):
        return _uses_port(s, 502)

    def frame_len(self, buf, off):
        if len(buf) < 8 or buf[2:4] != b"\x00\x00":
            return None
        n = struct.unpack("!H", buf[4:6])[0]
        if not 2 <= n <= 254:                # MBAP length: unit id + PDU
            return None
        return 6 + n

    def classify(self, pdus):
        st = PairingState()
        stopped = False            # this session sent STOP_PLC and no START_PLC yet
        for u in pdus:
            d = u.data
            if len(d) < 8:
                u.label = st.last or POLL
                continue
            tid, fc = d[0:2], d[7] & 0x7F
            if u.direction == 1:
                if fc == 0x5A and len(d) >= 10:
                    sub = d[9]
                    lab = self.umas_label(sub, stopped)
                    if sub == 0x41:
                        stopped = True
                    elif sub == 0x40:
                        stopped = False
                else:
                    lab = self.FC.get(fc, IO)
                u.label = lab
                st.put(tid, lab)
            else:
                u.label = st.get(tid)


# ---------------------------------------------------------------------------
# EtherNet/IP + CIP (TCP/44818, UDP/2222)
# ---------------------------------------------------------------------------
class ENIPRules(ProtocolRules):
    name = "enip_cip"
    ENCAP_SETUP = {0x0004, 0x0063, 0x0064, 0x0065, 0x0066}   # list svc/id/if, reg, unreg
    PROGRAM_CLASSES = {0x6C, 0xAC, 0x8E}     # program transfer / controller mode
    SVC = {0x4C: POLL, 0x52: POLL, 0x0A: POLL, 0x0E: POLL, 0x01: POLL, 0x03: POLL,
           0x4D: IO, 0x53: IO, 0x4E: IO, 0x10: IO, 0x02: IO,
           0x54: SETUP, 0x5B: SETUP}

    def matches(self, s):
        return _uses_port(s, 44818)

    KNOWN_CMDS = {0x0004, 0x0063, 0x0064, 0x0065, 0x0066, 0x006F, 0x0070,
                  0x0072, 0x0073}

    def frame_len(self, buf, off):
        if len(buf) < 24:
            return None
        cmd = struct.unpack("<H", buf[0:2])[0]
        if cmd not in self.KNOWN_CMDS or buf[8:12] != b"\x00\x00\x00\x00":
            return None                      # status must be 0 in practice
        return 24 + struct.unpack("<H", buf[2:4])[0]

    @staticmethod
    def _cip(d: bytes):
        """Return (service, path_bytes) of the CIP message in an encap PDU."""
        cmd = struct.unpack("<H", d[0:2])[0]
        cpf = d[24 + 6:]                       # skip interface handle + timeout
        if len(cpf) < 2:
            return None, b""
        n = struct.unpack("<H", cpf[0:2])[0]
        off = 2
        data = b""
        for _ in range(n):
            if off + 4 > len(cpf):
                break
            typ, ln = struct.unpack("<HH", cpf[off:off + 4])
            if typ in (0xB2, 0xB1):
                data = cpf[off + 4:off + 4 + ln]
                if typ == 0xB1:
                    data = data[2:]            # connected sequence count
            off += 4 + ln
        if len(data) < 2:
            return None, b""
        svc = data[0]
        psz = data[1] * 2
        return svc, data[2:2 + psz]

    def classify(self, pdus):
        st = PairingState()
        for u in pdus:
            d = u.data
            if len(d) < 24:
                u.label = st.last or POLL
                continue
            cmd = struct.unpack("<H", d[0:2])[0]
            if cmd in self.ENCAP_SETUP:
                u.label = SETUP
                continue
            svc, path = self._cip(d)
            if svc is None:
                u.label = st.last or POLL
                continue
            if svc & 0x80:                     # reply: inherit request
                u.label = st.get(svc & 0x7F)
                continue
            cls = path[1] if len(path) >= 2 and path[0] == 0x20 else None
            if cls in self.PROGRAM_CLASSES:
                lab = DL
            else:
                lab = self.SVC.get(svc, IO)
            u.label = lab
            st.put(svc, lab)


class ENIPImplicitRules(ProtocolRules):
    name = "enip_implicit_io"
    datagram = True

    def matches(self, s):
        return s[0].proto == "udp" and _uses_port(s, 2222)

    def frame_len(self, buf, off):
        return len(buf)

    def classify(self, pdus):
        for u in pdus:
            u.label = IO


# ---------------------------------------------------------------------------
# DNP3 (TCP/20000)
# ---------------------------------------------------------------------------
class DNP3Rules(ProtocolRules):
    name = "dnp3"
    FC_REQ = {0x00: None,              # confirm: inherits what it confirms
              0x01: POLL,              # read (refined by object group below)
              0x02: IO,                # write (refined)
              0x03: IO, 0x04: IO, 0x05: IO, 0x06: IO,     # select/operate
              0x0D: DL, 0x0E: DL,      # cold / warm restart (activate config)
              0x10: IO, 0x11: IO,      # freeze
              0x14: SETUP, 0x15: SETUP,   # enable / disable unsolicited
              0x17: SETUP,             # delay measurement
              0x19: DL, 0x1A: DL, 0x1B: DL, 0x1C: DL, 0x1D: DL,   # file ops
              0x20: AUTH, 0x21: AUTH}  # auth request / auth request no-ack

    def matches(self, s):
        # Most frames must start with the 05 64 start bytes. "Any packet" was
        # too loose: a Modbus transaction id of 0x0564 matched it, and the
        # whole Modbus session was then labelled with the DNP3 rules.
        pl = [p.payload[:2] for p in s if p.payload]
        return bool(pl) and sum(x == b"\x05\x64" for x in pl) >= 0.5 * len(pl)

    def frame_len(self, buf, off):
        if len(buf) < 3 or buf[0:2] != b"\x05\x64" or buf[2] < 5:
            return None
        user = buf[2] - 5
        return 10 + user + 2 * ((user + 15) // 16)

    @staticmethod
    def _user_data(d: bytes) -> bytes:
        out = b""
        body = d[10:]
        while body:
            blk = body[:18]
            out += blk[:-2] if len(blk) > 2 else b""
            body = body[18:]
        return out

    def _label_apdu(self, direction, apdu, st):
        if len(apdu) < 2:
            return st.last or POLL
        ac, fc = apdu[0], apdu[1]
        seq = ac & 0x0F
        if direction == 1:                     # master request
            if fc == 0x00:
                return st.get(("conf", seq), st.last or POLL)
            lab = self.FC_REQ.get(fc, IO)
            objs = apdu[2:]
            grp = objs[0] if objs else None
            if fc == 0x01 and grp == 0x00:
                lab = SETUP                    # device attributes
            if fc == 0x02:
                if grp == 0x50:
                    lab = SETUP                # clear restart IIN
                elif grp == 0x46:
                    lab = DL                   # file transfer block
            if fc not in (0x20, 0x21):
                # an SA reply shares the critical request's sequence number;
                # keep pairing the eventual response with the critical request
                st.put(("req", seq), lab)
            return lab
        # outstation
        if fc == 0x83:
            return AUTH
        if fc == 0x82:                         # unsolicited
            st.put(("conf", seq), IO)
            return IO
        lab = st.get(("req", seq), st.last or POLL)
        if ac & 0x20:                          # CON bit: master will confirm
            st.put(("conf", seq), lab)
        return lab

    def classify(self, pdus):
        st = PairingState()
        pending = {1: [], -1: []}              # link frames of an open APDU
        frag = {1: b"", -1: b""}
        for u in pdus:
            d = u.data
            if len(d) < 10:
                u.label = st.last or POLL
                continue
            ud = self._user_data(d)
            if not ud:                         # link-layer only frame
                u.label = SETUP
                continue
            th = ud[0]
            if th & 0x40:                      # FIR
                frag[u.direction] = b""
                pending[u.direction] = []
            frag[u.direction] += ud[1:]
            pending[u.direction].append(u)
            if th & 0x80:                      # FIN: APDU complete
                lab = self._label_apdu(u.direction, frag[u.direction], st)
                for f in pending[u.direction]:
                    f.label = lab
                pending[u.direction] = []
                frag[u.direction] = b""
        for d_ in pending.values():            # truncated at capture end
            for f in d_:
                f.label = f.label or st.last or POLL


# ---------------------------------------------------------------------------
# Omron FINS (UDP/9600)
# ---------------------------------------------------------------------------
class FINSRules(ProtocolRules):
    name = "omron_fins"
    datagram = True
    CMD = {0x0101: POLL, 0x0104: POLL, 0x0501: SETUP, 0x0601: SETUP,
           0x0102: IO, 0x0103: IO, 0x0105: IO,
           0x0306: DL, 0x0307: DL, 0x0308: DL,       # program area read/write/clear
           0x0401: DL, 0x0402: DL,                   # RUN / STOP
           0x0C01: AUTH, 0x0C02: AUTH, 0x0C03: SETUP,
           0x2201: DL, 0x2202: DL, 0x2203: DL}       # file ops

    def matches(self, s):
        return s[0].proto == "udp" and _uses_port(s, 9600)

    def frame_len(self, buf, off):
        return len(buf)

    def classify(self, pdus):
        for u in pdus:
            d = u.data
            if len(d) < 12:
                u.label = POLL
                continue
            u.label = self.CMD.get((d[10] << 8) | d[11], IO)


# ---------------------------------------------------------------------------
# Mitsubishi SLMP / MC protocol 3E binary
# ---------------------------------------------------------------------------
class SLMPRules(ProtocolRules):
    name = "slmp_3e"
    CMD = {0x0401: POLL, 0x0403: POLL, 0x0406: POLL,
           0x1401: IO, 0x1402: IO, 0x1406: IO,
           0x0101: SETUP, 0x0619: SETUP,
           0x1630: AUTH, 0x1631: AUTH,
           0x1001: DL, 0x1002: DL, 0x1003: DL, 0x1005: DL, 0x1006: DL,
           0x1827: DL, 0x1828: DL, 0x1829: DL, 0x182A: DL, 0x1820: DL, 0x1822: DL}

    def matches(self, s):
        return any(p.payload[:2] in (b"\x50\x00", b"\xd0\x00") for p in s if p.payload)

    def frame_len(self, buf, off):
        if len(buf) < 9 or buf[0:2] not in (b"\x50\x00", b"\xd0\x00"):
            return None
        return 9 + struct.unpack("<H", buf[7:9])[0]

    def classify(self, pdus):
        st = PairingState()
        for u in pdus:
            d = u.data
            if d[:2] == b"\x50\x00" and len(d) >= 15:
                lab = self.CMD.get(struct.unpack("<H", d[11:13])[0], IO)
                u.label = lab
                st.put("req", lab)
            else:
                u.label = st.get("req")


ALL_RULES: List[ProtocolRules] = [
    ENIPImplicitRules(), FINSRules(), DNP3Rules(), ModbusRules(), ENIPRules(),
    SLMPRules(), S7Rules(),
]


def rules_for(session) -> Optional[ProtocolRules]:
    for r in ALL_RULES:
        try:
            if r.matches(session):
                return r
        except Exception:
            continue
    return None
