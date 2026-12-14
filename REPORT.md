# Protocol-Agnostic ICS Message-Type Classification: Report

## 1. Goal

Passively label every application message in industrial-control traffic with
its job:

| message type | what it covers |
|---|---|
| `session_setup` | session management: connect, identify, keep-alive, release |
| `authentication` | password, challenge/response, reservation, access-right acquire |
| `logic_download` | program / logic / configuration transfer and its STOP / RUN / commit |
| `polling` | cyclic scan-time reads of tags, registers or event classes |
| `io_transfer` | process-data movement: writes, control outputs, cyclic I/O, unsolicited reports |

It should do this **without parsing any vendor's protocol and without per-vendor
signatures**, using only observable characteristics (length, payload byte
statistics, timing, behavioural context) and a trained model. The contribution
is the packet → message-type mapping, and the test that matters is whether that
mapping works on a vendor the model has **never seen**.

## 2. Headline results

| evaluation | macro-F1 | accuracy |
|---|---|---|
| **Unseen vendor** (leave-one-vendor-out, 6 vendors, 3 independent datasets) | **0.63** (0.68 before the UMAS update, §2a) | 0.85 |
| Vendor-signature model (port + first header bytes), unseen vendor | 0.19 | – |
| Hand-written agnostic heuristics (no learning), unseen vendor | 0.45 | – |
| Majority class, unseen vendor | 0.17 | – |
| Seen vendors, unseen sessions (5-fold, grouped by scenario) | 0.98 | 0.99 |
| Full pcap path, unseen capture, scored against rule labels (seen vendors) | 0.999 | 0.9997 |

![per-vendor](artifacts/lovo_per_vendor.png)

There are two regimes:

* **The vendor is represented in training:** near-perfect (0.98–0.999). The agnostic
  features carry enough information to recover message type almost exactly.
* **The vendor is entirely new:** 0.68 macro-F1 and 86% accuracy, far above a
  signature approach (0.19) and above the best hand-written agnostic rules
  (0.45). With a single labelled session from the new vendor added to training,
  mean macro-F1 rises to 0.77, and with eight to 0.90 (§6.4).

## 2a. UMAS training-data update (December 2026)

The simulated Schneider traffic only produced 14 UMAS sub-functions, so the
model had never seen most of what the real CS480 capture contains (memory
reads 0x28, PLC status 0x04, register reads 0x24, the 36-zero-byte
reservations, stopped-PLC memory writes...). The simulator
(`simnet/vendors/modbus_umas.py`) now produces **all 39 sub-functions the rule
labeller knows**, through five new session types modelled on the capture:

| new session type | what it does | codes |
|---|---|---|
| `umas_monitor` | status + registers + 0x74 every 500 ms | 0x04, 0x24, 0x74, 0x72 |
| `memory_backup` | scheduled bursts of memory reads | 0x28 |
| `reservation_loop` | new TCP connection: reserve → read → release, ~28% refused | 0x10, 0x28, 0x11 |
| `stopped_write` | reserve, 0x6D (refused), STOP, 0x80, ~236-byte 0x29 writes, 0x81, 0x36, 0x42, START | 0x6D, 0x41, 0x80, 0x29, 0x81, 0x36, 0x42, 0x40 |
| `maintenance` | the documented codes CS480 doesn't contain | 0x06, 0x0A, 0x20, 0x25, 0x26, 0x33–0x35, 0x39, 0x50, 0x58, 0x70, 0x71, 0x73 |

Labels for the codes with no public name come from their behaviour in CS480
(`ModbusRules.UMAS_OBSERVED` in `labelers/rules.py`); writes sent while the
session has the PLC stopped are labelled `logic_download`. Byte layouts of
codes not in CS480 are approximate. `tests/test_umas_coverage.py` fails if
any code is missing from any training seed or if simulator and rules
disagree on a label. `python run.py umas-training-csv` writes the UMAS
training data and a per-code coverage table to `data/`.

A rule-labeller bug was also fixed: the DNP3 rules claimed any session with a
packet starting `05 64`, which a Modbus transaction id of 0x0564 matches, so
long Modbus sessions were labelled with DNP3 rules.

**Effect on the real CS480 capture** (`python umas_eval.py --pcap ...`;
reference = protocol rules, 123,528 UMAS packets):

| model | packets agreeing with rules | mean over sub-functions |
|---|---|---|
| before | 68.5% | 38.4% |
| after | **92.6%** | **64.0%** |

Biggest gains: reservations 0x10 0% → 99%, 0x74 0% → 97%, status 0x04
53% → 99%, registers 0x24 81% → 99%, 0x80 0% → 100%. Still weak: the
2-byte commands that occur a handful of times (STOP/START, 0x36, 0x81,
0x6D, READ_ID): from length, entropy and timing alone they look like a
keep-alive. The clustering pipeline names these correctly because it decodes
the sub-function.

**Effect on the unseen-vendor test (LOVO):** the other five vendors improve
slightly (DNP3 0.49 → 0.53, SLMP 0.64 → 0.67, ENIP 0.59 → 0.60), but held-out
Schneider drops from 0.85 to 0.46 macro-F1. That is the test getting harder,
not the model getting worse: the held-out UMAS data now includes behaviour no
other vendor shows, chiefly reservations that carry no password hash
(authentication F1 0.82 → 0.07). Other tables in this report predate the
update.

## 3. Correction to the earlier version

The first version of this project reported 0.98 macro-F1 on unseen vendors.
That number was not meaningful. Every simulated "vendor" used the same
message-type templates (identical size ranges, entropy generators, timing and
session order), so vendors differed only by header bytes, port and a timing
multiplier, and a held-out vendor was really just more of the same data. Other
problems were: setup/auth always sat at the session head (a position shortcut),
there were no pure TCP ACKs or MSS segmentation, and classes a vendor genuinely
lacks were scored as F1 = 0.

This version rebuilt the data and the evaluation so the test is meaningful
(next section). The new number, 0.68, is lower and far more credible.

## 4. System: the parts and what each does

```
 .pcap / .pcapng / simulator
          │
          ▼
 pcap_reader.py ──► sessionize.py ──► features.py ──► model.py ──► message type + confidence
 (L2–L4 only,       (flows, client/    (52 agnostic     (gradient boosting
  payload opaque)    server, order)     features)        + Viterbi smoothing)
                          │
                          └──► labelers/  (protocol-aware rules → ground truth; never model input)
```

| part | file(s) | function |
|---|---|---|
| Packet model | `src/packet.py` | One neutral packet record and the five message types. The payload is opaque bytes. |
| Capture reader | `src/pcap_reader.py` | Stdlib-only .pcap/.pcapng reader: Ethernet/VLAN/SLL/raw → IPv4/IPv6 → TCP/UDP. Stops at L4 by design. Skips non-first IP fragments. |
| Capture writer | `src/pcap_writer.py` | Writes packets as real libpcap files (inspectable in Wireshark). |
| Sessionizer | `src/sessionize.py` | Bidirectional flows, idle-gap splitting, client/server inference with no port lists: SYN → ephemeral-port asymmetry → first talker. Works on captures that start mid-connection. |
| **Feature extractor** | `src/features.py` | **The core.** 52 protocol-agnostic features per payload-bearing packet, in five families (§5). No field parsing, no ports, no transport identity. |
| **Classifier** | `src/model.py` | Regularised gradient-boosted trees with vendor-balanced weights, then Viterbi smoothing over each session with a class-transition matrix learned from training sessions. Save/load. |
| **Labelling rules** | `src/labelers/` | Per-vendor rule tables: protocol operation → message type for S7comm, Modbus/UMAS, EtherNet/IP+CIP (explicit and implicit), DNP3, FINS, SLMP. Includes TCP reassembly with retransmission handling and resync after capture loss. Used **only** to produce ground truth. |
| Simulator | `src/simnet/` | Multi-vendor traffic generator with protocol-faithful framing and per-vendor behaviour (§6.1). `core.py` emulates TCP (handshake, MSS segmentation, delayed ACKs, retransmits). |
| Augmentation | `src/augment.py` | Training-only time-scale and header-length randomisation. |
| Dataset assembly | `src/dataset.py` | Captures → aligned arrays (features, labels, sessions, signature-baseline features). |
| Deployment path | `src/pipeline.py` | Capture file → per-packet predictions (optionally next to the rule labels). |
| Experiments | `src/evaluate.py` | Every number in this report (E1–E7) → `artifacts/metrics.json`. |
| Figures | `src/plots.py` | All figures in `artifacts/`. |
| CLI | `src/run.py` | `evaluate`, `train`, `predict`, `label`, `dataset`, `demo`. |
| Tests | `tests/test_pipeline.py` | Lossless pcap round trip; **features invariant to any port/IP remapping**; rules ≈ simulator; direction inference without SYNs. |

### How the two halves fit the brief

The brief asks for "the rules (application to different vendors) or model".
This project ships both, with separate roles:

* **Rules** (`labelers/rules.py`) are per-vendor and protocol-aware. Each is a
  small table, for example S7 function `0x1B` → `logic_download`, UMAS `0x10` →
  `authentication`, DNP3 FC `0x82` → `io_transfer`. They turn a capture of a
  *known* protocol into labelled training data.
* **The model** is universal. It learns those labels from observable behaviour
  alone and is applied to vendors that have no rules. Adding a vendor's rule
  set only adds training data; the classifier itself doesn't change.

The rules were checked against the simulator's ground truth. They are written
from the protocol structure, independently of the generator, and agree on
99.93–100% of messages per vendor (E7). The residue is packets that cannot be
recovered after capture loss, which are left unlabelled.

## 5. Features (all protocol-agnostic)

| family | features | what it captures |
|---|---|---|
| Length | log length, small/bulk flags, **segment-train count and bytes**, position in train | the application PDU size, recovered across MSS segmentation without parsing |
| Content | entropy, high-nibble entropy, distinct/printable/zero ratios, longest run, byte σ, **zlib compressibility**, the same stats on the payload tail | compiled code vs register maps vs ASCII vs crypto material |
| Timing | Δt to previous/next message, request→response turnaround, window regularity, **template period, template period CV, template count, byte-similarity to the previous same-template message** | polling is the same message again and again at a steady rate; a download never repeats its bytes |
| Relative | length, Δt, turnaround and period relative to the session's own medians; length rank | scale-free versions (a 5 s DNP3 poll and a 100 ms Modbus poll both look "typical") |
| Context | direction, server-initiated, same-direction run, **paired request/response size ratio**, windowed client-byte fraction, bulk fraction, mean entropy/length, direction-switch rate, neighbour length/entropy, whether the capture saw the session start, message index, time in session | bulk one-way transfer, request/response rhythm, where in the conversation we are |

**Excluded on purpose.** Transport identity (TCP vs UDP) and pure-ACK counts
were tried and removed. In training, the only UDP traffic was EtherNet/IP
implicit I/O, so a model given `is_udp` labelled every Omron FINS (UDP) packet
`io_transfer`: macro-F1 0.01 on FINS. Removing these two lifted FINS to 0.65+
and the leave-one-vendor-out mean from 0.50 to 0.61 before the other
improvements. Features that encode the vendor's stack rather than the
message's job are shortcuts.

The test `test_features_ignore_ports_and_addresses` remaps every port and IP
address and asserts the feature matrix is unchanged bit-for-bit.

## 6. Experimental setup

### 6.1 Data: six vendors that genuinely differ

Public multi-vendor ICS captures with message-type ground truth are scarce,
and this environment has no network access, so the data is simulated. The
simulator was rebuilt so that vendors differ in **behaviour**, not just bytes:

| vendor (transport) | distinctive behaviour |
|---|---|
| Siemens S7comm (TCP/102) | COTP + Setup Comm negotiates 240/480/960-byte PDUs; **downloads are PLC-driven**: code travels in replies to PLC requests, so direction alternates |
| Schneider Modbus/UMAS (TCP/502) | HMI sessions have no setup or auth at all; 253-byte PDU cap → downloads are hundreds of ~240-byte acked blocks; **periodic keep-alives** (setup) look like polling |
| Rockwell EtherNet/IP (TCP/44818 + UDP/2222) | no authentication class; ~4 KB download chunks spanning several TCP segments; **implicit I/O**: two independent, strictly periodic UDP streams |
| DNP3 (TCP/20000) | link-layer CRCs every 16 bytes raise entropy; **slow polling** (1–10 s), some sessions over WAN; SAv5 challenges **in mid-session**; **plain-text** config downloads; unsolicited reports |
| Omron FINS (UDP/9600) | no transport session or ACKs at all; access-right acquire as auth; ~1 KB program writes |
| Mitsubishi SLMP (TCP/5007) | **plain-ASCII password** auth (low entropy, unlike the hash-style auth elsewhere); ~1–1.9 KB file writes |

Each scenario (HMI, engineering workstation, SCADA master, I/O scanner)
includes TCP realism (handshake, segmentation, delayed ACKs, ~0.2%
retransmits) and capture artifacts: 35% of captures start mid-session,
possibly after setup and auth, and 0.2% of packets are lost. Each dataset is
24 scenarios per vendor, 52–60k labelled messages. Class mix (seed 11):
polling 76%, logic download 12%, I/O 10%, setup 1.6%, authentication 0.7%.

### 6.2 Protocol

* **Leave-one-vendor-out (LOVO):** train on five vendors, test on the sixth,
  for every vendor, repeated on three independently generated datasets.
* **Macro-F1 over the classes present** in the held-out vendor. An absent class
  (EtherNet/IP has no authentication) isn't averaged in as a spurious 0.
* Baselines and ablations use the same splits. All results come from
  `python src/run.py evaluate`.

## 7. Results

### 7.1 Per message type (unseen vendors, mean of 3 datasets)

| type | F1 | precision | recall |
|---|---|---|---|
| polling | **0.93** | 0.95 | 0.91 |
| logic_download | **0.89** | 0.81 | 0.99 |
| session_setup | 0.71 | 0.83 | 0.62 |
| io_transfer | 0.34 | 0.32 | 0.36 |
| authentication | 0.18 | 0.38 | 0.12 |

![confusion](artifacts/confusion_lovo.png)

**What transfers well:**

* **Logic download is detected 99% of the time on a never-seen vendor.** Bulk,
  never-repeating, compressible-but-dense payloads in long one-way-heavy runs
  are a shared, protocol-independent behaviour, even when the PLC drives the
  transfer (S7) or the content is plain text (DNP3). Its errors are false
  positives: large I/O transfers mistaken for downloads (precision 0.81).
* **Polling** (0.93) transfers through template recurrence and similarity.
* **Session setup** (0.71) transfers where it's observable: when the capture
  saw the session start.

**What doesn't transfer, and why:**

* **Authentication (0.18).** Every vendor authenticates differently: a plain-ASCII
  password (SLMP), a 32-byte hash after a nonce exchange (UMAS), 8 scrambled
  bytes (S7), mid-session HMAC challenges (DNP3), an empty access-right command
  (FINS). There is no common observable signature for the model to learn from
  other vendors, so this class needs per-vendor examples (§7.4). UMAS, whose
  nonce-plus-hash pattern resembles DNP3's, still reaches 0.82.
* **I/O transfer (0.34).** "I/O" covers very different behaviours: on-demand
  writes, control operations, unsolicited reports and cyclic implicit I/O.
  EtherNet/IP implicit I/O (independent periodic UDP streams) exists in no
  other vendor, so when EtherNet/IP is held out it's called polling (vendor
  F1 0.08 for I/O). Where I/O is plain request/response writes (S7, FINS,
  SLMP), it transfers well (0.89–0.98).
* **DNP3 is the hardest vendor (0.49).** It sits outside the training
  distribution on every axis at once: seconds-scale timing, CRC-inflated
  entropy, auth in mid-session, server-initiated reports.

### 7.2 Capture start matters

Unseen-vendor macro-F1 is 0.66 (accuracy 0.90) on sessions whose start was
captured, and 0.51 (accuracy 0.82) on captures that began mid-session. Setup
and auth are context-dependent; when the head of the conversation is missing,
so is much of the evidence.

### 7.3 Ablation (seed 11; seed-to-seed noise is about ±0.02)

![ablation](artifacts/ablation.png)

* Every feature family contributes. **Timing**, which includes template
  recurrence, matters most (−0.045 when removed), then context, content and
  relative features.
* Sequence smoothing (+0.005 here, +0.023 on average across the three datasets)
  and vendor balancing (+0.005) are small but consistent.
* **Augmentation showed no measurable benefit** (−0.008 here, ±0.001 in an
  earlier run, both within noise). It's on in the evaluated pipeline and costs
  nothing at inference time, but there's no evidence that it helps;
  `augment=False` is a reasonable default.

The most important individual features (permutation importance on unseen
vendors) are the windowed client-byte fraction (the direction balance of the
neighbourhood), template count, the template period, timing to the next
message, and byte similarity to recent messages.

![importance](artifacts/importance.png)

### 7.4 Onboarding a new vendor

![onboarding](artifacts/onboarding.png)

Mean macro-F1 on the new vendor: 0.64 (no examples) → 0.77 (1 labelled
scenario) → 0.79 (2) → 0.79 (4) → **0.90 (8)**. DNP3 goes from 0.43 to 0.94
with one session. EtherNet/IP needs a scenario containing implicit I/O before
it moves (0.44 → 0.72 at 8).

This is the practical operating model: the agnostic model gives a usable first
pass on anything, and a few sessions labelled with the rules (or by an
analyst) make it near-perfect for that vendor.

### 7.5 Confidence and deferral

![abstention](artifacts/abstention.png)

On unseen vendors, auto-labelling the 80% of messages the model is most
confident about gives 92% accuracy, and the 60% most confident gives 98%. The
remainder can go to an analyst. Confidence is informative, not decorative.

## 8. Limitations (read before relying on the numbers)

1. **Synthetic data.** All results come from simulated traffic. The simulator
   uses real framing and protocol behaviour, and its labels agree with
   independent protocol parsers, but it can't reproduce everything a real
   plant does: firmware variation, odd engineering tools, multi-PLC sessions,
   proprietary encryption. **The next step is to validate on real captures**:
   run `run.py label` on a real pcap of a supported protocol to get ground
   truth, then `run.py predict --rules` to measure agreement.
2. **Simulated behaviour is still a designer's model.** Choices such as a 75%
   download rate in engineering sessions or the polling-period distributions
   shape the class mix and difficulty. Unseen-vendor numbers on real traffic
   may be lower or higher.
3. **Offline features.** Some features look ahead (next message, window ±8,
   session medians), so this is a passive offline or near-real-time analyser
   (a short buffer per flow), not a strictly causal per-packet classifier.
4. **Encrypted transports** (CIP Security/TLS, S7comm-plus with integrity
   protection) remove content features. Timing and context still apply, but
   this wasn't evaluated.
5. **Taxonomy edge cases are judgement calls,** for example keep-alives as
   session management, S7 STOP and cold restarts as part of logic download,
   and DNP3 unsolicited reports as I/O. They're documented in the rule tables
   and easy to change.

## 9. Using it on real traffic

```bash
cd src
python run.py train                                     # deployable model -> artifacts/classifier.joblib
python run.py predict --pcap plant.pcap --csv out.csv   # any vendor
python run.py predict --pcap plant.pcap --rules         # + agreement with rules where a rule set exists
python run.py label   --pcap plant.pcap --csv truth.csv # ground truth from the rules only
```

To add real data to training, label a capture with `label_sessions`
(`labelers/`) and pass it through `dataset.build(sessions, labels_override=...)`;
the training code accepts any such arrays.

To support a new protocol in the rules (not needed for classification),
subclass `ProtocolRules` with `matches`, `frame_len` and `classify` and add it
to `ALL_RULES`.

## 10. Recommended next steps

1. Get real captures of at least two supported protocols (public ICS datasets
   or a lab) and report rules-vs-model agreement on them.
2. Treat authentication as a few-shot class: add one labelled session per new
   vendor before trusting it.
3. Split `io_transfer` into "on-demand write/command" and "cyclic I/O stream"
   if the use case allows. The confusion matrix shows these are different
   behaviours.
4. Try a sequence model over message windows (a small GRU or transformer) in
   place of trees plus Viterbi, now that the evaluation can tell whether it helps.
