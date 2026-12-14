# Modbus/TCP + HDBSCAN: what the program does

This is the implementation of the *Clustering Modbus/TCP with HDBSCAN* brief
(code in `src/modbus_cluster/`, command `python run.py cluster`). It also
answers the question "what's running inside HDBSCAN, or in between, so that
HDBSCAN gets normalized data?"

## The short answer

Nothing extra runs *inside* HDBSCAN: it's the standard algorithm
(`sklearn.cluster.HDBSCAN`). Everything that makes the data usable runs
**before** it, in five stages:

```
capture (.pcap)
  1. read + group into TCP conversations          pcap_reader.py, sessionize.py
  2. parse Modbus from the bytes, on any port      modbus_cluster/transactions.py
  3. one row per request/response transaction      modbus_cluster/transactions.py
  4. normalise each row into a vector              modbus_cluster/normalize.py
  5. reduce the continuous columns (UMAP/PCA),
     rescale them, keep the code columns as-is     modbus_cluster/normalize.py
        │
        ▼
  HDBSCAN (min_cluster_size sweep)                 modbus_cluster/cluster.py
        │
        ▼
  6. absorption guard: rare operations hiding in
     another operation's cluster -> noise          modbus_cluster/__init__.py
        │
        ▼
  review table: noise first, rarest first,
  each cluster named by function and address range
```

## Stage by stage

**1. Read and group.** The pcap is read down to TCP. Packets are grouped into
conversations, and client/server is worked out without a port list (SYN, else
the side with the ephemeral port).

**2. Parse from bytes, any port.** A conversation counts as Modbus/TCP if its
byte stream cuts cleanly into MBAP frames: protocol id 0, a length of 2–254,
and a plausible function code. Port 502 isn't required; moving all the traffic
to port 1502 finds the same 40 conversations and 11,202 transactions. TCP
segments are reassembled, retransmissions dropped, and the parser resyncs
after capture loss. The decoder opens what Wireshark leaves as raw data:
- address and quantity for FC 1–6, 15, 16, 23
- the **UMAS sub-function** inside FC 90 (0x5A): reserve, keep-alive, download block…
- the **register address list** inside FC 100 (0x64)
- the MEI type for FC 43
- **exception responses** (FC | 0x80) and their exception code

**3. One row per transaction.** Each request is joined to its response by
(conversation, transaction id). The response row gets back the address and
count it doesn't carry itself. Each row holds: function code, UMAS
sub-function, MEI, exception code, address, count, number of scattered
addresses and their span, request/response size, response time, and the
polling period (time since the previous identical request). Unanswered
requests and orphan responses are kept and flagged, not dropped.

**4. Normalise.** This is the part the question is really about. HDBSCAN is
distance-based, and raw fields make terrible distances. Addresses run 0–65535,
counts 1–125, times from microseconds to minutes, and function codes are
labels, not quantities (FC 16 isn't "bigger" than FC 3). Unnormalised, the
column with the biggest numbers decides the clusters. So:

| step | applied to | why |
|---|---|---|
| one-hot, weighted so "different code" = a fixed distance | function code, UMAS sub-function, exception code, MEI | codes are categories; a write must never sit next to a read just because their sizes match |
| `log1p` | count, request/response length, response time, polling period, scattered count, address span | turns "1 vs 125 registers" or "2 ms vs 2 s" into comparable steps |
| robust scaling (median / IQR), clipped to ±8 | all numeric columns | polling is about 80% of rows; mean/std scaling would let rare rows distort everyone's scale |
| missing-value indicator columns | no response, no request, no previous identical request | a missing number is set to the median and the indicator says it was missing |
| **left out on purpose** | unit id, IPs, ports, transaction id, timestamps, **register values** | ids make clusters follow devices instead of behaviour; values have no type without a register map |

**5. Reduce, but only the continuous columns.** UMAP (or PCA if `umap-learn`
isn't installed) compresses the sizes, timings and address columns. The
function-code, sub-function and exception columns are appended **unchanged**.
Reducing everything together (the literal "UMAP, then HDBSCAN") erases the rare
codes the review is meant to find: a code seen in 0.2% of rows has almost no
variance, so the reducer drops it. Measured across 3 datasets × 4
`min_cluster_size` values × 2 random seeds:

| reduction | rows absorbed into another behaviour's cluster (mean / worst) | |
|---|---|---|
| everything, codes included (original plan) | 10.8% / 55.9% | n/a |
| continuous only, codes kept (fix 1) | 5.8% / 19.5% | n/a |
| **codes kept + absorption guard (program default)** | **1.2% / 14.2%** (0% for sizes 5–50) | n/a |
| no reduction + guard | 0% / 0% | n/a |

**HDBSCAN.** `min_cluster_size` defaults to about 0.5% of transactions (at
least 15); `--sweep` runs 5, 15, 50 and 150 as well. UMAP's output units are
arbitrary, so the reduced coordinates are rescaled to the same scale as the
code columns first.

**6. Absorption guard (found on the real capture).** On the CS480 UMAS
capture (61,765 transactions, UMAP, `min_cluster_size=50`), HDBSCAN put STOP
PLC, START PLC and undocumented sub-functions 0x36/0x42 inside "release
reservation" clusters: similar size and timing, and at that cluster size
HDBSCAN's density estimate is too coarse for the code difference to win. So
after HDBSCAN, every cluster is checked. An operation (function code +
sub-function + failed or not) that is not the cluster's dominant operation and
has fewer than `min_cluster_size` rows there is moved to noise. Applied to
that real run, rare operations (≤50 occurrences) found in noise went from
**68/122 to 122/122**, including all 4 START and 4 STOP PLC commands, while
noise rose only from 8.0% to 10.2%. On simulated data (3 datasets × 4 sizes):

| strategy | absorbed into another operation's cluster (mean / worst) | exceptions and writes surfaced | noise at size 50 |
|---|---|---|---|
| joint HDBSCAN, no guard | 5.8% / 19.5% | 27–100% depending on size | 12% |
| **guarded (default)** | **1.2% / 14.2%** (0% for sizes 5–50) | **100% at every size** | 13% |
| operation-first (HDBSCAN inside each operation) | 0% / 0% | 100% | 26%: too much routine traffic in noise |

`--strategy joint|guarded|stratified` switches between them.

**Review.** Clusters are listed noise first, then smallest first. Each is named
mechanically from its dominant function, sub-function and address range, and
given a suggested message type from the Modbus rule table. `noise.csv` puts the
rarest operations on top, because noise also contains routine reads. A
"merged on review" view joins clusters that share a dominant operation, which
undoes over-splitting by register range or device.

## What the evaluation shows

Simulated Schneider Modbus/TCP + UMAS traffic (HMI polling with FC 3 and FC
100, FC 6/16 writes, FC 43 identification, exceptions, and engineering sessions
with UMAS reserve/download/keep-alive): about 10k transactions per dataset, 3
datasets. Ground truth comes from the simulator, cross-checked against the
Modbus rule table. HDBSCAN never sees it.

| the brief's expectation | what the program measured |
|---|---|
| 1. over-splitting | **Confirmed.** About 70 clusters at `min_cluster_size=15`; FC 3 polling splits by register block and session. Merge-on-review collapses it to about 11 groups, each ≥94% one message type. |
| 2. noise holds the interesting rows | **Confirmed, with a caveat.** 99–100% of exceptions and 100% of writes land in noise or small clusters (sizes 5–50). But noise is also ~90% routine reads, hence the rarity sort. |
| 3. merged clusters | **Rare.** With codes kept intact, 0–2% of rows are absorbed into another behaviour's cluster (sizes 5–50). |
| 4. high dimensions / UMAP | **Sharper than stated.** Reducing everything erases rare function codes (table above), so the codes are kept out of the reduction. |
| 5. clusters have no names | **Handled mechanically.** Each cluster is named by dominant function, sub-function and address range, with a suggested message type. |
| feeding register values as 16-bit numbers | **Confirmed harmful.** Clusters follow sessions/devices (homogeneity 0.86 against 0.61) and fragment (126 clusters against 68). |
| unit id / IPs are shortcuts | **Confirmed.** Clusters follow sessions/devices more (0.77 against 0.61). |
| no normalisation | Clusters follow devices (0.84) and absorb more (0.10 against 0.06 in that run). |

The figure `artifacts/cluster_comparison.png` shows these variants on one
dataset; `artifacts/cluster_metrics.json` has every number.

**UMAS sub-function names** follow public reverse-engineering write-ups
(lirasenlared's "The Unity (UMAS) protocol" series; Kaspersky ICS CERT, 2022).
Codes with no public name are named by how they behave in the capture
(`learn_umas_roles` in cluster.py): if at least 90% of a code's successful
transactions send a 2-byte length N and get back exactly N bytes, it is a
**memory read**; if the request carries N data bytes and the reply carries
none, it is a **memory write**. On CS480 this names 0x28 as a memory read and
0x29 as a memory write. Codes that fit neither shape (0x74, 0x36, 0x42, 0x6D,
0x72, 0x80, 0x81) print as `0x74 (no public name)` with suggested type
`unknown`; they're never guessed.
Note Schneider's naming: 0x30–0x32 "upload" means PC → PLC (new logic written
to the PLC) and 0x33–0x35 "download" means PLC → PC (logic read out).

**Limits.** This is simulated traffic from one vendor family. The
absorbed/noise figures for authentication rest on about 25 rows per dataset,
so treat them as directional. UMAP wasn't available in the build environment,
so the reported runs use PCA on the continuous block; install `umap-learn` and
the same code uses UMAP.

## Running it

```bash
cd src
python run.py cluster --pcap capture.pcap                    # auto min_cluster_size
python run.py cluster --pcap capture.pcap --sweep            # 5/15/50/150 + auto
python run.py cluster --pcap capture.pcap --min-cluster-size 50 --out ../cluster_out
python -m modbus_cluster.evaluate                            # reproduce the numbers (~3 min)
```

Output: `transactions.csv` (one row per transaction: decoded fields incl.
UMAS success/error, cluster, merged cluster, suggested type), `clusters.csv`,
`clusters_merged.csv`, `noise.csv` (rarest first), and `clients.csv` (one row
per client IP: connections, reservations, PLC stop/start, errors, undocumented
commands).
