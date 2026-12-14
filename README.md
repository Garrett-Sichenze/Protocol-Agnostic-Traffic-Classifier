# Protocol-Agnostic ICS Traffic Classifier

Passively label industrial-control traffic by **message type** (session setup,
authentication, logic download, polling, I/O transfer) **without parsing any
vendor's protocol and without per-vendor signatures**. Only packet length,
payload byte statistics, timing and behavioural context are used, by a trained
model.

| | macro-F1 |
|---|---|
| **Vendor never seen in training** (leave-one-vendor-out, 6 vendors × 3 datasets) | **0.68 ± 0.02** (accuracy 0.86) |
| Vendor-signature baseline on an unseen vendor | 0.19 |
| Hand-written agnostic heuristics on an unseen vendor | 0.45 |
| Seen vendors, unseen sessions | 0.98 |
| + 1 / 8 labelled sessions of the new vendor | 0.77 / 0.90 |

Logic download (F1 0.89, recall 0.99) and polling (0.93) transfer to unseen
vendors well. Authentication (0.18) does not: every vendor does it
differently, so it needs a few labelled sessions per vendor. **All numbers
come from simulated traffic.** See [REPORT.md](REPORT.md) for the method, full
results and limitations.

![per-vendor](artifacts/lovo_per_vendor.png)

## Two tools in one repo

1. **Protocol-agnostic classifier** (`features.py`, `model.py`): labels any
   vendor's messages from length/entropy/timing/context. Results above;
   details in [REPORT.md](REPORT.md).
2. **Modbus/TCP + HDBSCAN clustering** (`modbus_cluster/`): the pipeline from
   the *Clustering Modbus/TCP with HDBSCAN* brief. It parses MBAP from bytes on
   any port, builds one row per request/response, normalises, reduces, runs
   HDBSCAN, and lists noise first. On simulated Modbus/UMAS, 99–100% of
   exceptions and writes surface in noise or small clusters, and 0–2% of rows
   get absorbed into the wrong behaviour. See [CLUSTERING.md](CLUSTERING.md)
   for what runs before HDBSCAN and why.

## Quick start

Requires Python 3.10+ with `numpy`, `scikit-learn` (1.3+ for HDBSCAN), `matplotlib`, `joblib`.
Optional: `umap-learn` (the clustering pipeline uses PCA without it).
There's no scapy or tshark: the pcap reader and writer are stdlib only.

```bash
cd src
python run.py evaluate        # all experiments -> artifacts/metrics.json + figures (~35 min on 2 cores)
python run.py train           # deployable model -> artifacts/classifier.joblib (~3 min)
python run.py predict --pcap capture.pcap --csv predictions.csv [--rules]
python run.py label   --pcap capture.pcap --csv truth.csv   # ground truth from protocol rules
python run.py dataset --out ../data/multivendor.pcap        # simulated capture + labels (+ UMAS sub-function column)
python run.py umas-training-csv                             # UMAS training data + per-code coverage -> ../data
python umas_eval.py --pcap capture.pcapng                   # model vs rules, per UMAS sub-function
python run.py demo            # unseen capture -> pcap -> classify -> score vs rules
python run.py cluster --pcap capture.pcap [--sweep]         # Modbus HDBSCAN pipeline
python -m modbus_cluster.evaluate                           # clustering experiments (~3 min)
python -m pytest -q ../tests
```

## Layout

```
src/
  packet.py          neutral packet record + the 5 message types
  pcap_reader.py     .pcap/.pcapng -> packets (L2-L4 only; payload stays opaque)
  pcap_writer.py     packets -> .pcap
  sessionize.py      flows, client/server inference (no port lists), ordering
  features.py        52 protocol-agnostic features   <- the core
  model.py           gradient boosting + vendor balancing + Viterbi smoothing
  modbus_cluster/    Modbus/TCP + HDBSCAN: transactions.py, normalize.py, cluster.py, evaluate.py
  labelers/          per-vendor RULES: protocol op -> message type (ground truth only)
  simnet/            6-vendor traffic simulator (S7, Modbus/UMAS, EtherNet/IP, DNP3, FINS, SLMP)
  augment.py         training-time domain randomisation
  dataset.py         captures -> model arrays
  pipeline.py        capture file -> predictions
  evaluate.py        experiments E1-E7
  plots.py           figures
  run.py             CLI
tests/               invariance, round-trip, rule agreement, direction inference
artifacts/           metrics.json, figures, classifier.joblib, pcap_demo.json
data/                unseen_capture.pcap + per-packet predictions (demo output)
```
