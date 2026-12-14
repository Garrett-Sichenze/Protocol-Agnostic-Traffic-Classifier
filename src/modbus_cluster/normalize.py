"""
modbus_cluster/normalize.py
===========================
What happens between the transaction table and HDBSCAN.

HDBSCAN is distance-based: it clusters points that are close together. Raw
transaction fields are unusable as distances. Register addresses run 0-65535,
counts 1-125, timings span microseconds to minutes, and function codes are
labels, not quantities (FC 16 isn't "bigger" than FC 3). Without a
normalisation step, whichever column has the largest numbers decides the
clusters. This module turns each transaction into a vector where every kind
of difference counts by a deliberate amount:

  1. CATEGORIES -> one-hot, weighted
       function code, UMAS sub-function, exception code (0 = none), MEI type,
       UMAS reply status (ok / error / not UMAS).
       Rare codes are kept: they're exactly what the review step needs. Each
       group is scaled so that "different function code" adds a fixed
       distance (`cat_weight`, default 3 robust units), large enough that a
       write never clusters with a read just because their sizes match.

  2. SKEWED QUANTITIES -> log1p
       count, request/response length, response time, polling period,
       number of scattered addresses, address span. Logs turn "1 vs 125
       registers" or "2 ms vs 2 s" into comparable steps.

  3. EVERYTHING NUMERIC -> robust scaling (median / inter-quartile range)
       not mean/std, because polling dominates the data and a mean/std scaler
       would let rare rows (the interesting ones) distort the scale for
       everyone. Values are then clipped to +/-8 so one extreme row can't
       stretch the whole space.

  4. MISSING VALUES -> explicit indicator columns
       "response never seen", "request never seen" (address lost), "no
       previous identical request" (so no period). The missing number is set
       to the median (0 after scaling), and the indicator says it was missing.

  5. DELIBERATELY LEFT OUT
       unit id, IP addresses, ports, transaction id, absolute timestamps and
       register VALUES. Ids and addresses would make HDBSCAN cluster by device
       or site instead of by behaviour; values have no type without a
       register map. Both can be switched back on for the shortcut test
       (`include_ids`, `raw_registers`).

The result goes to the reducer, which compresses only the continuous columns
(UMAP, or PCA if UMAP isn't installed) and keeps the code columns intact
(see reduce_keep_codes), then to HDBSCAN.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from modbus_cluster.transactions import Transaction

NUMERIC = ["log_count", "log_req_len", "log_resp_len", "log_resp_time",
           "log_period", "log_n_scattered", "log_addr_span", "addr"]
INDICATORS = ["no_response", "no_request", "no_period"]


def _l(x: float) -> float:
    return math.log1p(x) if x == x and x >= 0 else float("nan")


class TransactionNormalizer:
    """fit() learns the category vocabularies and robust scales; transform()
    produces the matrix HDBSCAN (via the reducer) sees."""

    def __init__(self, cat_weight: float = 3.0, min_code_support: int = 1,
                 include_ids: bool = False, raw_registers: bool = False,
                 n_raw_registers: int = 8, clip: float = 8.0,
                 use_address: bool = True):
        self.cat_weight = cat_weight
        self.min_code_support = min_code_support
        self.include_ids = include_ids
        self.raw_registers = raw_registers
        self.n_raw = n_raw_registers
        self.clip = clip
        self.use_address = use_address
        self.vocab: Dict[str, List] = {}
        self.median: Optional[np.ndarray] = None
        self.iqr: Optional[np.ndarray] = None
        self.columns: List[str] = []

    # ------------------------------------------------------------------
    @staticmethod
    def _cats(t: Transaction) -> Dict[str, object]:
        return {"fc": t.fc, "umas": t.umas_subfn, "exc": t.exception, "mei": t.mei,
                "umas_err": t.umas_error}

    def _numeric_row(self, t: Transaction) -> List[float]:
        row = [_l(t.count), _l(t.req_len) if t.has_request else float("nan"),
               _l(t.resp_len) if t.has_response else float("nan"),
               _l(t.resp_time_ms), _l(t.period_ms), _l(t.n_scattered),
               _l(t.addr_span), t.addr if self.use_address else 0.0]
        if self.include_ids:
            ip = t.client.split(":")[0].split(".")
            sip = t.server.split(":")[0].split(".")
            row += [float(t.unit), float(ip[-1]), float(ip[-2]), float(sip[-1])]
        if self.raw_registers:
            data = t.resp_data or t.req_data
            words = [int.from_bytes(data[i:i + 2], "big") for i in range(0, min(len(data), 2 * self.n_raw) - 1, 2)]
            words += [float("nan")] * (self.n_raw - len(words))
            row += [float(w) for w in words]
        return row

    def _numeric_names(self) -> List[str]:
        names = list(NUMERIC)
        if self.include_ids:
            names += ["unit_id", "client_ip_octet4", "client_ip_octet3", "server_ip_octet4"]
        if self.raw_registers:
            names += [f"reg_value_{i}" for i in range(self.n_raw)]
        return names

    # ------------------------------------------------------------------
    def fit(self, txs: List[Transaction]) -> "TransactionNormalizer":
        from collections import Counter
        for key in ("fc", "umas", "exc", "mei", "umas_err"):
            c = Counter(self._cats(t)[key] for t in txs)
            self.vocab[key] = sorted(v for v, n in c.items() if n >= self.min_code_support)
        N = np.array([self._numeric_row(t) for t in txs], dtype=np.float64)
        import warnings
        with warnings.catch_warnings():
            # a column can be entirely missing (e.g. no addresses in pure UMAS
            # traffic); that's expected, and handled below
            warnings.simplefilter("ignore", RuntimeWarning)
            self.median = np.nanmedian(N, axis=0)
            q75, q25 = np.nanpercentile(N, 75, axis=0), np.nanpercentile(N, 25, axis=0)
            std = np.nanstd(N, axis=0)
        iqr = np.nan_to_num(q75 - q25)
        std = np.nan_to_num(std)
        # columns with zero IQR (e.g. a count that is almost always the same)
        # fall back to the std, then to 1, so they still carry their outliers
        self.iqr = np.where(iqr > 1e-9, iqr, np.where(std > 1e-9, std, 1.0))
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        self.columns = (self._numeric_names() + INDICATORS
                        + [f"{k}={v}" for k in ("fc", "umas", "exc", "mei", "umas_err")
                           for v in self.vocab[k] + ["other"]])
        return self

    def transform(self, txs: List[Transaction]) -> np.ndarray:
        N = np.array([self._numeric_row(t) for t in txs], dtype=np.float64)
        miss = np.isnan(N)
        Z = (np.where(miss, self.median, N) - self.median) / self.iqr
        Z = np.clip(Z, -self.clip, self.clip)
        ind = np.array([[0.0 if t.has_response else 1.0,
                         0.0 if t.has_request else 1.0,
                         1.0 if t.period_ms != t.period_ms else 0.0] for t in txs])
        blocks = [Z, ind * self.cat_weight / 2]
        for key in ("fc", "umas", "exc", "mei", "umas_err"):
            voc = self.vocab[key]
            pos = {v: i for i, v in enumerate(voc)}
            M = np.zeros((len(txs), len(voc) + 1))
            for r, t in enumerate(txs):
                M[r, pos.get(self._cats(t)[key], len(voc))] = 1.0
            # two different categories differ in two columns: sqrt(2) * w / sqrt(2) = w
            blocks.append(M * self.cat_weight / math.sqrt(2))
        return np.hstack(blocks)

    def fit_transform(self, txs: List[Transaction]) -> np.ndarray:
        return self.fit(txs).transform(txs)

    @property
    def n_continuous(self) -> int:
        """Columns before the one-hot code block (numeric + indicators)."""
        return len(self._numeric_names()) + len(INDICATORS)


def reduce_keep_codes(X: np.ndarray, n_continuous: int, method: str = "auto",
                      n_components: int = 5, seed: int = 0) -> Tuple[np.ndarray, str]:
    """Slides step 3a, done so it can't erase rare behaviour.

    Only the CONTINUOUS block (sizes, timings, address, indicators) is
    reduced. The one-hot code block (function code, UMAS sub-function,
    exception, MEI) is appended unchanged.

    Why: PCA keeps the directions of largest variance, and a function code
    seen in 0.2% of rows has almost none, so reducing everything together
    drops exactly the rare codes the review is meant to find. On simulated
    Modbus/UMAS, keeping codes out of the reduction cut the rows absorbed
    into another behaviour's cluster from 10.8% to 5.8% on average.
    UMAP has the same exposure."""
    Zc, used = reduce(X[:, :n_continuous], method, n_components, seed)
    return np.hstack([Zc, X[:, n_continuous:]]), used + "+codes"


def reduce(X: np.ndarray, method: str = "auto", n_components: int = 8,
           seed: int = 0) -> Tuple[np.ndarray, str]:
    """Reduce dimensions. 'auto' uses UMAP when the umap-learn package is
    installed, else PCA; 'none' returns X unchanged."""
    if method in ("auto", "umap"):
        try:
            import inspect
            import warnings
            import umap  # type: ignore
            kw = dict(n_components=min(n_components, 5), n_neighbors=30,
                      min_dist=0.0, random_state=seed, n_jobs=1)
            params = inspect.signature(umap.UMAP).parameters
            if "compatibility_layout" in params:
                kw["compatibility_layout"] = True     # keep results stable across umap versions
            red = umap.UMAP(**{k: v for k, v in kw.items() if k in params})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", FutureWarning)
                return red.fit_transform(X), "umap"
        except ImportError:
            if method == "umap":
                raise
    if method == "none":
        return X, "none"
    from sklearn.decomposition import PCA
    k = min(n_components, X.shape[1], max(1, X.shape[0] - 1))
    return PCA(n_components=k, random_state=seed).fit_transform(X), "pca"
