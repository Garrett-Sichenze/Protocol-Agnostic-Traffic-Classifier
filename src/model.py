"""
model.py
========
The protocol-agnostic message-type classifier.

Two stages:

  1. Per-message model: a regularised gradient-boosted tree ensemble over the
     protocol-agnostic features (features.py). Trained with VENDOR-BALANCED
     sample weights: every training vendor carries equal total weight, and
     classes are balanced inside each vendor. Without that, chatty vendors
     (thousands of polls) dominate and the model learns their idiosyncrasies.

  2. Sequence smoothing: message types come in bursts (a download is
     hundreds of consecutive messages; auth sits between setup and
     operation). A Viterbi pass over each session combines the per-message
     probabilities with a class-transition matrix learned from the TRAINING
     sessions. `alpha` scales the transition term (0 = no smoothing).

Regularisation choices (shallow trees, large leaves, feature subsampling,
L2) were picked because they improved leave-one-vendor-out accuracy, not
in-distribution accuracy: they stop the model memorising one vendor's quirks.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from packet import MESSAGE_TYPES

K = len(MESSAGE_TYPES)
CI = {c: i for i, c in enumerate(MESSAGE_TYPES)}


def vendor_balanced_weights(y_idx: np.ndarray, vendors: np.ndarray) -> np.ndarray:
    w = np.ones(len(y_idx), dtype=np.float64)
    for vn in np.unique(vendors):
        mv = vendors == vn
        for c in np.unique(y_idx[mv]):
            mc = mv & (y_idx == c)
            w[mc] = 1.0 / mc.sum()
    return w / w.mean()


def transition_logmatrix(y_idx: np.ndarray, sess: np.ndarray, prior: float = 1.0) -> np.ndarray:
    T = np.full((K, K), prior)
    order = np.lexsort((np.arange(len(sess)), sess))
    ys, ss = y_idx[order], sess[order]
    same = ss[1:] == ss[:-1]
    np.add.at(T, (ys[:-1][same], ys[1:][same]), 1.0)
    return np.log(T / T.sum(axis=1, keepdims=True))


def viterbi(logp: np.ndarray, logT: np.ndarray, alpha: float) -> np.ndarray:
    n = len(logp)
    if n == 0:
        return np.zeros(0, dtype=int)
    D = logp[0].copy()
    B = np.zeros((n, K), dtype=np.int64)
    aT = alpha * logT
    for t in range(1, n):
        s = D[:, None] + aT
        B[t] = s.argmax(axis=0)
        D = s.max(axis=0) + logp[t]
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(D.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    return path


def make_estimator(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=220, learning_rate=0.06, max_depth=5, min_samples_leaf=80,
        l2_regularization=3.0, max_features=0.5, random_state=seed)


class MessageTypeClassifier:
    def __init__(self, alpha: float = 0.3, seed: int = 0):
        self.alpha = alpha
        self.seed = seed
        self.est: Optional[HistGradientBoostingClassifier] = None
        self.logT: Optional[np.ndarray] = None
        self.feature_names: Optional[list] = None

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: Sequence[str], vendors: Sequence[str],
            sess: np.ndarray, feature_names=None,
            X_extra: Optional[np.ndarray] = None, y_extra=None, v_extra=None):
        """Fit. `X_extra/y_extra/v_extra` are augmented copies (training only).
        Transitions are learned from the real (non-augmented) sequences."""
        yi = np.array([CI[c] for c in y])
        v = np.asarray(vendors)
        Xt, yt, vt = X, yi, v
        if X_extra is not None and len(X_extra):
            Xt = np.vstack([X, X_extra])
            yt = np.concatenate([yi, [CI[c] for c in y_extra]])
            vt = np.concatenate([v, np.asarray(v_extra)])
        self.est = make_estimator(self.seed)
        self.est.fit(Xt, yt, sample_weight=vendor_balanced_weights(yt, vt))
        self.logT = transition_logmatrix(yi, np.asarray(sess))
        self.feature_names = list(feature_names) if feature_names else None
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        P = np.zeros((len(X), K))
        P[:, self.est.classes_] = self.est.predict_proba(X)
        return P

    def predict_idx(self, X: np.ndarray, sess: np.ndarray,
                    alpha: Optional[float] = None, P: Optional[np.ndarray] = None) -> np.ndarray:
        a = self.alpha if alpha is None else alpha
        P = self.predict_proba(X) if P is None else P
        if a <= 0:
            return P.argmax(axis=1)
        logp = np.log(np.clip(P, 1e-6, 1.0))
        out = np.zeros(len(X), dtype=np.int64)
        sess = np.asarray(sess)
        for s in np.unique(sess):
            m = np.flatnonzero(sess == s)
            out[m] = viterbi(logp[m], self.logT, a)
        return out

    def predict(self, X, sess, alpha=None):
        return [MESSAGE_TYPES[i] for i in self.predict_idx(X, sess, alpha)]

    # ------------------------------------------------------------------
    def save(self, path: str, extra: Optional[Dict] = None) -> None:
        joblib.dump(dict(est=self.est, logT=self.logT, alpha=self.alpha,
                         feature_names=self.feature_names,
                         classes=MESSAGE_TYPES, extra=extra or {}), path)

    @classmethod
    def load(cls, path: str) -> "MessageTypeClassifier":
        b = joblib.load(path)
        m = cls(alpha=b["alpha"])
        m.est, m.logT, m.feature_names = b["est"], b["logT"], b["feature_names"]
        return m
