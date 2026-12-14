"""
evaluate.py
===========
Every experiment behind the reported numbers. Results are written
incrementally to artifacts/metrics.json (re-running skips finished parts
unless --fresh).

  E1  leave-one-vendor-out (LOVO), 3 independent simulated datasets      <- headline
  E2  baselines under LOVO: vendor-signature model, hand-written agnostic
      heuristics, majority class
  E3  in-distribution (5-fold, grouped by scenario): agnostic vs signature
  E4  ablations: smoothing, augmentation, vendor balancing, each feature family
  E5  vendor onboarding: LOVO + k labelled scenarios of the new vendor
  E6  per-feature permutation importance on held-out vendors
  E7  labelling-rule agreement with simulator ground truth

Metric convention: macro-F1 over the classes PRESENT in the held-out
vendor's ground truth (e.g. EtherNet/IP has no authentication class, so it is
not averaged in as a spurious 0). Pooled metrics concatenate all held-out
predictions.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

import dataset as DS
from features import FEATURE_FAMILY
from model import CI, MessageTypeClassifier, make_estimator, vendor_balanced_weights
from packet import MESSAGE_TYPES

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "..", "artifacts")
CACHE = os.path.join(ART, "cache")
METRICS = os.path.join(ART, "metrics.json")
SEEDS = (11, 12, 13)
N_PER_VENDOR = 24


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_metrics():
    if os.path.exists(METRICS):
        with open(METRICS) as fh:
            return json.load(fh)
    return {}


def save_metrics(M):
    with open(METRICS, "w") as fh:
        json.dump(M, fh, indent=1, default=float)


def get_data(seed):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"sim_v2_{seed}_{N_PER_VENDOR}.joblib")   # v2: UMAS coverage update
    if os.path.exists(path):
        return joblib.load(path)
    D = DS.simulated(seed=seed, n=N_PER_VENDOR, augment=True)
    D.pop("sessions")
    joblib.dump(D, path)
    return D


def macro_present(y_true, y_pred):
    present = sorted(set(y_true))
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def per_class(y_true, y_pred):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=MESSAGE_TYPES,
                                                 zero_division=0)
    return {c: dict(precision=round(float(p[i]), 3), recall=round(float(r[i]), 3),
                    f1=round(float(f[i]), 3), support=int(s[i]))
            for i, c in enumerate(MESSAGE_TYPES) if s[i] > 0}


# ---------------------------------------------------------------------------
# core LOVO runner
# ---------------------------------------------------------------------------
def lovo(D, cols=None, augment=True, vbal=True, alphas=(0.0, 0.3), extra_train=None):
    """Return dict vendor -> {alpha: y_pred}, plus probabilities for alpha 0."""
    X = D["X"] if cols is None else D["X"][:, cols]
    out = {}
    for held in sorted(set(D["vendor"])):
        tr = D["vendor"] != held
        te = ~tr
        kw = {}
        if augment and "aug" in D:
            A = D["aug"]
            am = A["vendor"] != held
            XA = A["X"] if cols is None else A["X"][:, cols]
            kw = dict(X_extra=XA[am], y_extra=A["y"][am], v_extra=A["vendor"][am])
        m = MessageTypeClassifier(alpha=0.3)
        if vbal:
            m.fit(X[tr], D["y"][tr], D["vendor"][tr], D["sess"][tr], **kw)
        else:   # plain class-balanced weights (ablation)
            m.fit(X[tr], D["y"][tr], np.zeros(tr.sum()), D["sess"][tr], **kw)
        P = m.predict_proba(X[te])
        preds = {a: np.array(MESSAGE_TYPES)[m.predict_idx(X[te], D["sess"][te], a, P=P)]
                 for a in alphas}
        out[held] = dict(pred=preds, proba=P, idx=np.flatnonzero(te))
    return out


def summarize(D, res, alpha):
    per_v, yt_all, yp_all = {}, [], []
    for v, r in res.items():
        yt = D["y"][r["idx"]]
        yp = r["pred"][alpha]
        per_v[v] = dict(macro_f1=macro_present(yt, yp), accuracy=float((yt == yp).mean()),
                        per_class=per_class(yt, yp), n=int(len(yt)))
        yt_all.append(yt)
        yp_all.append(yp)
    yt_all, yp_all = np.concatenate(yt_all), np.concatenate(yp_all)
    mf = [per_v[v]["macro_f1"] for v in per_v]
    return dict(per_vendor=per_v, macro_f1_mean=float(np.mean(mf)),
                accuracy_mean=float(np.mean([per_v[v]["accuracy"] for v in per_v])),
                pooled_macro_f1=macro_present(yt_all, yp_all),
                pooled_accuracy=float((yt_all == yp_all).mean()),
                pooled_per_class=per_class(yt_all, yp_all),
                pooled_confusion=confusion_matrix(yt_all, yp_all, labels=MESSAGE_TYPES).tolist())


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------
def heuristic_predict(D):
    """Hand-written protocol-agnostic rules of thumb (no learning)."""
    n = D["names"]
    X = D["X"]
    f = lambda name: X[:, n.index(name)]
    pred = np.full(len(X), "io_transfer", dtype=object)
    head = (f("saw_session_start") > 0.5) & (f("log_msg_index") < np.log1p(8))
    small = f("log_len") < np.log1p(64)
    pred[(f("template_similarity") > 0.6) & (f("template_count_window") >= 3)] = "polling"
    pred[head] = "session_setup"
    pred[head & (f("log_msg_index") >= np.log1p(4)) & (f("tail_entropy") > 0.6)] = "authentication"
    bulk = (f("log_train_bytes") > np.log1p(300)) & (f("entropy") > 0.7) & (f("bulk_frac_window") > 0.3)
    pred[bulk] = "logic_download"
    pred[(f("direction") < 0) & small & (f("bulk_frac_window") > 0.5)] = "logic_download"
    return pred.astype(str)


def signature_lovo(D):
    out = {}
    for held in sorted(set(D["vendor"])):
        tr = D["vendor"] != held
        yi = np.array([CI[c] for c in D["y"][tr]])
        est = make_estimator()
        est.fit(D["Xsig"][tr], yi, sample_weight=vendor_balanced_weights(yi, D["vendor"][tr]))
        p = np.array(MESSAGE_TYPES)[est.predict(D["Xsig"][~tr])]
        out[held] = dict(pred={0.0: p}, idx=np.flatnonzero(~tr))
    return out


def grouped_folds(D, k=5, seed=0):
    rng = np.random.default_rng(seed)
    scen = np.unique(D["scenario"])
    rng.shuffle(scen)
    fold_of = {s: i % k for i, s in enumerate(scen)}
    return np.array([fold_of[s] for s in D["scenario"]])


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------
def e1_lovo(M):
    M.setdefault("E1_lovo", {})
    for seed in SEEDS:
        key = f"seed_{seed}"
        if key in M["E1_lovo"]:
            continue
        log(f"E1 LOVO seed {seed}")
        D = get_data(seed)
        res = lovo(D)
        entry = {"raw": summarize(D, res, 0.0), "smoothed": summarize(D, res, 0.3),
                 "n_messages": int(len(D["y"])),
                 "class_counts": dict(Counter(D["y"].tolist()))}
        # mid-capture split + abstention curve (smoothed predictions)
        yt = np.concatenate([D["y"][r["idx"]] for r in res.values()])
        yp = np.concatenate([r["pred"][0.3] for r in res.values()])
        ss = np.concatenate([D["saw_start"][r["idx"]] for r in res.values()])
        conf = np.concatenate([r["proba"].max(1) for r in res.values()])
        entry["by_capture_start"] = {
            "saw_session_start": dict(n=int(ss.sum()), macro_f1=macro_present(yt[ss], yp[ss]),
                                      accuracy=float((yt[ss] == yp[ss]).mean())),
            "mid_session": dict(n=int((~ss).sum()), macro_f1=macro_present(yt[~ss], yp[~ss]),
                                accuracy=float((yt[~ss] == yp[~ss]).mean()))}
        curve = []
        for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            thr = np.quantile(conf, q)
            keep = conf >= thr
            curve.append(dict(coverage=float(keep.mean()), threshold=float(thr),
                              accuracy=float((yt[keep] == yp[keep]).mean()),
                              macro_f1=macro_present(yt[keep], yp[keep])))
        entry["abstention"] = curve
        M["E1_lovo"][key] = entry
        save_metrics(M)
    ms = [M["E1_lovo"][f"seed_{s}"]["smoothed"]["macro_f1_mean"] for s in SEEDS]
    mr = [M["E1_lovo"][f"seed_{s}"]["raw"]["macro_f1_mean"] for s in SEEDS]
    vendors = sorted(M["E1_lovo"][f"seed_{SEEDS[0]}"]["smoothed"]["per_vendor"])
    pv = {v: [M["E1_lovo"][f"seed_{s}"]["smoothed"]["per_vendor"][v]["macro_f1"] for s in SEEDS]
          for v in vendors}
    M["E1_summary"] = dict(
        smoothed_macro_f1_mean=float(np.mean(ms)), smoothed_macro_f1_sd=float(np.std(ms)),
        raw_macro_f1_mean=float(np.mean(mr)), raw_macro_f1_sd=float(np.std(mr)),
        per_vendor_mean={v: float(np.mean(x)) for v, x in pv.items()},
        per_vendor_sd={v: float(np.std(x)) for v, x in pv.items()},
        pooled_accuracy_mean=float(np.mean(
            [M["E1_lovo"][f"seed_{s}"]["smoothed"]["pooled_accuracy"] for s in SEEDS])))
    save_metrics(M)


def e2_baselines(M):
    if "E2_baselines" in M:
        return
    log("E2 baselines")
    D = get_data(SEEDS[0])
    sig = summarize(D, signature_lovo(D), 0.0)
    hp = heuristic_predict(D)
    heur = {}
    for v in sorted(set(D["vendor"])):
        m = D["vendor"] == v
        heur[v] = macro_present(D["y"][m], hp[m])
    maj = {}
    for v in sorted(set(D["vendor"])):
        tr = D["vendor"] != v
        top = Counter(D["y"][tr].tolist()).most_common(1)[0][0]
        m = ~tr
        maj[v] = macro_present(D["y"][m], np.full(m.sum(), top))
    M["E2_baselines"] = dict(
        vendor_signature_lovo=dict(macro_f1_mean=sig["macro_f1_mean"],
                                   per_vendor={v: sig["per_vendor"][v]["macro_f1"] for v in sig["per_vendor"]},
                                   pooled_accuracy=sig["pooled_accuracy"]),
        heuristic_rules=dict(macro_f1_mean=float(np.mean(list(heur.values()))), per_vendor=heur),
        majority_class=dict(macro_f1_mean=float(np.mean(list(maj.values()))), per_vendor=maj))
    save_metrics(M)


def e3_in_distribution(M):
    if "E3_in_distribution" in M:
        return
    log("E3 in-distribution")
    D = get_data(SEEDS[0])
    folds = grouped_folds(D)
    yp_a = np.empty(len(D["y"]), dtype=object)
    yp_s = np.empty(len(D["y"]), dtype=object)
    for k in range(5):
        tr, te = folds != k, folds == k
        m = MessageTypeClassifier(alpha=0.3).fit(D["X"][tr], D["y"][tr], D["vendor"][tr], D["sess"][tr])
        yp_a[te] = m.predict(D["X"][te], D["sess"][te])
        yi = np.array([CI[c] for c in D["y"][tr]])
        est = make_estimator().fit(D["Xsig"][tr], yi,
                                   sample_weight=vendor_balanced_weights(yi, D["vendor"][tr]))
        yp_s[te] = np.array(MESSAGE_TYPES)[est.predict(D["Xsig"][te])]
    yp_a, yp_s = yp_a.astype(str), yp_s.astype(str)
    M["E3_in_distribution"] = dict(
        agnostic=dict(macro_f1=macro_present(D["y"], yp_a), accuracy=float((D["y"] == yp_a).mean()),
                      per_class=per_class(D["y"], yp_a)),
        vendor_signature=dict(macro_f1=macro_present(D["y"], yp_s),
                              accuracy=float((D["y"] == yp_s).mean())))
    save_metrics(M)


def e4_ablation(M):
    M.setdefault("E4_ablation", {})
    D = get_data(SEEDS[0])
    A = M["E4_ablation"]
    base = M["E1_lovo"][f"seed_{SEEDS[0]}"]
    A["full"] = base["smoothed"]["macro_f1_mean"]
    A["no_smoothing"] = base["raw"]["macro_f1_mean"]
    save_metrics(M)
    if "no_augmentation" not in A:
        log("E4 no augmentation")
        A["no_augmentation"] = summarize(D, lovo(D, augment=False, alphas=(0.3,)), 0.3)["macro_f1_mean"]
        save_metrics(M)
    if "no_vendor_balancing" not in A:
        log("E4 no vendor balancing")
        A["no_vendor_balancing"] = summarize(D, lovo(D, vbal=False, alphas=(0.3,)), 0.3)["macro_f1_mean"]
        save_metrics(M)
    fams = sorted(set(FEATURE_FAMILY.values()))
    A.setdefault("without_family", {})
    for fam in fams:
        if fam in A["without_family"]:
            continue
        log(f"E4 without family {fam}")
        cols = [i for i, nm in enumerate(D["names"]) if FEATURE_FAMILY[nm] != fam]
        A["without_family"][fam] = summarize(D, lovo(D, cols=cols, alphas=(0.3,)), 0.3)["macro_f1_mean"]
        save_metrics(M)


def e5_onboarding(M, shots=(0, 1, 2, 4, 8)):
    if "E5_onboarding" in M:
        return
    log("E5 onboarding")
    D = get_data(SEEDS[0])
    rng = np.random.default_rng(0)
    out = {}
    for held in sorted(set(D["vendor"])):
        scen = np.unique(D["scenario"][D["vendor"] == held])
        rng.shuffle(scen)
        pool = scen[:max(shots)]
        test = (D["vendor"] == held) & ~np.isin(D["scenario"], pool)
        out[held] = {}
        A = D["aug"]
        am = A["vendor"] != held
        for k in shots:
            tr = (D["vendor"] != held) | np.isin(D["scenario"], pool[:k])
            m = MessageTypeClassifier(alpha=0.3).fit(
                D["X"][tr], D["y"][tr], D["vendor"][tr], D["sess"][tr],
                X_extra=A["X"][am], y_extra=A["y"][am], v_extra=A["vendor"][am])
            yp = np.array(m.predict(D["X"][test], D["sess"][test]))
            out[held][str(k)] = macro_present(D["y"][test], yp)
        log(f"  {held}: {out[held]}")
    M["E5_onboarding"] = dict(per_vendor=out, mean={str(k): float(np.mean([out[v][str(k)] for v in out]))
                                                   for k in shots})
    save_metrics(M)


def e6_importance(M, n_rows=4000, repeats=3):
    if "E6_permutation_importance" in M:
        return
    log("E6 permutation importance")
    D = get_data(SEEDS[0])
    rng = np.random.default_rng(1)
    names = D["names"]
    drops = np.zeros(len(names))
    vendors = sorted(set(D["vendor"]))
    for held in vendors:
        tr = D["vendor"] != held
        m = MessageTypeClassifier(alpha=0.0).fit(D["X"][tr], D["y"][tr], D["vendor"][tr], D["sess"][tr])
        te = np.flatnonzero(~tr)
        te = rng.choice(te, size=min(n_rows, len(te)), replace=False)
        Xte, yte = D["X"][te], D["y"][te]
        base = macro_present(yte, np.array(MESSAGE_TYPES)[m.predict_proba(Xte).argmax(1)])
        for j in range(len(names)):
            d = 0.0
            for _ in range(repeats):
                Xp = Xte.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                d += base - macro_present(yte, np.array(MESSAGE_TYPES)[m.predict_proba(Xp).argmax(1)])
            drops[j] += d / repeats
    drops /= len(vendors)
    order = np.argsort(drops)[::-1]
    M["E6_permutation_importance"] = [(names[i], float(drops[i]), FEATURE_FAMILY[names[i]]) for i in order]
    save_metrics(M)


def e7_rule_agreement(M):
    if "E7_rule_agreement" in M:
        return
    log("E7 labelling-rule agreement")
    from labelers import label_sessions
    from sessionize import sessionize
    from simnet.scenarios import generate_dataset
    ss = sessionize(generate_dataset(scenarios_per_vendor=N_PER_VENDOR, seed=SEEDS[0]))
    labs, report = label_sessions(ss)
    agree, tot, unl = Counter(), Counter(), Counter()
    for s, l in zip(ss, labs):
        for p, r in zip(s, l):
            if not p.payload:
                continue
            tot[p.vendor] += 1
            if r is None:
                unl[p.vendor] += 1
            elif r == p.label:
                agree[p.vendor] += 1
    M["E7_rule_agreement"] = {v: dict(agreement=agree[v] / tot[v], unlabelled=unl[v] / tot[v],
                                      n=tot[v]) for v in sorted(tot)}
    M["E7_rule_agreement"]["_sessions_per_rule"] = dict(report)
    save_metrics(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(ART, exist_ok=True)
    M = {} if a.fresh else load_metrics()
    M["config"] = dict(seeds=SEEDS, scenarios_per_vendor=N_PER_VENDOR, smoothing_alpha=0.3)
    steps = dict(E7=e7_rule_agreement, E1=e1_lovo, E2=e2_baselines, E3=e3_in_distribution,
                 E4=e4_ablation, E5=e5_onboarding, E6=e6_importance)
    for k, fn in steps.items():
        if a.only and k not in a.only:
            continue
        fn(M)
    log("done")


if __name__ == "__main__":
    main()
