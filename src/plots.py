"""
plots.py
========
Render the evaluation figures from artifacts/metrics.json (matplotlib, Agg).

  lovo_per_vendor.png      macro-F1 on each unseen vendor (mean +/- sd over 3
                           datasets) against the vendor-signature and
                           heuristic baselines
  confusion_lovo.png       pooled held-out confusion matrix, row-normalised
  per_class_f1.png         held-out F1 per message type
  ablation.png             LOVO macro-F1 with each component / family removed
  onboarding.png           macro-F1 on a new vendor vs labelled scenarios added
  importance.png           top permutation importances on unseen vendors
  abstention.png           accuracy vs coverage when low-confidence calls are
                           deferred to an analyst
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from packet import MESSAGE_TYPES

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")

# validated categorical slots (light mode) + neutrals
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
FAMILY_COLOR = {"length": BLUE, "content": ORANGE, "timing": AQUA,
                "relative": YELLOW, "context": MAGENTA}
VENDOR_SHORT = {"dnp3_scada": "DNP3", "mitsubishi_slmp": "Mitsubishi\nSLMP",
                "omron_fins": "Omron\nFINS", "rockwell_enip": "Rockwell\nEtherNet/IP",
                "schneider_umas": "Schneider\nModbus/UMAS", "siemens_s7": "Siemens\nS7comm"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
})


def _load():
    with open(os.path.join(ART, "metrics.json")) as fh:
        return json.load(fh)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(ART, name), dpi=150)
    plt.close(fig)
    return name


def plot_lovo(M):
    S = M["E1_summary"]
    vendors = sorted(S["per_vendor_mean"])
    mean = [S["per_vendor_mean"][v] for v in vendors]
    sd = [S["per_vendor_sd"][v] for v in vendors]
    x = np.arange(len(vendors))
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.bar(x, mean, 0.55, yerr=sd, color=BLUE, capsize=3, error_kw=dict(ecolor=INK2, lw=1),
           label="Agnostic model (unseen vendor)")
    for xi, m in zip(x, mean):
        ax.text(xi, m - 0.06, f"{m:.2f}", ha="center", color="white", fontsize=9.5,
                fontweight="bold")
    if "E2_baselines" in M:
        B = M["E2_baselines"]
        sig = [B["vendor_signature_lovo"]["per_vendor"][v] for v in vendors]
        heu = [B["heuristic_rules"]["per_vendor"][v] for v in vendors]
        ax.scatter(x - 0.12, sig, marker="v", s=55, color=INK, zorder=3,
                   label="Vendor-signature model (port + header bytes)")
        ax.scatter(x + 0.12, heu, marker="D", s=40, color=GRAY, edgecolor=INK2, zorder=3,
                   label="Hand-written agnostic heuristics")
    ax.set_xticks(x, [VENDOR_SHORT.get(v, v) for v in vendors])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1 (classes present)")
    ax.set_title(f"Leave-one-vendor-out: mean macro-F1 {S['smoothed_macro_f1_mean']:.2f} "
                 f"± {S['smoothed_macro_f1_sd']:.2f} over 3 datasets", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
    return _save(fig, "lovo_per_vendor.png")


def plot_confusion(M):
    e = M["E1_lovo"]["seed_11"]["smoothed"]
    C = np.array(e["pooled_confusion"], dtype=float)
    R = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.grid(False)
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    short = ["setup", "auth", "logic dl", "polling", "I/O"]
    ax.set_xticks(range(5), short)
    ax.set_yticks(range(5), short)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{R[i, j]:.2f}\n({int(C[i, j])})", ha="center", va="center",
                    fontsize=8, color="white" if R[i, j] > 0.55 else INK)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Held-out vendors pooled, dataset seed 11 (row-normalised)", loc="left",
                 fontsize=11)
    return _save(fig, "confusion_lovo.png")


def plot_per_class(M):
    e = M["E1_lovo"]["seed_11"]["smoothed"]["pooled_per_class"]
    cls = [c for c in MESSAGE_TYPES if c in e]
    f1 = [e[c]["f1"] for c in cls]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(cls))
    ax.barh(y, f1, 0.55, color=BLUE)
    for yi, v, c in zip(y, f1, cls):
        ax.text(v + 0.01, yi, f"{v:.2f}  (n={e[c]['support']})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, cls)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("F1 on unseen vendors")
    ax.set_title("Per message type (held-out vendors pooled)", loc="left")
    return _save(fig, "per_class_f1.png")


def plot_ablation(M):
    A = M.get("E4_ablation", {})
    if "full" not in A:
        return None
    items = [("Full model", A["full"])]
    for k, lab in (("no_smoothing", "− sequence smoothing"), ("no_augmentation", "− augmentation"),
                   ("no_vendor_balancing", "− vendor balancing")):
        if k in A:
            items.append((lab, A[k]))
    for fam, v in sorted(A.get("without_family", {}).items(), key=lambda kv: kv[1]):
        items.append((f"− {fam} features", v))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(items) + 1.2))
    y = np.arange(len(items))
    cols = [BLUE] + [GRAY] * (len(items) - 1)
    ax.barh(y, [v for _, v in items], 0.6, color=cols)
    for yi, (_, v) in zip(y, items):
        d = v - A["full"]
        ax.text(v + 0.005, yi, f"{v:.3f}" + ("" if yi == 0 else f"  ({d:+.3f})"),
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [k for k, _ in items])
    ax.invert_yaxis()
    lo = min(v for _, v in items)
    ax.set_xlim(max(0, lo - 0.1), A["full"] + 0.1)
    ax.set_xlabel("LOVO mean macro-F1 (dataset seed 11)")
    ax.set_title("What each component contributes", loc="left")
    return _save(fig, "ablation.png")


def plot_onboarding(M):
    E = M.get("E5_onboarding")
    if not E:
        return None
    ks = sorted(E["mean"], key=int)
    fig, ax = plt.subplots(figsize=(7, 4))
    ends = []
    for v, d in sorted(E["per_vendor"].items()):
        ax.plot([int(k) for k in ks], [d[k] for k in ks], color=GRAY, lw=1, alpha=0.8)
        ends.append([d[ks[-1]], VENDOR_SHORT.get(v, v).replace("\n", " ")])
    # de-overlap end labels: keep >= 0.05 apart, top-down
    ends.sort(key=lambda e: -e[0])
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - 0.05)
    for (yv, name), yl in zip(ends, ys):
        ax.text(int(ks[-1]) + 0.25, yl, f"{name} ({yv:.2f})", fontsize=7.5, color=INK2,
                va="center")
    ax.plot([int(k) for k in ks], [E["mean"][k] for k in ks], color=BLUE, lw=2.5, marker="o",
            ms=7, label="mean over vendors")
    for k in ks:
        ax.text(int(k), E["mean"][k] - 0.06, f"{E['mean'][k]:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks([int(k) for k in ks])
    ax.set_xlim(-0.3, int(ks[-1]) + 3.2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("labelled scenarios of the new vendor added to training")
    ax.set_ylabel("macro-F1 on that vendor")
    ax.set_title("Onboarding a new vendor", loc="left")
    ax.legend(loc="lower right")
    return _save(fig, "onboarding.png")


def plot_importance(M, top=16):
    I = M.get("E6_permutation_importance")
    if not I:
        return None
    I = I[:top]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(I))
    ax.barh(y, [d for _, d, _ in I], 0.6, color=[FAMILY_COLOR[f] for _, _, f in I])
    ax.set_yticks(y, [n for n, _, _ in I], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("drop in macro-F1 when shuffled (unseen vendors)")
    ax.set_title("Most important features", loc="left")
    from matplotlib.patches import Patch
    shown = {f for _, _, f in I}
    ax.legend(handles=[Patch(color=c, label=f) for f, c in FAMILY_COLOR.items() if f in shown],
              loc="lower right", fontsize=8.5, title="family", title_fontsize=8.5)
    return _save(fig, "importance.png")


def plot_abstention(M):
    curve = M["E1_lovo"]["seed_11"]["abstention"]
    cov = [c["coverage"] for c in curve]
    acc = [c["accuracy"] for c in curve]
    mf = [c["macro_f1"] for c in curve]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(cov, acc, color=BLUE, lw=2, marker="o", ms=7, label="accuracy")
    ax.plot(cov, mf, color=ORANGE, lw=2, marker="s", ms=7, label="macro-F1 (pooled)")
    for c_, a_, m_ in zip(cov, acc, mf):
        ax.text(c_, a_ + 0.015, f"{a_:.2f}", ha="center", fontsize=8, color=INK)
        ax.text(c_, m_ - 0.04, f"{m_:.2f}", ha="center", fontsize=8, color=INK)
    ax.invert_xaxis()
    ax.set_xlabel("coverage (fraction auto-labelled; rest deferred to analyst)")
    ax.set_ylim(min(mf) - 0.1, 1.0)
    ax.set_title("Confidence-based deferral on unseen vendors", loc="left")
    ax.legend(loc="lower right")
    return _save(fig, "abstention.png")


def render_all():
    M = _load()
    out = []
    for fn in (plot_lovo, plot_confusion, plot_per_class, plot_ablation, plot_onboarding,
               plot_importance, plot_abstention):
        try:
            r = fn(M)
            if r:
                out.append(r)
        except KeyError:
            pass
    return out


if __name__ == "__main__":
    print(render_all())
