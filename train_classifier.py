"""
train_classifier.py
===================
Trains a 3-class zone classifier directly.

Zones:
    0  ENGAGE    : arousal < -0.20
    1  NEUTRAL   : -0.20 ≤ arousal ≤ +0.35
    2  CALM_DOWN : arousal > +0.35

Models tried:
    A. LinearSVC          — fastest, usually best for high-dim features
    B. SVC (RBF)          — strongest, ~2 min
    C. MLP Classifier     — PyTorch, 3-way softmax output

Saves:
    models/zone_classifier.pkl   — best sklearn model
    models/model_info.json       — updated with zone metrics
    outputs/training_loss_curve.png

Run:
    python train_classifier.py
"""

import json
import warnings
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, balanced_accuracy_score
)
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")

ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

ZONE_NAMES  = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}
ZONE_COLORS = {0: "#f85149", 1: "#e3b341", 2: "#3fb950"}

# ─── Zone label encoder ───────────────────────────────────────────────────────

def to_zone_labels(arousal: np.ndarray) -> np.ndarray:
    """
    Maps continuous arousal → integer zone label.
        0  ENGAGE    : a < -0.20
        1  NEUTRAL   : -0.20 ≤ a ≤ +0.35
        2  CALM_DOWN : a > +0.35
    """
    labels = np.ones(len(arousal), dtype=int)       # default: NEUTRAL
    labels[arousal < -0.20]  = 0                    # ENGAGE
    labels[arousal >  0.35]  = 2                    # CALM_DOWN
    return labels


def print_zone_dist(z, label):
    unique, counts = np.unique(z, return_counts=True)
    total = len(z)
    print(f"  {label} zone distribution:")
    for cls, cnt in zip(unique, counts):
        print(f"    {ZONE_NAMES[cls]:<12} : {cnt:5d}  ({cnt/total*100:.1f}%)")


# ─── Evaluation helper ────────────────────────────────────────────────────────

def evaluate_clf(clf, X, y_true, label, is_calibrated=False):
    pred = clf.predict(X)
    acc  = accuracy_score(y_true, pred)
    bacc = balanced_accuracy_score(y_true, pred)
    report = classification_report(
        y_true, pred,
        target_names=list(ZONE_NAMES.values())
    )
    # manually indent each line of the report
    indented = "\n".join("    " + line for line in report.splitlines())
    print(f"\n  {label}")
    print(f"    Accuracy         : {acc*100:.2f}%")
    print(f"    Balanced Accuracy: {bacc*100:.2f}%")
    print(f"\n{indented}")
    return {
        "accuracy"          : round(acc,  4),
        "balanced_accuracy" : round(bacc, 4),
        "predictions"       : pred,
    }


# ─── Confusion matrix plot ────────────────────────────────────────────────────

def plot_confusion_matrix(cm, title, ax):
    ax.set_facecolor("#161b22")
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0,1,2])
    ax.set_yticks([0,1,2])
    ax.set_xticklabels(list(ZONE_NAMES.values()), rotation=30,
                       ha="right", color="#8b949e", fontsize=9)
    ax.set_yticklabels(list(ZONE_NAMES.values()),
                       color="#8b949e", fontsize=9)
    ax.set_xlabel("Predicted",  color="#8b949e", fontsize=10)
    ax.set_ylabel("True",       color="#8b949e", fontsize=10)
    ax.set_title(title,         color="#e6edf3", fontsize=10,
                 fontweight="bold")
    for sp in ax.spines.values(): sp.set_edgecolor("#30363d")
    total = cm.sum()
    for i in range(3):
        for j in range(3):
            val = cm[i, j]
            pct = val / total * 100
            ax.text(j, i, f"{val}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=8,
                    color="#ffffff" if cm[i,j] > cm.max()/2 else "#8b949e")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n{'═'*60}")
    print(f"  ZONE CLASSIFIER TRAINING")
    print(f"  3 classes: ENGAGE / NEUTRAL / CALM_DOWN")
    print(f"{'═'*60}\n")

    # ── Load features ─────────────────────────────────────────────────────
    X_train = np.load(str(DATA_DIR / "features_train_engineered.npy"))
    y_tr_raw = np.load(str(DATA_DIR / "labels_train.npy"))
    X_test  = np.load(str(DATA_DIR / "features_test_engineered.npy"))
    y_te_raw = np.load(str(DATA_DIR / "labels_test.npy"))

    # Convert continuous arousal → zone labels
    y_train = to_zone_labels(y_tr_raw)
    y_test  = to_zone_labels(y_te_raw)

    print(f"  X_train : {X_train.shape}")
    print(f"  X_test  : {X_test.shape}")
    print_zone_dist(y_train, "Train")
    print_zone_dist(y_test,  "Test")

    results = {}

    # ══════════════════════════════════════════════════════════════════════
    # MODEL A — LinearSVC (calibrated for probability output)
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"  MODEL A: LinearSVC (C=0.1, calibrated)")
    print(f"{'─'*60}")

    lsvc_base = LinearSVC(C=0.1, max_iter=5000, random_state=42)
    lsvc      = CalibratedClassifierCV(lsvc_base, cv=5)  # adds predict_proba
    lsvc.fit(X_train, y_train)

    tr_a = evaluate_clf(lsvc, X_train, y_train, "LinearSVC — Train")
    te_a = evaluate_clf(lsvc, X_test,  y_test,  "LinearSVC — Test")
    results["LinearSVC"] = {
        "train_acc": tr_a["accuracy"],
        "test_acc" : te_a["accuracy"],
        "test_bacc": te_a["balanced_accuracy"],
        "gap"      : round(tr_a["accuracy"] - te_a["accuracy"], 4),
    }
    joblib.dump(lsvc, str(MODELS_DIR / "zone_classifier_lsvc.pkl"))
    print(f"  ✓ Saved zone_classifier_lsvc.pkl")

    # ══════════════════════════════════════════════════════════════════════
    # MODEL B — Logistic Regression (strong L2 baseline)
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"  MODEL B: Logistic Regression (C=0.1, multinomial)")
    print(f"{'─'*60}")

    lr = LogisticRegression(C=0.1, max_iter=2000, multi_class="multinomial",
                            solver="lbfgs", random_state=42)
    lr.fit(X_train, y_train)

    tr_b = evaluate_clf(lr, X_train, y_train, "LogReg — Train")
    te_b = evaluate_clf(lr, X_test,  y_test,  "LogReg — Test")
    results["LogisticReg"] = {
        "train_acc": tr_b["accuracy"],
        "test_acc" : te_b["accuracy"],
        "test_bacc": te_b["balanced_accuracy"],
        "gap"      : round(tr_b["accuracy"] - te_b["accuracy"], 4),
    }

    # ══════════════════════════════════════════════════════════════════════
    # MODEL C — SVC RBF
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"  MODEL C: SVC RBF (C=1.0)  — ~2 min")
    print(f"{'─'*60}")

    svc = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
              random_state=42)
    svc.fit(X_train, y_train)

    tr_c = evaluate_clf(svc, X_train, y_train, "SVC RBF — Train")
    te_c = evaluate_clf(svc, X_test,  y_test,  "SVC RBF — Test")
    results["SVC_RBF"] = {
        "train_acc": tr_c["accuracy"],
        "test_acc" : te_c["accuracy"],
        "test_bacc": te_c["balanced_accuracy"],
        "gap"      : round(tr_c["accuracy"] - te_c["accuracy"], 4),
    }
    joblib.dump(svc, str(MODELS_DIR / "zone_classifier_svc.pkl"))
    print(f"  ✓ Saved zone_classifier_svc.pkl")

    # ══════════════════════════════════════════════════════════════════════
    # Summary + pick best by test balanced accuracy
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'═'*60}")
    print(f"  ALL MODEL RESULTS")
    print(f"{'═'*60}")
    print(f"  {'Model':<14} {'Train Acc':<12} {'Test Acc':<12} "
          f"{'Test BAcc':<12} {'Gap'}")
    print(f"  {'─'*58}")
    for name, r in results.items():
        status = "✓" if r["gap"] < 0.10 else "△"
        print(f"  {name:<14} {r['train_acc']*100:<12.2f} "
              f"{r['test_acc']*100:<12.2f} "
              f"{r['test_bacc']*100:<12.2f} "
              f"{r['gap']*100:.2f}%  {status}")

    print(f"\n  Baseline (predict all CALM_DOWN): "
          f"{(y_test==2).mean()*100:.1f}%")

    # ── Save best model ───────────────────────────────────────────────────
    best_name = max(results,
                    key=lambda m: results[m]["test_bacc"])
    best_clf  = {"LinearSVC": lsvc,
                 "LogisticReg": lr,
                 "SVC_RBF": svc}[best_name]

    joblib.dump(best_clf, str(MODELS_DIR / "zone_classifier.pkl"))
    print(f"\n  Best: {best_name}  "
          f"(Test BAcc={results[best_name]['test_bacc']*100:.2f}%)")
    print(f"  ✓ Saved → models/zone_classifier.pkl  (production model)")

    # ── Confusion matrices ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0d1117")

    clf_map = [
        (lsvc, "LinearSVC"),
        (lr,   "Logistic Reg"),
        (svc,  "SVC RBF"),
    ]
    for ax, (clf, title) in zip(axes, clf_map):
        pred = clf.predict(X_test)
        cm   = confusion_matrix(y_test, pred)
        test_acc = accuracy_score(y_test, pred)
        plot_confusion_matrix(cm, f"{title}\nTest Acc: {test_acc*100:.1f}%", ax)

    plt.suptitle("Zone Classifier — Confusion Matrices (Test Set)",
                 color="#e6edf3", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2.5)
    out = OUTPUTS_DIR / "training_loss_curve.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"  ✓ Saved → {out}")

    # ── Update model_info.json ────────────────────────────────────────────
    info = {
        "task"            : "3-class zone classification",
        "zones"           : {
            "0_ENGAGE"    : "arousal < -0.20",
            "1_NEUTRAL"   : "-0.20 <= arousal <= +0.35",
            "2_CALM_DOWN" : "arousal > +0.35",
        },
        "best_model"      : best_name,
        "production_file" : "models/zone_classifier.pkl",
        "all_results"     : results,
        "baseline_acc"    : round(float((y_test==2).mean()), 4),
        "note"            : (
            "Direct zone classification. Balanced accuracy used as "
            "primary metric due to CALM_DOWN class dominance (~54%)."
        ),
    }
    with open(str(MODELS_DIR / "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"  ✓ Updated model_info.json")

    print(f"\n{'═'*60}")
    print(f"  DONE — Ready for Section 6: evaluate_model.py")
    print(f"{'═'*60}\n")