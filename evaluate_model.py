"""
evaluate_model.py
=================
Section 6 — Full evaluation of ALL trained models.

Compares every trained model in the models/ directory:

  Classifiers (3-class zone):
    - zone_classifier.pkl        (production SVC RBF)
    - zone_classifier_svc.pkl    (SVC RBF backup)
    - zone_classifier_lsvc.pkl   (Calibrated LinearSVC)

  Regressors (continuous arousal → zone via threshold):
    - mlp_regressor_best.pth     (PyTorch MLP)
    - mlp_sklearn.pkl            (sklearn MLPRegressor)
    - ridge_regressor.pkl        (Ridge regression)
    - svr_regressor.pkl          (SVR)

Evaluation Metrics:
  ─ Classification: Accuracy, Balanced Accuracy, Macro F1, Weighted F1,
                    Precision, Recall, F1 (per-class), Cohen's Kappa,
                    Matthews Correlation Coefficient (MCC),
                    Log Loss, ROC AUC (one-vs-rest)
  ─ Regression:     MSE, RMSE, MAE, R², Explained Variance
  ─ Analysis:       Confusion matrices, confidence distributions,
                    calibration curves, per-emotion breakdown,
                    model comparison leaderboard

Produces:
    outputs/model_comparison.png            — side-by-side metrics bar chart
    outputs/all_confusion_matrices.png      — confusion matrix per model
    outputs/confidence_analysis.png         — confidence & calibration
    outputs/per_emotion_boxplot.png         — per-emotion breakdown
    outputs/evaluation_report.json          — full JSON report of all models

Run:
    python evaluate_model.py
"""

import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score,
    cohen_kappa_score, matthews_corrcoef,
    log_loss, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score,
)
from tabulate import tabulate
from colorama import Fore, Style, init as colorama_init

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# ─── Zone config ─────────────────────────────────────────────────────────────
ZONE_NAMES  = ["ENGAGE", "NEUTRAL", "CALM_DOWN"]
ZONE_COLORS = ["#f85149", "#e3b341", "#3fb950"]
ZONE_IDS    = {n: i for i, n in enumerate(ZONE_NAMES)}

# ─── Dashboard theme ─────────────────────────────────────────────────────────
THEME = {
    "bg"      : "#0d1117",
    "panel"   : "#161b22",
    "border"  : "#30363d",
    "text"    : "#e6edf3",
    "subtext" : "#8b949e",
    "blue"    : "#58a6ff",
    "green"   : "#3fb950",
    "red"     : "#f85149",
    "yellow"  : "#e3b341",
    "purple"  : "#bc8cff",
    "orange"  : "#f0883e",
    "cyan"    : "#39d3f5",
}

MODEL_COLORS = [
    THEME["blue"], THEME["green"], THEME["red"],
    THEME["yellow"], THEME["purple"], THEME["orange"], THEME["cyan"],
]


# ─── Zone label encoder ───────────────────────────────────────────────────────
def to_zone_labels(arousal: np.ndarray) -> np.ndarray:
    z = np.ones(len(arousal), dtype=int)
    z[arousal < -0.20] = 0
    z[arousal >  0.35] = 2
    return z


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.1 — Discover and Load ALL Models
# ══════════════════════════════════════════════════════════════════════════════

def load_all_models():
    """
    Discovers every model file in models/ and loads them.
    Returns a list of dicts with model info.
    """
    print(f"\n{Fore.CYAN}{'═'*65}{Style.RESET_ALL}")
    print(f"  {Fore.CYAN}COMPREHENSIVE MODEL EVALUATION — Section 6{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'═'*65}{Style.RESET_ALL}\n")

    print(f"  {Fore.CYAN}[6.1]{Style.RESET_ALL} Discovering models...\n")

    models = []

    # ── Classifier: zone_classifier.pkl (production) ──────────────────────
    clf_files = [
        ("zone_classifier.pkl",      "SVC RBF (Production)",  "classifier"),
        ("zone_classifier_svc.pkl",  "SVC RBF (Backup)",      "classifier"),
        ("zone_classifier_lsvc.pkl", "LinearSVC (Calibrated)","classifier"),
    ]
    for fname, label, mtype in clf_files:
        path = MODELS_DIR / fname
        if path.exists():
            clf = joblib.load(str(path))
            models.append({
                "name"     : label,
                "file"     : fname,
                "type"     : mtype,
                "model"    : clf,
                "framework": "sklearn",
            })
            print(f"    ✅ {fname:<30} → {label} ({type(clf).__name__})")
        else:
            print(f"    ⬜ {fname:<30} → not found, skipping")

    # ── Regressor: sklearn pickles ────────────────────────────────────────
    reg_files = [
        ("mlp_sklearn.pkl",      "MLP Regressor (sklearn)"),
        ("ridge_regressor.pkl",  "Ridge Regressor"),
        ("svr_regressor.pkl",    "SVR Regressor"),
    ]
    for fname, label in reg_files:
        path = MODELS_DIR / fname
        if path.exists():
            reg = joblib.load(str(path))
            models.append({
                "name"     : label,
                "file"     : fname,
                "type"     : "regressor",
                "model"    : reg,
                "framework": "sklearn",
            })
            print(f"    ✅ {fname:<30} → {label} ({type(reg).__name__})")
        else:
            print(f"    ⬜ {fname:<30} → not found, skipping")

    # ── Regressor: PyTorch MLP ────────────────────────────────────────────
    pth_path = MODELS_DIR / "mlp_regressor_best.pth"
    if pth_path.exists():
        try:
            import torch
            from model_training import ArousalMLP
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(str(pth_path), map_location=device, weights_only=False)
            input_dim  = checkpoint["input_dim"]
            pt_model   = ArousalMLP(input_dim=input_dim).to(device)
            pt_model.load_state_dict(checkpoint["model_state_dict"])
            pt_model.eval()
            models.append({
                "name"      : "MLP Regressor (PyTorch)",
                "file"      : "mlp_regressor_best.pth",
                "type"      : "regressor",
                "model"     : pt_model,
                "framework" : "pytorch",
                "device"    : device,
                "input_dim" : input_dim,
                "params"    : pt_model.count_parameters(),
            })
            print(f"    ✅ {'mlp_regressor_best.pth':<30} → MLP Regressor (PyTorch) "
                  f"({pt_model.count_parameters():,} params)")
        except Exception as e:
            print(f"    ❌ {'mlp_regressor_best.pth':<30} → load error: {e}")

    print(f"\n    {Fore.GREEN}Total models found: {len(models)}{Style.RESET_ALL}")
    return models


def load_data():
    """Load test features and labels."""
    print(f"\n  {Fore.CYAN}[6.1b]{Style.RESET_ALL} Loading test data...\n")

    # Load pipeline components
    scaler = joblib.load(str(MODELS_DIR / "scaler.pkl"))
    pca    = joblib.load(str(MODELS_DIR / "pca.pkl"))

    # Load model_info.json for metadata
    info_path = MODELS_DIR / "model_info.json"
    model_info = {}
    if info_path.exists():
        with open(str(info_path)) as f:
            model_info = json.load(f)

    # Load engineered features (post scaler+PCA) for classifiers
    X_test_eng = np.load(str(DATA_DIR / "features_test_engineered.npy"))
    y_raw      = np.load(str(DATA_DIR / "labels_test.npy"))
    y_test     = to_zone_labels(y_raw)

    # Also load raw features for regressors that might need them
    raw_feat_path = DATA_DIR / "features_test.npy"
    X_test_raw = np.load(str(raw_feat_path)) if raw_feat_path.exists() else None

    # Load test.csv for per-emotion breakdown
    test_csv = DATA_DIR / "test.csv"
    test_df  = pd.read_csv(str(test_csv)) if test_csv.exists() else None
    if test_df is not None:
        test_df = test_df.iloc[:len(X_test_eng)].reset_index(drop=True)

    print(f"    X_test (engineered) : {X_test_eng.shape}")
    if X_test_raw is not None:
        print(f"    X_test (raw)        : {X_test_raw.shape}")
    print(f"    y_test (zones)      : {np.bincount(y_test).tolist()}")
    print(f"    y_raw range         : [{y_raw.min():.3f}, {y_raw.max():.3f}]")
    if test_df is not None:
        print(f"    test.csv rows       : {len(test_df)}")

    baseline = float(np.bincount(y_test).max() / len(y_test))
    print(f"    Majority baseline   : {baseline*100:.1f}%")

    return {
        "X_test_eng" : X_test_eng,
        "X_test_raw" : X_test_raw,
        "y_raw"      : y_raw,
        "y_test"     : y_test,
        "test_df"    : test_df,
        "scaler"     : scaler,
        "pca"        : pca,
        "model_info" : model_info,
        "baseline"   : baseline,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.2 — Compute Metrics for Each Model
# ══════════════════════════════════════════════════════════════════════════════

def predict_with_model(model_entry, data):
    """Get zone predictions and probabilities from any model type."""
    import torch

    X_eng   = data["X_test_eng"]
    y_raw   = data["y_raw"]
    y_test  = data["y_test"]

    if model_entry["type"] == "classifier":
        # Direct classifier: predict on engineered features
        clf = model_entry["model"]
        y_pred = clf.predict(X_eng)

        if hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_eng)
        elif hasattr(clf, "decision_function"):
            df_ = clf.decision_function(X_eng)
            # Softmax-like conversion
            e = np.exp(df_ - df_.max(axis=1, keepdims=True))
            y_proba = e / e.sum(axis=1, keepdims=True)
        else:
            # No probabilities available
            y_proba = np.eye(3)[y_pred]

        return y_pred, y_proba

    elif model_entry["type"] == "regressor":
        # Regressor: predict continuous arousal → convert to zones
        reg = model_entry["model"]

        if model_entry["framework"] == "pytorch":
            device = model_entry["device"]
            X_t = torch.tensor(X_eng, dtype=torch.float32).to(device)
            with torch.no_grad():
                arousal_pred = reg.predict(X_t).cpu().numpy().flatten()
        else:
            arousal_pred = reg.predict(X_eng)

        arousal_pred = np.clip(arousal_pred, -1.0, 1.0)
        y_pred = to_zone_labels(arousal_pred)

        # Build soft probabilities from distance to thresholds
        y_proba = np.zeros((len(arousal_pred), 3))
        for i, a in enumerate(arousal_pred):
            # Distance-based soft probability
            d_engage   = max(0, -0.20 - a)       # distance below -0.20
            d_calm     = max(0, a - 0.35)         # distance above +0.35
            d_neutral  = max(0, 1.0 - d_engage - d_calm)
            total = d_engage + d_neutral + d_calm + 1e-9
            y_proba[i] = [d_engage / total, d_neutral / total, d_calm / total]

        # Store arousal predictions for regression metrics
        model_entry["_arousal_pred"] = arousal_pred

        return y_pred, y_proba

    return None, None


def compute_all_metrics(model_entry, y_pred, y_proba, data):
    """Compute comprehensive metrics for a single model."""
    y_test   = data["y_test"]
    y_raw    = data["y_raw"]
    baseline = data["baseline"]

    n_samples = len(y_test)
    correct   = y_pred == y_test
    incorrect = ~correct

    # ── Classification metrics ────────────────────────────────────────────
    acc      = accuracy_score(y_test, y_pred)
    bacc     = balanced_accuracy_score(y_test, y_pred)
    f1_mac   = f1_score(y_test, y_pred, average="macro")
    f1_wt    = f1_score(y_test, y_pred, average="weighted")
    kappa    = cohen_kappa_score(y_test, y_pred)
    mcc      = matthews_corrcoef(y_test, y_pred)

    prec     = precision_score(y_test, y_pred, average=None, labels=[0,1,2])
    rec      = recall_score(y_test, y_pred, average=None, labels=[0,1,2])
    f1c      = f1_score(y_test, y_pred, average=None, labels=[0,1,2])

    cm       = confusion_matrix(y_test, y_pred)

    # Log loss and ROC AUC (require probabilities)
    try:
        ll = log_loss(y_test, y_proba, labels=[0, 1, 2])
    except Exception:
        ll = float("nan")

    try:
        roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    except Exception:
        roc_auc = float("nan")

    # Confidence scores (probability of predicted class)
    conf_scores = y_proba[np.arange(n_samples), y_pred]

    # ── Regression metrics (for regressors only) ──────────────────────────
    reg_metrics = {}
    if model_entry["type"] == "regressor" and "_arousal_pred" in model_entry:
        a_pred = model_entry["_arousal_pred"]
        reg_metrics = {
            "mse"               : float(mean_squared_error(y_raw, a_pred)),
            "rmse"              : float(np.sqrt(mean_squared_error(y_raw, a_pred))),
            "mae"               : float(mean_absolute_error(y_raw, a_pred)),
            "r2"                : float(r2_score(y_raw, a_pred)),
            "explained_variance": float(explained_variance_score(y_raw, a_pred)),
        }

    return {
        "name"          : model_entry["name"],
        "file"          : model_entry["file"],
        "model_type"    : model_entry["type"],
        "framework"     : model_entry["framework"],
        "y_pred"        : y_pred,
        "y_proba"       : y_proba,
        "conf_scores"   : conf_scores,
        "correct"       : correct,
        "cm"            : cm,
        "n_samples"     : n_samples,
        # Overall classification
        "acc"           : acc,
        "bacc"          : bacc,
        "f1_macro"      : f1_mac,
        "f1_weighted"   : f1_wt,
        "kappa"         : kappa,
        "mcc"           : mcc,
        "log_loss"      : ll,
        "roc_auc"       : roc_auc,
        "baseline"      : baseline,
        "lift"          : acc - baseline,
        # Per-class
        "prec"          : prec,
        "rec"           : rec,
        "f1c"           : f1c,
        # Confidence
        "conf_mean"     : float(conf_scores.mean()),
        "conf_correct"  : float(conf_scores[correct].mean()) if correct.sum() > 0 else 0.0,
        "conf_incorrect": float(conf_scores[incorrect].mean()) if incorrect.sum() > 0 else 0.0,
        # Regression (if applicable)
        "regression"    : reg_metrics,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.3 — Print Leaderboard
# ══════════════════════════════════════════════════════════════════════════════

def print_leaderboard(all_metrics):
    """Console leaderboard table comparing all models."""
    print(f"\n  {Fore.CYAN}[6.3]{Style.RESET_ALL} Model Comparison Leaderboard\n")

    # ── Classification leaderboard ────────────────────────────────────────
    headers = ["Model", "Acc%", "BalAcc%", "F1 Mac", "F1 Wt",
               "Kappa", "MCC", "LogLoss", "AUC", "Type"]
    rows = []
    for m in sorted(all_metrics, key=lambda x: -x["bacc"]):
        rows.append([
            m["name"],
            f"{m['acc']*100:.1f}",
            f"{m['bacc']*100:.1f}",
            f"{m['f1_macro']:.3f}",
            f"{m['f1_weighted']:.3f}",
            f"{m['kappa']:.3f}",
            f"{m['mcc']:.3f}",
            f"{m['log_loss']:.3f}" if not np.isnan(m["log_loss"]) else "N/A",
            f"{m['roc_auc']:.3f}" if not np.isnan(m["roc_auc"]) else "N/A",
            m["model_type"][:4],
        ])

    print(tabulate(rows, headers=headers, tablefmt="rounded_outline"))

    # ── Per-class breakdown for each model ────────────────────────────────
    print(f"\n  Per-Class Metrics (P / R / F1):")
    print(f"  {'─'*75}")
    for m in sorted(all_metrics, key=lambda x: -x["bacc"]):
        print(f"\n  {Fore.CYAN}{m['name']}{Style.RESET_ALL}")
        for i, zname in enumerate(ZONE_NAMES):
            sup = int((all_metrics[0]["correct"].shape[0] > 0) and True)
            print(f"    {zname:<12} P={m['prec'][i]:.3f}  "
                  f"R={m['rec'][i]:.3f}  F1={m['f1c'][i]:.3f}")

    # ── Regression metrics (for regressors) ───────────────────────────────
    regressors = [m for m in all_metrics if m["regression"]]
    if regressors:
        print(f"\n  Regression Metrics (Arousal Prediction):")
        reg_headers = ["Model", "MSE", "RMSE", "MAE", "R²", "Expl.Var"]
        reg_rows = []
        for m in sorted(regressors, key=lambda x: x["regression"]["rmse"]):
            r = m["regression"]
            reg_rows.append([
                m["name"],
                f"{r['mse']:.4f}",
                f"{r['rmse']:.4f}",
                f"{r['mae']:.4f}",
                f"{r['r2']:.4f}",
                f"{r['explained_variance']:.4f}",
            ])
        print(tabulate(reg_rows, headers=reg_headers, tablefmt="rounded_outline"))

    # ── Highlight best ────────────────────────────────────────────────────
    best = max(all_metrics, key=lambda x: x["bacc"])
    print(f"\n  🏆 {Fore.GREEN}Best Model (by Balanced Accuracy): "
          f"{best['name']} — {best['bacc']*100:.1f}%{Style.RESET_ALL}")
    print(f"     Baseline: {best['baseline']*100:.1f}%  "
          f"Lift: +{best['lift']*100:.1f}pp")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.4 — Model Comparison Bar Chart
# ══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison(all_metrics):
    """Side-by-side bar chart comparing key metrics across all models."""
    print(f"\n  {Fore.CYAN}[6.4]{Style.RESET_ALL} Plotting model_comparison.png...")

    n_models   = len(all_metrics)
    metrics_to_show = ["acc", "bacc", "f1_macro", "f1_weighted", "kappa", "mcc"]
    metric_labels   = ["Accuracy", "Bal. Accuracy", "Macro F1", "Weighted F1",
                       "Cohen's κ", "MCC"]
    n_metrics  = len(metrics_to_show)

    fig, axes = plt.subplots(1, 2, figsize=(20, max(6, n_models * 1.2)),
                             facecolor=THEME["bg"],
                             gridspec_kw={"width_ratios": [2, 1]})

    # ── Panel 1: Grouped horizontal bar chart ─────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(THEME["panel"])

    y_pos      = np.arange(n_models)
    bar_height = 0.8 / n_metrics
    model_names = [m["name"] for m in all_metrics]

    for i, (metric_key, metric_label) in enumerate(zip(metrics_to_show, metric_labels)):
        values = [m[metric_key] for m in all_metrics]
        offset = (i - n_metrics / 2 + 0.5) * bar_height
        color  = MODEL_COLORS[i % len(MODEL_COLORS)]
        bars   = ax1.barh(y_pos + offset, values, bar_height * 0.9,
                          label=metric_label, color=color, alpha=0.85,
                          edgecolor=THEME["border"])
        for bar, val in zip(bars, values):
            ax1.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va="center", fontsize=7,
                     color=THEME["text"])

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(model_names, color=THEME["text"], fontsize=9)
    ax1.set_xlim(0, 1.12)
    ax1.set_xlabel("Score", color=THEME["subtext"], fontsize=10)
    ax1.set_title("Model Comparison — Classification Metrics",
                  color=THEME["text"], fontsize=12, fontweight="bold")
    ax1.axvline(all_metrics[0]["baseline"], color=THEME["red"],
                linestyle=":", linewidth=1.5, alpha=0.7,
                label=f"Baseline ({all_metrics[0]['baseline']*100:.0f}%)")
    ax1.tick_params(colors=THEME["subtext"])
    for sp in ax1.spines.values(): sp.set_edgecolor(THEME["border"])
    ax1.legend(facecolor=THEME["panel"], edgecolor=THEME["border"],
               labelcolor=THEME["text"], fontsize=7.5, loc="lower right")
    ax1.invert_yaxis()

    # ── Panel 2: Confidence comparison ────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(THEME["panel"])

    conf_data = []
    for m in all_metrics:
        conf_data.append(m["conf_scores"])

    bp = ax2.boxplot(
        conf_data, vert=False, patch_artist=True, widths=0.6,
        medianprops=dict(color=THEME["text"], linewidth=2),
        whiskerprops=dict(color=THEME["subtext"]),
        capprops=dict(color=THEME["subtext"]),
        flierprops=dict(marker="o", color=THEME["red"], markersize=3, alpha=0.5),
    )
    for patch, color in zip(bp["boxes"],
                            MODEL_COLORS[:n_models]):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
        patch.set_edgecolor(THEME["border"])

    ax2.set_yticks(range(1, n_models + 1))
    ax2.set_yticklabels(model_names, color=THEME["text"], fontsize=9)
    ax2.set_xlabel("Prediction Confidence", color=THEME["subtext"])
    ax2.set_title("Confidence Distribution",
                  color=THEME["text"], fontsize=12, fontweight="bold")
    ax2.axvline(0.5, color=THEME["border"], linestyle=":", linewidth=1.2)
    ax2.tick_params(colors=THEME["subtext"])
    for sp in ax2.spines.values(): sp.set_edgecolor(THEME["border"])
    ax2.invert_yaxis()

    plt.tight_layout(pad=2.0)
    out = OUTPUTS_DIR / "model_comparison.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=THEME["bg"])
    plt.close()
    print(f"    {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.5 — All Confusion Matrices
# ══════════════════════════════════════════════════════════════════════════════

def plot_all_confusion_matrices(all_metrics):
    """Grid of confusion matrices — one per model."""
    print(f"\n  {Fore.CYAN}[6.5]{Style.RESET_ALL} Plotting all_confusion_matrices.png...")

    n = len(all_metrics)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows),
                             facecolor=THEME["bg"])
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, m in enumerate(all_metrics):
        ax = axes[idx]
        ax.set_facecolor(THEME["panel"])

        cm = m["cm"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(ZONE_NAMES, rotation=25, ha="right",
                           color=THEME["subtext"], fontsize=8)
        ax.set_yticklabels(ZONE_NAMES, color=THEME["subtext"], fontsize=8)
        ax.set_xlabel("Predicted", color=THEME["subtext"], fontsize=9)
        ax.set_ylabel("True",      color=THEME["subtext"], fontsize=9)

        title = (f"{m['name']}\n"
                 f"Acc={m['acc']*100:.1f}%  BAcc={m['bacc']*100:.1f}%")
        ax.set_title(title, color=THEME["text"], fontsize=9, fontweight="bold")

        for i in range(3):
            for j in range(3):
                val = cm_norm[i, j]
                cnt = cm[i, j]
                ax.text(j, i, f"{val*100:.1f}%\n({cnt})",
                        ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if val > 0.5 else THEME["subtext"],
                        fontweight="bold" if i == j else "normal")
        for sp in ax.spines.values(): sp.set_edgecolor(THEME["border"])

    # Hide unused axes
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Confusion Matrices — All Models (Test Set)",
                 color=THEME["text"], fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout(pad=2.0)
    out = OUTPUTS_DIR / "all_confusion_matrices.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=THEME["bg"])
    plt.close()
    print(f"    {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.6 — Confidence & Calibration Analysis (Best Model)
# ══════════════════════════════════════════════════════════════════════════════

def plot_confidence_analysis(best_metrics, y_test):
    """Confidence histograms, error breakdown, and calibration for best model."""
    print(f"\n  {Fore.CYAN}[6.6]{Style.RESET_ALL} Plotting confidence_analysis.png "
          f"(best: {best_metrics['name']})...")

    conf_scores = best_metrics["conf_scores"]
    correct     = best_metrics["correct"]
    incorrect   = ~correct
    y_pred      = best_metrics["y_pred"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor=THEME["bg"])

    # ── Panel 1: Confidence histogram ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(THEME["panel"])
    bins = np.linspace(0.2, 1.0, 30)
    ax1.hist(conf_scores[correct],   bins=bins, color=THEME["green"],
             alpha=0.75, label=f"Correct ({correct.sum()})", density=True)
    ax1.hist(conf_scores[incorrect], bins=bins, color=THEME["red"],
             alpha=0.75, label=f"Incorrect ({incorrect.sum()})", density=True)
    ax1.axvline(conf_scores[correct].mean(),   color=THEME["green"],
                linestyle="--", linewidth=1.5,
                label=f"μ correct={conf_scores[correct].mean():.3f}")
    if incorrect.sum() > 0:
        ax1.axvline(conf_scores[incorrect].mean(), color=THEME["red"],
                    linestyle="--", linewidth=1.5,
                    label=f"μ wrong={conf_scores[incorrect].mean():.3f}")
    ax1.set_xlabel("Prediction Confidence", color=THEME["subtext"])
    ax1.set_ylabel("Density", color=THEME["subtext"])
    ax1.set_title("Confidence Distribution\nCorrect vs Incorrect",
                  color=THEME["text"], fontsize=10, fontweight="bold")
    ax1.tick_params(colors=THEME["subtext"])
    for sp in ax1.spines.values(): sp.set_edgecolor(THEME["border"])
    ax1.legend(facecolor=THEME["panel"], edgecolor=THEME["border"],
               labelcolor=THEME["text"], fontsize=7.5)

    # ── Panel 2: Error type breakdown ─────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(THEME["panel"])
    error_pairs = {}
    for true, pred in zip(y_test[incorrect], y_pred[incorrect]):
        key = f"{ZONE_NAMES[true]}\n→{ZONE_NAMES[pred]}"
        error_pairs[key] = error_pairs.get(key, 0) + 1
    sorted_pairs = sorted(error_pairs.items(), key=lambda x: -x[1])
    if sorted_pairs:
        labels = [p[0] for p in sorted_pairs]
        counts = [p[1] for p in sorted_pairs]
        bar_colors = [THEME["red"], THEME["yellow"],
                      THEME["blue"], THEME["green"],
                      THEME["purple"], THEME["orange"]][:len(labels)]
        bars = ax2.barh(labels, counts, color=bar_colors,
                        edgecolor=THEME["border"], alpha=0.9)
        for bar, val in zip(bars, counts):
            ax2.text(val + 2, bar.get_y() + bar.get_height()/2,
                     str(val), va="center", fontsize=9, color=THEME["text"])
    ax2.set_xlabel("Error Count", color=THEME["subtext"])
    ax2.set_title(f"Error Type Breakdown\n(Total errors: {incorrect.sum()})",
                  color=THEME["text"], fontsize=10, fontweight="bold")
    ax2.tick_params(colors=THEME["subtext"])
    for sp in ax2.spines.values(): sp.set_edgecolor(THEME["border"])
    ax2.invert_yaxis()

    # ── Panel 3: Calibration curve ────────────────────────────────────────
    ax3 = axes[2]
    ax3.set_facecolor(THEME["panel"])
    bin_edges   = np.linspace(0.0, 1.0, 11)
    bin_accs    = []
    bin_confs   = []
    bin_counts  = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (conf_scores >= lo) & (conf_scores < hi)
        if mask.sum() == 0:
            bin_accs.append(np.nan); bin_confs.append(np.nan); bin_counts.append(0)
        else:
            bin_accs.append(correct[mask].mean())
            bin_confs.append(conf_scores[mask].mean())
            bin_counts.append(mask.sum())
    bin_accs = np.array(bin_accs); bin_confs = np.array(bin_confs)
    bin_counts = np.array(bin_counts)
    valid = ~np.isnan(bin_accs)

    ax3.plot([0, 1], [0, 1], color=THEME["border"], linestyle="--",
             linewidth=1.5, label="Perfect calibration")
    if valid.sum() > 0:
        ax3.scatter(bin_confs[valid], bin_accs[valid],
                    s=bin_counts[valid] / max(bin_counts[valid].max(), 1) * 300,
                    color=THEME["blue"], edgecolors=THEME["border"],
                    zorder=5, alpha=0.9, label="Model (size=count)")
        ax3.plot(bin_confs[valid], bin_accs[valid],
                 color=THEME["blue"], linewidth=1.5, alpha=0.7)
        ax3.fill_between(bin_confs[valid], bin_accs[valid], bin_confs[valid],
                         alpha=0.15, color=THEME["red"], label="Calibration gap")

    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.set_xlabel("Mean Confidence", color=THEME["subtext"])
    ax3.set_ylabel("Actual Accuracy",  color=THEME["subtext"])
    ax3.set_title("Reliability Diagram\n(Model Calibration)",
                  color=THEME["text"], fontsize=10, fontweight="bold")
    ax3.tick_params(colors=THEME["subtext"])
    for sp in ax3.spines.values(): sp.set_edgecolor(THEME["border"])
    ax3.legend(facecolor=THEME["panel"], edgecolor=THEME["border"],
               labelcolor=THEME["text"], fontsize=7.5)

    fig.suptitle(f"Confidence & Error Analysis — {best_metrics['name']}",
                 color=THEME["text"], fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2.0)
    out = OUTPUTS_DIR / "confidence_analysis.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=THEME["bg"])
    plt.close()
    print(f"    {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.7 — Per-Emotion Breakdown (Best Model)
# ══════════════════════════════════════════════════════════════════════════════

def plot_per_emotion(best_metrics, y_test, test_df):
    """Per source-emotion accuracy + confidence boxplot."""
    print(f"\n  {Fore.CYAN}[6.7]{Style.RESET_ALL} Plotting per_emotion_boxplot.png...")

    if test_df is None:
        print(f"    {Fore.YELLOW}[WARN]{Style.RESET_ALL} test.csv not available — skipping")
        return

    y_pred      = best_metrics["y_pred"]
    conf_scores = best_metrics["conf_scores"]
    correct     = best_metrics["correct"]

    # Find emotion column
    emotion_col = None
    for col in ["emotion", "emotion_label", "label", "emotion_name"]:
        if col in test_df.columns:
            emotion_col = col
            break
    if emotion_col is None:
        print(f"    {Fore.YELLOW}[WARN]{Style.RESET_ALL} No emotion column found. "
              f"Cols: {list(test_df.columns)[:8]}")
        return

    emotions    = test_df[emotion_col].values[:len(y_test)]
    unique_emos = sorted(set(emotions))

    emo_acc    = {}
    emo_conf   = {}
    emo_counts = {}

    for emo in unique_emos:
        mask = emotions == emo
        idx  = np.where(mask)[0]
        if len(idx) == 0:
            continue
        emo_acc[emo]    = correct[idx].mean()
        emo_conf[emo]   = conf_scores[idx]
        emo_counts[emo] = len(idx)

    sorted_emos = sorted(emo_acc, key=lambda e: -emo_acc[e])
    n_emos      = len(sorted_emos)

    fig, axes = plt.subplots(1, 2, figsize=(18, max(6, n_emos * 0.55 + 2)),
                             facecolor=THEME["bg"])

    # ── Panel 1: Per-emotion accuracy ─────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(THEME["panel"])
    y_pos  = np.arange(n_emos)
    accs   = [emo_acc[e] for e in sorted_emos]
    colors = [THEME["green"] if a >= 0.65 else
              THEME["yellow"] if a >= 0.50 else
              THEME["red"] for a in accs]
    bars = ax1.barh(y_pos, accs, color=colors,
                    edgecolor=THEME["border"], alpha=0.9, height=0.7)
    for bar, val, emo in zip(bars, accs, sorted_emos):
        cnt = emo_counts[emo]
        ax1.text(min(val + 0.01, 0.98), bar.get_y() + bar.get_height()/2,
                 f"{val*100:.0f}%  (n={cnt})",
                 va="center", fontsize=8.5, color=THEME["text"])
    ax1.axvline(best_metrics["acc"], color=THEME["blue"], linestyle="--",
                linewidth=1.5, label=f"Overall={best_metrics['acc']*100:.1f}%")
    ax1.axvline(best_metrics["baseline"], color=THEME["border"], linestyle=":",
                linewidth=1.2, label=f"Baseline={best_metrics['baseline']*100:.0f}%")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sorted_emos, color=THEME["subtext"], fontsize=9)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Zone Classification Accuracy", color=THEME["subtext"])
    ax1.set_title(f"Per-Emotion Accuracy — {best_metrics['name']}",
                  color=THEME["text"], fontsize=10, fontweight="bold")
    ax1.tick_params(colors=THEME["subtext"])
    for sp in ax1.spines.values(): sp.set_edgecolor(THEME["border"])
    ax1.legend(facecolor=THEME["panel"], edgecolor=THEME["border"],
               labelcolor=THEME["text"], fontsize=8)
    ax1.invert_yaxis()

    # ── Panel 2: Confidence boxplot ───────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(THEME["panel"])
    box_data = [emo_conf[e] for e in sorted_emos]
    bp = ax2.boxplot(
        box_data, vert=False, patch_artist=True, widths=0.6,
        medianprops=dict(color=THEME["text"], linewidth=2),
        boxprops=dict(facecolor=THEME["blue"], alpha=0.5,
                      edgecolor=THEME["border"]),
        whiskerprops=dict(color=THEME["subtext"]),
        capprops=dict(color=THEME["subtext"]),
        flierprops=dict(marker="o", color=THEME["red"],
                        markersize=3, alpha=0.5),
    )
    ax2.set_yticks(range(1, n_emos + 1))
    ax2.set_yticklabels(sorted_emos, color=THEME["subtext"], fontsize=9)
    ax2.set_xlabel("Prediction Confidence", color=THEME["subtext"])
    ax2.set_title("Confidence per Emotion",
                  color=THEME["text"], fontsize=10, fontweight="bold")
    ax2.axvline(0.5, color=THEME["border"], linestyle=":", linewidth=1.2)
    ax2.tick_params(colors=THEME["subtext"])
    for sp in ax2.spines.values(): sp.set_edgecolor(THEME["border"])
    ax2.invert_yaxis()

    fig.suptitle(f"Per-Emotion Zone Classification — {best_metrics['name']}",
                 color=THEME["text"], fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2.5)
    out = OUTPUTS_DIR / "per_emotion_boxplot.png"
    plt.savefig(str(out), dpi=150, bbox_inches="tight", facecolor=THEME["bg"])
    plt.close()
    print(f"    {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out}")

    # Print emotion table
    print(f"\n  Per-emotion breakdown ({best_metrics['name']}):")
    print(f"  {'Emotion':<16} {'Acc':>6} {'Conf μ':>8} {'n':>5}")
    print(f"  {'─'*38}")
    for emo in sorted_emos:
        print(f"  {emo:<16} {emo_acc[emo]*100:>5.1f}% "
              f"{np.mean(emo_conf[emo]):>8.4f} {emo_counts[emo]:>5}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.8 — Save Full Evaluation Report
# ══════════════════════════════════════════════════════════════════════════════

def save_eval_report(all_metrics, y_test):
    """Save comprehensive JSON report with all model results."""
    print(f"\n  {Fore.CYAN}[6.8]{Style.RESET_ALL} Saving evaluation_report.json...")

    report = {
        "task"              : "3-class zone classification",
        "zones"             : ZONE_NAMES,
        "test_samples"      : int(len(y_test)),
        "zone_distribution" : {ZONE_NAMES[i]: int((y_test == i).sum())
                               for i in range(3)},
        "models"            : {},
    }

    for m in sorted(all_metrics, key=lambda x: -x["bacc"]):
        model_report = {
            "file"             : m["file"],
            "type"             : m["model_type"],
            "framework"        : m["framework"],
            "classification"   : {
                "accuracy"          : round(m["acc"], 4),
                "balanced_accuracy" : round(m["bacc"], 4),
                "f1_macro"          : round(m["f1_macro"], 4),
                "f1_weighted"       : round(m["f1_weighted"], 4),
                "cohens_kappa"      : round(m["kappa"], 4),
                "mcc"               : round(m["mcc"], 4),
                "log_loss"          : round(m["log_loss"], 4) if not np.isnan(m["log_loss"]) else None,
                "roc_auc_ovr"       : round(m["roc_auc"], 4) if not np.isnan(m["roc_auc"]) else None,
                "baseline_acc"      : round(m["baseline"], 4),
                "lift_over_baseline": round(m["lift"], 4),
            },
            "per_class"        : {
                ZONE_NAMES[i]: {
                    "precision" : round(float(m["prec"][i]), 4),
                    "recall"    : round(float(m["rec"][i]),  4),
                    "f1"        : round(float(m["f1c"][i]),  4),
                    "support"   : int((y_test == i).sum()),
                }
                for i in range(3)
            },
            "confidence"       : {
                "mean_overall"   : round(m["conf_mean"], 4),
                "mean_correct"   : round(m["conf_correct"], 4),
                "mean_incorrect" : round(m["conf_incorrect"], 4),
            },
            "confusion_matrix" : m["cm"].tolist(),
        }

        if m["regression"]:
            model_report["regression"] = {
                k: round(v, 4) for k, v in m["regression"].items()
            }

        report["models"][m["name"]] = model_report

    # Identify best
    best = max(all_metrics, key=lambda x: x["bacc"])
    report["best_model"] = best["name"]
    report["best_balanced_accuracy"] = round(best["bacc"], 4)

    report["plots"] = [
        "outputs/model_comparison.png",
        "outputs/all_confusion_matrices.png",
        "outputs/confidence_analysis.png",
        "outputs/per_emotion_boxplot.png",
    ]

    out = OUTPUTS_DIR / "evaluation_report.json"
    with open(str(out), "w") as f:
        json.dump(report, f, indent=2)
    print(f"    {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {out}")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.9 — Final Summary Banner
# ══════════════════════════════════════════════════════════════════════════════

def print_final_summary(all_metrics, report):
    """Print final summary with all model results."""
    best = max(all_metrics, key=lambda x: x["bacc"])

    print(f"\n{Fore.CYAN}{'═'*65}{Style.RESET_ALL}")
    print(f"  {Fore.CYAN}COMPREHENSIVE EVALUATION COMPLETE{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'═'*65}{Style.RESET_ALL}")

    print(f"\n  Models evaluated: {len(all_metrics)}")
    print(f"  Test samples    : {best['n_samples']}")

    print(f"\n  {Fore.CYAN}{'─'*60}{Style.RESET_ALL}")
    print(f"  Summary Table:")
    print(f"  {Fore.CYAN}{'─'*60}{Style.RESET_ALL}")

    rows = []
    for m in sorted(all_metrics, key=lambda x: -x["bacc"]):
        star = "🏆 " if m["name"] == best["name"] else "   "
        rows.append([
            f"{star}{m['name']}",
            f"{m['acc']*100:.1f}%",
            f"{m['bacc']*100:.1f}%",
            f"{m['f1_macro']:.3f}",
            f"{m['kappa']:.3f}",
            m["model_type"],
        ])
    print(tabulate(rows,
                   headers=["Model", "Acc", "BalAcc", "F1Mac", "Kappa", "Type"],
                   tablefmt="rounded_outline"))

    # Best model detail
    print(f"\n  🏆 Best: {Fore.GREEN}{best['name']}{Style.RESET_ALL}")
    print(f"     Accuracy          : {best['acc']*100:.2f}%")
    print(f"     Balanced Accuracy : {best['bacc']*100:.2f}%")
    print(f"     Macro F1          : {best['f1_macro']:.4f}")
    print(f"     Cohen's Kappa     : {best['kappa']:.4f}")
    print(f"     MCC               : {best['mcc']:.4f}")
    print(f"     Baseline          : {best['baseline']*100:.1f}%")
    print(f"     Lift              : +{best['lift']*100:.1f}pp")

    print(f"\n  Zone Recall ({best['name']}):")
    for i, z in enumerate(ZONE_NAMES):
        print(f"    {z:<12} : {best['rec'][i]*100:.1f}%")

    # Regression summary
    regressors = [m for m in all_metrics if m["regression"]]
    if regressors:
        best_reg = min(regressors, key=lambda x: x["regression"]["rmse"])
        print(f"\n  Best Regressor: {Fore.GREEN}{best_reg['name']}{Style.RESET_ALL}")
        r = best_reg["regression"]
        print(f"     RMSE : {r['rmse']:.4f}  |  MAE : {r['mae']:.4f}  |  R² : {r['r2']:.4f}")

    print(f"\n  Artifacts:")
    for p in report.get("plots", []):
        print(f"    ✓ {p}")
    print(f"    ✓ outputs/evaluation_report.json")

    status = ("✅ PASS" if best["bacc"] >= 0.60
              else "⚠ MARGINAL" if best["bacc"] >= 0.50
              else "❌ BELOW TARGET")
    print(f"\n  Status: {status}  (threshold: 60% balanced accuracy)")
    print(f"\n{Fore.GREEN}[DONE]{Style.RESET_ALL} Evaluation complete.")
    print(f"{Fore.CYAN}{'═'*65}{Style.RESET_ALL}\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 6.1 — Load all models and data
    models = load_all_models()
    data   = load_data()

    if not models:
        print(f"\n  {Fore.RED}No models found in models/ directory.{Style.RESET_ALL}")
        print(f"  Run model_training.py and train_classifier.py first.\n")
        import sys; sys.exit(1)

    # 6.2 — Compute metrics for each model
    print(f"\n  {Fore.CYAN}[6.2]{Style.RESET_ALL} Evaluating all models...\n")

    all_metrics = []
    for entry in models:
        try:
            y_pred, y_proba = predict_with_model(entry, data)
            if y_pred is None:
                print(f"    ⚠ {entry['name']} — prediction failed, skipping")
                continue
            metrics = compute_all_metrics(entry, y_pred, y_proba, data)
            all_metrics.append(metrics)
            print(f"    ✅ {entry['name']:<30} "
                  f"Acc={metrics['acc']*100:.1f}%  "
                  f"BAcc={metrics['bacc']*100:.1f}%  "
                  f"F1={metrics['f1_macro']:.3f}")
        except Exception as e:
            print(f"    ❌ {entry['name']:<30} — error: {e}")

    if not all_metrics:
        print(f"\n  {Fore.RED}No models could be evaluated.{Style.RESET_ALL}\n")
        import sys; sys.exit(1)

    # 6.3 — Leaderboard
    print_leaderboard(all_metrics)

    # 6.4 — Comparison chart
    plot_model_comparison(all_metrics)

    # 6.5 — Confusion matrices
    plot_all_confusion_matrices(all_metrics)

    # 6.6 — Confidence analysis (best model)
    best = max(all_metrics, key=lambda x: x["bacc"])
    plot_confidence_analysis(best, data["y_test"])

    # 6.7 — Per-emotion breakdown
    plot_per_emotion(best, data["y_test"], data["test_df"])

    # 6.8 — Save report
    report = save_eval_report(all_metrics, data["y_test"])

    # 6.9 — Final summary
    print_final_summary(all_metrics, report)