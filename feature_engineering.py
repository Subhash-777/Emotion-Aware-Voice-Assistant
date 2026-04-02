"""
feature_engineering.py
======================
Located at: emotion_assistant_project/feature_engineering.py

Transforms raw 294-dim feature matrices into model-ready inputs.

Pipeline (in order):
  4.1  StandardScaler        — zero mean, unit variance (fit on train only)
  4.2  VarianceThreshold     — remove near-zero variance features
  4.3  Correlation Analysis  — Pearson correlation with arousal target
                               → saves outputs/feature_correlation_heatmap.png
  4.4  PCA (conditional)     — applied only if post-filter dim > 200
                               retains 95% explained variance
  4.5  Arousal Distribution  — histogram + bin balance check
                               → saves outputs/emotion_distribution.png

Saves:
  models/scaler.pkl              — fitted StandardScaler
  models/variance_selector.pkl   — fitted VarianceThreshold selector
  models/pca.pkl                 — fitted PCA (only if applied)
  models/engineering_meta.json   — metadata: dims, pca_applied, kept_indices

Run:
    python feature_engineering.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                  # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from colorama import Fore, Style, init as colorama_init
from tabulate import tabulate

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── Thresholds ───────────────────────────────────────────────────────────────
VARIANCE_THRESHOLD    = 0.01      # remove features with variance < this
PCA_TRIGGER_DIM       = 250      # apply PCA only if surviving dims exceed this
PCA_VARIANCE_RETAINED = 0.99     # retain 95% explained variance in PCA
TOP_CORR_N            = 20        # show top N correlated features in report

# ─── Feature group labels (for heatmap axis ticks) ────────────────────────────
# Must match exact order produced by feature_extraction.py
def build_feature_names() -> list[str]:
    names = []
    # A: MFCC (240)
    for coeff in range(1, 41):
        names.append(f"MFCC_{coeff:02d}_mean")
    for coeff in range(1, 41):
        names.append(f"MFCC_{coeff:02d}_std")
    for coeff in range(1, 41):
        names.append(f"dMFCC_{coeff:02d}_mean")
    for coeff in range(1, 41):
        names.append(f"dMFCC_{coeff:02d}_std")
    for coeff in range(1, 41):
        names.append(f"d2MFCC_{coeff:02d}_mean")
    for coeff in range(1, 41):
        names.append(f"d2MFCC_{coeff:02d}_std")
    # B: Spectral (44)
    names += ["Centroid_mean", "Centroid_std"]
    names += ["Bandwidth_mean", "Bandwidth_std"]
    names += ["Rolloff_mean", "Rolloff_std"]
    for b in range(1, 8):
        names.append(f"Contrast_b{b}_mean")
    for b in range(1, 8):
        names.append(f"Contrast_b{b}_std")
    for c in range(1, 13):
        names.append(f"Chroma_{c:02d}_mean")
    for c in range(1, 13):
        names.append(f"Chroma_{c:02d}_std")
    # C: Time-domain (4)
    names += ["ZCR_mean", "ZCR_std", "RMS_mean", "RMS_std"]
    # D: Prosodic (6)
    names += ["F0_mean", "F0_std", "F0_max", "F0_min", "F0_range",
              "SpeakingRate"]
    assert len(names) == 294, f"Expected 294 names, got {len(names)}"
    return names

FEATURE_NAMES = build_feature_names()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.1 — STANDARD SCALER
# ══════════════════════════════════════════════════════════════════════════════

def fit_and_apply_scaler(
    X_train: np.ndarray,
    X_test : np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on X_train only (NEVER on test data — data leakage).
    Transform both X_train and X_test with the fitted scaler.

    StandardScaler: x' = (x - μ) / σ
      μ and σ computed from training set column-wise.

    Saves: models/scaler.pkl

    Returns:
        (X_train_scaled, X_test_scaled, fitted_scaler)
    """
    print(f"\n{Fore.CYAN}  [4.1] StandardScaler{Style.RESET_ALL}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)    # fit + transform train
    X_test_scaled  = scaler.transform(X_test)         # transform only test

    # Save scaler
    scaler_path = MODELS_DIR / "scaler.pkl"
    joblib.dump(scaler, str(scaler_path))

    print(f"       Input dim      : {X_train.shape[1]}")
    print(f"       Train mean (μ) : [{scaler.mean_[:3].round(3)} ...]")
    print(f"       Train std  (σ) : [{scaler.scale_[:3].round(3)} ...]")
    print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {scaler_path}")

    return X_train_scaled, X_test_scaled, scaler


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.2 — VARIANCE THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════

def apply_variance_threshold(
    X_train: np.ndarray,
    X_test : np.ndarray,
    threshold: float = VARIANCE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, VarianceThreshold, np.ndarray]:
    """
    Remove features whose variance across training samples is below threshold.
    Near-zero variance features carry no discriminative information and
    can destabilise gradient descent.

    Fit on training data only. Apply same mask to test.

    Saves: models/variance_selector.pkl

    Returns:
        (X_train_filtered, X_test_filtered, selector, kept_indices)
    """
    print(f"\n{Fore.CYAN}  [4.2] Variance Threshold (threshold={threshold}){Style.RESET_ALL}")

    selector = VarianceThreshold(threshold=threshold)
    X_train_filtered = selector.fit_transform(X_train)
    X_test_filtered  = selector.transform(X_test)

    kept_mask    = selector.get_support()
    kept_indices = np.where(kept_mask)[0]
    n_removed    = X_train.shape[1] - X_train_filtered.shape[1]

    # Save selector
    sel_path = MODELS_DIR / "variance_selector.pkl"
    joblib.dump(selector, str(sel_path))

    print(f"       Original dims  : {X_train.shape[1]}")
    print(f"       Removed        : {Fore.RED}{n_removed}{Style.RESET_ALL} "
          f"(variance < {threshold})")
    print(f"       Remaining dims : {Fore.GREEN}{X_train_filtered.shape[1]}{Style.RESET_ALL}")
    print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {sel_path}")

    if n_removed > 0:
        removed_names = [FEATURE_NAMES[i]
                         for i in range(len(kept_mask)) if not kept_mask[i]]
        print(f"       Removed features: {removed_names[:5]}"
              f"{'...' if len(removed_names) > 5 else ''}")

    return X_train_filtered, X_test_filtered, selector, kept_indices


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.3 — CORRELATION ANALYSIS + HEATMAP
# ══════════════════════════════════════════════════════════════════════════════

def correlation_analysis(
    X_train   : np.ndarray,
    y_train   : np.ndarray,
    kept_indices: np.ndarray,
    top_n     : int = TOP_CORR_N,
) -> pd.DataFrame:
    """
    Computes Pearson correlation between each feature and the arousal target.
    Identifies the most and least predictive features.
    Saves a styled heatmap for the top-N features.

    Outputs:
        outputs/feature_correlation_heatmap.png  — top-N correlation bar heatmap
        outputs/emotion_distribution.png          — arousal score histogram

    Returns:
        corr_df : pd.DataFrame — sorted correlation table
    """
    print(f"\n{Fore.CYAN}  [4.3] Correlation Analysis{Style.RESET_ALL}")

    # Build readable names for kept features
    kept_names = [FEATURE_NAMES[i] for i in kept_indices
                  if i < len(FEATURE_NAMES)]
    # If kept_indices has more entries than FEATURE_NAMES (e.g. after PCA)
    # fall back to generic names
    if len(kept_names) < X_train.shape[1]:
        kept_names = [f"feat_{i:03d}" for i in range(X_train.shape[1])]

    # Compute Pearson correlation of each feature with arousal
    corr_vals = np.array([
        np.corrcoef(X_train[:, i], y_train)[0, 1]
        for i in range(X_train.shape[1])
    ])
    corr_vals = np.nan_to_num(corr_vals, nan=0.0)

    corr_df = pd.DataFrame({
        "feature"    : kept_names,
        "correlation": corr_vals,
        "abs_corr"   : np.abs(corr_vals),
    }).sort_values("abs_corr", ascending=False).reset_index(drop=True)

    # ── Print top N ───────────────────────────────────────────────────────
    print(f"\n       Top {top_n} Features by |Pearson r| with Arousal:")
    top_df = corr_df.head(top_n)[["feature", "correlation"]].copy()
    top_df["correlation"] = top_df["correlation"].round(4)
    top_df["direction"] = top_df["correlation"].apply(
        lambda x: f"{Fore.RED}↑ High arousal{Style.RESET_ALL}"
                  if x > 0 else f"{Fore.BLUE}↓ Low arousal{Style.RESET_ALL}"
    )
    print(tabulate(
        top_df[["feature", "correlation"]],
        headers=["Feature", "Pearson r"],
        tablefmt="rounded_outline",
        showindex=True,
    ))

    # ── Plot 1: Horizontal bar chart — top-N correlations ─────────────────
    top_plot   = corr_df.head(top_n).copy()
    top_plot   = top_plot.sort_values("correlation")   # ascending for barh

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    colors = ["#f85149" if v > 0 else "#58a6ff"
              for v in top_plot["correlation"]]
    bars = ax.barh(
        top_plot["feature"],
        top_plot["correlation"],
        color=colors,
        edgecolor="#30363d",
        linewidth=0.5,
        height=0.75,
    )

    # Value labels on bars
    for bar, val in zip(bars, top_plot["correlation"]):
        xpos = bar.get_width() + (0.005 if val >= 0 else -0.005)
        ha   = "left" if val >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha=ha,
                fontsize=7.5, color="#e6edf3")

    ax.axvline(0, color="#30363d", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Pearson Correlation with Arousal", color="#8b949e",
                  fontsize=11)
    ax.set_title(f"Top {top_n} Features Correlated with Arousal Score",
                 color="#e6edf3", fontsize=13, fontweight="bold", pad=15)
    ax.tick_params(colors="#8b949e", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    # Legend
    patch_pos = mpatches.Patch(color="#f85149", label="Positive (↑ arousal)")
    patch_neg = mpatches.Patch(color="#58a6ff", label="Negative (↓ arousal)")
    ax.legend(handles=[patch_pos, patch_neg], facecolor="#161b22",
              edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9,
              loc="lower right")

    plt.tight_layout()
    heatmap_path = OUTPUTS_DIR / "feature_correlation_heatmap.png"
    plt.savefig(str(heatmap_path), dpi=150, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    print(f"\n       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {heatmap_path}")

    # ── Plot 2: Arousal distribution histogram ────────────────────────────
    _plot_arousal_distribution(y_train)

    return corr_df


def _plot_arousal_distribution(y_train: np.ndarray):
    """
    Saves outputs/emotion_distribution.png —
    histogram of arousal scores across training data with
    bin balance analysis and vertical strategy zone markers.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")

    # ── Left: histogram of continuous arousal scores ──
    ax1 = axes[0]
    ax1.set_facecolor("#161b22")

    n, bins, patches = ax1.hist(
        y_train, bins=30, color="#58a6ff",
        edgecolor="#0d1117", linewidth=0.5, alpha=0.85
    )

    # Color bars by strategy zone
    for patch, left_edge in zip(patches, bins[:-1]):
        if left_edge < -0.20:
            patch.set_facecolor("#58a6ff")   # ENGAGE zone — blue
        elif left_edge > 0.35:
            patch.set_facecolor("#f85149")   # CALM_DOWN zone — red
        else:
            patch.set_facecolor("#e3b341")   # NEUTRAL zone — yellow

    ax1.axvline(-0.20, color="#58a6ff", linestyle="--",
                linewidth=1.5, label="ENGAGE boundary (e < -0.20)")
    ax1.axvline(+0.35, color="#f85149", linestyle="--",
                linewidth=1.5, label="CALM_DOWN boundary (e > +0.35)")
    ax1.axvline(0.0,   color="#3fb950", linestyle="-",
                linewidth=1.8, label="Target a* = 0.0")

    ax1.set_xlabel("Arousal Score", color="#8b949e", fontsize=11)
    ax1.set_ylabel("Sample Count",  color="#8b949e", fontsize=11)
    ax1.set_title("Training Arousal Distribution",
                  color="#e6edf3", fontsize=12, fontweight="bold")
    ax1.tick_params(colors="#8b949e")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#e6edf3", fontsize=8)

    # ── Right: per-emotion mean arousal bar chart ──
    ax2 = axes[1]
    ax2.set_facecolor("#161b22")

    emotion_arousal = {
        "neutral" : 0.00, "calm"    : -0.60, "happy"  : +0.60,
        "sad"     : -0.40, "angry"  : +0.85, "fearful": +0.70,
        "disgust" : +0.20, "ps"     : +0.65,
    }
    emotions = list(emotion_arousal.keys())
    arousals = list(emotion_arousal.values())
    bar_colors = ["#f85149" if a > 0.35 else
                  "#58a6ff" if a < -0.20 else "#e3b341"
                  for a in arousals]

    bars = ax2.bar(emotions, arousals, color=bar_colors,
                   edgecolor="#30363d", linewidth=0.5)

    for bar, val in zip(bars, arousals):
        ypos = val + 0.03 if val >= 0 else val - 0.07
        ax2.text(bar.get_x() + bar.get_width() / 2, ypos,
                 f"{val:.2f}", ha="center", fontsize=8.5,
                 color="#e6edf3", fontweight="bold")

    ax2.axhline(0.0,   color="#3fb950", linewidth=1.5,
                linestyle="-", label="a* = 0.0 (target)")
    ax2.axhline(+0.35, color="#f85149", linewidth=1.0,
                linestyle="--", alpha=0.6)
    ax2.axhline(-0.20, color="#58a6ff", linewidth=1.0,
                linestyle="--", alpha=0.6)

    ax2.set_xlabel("Emotion",       color="#8b949e", fontsize=11)
    ax2.set_ylabel("Arousal Score", color="#8b949e", fontsize=11)
    ax2.set_title("Emotion → Arousal Mapping",
                  color="#e6edf3", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="#8b949e")
    ax2.set_ylim(-0.85, 1.05)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d",
               labelcolor="#e6edf3", fontsize=8)

    plt.tight_layout(pad=2.0)
    dist_path = OUTPUTS_DIR / "emotion_distribution.png"
    plt.savefig(str(dist_path), dpi=150, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {dist_path}")

    # ── Bin balance report ────────────────────────────────────────────────
    print(f"\n       Arousal Bin Balance Check:")
    engage_pct  = float(np.mean(y_train < -0.20) * 100)
    neutral_pct = float(np.mean((y_train >= -0.20) & (y_train <= 0.35)) * 100)
    calmdn_pct  = float(np.mean(y_train > 0.35) * 100)
    bin_data = [
        ["ENGAGE  (< -0.20)", f"{engage_pct:.1f}%",
         f"{Fore.YELLOW}⚠ Low{Style.RESET_ALL}" if engage_pct < 15 else "✓"],
        ["NEUTRAL (−0.20 to +0.35)", f"{neutral_pct:.1f}%",
         "✓"],
        ["CALM_DOWN (> +0.35)", f"{calmdn_pct:.1f}%",
         f"{Fore.YELLOW}⚠ Low{Style.RESET_ALL}" if calmdn_pct < 15 else "✓"],
    ]
    print(tabulate(bin_data,
                   headers=["Zone", "% of Training Data", "Balance"],
                   tablefmt="rounded_outline"))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.4 — CONDITIONAL PCA
# ══════════════════════════════════════════════════════════════════════════════

def apply_pca_if_needed(
    X_train     : np.ndarray,
    X_test      : np.ndarray,
    trigger_dim : int   = PCA_TRIGGER_DIM,
    variance    : float = PCA_VARIANCE_RETAINED,
) -> tuple[np.ndarray, np.ndarray, PCA | None, bool]:
    """
    Applies PCA only when the post-filtering feature dimension exceeds
    trigger_dim (default 200).

    PCA retains enough components to explain 95% of variance.
    This reduces redundancy in correlated MFCC bands.

    Fit on training data only. Apply same transform to test.
    Saves models/pca.pkl if applied.

    Returns:
        (X_train_out, X_test_out, pca_or_None, pca_applied_bool)
    """
    current_dim = X_train.shape[1]
    print(f"\n{Fore.CYAN}  [4.4] PCA (conditional — trigger if dim > {trigger_dim}){Style.RESET_ALL}")
    print(f"       Current dim : {current_dim}")

    if current_dim <= trigger_dim:
        print(f"       {Fore.GREEN}PCA skipped{Style.RESET_ALL} — "
              f"dim {current_dim} ≤ {trigger_dim}, no reduction needed.")
        return X_train, X_test, None, False

    print(f"       Applying PCA — retaining {variance*100:.0f}% variance...")

    pca = PCA(n_components=variance, svd_solver="full", random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)

    n_components     = pca.n_components_
    explained_total  = pca.explained_variance_ratio_.sum()

    pca_path = MODELS_DIR / "pca.pkl"
    joblib.dump(pca, str(pca_path))

    print(f"       Components retained : {Fore.GREEN}{n_components}{Style.RESET_ALL} "
          f"(from {current_dim})")
    print(f"       Variance explained  : {explained_total*100:.2f}%")
    print(f"       Dim reduction       : {current_dim} → {n_components} "
          f"({(1 - n_components/current_dim)*100:.1f}% reduction)")
    print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {pca_path}")

    # Plot PCA explained variance curve
    _plot_pca_variance(pca)

    return X_train_pca, X_test_pca, pca, True


def _plot_pca_variance(pca: PCA):
    """Plots cumulative explained variance curve for PCA."""
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.plot(range(1, len(cumvar) + 1), cumvar * 100,
            color="#58a6ff", linewidth=2, marker=".", markersize=3)
    ax.axhline(95, color="#f85149", linestyle="--",
               linewidth=1.5, label="95% threshold")
    ax.fill_between(range(1, len(cumvar) + 1), cumvar * 100,
                    alpha=0.15, color="#58a6ff")

    n95 = int(np.searchsorted(cumvar, 0.95)) + 1
    ax.axvline(n95, color="#3fb950", linestyle=":",
               linewidth=1.5, label=f"{n95} components → 95% var")

    ax.set_xlabel("Number of PCA Components", color="#8b949e", fontsize=11)
    ax.set_ylabel("Cumulative Variance Explained (%)", color="#8b949e", fontsize=11)
    ax.set_title("PCA Cumulative Explained Variance",
                 color="#e6edf3", fontsize=12, fontweight="bold")
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#161b22", edgecolor="#30363d",
              labelcolor="#e6edf3", fontsize=9)

    plt.tight_layout()
    pca_plot_path = OUTPUTS_DIR / "pca_variance_curve.png"
    plt.savefig(str(pca_plot_path), dpi=150, bbox_inches="tight",
                facecolor="#0d1117")
    plt.close()
    print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {pca_plot_path}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.5 — SAVE ENGINEERING METADATA
# ══════════════════════════════════════════════════════════════════════════════

def save_engineering_meta(
    original_dim   : int,
    post_var_dim   : int,
    final_dim      : int,
    kept_indices   : np.ndarray,
    pca_applied    : bool,
    pca_components : int | None,
    corr_df        : pd.DataFrame,
):
    """
    Saves a JSON metadata file so model_training.py and
    realtime_inference.py know the exact pipeline state.

    Saves: models/engineering_meta.json
    """
    meta = {
        "original_dim"       : int(original_dim),
        "post_variance_dim"  : int(post_var_dim),
        "final_dim"          : int(final_dim),
        "pca_applied"        : bool(pca_applied),
        "pca_components"     : int(pca_components) if pca_components else None,
        "kept_indices"       : kept_indices.tolist(),
        "top10_features"     : corr_df.head(10)["feature"].tolist(),
        "top10_correlations" : corr_df.head(10)["correlation"].round(4).tolist(),
    }
    meta_path = MODELS_DIR / "engineering_meta.json"
    with open(str(meta_path), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {meta_path}")
    return meta


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE — run_feature_engineering()
# ══════════════════════════════════════════════════════════════════════════════

def run_feature_engineering(
    features_train_path : str | Path = DATA_DIR / "features_train.npy",
    labels_train_path   : str | Path = DATA_DIR / "labels_train.npy",
    features_test_path  : str | Path = DATA_DIR / "features_test.npy",
    labels_test_path    : str | Path = DATA_DIR / "labels_test.npy",
    save_transformed    : bool = True,
) -> dict:
    """
    Full feature engineering pipeline.

    Loads raw features from Section 3, applies all transformations,
    saves transformed features back to data/ for use in model_training.py.

    Returns:
        result dict with keys:
            X_train, y_train, X_test, y_test   — transformed arrays
            scaler, selector, pca               — fitted transformers
            corr_df                             — correlation table
            meta                                — engineering metadata
    """
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  FEATURE ENGINEERING PIPELINE")
    print(f"{'═'*60}{Style.RESET_ALL}")

    # ── Load raw features ─────────────────────────────────────────────────
    for p in [features_train_path, labels_train_path,
              features_test_path, labels_test_path]:
        if not Path(p).exists():
            print(f"{Fore.RED}[ERROR]{Style.RESET_ALL} Missing: {p}")
            print(f"  Run Section 3 first:  python feature_extraction.py")
            sys.exit(1)

    X_train = np.load(str(features_train_path))
    y_train = np.load(str(labels_train_path))
    X_test  = np.load(str(features_test_path))
    y_test  = np.load(str(labels_test_path))

    original_dim = X_train.shape[1]

    print(f"\n  Loaded arrays:")
    print(f"    X_train : {X_train.shape}  |  y_train : {y_train.shape}")
    print(f"    X_test  : {X_test.shape}   |  y_test  : {y_test.shape}")
    print(f"    y range : [{y_train.min():.2f}, {y_train.max():.2f}]")

    # ── 4.1 StandardScaler ────────────────────────────────────────────────
    X_train, X_test, scaler = fit_and_apply_scaler(X_train, X_test)

    # ── 4.2 Variance Threshold ────────────────────────────────────────────
    X_train, X_test, selector, kept_indices = apply_variance_threshold(
        X_train, X_test
    )
    post_var_dim = X_train.shape[1]

    # ── 4.3 Correlation Analysis ──────────────────────────────────────────
    corr_df = correlation_analysis(X_train, y_train, kept_indices)

    # ── 4.4 PCA (conditional) ─────────────────────────────────────────────
    X_train, X_test, pca, pca_applied = apply_pca_if_needed(
        X_train, X_test
    )
    final_dim     = X_train.shape[1]
    pca_components = final_dim if pca_applied else None

    # ── 4.5 Save metadata ─────────────────────────────────────────────────
    print(f"\n{Fore.CYAN}  [4.5] Saving Engineering Metadata{Style.RESET_ALL}")
    meta = save_engineering_meta(
        original_dim   = original_dim,
        post_var_dim   = post_var_dim,
        final_dim      = final_dim,
        kept_indices   = kept_indices,
        pca_applied    = pca_applied,
        pca_components = pca_components,
        corr_df        = corr_df,
    )

    # ── Save transformed feature matrices ─────────────────────────────────
    if save_transformed:
        eng_train_path = DATA_DIR / "features_train_engineered.npy"
        eng_test_path  = DATA_DIR / "features_test_engineered.npy"
        np.save(str(eng_train_path), X_train.astype(np.float32))
        np.save(str(eng_test_path),  X_test.astype(np.float32))
        print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {eng_train_path}")
        print(f"       {Fore.GREEN}✓ Saved{Style.RESET_ALL} → {eng_test_path}")

    # ── Final Summary ──────────────────────────────────────────────────────
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  ENGINEERING SUMMARY")
    print(f"{'═'*60}{Style.RESET_ALL}")

    summary_rows = [
        ["Raw input dim",        original_dim],
        ["After variance filter",post_var_dim],
        ["PCA applied",          "Yes" if pca_applied else "No"],
        ["Final dim",            final_dim],
        ["X_train shape",        str(X_train.shape)],
        ["X_test shape",         str(X_test.shape)],
    ]
    print(tabulate(summary_rows, headers=["Step", "Value"],
                   tablefmt="rounded_outline"))

    print(f"\n  Artifacts saved to models/:")
    print(f"    scaler.pkl, variance_selector.pkl, "
          f"{'pca.pkl, ' if pca_applied else ''}engineering_meta.json")

    print(f"\n  Plots saved to outputs/:")
    print(f"    feature_correlation_heatmap.png")
    print(f"    emotion_distribution.png")
    if pca_applied:
        print(f"    pca_variance_curve.png")

    print(f"\n{Fore.GREEN}[DONE]{Style.RESET_ALL} "
          f"Ready for Section 5 — model_training.py\n")

    return {
        "X_train"  : X_train,
        "y_train"  : y_train,
        "X_test"   : X_test,
        "y_test"   : y_test,
        "scaler"   : scaler,
        "selector" : selector,
        "pca"      : pca,
        "corr_df"  : corr_df,
        "meta"     : meta,
    }


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE-TIME HELPER — used by realtime_inference.py
# ══════════════════════════════════════════════════════════════════════════════

def transform_single_vector(
    raw_vector : np.ndarray,
    scaler     : StandardScaler,
    selector   : VarianceThreshold,
    pca        : PCA | None = None,
) -> np.ndarray:
    """
    Applies the fitted engineering pipeline to a single 294-dim
    feature vector at inference time.

    Used by realtime_inference.py for live microphone input.

    Args:
        raw_vector : np.ndarray, shape (294,) — output of extract_features()
        scaler     : fitted StandardScaler from models/scaler.pkl
        selector   : fitted VarianceThreshold from models/variance_selector.pkl
        pca        : fitted PCA from models/pca.pkl (or None if not applied)

    Returns:
        transformed : np.ndarray, shape (final_dim,)
    """
    x = raw_vector.reshape(1, -1)              # (1, 294)
    x = scaler.transform(x)                    # (1, 294)
    x = selector.transform(x)                  # (1, post_var_dim)
    if pca is not None:
        x = pca.transform(x)                   # (1, pca_dim)
    return x.reshape(-1)                       # (final_dim,)


def load_transformers() -> tuple[StandardScaler, VarianceThreshold, PCA | None]:
    """
    Loads all fitted transformers from models/ directory.
    Called at inference time (realtime_inference.py, backend/main_api.py).

    Returns:
        (scaler, selector, pca_or_None)
    """
    scaler_path = MODELS_DIR / "scaler.pkl"
    sel_path    = MODELS_DIR / "variance_selector.pkl"
    pca_path    = MODELS_DIR / "pca.pkl"

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler not found at {scaler_path}. "
            f"Run feature_engineering.py first."
        )

    scaler   = joblib.load(str(scaler_path))
    selector = joblib.load(str(sel_path))
    pca      = joblib.load(str(pca_path)) if pca_path.exists() else None

    return scaler, selector, pca


if __name__ == "__main__":
    run_feature_engineering()