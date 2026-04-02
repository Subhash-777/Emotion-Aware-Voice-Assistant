"""
retrain_model.py
================
Path B — Retrain scaler + PCA + SVC classifier on 294-dim features (n_mfcc=40).

Expected data layout (either works):

  Option 1 — folders per class:
    data/
      ENGAGE/      *.wav
      NEUTRAL/     *.wav
      CALM_DOWN/   *.wav

  Option 2 — flat folder + CSV manifest:
    data/
      manifest.csv    (columns: path, label)
      *.wav

Run:
    python retrain_model.py --data_dir data --out_dir models
    python retrain_model.py --data_dir data --out_dir models --n_mfcc 40
    python retrain_model.py --data_dir data --manifest data/manifest.csv
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import librosa

from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.decomposition   import PCA
from sklearn.svm             import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import classification_report, confusion_matrix

log = logging.getLogger("retrain")
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt= "%H:%M:%S",
)

# ─── Must match realtime_inference.py constants ───────────────────────────────
TARGET_SR  = 22050
WINDOW_SEC = 3.0
N_FFT      = 1024
HOP_LEN    = 256

ZONE_LABELS = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}
ZONE_IDS    = {"ENGAGE": 0, "NEUTRAL": 1, "CALM_DOWN": 2}


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTOR — identical logic to realtime_inference.FeatureExtractor
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(
    audio  : np.ndarray,
    sr     : int = TARGET_SR,
    n_mfcc : int = 40,
    n_fft  : int = N_FFT,
    hop_len: int = HOP_LEN,
) -> np.ndarray | None:
    """
    Extract feature vector from mono float32 audio.

    Dim = 6*n_mfcc + 24 + 14 + 12 + 4
       n_mfcc=25 → 204
       n_mfcc=40 → 294   (default for retraining)
    """
    try:
        y = audio.astype(np.float32)
        if len(y) < n_fft:
            return None

        feats = []

        # MFCC + delta + delta2
        mfcc    = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=n_mfcc,
            n_fft=n_fft, hop_length=hop_len,
        )
        d_mfcc  = librosa.feature.delta(mfcc)
        d2_mfcc = librosa.feature.delta(mfcc, order=2)

        feats.extend([mfcc.mean(axis=1),    mfcc.std(axis=1)])
        feats.extend([d_mfcc.mean(axis=1),  d_mfcc.std(axis=1)])
        feats.extend([d2_mfcc.mean(axis=1), d2_mfcc.std(axis=1)])

        # Chroma
        chroma = librosa.feature.chroma_stft(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_len
        )
        feats.extend([chroma.mean(axis=1), chroma.std(axis=1)])

        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop_len
        )
        feats.extend([contrast.mean(axis=1), contrast.std(axis=1)])

        # Tonnetz
        try:
            harm    = librosa.effects.harmonic(y)
            tonnetz = librosa.feature.tonnetz(y=harm, sr=sr)
            feats.extend([tonnetz.mean(axis=1), tonnetz.std(axis=1)])
        except Exception:
            feats.extend([np.zeros(6), np.zeros(6)])

        # RMS + ZCR
        rms_feat = librosa.feature.rms(y=y, hop_length=hop_len)
        zcr      = librosa.feature.zero_crossing_rate(y, hop_length=hop_len)
        feats.extend([
            rms_feat.mean(keepdims=True), rms_feat.std(keepdims=True),
            zcr.mean(keepdims=True),       zcr.std(keepdims=True),
        ])

        vec = np.concatenate([np.atleast_1d(f).ravel() for f in feats])
        return vec.astype(np.float32)

    except Exception as e:
        log.debug(f"extract_features error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _load_from_folders(data_dir: Path, n_mfcc: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Walk data_dir/CLASSNAME/*.wav
    Accepted class folder names: ENGAGE, NEUTRAL, CALM_DOWN
    Also accepts lowercase / mixed case — auto-uppercased.
    """
    X_list, y_list = [], []
    expected_dim = 6 * n_mfcc + 54

    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        label_str = class_dir.name.upper().strip()
        if label_str not in ZONE_IDS:
            log.warning(
                f"Skipping folder '{class_dir.name}' — "
                f"not in ZONE_IDS {list(ZONE_IDS.keys())}"
            )
            continue

        label_id = ZONE_IDS[label_str]
        wav_files = list(class_dir.glob("*.wav")) + \
                    list(class_dir.glob("*.WAV")) + \
                    list(class_dir.glob("*.flac"))

        log.info(f"  {label_str:<12} → {len(wav_files)} files")

        for wav in wav_files:
            try:
                audio, _ = librosa.load(str(wav), sr=TARGET_SR, mono=True)
                # Slide windows if audio > WINDOW_SEC (data augmentation)
                win_samps = int(TARGET_SR * WINDOW_SEC)
                hop_samps = win_samps // 2
                starts    = range(0, max(1, len(audio) - win_samps + 1), hop_samps)

                for s in starts:
                    chunk = audio[s : s + win_samps]
                    if len(chunk) < win_samps:
                        chunk = np.pad(chunk, (0, win_samps - len(chunk)))

                    vec = extract_features(chunk, sr=TARGET_SR, n_mfcc=n_mfcc)
                    if vec is not None and vec.shape[0] == expected_dim:
                        X_list.append(vec)
                        y_list.append(label_id)
            except Exception as e:
                log.warning(f"  Failed to process {wav.name}: {e}")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


def _load_from_manifest(
    manifest_path: Path,
    n_mfcc       : int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    CSV with columns: path (abs or relative to manifest dir), label
    label values: ENGAGE / NEUTRAL / CALM_DOWN  (or 0/1/2)
    """
    df = pd.read_csv(str(manifest_path))
    assert "path"  in df.columns, "manifest.csv must have 'path' column"
    assert "label" in df.columns, "manifest.csv must have 'label' column"

    base     = manifest_path.parent
    X_list   = []
    y_list   = []
    expected = 6 * n_mfcc + 54

    for _, row in df.iterrows():
        wav = Path(row["path"])
        if not wav.is_absolute():
            wav = base / wav

        raw_label = str(row["label"]).strip().upper()
        if raw_label in ZONE_IDS:
            label_id = ZONE_IDS[raw_label]
        elif raw_label in {"0","1","2"}:
            label_id = int(raw_label)
        else:
            log.warning(f"Unknown label '{row['label']}' for {wav.name} — skipping")
            continue

        try:
            audio, _ = librosa.load(str(wav), sr=TARGET_SR, mono=True)
            win_samps = int(TARGET_SR * WINDOW_SEC)
            if len(audio) < win_samps:
                audio = np.pad(audio, (0, win_samps - len(audio)))
            audio = audio[:win_samps]

            vec = extract_features(audio, sr=TARGET_SR, n_mfcc=n_mfcc)
            if vec is not None and vec.shape[0] == expected:
                X_list.append(vec)
                y_list.append(label_id)
        except Exception as e:
            log.warning(f"  Failed {wav.name}: {e}")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def train(
    data_dir     : Path,
    out_dir      : Path,
    n_mfcc       : int  = 40,
    pca_variance : float = 0.98,
    svc_C        : float = 10.0,
    svc_gamma    : str   = "scale",
    test_size    : float = 0.2,
    manifest     : Path | None = None,
    random_state : int   = 42,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_dim = 6 * n_mfcc + 54
    print(f"\n{'═'*60}")
    print(f"  RETRAIN — n_mfcc={n_mfcc}  →  feature_dim={expected_dim}")
    print(f"{'═'*60}\n")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    log.info("Loading and extracting features ...")
    t0 = time.perf_counter()

    if manifest is not None:
        X, y = _load_from_manifest(manifest, n_mfcc)
    else:
        X, y = _load_from_folders(data_dir, n_mfcc)

    elapsed = time.perf_counter() - t0
    log.info(
        f"Extracted {len(X)} samples  "
        f"(dim={X.shape[1] if len(X) else 0})  "
        f"in {elapsed:.1f}s"
    )

    if len(X) == 0:
        print("\n  ❌ No samples extracted. Check data_dir and folder names.")
        return

    # Class distribution
    print("\n  Class distribution:")
    for lid, lname in ZONE_LABELS.items():
        count = int((y == lid).sum())
        pct   = 100 * count / len(y)
        print(f"    {lname:<12} {count:5d}  ({pct:.1f}%)")

    # ── 2. Train / test split ─────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = test_size,
        stratify     = y,
        random_state = random_state,
    )
    log.info(
        f"Train={len(X_train)}  Test={len(X_test)}  "
        f"split={int((1-test_size)*100)}/{int(test_size*100)}"
    )

    # ── 3. Scaler ─────────────────────────────────────────────────────────────
    log.info("Fitting StandardScaler ...")
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_te_sc  = scaler.transform(X_test)

    # ── 4. PCA ────────────────────────────────────────────────────────────────
    log.info(f"Fitting PCA (variance={pca_variance}) ...")
    pca      = PCA(n_components=pca_variance, svd_solver="full",
                   random_state=random_state)
    X_tr_pca = pca.fit_transform(X_tr_sc)
    X_te_pca = pca.transform(X_te_sc)
    log.info(
        f"PCA: {X_tr_sc.shape[1]} → {X_tr_pca.shape[1]} components  "
        f"({pca_variance*100:.0f}% variance retained)"
    )

    # ── 5. Classifier ─────────────────────────────────────────────────────────
    log.info(
        f"Training SVC (C={svc_C}, gamma={svc_gamma}, "
        f"class_weight=balanced) ..."
    )
    clf = SVC(
        kernel        = "rbf",
        C             = svc_C,
        gamma         = svc_gamma,
        class_weight  = "balanced",
        probability   = True,
        random_state  = random_state,
    )

    t1 = time.perf_counter()
    clf.fit(X_tr_pca, y_train)
    log.info(f"SVC trained in {time.perf_counter()-t1:.1f}s")

    # ── 6. Evaluation ─────────────────────────────────────────────────────────
    y_pred = clf.predict(X_te_pca)
    acc    = (y_pred == y_test).mean()

    print(f"\n{'─'*60}")
    print(f"  Test Accuracy: {acc*100:.2f}%")
    print(f"{'─'*60}")
    print(classification_report(
        y_test, y_pred,
        target_names = [ZONE_LABELS[i] for i in sorted(ZONE_LABELS)],
    ))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion matrix (rows=true, cols=pred):")
    header = "         " + "  ".join(f"{ZONE_LABELS[i][:7]:>7}" for i in range(3))
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:7d}" for v in row)
        print(f"  {ZONE_LABELS[i][:7]:>7}  {row_str}")

    # ── 7. Cross-validation ───────────────────────────────────────────────────
    log.info("Running 5-fold CV on full dataset ...")
    X_sc_full  = scaler.transform(X)
    X_pca_full = pca.transform(X_sc_full)
    cv_scores  = cross_val_score(
        clf, X_pca_full, y,
        cv      = StratifiedKFold(n_splits=5, shuffle=True,
                                  random_state=random_state),
        scoring = "balanced_accuracy",
        n_jobs  = -1,
    )
    print(f"\n  5-fold CV balanced accuracy: "
          f"{cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── 8. Save models ────────────────────────────────────────────────────────
    scaler_path = out_dir / "scaler.pkl"
    pca_path    = out_dir / "pca.pkl"
    clf_path    = out_dir / "zone_classifier.pkl"

    joblib.dump(scaler, str(scaler_path))
    joblib.dump(pca,    str(pca_path))
    joblib.dump(clf,    str(clf_path))

    print(f"\n  ✅ Models saved:")
    print(f"     {scaler_path}")
    print(f"     {pca_path}")
    print(f"     {clf_path}")
    print(f"\n  ℹ  Update realtime_inference.py:")
    print(f"     N_MFCC_REALTIME = {n_mfcc}   # → feature dim = {expected_dim}")
    print(f"{'═'*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Retrain scaler + PCA + SVC classifier"
    )
    parser.add_argument(
        "--data_dir", type=Path, default=Path("data"),
        help="Root dir with ENGAGE / NEUTRAL / CALM_DOWN subfolders",
    )
    parser.add_argument(
        "--out_dir",  type=Path, default=Path("models"),
        help="Output directory for .pkl files",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="Optional CSV manifest (path,label) instead of folder layout",
    )
    parser.add_argument(
        "--n_mfcc", type=int, default=40,
        help="Number of MFCC coefficients (default=40 → 294-dim features)",
    )
    parser.add_argument(
        "--pca_var", type=float, default=0.98,
        help="PCA variance to retain (default=0.98)",
    )
    parser.add_argument(
        "--svc_C", type=float, default=10.0,
        help="SVC regularisation C (default=10)",
    )
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Fraction of data for test split (default=0.2)",
    )
    args = parser.parse_args()

    train(
        data_dir     = args.data_dir,
        out_dir      = args.out_dir,
        n_mfcc       = args.n_mfcc,
        pca_variance = args.pca_var,
        svc_C        = args.svc_C,
        test_size    = args.test_size,
        manifest     = args.manifest,
    )