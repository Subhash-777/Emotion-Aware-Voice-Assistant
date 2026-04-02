"""
build_and_retrain.py
====================
Reads RAVDESS + CREMA-D + TESS from data/raw/,
maps emotions → zones, extracts 294-dim features,
trains scaler → PCA → SVC, saves to models/.

Emotion → Zone mapping:
    ENGAGE     : happy, surprised, pleasant_surprise
    NEUTRAL    : neutral, calm
    CALM_DOWN  : angry, disgust, fearful, sad, fear

Run:
    python build_and_retrain.py
    python build_and_retrain.py --data_root data/raw --out_dir models
"""

from __future__ import annotations

import argparse
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import joblib
import librosa

from sklearn.preprocessing   import StandardScaler
from sklearn.decomposition   import PCA
from sklearn.svm             import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import classification_report, confusion_matrix

warnings.filterwarnings("ignore")

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt= "%H:%M:%S",
)
log = logging.getLogger("build_retrain")

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_ROOT = Path("data/raw")
OUT_DIR   = Path("models")

# ─── Audio config (MUST match realtime_inference.py) ─────────────────────────
TARGET_SR  = 22050
WINDOW_SEC = 3.0
N_MFCC     = 40
N_FFT      = 1024
HOP_LEN    = 256

# ─── Zone definitions ─────────────────────────────────────────────────────────
ZONE_IDS = {"ENGAGE": 0, "NEUTRAL": 1, "CALM_DOWN": 2}
ZONE_LABELS = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}

EMOTION_TO_ZONE = {
    # ENGAGE — high-energy positive states
    "happy"             : "ENGAGE",
    "surprised"         : "ENGAGE",
    "pleasant_surprise" : "ENGAGE",
    "pleasant_surprised": "ENGAGE",
    # NEUTRAL — baseline / resting states
    "neutral"           : "NEUTRAL",
    "calm"              : "NEUTRAL",
    # CALM_DOWN — distressed / negative states
    "angry"             : "CALM_DOWN",
    "anger"             : "CALM_DOWN",
    "disgust"           : "CALM_DOWN",
    "fearful"           : "CALM_DOWN",
    "fear"              : "CALM_DOWN",
    "sad"               : "CALM_DOWN",
    "sadness"           : "CALM_DOWN",
}

# ─── RAVDESS emotion code map ─────────────────────────────────────────────────
RAVDESS_CODE = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# ─── CREMA-D emotion code map ─────────────────────────────────────────────────
CREMAD_CODE = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION  (identical to realtime_inference.FeatureExtractor)
# ══════════════════════════════════════════════════════════════════════════════

def normalize_audio(y: np.ndarray) -> np.ndarray:
    """Peak-normalize audio to [-1, +1] — matches realtime mic gain+clip."""
    peak = np.max(np.abs(y))
    if peak > 1e-6:
        y = y / peak
    return y


def extract_features(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray | None:
    """294-dim vector: 6×40 MFCC + chroma + contrast + tonnetz + rms + zcr"""
    try:
        y = audio.astype(np.float32)
        if len(y) < N_FFT:
            return None

        # Peak-normalize so amplitude features match realtime mic input
        y = normalize_audio(y)

        feats = []

        mfcc    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                        n_fft=N_FFT, hop_length=HOP_LEN)
        d_mfcc  = librosa.feature.delta(mfcc)
        d2_mfcc = librosa.feature.delta(mfcc, order=2)
        feats.extend([mfcc.mean(axis=1),    mfcc.std(axis=1)])
        feats.extend([d_mfcc.mean(axis=1),  d_mfcc.std(axis=1)])
        feats.extend([d2_mfcc.mean(axis=1), d2_mfcc.std(axis=1)])

        chroma = librosa.feature.chroma_stft(y=y, sr=sr,
                                              n_fft=N_FFT, hop_length=HOP_LEN)
        feats.extend([chroma.mean(axis=1), chroma.std(axis=1)])

        contrast = librosa.feature.spectral_contrast(y=y, sr=sr,
                                                      n_fft=N_FFT, hop_length=HOP_LEN)
        feats.extend([contrast.mean(axis=1), contrast.std(axis=1)])

        try:
            harm    = librosa.effects.harmonic(y)
            tonnetz = librosa.feature.tonnetz(y=harm, sr=sr)
            feats.extend([tonnetz.mean(axis=1), tonnetz.std(axis=1)])
        except Exception:
            feats.extend([np.zeros(6), np.zeros(6)])

        rms_feat = librosa.feature.rms(y=y, hop_length=HOP_LEN)
        zcr      = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LEN)
        feats.extend([
            rms_feat.mean(keepdims=True), rms_feat.std(keepdims=True),
            zcr.mean(keepdims=True),       zcr.std(keepdims=True),
        ])

        vec = np.concatenate([np.atleast_1d(f).ravel() for f in feats])
        return vec.astype(np.float32) if vec.shape[0] == 294 else None

    except Exception:
        return None


def load_and_window(wav_path: Path) -> list[np.ndarray]:
    """Load WAV, trim silence, peak-normalize, slide 3s windows."""
    try:
        audio, _ = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)

        # Trim leading/trailing silence (matches feature_extraction.py)
        audio, _ = librosa.effects.trim(audio, top_db=20)

        # Peak-normalize to [-1, +1] so amplitude features match realtime
        peak = np.max(np.abs(audio))
        if peak > 1e-6:
            audio = audio / peak

        win = int(TARGET_SR * WINDOW_SEC)
        hop = win // 2
        chunks = []
        for s in range(0, max(1, len(audio) - win + 1), hop):
            chunk = audio[s : s + win]
            if len(chunk) < win:
                chunk = np.pad(chunk, (0, win - len(chunk)))
            chunks.append(chunk)
        if not chunks:
            padded = np.pad(audio, (0, max(0, win - len(audio))))
            chunks.append(padded[:win])
        return chunks
    except Exception as e:
        log.debug("load_and_window failed for %s: %s", wav_path.name, e)
        return []


# ══════════════════════════════════════════════════════════════════════════════
# DATASET PARSERS
# ══════════════════════════════════════════════════════════════════════════════

def parse_ravdess(root: Path) -> list[tuple[Path, str]]:
    """
    RAVDESS filename: 03-01-03-01-01-01-01.wav
    Position 3 (1-indexed, split by '-') = emotion code.
    Scans root recursively for any *.wav matching this pattern.
    """
    items = []
    for wav in root.rglob("*.wav"):
        parts = wav.stem.split("-")
        if len(parts) < 7:
            continue
        code    = parts[2]
        emotion = RAVDESS_CODE.get(code)
        if emotion and emotion in EMOTION_TO_ZONE:
            items.append((wav, EMOTION_TO_ZONE[emotion]))
    log.info("RAVDESS: %d files parsed", len(items))
    return items


def parse_cremad(root: Path) -> list[tuple[Path, str]]:
    """
    CREMA-D filename: 1001_DFA_ANG_XX.wav
    3rd underscore-split field = emotion code.
    """
    items = []
    for wav in root.rglob("*.wav"):
        parts = wav.stem.split("_")
        if len(parts) < 3:
            continue
        code    = parts[2].upper()
        emotion = CREMAD_CODE.get(code)
        if emotion and emotion in EMOTION_TO_ZONE:
            items.append((wav, EMOTION_TO_ZONE[emotion]))
    log.info("CREMA-D: %d files parsed", len(items))
    return items


def parse_tess(root: Path) -> list[tuple[Path, str]]:
    """
    TESS: subfolders named OAF_angry, YAF_fear, OAF_Pleasant_surprise, etc.
    Emotion comes from the folder name (part after first underscore).
    """
    items = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        # folder name: OAF_angry → emotion = angry
        parts   = folder.name.split("_", 1)
        if len(parts) < 2:
            continue
        emotion = parts[1].lower().replace(" ", "_")
        zone    = EMOTION_TO_ZONE.get(emotion)
        if zone is None:
            log.debug("TESS: unmapped emotion '%s' in folder '%s'", emotion, folder.name)
            continue
        for wav in folder.glob("*.wav"):
            items.append((wav, zone))
    log.info("TESS: %d files parsed", len(items))
    return items


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_and_train(data_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 62)
    print("  BUILD & RETRAIN -- RAVDESS + CREMA-D + TESS -> 3-Zone SVC")
    print("=" * 62)

    # ── 1. Collect file lists ─────────────────────────────────────────────────
    all_items: list[tuple[Path, str]] = []

    ravdess_dir = data_root / "RAVDESS"
    cremad_dir  = data_root / "CREMA-D"
    tess_dir    = data_root / "TESS"

    if ravdess_dir.exists():
        all_items.extend(parse_ravdess(ravdess_dir))
    else:
        log.warning("RAVDESS dir not found: %s", ravdess_dir)

    if cremad_dir.exists():
        all_items.extend(parse_cremad(cremad_dir))
    else:
        log.warning("CREMA-D dir not found: %s", cremad_dir)

    if tess_dir.exists():
        all_items.extend(parse_tess(tess_dir))
    else:
        log.warning("TESS dir not found: %s", tess_dir)

    if not all_items:
        print("  No files found. Check --data_root path.")
        return

    log.info("Total source files collected: %d", len(all_items))

    # ── 2. Zone distribution before extraction ────────────────────────────────
    from collections import Counter
    zone_file_counts = Counter(z for _, z in all_items)
    print("\n  Source file counts per zone:")
    for z, c in sorted(zone_file_counts.items()):
        print("    %-12s %5d files" % (z, c))

    # ── 3. Extract features ───────────────────────────────────────────────────
    print("\n  Extracting features (this takes ~5-10 min for 11k+ files)...")
    X_list, y_list = [], []
    t0 = time.perf_counter()
    skipped = 0

    for i, (wav_path, zone) in enumerate(all_items):
        if i % 500 == 0 and i > 0:
            elapsed = time.perf_counter() - t0
            log.info("  Progress: %d/%d  (%.0fs elapsed)", i, len(all_items), elapsed)

        chunks = load_and_window(wav_path)
        label  = ZONE_IDS[zone]

        for chunk in chunks:
            vec = extract_features(chunk)
            if vec is not None:
                X_list.append(vec)
                y_list.append(label)
            else:
                skipped += 1

    elapsed = time.perf_counter() - t0
    log.info("Feature extraction done in %.1fs. Skipped=%d", elapsed, skipped)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    print("\n  Extracted samples (before balancing): %d  (dim=%d)" % (len(X), X.shape[1]))

    # ── 4. Final zone distribution (before balancing) ─────────────────────────
    print("\n  Sample counts per zone (before balancing):")
    for lid, lname in ZONE_LABELS.items():
        count = int((y == lid).sum())
        pct   = 100 * count / len(y)
        bar   = "#" * int(pct / 2)
        print("    %-12s %6d  (%5.1f%%)  %s" % (lname, count, pct, bar))

    # ── 4b. Downsample majority class to reduce imbalance ─────────────────────
    # Cap each class to max 2x the smallest class count for better balance
    from collections import Counter
    class_counts = Counter(y.tolist())
    min_count    = min(class_counts.values())
    max_per_class = max(min_count * 2, min_count)  # at most 2× smallest

    balanced_idx = []
    rng = np.random.RandomState(42)
    for lid in sorted(class_counts.keys()):
        class_idx = np.where(y == lid)[0]
        if len(class_idx) > max_per_class:
            chosen = rng.choice(class_idx, size=max_per_class, replace=False)
            balanced_idx.extend(chosen.tolist())
            log.info("  Downsampled %s: %d -> %d", ZONE_LABELS[lid], len(class_idx), max_per_class)
        else:
            balanced_idx.extend(class_idx.tolist())

    balanced_idx = sorted(balanced_idx)
    X = X[balanced_idx]
    y = y[balanced_idx]

    print("\n  Balanced samples: %d  (dim=%d)" % (len(X), X.shape[1]))
    print("\n  Sample counts per zone (after balancing):")
    for lid, lname in ZONE_LABELS.items():
        count = int((y == lid).sum())
        pct   = 100 * count / len(y)
        bar   = "#" * int(pct / 2)
        print("    %-12s %6d  (%5.1f%%)  %s" % (lname, count, pct, bar))

    # ── 5. Train/test split ───────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    log.info("Train=%d  Test=%d", len(X_train), len(X_test))

    # ── 6. Scaler ─────────────────────────────────────────────────────────────
    log.info("Fitting StandardScaler ...")
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_train)
    X_te_sc  = scaler.transform(X_test)

    # ── 7. PCA ────────────────────────────────────────────────────────────────
    log.info("Fitting PCA (98%% variance) ...")
    pca      = PCA(n_components=0.98, svd_solver="full", random_state=42)
    X_tr_pca = pca.fit_transform(X_tr_sc)
    X_te_pca = pca.transform(X_te_sc)
    log.info("PCA: 294 -> %d components", X_tr_pca.shape[1])

    # ── 8. SVC ────────────────────────────────────────────────────────────────
    log.info("Training SVC (C=1.0, rbf, class_weight=balanced) ...")
    clf = SVC(
        kernel       = "rbf",
        C            = 1.0,         # lower C = better generalization (was 10)
        gamma        = "scale",
        class_weight = "balanced",
        probability  = True,
        random_state = 42,
    )
    t1 = time.perf_counter()
    clf.fit(X_tr_pca, y_train)
    log.info("SVC trained in %.1fs", time.perf_counter() - t1)

    # ── 9. Evaluation ─────────────────────────────────────────────────────────
    y_pred = clf.predict(X_te_pca)
    acc    = (y_pred == y_test).mean()

    print("\n" + "-" * 62)
    print("  Test Accuracy: %.2f%%" % (acc * 100))
    print("-" * 62)
    print(classification_report(
        y_test, y_pred,
        target_names=[ZONE_LABELS[i] for i in range(3)],
    ))

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion matrix (rows=true, cols=pred):")
    hdr = "           " + "  ".join("%9s" % ZONE_LABELS[i][:9] for i in range(3))
    print(hdr)
    for i, row in enumerate(cm):
        print("  %9s  %s" % (
            ZONE_LABELS[i][:9],
            "  ".join("%9d" % v for v in row),
        ))

    # ── 10. Cross-validation ──────────────────────────────────────────────────
    log.info("Running 5-fold cross-validation ...")
    X_sc_full  = scaler.transform(X)
    X_pca_full = pca.transform(X_sc_full)
    cv = cross_val_score(
        clf, X_pca_full, y,
        cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring = "balanced_accuracy",
        n_jobs  = -1,
    )
    print("\n  5-fold CV balanced accuracy: %.2f%% +/- %.2f%%" % (
        cv.mean() * 100, cv.std() * 100
    ))

    # ── 11. Save ──────────────────────────────────────────────────────────────
    joblib.dump(scaler, str(out_dir / "scaler.pkl"))
    joblib.dump(pca,    str(out_dir / "pca.pkl"))
    joblib.dump(clf,    str(out_dir / "zone_classifier.pkl"))

    print("\n  Models saved to %s/" % out_dir)
    print("    scaler.pkl          (StandardScaler  294-dim input)")
    print("    pca.pkl             (PCA 294 -> %d)" % X_tr_pca.shape[1])
    print("    zone_classifier.pkl (SVC  n_features_in=%d)" % clf.n_features_in_)

    print("\n  realtime_inference.py is ready -- N_MFCC_REALTIME = 40")
    print("=" * 62 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out_dir",   type=Path, default=Path("models"))
    args = parser.parse_args()
    build_and_train(args.data_root, args.out_dir)