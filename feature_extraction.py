"""
feature_extraction.py
=====================
Located at: emotion_assistant_project/feature_extraction.py

Extracts a fixed 294-dimensional acoustic feature vector per audio file.

Feature Breakdown:
  A. MFCC features         : 240  (40 MFCCs + Δ + ΔΔ, each mean+std)
  B. Spectral features     :  44  (centroid, bandwidth, rolloff,
                                   contrast×7, chroma×12 → mean+std each)
  C. Time-domain features  :   4  (ZCR + RMS → mean+std each)
  D. Prosodic features     :   6  (F0 stats×5 + speaking rate×1)
                             ────
  TOTAL                    : 294

Run (build full feature matrices from train/test CSVs):
    python feature_extraction.py

    or import for single-file inference:
        from feature_extraction import extract_features
        vec = extract_features("path/to/audio.wav")  # → np.ndarray (294,)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import librosa
import librosa.effects
import librosa.feature
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style, init as colorama_init

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

# ─── Audio constants ──────────────────────────────────────────────────────────
TARGET_SR      = 22_050          # Hz — resample everything to this
TARGET_SAMPLES = TARGET_SR * 3   # 66,150 samples = exactly 3 seconds
TOP_DB         = 20              # silence-trim threshold (dB below peak)

# ─── MFCC constants ───────────────────────────────────────────────────────────
N_MFCC      = 25
N_FFT       = 2048
HOP_LENGTH  = 512
WINDOW      = "hann"

# ─── Prosodic constants ───────────────────────────────────────────────────────
F0_FMIN   = 50    # Hz — lower bound for YIN pitch estimator
F0_FMAX   = 500   # Hz — upper bound

# ─── Feature dimension contract ───────────────────────────────────────────────
#   A. MFCC              : N_MFCC×2 (mean+std) × 3 (base, Δ, ΔΔ) = 240
#   B. Spectral centroid : 2
#   B. Spectral bandwidth: 2
#   B. Spectral rolloff  : 2
#   B. Spectral contrast : 7×2 = 14
#   B. Chroma STFT       : 12×2 = 24
#   C. Zero crossing rate: 2
#   C. RMS energy        : 2
#   D. F0 stats          : 5  (mean, std, max, min, range)
#   D. Speaking rate     : 1
FEATURE_DIM = 294


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.1 — PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio(filepath: str) -> np.ndarray:
    """
    Full preprocessing pipeline per Section 3 spec:
      3.1  Load  → librosa.load(sr=22050, mono=True)
      3.2  Trim  → librosa.effects.trim(top_db=20)
      3.3  Norm  → y / (max(|y|) + 1e-9)
      3.4  Pad/truncate to exactly 3 seconds (66,150 samples)

    Returns:
        y : np.ndarray, float32, shape (66150,)
    """
    # Step 3.1 — Load and resample to TARGET_SR
    y, sr = librosa.load(filepath, sr=TARGET_SR, mono=True)

    # Step 3.2 — Remove leading/trailing silence
    y, _ = librosa.effects.trim(y, top_db=TOP_DB)

    # Step 3.3 — Peak normalize to [-1, +1]
    y = y / (np.max(np.abs(y)) + 1e-9)

    # Step 3.4 — Pad with zeros or truncate to exactly 3 seconds
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    else:
        y = y[:TARGET_SAMPLES]

    return y.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.2 — FEATURE GROUP A: MFCC (240 dimensions)
# ══════════════════════════════════════════════════════════════════════════════

def extract_mfcc_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extracts base MFCCs, first-order delta (Δ), and second-order delta (ΔΔ).
    Each matrix is summarised with mean + std across time frames.

    Returns:
        features : np.ndarray, shape (240,)
                   [mfcc_mean(40) | mfcc_std(40) |
                    delta_mean(40) | delta_std(40) |
                    delta2_mean(40) | delta2_std(40)]
    """
    # Base MFCCs — shape (N_MFCC, T)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=WINDOW,
    )

    # First-order delta
    mfcc_delta  = librosa.feature.delta(mfcc)

    # Second-order delta (acceleration)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    def safe_stats(matrix: np.ndarray) -> np.ndarray:
        """mean + std across time axis; NaN → 0"""
        mean = np.nanmean(matrix, axis=1)
        std  = np.nanstd(matrix,  axis=1)
        mean = np.nan_to_num(mean, nan=0.0)
        std  = np.nan_to_num(std,  nan=0.0)
        return np.concatenate([mean, std])   # shape (2 × N_MFCC,)

    mfcc_feats   = safe_stats(mfcc)         # 80
    delta_feats  = safe_stats(mfcc_delta)   # 80
    delta2_feats = safe_stats(mfcc_delta2)  # 80

    return np.concatenate([mfcc_feats, delta_feats, delta2_feats])  # 240


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.3 — FEATURE GROUP B: SPECTRAL FEATURES (44 dimensions)
# ══════════════════════════════════════════════════════════════════════════════

def extract_spectral_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extracts spectral shape descriptors:

      Spectral Centroid   (2)  — centre of mass of spectrum
      Spectral Bandwidth  (2)  — spread around centroid
      Spectral Rolloff    (2)  — frequency below which 85% energy lies
      Spectral Contrast   (14) — valley-to-peak contrast in 7 sub-bands
      Chroma STFT         (24) — 12 pitch-class energy bins × mean+std

    Returns:
        features : np.ndarray, shape (44,)
    """
    def stats1d(arr: np.ndarray) -> np.ndarray:
        """Flatten 1D/2D → mean + std across frames, NaN-safe."""
        arr = np.nan_to_num(arr, nan=0.0)
        return np.array([arr.mean(), arr.std()])

    def stats2d(matrix: np.ndarray) -> np.ndarray:
        """Per-row mean + std across frames for a 2D feature matrix."""
        mean = np.nanmean(matrix, axis=1)
        std  = np.nanstd(matrix,  axis=1)
        return np.concatenate([
            np.nan_to_num(mean, nan=0.0),
            np.nan_to_num(std,  nan=0.0)
        ])

    # ── Spectral Centroid (2) ──────────────────────────────────────────────
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]                               # shape (T,)
    sc_feats = stats1d(centroid)       # 2

    # ── Spectral Bandwidth (2) ────────────────────────────────────────────
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH
    )[0]
    bw_feats = stats1d(bandwidth)      # 2

    # ── Spectral Rolloff (2) ──────────────────────────────────────────────
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, roll_percent=0.85
    )[0]
    ro_feats = stats1d(rolloff)        # 2

    # ── Spectral Contrast (14) ────────────────────────────────────────────
    # 7 frequency sub-bands, each with a valley-to-peak contrast value
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_bands=6
    )                                  # shape (7, T)
    ct_feats = stats2d(contrast)       # 14

    # ── Chroma STFT (24) ──────────────────────────────────────────────────
    # 12 pitch classes (C, C#, D, ..., B) — captures tonal/melodic content
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_chroma=12
    )                                  # shape (12, T)
    ch_feats = stats2d(chroma)         # 24

    return np.concatenate([sc_feats, bw_feats, ro_feats, ct_feats, ch_feats])  # 44


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.4 — FEATURE GROUP C: TIME-DOMAIN FEATURES (4 dimensions)
# ══════════════════════════════════════════════════════════════════════════════

def extract_time_domain_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extracts waveform-level temporal statistics:

      Zero Crossing Rate (2) — rate of sign changes → noisiness indicator
      RMS Energy         (2) — loudness / intensity proxy

    Returns:
        features : np.ndarray, shape (4,)
    """
    # ── Zero Crossing Rate (2) ────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]                               # shape (T,)
    zcr = np.nan_to_num(zcr, nan=0.0)
    zcr_feats = np.array([zcr.mean(), zcr.std()])   # 2

    # ── RMS Energy (2) ───────────────────────────────────────────────────
    rms = librosa.feature.rms(
        y=y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]                               # shape (T,)
    rms = np.nan_to_num(rms, nan=0.0)
    rms_feats = np.array([rms.mean(), rms.std()])   # 2

    return np.concatenate([zcr_feats, rms_feats])   # 4


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.5 — FEATURE GROUP D: PROSODIC FEATURES (6 dimensions)
# ══════════════════════════════════════════════════════════════════════════════

def extract_prosodic_features(y: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extracts pitch (F0) and rhythmic features — most arousal-sensitive group.

    F0 via YIN algorithm (librosa.yin):
      Outputs frame-wise fundamental frequency estimates.
      Unvoiced frames are returned as 0 Hz — excluded from statistics.

    Features:
      F0 mean   (1) — average pitch over voiced frames
      F0 std    (1) — pitch variability (high in excited/angry speech)
      F0 max    (1) — peak pitch (correlates with arousal peaks)
      F0 min    (1) — lowest voiced pitch
      F0 range  (1) — max - min (prosodic expressiveness)
      Speak rate(1) — RMS energy peaks per second (syllable rate proxy)

    Returns:
        features : np.ndarray, shape (6,)
    """
    # ── F0 via YIN ────────────────────────────────────────────────────────
    f0 = librosa.yin(
        y,
        fmin=F0_FMIN,
        fmax=F0_FMAX,
        sr=sr,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
    )                                  # shape (T,), Hz per frame

    # Mask out unvoiced frames (YIN returns values near fmin for unvoiced)
    voiced_mask = f0 > (F0_FMIN + 5)  # strictly above fmin+5Hz = voiced
    f0_voiced   = f0[voiced_mask]

    if len(f0_voiced) > 0:
        f0_mean  = float(np.mean(f0_voiced))
        f0_std   = float(np.std(f0_voiced))
        f0_max   = float(np.max(f0_voiced))
        f0_min   = float(np.min(f0_voiced))
        f0_range = f0_max - f0_min
    else:
        # Fully unvoiced (whisper, noise) → zero all
        f0_mean = f0_std = f0_max = f0_min = f0_range = 0.0

    # ── Speaking Rate (syllable proxy) ───────────────────────────────────
    # Count RMS energy peaks above mean+0.5*std → approximates syllable rate
    rms = librosa.feature.rms(
        y=y, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    rms = np.nan_to_num(rms, nan=0.0)
    threshold       = rms.mean() + 0.5 * rms.std()
    above_threshold = (rms > threshold).astype(int)

    # Count rising edges (0→1 transitions) = approx. syllable onsets
    peaks = int(np.sum(np.diff(above_threshold) == 1))
    duration_sec    = TARGET_SAMPLES / sr              # always 3.0
    speaking_rate   = peaks / max(duration_sec, 1e-9)  # peaks per second

    return np.array([
        f0_mean, f0_std, f0_max, f0_min, f0_range,
        speaking_rate
    ], dtype=np.float32)               # 6


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.6 — MASTER FEATURE EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(filepath: str) -> np.ndarray:
    """
    Full pipeline: WAV file → 294-dimensional feature vector.

    Pipeline:
        1. Preprocess (load, trim, normalize, pad/truncate)
        2. Extract MFCC group         (240 dims)
        3. Extract Spectral group     ( 44 dims)
        4. Extract Time-domain group  (  4 dims)
        5. Extract Prosodic group     (  6 dims)
        6. Concatenate → (294,) vector
        7. Replace any NaN/Inf with 0

    Args:
        filepath : str — path to any WAV file

    Returns:
        features : np.ndarray, float32, shape (294,)

    Raises:
        RuntimeError if feature dimension != 294
    """
    # Step 1 — Preprocess
    y = preprocess_audio(filepath)

    # Step 2–5 — Extract all groups
    mfcc_feats     = extract_mfcc_features(y)        # (240,)
    spectral_feats = extract_spectral_features(y)    # ( 44,)
    time_feats     = extract_time_domain_features(y) # (  4,)
    prosodic_feats = extract_prosodic_features(y)    # (  6,)

    # Step 6 — Concatenate
    feature_vector = np.concatenate([
        mfcc_feats,
        spectral_feats,
        time_feats,
        prosodic_feats,
    ]).astype(np.float32)

    # Step 7 — Sanitize (NaN from unvoiced/silence → 0)
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Dimension contract check ───────────────────────────────────────────
    if feature_vector.shape[0] != FEATURE_DIM:
        raise RuntimeError(
            f"Feature dimension mismatch: expected {FEATURE_DIM}, "
            f"got {feature_vector.shape[0]}\n"
            f"  MFCC: {mfcc_feats.shape[0]}, "
            f"Spectral: {spectral_feats.shape[0]}, "
            f"Time: {time_feats.shape[0]}, "
            f"Prosodic: {prosodic_feats.shape[0]}"
        )

    return feature_vector


def extract_features_with_preview(filepath: str) -> tuple[np.ndarray, dict]:
    """
    Same as extract_features() but also returns a preview dict
    for dashboard display (MFCC preview, F0 mean, RMS energy).

    Returns:
        (feature_vector, preview_dict)

        preview_dict keys:
            mfcc_preview  : list[float] — first 13 MFCC means
            f0_mean       : float
            rms_energy    : float
    """
    y = preprocess_audio(filepath)

    mfcc_feats     = extract_mfcc_features(y)
    spectral_feats = extract_spectral_features(y)
    time_feats     = extract_time_domain_features(y)
    prosodic_feats = extract_prosodic_features(y)

    feature_vector = np.concatenate([
        mfcc_feats, spectral_feats, time_feats, prosodic_feats
    ]).astype(np.float32)
    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    # Build dashboard preview
    # MFCC means are the first N_MFCC values of the 240-dim mfcc_feats block
    mfcc_means   = mfcc_feats[:N_MFCC].tolist()        # first 40 means
    preview_dict = {
        "mfcc_preview": mfcc_means[:13],               # first 13 for display
        "f0_mean"     : float(prosodic_feats[0]),       # index 0 = f0_mean
        "rms_energy"  : float(time_feats[2]),           # index 2 of time group
                                                        # = rms_mean
    }

    return feature_vector, preview_dict


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.7 — BATCH FEATURE MATRIX BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_feature_matrix(
    csv_path       : str | Path,
    output_prefix  : str,
    use_augmented  : bool = True,
    max_workers    : int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reads a dataset CSV (train.csv or test.csv) and extracts features
    for every file, building NumPy matrices.

    Args:
        csv_path      : path to CSV (must have 'filepath' and 'arousal' columns)
        output_prefix : "train" or "test" — determines output filenames
        use_augmented : if True and csv_path is train.csv, checks for
                        train_augmented.csv and uses that instead
        max_workers   : number of threads for parallel extraction (1 = serial)

    Saves:
        data/features_{prefix}.npy   shape (N, 294)
        data/labels_{prefix}.npy     shape (N,)

    Returns:
        (X, y) — feature matrix and label array
    """
    csv_path = Path(csv_path)

    # Use augmented CSV if available and requested
    if use_augmented and output_prefix == "train":
        aug_path = csv_path.parent / "train_augmented.csv"
        if aug_path.exists():
            print(f"  {Fore.CYAN}[INFO]{Style.RESET_ALL} "
                  f"Using augmented CSV: {aug_path.name}")
            csv_path = aug_path

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  BUILDING FEATURE MATRIX — {output_prefix.upper()}")
    print(f"{'═'*60}{Style.RESET_ALL}")
    print(f"  Input CSV   : {csv_path.name}")
    print(f"  Total files : {Fore.GREEN}{len(df)}{Style.RESET_ALL}")
    print(f"  Feature dim : {FEATURE_DIM}")

    features_list = []
    labels_list   = []
    failed_files  = []

    for idx, row in tqdm(df.iterrows(), total=len(df),
                         desc=f"  Extracting [{output_prefix}]",
                         ncols=80, colour="green"):
        filepath = row["filepath"]
        arousal  = float(row["arousal"])

        if not os.path.exists(filepath):
            failed_files.append(filepath)
            continue

        try:
            vec = extract_features(filepath)
            features_list.append(vec)
            labels_list.append(arousal)
        except Exception as e:
            failed_files.append(filepath)
            # Don't crash on a single bad file — skip and continue
            continue

    if len(features_list) == 0:
        raise RuntimeError(
            f"No features extracted. Check that audio files exist at paths "
            f"listed in {csv_path}."
        )

    # ── Stack into matrices ────────────────────────────────────────────────
    X = np.stack(features_list, axis=0).astype(np.float32)  # (N, 294)
    y = np.array(labels_list, dtype=np.float32)              # (N,)

    # ── Save ──────────────────────────────────────────────────────────────
    feat_path  = DATA_DIR / f"features_{output_prefix}.npy"
    label_path = DATA_DIR / f"labels_{output_prefix}.npy"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(str(feat_path),  X)
    np.save(str(label_path), y)

    # ── Report ────────────────────────────────────────────────────────────
    print(f"\n  {Fore.GREEN}✓ Extracted:{Style.RESET_ALL}")
    print(f"    X shape : {X.shape}  (files × features)")
    print(f"    y shape : {y.shape}")
    print(f"    y range : [{y.min():.2f}, {y.max():.2f}]")
    print(f"    Saved   → {feat_path}")
    print(f"    Saved   → {label_path}")

    if failed_files:
        print(f"\n  {Fore.YELLOW}[WARN]{Style.RESET_ALL} "
              f"{len(failed_files)} files skipped (missing or unreadable):")
        for f in failed_files[:5]:
            print(f"    {f}")
        if len(failed_files) > 5:
            print(f"    ... and {len(failed_files) - 5} more")

    # ── Sanity checks ─────────────────────────────────────────────────────
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())
    if nan_count > 0 or inf_count > 0:
        print(f"\n  {Fore.YELLOW}[WARN]{Style.RESET_ALL} "
              f"Matrix contains {nan_count} NaN and {inf_count} Inf values.")
        print(f"  These will be handled by StandardScaler in feature_engineering.py")

    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.8 — FEATURE DIMENSION VERIFICATION UTILITY
# ══════════════════════════════════════════════════════════════════════════════

def verify_feature_dimensions(verbose: bool = True) -> bool:
    """
    Generates a synthetic 3-second signal and verifies that
    extract_features() produces exactly 294 dimensions.

    Used as a fast pre-flight check — no real audio file needed.

    Returns:
        True if dimension is correct, False otherwise.
    """
    print(f"\n  {Fore.CYAN}[DIM CHECK]{Style.RESET_ALL} Verifying 294-dim contract...")

    # Create a synthetic voiced signal (sine wave at 220 Hz + harmonics)
    t    = np.linspace(0, 3.0, TARGET_SAMPLES)
    y    = (0.5 * np.sin(2 * np.pi * 220 * t) +
            0.3 * np.sin(2 * np.pi * 440 * t) +
            0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    mfcc_f     = extract_mfcc_features(y)
    spectral_f = extract_spectral_features(y)
    time_f     = extract_time_domain_features(y)
    prosodic_f = extract_prosodic_features(y)

    dims = {
        "MFCC (A)"          : mfcc_f.shape[0],
        "Spectral (B)"      : spectral_f.shape[0],
        "Time-domain (C)"   : time_f.shape[0],
        "Prosodic (D)"      : prosodic_f.shape[0],
    }
    total = sum(dims.values())

    if verbose:
        from tabulate import tabulate
        rows = [[k, v, "✓" if v > 0 else "✗"] for k, v in dims.items()]
        rows.append(["─────────────────", "───", "───"])
        rows.append(["TOTAL", total,
                     f"{Fore.GREEN}✓ 294{Style.RESET_ALL}"
                     if total == 294 else f"{Fore.RED}✗ {total}{Style.RESET_ALL}"])
        print(tabulate(rows, headers=["Group", "Dims", "Status"],
                       tablefmt="rounded_outline"))

    if total != FEATURE_DIM:
        print(f"\n  {Fore.RED}[FAIL]{Style.RESET_ALL} "
              f"Expected {FEATURE_DIM} dimensions, got {total}.")
        return False

    print(f"  {Fore.GREEN}[PASS]{Style.RESET_ALL} All 294 dimensions verified.\n")
    return True


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Build Full Feature Matrices
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  FEATURE EXTRACTION PIPELINE")
    print(f"  Target SR: {TARGET_SR} Hz | Feature Dim: {FEATURE_DIM}")
    print(f"{'═'*60}{Style.RESET_ALL}")

    # ── Step 0: Verify dimensions on synthetic signal ──────────────────────
    ok = verify_feature_dimensions(verbose=True)
    if not ok:
        sys.exit(1)

    # ── Step 1: Build TRAINING feature matrix ─────────────────────────────
    train_csv = DATA_DIR / "train.csv"
    if not train_csv.exists():
        print(f"{Fore.RED}[ERROR]{Style.RESET_ALL} "
              f"data/train.csv not found. Run Section 2 first:\n"
              f"  python -m preprocessing.dataset_loader")
        sys.exit(1)

    X_train, y_train = build_feature_matrix(
        csv_path      = train_csv,
        output_prefix = "train",
        use_augmented = False,       # use clean train.csv only (no augmented)
    )

    # ── Step 2: Build TEST feature matrix ─────────────────────────────────
    test_csv = DATA_DIR / "test.csv"
    if not test_csv.exists():
        print(f"{Fore.RED}[ERROR]{Style.RESET_ALL} "
              f"data/test.csv not found. Run Section 2 first.")
        sys.exit(1)

    X_test, y_test = build_feature_matrix(
        csv_path      = test_csv,
        output_prefix = "test",
        use_augmented = False,       # never augment test data
    )

    # ── Final Summary ──────────────────────────────────────────────────────
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  FEATURE EXTRACTION COMPLETE")
    print(f"{'═'*60}{Style.RESET_ALL}")
    print(f"  Train  X: {X_train.shape}  y: {y_train.shape}")
    print(f"  Test   X: {X_test.shape}   y: {y_test.shape}")
    print(f"\n  Files saved:")
    print(f"    data/features_train.npy")
    print(f"    data/labels_train.npy")
    print(f"    data/features_test.npy")
    print(f"    data/labels_test.npy")
    print(f"\n{Fore.GREEN}[DONE]{Style.RESET_ALL} "
          f"Ready for Section 4 — feature_engineering.py\n")


if __name__ == "__main__":
    main()