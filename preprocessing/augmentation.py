"""
preprocessing/augmentation.py

Data augmentation for training data.
Applied to RAVDESS only (smallest dataset, 1440 files → ~4× expansion).

4 Techniques:
  1. Time Stretching   — librosa.effects.time_stretch (rate 0.9 or 1.1)
  2. Pitch Shifting    — librosa.effects.pitch_shift   (n_steps ±2)
  3. Gaussian Noise    — y + 0.005 * np.random.randn(len(y))
  4. Volume Scaling    — y * random.uniform(0.7, 1.3)

Run:
    python -m preprocessing.augmentation
    or
    python preprocessing/augmentation.py
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
from colorama import Fore, Style, init as colorama_init

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

ROOT         = Path(__file__).resolve().parent.parent
DATA_OUT     = ROOT / "data"
AUG_WAV_DIR  = ROOT / "data" / "raw" / "RAVDESS_augmented"

TARGET_SR    = 22050   # resample all augmented audio to this SR
RANDOM_SEED  = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════════
# INDIVIDUAL AUGMENTATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def augment_time_stretch(y: np.ndarray, sr: int,
                          rate: float = None) -> np.ndarray:
    """
    Time stretch: speed up or slow down without changing pitch.
    rate < 1.0  → slower (stretched)
    rate > 1.0  → faster (compressed)
    Default: randomly choose 0.9 or 1.1
    """
    if rate is None:
        rate = random.choice([0.9, 1.1])
    return librosa.effects.time_stretch(y, rate=rate)


def augment_pitch_shift(y: np.ndarray, sr: int,
                         n_steps: int = None) -> np.ndarray:
    """
    Pitch shift: raise or lower pitch by n semitones.
    Default: randomly choose ±2 semitones.
    """
    if n_steps is None:
        n_steps = random.choice([-2, 2])
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def augment_gaussian_noise(y: np.ndarray, sr: int,
                            noise_factor: float = 0.005) -> np.ndarray:
    """
    Add Gaussian white noise to simulate microphone/ambient noise.
    noise_factor controls amplitude of noise relative to signal.
    """
    noise = noise_factor * np.random.randn(len(y))
    return (y + noise).astype(np.float32)


def augment_volume_scale(y: np.ndarray, sr: int,
                          scale: float = None) -> np.ndarray:
    """
    Scale volume by a random factor in [0.7, 1.3].
    Simulates speaker distance variation.
    """
    if scale is None:
        scale = random.uniform(0.7, 1.3)
    return (y * scale).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# AUGMENTATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

AUGMENTATION_FUNCS = {
    "time_stretch"  : augment_time_stretch,
    "pitch_shift"   : augment_pitch_shift,
    "gaussian_noise": augment_gaussian_noise,
    "volume_scale"  : augment_volume_scale,
}


def load_and_preprocess(filepath: str, target_sr: int = TARGET_SR,
                         target_len_sec: float = 3.0) -> np.ndarray:
    """
    Load WAV, resample to target_sr, trim silence, normalize,
    pad/truncate to exactly target_len_sec seconds.
    """
    y, sr = librosa.load(filepath, sr=target_sr, mono=True)
    y, _  = librosa.effects.trim(y, top_db=20)
    y     = y / (np.max(np.abs(y)) + 1e-9)   # normalize to [-1, 1]

    # Pad or truncate to fixed length
    target_len = int(target_sr * target_len_sec)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    return y.astype(np.float32)


def augment_single_file(
    filepath    : str,
    emotion     : str,
    arousal     : float,
    actor_id    : str,
    gender      : str,
    out_dir     : Path,
    aug_name    : str,
    aug_func,
) -> dict | None:
    """
    Apply a single augmentation to one audio file.
    Saves augmented WAV to out_dir.
    Returns a record dict for the augmented file, or None on failure.
    """
    try:
        y = load_and_preprocess(filepath)
        y_aug = aug_func(y, TARGET_SR)

        # Re-normalize after augmentation
        y_aug = y_aug / (np.max(np.abs(y_aug)) + 1e-9)

        # Ensure fixed length again (time_stretch changes length)
        target_len = int(TARGET_SR * 3.0)
        if len(y_aug) < target_len:
            y_aug = np.pad(y_aug, (0, target_len - len(y_aug)), mode="constant")
        else:
            y_aug = y_aug[:target_len]

        # Generate output filename
        orig_stem = Path(filepath).stem
        out_filename = f"{orig_stem}__aug_{aug_name}.wav"
        out_path = out_dir / out_filename

        sf.write(str(out_path), y_aug, TARGET_SR, subtype="PCM_16")

        return {
            "filepath"    : str(out_path),
            "emotion"     : emotion,
            "arousal"     : arousal,
            "actor_id"    : actor_id,
            "gender"      : gender,
            "dataset"     : "RAVDESS_aug",
            "duration_sec": 3.0,
            "sample_rate" : TARGET_SR,
        }
    except Exception as e:
        print(f"{Fore.YELLOW}[WARN] Augmentation failed for {filepath}: {e}{Style.RESET_ALL}")
        return None


def run_augmentation(
    train_csv_path: Path = DATA_OUT / "train.csv",
    out_dir: Path = AUG_WAV_DIR,
    target_dataset: str = "RAVDESS",
    save_updated_csv: bool = True
) -> pd.DataFrame:
    """
    Load train.csv, apply all 4 augmentations to RAVDESS training files.
    Appends augmented records to training set.

    Returns updated train DataFrame with augmented entries included.
    """
    if not train_csv_path.exists():
        raise FileNotFoundError(
            f"train.csv not found at {train_csv_path}. "
            f"Run dataset_loader.py first."
        )

    train_df = pd.read_csv(train_csv_path)
    orig_count = len(train_df)

    # Filter to target dataset
    ravdess_train = train_df[train_df["dataset"] == target_dataset].copy()
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  DATA AUGMENTATION — {target_dataset}")
    print(f"{'═'*60}{Style.RESET_ALL}")
    print(f"  Original {target_dataset} training files : {Fore.GREEN}{len(ravdess_train)}{Style.RESET_ALL}")
    print(f"  Augmentation techniques                  : 4")
    print(f"  Expected new files                       : {Fore.GREEN}{len(ravdess_train) * 4}{Style.RESET_ALL}")
    print(f"  Output directory                         : {out_dir}")

    # Create output directory
    out_dir.mkdir(parents=True, exist_ok=True)

    aug_records = []

    for aug_name, aug_func in AUGMENTATION_FUNCS.items():
        print(f"\n  Applying {Fore.YELLOW}{aug_name}{Style.RESET_ALL}...")
        batch_records = []

        for _, row in tqdm(ravdess_train.iterrows(),
                           total=len(ravdess_train),
                           desc=f"  {aug_name[:15]:<15}",
                           ncols=75):
            record = augment_single_file(
                filepath  = row["filepath"],
                emotion   = row["emotion"],
                arousal   = row["arousal"],
                actor_id  = row["actor_id"],
                gender    = row["gender"],
                out_dir   = out_dir,
                aug_name  = aug_name,
                aug_func  = aug_func,
            )
            if record:
                batch_records.append(record)

        print(f"  {Fore.GREEN}✓{Style.RESET_ALL} {aug_name}: {len(batch_records)} files created")
        aug_records.extend(batch_records)

    # Merge augmented records with training set
    aug_df = pd.DataFrame(aug_records)
    updated_train_df = pd.concat([train_df, aug_df], ignore_index=True)

    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  AUGMENTATION SUMMARY")
    print(f"{'═'*60}{Style.RESET_ALL}")
    print(f"  Original training files  : {orig_count}")
    print(f"  Augmented files added    : {Fore.GREEN}{len(aug_records)}{Style.RESET_ALL}")
    print(f"  Total training files     : {Fore.GREEN}{len(updated_train_df)}{Style.RESET_ALL}")

    # Show dataset distribution after augmentation
    dist = updated_train_df.groupby("dataset").size().reset_index(name="count")
    from tabulate import tabulate
    print(tabulate(dist, headers="keys", tablefmt="rounded_outline", showindex=False))

    if save_updated_csv:
        aug_csv_path = DATA_OUT / "train_augmented.csv"
        updated_train_df.to_csv(aug_csv_path, index=False)
        print(f"\n  {Fore.GREEN}✓ Saved:{Style.RESET_ALL} {aug_csv_path}")

    return updated_train_df


# ══════════════════════════════════════════════════════════════════════════════
# VERIFY AUGMENTATION QUALITY (OPTIONAL)
# ══════════════════════════════════════════════════════════════════════════════

def verify_augmented_sample(orig_path: str, aug_dir: Path):
    """
    Quick sanity check — compares original vs augmented file stats.
    Call manually for debugging.
    """
    stem = Path(orig_path).stem
    aug_files = list(aug_dir.glob(f"{stem}__aug_*.wav"))

    if not aug_files:
        print(f"No augmented files found for {stem}")
        return

    y_orig, sr_orig = librosa.load(orig_path, sr=TARGET_SR)
    print(f"\n  Original  | len={len(y_orig)} | "
          f"rms={np.sqrt(np.mean(y_orig**2)):.4f} | sr={sr_orig}")

    for aug_f in sorted(aug_files):
        y_aug, sr_aug = librosa.load(str(aug_f), sr=TARGET_SR)
        aug_type = aug_f.stem.split("__aug_")[-1]
        print(f"  {aug_type:<15} | len={len(y_aug)} | "
              f"rms={np.sqrt(np.mean(y_aug**2)):.4f} | sr={sr_aug}")


if __name__ == "__main__":
    updated_train = run_augmentation()
    print(f"\n{Fore.GREEN}[DONE] Augmentation complete.{Style.RESET_ALL}\n")