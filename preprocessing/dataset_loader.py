"""
preprocessing/dataset_loader.py

Scans RAVDESS, CREMA-D, and TESS datasets.
Parses filenames, maps emotions to arousal scores,
extracts metadata, and outputs a unified master CSV.
Also performs speaker-independent train/test split.

Run:
    python -m preprocessing.dataset_loader
    or
    python preprocessing/dataset_loader.py
"""

import os
import re
import sys
import warnings
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from tabulate import tabulate
from colorama import Fore, Style, init as colorama_init

warnings.filterwarnings("ignore")
colorama_init(autoreset=True)

# ─── Project root (one level above preprocessing/) ───────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW   = ROOT / "data" / "raw"
DATA_OUT   = ROOT / "data"

# ─── Dataset paths ────────────────────────────────────────────────────────────
RAVDESS_PATH = DATA_RAW / "RAVDESS"
CREMAD_PATH  = DATA_RAW / "CREMA-D"
TESS_PATH    = DATA_RAW / "TESS"

# ─── Unified Arousal Mapping ──────────────────────────────────────────────────
AROUSAL_MAP = {
    "neutral"   :  0.00,
    "calm"      : -0.60,
    "happy"     : +0.60,
    "sad"       : -0.40,
    "angry"     : +0.85,
    "fearful"   : +0.70,
    "fear"      : +0.70,
    "disgust"   : +0.20,
    "surprised" : +0.65,
    "ps"        : +0.65,   # TESS "pleasant_surprise"
}

# ─── RAVDESS emotion code → label ─────────────────────────────────────────────
RAVDESS_EMOTION = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# ─── CREMA-D emotion code → label ─────────────────────────────────────────────
CREMAD_EMOTION = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

# ─── TESS emotion folder suffix → label ───────────────────────────────────────
TESS_EMOTION = {
    "angry"   : "angry",
    "disgust" : "disgust",
    "fear"    : "fearful",
    "happy"   : "happy",
    "neutral" : "neutral",
    "ps"      : "ps",
    "sad"     : "sad",
}


# ══════════════════════════════════════════════════════════════════════════════
# AUDIO METADATA HELPER
# ══════════════════════════════════════════════════════════════════════════════

def get_audio_meta(filepath: str) -> tuple:
    """
    Returns (duration_sec, sample_rate) for a WAV file.
    Returns (-1, -1) if file cannot be read.
    """
    try:
        info = librosa.get_duration(path=filepath)
        import soundfile as sf
        with sf.SoundFile(filepath) as f:
            sr = f.samplerate
        return round(info, 3), sr
    except Exception:
        try:
            y, sr = librosa.load(filepath, sr=None, duration=0.1)
            dur   = librosa.get_duration(path=filepath)
            return round(dur, 3), sr
        except Exception:
            return -1.0, -1


# ══════════════════════════════════════════════════════════════════════════════
# DATASET PARSERS
# ══════════════════════════════════════════════════════════════════════════════

def parse_ravdess(root_path: Path) -> list[dict]:
    """
    Parse RAVDESS Audio Speech dataset.

    Filename format: 03-01-05-02-01-01-07.wav
    Fields: [modality]-[vocal_channel]-[emotion]-[intensity]-
            [statement]-[repetition]-[actor]
    We only use Speech modality (03).
    Actor ID: 01-24. Odd = Male, Even = Female.
    """
    records = []
    pattern = re.compile(
        r"(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.wav",
        re.IGNORECASE
    )

    if not root_path.exists():
        print(f"{Fore.YELLOW}[WARN] RAVDESS path not found: {root_path}{Style.RESET_ALL}")
        return records

    wav_files = list(root_path.rglob("*.wav"))
    print(f"  [RAVDESS] Found {len(wav_files)} WAV files in {root_path}")

    for fp in wav_files:
        m = pattern.match(fp.name)
        if not m:
            continue

        modality, vocal, emotion_code, intensity, statement, rep, actor = m.groups()

        # Only speech modality (03), skip song modality (01)
        if modality != "03":
            continue

        emotion_label = RAVDESS_EMOTION.get(emotion_code)
        if emotion_label is None:
            continue

        arousal = AROUSAL_MAP.get(emotion_label, 0.0)
        actor_id = int(actor)
        gender = "male" if actor_id % 2 == 1 else "female"
        duration, sr = get_audio_meta(str(fp))

        records.append({
            "filepath"    : str(fp),
            "emotion"     : emotion_label,
            "arousal"     : arousal,
            "actor_id"    : f"RAVDESS_{actor_id:03d}",
            "gender"      : gender,
            "dataset"     : "RAVDESS",
            "duration_sec": duration,
            "sample_rate" : sr,
        })

    return records


def parse_cremad(root_path: Path) -> list[dict]:
    """
    Parse CREMA-D dataset.

    Filename format: 1001_DFA_ANG_XX.wav
    Fields: [ActorID]_[Sentence]_[EmotionCode]_[Level]
    Actor IDs: 1001-1091. 
    Gender info from summary CSV if available, else 'unknown'.
    """
    records = []
    pattern = re.compile(
        r"(\d{4})_([A-Z]+)_([A-Z]+)_([A-Z0-9]+)\.wav",
        re.IGNORECASE
    )

    # Try to find AudioWAV subfolder
    audio_dir = root_path / "AudioWAV"
    if not audio_dir.exists():
        audio_dir = root_path  # fallback: files directly in root
    if not root_path.exists():
        print(f"{Fore.YELLOW}[WARN] CREMA-D path not found: {root_path}{Style.RESET_ALL}")
        return records

    # Load gender info if available
    gender_map = {}
    demo_csv = root_path / "VideoDemographics.csv"
    if demo_csv.exists():
        try:
            demo = pd.read_csv(demo_csv)
            for _, row in demo.iterrows():
                actor_id = str(row.get("ActorID", row.get("ID", "")))
                sex = str(row.get("Sex", row.get("Gender", "unknown"))).lower()
                gender_map[actor_id] = "male" if "m" in sex else "female"
        except Exception:
            pass

    wav_files = list(audio_dir.rglob("*.wav"))
    print(f"  [CREMA-D] Found {len(wav_files)} WAV files in {audio_dir}")

    for fp in wav_files:
        m = pattern.match(fp.name)
        if not m:
            continue

        actor_str, sentence, emotion_code, level = m.groups()
        emotion_label = CREMAD_EMOTION.get(emotion_code.upper())
        if emotion_label is None:
            continue

        arousal  = AROUSAL_MAP.get(emotion_label, 0.0)
        gender   = gender_map.get(actor_str, "unknown")
        duration, sr = get_audio_meta(str(fp))

        records.append({
            "filepath"    : str(fp),
            "emotion"     : emotion_label,
            "arousal"     : arousal,
            "actor_id"    : f"CREMAD_{actor_str}",
            "gender"      : gender,
            "dataset"     : "CREMA-D",
            "duration_sec": duration,
            "sample_rate" : sr,
        })

    return records


def parse_tess(root_path: Path) -> list[dict]:
    """
    Parse TESS dataset.

    Structure: OAF_angry/OAF_back_angry.wav
    Filename format: [actor]_[word]_[emotion].wav
    Actor prefixes: OAF = Older Adult Female, YAF = Young Adult Female
    All actors are female.

    Emotion folder names: angry, disgust, fear, happy, neutral, ps, sad
    """
    records = []
    pattern = re.compile(
        r"([A-Za-z]+)_([A-Za-z0-9]+)_([A-Za-z]+)\.wav",
        re.IGNORECASE
    )

    if not root_path.exists():
        print(f"{Fore.YELLOW}[WARN] TESS path not found: {root_path}{Style.RESET_ALL}")
        return records

    wav_files = list(root_path.rglob("*.wav"))
    print(f"  [TESS]    Found {len(wav_files)} WAV files in {root_path}")

    actor_counter = {}  # track unique (actor_prefix) → int ID

    for fp in wav_files:
        m = pattern.match(fp.name)
        if not m:
            continue

        actor_prefix, word, emotion_str = m.groups()
        actor_prefix = actor_prefix.upper()   # OAF or YAF

        emotion_label = TESS_EMOTION.get(emotion_str.lower())
        if emotion_label is None:
            continue

        arousal = AROUSAL_MAP.get(emotion_label, 0.0)
        gender  = "female"  # all TESS actors are female

        # Assign numeric actor ID per prefix (OAF → 1, YAF → 2)
        if actor_prefix not in actor_counter:
            actor_counter[actor_prefix] = len(actor_counter) + 1
        actor_num = actor_counter[actor_prefix]

        duration, sr = get_audio_meta(str(fp))

        records.append({
            "filepath"    : str(fp),
            "emotion"     : emotion_label,
            "arousal"     : arousal,
            "actor_id"    : f"TESS_{actor_prefix}_{actor_num:02d}",
            "gender"      : gender,
            "dataset"     : "TESS",
            "duration_sec": duration,
            "sample_rate" : sr,
        })

    return records


# ══════════════════════════════════════════════════════════════════════════════
# SPEAKER-INDEPENDENT TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def speaker_independent_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset by actor_id so no actor appears in both train and test.
    Uses GroupShuffleSplit from sklearn.

    Returns: (train_df, test_df)
    """
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )

    groups = df["actor_id"].values
    X      = np.arange(len(df))

    train_idx, test_idx = next(gss.split(X, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df  = df.iloc[test_idx].reset_index(drop=True)

    # Sanity check — no actor overlap
    train_actors = set(train_df["actor_id"].unique())
    test_actors  = set(test_df["actor_id"].unique())
    overlap = train_actors & test_actors
    assert len(overlap) == 0, f"Actor overlap found: {overlap}"

    return train_df, test_df


# ══════════════════════════════════════════════════════════════════════════════
# REPORTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def print_dataset_report(df: pd.DataFrame):
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  MASTER DATASET SUMMARY")
    print(f"{'═'*60}{Style.RESET_ALL}")
    print(f"  Total files   : {Fore.GREEN}{len(df)}{Style.RESET_ALL}")
    print(f"  Unique actors : {Fore.GREEN}{df['actor_id'].nunique()}{Style.RESET_ALL}")
    print(f"  Datasets      : {df['dataset'].unique().tolist()}")

    # Per-dataset counts
    print(f"\n{Fore.YELLOW}  Per-Dataset Breakdown:{Style.RESET_ALL}")
    ds_table = df.groupby("dataset").agg(
        files    = ("filepath", "count"),
        actors   = ("actor_id", "nunique"),
        mean_dur = ("duration_sec", "mean"),
    ).reset_index()
    ds_table["mean_dur"] = ds_table["mean_dur"].round(2)
    print(tabulate(ds_table, headers="keys", tablefmt="rounded_outline", showindex=False))

    # Emotion distribution
    print(f"\n{Fore.YELLOW}  Emotion Distribution:{Style.RESET_ALL}")
    emo_table = df.groupby(["emotion", "dataset"]).size().unstack(fill_value=0)
    emo_table["TOTAL"]   = emo_table.sum(axis=1)
    emo_table["arousal"] = emo_table.index.map(AROUSAL_MAP)
    print(tabulate(emo_table.reset_index(), headers="keys",
                   tablefmt="rounded_outline", showindex=False))

    # Gender breakdown
    print(f"\n{Fore.YELLOW}  Gender Distribution:{Style.RESET_ALL}")
    gen_table = df.groupby(["dataset", "gender"]).size().unstack(fill_value=0)
    print(tabulate(gen_table.reset_index(), headers="keys",
                   tablefmt="rounded_outline", showindex=False))

    # Arousal score stats
    print(f"\n{Fore.YELLOW}  Arousal Score Statistics:{Style.RESET_ALL}")
    print(f"  Min: {df['arousal'].min():.2f}  |  "
          f"Max: {df['arousal'].max():.2f}  |  "
          f"Mean: {df['arousal'].mean():.3f}  |  "
          f"Std: {df['arousal'].std():.3f}")


def print_split_report(train_df: pd.DataFrame, test_df: pd.DataFrame):
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  TRAIN / TEST SPLIT (Speaker-Independent)")
    print(f"{'═'*60}{Style.RESET_ALL}")

    total = len(train_df) + len(test_df)
    print(f"  Train : {Fore.GREEN}{len(train_df)}{Style.RESET_ALL} files "
          f"({len(train_df)/total*100:.1f}%)  |  "
          f"Actors: {train_df['actor_id'].nunique()}")
    print(f"  Test  : {Fore.RED}{len(test_df)}{Style.RESET_ALL} files "
          f"({len(test_df)/total*100:.1f}%)   |  "
          f"Actors: {test_df['actor_id'].nunique()}")

    # Per-dataset split
    split_summary = []
    for ds in train_df["dataset"].unique():
        tr = len(train_df[train_df["dataset"] == ds])
        te = len(test_df[test_df["dataset"] == ds])
        split_summary.append({"dataset": ds, "train": tr, "test": te,
                               "total": tr + te})
    print(f"\n{Fore.YELLOW}  Per-Dataset Split:{Style.RESET_ALL}")
    print(tabulate(split_summary, headers="keys",
                   tablefmt="rounded_outline", showindex=False))

    # Emotion balance check in train
    print(f"\n{Fore.YELLOW}  Train Emotion Counts:{Style.RESET_ALL}")
    emo_counts = train_df.groupby("emotion")["arousal"].agg(
        count="count", arousal_mean="mean"
    ).round(3).reset_index()
    print(tabulate(emo_counts, headers="keys",
                   tablefmt="rounded_outline", showindex=False))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_master_dataset(
    ravdess_path: Path = RAVDESS_PATH,
    cremad_path:  Path = CREMAD_PATH,
    tess_path:    Path = TESS_PATH,
    save: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Builds the unified master dataset from all three sources.

    Returns: (master_df, train_df, test_df)
    Saves:   data/master_dataset.csv, data/train.csv, data/test.csv
    """
    print(f"\n{Fore.CYAN}{'═'*60}")
    print(f"  LOADING DATASETS")
    print(f"{'═'*60}{Style.RESET_ALL}")

    all_records = []

    # ── RAVDESS ──
    ravdess_records = parse_ravdess(ravdess_path)
    print(f"  {Fore.GREEN}RAVDESS:{Style.RESET_ALL} {len(ravdess_records)} speech files loaded")
    all_records.extend(ravdess_records)

    # ── CREMA-D ──
    cremad_records = parse_cremad(cremad_path)
    print(f"  {Fore.GREEN}CREMA-D:{Style.RESET_ALL} {len(cremad_records)} files loaded")
    all_records.extend(cremad_records)

    # ── TESS ──
    tess_records = parse_tess(tess_path)
    print(f"  {Fore.GREEN}TESS:{Style.RESET_ALL}    {len(tess_records)} files loaded")
    all_records.extend(tess_records)

    if len(all_records) == 0:
        print(f"\n{Fore.RED}[ERROR] No records loaded. "
              f"Check dataset paths exist and files are present.{Style.RESET_ALL}")
        print(f"  Expected paths:")
        print(f"    RAVDESS  → {ravdess_path}")
        print(f"    CREMA-D  → {cremad_path}")
        print(f"    TESS     → {tess_path}")
        sys.exit(1)

    # ── Build DataFrame ──
    master_df = pd.DataFrame(all_records, columns=[
        "filepath", "emotion", "arousal", "actor_id",
        "gender", "dataset", "duration_sec", "sample_rate"
    ])

    # Drop rows with bad audio metadata
    bad = master_df[master_df["duration_sec"] < 0]
    if len(bad) > 0:
        print(f"\n{Fore.YELLOW}[WARN] Dropping {len(bad)} files with unreadable audio{Style.RESET_ALL}")
        master_df = master_df[master_df["duration_sec"] >= 0].reset_index(drop=True)

    # ── Print report ──
    print_dataset_report(master_df)

    # ── Speaker-independent split ──
    train_df, test_df = speaker_independent_split(master_df)
    print_split_report(train_df, test_df)

    # ── Save ──
    if save:
        DATA_OUT.mkdir(parents=True, exist_ok=True)
        master_path = DATA_OUT / "master_dataset.csv"
        train_path  = DATA_OUT / "train.csv"
        test_path   = DATA_OUT / "test.csv"

        master_df.to_csv(master_path, index=False)
        train_df.to_csv(train_path,   index=False)
        test_df.to_csv(test_path,     index=False)

        print(f"\n{Fore.GREEN}  ✓ Saved:{Style.RESET_ALL}")
        print(f"    {master_path}  ({len(master_df)} rows)")
        print(f"    {train_path}   ({len(train_df)} rows)")
        print(f"    {test_path}    ({len(test_df)} rows)")

    return master_df, train_df, test_df


if __name__ == "__main__":
    master, train, test = build_master_dataset()
    print(f"\n{Fore.GREEN}[DONE] Dataset loading complete.{Style.RESET_ALL}\n")