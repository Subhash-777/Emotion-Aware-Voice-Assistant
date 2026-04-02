"""
diagnose_features.py
====================
Diagnoses why realtime predictions are always CALM_DOWN.

Tests:
  1. Load a known ENGAGE file (happy/surprised from RAVDESS)
  2. Load a known NEUTRAL file
  3. Load a known CALM_DOWN file
  4. Extract features using BOTH the training extractor and the realtime extractor
  5. Predict using the trained model
  6. Compare feature vectors

Run:
    python diagnose_features.py
"""

import numpy as np
import joblib
import librosa
from pathlib import Path
from build_and_retrain import extract_features as train_extract, normalize_audio
from realtime_inference import FeatureExtractor, InferencePipeline, TARGET_SR, WINDOW_SAMPS

MODELS_DIR = Path("models")
DATA_RAW   = Path("data/raw")


def find_sample_files():
    """Find one file per zone from the raw datasets."""
    samples = {}
    
    # RAVDESS: code 03=happy(ENGAGE), 01=neutral(NEUTRAL), 05=angry(CALM_DOWN)
    ravdess = DATA_RAW / "RAVDESS"
    if ravdess.exists():
        for wav in ravdess.rglob("*.wav"):
            parts = wav.stem.split("-")
            if len(parts) >= 7:
                code = parts[2]
                if code == "03" and "ENGAGE" not in samples:
                    samples["ENGAGE"] = wav
                elif code == "01" and "NEUTRAL" not in samples:
                    samples["NEUTRAL"] = wav
                elif code == "05" and "CALM_DOWN" not in samples:
                    samples["CALM_DOWN"] = wav
            if len(samples) == 3:
                break
    
    return samples


def load_audio_as_realtime(wav_path, sr=TARGET_SR):
    """Load audio the way the realtime pipeline would see it (raw, no preprocessing)."""
    audio, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    # Pad/truncate to 3s window (same as realtime)
    if len(audio) < WINDOW_SAMPS:
        audio = np.pad(audio, (0, WINDOW_SAMPS - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPS]
    return audio.astype(np.float32)


def main():
    print("\n" + "=" * 62)
    print("  FEATURE DIAGNOSIS")
    print("=" * 62)

    # Load model pipeline
    pipeline = InferencePipeline()
    if not pipeline.ready:
        print("  ERROR: Model not loaded.")
        return

    scaler = joblib.load(str(MODELS_DIR / "scaler.pkl"))
    pca    = joblib.load(str(MODELS_DIR / "pca.pkl"))
    clf    = joblib.load(str(MODELS_DIR / "zone_classifier.pkl"))

    # Feature extractors
    rt_extractor = FeatureExtractor()

    # Find sample files
    samples = find_sample_files()
    if not samples:
        print("  ERROR: No sample files found in data/raw/RAVDESS")
        return

    print("\n  Found sample files:")
    for zone, path in samples.items():
        print("    %-12s %s" % (zone, path.name))

    # Test each zone
    print("\n" + "-" * 62)
    for zone_name, wav_path in samples.items():
        print("\n  Testing: %s (%s)" % (zone_name, wav_path.name))
        
        # Load audio
        audio_raw = load_audio_as_realtime(wav_path)
        
        # --- Training extractor ---
        # Normalize the same way training does
        audio_norm = normalize_audio(audio_raw.copy())
        train_feats = train_extract(audio_norm)
        
        if train_feats is None:
            print("    TRAIN extractor: FAILED")
            continue

        # --- Realtime extractor ---
        rt_feats = rt_extractor.extract(audio_raw.copy())
        
        if rt_feats is None:
            print("    RT extractor: FAILED")
            continue

        # Compare features
        diff = np.abs(train_feats - rt_feats)
        max_diff = diff.max()
        mean_diff = diff.mean()
        
        print("    Feature comparison:")
        print("      Train feats: mean=%.4f  std=%.4f  min=%.4f  max=%.4f" % (
            train_feats.mean(), train_feats.std(), train_feats.min(), train_feats.max()))
        print("      RT    feats: mean=%.4f  std=%.4f  min=%.4f  max=%.4f" % (
            rt_feats.mean(), rt_feats.std(), rt_feats.min(), rt_feats.max()))
        print("      Max diff: %.6f  Mean diff: %.6f" % (max_diff, mean_diff))
        
        # Predict with training features
        X_train = scaler.transform(train_feats.reshape(1, -1))
        X_train = pca.transform(X_train)
        pred_train = clf.predict(X_train)[0]
        prob_train = clf.predict_proba(X_train)[0]
        
        # Predict with realtime features
        X_rt = scaler.transform(rt_feats.reshape(1, -1))
        X_rt = pca.transform(X_rt)
        pred_rt = clf.predict(X_rt)[0]
        prob_rt = clf.predict_proba(X_rt)[0]
        
        zone_names = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}
        
        print("    Predictions:")
        print("      Train extractor -> %s  (E=%.1f%% N=%.1f%% C=%.1f%%)" % (
            zone_names[pred_train], prob_train[0]*100, prob_train[1]*100, prob_train[2]*100))
        print("      RT    extractor -> %s  (E=%.1f%% N=%.1f%% C=%.1f%%)" % (
            zone_names[pred_rt], prob_rt[0]*100, prob_rt[1]*100, prob_rt[2]*100))
        
        expected = {"ENGAGE": 0, "NEUTRAL": 1, "CALM_DOWN": 2}[zone_name]
        correct_train = "CORRECT" if pred_train == expected else "WRONG"
        correct_rt    = "CORRECT" if pred_rt == expected else "WRONG"
        print("      Train: %s | RT: %s" % (correct_train, correct_rt))

    # --- Also test with pure silence and pure noise ---
    print("\n" + "-" * 62)
    print("\n  Testing synthetic inputs:")
    
    for test_name, audio in [
        ("Pure silence", np.zeros(WINDOW_SAMPS, dtype=np.float32)),
        ("White noise (low)", np.random.randn(WINDOW_SAMPS).astype(np.float32) * 0.01),
        ("White noise (mid)", np.random.randn(WINDOW_SAMPS).astype(np.float32) * 0.1),
        ("Sine 220Hz", (0.5 * np.sin(2 * np.pi * 220 * np.linspace(0, 3, WINDOW_SAMPS))).astype(np.float32)),
    ]:
        print("\n  Input: %s" % test_name)
        feats = rt_extractor.extract(audio)
        if feats is None:
            print("    Extraction FAILED")
            continue
        
        X = scaler.transform(feats.reshape(1, -1))
        X = pca.transform(X)
        pred = clf.predict(X)[0]
        prob = clf.predict_proba(X)[0]
        zone_names = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}
        print("    -> %s  (E=%.1f%% N=%.1f%% C=%.1f%%)" % (
            zone_names[pred], prob[0]*100, prob[1]*100, prob[2]*100))

    print("\n" + "=" * 62 + "\n")


if __name__ == "__main__":
    main()
