"""
diagnose_v2.py — Deep diagnosis of model predictions
Tests the EXACT training pipeline to verify if model can distinguish zones at all.
"""
import numpy as np
import joblib
import librosa
from pathlib import Path
from build_and_retrain import extract_features, load_and_window, ZONE_IDS, ZONE_LABELS, TARGET_SR

MODELS_DIR = Path("models")
DATA_RAW   = Path("data/raw")

RAVDESS_CODE = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}
EMOTION_TO_ZONE = {
    "happy": "ENGAGE", "surprised": "ENGAGE",
    "neutral": "NEUTRAL", "calm": "NEUTRAL",
    "angry": "CALM_DOWN", "disgust": "CALM_DOWN", "fearful": "CALM_DOWN", "sad": "CALM_DOWN",
}


def main():
    scaler = joblib.load(str(MODELS_DIR / "scaler.pkl"))
    pca    = joblib.load(str(MODELS_DIR / "pca.pkl"))
    clf    = joblib.load(str(MODELS_DIR / "zone_classifier.pkl"))
    
    print("\n" + "=" * 62)
    print("  DEEP MODEL DIAGNOSIS v2")
    print("  Scaler dim: %d  PCA: %d -> %d  SVC classes: %s" % (
        scaler.n_features_in_, scaler.n_features_in_, pca.n_components_, list(clf.classes_)))
    print("=" * 62)
    
    # Collect files grouped by zone, using EXACT same logic as build_and_retrain
    ravdess = DATA_RAW / "RAVDESS"
    zone_files = {"ENGAGE": [], "NEUTRAL": [], "CALM_DOWN": []}
    
    for wav in sorted(ravdess.rglob("*.wav")):
        parts = wav.stem.split("-")
        if len(parts) < 7:
            continue
        emo = RAVDESS_CODE.get(parts[2])
        zone = EMOTION_TO_ZONE.get(emo) if emo else None
        if zone:
            zone_files[zone].append(wav)
    
    print("\n  RAVDESS files: ENGAGE=%d  NEUTRAL=%d  CALM_DOWN=%d" % (
        len(zone_files["ENGAGE"]), len(zone_files["NEUTRAL"]), len(zone_files["CALM_DOWN"])))
    
    # Test 5 files from each zone using the EXACT training extraction pipeline
    results = {"ENGAGE": {"correct": 0, "total": 0}, 
               "NEUTRAL": {"correct": 0, "total": 0},
               "CALM_DOWN": {"correct": 0, "total": 0}}
    
    for zone_name, files in zone_files.items():
        print("\n  --- %s (testing first 5 files) ---" % zone_name)
        expected_label = ZONE_IDS[zone_name]
        
        for wav in files[:5]:
            # Use EXACT training pipeline: load_and_window -> extract_features
            chunks = load_and_window(wav)
            if not chunks:
                print("    %s: LOAD FAILED" % wav.name)
                continue
            
            # Use first chunk (same as training would)
            feats = extract_features(chunks[0])
            if feats is None:
                print("    %s: EXTRACT FAILED" % wav.name)
                continue
            
            X = scaler.transform(feats.reshape(1, -1))
            X = pca.transform(X)
            pred = clf.predict(X)[0]
            prob = clf.predict_proba(X)[0]
            
            correct = pred == expected_label
            results[zone_name]["total"] += 1
            if correct:
                results[zone_name]["correct"] += 1
            
            status = "OK" if correct else "WRONG"
            print("    %s -> %s (%s)  E=%.0f%% N=%.0f%% C=%.0f%%" % (
                wav.name, ZONE_LABELS[pred], status,
                prob[0]*100, prob[1]*100, prob[2]*100))
    
    print("\n" + "-" * 62)
    print("  Summary:")
    for zone_name, res in results.items():
        if res["total"] > 0:
            acc = res["correct"] / res["total"] * 100
            print("    %-12s %d/%d correct (%.0f%%)" % (zone_name, res["correct"], res["total"], acc))
    
    # Check class distribution of predictions
    print("\n  If most predictions are CALM_DOWN, the model has a fundamental bias problem.")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
