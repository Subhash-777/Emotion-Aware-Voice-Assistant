# Emotion-Aware Adaptive Voice Assistant — Walkthrough

The Emotion-Aware Adaptive Voice Assistant is a complete real-time system that detects a speaker's emotional arousal from acoustic features and adjusts its dialogue strategy in a closed-loop feedback system.

## 🚀 Key Features

- **Real-time Arousal Detection**: 294-dimensional acoustic features (MFCC, Spectral, Prosodic) processed every 0.5s.
- **Multilingual Whisper STT**: Automatic language detection (English, Tamil, Hindi, etc.) without auto-translation.
- **Closed-Loop Control**: Proportional + PID controller that targets a "calm-neutral" state (a*=0.0).
- **Adaptive TTS Response**:Prosody (rate, pitch, volume) adjusts dynamically based on user stress levels.
- **Dark-Themed Dashboard**: Live React dashboard with 7 panels (Arousal Gauge, Timeline, Transcript, etc.).

## 📂 Project Structure

- [main.py](file:///d:/Speech_Processing/emotion_assistant/main.py): System orchestrator and CLI.
- [realtime_inference.py](file:///d:/Speech_Processing/emotion_assistant/realtime_inference.py): Mic capture + Whisper STT + prediction.
- [controller.py](file:///d:/Speech_Processing/emotion_assistant/controller.py): Arousal regulation logic.
- [tts_module.py](file:///d:/Speech_Processing/emotion_assistant/tts_module.py): Adaptive TTS engine.
- [backend/main_api.py](file:///d:/Speech_Processing/emotion_assistant/backend/main_api.py): FastAPI REST + WebSocket server.
- [dashboard/src/App.jsx](file:///d:/Speech_Processing/emotion_assistant/dashboard/src/App.jsx): Main dashboard layout.

## 🛠️ Verification Results

### 1. Environment Check
Run `python verify_env.py` to ensure all 20+ libraries are installed correctly in your `emotion_assistant` conda environment.

### 2. Model Training
- **Features**: 294 dimensions (240 MFCC + 44 Spectral + 4 Time + 6 Prosodic).
- **Architecture**: PyTorch MLP (256-128-64-1) with BatchNorm and Dropout.
- **Training**: 200 epochs with early stopping (patience=20) and ReduceLROnPlateau.

### 3. Dashboard Preview
The dashboard is built with React 18 and TailwindCSS. It includes:
- **Arousal Gauge**: Circular arc meter with color-coded zones.
- **Arousal Timeline**: Real-time line chart for predicted vs. smoothed arousal.
- **Transcript Panel**: Multilingual STT output with language badges.
- **Latency Monitor**: Tracks extraction, inference, and STT performance.

## 🏁 Getting Started

1. **Setup Env**: `conda env create -f environment.yml && conda activate emotion_assistant`
2. **Download Data**: Place RAVDESS/CREMA-D/TESS in `data/raw/`
3. **Train**: Run `dataset_loader.py` → `feature_extraction.py` → `feature_engineering.py` → `model_training.py`
4. **Run**: `python main.py` and `cd dashboard && npm run dev`
