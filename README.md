# Emotion-Aware Adaptive Voice Assistant

Speech-based arousal estimation with closed-loop dialogue control.

## Quick Start

### 1. Create Conda Environment
```bash
conda create -n emotion_assistant python=3.10 -y
conda activate emotion_assistant
```

### 2. Install Dependencies
```bash
# Core audio and ML
conda install -c conda-forge librosa soundfile numpy pandas scikit-learn -y
conda install -c pytorch pytorch torchvision torchaudio cpuonly -y
conda install -c conda-forge matplotlib seaborn -y

# Real-time audio
pip install sounddevice

# Whisper STT (multilingual)
pip install faster-whisper

# Language detection
pip install langdetect

# TTS
pip install pyttsx3 gTTS

# Backend
pip install fastapi uvicorn[standard] websockets python-multipart aiofiles

# Feature engineering
pip install imbalanced-learn

# Utilities
pip install tabulate colorama tqdm joblib praat-parselmouth
```

### 3. Verify Environment
```bash
python verify_env.py
```

### 4. Prepare Datasets
Download and place in `data/raw/`:
- **RAVDESS**: [Zenodo](https://zenodo.org/record/1188976) → `data/raw/RAVDESS/`
- **CREMA-D**: [Kaggle](https://www.kaggle.com/datasets/ejlok1/cremad) → `data/raw/CREMA-D/`
- **TESS**: [Kaggle](https://www.kaggle.com/datasets/ajaykumar254/toronto-emotional-speech-set-tess) → `data/raw/TESS/`

### 5. Run Data Pipeline
```bash
python -m preprocessing.dataset_loader
python feature_extraction.py
python feature_engineering.py
```

### 6. Train Model
```bash
python model_training.py
python evaluate_model.py
```

### 7. Run Dashboard
```bash
cd dashboard
npm install
npm run dev
```

### 8. Run Full System
```bash
python main.py --target_arousal 0.0 --whisper_model base --tts pyttsx3
```

Options:
- `--whisper_model medium` — Better multilingual accuracy
- `--whisper_model base` — Faster, good for English + major languages
- `--tts pyttsx3|gtts|coqui` — TTS engine selection

## Architecture

```
Microphone → Audio Capture (3s window)
           → Feature Extraction (294-dim)
           → Arousal Prediction (MLP)
           → Controller (error = â - a*)
           → Strategy Selection (CALM_DOWN / NEUTRAL / ENGAGE)
           → Adaptive TTS Response
           → WebSocket → React Dashboard
```

## Project Structure
```
emotion_assistant/
├── verify_env.py              # Environment check
├── preprocessing/             # Dataset loading + augmentation
├── feature_extraction.py      # 294-dim feature vector
├── feature_engineering.py     # Scaler, PCA, analysis
├── model_training.py          # PyTorch + sklearn MLP
├── evaluate_model.py          # Metrics + plots
├── realtime_inference.py      # Mic + Whisper + predict
├── controller.py              # Closed-loop controller
├── tts_module.py              # Adaptive TTS output
├── backend/                   # FastAPI server
├── dashboard/                 # React Vite app
├── models/                    # Saved models
├── outputs/                   # Plots + audio
├── data/                      # Datasets + features
└── main.py                    # System entry point
```
