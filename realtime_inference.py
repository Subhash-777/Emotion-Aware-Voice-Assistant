"""
realtime_inference.py
=====================
Section 7 — Real-time inference engine.

Architecture:
    sounddevice callback → ring buffer (raw SR, NO processing in callback)
                              ↓  every 0.5s hop
                         resample window (if needed, in run loop)
                              ↓
                         FeatureExtractor  (n_mfcc=25 → 204-dim)
                              ↓
                         InferencePipeline (scaler → PCA → SVC)
                              ↓
                         ZonePrediction
                              ↓
                    on_prediction callback → controller.py

Key design rule:
    The sounddevice callback ONLY averages channels + applies gain + extends
    the ring buffer. NO librosa, NO resampling, NO heavy computation.
    All DSP happens in the background inference thread.

Run standalone:
    python realtime_inference.py --duration 25 --device 0
    python realtime_inference.py --list-devices
"""

from __future__ import annotations

import argparse
import dataclasses as _dc
import logging
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import joblib
import sounddevice as sd
import librosa

log = logging.getLogger("realtime_inference")
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt= "%H:%M:%S",
)

ROOT       = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# ─── Audio / window config ────────────────────────────────────────────────────
TARGET_SR    = 22050
WINDOW_SEC   = 3.0
HOP_SEC      = 0.5
WINDOW_SAMPS = int(TARGET_SR * WINDOW_SEC)   # 66150
HOP_SAMPS    = int(TARGET_SR * HOP_SEC)       # 11025

RMS_SILENCE  = 0.003           # tuned: background noise ~0.002 should be ignored
INPUT_GAIN   = 1.0             # effectively disabled — peak-norm in extractor handles amplitude

# ─── Zone map ─────────────────────────────────────────────────────────────────
ZONE_LABELS = {0: "ENGAGE", 1: "NEUTRAL", 2: "CALM_DOWN"}
ZONE_IDS    = {"ENGAGE": 0, "NEUTRAL": 1, "CALM_DOWN": 2}

# ─── Feature config (MUST match training) ────────────────────────────────────
# 6 × n_mfcc  +  24 (chroma)  +  14 (contrast)  +  12 (tonnetz)  +  4 (rms+zcr)
# 6 × 40      +  24 + 14 + 12 + 4  = 294   (scaler input dim)
N_MFCC_REALTIME = 40


# ══════════════════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ZonePrediction:
    zone          : str
    zone_id       : int
    confidence    : float
    probabilities : dict
    window_rms    : float
    is_speech     : bool
    latency_ms    : float

    def to_dict(self) -> dict:
        return _dc.asdict(self)


@_dc.dataclass
class LanguageResult:
    language       : str
    transcript     : str
    is_non_english : bool
    confidence     : float = 0.0


# ══════════════════════════════════════════════════════════════════════════════
# LANGUAGE MONITOR
# ══════════════════════════════════════════════════════════════════════════════

class LanguageMonitor:
    """
    Optional whisper-tiny based language detector + transcriber.
    Install: pip install openai-whisper
    """

    def __init__(self):
        self._model = None
        self._ready = False
        self._load()

    def _load(self):
        try:
            import whisper
            log.info("LanguageMonitor: loading whisper-tiny ...")
            self._model = whisper.load_model("tiny")
            self._ready = True
            log.info("LanguageMonitor: whisper-tiny loaded.")
        except ImportError:
            log.info(
                "LanguageMonitor: openai-whisper not installed — "
                "language detection disabled."
            )
        except Exception as e:
            log.warning(f"LanguageMonitor load error: {e}")

    @property
    def available(self) -> bool:
        return self._ready

    def process(self, audio: np.ndarray,
                sr: int = TARGET_SR) -> Optional[LanguageResult]:
        if not self._ready or self._model is None:
            return None
        try:
            audio_16k = librosa.resample(
                audio.astype(np.float32), orig_sr=sr, target_sr=16000
            )
            result = self._model.transcribe(
                audio_16k,
                language                   = None,
                fp16                       = False,
                verbose                    = False,
                condition_on_previous_text = False,
            )
            lang = (result.get("language") or "en").lower().strip()
            text = (result.get("text")     or "").strip()
            return LanguageResult(
                language       = lang,
                transcript     = text,
                is_non_english = lang not in ("en", "english"),
            )
        except Exception as e:
            log.debug(f"LanguageMonitor.process error: {e}")
            return None


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════

class FeatureExtractor:
    """
    204-dimensional feature vector matching the trained model (n_mfcc=25).

    Layout (must exactly match training):
        MFCC (25)            mean + std  →  50
        delta MFCC (25)      mean + std  →  50
        delta2 MFCC (25)     mean + std  →  50
        Chroma (12)          mean + std  →  24
        Spectral contrast(7) mean + std  →  14
        Tonnetz (6)          mean + std  →  12
        RMS                  mean + std  →   2
        ZCR                  mean + std  →   2
        ─────────────────────────────────────
        TOTAL                               204

    Verify: assert vec.shape[0] == 6*n_mfcc + 24 + 14 + 12 + 4
    """

    def __init__(self,
                 sr      : int   = TARGET_SR,
                 n_mfcc  : int   = N_MFCC_REALTIME,
                 n_fft   : int   = 1024,
                 hop_len : int   = 256,
                 fmin    : float = 50.0):
        self.sr           = sr
        self.n_mfcc       = n_mfcc
        self.n_fft        = n_fft
        self.hop_len      = hop_len
        self.fmin         = fmin
        self._expected_dim = 6 * n_mfcc + 24 + 14 + 12 + 4
        log.info(
            "FeatureExtractor: n_mfcc=%d  expected_dim=%d",
            n_mfcc, self._expected_dim,
        )

    def extract(self, audio: np.ndarray) -> Optional[np.ndarray]:
        try:
            y = audio.astype(np.float32)
            if len(y) < self.n_fft:
                log.warning(
                    "FeatureExtractor: audio too short (%d < %d) — skipping",
                    len(y), self.n_fft,
                )
                return None

            # Trim silence — MUST match training pipeline (load_and_window)
            y, _ = librosa.effects.trim(y, top_db=20)
            if len(y) < self.n_fft:
                return None  # entirely silence

            # Pad back to 3s window if trimming made it shorter
            target_len = int(self.sr * 3.0)
            if len(y) < target_len:
                y = np.pad(y, (0, target_len - len(y)))
            else:
                y = y[:target_len]

            # Peak-normalize to [-1, +1] — MUST match training pipeline
            peak = np.max(np.abs(y))
            if peak > 1e-6:
                y = y / peak

            feats = []

            # ── MFCC + deltas  (6 × n_mfcc dims) ────────────────────────────
            mfcc    = librosa.feature.mfcc(
                y=y, sr=self.sr,
                n_mfcc=self.n_mfcc,
                n_fft=self.n_fft,
                hop_length=self.hop_len,
            )
            d_mfcc  = librosa.feature.delta(mfcc)
            d2_mfcc = librosa.feature.delta(mfcc, order=2)

            feats.extend([mfcc.mean(axis=1),    mfcc.std(axis=1)])
            feats.extend([d_mfcc.mean(axis=1),  d_mfcc.std(axis=1)])
            feats.extend([d2_mfcc.mean(axis=1), d2_mfcc.std(axis=1)])

            # ── Chroma (24 dims) ─────────────────────────────────────────────
            chroma = librosa.feature.chroma_stft(
                y=y, sr=self.sr,
                n_fft=self.n_fft,
                hop_length=self.hop_len,
            )
            feats.extend([chroma.mean(axis=1), chroma.std(axis=1)])

            # ── Spectral contrast (14 dims) ──────────────────────────────────
            contrast = librosa.feature.spectral_contrast(
                y=y, sr=self.sr,
                n_fft=self.n_fft,
                hop_length=self.hop_len,
            )
            feats.extend([contrast.mean(axis=1), contrast.std(axis=1)])

            # ── Tonnetz (12 dims) ────────────────────────────────────────────
            try:
                harm    = librosa.effects.harmonic(y)
                tonnetz = librosa.feature.tonnetz(y=harm, sr=self.sr)
                feats.extend([tonnetz.mean(axis=1), tonnetz.std(axis=1)])
            except Exception:
                feats.extend([np.zeros(6), np.zeros(6)])

            # ── RMS + ZCR (4 dims) ───────────────────────────────────────────
            rms_feat = librosa.feature.rms(y=y, hop_length=self.hop_len)
            zcr      = librosa.feature.zero_crossing_rate(
                y, hop_length=self.hop_len
            )
            feats.extend([
                rms_feat.mean(keepdims=True), rms_feat.std(keepdims=True),
                zcr.mean(keepdims=True),       zcr.std(keepdims=True),
            ])

            vec = np.concatenate([np.atleast_1d(f).ravel() for f in feats])

            if vec.shape[0] != self._expected_dim:
                log.warning(
                    "FeatureExtractor: dim mismatch! got=%d  expected=%d",
                    vec.shape[0], self._expected_dim,
                )

            return vec.astype(np.float32)

        except Exception as e:
            log.warning(
                "FeatureExtractor.extract FAILED: %s: %s",
                type(e).__name__, e,
            )
            traceback.print_exc()
            return None


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class InferencePipeline:
    """Loads scaler → PCA → SVC and runs prediction."""

    def __init__(self):
        self._scaler     = None
        self._pca        = None
        self._classifier = None
        self._ready      = False
        self._load()

    def _load(self):
        try:
            self._scaler = joblib.load(str(MODELS_DIR / "scaler.pkl"))
            self._pca    = joblib.load(str(MODELS_DIR / "pca.pkl"))
            clf_path     = MODELS_DIR / "zone_classifier.pkl"
            if not clf_path.exists():
                clf_path = MODELS_DIR / "mlp_sklearn.pkl"
            self._classifier = joblib.load(str(clf_path))
            self._ready      = True
            log.info(
                "InferencePipeline: loaded %s  n_features_in=%d  classes=%s",
                clf_path.name,
                self._classifier.n_features_in_,
                list(self._classifier.classes_),
            )
        except FileNotFoundError as e:
            log.error("Model file missing: %s", e)
        except Exception as e:
            log.error("InferencePipeline load error: %s", e)

    @property
    def ready(self) -> bool:
        return self._ready

    def predict(self, features: np.ndarray) -> Optional[ZonePrediction]:
        if not self._ready:
            return None
        try:
            x       = features.reshape(1, -1)
            x       = self._scaler.transform(x)
            x       = self._pca.transform(x)
            pred_id = int(self._classifier.predict(x)[0])
            zone    = ZONE_LABELS.get(pred_id, "NEUTRAL")

            if hasattr(self._classifier, "predict_proba"):
                proba = self._classifier.predict_proba(x)[0]
                conf  = float(proba[pred_id])
                probs = {ZONE_LABELS[i]: float(proba[i])
                         for i in range(len(proba))}
            elif hasattr(self._classifier, "decision_function"):
                df   = self._classifier.decision_function(x)[0]
                e    = np.exp(df - df.max())
                soft = e / e.sum()
                conf = float(soft[pred_id])
                probs = {ZONE_LABELS[i]: float(soft[i])
                         for i in range(len(soft))}
            else:
                conf  = 1.0
                probs = {z: (1.0 if z == zone else 0.0)
                         for z in ZONE_LABELS.values()}

            return ZonePrediction(
                zone          = zone,
                zone_id       = pred_id,
                confidence    = conf,
                probabilities = probs,
                window_rms    = 0.0,
                is_speech     = True,
                latency_ms    = 0.0,
            )
        except Exception as e:
            log.warning(
                "InferencePipeline.predict FAILED: %s: %s",
                type(e).__name__, e,
            )
            traceback.print_exc()
            return None


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class InferenceEngine:
    """
    Manages microphone capture, ring buffer, and prediction loop.

    CRITICAL DESIGN RULE:
    _audio_callback does NOTHING except:
        1. Check mic-paused gate
        2. Average channels to mono
        3. Apply gain + clip
        4. Extend ring buffer
    All heavy work is in _run_loop (background thread).
    """

    def __init__(
        self,
        device        : Optional[int]      = None,
        sr            : int                = TARGET_SR,
        window_sec    : float              = WINDOW_SEC,
        hop_sec       : float              = HOP_SEC,
        on_prediction : Optional[Callable] = None,
        debug         : bool               = False,
    ):
        self.device         = device
        self.target_sr      = sr
        self.window_sec     = window_sec
        self.hop_sec        = hop_sec
        self.on_prediction  = on_prediction
        self.debug          = debug

        self._use_sr        : int   = sr
        self._resample      : bool  = False
        self._native_sr     : Optional[int] = None

        self._ring_buffer   : deque = deque(maxlen=WINDOW_SAMPS)

        self._extractor     = FeatureExtractor(sr=sr)
        self._pipeline      = InferencePipeline()

        self._running       : bool  = False
        self._stream        = None
        self._thread        = None

        self._mic_paused    : bool  = False
        self._last_pred     : Optional[ZonePrediction] = None
        self._pred_count    : int   = 0
        self._silence_streak: int   = 0

        self._lang_monitor      = LanguageMonitor()
        self._lang_check_every  : int = 6
        self.on_language_result : Optional[Callable] = None

        self._stats = {
            "total_predictions": 0,
            "speech_frames"    : 0,
            "silence_frames"   : 0,
            "avg_latency_ms"   : 0.0,
            "max_latency_ms"   : 0.0,
            "errors"           : 0,
        }
        self._lat_buf: list[float] = []

    # ── Mic control ───────────────────────────────────────────────────────────

    def pause_mic(self):
        self._mic_paused     = True
        self._silence_streak = 0
        log.info("Mic paused.")

    def resume_mic(self):
        self._mic_paused     = False
        self._silence_streak = 0
        log.info("Mic resumed.")

    @property
    def mic_active(self) -> bool:
        return not self._mic_paused

    def latest(self) -> Optional[ZonePrediction]:
        return self._last_pred

    def smoothed_zone(self) -> str:
        return self._last_pred.zone if self._last_pred else "NEUTRAL"

    # ══════════════════════════════════════════════════════════════════════════
    # AUDIO CALLBACK — absolute minimum work
    # ══════════════════════════════════════════════════════════════════════════

    def _audio_callback(self, indata, frames, time_info, status):
        if self._mic_paused:
            return
        audio = indata.mean(axis=1) if indata.ndim > 1 else indata.ravel()
        audio = audio.astype(np.float32)       # raw audio — no gain/clip
        self._ring_buffer.extend(audio)

    # ══════════════════════════════════════════════════════════════════════════
    # PREDICTION LOOP — all DSP + inference lives here
    # ══════════════════════════════════════════════════════════════════════════

    def _run_loop(self):
        raw_window_samps = int(self._use_sr * self.window_sec)
        fill_time        = self.window_sec

        log.info(
            "  [Info ] Waiting %ds for buffer fill (%d samples @ %dHz), "
            "then predictions every %.1fs ...",
            fill_time, raw_window_samps, self._use_sr, self.hop_sec,
        )
        log.info("  [Thread] InferenceLoop started (alive=True)")
        time.sleep(fill_time)

        _loop_iter = 0

        while self._running:
            t0 = time.perf_counter()

            try:
                if len(self._ring_buffer) < raw_window_samps:
                    time.sleep(0.05)
                    continue

                window_raw = np.array(list(self._ring_buffer), dtype=np.float32)

                if self._resample:
                    try:
                        window = librosa.resample(
                            window_raw,
                            orig_sr   = self._use_sr,
                            target_sr = self.target_sr,
                            res_type  = "linear",
                        )
                    except Exception as resamp_err:
                        log.debug("Resample error: %s — using raw", resamp_err)
                        window = window_raw
                else:
                    window = window_raw

                if len(window) > WINDOW_SAMPS:
                    window = window[:WINDOW_SAMPS]
                elif len(window) < WINDOW_SAMPS:
                    window = np.pad(window, (0, WINDOW_SAMPS - len(window)))

                rms       = float(np.sqrt(np.mean(window ** 2)))
                is_speech = rms > RMS_SILENCE

                _loop_iter += 1
                if _loop_iter <= 3:
                    log.info(
                        "  [Loop iter=%d] window=%d samp  rms=%.5f"
                        "  is_speech=%s  threshold=%s",
                        _loop_iter, len(window), rms, is_speech, RMS_SILENCE,
                    )

                if not is_speech:
                    self._silence_streak += 1
                    if self._silence_streak in (10, 40):
                        log.warning(
                            "Continuous silence: RMS=%.5f < %s  (gain=%sx). "
                            "Run: python realtime_inference.py --list-devices",
                            rms, RMS_SILENCE, INPUT_GAIN,
                        )
                else:
                    self._silence_streak = 0

                if is_speech:
                    feats = self._extractor.extract(window)
                    if feats is not None:

                        # ── dim log (first 3 iters only, no f-string expr) ──
                        if _loop_iter <= 3:
                            expected = (
                                self._pipeline._classifier.n_features_in_
                                if self._pipeline.ready else "?"
                            )
                            log.info(
                                "  [Loop] Feature dim=%d  (model expects %s)",
                                feats.shape[0], expected,
                            )

                        pred = self._pipeline.predict(feats)
                        if pred is not None:
                            lat_ms          = (time.perf_counter() - t0) * 1000
                            pred.window_rms = rms
                            pred.is_speech  = True
                            pred.latency_ms = lat_ms

                            self._last_pred   = pred
                            self._pred_count += 1

                            self._stats["total_predictions"] += 1
                            self._stats["speech_frames"]     += 1
                            self._lat_buf.append(lat_ms)
                            if lat_ms > self._stats["max_latency_ms"]:
                                self._stats["max_latency_ms"] = lat_ms
                            self._stats["avg_latency_ms"] = float(
                                np.mean(self._lat_buf[-100:])
                            )

                            # language check every N preds
                            if (self._lang_monitor.available
                                    and self._pred_count % self._lang_check_every == 0
                                    and self.on_language_result is not None):
                                _buf = window.copy()
                                _sr  = self.target_sr
                                _cb  = self.on_language_result
                                _mon = self._lang_monitor
                                def _lang_task(
                                    buf=_buf, sr=_sr, cb=_cb, mon=_mon
                                ):
                                    res = mon.process(buf, sr)
                                    if res is not None:
                                        try:
                                            cb(res)
                                        except Exception:
                                            pass
                                threading.Thread(
                                    target=_lang_task, daemon=True,
                                    name="LangCheck",
                                ).start()

                            bar = ("█" * int(pred.confidence * 20)).ljust(20)
                            print(
                                "  [%-10s] conf=%5.1f%%  |%s|  "
                                "RMS=%.4f  lat=%.0fms" % (
                                    pred.zone,
                                    pred.confidence * 100,
                                    bar,
                                    rms,
                                    lat_ms,
                                )
                            )

                            if self.on_prediction is not None:
                                try:
                                    self.on_prediction(pred)
                                except Exception as cb_err:
                                    log.debug("on_prediction error: %s", cb_err)
                                    self._stats["errors"] += 1
                        else:
                            log.warning(
                                "  [Loop] predict returned None  feats=%s",
                                feats.shape,
                            )
                            self._stats["errors"] += 1
                else:
                    self._stats["silence_frames"]    += 1
                    self._stats["total_predictions"] += 1

                    silence_pred = ZonePrediction(
                        zone          = "NEUTRAL",
                        zone_id       = 1,
                        confidence    = 1.0,
                        probabilities = {
                            "ENGAGE": 0.0, "NEUTRAL": 1.0, "CALM_DOWN": 0.0,
                        },
                        window_rms    = rms,
                        is_speech     = False,
                        latency_ms    = 0.0,
                    )
                    self._last_pred = silence_pred

                    if self.on_prediction is not None:
                        try:
                            self.on_prediction(silence_pred)
                        except Exception:
                            pass

            except Exception as loop_err:
                log.error(
                    "  [Thread] InferenceLoop EXCEPTION: %s: %s",
                    type(loop_err).__name__, loop_err,
                )
                traceback.print_exc()
                self._stats["errors"] += 1

            elapsed = time.perf_counter() - t0
            sleep   = max(0.0, self.hop_sec - elapsed)
            time.sleep(sleep)

        log.info("  [Thread] InferenceLoop exited cleanly.")

    # ── start() ───────────────────────────────────────────────────────────────

    def start(self):
        if self._running:
            return

        try:
            dev_info        = sd.query_devices(self.device, "input")
            self._native_sr = int(dev_info["default_samplerate"])
            channels        = min(int(dev_info["max_input_channels"]), 2)
        except Exception as probe_err:
            log.warning("Device probe failed: %s — using defaults", probe_err)
            self._native_sr = self.target_sr
            channels        = 1

        use_sr         = self.target_sr
        self._resample = False

        try:
            probe = sd.InputStream(
                device     = self.device,
                samplerate = self.target_sr,
                channels   = channels,
                dtype      = "float32",
                blocksize  = 512,
            )
            probe.start()
            probe.stop()
            probe.close()
            log.info(
                "Device supports %dHz natively — no resample needed.",
                self.target_sr,
            )
        except Exception:
            use_sr         = self._native_sr
            self._resample = True
            log.info(
                "Device native SR=%dHz. Will resample %d→%dHz in run loop.",
                self._native_sr, self._native_sr, self.target_sr,
            )

        self._use_sr = use_sr

        raw_window_samps  = int(use_sr * self.window_sec)
        self._ring_buffer = deque(maxlen=raw_window_samps)

        print(
            "  [Audio] Device=%s  StreamSR=%dHz  NativeSR=%dHz  "
            "Ch=%d  Resample=%s  Gain=%sx  RingBuf=%dsamp" % (
                self.device, use_sr, self._native_sr,
                channels, self._resample, INPUT_GAIN, raw_window_samps,
            )
        )

        self._running = True

        self._stream = sd.InputStream(
            device     = self.device,
            samplerate = use_sr,
            channels   = channels,
            dtype      = "float32",
            blocksize  = 1024,
            callback   = self._audio_callback,
        )
        self._stream.start()
        log.info("  [Audio] Stream started successfully.")

        self._thread = threading.Thread(
            target = self._run_loop,
            daemon = True,
            name   = "InferenceLoop",
        )
        self._thread.start()

    def stop(self):
        if not self._running:
            return
        self._running = False
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=5.0)

    @property
    def stats(self) -> dict:
        return dict(self._stats)


# ══════════════════════════════════════════════════════════════════════════════
# FILE-BASED INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def infer_file(
    wav_path  : str,
    pipeline  : Optional[InferencePipeline] = None,
    extractor : Optional[FeatureExtractor]  = None,
) -> Optional[ZonePrediction]:
    """Run inference on a WAV file. Used by controller.py run_on_files()."""
    try:
        audio, sr = librosa.load(wav_path, sr=TARGET_SR, mono=True)
        rms = float(np.sqrt(np.mean(audio ** 2)))

        if pipeline  is None: pipeline  = InferencePipeline()
        if extractor is None: extractor = FeatureExtractor()
        if not pipeline.ready:
            return None

        feats = extractor.extract(audio)
        if feats is None:
            return None

        t0   = time.perf_counter()
        pred = pipeline.predict(feats)
        lat  = (time.perf_counter() - t0) * 1000

        if pred is None:
            return None

        pred.window_rms = rms
        pred.is_speech  = rms > RMS_SILENCE
        pred.latency_ms = lat
        return pred

    except Exception as e:
        log.error("infer_file(%s): %s", wav_path, e)
        return None


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _list_devices():
    print("\n" + "═" * 62)
    print("  Available Audio Input Devices")
    print("─" * 62)
    found = False
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            mark = "  ◄ default" if i == sd.default.device[0] else ""
            print(
                "  [%2d] %-40s SR=%d  ch=%d%s" % (
                    i, d["name"],
                    int(d["default_samplerate"]),
                    d["max_input_channels"],
                    mark,
                )
            )
            found = True
    if not found:
        print("  No input devices found.")
    print("─" * 62)
    print("  Usage: python realtime_inference.py --device <index>")
    print("═" * 62 + "\n")


def _run_cli(duration: float, device: Optional[int], debug: bool = False):
    print("\n" + "═" * 60)
    print("  REALTIME INFERENCE — Standalone Test")
    print("═" * 60)
    print("  Duration  : %gs" % duration)
    print("  SR target : %d Hz  |  Window: %gs  Hop: %gs"
          % (TARGET_SR, WINDOW_SEC, HOP_SEC))
    print("  RMS gate  : %s  |  Gain: %sx" % (RMS_SILENCE, INPUT_GAIN))
    print("  n_mfcc    : %d  |  Feature dim: %d"
          % (N_MFCC_REALTIME, 6 * N_MFCC_REALTIME + 54))

    pipeline = InferencePipeline()
    if not pipeline.ready:
        print("  Pipeline not ready — check models/ directory.")
        return

    predictions: list[ZonePrediction] = []

    def on_pred(pred: ZonePrediction):
        predictions.append(pred)

    engine = InferenceEngine(device=device, on_prediction=on_pred, debug=debug)
    engine.start()

    start = time.time()
    try:
        while time.time() - start < duration:
            elapsed = time.time() - start
            tick    = int(elapsed)
            if tick % 2 == 0 and tick != getattr(_run_cli, "_last_rms_t", -1):
                _run_cli._last_rms_t = tick
                buf = list(engine._ring_buffer)
                if buf:
                    live_rms     = float(
                        np.sqrt(np.mean(np.array(buf, dtype=np.float32) ** 2))
                    )
                    fill_pct     = int(len(buf) / engine._ring_buffer.maxlen * 100)
                    thread_alive = (
                        engine._thread.is_alive() if engine._thread else False
                    )
                    print(
                        "  [Monitor] t=%ds  buf=%d%%  live_rms=%.5f"
                        "  speech=%s  thread=%s  total_preds=%d" % (
                            tick, fill_pct, live_rms,
                            "YES" if live_rms > RMS_SILENCE else "no",
                            "alive" if thread_alive else "DEAD",
                            engine._stats["total_predictions"],
                        )
                    )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()

    n       = len(predictions)
    speech  = [p for p in predictions if p.is_speech]
    silence = [p for p in predictions if not p.is_speech]

    avg_lat  = float(np.mean([p.latency_ms for p in speech])) if speech else 0.0
    max_lat  = float(np.max( [p.latency_ms for p in speech])) if speech else 0.0
    avg_conf = float(np.mean([p.confidence for p in speech])) if speech else 0.0

    zone_counts = {z: sum(1 for p in speech if p.zone == z)
                   for z in ZONE_LABELS.values()}

    print("\n  Engine stopped. Total predictions: %d" % n)
    print("\n" + "─" * 60)
    print("  Session Summary  (%d speech, %d silence)" % (len(speech), len(silence)))
    print("─" * 60)
    for zone, count in zone_counts.items():
        pct = (count / max(len(speech), 1)) * 100
        bar = "█" * int(pct / 5)
        print("  %-12s %3d  (%5.1f%%)  %s" % (zone, count, pct, bar))
    print("\n  Avg latency   : %.1f ms" % avg_lat)
    print("  Max latency   : %.1f ms" % max_lat)
    print("  Avg confidence: %.4f"    % avg_conf)
    print("  Errors        : %d"      % engine._stats["errors"])

    if n == 0:
        print("\n  Zero predictions — ring buffer never filled.")
        print("     Run: python realtime_inference.py --list-devices")
    elif len(speech) == 0:
        print("\n  All frames were silence. RMS < %s." % RMS_SILENCE)
        print("     Increase INPUT_GAIN or try a different device.")
    else:
        print("\n  Pipeline OK — Ready for backend launch.")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Realtime Inference Engine — standalone test"
    )
    parser.add_argument("--duration",     type=float, default=25.0)
    parser.add_argument("--device",       type=int,   default=0)
    parser.add_argument("--debug",        action="store_true")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        _list_devices()
    else:
        _run_cli(duration=args.duration, device=args.device, debug=args.debug)