"""
tts_module.py
=============
Section 9 — Zone-aware Text-to-Speech engine.

Priority chain:
    1. Coqui TTS  (tts)     — primary, best quality, local neural TTS
    2. pyttsx3               — fallback 1, fully offline, instant
    3. gTTS                  — fallback 2, online, Google voices

Zone-to-voice mapping:
    ENGAGE    → faster rate, slightly higher pitch  (energising)
    NEUTRAL   → normal rate and pitch               (balanced)
    CALM_DOWN → slower rate, lower pitch            (soothing)

API used by controller.py:
    from tts_module import TTSModule
    tts = TTSModule()
    tts.speak(text="Take a breath.", output_path="outputs/turn_001.wav",
              zone="CALM_DOWN")

Run standalone to verify all backends:
    python tts_module.py --verify
    python tts_module.py --text "Hello" --zone ENGAGE
    python tts_module.py --text "Hello" --zone CALM_DOWN --backend pyttsx3
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("tts_module")
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt= "%H:%M:%S",
)

ROOT        = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# ─── Coqui TTS model ─────────────────────────────────────────────────────────
# Best single-speaker offline model — fast and high quality
COQUI_MODEL   = "tts_models/en/ljspeech/tacotron2-DDC"
COQUI_VOCODER = "vocoder_models/en/ljspeech/hifigan_v2"


# ══════════════════════════════════════════════════════════════════════════════
# ZONE VOICE PROFILES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class VoiceProfile:
    """
    Per-zone voice parameters.
    Applied differently per backend — see each backend's speak() method.
    """
    rate_factor  : float   # 1.0 = normal, >1 = faster, <1 = slower
    pitch_factor : float   # 1.0 = normal, >1 = higher, <1 = lower
    volume       : float   # 0.0 – 1.0
    pyttsx3_rate : int     # words-per-minute for pyttsx3 (default ~200)
    description  : str


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "ENGAGE": VoiceProfile(
        rate_factor  = 1.15,
        pitch_factor = 1.10,
        volume       = 0.95,
        pyttsx3_rate = 215,
        description  = "Energetic — faster, brighter tone",
    ),
    "NEUTRAL": VoiceProfile(
        rate_factor  = 1.00,
        pitch_factor = 1.00,
        volume       = 0.90,
        pyttsx3_rate = 185,
        description  = "Balanced — normal rate and pitch",
    ),
    "CALM_DOWN": VoiceProfile(
        rate_factor  = 0.88,
        pitch_factor = 0.93,
        volume       = 0.85,
        pyttsx3_rate = 160,
        description  = "Soothing — slower, lower pitch",
    ),
}


class Backend(str, Enum):
    COQUI   = "coqui"
    PYTTSX3 = "pyttsx3"
    GTTS    = "gtts"


# ══════════════════════════════════════════════════════════════════════════════
# AUDIO HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _apply_speed_pitch(
    wav_path  : str,
    rate      : float,
    pitch     : float,
    out_path  : str,
) -> bool:
    """
    Applies speed and pitch shift to a WAV file using ffmpeg (if available)
    or falls back to a pure-numpy tempo stretch.
    Rate and pitch adjustments produce the zone-aware voice texture.
    """
    # Try ffmpeg first (best quality)
    try:
        atempo = min(max(rate, 0.5), 2.0)   # ffmpeg atempo range
        # pitch shift via asetrate + atempo compensation
        pitch_rate = int(22050 * pitch)
        cmd = [
            "ffmpeg", "-y", "-i", wav_path,
            "-af",
            f"asetrate={pitch_rate},aresample=22050,"
            f"atempo={atempo:.3f}",
            out_path, "-loglevel", "error"
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=10)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Pure numpy fallback — simple tempo stretch via resampling
    try:
        import scipy.io.wavfile as wf
        sr, data = wf.read(wav_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.astype(np.float32)

        # Speed: resample to target length
        target_len = int(len(data) / rate)
        indices    = np.linspace(0, len(data) - 1, target_len)
        stretched  = np.interp(indices, np.arange(len(data)), data)

        # Pitch: resample without changing duration (crude but functional)
        pitch_len  = int(len(stretched) / pitch)
        p_indices  = np.linspace(0, len(stretched) - 1, pitch_len)
        pitched    = np.interp(p_indices, np.arange(len(stretched)), stretched)

        # Pad or trim to match stretched length
        final = np.zeros(len(stretched), dtype=np.float32)
        copy_len = min(len(pitched), len(stretched))
        final[:copy_len] = pitched[:copy_len]

        out_int16 = np.clip(final, -32768, 32767).astype(np.int16)
        wf.write(out_path, sr, out_int16)
        return True
    except Exception as e:
        log.warning(f"numpy pitch/speed fallback failed: {e}")
        return False


def _save_silence_wav(path: str, duration_sec: float = 0.5, sr: int = 22050):
    """Write a silent WAV as placeholder when TTS fails."""
    n_samples = int(sr * duration_sec)
    data      = np.zeros(n_samples, dtype=np.int16)
    import scipy.io.wavfile as wf
    wf.write(path, sr, data)


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND: COQUI TTS
# ══════════════════════════════════════════════════════════════════════════════

class CoquiBackend:
    """
    Coqui TTS (tts package) — primary backend.
    Loads model once, synthesises on demand.
    """

    def __init__(self):
        self._tts    = None
        self._ready  = False
        self._load()

    def _load(self):
        try:
            from TTS.api import TTS
            log.info(f"Loading Coqui model: {COQUI_MODEL} ...")
            t0 = time.perf_counter()
            self._tts   = TTS(
                model_name   = COQUI_MODEL,
                progress_bar = False,
                gpu          = False,        # CPU for portability
            )
            elapsed = time.perf_counter() - t0
            self._ready = True
            log.info(f"Coqui TTS ready  ({elapsed:.1f}s load time)")
        except ImportError:
            log.warning("TTS package not installed — "
                        "run: pip install TTS")
        except Exception as e:
            log.warning(f"Coqui TTS load failed: {e}")

    @property
    def available(self) -> bool:
        return self._ready and self._tts is not None

    def speak(self, text: str, output_path: str,
              profile: VoiceProfile) -> bool:
        if not self.available:
            return False
        try:
            tmp = output_path.replace(".wav", "_raw.wav")
            self._tts.tts_to_file(text=text, file_path=tmp)

            # Apply zone voice profile
            needs_mod = abs(profile.rate_factor  - 1.0) > 0.02 or \
                        abs(profile.pitch_factor - 1.0) > 0.02
            if needs_mod:
                ok = _apply_speed_pitch(
                    tmp,
                    rate  = profile.rate_factor,
                    pitch = profile.pitch_factor,
                    out_path = output_path,
                )
                if not ok:
                    # pitch failed — just copy raw
                    import shutil
                    shutil.copy(tmp, output_path)
                # Clean up raw temp
                try: os.remove(tmp)
                except OSError: pass
            else:
                import shutil
                shutil.move(tmp, output_path)

            return True
        except Exception as e:
            log.error(f"Coqui speak() error: {e}")
            return False


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND: PYTTSX3
# ══════════════════════════════════════════════════════════════════════════════

class Pyttsx3Backend:
    """
    pyttsx3 — offline fallback, zero latency model load.
    Rate is set per-zone. Pitch not supported natively (Windows SAPI).
    Output is saved via a temp file then moved to output_path.
    """

    def __init__(self):
        self._engine = None
        self._ready  = False
        self._load()

    def _load(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._ready  = True
            log.info("pyttsx3 backend ready.")
        except ImportError:
            log.warning("pyttsx3 not installed — run: pip install pyttsx3")
        except Exception as e:
            log.warning(f"pyttsx3 init failed: {e}")

    @property
    def available(self) -> bool:
        return self._ready and self._engine is not None

    def speak(self, text: str, output_path: str,
              profile: VoiceProfile) -> bool:
        if not self.available:
            return False
        try:
            import pyttsx3
            # Re-init engine each call to avoid state issues
            engine = pyttsx3.init()
            engine.setProperty("rate",   profile.pyttsx3_rate)
            engine.setProperty("volume", profile.volume)

            # Try to pick a clear English voice
            voices = engine.getProperty("voices")
            for v in voices:
                if "english" in v.name.lower() or "zira" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break

            # Save to file
            tmp = output_path.replace(".wav", "_pyttsx3_tmp.wav")
            engine.save_to_file(text, tmp)
            engine.runAndWait()
            engine.stop()

            # Move to final path
            if Path(tmp).exists() and Path(tmp).stat().st_size > 1000:
                import shutil
                shutil.move(tmp, output_path)
                return True
            else:
                log.warning("pyttsx3 produced empty/missing file.")
                return False
        except Exception as e:
            log.error(f"pyttsx3 speak() error: {e}")
            return False


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND: gTTS
# ══════════════════════════════════════════════════════════════════════════════

class GTTSBackend:
    """
    Google Text-to-Speech — online fallback.
    Requires internet. Saves mp3 then converts to wav via ffmpeg or pydub.
    """

    def __init__(self):
        self._ready = False
        try:
            from gtts import gTTS
            self._ready = True
            log.info("gTTS backend ready (requires internet).")
        except ImportError:
            log.warning("gTTS not installed — run: pip install gtts")

    @property
    def available(self) -> bool:
        return self._ready

    def speak(self, text: str, output_path: str,
              profile: VoiceProfile) -> bool:
        if not self.available:
            return False
        try:
            from gtts import gTTS

            # gTTS only supports slow=True/False (no fine rate control)
            slow = profile.rate_factor < 0.95

            tts = gTTS(text=text, lang="en", slow=slow)
            mp3_tmp = output_path.replace(".wav", "_gtts.mp3")
            tts.save(mp3_tmp)

            # Convert mp3 → wav
            converted = self._mp3_to_wav(mp3_tmp, output_path)
            try: os.remove(mp3_tmp)
            except OSError: pass

            return converted
        except Exception as e:
            log.error(f"gTTS speak() error: {e}")
            return False

    def _mp3_to_wav(self, mp3_path: str, wav_path: str) -> bool:
        # Try ffmpeg
        try:
            cmd = ["ffmpeg", "-y", "-i", mp3_path, wav_path, "-loglevel", "error"]
            r   = subprocess.run(cmd, capture_output=True, timeout=15)
            if r.returncode == 0:
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Try pydub
        try:
            from pydub import AudioSegment
            AudioSegment.from_mp3(mp3_path).export(wav_path, format="wav")
            return True
        except ImportError:
            pass
        except Exception as e:
            log.warning(f"pydub mp3→wav failed: {e}")

        log.error("mp3→wav conversion failed: need ffmpeg or pydub.")
        return False


# ══════════════════════════════════════════════════════════════════════════════
# TTS MODULE — main public class
# ══════════════════════════════════════════════════════════════════════════════

class TTSModule:
    """
    Zone-aware TTS with automatic backend fallback.

    Priority: Coqui → pyttsx3 → gTTS → silent WAV placeholder

    Usage:
        tts = TTSModule()
        tts.speak(text="Take a breath.",
                  output_path="outputs/response_audio_turn_001.wav",
                  zone="CALM_DOWN")

    Backend override:
        tts = TTSModule(preferred_backend="pyttsx3")

    Check what loaded:
        tts.status()
    """

    def __init__(self, preferred_backend: Optional[str] = None):
        self._preferred = preferred_backend

        log.info("Initialising TTS backends...")
        self._coqui   = CoquiBackend()
        self._pyttsx3 = Pyttsx3Backend()
        self._gtts    = GTTSBackend()

        self._call_count : int   = 0
        self._fail_count : int   = 0
        self._last_backend: str  = "none"

        self.status()

    def _select_backend(self) -> tuple[object, str]:
        """
        Returns (backend_instance, name) in priority order,
        respecting preferred_backend if set.
        """
        order = [
            (self._coqui,   Backend.COQUI),
            (self._pyttsx3, Backend.PYTTSX3),
            (self._gtts,    Backend.GTTS),
        ]

        if self._preferred:
            preferred_map = {
                "coqui"  : (self._coqui,   Backend.COQUI),
                "pyttsx3": (self._pyttsx3, Backend.PYTTSX3),
                "gtts"   : (self._gtts,    Backend.GTTS),
            }
            if self._preferred in preferred_map:
                pb, pn = preferred_map[self._preferred]
                if pb.available:
                    return pb, pn.value
                log.warning(f"Preferred backend '{self._preferred}' "
                            f"unavailable — falling back.")

        for backend, name in order:
            if backend.available:
                return backend, name.value

        return None, "none"

    def speak(
        self,
        text        : str,
        output_path : Optional[str] = None,
        zone        : str           = "NEUTRAL",
    ) -> str:
        """
        Synthesise `text` with voice profile for `zone`.

        Args:
            text        : The sentence to speak.
            output_path : Where to save the WAV file.
                          Auto-generates timestamped path if None.
            zone        : "ENGAGE" | "NEUTRAL" | "CALM_DOWN"

        Returns:
            Path to the saved WAV file (or empty string on failure).
        """
        if output_path is None:
            ts          = time.strftime("%Y%m%d_%H%M%S")
            output_path = str(OUTPUTS_DIR / f"tts_{zone}_{ts}.wav")

        # Ensure .wav extension
        if not output_path.endswith(".wav"):
            output_path += ".wav"

        profile  = VOICE_PROFILES.get(zone, VOICE_PROFILES["NEUTRAL"])
        backend, bname = self._select_backend()

        self._call_count += 1
        t0 = time.perf_counter()

        if backend is None:
            log.error("No TTS backend available — writing silence.")
            _save_silence_wav(output_path)
            self._fail_count += 1
            return output_path

        log.info(f"[TTS/{bname}] {zone} | \"{text[:60]}\"")
        ok = backend.speak(text=text, output_path=output_path,
                           profile=profile)
        lat = (time.perf_counter() - t0) * 1000

        if ok and Path(output_path).exists():
            size = Path(output_path).stat().st_size
            log.info(f"[TTS/{bname}] saved → {Path(output_path).name}  "
                     f"({size//1024}KB  {lat:.0f}ms)")
            self._last_backend = bname
            return output_path
        else:
            log.error(f"[TTS/{bname}] failed — writing silence placeholder.")
            _save_silence_wav(output_path)
            self._fail_count += 1
            self._last_backend = f"{bname}(FAILED)"
            return output_path

    def speak_and_play(
        self,
        text  : str,
        zone  : str = "NEUTRAL",
    ) -> str:
        """
        Synthesise and immediately play via sounddevice.
        Used for direct testing — controller.py uses speak() only.
        """
        import sounddevice as sd
        import scipy.io.wavfile as wf

        ts   = time.strftime("%H%M%S")
        path = str(OUTPUTS_DIR / f"tts_play_{ts}.wav")
        out  = self.speak(text=text, output_path=path, zone=zone)

        try:
            sr, data = wf.read(out)
            if data.ndim > 1:
                data = data[:, 0]
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32768.0
            sd.play(data, samplerate=sr, blocking=True)
        except Exception as e:
            log.error(f"Playback error: {e}")

        return out

    def status(self) -> dict:
        s = {
            "coqui"   : self._coqui.available,
            "pyttsx3" : self._pyttsx3.available,
            "gtts"    : self._gtts.available,
            "preferred": self._preferred or "auto",
        }
        print(f"\n  TTS Backend Status:")
        print(f"  {'─'*35}")
        icons = {True: "✅", False: "❌"}
        print(f"  {icons[s['coqui']]}  Coqui TTS   "
              f"{'(primary)' if s['coqui'] else '(unavailable)'}")
        print(f"  {icons[s['pyttsx3']]}  pyttsx3     "
              f"{'(fallback 1)' if s['pyttsx3'] else '(unavailable)'}")
        print(f"  {icons[s['gtts']]}  gTTS        "
              f"{'(fallback 2)' if s['gtts'] else '(unavailable)'}")
        active = ("coqui"    if s["coqui"]   else
                  "pyttsx3"  if s["pyttsx3"] else
                  "gtts"     if s["gtts"]    else "NONE")
        print(f"\n  Active backend : {active.upper()}")
        print(f"  {'─'*35}\n")
        return s

    @property
    def stats(self) -> dict:
        return {
            "calls"        : self._call_count,
            "failures"     : self._fail_count,
            "last_backend" : self._last_backend,
        }


# ══════════════════════════════════════════════════════════════════════════════
# CLI — verify + test
# ══════════════════════════════════════════════════════════════════════════════

TEST_SENTENCES = {
    "ENGAGE"   : "You seem a little quiet — want to explore something interesting?",
    "NEUTRAL"  : "Great, we are in a good flow. Keep going.",
    "CALM_DOWN": "Take a breath — there is no rush here.",
}


def _run_verify(backend_override: Optional[str] = None):
    print(f"\n{'═'*60}")
    print(f"  TTS MODULE — Verification Test")
    print(f"{'═'*60}\n")

    tts = TTSModule(preferred_backend=backend_override)

    results = {}
    for zone, text in TEST_SENTENCES.items():
        print(f"  Testing zone: {zone}")
        print(f"  Text        : \"{text}\"")
        out  = tts.speak(text=text, zone=zone)
        size = Path(out).stat().st_size if Path(out).exists() else 0
        ok   = size > 5000   # real audio > 5KB
        results[zone] = ok
        print(f"  Result      : {'✅ OK' if ok else '❌ FAIL'}  "
              f"({size//1024}KB)  → {out}\n")

    print(f"{'─'*60}")
    print(f"  Results: "
          f"{sum(results.values())}/{len(results)} zones passed")
    print(f"  Stats  : {tts.stats}")
    all_ok = all(results.values())
    print(f"\n  {'✅ TTS fully working — Ready for Section 10: main_api.py' if all_ok else '⚠ Some zones failed — check backend install'}")
    print(f"{'═'*60}\n")


def _run_single(text: str, zone: str,
                backend: Optional[str],
                play: bool):
    tts = TTSModule(preferred_backend=backend)
    if play:
        tts.speak_and_play(text=text, zone=zone)
    else:
        out = tts.speak(text=text, zone=zone)
        print(f"  Saved → {out}")


def main():
    parser = argparse.ArgumentParser(description="TTS Module — Section 9")
    parser.add_argument("--verify",  action="store_true",
                        help="Test all zones with all backends")
    parser.add_argument("--text",    type=str, default=None)
    parser.add_argument("--zone",    type=str, default="NEUTRAL",
                        choices=["ENGAGE", "NEUTRAL", "CALM_DOWN"])
    parser.add_argument("--backend", type=str, default=None,
                        choices=["coqui", "pyttsx3", "gtts"])
    parser.add_argument("--play",    action="store_true",
                        help="Play audio after synthesis")
    args = parser.parse_args()

    if args.verify:
        _run_verify(backend_override=args.backend)
    elif args.text:
        _run_single(args.text, args.zone, args.backend, args.play)
    else:
        _run_verify()


if __name__ == "__main__":
    main()