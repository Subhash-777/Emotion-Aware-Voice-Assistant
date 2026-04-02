"""
controller.py
=============
Section 8 — Arousal zone controller.

Sits between InferenceEngine and the rest of the system:

    InferenceEngine → ZonePrediction
                            ↓
                      ZoneController
                     /      |       \
              TTS trigger  WS push  Session log
                     \      |       /
                      main_api.py

Design decisions:
    - Hysteresis: zone must be stable for N consecutive frames before firing
    - Cooldown:   minimum gap between TTS triggers (prevents spam)
    - Smoothing:  majority vote over last K predictions
    - Thread-safe: all state behind a single lock

Imports used by main_api.py:
    from controller import ZoneController, ControllerConfig

Run standalone (no TTS, prints decisions):
    python controller.py --duration 30 --device 0
"""

from __future__ import annotations

import threading
import time
import json
import logging
from collections import deque
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional

from realtime_inference import InferenceEngine, ZonePrediction, infer_file

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt= "%H:%M:%S",
)
log = logging.getLogger("controller")

ROOT        = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ControllerConfig:
    """
    All tunable knobs in one place.

    hysteresis_frames : int
        How many consecutive frames must agree before a zone change fires.
        At 0.5s/frame → 2 frames = 1s stability required.

    cooldown_sec : float
        Minimum seconds between two TTS triggers.
        Prevents back-to-back firing when the speaker is on the boundary.

    smooth_window : int
        Number of recent predictions used for majority-vote smoothing.

    min_confidence : float
        Predictions below this confidence are treated as NEUTRAL (uncertain).

    silence_zone : str
        Zone to assign when is_speech=False.
        Default "NEUTRAL" — don't trigger on silence.

    enable_tts : bool
        Set False for dry-run / testing without audio output.

    enable_ws : bool
        Set False when running without the FastAPI backend.
    """
    hysteresis_frames : int   = 3
    cooldown_sec      : float = 4.0
    smooth_window     : int   = 5
    min_confidence    : float = 0.45
    silence_zone      : str   = "NEUTRAL"
    enable_tts        : bool  = True
    enable_ws         : bool  = True
    log_session       : bool  = True


# ══════════════════════════════════════════════════════════════════════════════
# ZONE STATE MACHINE
# ══════════════════════════════════════════════════════════════════════════════

class ZoneStateMachine:
    """
    Converts noisy per-frame predictions into stable zone transitions.

    States:
        PENDING  → accumulating frames for new candidate zone
        STABLE   → current zone confirmed, cooldown may be active

    Transition fires when:
        1. candidate zone != current zone
        2. candidate seen for >= hysteresis_frames consecutive frames
        3. cooldown elapsed since last transition
    """

    ZONES = ["ENGAGE", "NEUTRAL", "CALM_DOWN"]

    def __init__(self, cfg: ControllerConfig):
        self.cfg              = cfg
        self._current_zone    : str   = "NEUTRAL"
        self._candidate_zone  : str   = "NEUTRAL"
        self._candidate_count : int   = 0
        self._last_trigger_t  : float = 0.0
        self._lock            = threading.Lock()
        self._smooth_buf      : deque = deque(maxlen=cfg.smooth_window)

    def update(self, pred: ZonePrediction) -> Optional[str]:
        """
        Feed one prediction. Returns new zone string if a transition fires,
        else None.
        """
        with self._lock:
            # ── 1. Silence override ──────────────────────────────────────
            if not pred.is_speech:
                return None

            # ── 2. Confidence gate ───────────────────────────────────────
            effective_zone = (pred.zone
                              if pred.confidence >= self.cfg.min_confidence
                              else "NEUTRAL")

            # ── 3. Smoothing buffer ──────────────────────────────────────
            self._smooth_buf.append(effective_zone)
            smoothed = max(set(self._smooth_buf),
                           key=list(self._smooth_buf).count)

            # ── 4. Hysteresis counter ────────────────────────────────────
            if smoothed == self._candidate_zone:
                self._candidate_count += 1
            else:
                self._candidate_zone  = smoothed
                self._candidate_count = 1

            # ── 5. Transition check ──────────────────────────────────────
            if (self._candidate_count  >= self.cfg.hysteresis_frames
                    and self._candidate_zone != self._current_zone):

                now     = time.time()
                elapsed = now - self._last_trigger_t

                if elapsed >= self.cfg.cooldown_sec:
                    old                   = self._current_zone
                    self._current_zone    = self._candidate_zone
                    self._last_trigger_t  = now
                    self._candidate_count = 0
                    return self._current_zone   # ← transition fired

            return None   # no transition

    @property
    def current_zone(self) -> str:
        with self._lock:
            return self._current_zone

    @property
    def cooldown_remaining(self) -> float:
        with self._lock:
            elapsed = time.time() - self._last_trigger_t
            return max(0.0, self.cfg.cooldown_sec - elapsed)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION LOG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TurnRecord:
    turn         : int
    timestamp    : float
    zone         : str
    tts_text     : str
    audio_file   : str
    confidence   : float
    rms          : float


class SessionLog:
    """Accumulates all turns and saves to outputs/session_log.json on close."""

    def __init__(self):
        self._turns   : list[TurnRecord] = []
        self._start_t : float = time.time()
        self._lock    = threading.Lock()

    def record(self, turn: TurnRecord):
        with self._lock:
            self._turns.append(turn)
            log.info(f"Turn {turn.turn:3d} | {turn.zone:<10} | "
                     f"conf={turn.confidence:.3f} | {turn.tts_text[:50]}")

    def save(self, path: Optional[Path] = None):
        path = path or (OUTPUTS_DIR / "session_log.json")
        with self._lock:
            data = {
                "session_start"  : self._start_t,
                "session_end"    : time.time(),
                "duration_sec"   : round(time.time() - self._start_t, 2),
                "total_turns"    : len(self._turns),
                "turns"          : [asdict(t) for t in self._turns],
            }
        with open(str(path), "w") as f:
            json.dump(data, f, indent=2)
        log.info(f"Session log saved → {path}")

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._turns)


# ══════════════════════════════════════════════════════════════════════════════
# TTS RESPONSE BANK
# ══════════════════════════════════════════════════════════════════════════════

# Zone → list of response texts (rotate to avoid repetition)
RESPONSE_BANK: dict[str, list[str]] = {
    "ENGAGE": [
        "You seem a little quiet — want to explore something interesting?",
        "Let's try something different. What topic excites you most?",
        "I notice low energy. Shall we pick up the pace?",
        "Tell me something you're genuinely curious about.",
        "Challenge accepted — let's dig into something harder.",
    ],
    "NEUTRAL": [
        "Great, we're in a good flow. Keep going.",
        "You're doing well. What's next on your mind?",
        "Steady pace — I'm following you.",
        "Good balance. Let's continue.",
    ],
    "CALM_DOWN": [
        "Take a breath — there's no rush here.",
        "Let's slow down and work through this step by step.",
        "You're doing fine. Let's approach this more calmly.",
        "No pressure at all. Let's simplify.",
        "Deep breath. We'll figure this out together.",
    ],
}

_response_index: dict[str, int] = {z: 0 for z in RESPONSE_BANK}


def get_response_text(zone: str) -> str:
    """Round-robin through response bank to avoid repetition."""
    bank = RESPONSE_BANK.get(zone, RESPONSE_BANK["NEUTRAL"])
    idx  = _response_index[zone]
    text = bank[idx % len(bank)]
    _response_index[zone] = (idx + 1) % len(bank)
    return text


# ══════════════════════════════════════════════════════════════════════════════
# ZONE CONTROLLER — main class
# ══════════════════════════════════════════════════════════════════════════════

class ZoneController:
    """
    Wires InferenceEngine → ZoneStateMachine → TTS + WebSocket + SessionLog.

    Usage from main_api.py:
    ───────────────────────
        from controller import ZoneController, ControllerConfig

        cfg = ControllerConfig(enable_tts=True, enable_ws=True)
        ctrl = ZoneController(cfg=cfg, device=0)

        # Register WS broadcast callback (set by main_api.py)
        ctrl.on_zone_change = lambda zone, pred: ws_manager.broadcast(...)

        ctrl.start()
        # ... runs until ctrl.stop()

    Callbacks:
        on_zone_change(zone: str, pred: ZonePrediction)
            Called when a stable zone transition fires.
            Use this to push updates to the dashboard WebSocket.

        on_tts_complete(turn: TurnRecord)
            Called after TTS audio is generated and saved.
    """

    def __init__(
        self,
        cfg              : Optional[ControllerConfig] = None,
        device           : Optional[int]              = None,
        on_zone_change   : Optional[Callable]         = None,
        on_tts_complete  : Optional[Callable]         = None,
    ):
        self.cfg             = cfg or ControllerConfig()
        self.device          = device
        self.on_zone_change  = on_zone_change
        self.on_tts_complete = on_tts_complete

        self._state_machine  = ZoneStateMachine(self.cfg)
        self._session_log    = SessionLog()
        self._engine         = InferenceEngine(
            device        = device,
            on_prediction = self._handle_prediction,
        )

        # Lazy TTS import — avoids crash if tts_module not yet written
        self._tts = None
        if self.cfg.enable_tts:
            try:
                from tts_module import TTSModule
                self._tts = TTSModule()
                log.info("TTS module loaded.")
            except ImportError:
                log.warning("tts_module.py not found — TTS disabled.")
                self.cfg.enable_tts = False

        self._tts_lock = threading.Lock()
        self.on_raw_prediction: Optional[Callable] = None
        self._running  = False

    # ── Core prediction handler (called from InferenceEngine thread) ──────
    def _handle_prediction(self, pred: ZonePrediction):
        """Called every ~0.5s. Must not block."""
        # Broadcast raw frame to WS timeline (via on_raw_prediction set by main_api)
        if self.on_raw_prediction is not None:
            try:
                self.on_raw_prediction(pred)
            except Exception:
                pass

        new_zone = self._state_machine.update(pred)
        if new_zone is None:
            return

        log.info(f"Zone transition → {new_zone}  "
                f"(conf={pred.confidence:.3f}  cooldown_remaining=0s)")

        if self.on_zone_change is not None:
            try:
                self.on_zone_change(new_zone, pred)
            except Exception as e:
                log.warning(f"on_zone_change error: {e}")

        thr = threading.Thread(
            target = self._trigger_tts,
            args   = (new_zone, pred),
            daemon = True,
            name   = f"TTS-{new_zone}",
        )
        thr.start()

    # ── TTS trigger (background thread) ──────────────────────────────────
    def _trigger_tts(self, zone: str, pred: ZonePrediction):
        with self._tts_lock:   # only one TTS at a time
            turn_n  = self._session_log.turn_count + 1
            text    = get_response_text(zone)
            ts      = time.strftime("%Y%m%d_%H%M%S")
            outfile = str(OUTPUTS_DIR / f"response_audio_turn_{turn_n:03d}.wav")

            log.info(f"[TTS] Turn {turn_n} | {zone} | \"{text}\"")

            if self.cfg.enable_tts and self._tts is not None:
                try:
                    self._tts.speak(text=text, output_path=outfile, zone=zone)
                except Exception as e:
                    log.error(f"TTS error: {e}")
                    outfile = ""
            else:
                # Dry-run — print only
                print(f"\n  🔊 [{zone}] {text}\n")
                outfile = ""

            record = TurnRecord(
                turn       = turn_n,
                timestamp  = time.time(),
                zone       = zone,
                tts_text   = text,
                audio_file = outfile,
                confidence = pred.confidence,
                rms        = pred.window_rms,
            )
            self._session_log.record(record)

            if self.on_tts_complete is not None:
                try:
                    self.on_tts_complete(record)
                except Exception as e:
                    log.warning(f"on_tts_complete error: {e}")

    # ── Public API ────────────────────────────────────────────────────────
    def start(self):
        if self._running:
            return
        self._running = True
        self._engine.start()
        log.info(f"ZoneController started  "
                 f"[hysteresis={self.cfg.hysteresis_frames}  "
                 f"cooldown={self.cfg.cooldown_sec}s  "
                 f"tts={self.cfg.enable_tts}]")

    def stop(self):
        if not self._running:
            return
        self._running = False
        self._engine.stop()
        if self.cfg.log_session:
            self._session_log.save()
        log.info("ZoneController stopped.")
    @property
    def is_running(self) -> bool:
        return self._running
    @property
    def current_zone(self) -> str:
        return self._state_machine.current_zone

    @property
    def session_turns(self) -> int:
        return self._session_log.turn_count

    @property
    def inference_stats(self) -> dict:
        return self._engine.stats

    @property
    def cooldown_remaining(self) -> float:
        return self._state_machine.cooldown_remaining

    def __enter__(self):
        self.start(); return self

    def __exit__(self, *_):
        self.stop()


# ══════════════════════════════════════════════════════════════════════════════
# FILE-BASED CONTROLLER — for testing without microphone
# ══════════════════════════════════════════════════════════════════════════════

def run_on_files(wav_paths: list[str],
                 cfg: Optional[ControllerConfig] = None) -> list[TurnRecord]:
    """
    Runs the full controller pipeline on a list of WAV files.
    Useful for integration tests and CI.

    Returns list of TurnRecord for each file that triggered a zone change.
    """
    from realtime_inference import InferencePipeline, FeatureExtractor

    cfg      = cfg or ControllerConfig(enable_tts=False, enable_ws=False)
    sm       = ZoneStateMachine(cfg)
    pipeline = InferencePipeline()
    extractor= FeatureExtractor()
    turns    = []
    idx      = 0

    for wav in wav_paths:
        pred = infer_file(wav, pipeline=pipeline, extractor=extractor)
        if pred is None:
            log.warning(f"infer_file failed: {wav}")
            continue
        new_zone = sm.update(pred)
        status   = f"→ {new_zone}" if new_zone else "  (no transition)"
        log.info(f"{Path(wav).name:<40} {pred.zone:<10} "
                 f"conf={pred.confidence:.3f}  {status}")
        if new_zone:
            idx += 1
            turns.append(TurnRecord(
                turn      = idx,
                timestamp = time.time(),
                zone      = new_zone,
                tts_text  = get_response_text(new_zone),
                audio_file= "",
                confidence= pred.confidence,
                rms       = pred.window_rms,
            ))

    return turns


# ══════════════════════════════════════════════════════════════════════════════
# CLI — standalone test
# ══════════════════════════════════════════════════════════════════════════════

def _run_cli(duration: float, device: Optional[int]):
    import argparse
    print(f"\n{'═'*60}")
    print(f"  ZONE CONTROLLER — Standalone Test (no TTS)")
    print(f"{'═'*60}")
    print(f"  Duration : {duration}s")
    print(f"  Device   : {device if device is not None else 'default (0)'}")
    print(f"  Config   : hysteresis=3 frames  cooldown=4s")
    print(f"\n  Speak naturally — zone changes appear with 🔊")
    print(f"{'─'*60}\n")

    cfg = ControllerConfig(
        enable_tts = False,   # dry-run for standalone test
        enable_ws  = False,
        log_session= True,
    )

    zone_changes = []

    def on_change(zone: str, pred: ZonePrediction):
        zone_changes.append((zone, pred))
        icons = {"ENGAGE": "⚡", "NEUTRAL": "➡", "CALM_DOWN": "🌿"}
        print(f"\n  {icons.get(zone,'?')} ZONE → {zone}  "
              f"(conf={pred.confidence:.3f}  rms={pred.window_rms:.4f})\n")

    with ZoneController(cfg=cfg, device=device,
                        on_zone_change=on_change) as ctrl:

        start = time.time()
        while time.time() - start < duration:
            remaining = duration - (time.time() - start)
            zone      = ctrl.current_zone
            cd        = ctrl.cooldown_remaining
            stats     = ctrl.inference_stats
            print(f"\r  [{zone:<10}]  "
                  f"turns={ctrl.session_turns}  "
                  f"cd={cd:4.1f}s  "
                  f"preds={stats['total_predictions']:3d}  "
                  f"t-{remaining:.0f}s   ",
                  end="", flush=True)
            time.sleep(0.25)

    print(f"\n\n{'─'*60}")
    print(f"  Session complete")
    print(f"  Total zone changes : {len(zone_changes)}")
    print(f"  Total turns logged : {ctrl.session_turns}")
    print(f"  Log saved          : outputs/session_log.json")
    print(f"\n  ✅ Ready for Section 9: tts_module.py")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--device",   type=int,   default=0)
    args = parser.parse_args()
    _run_cli(duration=args.duration, device=args.device)