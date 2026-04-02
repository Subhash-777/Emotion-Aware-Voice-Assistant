"""
backend/session_logger.py
=========================
Persistent session logger.

Writes every zone change and TTS event to:
    outputs/session_log.json  — full structured log (overwritten each session)
    outputs/session_log.csv   — flat CSV for analysis

Used by main_api.py:
    from backend.session_logger import SessionLogger
    logger = SessionLogger()
    logger.log_zone_change(zone, pred)
    logger.log_tts_event(turn, zone, text, audio_file, confidence)
    logger.save()
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger("session_logger")

ROOT        = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


@dataclass
class SessionEvent:
    event_type  : str          # "zone_change" | "tts" | "start" | "stop"
    timestamp   : float
    zone        : str
    confidence  : float  = 0.0
    rms         : float  = 0.0
    latency_ms  : float  = 0.0
    turn        : int    = 0
    tts_text    : str    = ""
    audio_file  : str    = ""
    is_speech   : bool   = True


class SessionLogger:
    """
    Thread-safe session event logger.

    Accumulates events in memory, writes to disk on save()
    or whenever flush_interval events have accumulated.
    """

    def __init__(self, flush_interval: int = 10):
        self._events        : list[SessionEvent] = []
        self._start_time    : float = time.time()
        self._flush_interval: int   = flush_interval
        self._session_id    : str   = time.strftime("%Y%m%d_%H%M%S")
        self._json_path     = OUTPUTS_DIR / "session_log.json"
        self._csv_path      = OUTPUTS_DIR / "session_log.csv"

        # Write session start marker
        self._append(SessionEvent(
            event_type = "start",
            timestamp  = self._start_time,
            zone       = "NEUTRAL",
        ))
        log.info(f"SessionLogger started  [id={self._session_id}]")

    def log_zone_change(self, zone: str, pred) -> None:
        self._append(SessionEvent(
            event_type = "zone_change",
            timestamp  = time.time(),
            zone       = zone,
            confidence = pred.confidence,
            rms        = pred.window_rms,
            latency_ms = pred.latency_ms,
            is_speech  = pred.is_speech,
        ))

    def log_tts_event(self, turn: int, zone: str, text: str,
                      audio_file: str, confidence: float) -> None:
        self._append(SessionEvent(
            event_type = "tts",
            timestamp  = time.time(),
            zone       = zone,
            confidence = confidence,
            turn       = turn,
            tts_text   = text,
            audio_file = audio_file,
        ))

    def log_prediction(self, pred) -> None:
        """Optional: log every raw prediction for post-session analysis."""
        self._append(SessionEvent(
            event_type = "prediction",
            timestamp  = time.time(),
            zone       = pred.zone,
            confidence = pred.confidence,
            rms        = pred.window_rms,
            latency_ms = pred.latency_ms,
            is_speech  = pred.is_speech,
        ))

    def _append(self, event: SessionEvent) -> None:
        self._events.append(event)
        if len(self._events) % self._flush_interval == 0:
            self.save(quiet=True)

    def save(self, quiet: bool = False) -> None:
        try:
            self._write_json()
            self._write_csv()
            if not quiet:
                log.info(f"Session log saved → {self._json_path.name}  "
                         f"({len(self._events)} events)")
        except Exception as e:
            log.error(f"Session save error: {e}")

    def _write_json(self) -> None:
        data = {
            "session_id"   : self._session_id,
            "start_time"   : self._start_time,
            "end_time"     : time.time(),
            "duration_sec" : round(time.time() - self._start_time, 2),
            "total_events" : len(self._events),
            "zone_changes" : sum(1 for e in self._events
                                 if e.event_type == "zone_change"),
            "tts_turns"    : sum(1 for e in self._events
                                 if e.event_type == "tts"),
            "events"       : [asdict(e) for e in self._events],
        }
        with open(str(self._json_path), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _write_csv(self) -> None:
        fields = list(SessionEvent.__dataclass_fields__.keys())
        with open(str(self._csv_path), "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for e in self._events:
                writer.writerow(asdict(e))

    def stop(self) -> None:
        self._append(SessionEvent(
            event_type = "stop",
            timestamp  = time.time(),
            zone       = "NEUTRAL",
        ))
        self.save()
        log.info("SessionLogger stopped.")

    @property
    def event_count(self) -> int:
        return len(self._events)

    @property
    def zone_change_count(self) -> int:
        return sum(1 for e in self._events if e.event_type == "zone_change")