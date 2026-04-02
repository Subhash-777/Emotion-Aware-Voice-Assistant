"""
backend/ws_manager.py
=====================
WebSocket connection manager.

Maintains all active dashboard connections and broadcasts
zone/prediction updates to all clients simultaneously.

Used by main_api.py:
    from backend.ws_manager import WebSocketManager
    ws_manager = WebSocketManager()
    await ws_manager.connect(websocket)
    await ws_manager.broadcast_zone(zone, pred)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import WebSocket

log = logging.getLogger("ws_manager")


class WebSocketManager:
    """
    Manages all live dashboard WebSocket connections.

    Message schema (JSON sent to every connected client):
    ─────────────────────────────────────────────────────
    {
        "type"       : "zone_update" | "prediction" | "tts_event" | "ping",
        "timestamp"  : float,
        "zone"       : "ENGAGE" | "NEUTRAL" | "CALM_DOWN",
        "zone_id"    : 0 | 1 | 2,
        "confidence" : float,
        "probabilities": {"ENGAGE": f, "NEUTRAL": f, "CALM_DOWN": f},
        "rms"        : float,
        "is_speech"  : bool,
        "latency_ms" : float,
        "turn"       : int,          # only in tts_event
        "tts_text"   : str,          # only in tts_event
        "audio_file" : str,          # only in tts_event
    }
    """

    def __init__(self):
        self._connections : list[WebSocket] = []
        self._lock        = asyncio.Lock()
        self._msg_count   : int   = 0
        self._drop_count  : int   = 0

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock:
            self._connections.append(ws)
        log.info(f"WS client connected. Active: {len(self._connections)}")
        # Send current state immediately on connect
        await self._send_one(ws, {"type": "ping", "timestamp": time.time(),
                                   "message": "connected"})

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            if ws in self._connections:
                self._connections.remove(ws)
        log.info(f"WS client disconnected. Active: {len(self._connections)}")

    async def broadcast(self, payload: dict):
        """Broadcast any dict payload to all clients. Fire-and-forget."""
        if not self._connections:
            return
        payload["timestamp"] = payload.get("timestamp", time.time())
        dead = []
        async with self._lock:
            clients = list(self._connections)
        for ws in clients:
            ok = await self._send_one(ws, payload)
            if not ok:
                dead.append(ws)
        for ws in dead:
            await self.disconnect(ws)
        self._msg_count += 1

    async def broadcast_prediction(self, pred) -> None:
        """
        Broadcast a raw ZonePrediction every hop (0.5s).
        Used for live arousal timeline + RMS meter on dashboard.
        """
        await self.broadcast({
            "type"         : "prediction",
            "zone"         : pred.zone,
            "zone_id"      : pred.zone_id,
            "confidence"   : pred.confidence,
            "probabilities": pred.probabilities,
            "rms"          : pred.window_rms,
            "is_speech"    : pred.is_speech,
            "latency_ms"   : pred.latency_ms,
        })

    async def broadcast_zone(self, zone: str, pred) -> None:
        """
        Broadcast a confirmed stable zone transition.
        Triggers the large zone card update on the dashboard.
        """
        await self.broadcast({
            "type"         : "zone_update",
            "zone"         : zone,
            "zone_id"      : pred.zone_id,
            "confidence"   : pred.confidence,
            "probabilities": pred.probabilities,
            "rms"          : pred.window_rms,
            "is_speech"    : pred.is_speech,
            "latency_ms"   : pred.latency_ms,
        })

    async def broadcast_tts_event(self, turn: int, zone: str,
                                   text: str, audio_file: str,
                                   confidence: float) -> None:
        """
        Broadcast TTS completion event.
        Dashboard shows transcript + plays audio via <audio> element.
        """
        await self.broadcast({
            "type"      : "tts_event",
            "turn"      : turn,
            "zone"      : zone,
            "tts_text"  : text,
            "audio_file": audio_file,
            "confidence": confidence,
        })

    async def _send_one(self, ws: WebSocket, payload: dict) -> bool:
        try:
            await ws.send_text(json.dumps(payload))
            return True
        except Exception:
            self._drop_count += 1
            return False

    @property
    def client_count(self) -> int:
        return len(self._connections)

    @property
    def stats(self) -> dict:
        return {
            "active_clients": len(self._connections),
            "messages_sent" : self._msg_count,
            "drops"         : self._drop_count,
        }