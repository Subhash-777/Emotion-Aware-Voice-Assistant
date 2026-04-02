"""
backend/main_api.py
===================
Section 10 — FastAPI backend (fixed + mic toggle + language detection)

Run:
    uvicorn backend.main_api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller         import ZoneController, ControllerConfig
from realtime_inference import ZonePrediction, LanguageResult
from backend.ws_manager    import WebSocketManager
from backend.session_logger import SessionLogger

log = logging.getLogger("main_api")
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt= "%H:%M:%S",
)

ROOT        = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

ws_manager     : Optional[WebSocketManager]  = None
session_logger : Optional[SessionLogger]     = None
controller     : Optional[ZoneController]    = None
_event_loop    : Optional[asyncio.AbstractEventLoop] = None


# ══════════════════════════════════════════════════════════════════
# CALLBACKS  (called from worker threads → schedule on event loop)
# ══════════════════════════════════════════════════════════════════

def _schedule(coro):
    """Thread-safe: schedule an async coroutine on the main event loop."""
    if _event_loop and _event_loop.is_running():
        asyncio.run_coroutine_threadsafe(coro, _event_loop)


def on_raw_prediction(pred: ZonePrediction) -> None:
    """Every ~0.5s frame → WS timeline."""
    _schedule(ws_manager.broadcast_prediction(pred))


def on_zone_change(zone: str, pred: ZonePrediction) -> None:
    """Stable zone transition → log + WS."""
    if session_logger:
        session_logger.log_zone_change(zone, pred)
    _schedule(ws_manager.broadcast_zone(zone, pred))
    log.info(f"Zone → {zone}  conf={pred.confidence:.3f}")


def on_tts_complete(turn_record) -> None:
    """TTS done → log + WS."""
    if session_logger:
        session_logger.log_tts_event(
            turn       = turn_record.turn,
            zone       = turn_record.zone,
            text       = turn_record.tts_text,
            audio_file = turn_record.audio_file,
            confidence = turn_record.confidence,
        )
    audio_name = Path(turn_record.audio_file).name \
                 if turn_record.audio_file else ""
    _schedule(ws_manager.broadcast_tts_event(
        turn       = turn_record.turn,
        zone       = turn_record.zone,
        text       = turn_record.tts_text,
        audio_file = audio_name,
        confidence = turn_record.confidence,
    ))


def on_language_result(result: LanguageResult) -> None:
    """Language detection result from whisper → WS."""
    _schedule(ws_manager.broadcast({
        "type"          : "language_event",
        "language"      : result.language,
        "transcript"    : result.transcript,
        "is_non_english": result.is_non_english,
        "timestamp"     : time.time(),
    }))


# ══════════════════════════════════════════════════════════════════
# LIFESPAN
# ══════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ws_manager, session_logger, controller, _event_loop

    log.info("Starting Emotion Assistant backend...")

    _event_loop    = asyncio.get_running_loop()          # ← FIXED (was get_event_loop)
    ws_manager     = WebSocketManager()
    session_logger = SessionLogger()

    device = int(os.environ.get("AUDIO_DEVICE", "0"))

    cfg = ControllerConfig(
        hysteresis_frames = 3,
        cooldown_sec      = 4.0,
        smooth_window     = 5,
        min_confidence    = 0.45,
        enable_tts        = True,
        enable_ws         = True,
        log_session       = True,
    )

    controller = ZoneController(
        cfg             = cfg,
        device          = device,
        on_zone_change  = on_zone_change,
        on_tts_complete = on_tts_complete,
    )

    # ── Wire callbacks CORRECTLY ────────────────────────────────
    # on_raw_prediction goes through controller's _handle_prediction chain
    # NOT directly to engine (that would bypass the state machine)
    controller.on_raw_prediction = on_raw_prediction     # ← FIXED

    # Wire language detection
    controller._engine.on_language_result = on_language_result

    controller.start()
    log.info(f"ZoneController started on device {device}")
    log.info("Backend ready — http://localhost:8000")

    yield

    log.info("Shutting down...")
    controller.stop()
    session_logger.stop()
    log.info("Clean shutdown complete.")


# ══════════════════════════════════════════════════════════════════
# APP
# ══════════════════════════════════════════════════════════════════

app = FastAPI(
    title    = "Emotion Assistant API",
    version  = "1.0.0",
    lifespan = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

app.mount("/audio", StaticFiles(directory=str(OUTPUTS_DIR)), name="audio")


class ConfigUpdate(BaseModel):
    hysteresis_frames : Optional[int]   = None
    cooldown_sec      : Optional[float] = None
    min_confidence    : Optional[float] = None
    enable_tts        : Optional[bool]  = None


# ══════════════════════════════════════════════════════════════════
# REST ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return {"service": "Emotion Assistant API", "version": "1.0.0",
            "status": "running", "docs": "/docs", "ws": "ws://localhost:8000/ws"}


@app.get("/status")
async def status():
    if controller is None:
        raise HTTPException(503, "Controller not initialised")
    pred = controller._engine.latest()
    return {
        "running"           : controller.is_running,          # ← FIXED property
        "mic_active"        : controller._engine.mic_active,
        "current_zone"      : controller.current_zone,
        "smoothed_zone"     : controller._engine.smoothed_zone(),  # ← FIXED
        "cooldown_remaining": round(controller.cooldown_remaining, 2),
        "session_turns"     : controller.session_turns,
        "inference_stats"   : controller.inference_stats,
        "ws_stats"          : ws_manager.stats if ws_manager else {},
        "latest_prediction" : _pred_to_dict(pred),
        "lang_monitor"      : controller._engine._lang_monitor.available,
        "timestamp"         : time.time(),
    }


@app.get("/zone")
async def get_zone():
    if controller is None:
        raise HTTPException(503, "Controller not initialised")
    pred = controller._engine.latest()
    return {
        "zone"          : controller.current_zone,
        "smoothed_zone" : controller._engine.smoothed_zone(),
        "confidence"    : pred.confidence    if pred else 0.0,
        "rms"           : pred.window_rms    if pred else 0.0,
        "is_speech"     : pred.is_speech     if pred else False,
        "probabilities" : pred.probabilities if pred else {},
        "mic_active"    : controller._engine.mic_active,
        "timestamp"     : time.time(),
    }


@app.get("/session")
async def get_session():
    if session_logger is None:
        raise HTTPException(503, "Logger not initialised")
    return {
        "event_count"      : session_logger.event_count,
        "zone_change_count": session_logger.zone_change_count,
        "session_turns"    : controller.session_turns if controller else 0,
    }


@app.get("/model-info")
async def model_info():
    info_path = ROOT / "models" / "model_info.json"
    if info_path.exists():
        import json as _json
        return _json.load(open(str(info_path)))
    return {
        "task": "3-class zone classification",
        "best_model": "SVC_RBF",
        "all_results": {
            "SVC_RBF": {"test_acc": 0.6693, "test_bacc": 0.615}
        },
        "baseline_acc": 0.5152,
    }


@app.post("/config")
async def update_config(update: ConfigUpdate):
    if controller is None:
        raise HTTPException(503, "Controller not initialised")
    changed = {}
    if update.hysteresis_frames is not None:
        controller._state_machine.cfg.hysteresis_frames = update.hysteresis_frames
        changed["hysteresis_frames"] = update.hysteresis_frames
    if update.cooldown_sec is not None:
        controller._state_machine.cfg.cooldown_sec = update.cooldown_sec
        changed["cooldown_sec"] = update.cooldown_sec
    if update.min_confidence is not None:
        controller._state_machine.cfg.min_confidence = update.min_confidence
        changed["min_confidence"] = update.min_confidence
    if update.enable_tts is not None:
        controller.cfg.enable_tts = update.enable_tts
        changed["enable_tts"] = update.enable_tts
    log.info(f"Config updated: {changed}")
    return {"status": "ok", "changed": changed}


# ── Mic toggle ────────────────────────────────────────────────────

@app.post("/mic/pause")
async def mic_pause():
    if controller is None:
        raise HTTPException(503, "Controller not initialised")
    controller._engine.pause_mic()
    await ws_manager.broadcast({"type": "mic_state", "active": False,
                                 "timestamp": time.time()})
    return {"status": "ok", "mic_active": False}


@app.post("/mic/resume")
async def mic_resume():
    if controller is None:
        raise HTTPException(503, "Controller not initialised")
    controller._engine.resume_mic()
    await ws_manager.broadcast({"type": "mic_state", "active": True,
                                 "timestamp": time.time()})
    return {"status": "ok", "mic_active": True}


@app.get("/audio/{filename}")
async def get_audio(filename: str):
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise HTTPException(404, f"Audio file not found: {filename}")
    return FileResponse(str(path), media_type="audio/wav",
                        headers={"Cache-Control": "no-cache"})


@app.get("/outputs")
async def list_outputs():
    files = [{"name": f.name,
              "size_kb": round(f.stat().st_size / 1024, 1),
              "modified": f.stat().st_mtime,
              "type": "audio" if f.suffix == ".wav"
                       else "image" if f.suffix == ".png" else "data"}
             for f in sorted(OUTPUTS_DIR.glob("*"))]
    return {"files": files, "count": len(files)}


# ══════════════════════════════════════════════════════════════════
# WEBSOCKET
# ══════════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    log.info(f"WS connected. Total clients: {ws_manager.client_count}")

    if controller:
        pred = controller._engine.latest()
        await ws_manager.broadcast_zone(
            controller.current_zone,
            pred if pred else _dummy_pred(controller.current_zone),
        )
        # Send initial mic state
        await ws_manager.broadcast({
            "type": "mic_state",
            "active": controller._engine.mic_active,
            "timestamp": time.time(),
        })

    ping_task = asyncio.create_task(_ping_loop(websocket))
    try:
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                await _handle_client_message(websocket, data)
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        log.info("WS client disconnected.")
    except Exception as e:
        log.warning(f"WS error: {e}")
    finally:
        ping_task.cancel()
        await ws_manager.disconnect(websocket)


async def _ping_loop(ws: WebSocket):
    while True:
        await asyncio.sleep(15)
        try:
            await ws.send_text(f'{{"type":"ping","timestamp":{time.time()}}}')
        except Exception:
            break


async def _handle_client_message(ws: WebSocket, raw: str):
    try:
        msg = json.loads(raw)
        cmd = msg.get("cmd")
        if cmd == "get_status":
            data = await status()
            await ws.send_text(json.dumps({"type": "status_response", **data}))
        elif cmd == "get_zone":
            data = await get_zone()
            await ws.send_text(json.dumps({"type": "zone_response", **data}))
        elif cmd == "mic_pause":
            await mic_pause()
        elif cmd == "mic_resume":
            await mic_resume()
        elif cmd == "update_config":
            cfg = ConfigUpdate(**msg.get("config", {}))
            await update_config(cfg)
    except Exception as e:
        log.warning(f"Client message error: {e}")


# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

def _pred_to_dict(pred) -> Optional[dict]:
    if pred is None:
        return None
    return {
        "zone"         : pred.zone,
        "zone_id"      : pred.zone_id,
        "confidence"   : pred.confidence,
        "probabilities": pred.probabilities,
        "rms"          : pred.window_rms,
        "is_speech"    : pred.is_speech,
        "latency_ms"   : pred.latency_ms,
    }


def _dummy_pred(zone: str) -> ZonePrediction:
    return ZonePrediction(
        zone          = zone,
        zone_id       = {"ENGAGE": 0, "NEUTRAL": 1, "CALM_DOWN": 2}.get(zone, 1),
        confidence    = 0.0,
        probabilities = {"ENGAGE": 0.0, "NEUTRAL": 1.0, "CALM_DOWN": 0.0},
        window_rms    = 0.0,
        is_speech     = False,
        latency_ms    = 0.0,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main_api:app", host="0.0.0.0", port=8000,
                reload=False, log_level="info")