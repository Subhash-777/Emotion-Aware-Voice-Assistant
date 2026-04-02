#!/usr/bin/env python3
"""
mock_data_test.py
Generates mock arousal data and broadcasts it over WebSocket.
Used to test the dashboard without the full ML pipeline or mic.

Run:
  1. Start FastAPI: uvicorn backend.main_api:app --reload
  2. Run this: python mock_data_test.py
"""

import sys
import time
import json
import random
import asyncio
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import backend.main_api as api_module


async def send_mock_data():
    print("=" * 60)
    print("  🚀 Mock Data Streamer Started")
    print("  Sending updates to dashboard every 2 seconds...")
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    turn_id = 0
    arousal = 0.0

    # Ensure app components are "loaded" for the API
    from controller import ArousalController
    api_module._controller = ArousalController()

    while True:
        turn_id += 1
        # Random walk for arousal
        arousal += random.uniform(-0.3, 0.3)
        arousal = max(-1.0, min(1.0, arousal))

        # Mock STT
        transcripts = [
            "Hello, how can I help you today?",
            "I'm feeling a bit stressed about the deadline.",
            "That's great news! I'm so happy for you.",
            "I don't understand why this isn't working.",
            "Can we just take a break for a second?",
            "Everything is going according to plan.",
            "Wait, what is happening right now?",
        ]
        languages = [
            ("English", "en"), ("Tamil", "ta"), ("Hindi", "hi"), ("French", "fr")
        ]

        lang_name, lang_code = random.choice(languages)
        is_english = (lang_code == "en")

        # Controller result
        ctrl_result = api_module._controller.update(arousal)

        turn_data = {
            "timestamp": datetime.now().isoformat(),
            "turn_id": turn_id,
            "arousal_predicted": round(float(arousal), 4),
            "arousal_smoothed": ctrl_result["arousal_smoothed"],
            "arousal_target": ctrl_result["arousal_target"],
            "control_error": ctrl_result["control_error"],
            "strategy": ctrl_result["strategy"],
            "transcript": random.choice(transcripts) if is_english else "இது ஒரு தமிழ் உரை",
            "detected_language": lang_name,
            "language_code": lang_code,
            "is_english": is_english,
            "confidence": 0.95,
            "emotion_label": "neutral", # simpler for mock
            "mfcc_preview": [random.uniform(-20, 20) for _ in range(13)],
            "f0_mean": random.uniform(100, 300),
            "rms_energy": random.uniform(0.01, 0.1),
            "tts_rate": ctrl_result["tts_rate"],
            "tts_pitch": ctrl_result["tts_pitch"],
            "tts_volume": ctrl_result["tts_volume"],
            "response_text": ctrl_result["response_text"],
            "latency": {
                "feature_ms": 15.0,
                "prediction_ms": 2.0,
                "stt_ms": 120.0,
                "total_ms": 150.0,
            }
        }

        # Broadcast via WebSocket
        await api_module.ws_manager.broadcast(turn_data)
        print(f"  [SENT] Turn {turn_id:3d} | Arousal: {arousal:+.2f} | Strategy: {turn_data['strategy']}")

        await asyncio.sleep(2)


if __name__ == "__main__":
    try:
        asyncio.run(send_mock_data())
    except KeyboardInterrupt:
        print("\n[INFO] Mock streaming stopped.")
