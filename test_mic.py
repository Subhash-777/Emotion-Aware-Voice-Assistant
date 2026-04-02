"""
test_mic.py — quick mic check for device 0
Run: python test_mic.py
"""

import sounddevice as sd
import numpy as np
import wave, time

DEVICE    = 0
DURATION  = 5       # seconds
SR        = 44100   # native rate of device 0
CHANNELS  = 2
OUTFILE   = "test_recording.wav"

print(f"Recording {DURATION}s from device {DEVICE} ...")
print("Speak now >>>")

audio = sd.rec(
    frames     = int(DURATION * SR),
    samplerate = SR,
    channels   = CHANNELS,
    dtype      = "float32",
    device     = DEVICE,
)
sd.wait()   # blocks until done
print("Done recording.")

# ── RMS check ──────────────────────────────────────────────────────────
rms = float(np.sqrt(np.mean(audio ** 2)))
print(f"\nRMS level : {rms:.5f}")
if rms < 0.0005:
    print("⚠  Very low signal — mic may be muted or wrong device.")
elif rms < 0.005:
    print("△  Weak signal — speak louder or move closer.")
else:
    print("✅ Good signal level.")

# ── Save to WAV ────────────────────────────────────────────────────────
audio_int16 = (audio * 32767).astype(np.int16)
with wave.open(OUTFILE, "w") as wf:
    wf.setnchannels(CHANNELS)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(audio_int16.tobytes())

print(f"\nSaved → {OUTFILE}")
print("Play it back to confirm audio was captured:")
print(f"  start {OUTFILE}")   # Windows