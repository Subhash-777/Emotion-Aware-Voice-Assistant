import { useWebSocket }    from "./hooks/useWebSocket";
import EmotionCard         from "./components/EmotionCard";
import ArousalGauge        from "./components/ArousalGauge";
import ArousalTimeline     from "./components/ArousalTimeline";
import TranscriptPanel     from "./components/TranscriptPanel";
import FeatureVisualizer   from "./components/FeatureVisualizer";
import SessionStats        from "./components/SessionStats";
import ModelInfo           from "./components/ModelInfo";

export default function App() {
  const {
        connected, zone, zoneId, confidence, probs,
        rms, isSpeech, latency, timeline, transcripts,
        turnCount, micActive, langEvent, toggleMic,
  } = useWebSocket();

  return (
    <div className="min-h-screen bg-bg p-4">

      {/* ── Header ─────────────────────────────────────────────────────── */}
      <header className="flex items-center justify-between mb-5 pb-3 border-b border-border">
        <div className="flex items-center gap-3">
          <span className="text-lg font-semibold text-text tracking-tight">
            🎙 Emotion Assistant
          </span>
          <span className="badge bg-border text-sub">v1.0</span>
          {langEvent?.is_non_english && (
            <span className="badge bg-yellow/20 text-yellow animate-pulse-slow">
              ⚠ Non-English: {langEvent.language}
            </span>
          )}
        </div>

        <div className="flex items-center gap-4">
          {/* Mic toggle button */}
          <button
            onClick={toggleMic}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs
                      font-semibold transition-all duration-200"
            style={{
              borderColor     : micActive ? "#3fb950" : "#f85149",
              color           : micActive ? "#3fb950" : "#f85149",
              backgroundColor : micActive ? "#3fb95015" : "#f8514915",
            }}
            title={micActive ? "Click to pause microphone" : "Click to resume microphone"}
          >
            <span>{micActive ? "🎙" : "🔇"}</span>
            <span>{micActive ? "Mic ON" : "Mic OFF"}</span>
          </button>

          {/* WS status */}
          <div className="flex items-center gap-2">
            <span className={`dot-live ${connected ? "" : "bg-red"}`} />
            <span className="text-xs" style={{ color: connected ? "#3fb950" : "#f85149" }}>
              {connected ? "Connected" : "Reconnecting..."}
            </span>
          </div>
        </div>
      </header>

      {/* ── Main grid ──────────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-start">

        {/* Column 1 — Transcript (full height) */}
        <div className="flex flex-col gap-4 lg:row-span-full" style={{ minHeight: "calc(100vh - 140px)" }}>
          <TranscriptPanel transcripts={transcripts} />
        </div>

        {/* Column 2 — Timeline + Feature Visualizer + Stats */}
        <div className="flex flex-col gap-4">
          <ArousalTimeline timeline={timeline} />
          <FeatureVisualizer
            probs={probs} confidence={confidence}
            rms={rms} isSpeech={isSpeech} latency={latency}
          />
          <SessionStats
            turnCount={turnCount} timeline={timeline} connected={connected} micActive={micActive}
          />
        </div>

        {/* Column 3 — Zone + Gauge + Model */}
        <div className="flex flex-col gap-4">
          <EmotionCard
            zone={zone} confidence={confidence}
            isSpeech={isSpeech} latency={latency}
          />
          <ArousalGauge probs={probs} rms={rms} />
          <ModelInfo />
        </div>
      </div>

      {/* ── Footer ─────────────────────────────────────────────────────── */}
      <footer className="mt-6 pt-3 border-t border-border text-center text-xs text-sub">
        Emotion Assistant · Amrita Vishwa Vidyapeetham ·{" "}
        <a href="http://localhost:8000/docs" target="_blank"
           className="text-blue hover:underline">API Docs</a>
      </footer>
    </div>
  );
}