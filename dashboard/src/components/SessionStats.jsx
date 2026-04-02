import { useEffect, useState, useRef } from "react";

export default function SessionStats({ turnCount, timeline, connected, micActive }) {
  const [elapsed,    setElapsed]    = useState(0);
  const [zoneCounts, setZoneCounts] = useState({ ENGAGE: 0, NEUTRAL: 0, CALM_DOWN: 0 });
  const intervalRef = useRef(null);

  // ── Timer: starts/stops with mic ─────────────────────────────────────────
  useEffect(() => {
    if (micActive && connected) {
      intervalRef.current = setInterval(() =>
        setElapsed(prev => prev + 1), 1000
      );
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [micActive, connected]);

  // Reset elapsed when mic turned back on
  const prevMicRef = useRef(micActive);
  useEffect(() => {
    if (!prevMicRef.current && micActive) {
      // mic just turned ON — keep accumulated time (don't reset)
    }
    prevMicRef.current = micActive;
  }, [micActive]);

  // ── Zone distribution from timeline ──────────────────────────────────────
  useEffect(() => {
    if (!timeline.length) return;
    const counts = { ENGAGE: 0, NEUTRAL: 0, CALM_DOWN: 0 };
    timeline.forEach(p => {
      const dominant =
        p.engage > p.neutral && p.engage > p.calm   ? "ENGAGE"
        : p.calm > p.neutral && p.calm  > p.engage  ? "CALM_DOWN"
        : "NEUTRAL";
      counts[dominant]++;
    });
    setZoneCounts(counts);
  }, [timeline]);

  const total = Math.max(timeline.length, 1);
  const mm    = String(Math.floor(elapsed / 60)).padStart(2, "0");
  const ss    = String(elapsed % 60).padStart(2, "0");
  const speechFrames = timeline.filter(p => p.is_speech).length;
  const speechPct    = Math.round((speechFrames / total) * 100);

  const stats = [
    { label: "Session Time", value: `${mm}:${ss}`,   color: micActive ? "#58a6ff" : "#8b949e" },
    { label: "TTS Turns",    value: turnCount,         color: "#bc8cff" },
    { label: "Total Frames", value: timeline.length,   color: "#8b949e" },
    { label: "Speech %",     value: `${speechPct}%`,  color: speechPct > 10 ? "#3fb950" : "#f85149" },
  ];

  const zoneBar = [
    { zone: "ENGAGE",    color: "#f85149", count: zoneCounts.ENGAGE },
    { zone: "NEUTRAL",   color: "#e3b341", count: zoneCounts.NEUTRAL },
    { zone: "CALM DOWN", color: "#3fb950", count: zoneCounts.CALM_DOWN },
  ];

  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-3">
        <span className="card-title mb-0">Session Stats</span>

        {/* Mic state indicator */}
        <span className="ml-auto text-xs px-2 py-0.5 rounded-full font-semibold"
              style={{
                color           : micActive ? "#3fb950" : "#f85149",
                backgroundColor : micActive ? "#3fb95015" : "#f8514915",
                border          : `1px solid ${micActive ? "#3fb95040" : "#f8514940"}`,
              }}>
          {micActive ? "🎙 Recording" : "⏸ Paused"}
        </span>

        {/* WS dot */}
        <span className={`dot-live ${connected ? "" : "bg-red"}`} />
      </div>

      <div className="grid grid-cols-2 gap-2 mb-3">
        {stats.map(({ label, value, color }) => (
          <div key={label} className="bg-bg rounded-lg p-2 text-center">
            <div className="text-sub text-xs">{label}</div>
            <div className="text-lg font-semibold" style={{ color }}>{value}</div>
          </div>
        ))}
      </div>

      {/* Zone distribution bar */}
      <div>
        <div className="text-sub text-xs mb-1">Zone Distribution</div>
        <div className="flex rounded overflow-hidden h-3 gap-0.5">
          {zoneBar.map(({ zone, color, count }) => {
            const pct = (count / total) * 100;
            return pct > 0 ? (
              <div key={zone} title={`${zone}: ${pct.toFixed(0)}%`}
                   className="transition-all duration-500"
                   style={{ width: `${pct}%`, backgroundColor: color }} />
            ) : null;
          })}
        </div>
        <div className="flex justify-between text-xs text-sub mt-1">
          {zoneBar.map(({ zone, color, count }) => (
            <span key={zone} style={{ color }}>
              {zone.charAt(0)} {Math.round((count / total) * 100)}%
            </span>
          ))}
        </div>
      </div>

      {/* Low speech warning */}
      {timeline.length > 20 && speechPct < 5 && micActive && (
        <div className="mt-2 p-2 rounded-lg bg-red/10 border border-red/30 text-xs text-red">
          ⚠ No speech detected. Check mic device index in backend.
        </div>
      )}
    </div>
  );
}