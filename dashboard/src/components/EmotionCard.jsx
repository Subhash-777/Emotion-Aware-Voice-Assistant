import { useEffect, useState } from "react";

const ZONE_CONFIG = {
  ENGAGE    : { color: "#f85149", bg: "rgba(248,81,73,0.12)",  label: "⚡ ENGAGE",    desc: "High arousal detected" },
  NEUTRAL   : { color: "#e3b341", bg: "rgba(227,179,65,0.12)", label: "➡ NEUTRAL",   desc: "Balanced state" },
  CALM_DOWN : { color: "#3fb950", bg: "rgba(63,185,80,0.12)",  label: "🌿 CALM DOWN", desc: "Low arousal detected" },
};

export default function EmotionCard({ zone, confidence, isSpeech, latency }) {
  const [prev,    setPrev]    = useState(zone);
  const [flashing, setFlash]  = useState(false);

  useEffect(() => {
    if (zone !== prev) {
      setFlash(true);
      setTimeout(() => setFlash(false), 600);
      setPrev(zone);
    }
  }, [zone]);

  const cfg  = ZONE_CONFIG[zone] ?? ZONE_CONFIG.NEUTRAL;
  const conf = Math.round(confidence * 100);

  return (
    <div className="card flex flex-col gap-3 animate-fade-in"
         style={{ borderColor: flashing ? cfg.color : "#30363d",
                  transition: "border-color 0.3s ease",
                  boxShadow: flashing ? `0 0 20px ${cfg.color}40` : "none" }}>

      <span className="card-title">Current Zone</span>

      {/* Zone badge */}
      <div className="flex items-center gap-3">
        <div className="w-3 h-3 rounded-full animate-pulse-slow"
             style={{ backgroundColor: cfg.color, boxShadow: `0 0 8px ${cfg.color}` }} />
        <span className="text-2xl font-semibold tracking-wide"
              style={{ color: cfg.color }}>
          {cfg.label}
        </span>
      </div>

      <p className="text-sub text-xs">{cfg.desc}</p>

      {/* Confidence bar */}
      <div>
        <div className="flex justify-between text-xs mb-1">
          <span className="text-sub">Confidence</span>
          <span style={{ color: cfg.color }}>{conf}%</span>
        </div>
        <div className="w-full h-2 bg-border rounded-full overflow-hidden">
          <div className="h-full rounded-full transition-all duration-500"
               style={{ width: `${conf}%`, backgroundColor: cfg.color }} />
        </div>
      </div>

      {/* Footer stats */}
      <div className="flex gap-4 text-xs text-sub pt-1 border-t border-border">
        <span>🎙 {isSpeech ? "Speaking" : "Silence"}</span>
        <span>⚡ {latency.toFixed(0)}ms</span>
      </div>
    </div>
  );
}