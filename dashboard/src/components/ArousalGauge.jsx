export default function ArousalGauge({ probs, rms }) {
  const zones = [
    { key: "ENGAGE",    label: "ENGAGE",    color: "#f85149", val: probs?.ENGAGE    ?? 0 },
    { key: "NEUTRAL",   label: "NEUTRAL",   color: "#e3b341", val: probs?.NEUTRAL   ?? 0 },
    { key: "CALM_DOWN", label: "CALM DOWN", color: "#3fb950", val: probs?.CALM_DOWN ?? 0 },
  ];
  const rmsDb = rms > 0 ? Math.max(0, Math.min(100, (rms / 0.15) * 100)) : 0;

  return (
    <div className="card flex flex-col gap-4">
      <span className="card-title">Zone Probabilities</span>

      {zones.map(({ label, color, val }) => (
        <div key={label}>
          <div className="flex justify-between text-xs mb-1">
            <span className="text-sub">{label}</span>
            <span style={{ color }}>{(val * 100).toFixed(1)}%</span>
          </div>
          <div className="w-full h-2.5 bg-border rounded-full overflow-hidden">
            <div className="h-full rounded-full transition-all duration-300"
                 style={{ width: `${val * 100}%`, backgroundColor: color }} />
          </div>
        </div>
      ))}

      {/* RMS meter */}
      <div className="pt-2 border-t border-border">
        <div className="flex justify-between text-xs mb-1">
          <span className="text-sub">🎚 Input Level (RMS)</span>
          <span className="text-blue">{(rms * 1000).toFixed(1)} m</span>
        </div>
        <div className="w-full h-2 bg-border rounded-full overflow-hidden">
          <div className="h-full rounded-full transition-all duration-100"
               style={{ width: `${rmsDb}%`,
                        backgroundColor: rmsDb > 70 ? "#f85149"
                                       : rmsDb > 40 ? "#e3b341"
                                       : "#3fb950" }} />
        </div>
      </div>
    </div>
  );
}