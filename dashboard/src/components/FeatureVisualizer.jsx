import {
  ResponsiveContainer, RadarChart, PolarGrid,
  PolarAngleAxis, Radar,
} from "recharts";

export default function FeatureVisualizer({ probs, confidence, rms, isSpeech, latency }) {
  const radarData = [
    { metric: "ENGAGE",     value: Math.round((probs?.ENGAGE    ?? 0) * 100) },
    { metric: "NEUTRAL",    value: Math.round((probs?.NEUTRAL   ?? 0) * 100) },
    { metric: "CALM DOWN",  value: Math.round((probs?.CALM_DOWN ?? 0) * 100) },
    { metric: "Confidence", value: Math.round((confidence ?? 0) * 100) },
    { metric: "Input",      value: Math.round(Math.min((rms / 0.15) * 100, 100)) },
    { metric: "Activity",   value: isSpeech ? 100 : 0 },
  ];

  return (
    <div className="card">
      <span className="card-title">Feature Space</span>

      <ResponsiveContainer width="100%" height={170}>
        <RadarChart data={radarData} margin={{ top: 0, right: 20, left: 20, bottom: 0 }}>
          <PolarGrid stroke="#30363d" />
          <PolarAngleAxis dataKey="metric"
                          tick={{ fill: "#8b949e", fontSize: 10 }} />
          <Radar dataKey="value" name="Score"
                 stroke="#58a6ff" fill="#58a6ff" fillOpacity={0.2}
                 strokeWidth={1.5} isAnimationActive={false} />
        </RadarChart>
      </ResponsiveContainer>

      <div className="grid grid-cols-3 gap-2 mt-2 text-center text-xs">
        {[
          { label: "Confidence", val: `${(confidence*100).toFixed(1)}%`,  col: "#58a6ff" },
          { label: "Latency",    val: `${latency.toFixed(0)}ms`,           col: "#e3b341" },
          { label: "Speech",     val: isSpeech ? "Active" : "Silent",      col: isSpeech ? "#3fb950" : "#8b949e" },
        ].map(({ label, val, col }) => (
          <div key={label} className="bg-bg rounded-lg p-1.5">
            <div className="text-sub">{label}</div>
            <div className="font-semibold" style={{ color: col }}>{val}</div>
          </div>
        ))}
      </div>
    </div>
  );
}