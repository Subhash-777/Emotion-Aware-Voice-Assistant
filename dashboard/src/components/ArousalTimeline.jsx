import {
  ResponsiveContainer, AreaChart, Area,
  XAxis, YAxis, Tooltip, Legend, CartesianGrid,
} from "recharts";

const COLORS = {
  engage  : "#f85149",
  neutral : "#e3b341",
  calm    : "#3fb950",
};

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-panel border border-border rounded-lg p-2 text-xs">
      {payload.map(p => (
        <div key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {(p.value * 100).toFixed(1)}%
        </div>
      ))}
    </div>
  );
}

export default function ArousalTimeline({ timeline }) {
  const data = timeline.map((p, i) => ({
    i,
    engage  : p.engage,
    neutral : p.neutral,
    calm    : p.calm,
  }));

  return (
    <div className="card">
      <span className="card-title">Arousal Timeline (last 30s)</span>

      {data.length < 2 ? (
        <div className="flex items-center justify-center h-32 text-sub text-sm">
          Waiting for audio...
        </div>
      ) : (
        <ResponsiveContainer width="100%" height={160}>
          <AreaChart data={data} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
            <defs>
              {Object.entries(COLORS).map(([key, col]) => (
                <linearGradient key={key} id={`g-${key}`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%"  stopColor={col} stopOpacity={0.3} />
                  <stop offset="95%" stopColor={col} stopOpacity={0.02} />
                </linearGradient>
              ))}
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#30363d" />
            <XAxis dataKey="i" hide />
            <YAxis domain={[0, 1]} tickFormatter={v => `${(v*100).toFixed(0)}%`}
                   tick={{ fill: "#8b949e", fontSize: 10 }} />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ fontSize: 11, color: "#8b949e" }} />
            {[
              { key: "engage",  name: "ENGAGE" },
              { key: "neutral", name: "NEUTRAL" },
              { key: "calm",    name: "CALM DOWN" },
            ].map(({ key, name }) => (
              <Area key={key} type="monotone" dataKey={key} name={name}
                    stroke={COLORS[key]} fill={`url(#g-${key})`}
                    strokeWidth={1.5} dot={false} isAnimationActive={false} />
            ))}
          </AreaChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}