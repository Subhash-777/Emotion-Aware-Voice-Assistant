import { useEffect, useState } from "react";

export default function ModelInfo() {
  const [info, setInfo] = useState(null);

  useEffect(() => {
    fetch("http://localhost:8000/model-info")
      .then(r => r.json())
      .then(setInfo)
      .catch(() => {});
  }, []);

  const rows = info ? [
    { label: "Classifier",       value: info.best_model ?? "SVC RBF" },
    { label: "Feature Dim",      value: "294" },
    { label: "PCA Components",   value: "204" },
    { label: "Test Accuracy",    value: info.all_results?.SVC_RBF?.test_acc
                                         ? `${(info.all_results.SVC_RBF.test_acc*100).toFixed(1)}%`
                                         : "66.9%",        color: "#3fb950" },
    { label: "Balanced Acc",     value: info.all_results?.SVC_RBF?.test_bacc
                                         ? `${(info.all_results.SVC_RBF.test_bacc*100).toFixed(1)}%`
                                         : "61.5%",        color: "#58a6ff" },
    { label: "Baseline",         value: info.baseline_acc
                                         ? `${(info.baseline_acc*100).toFixed(1)}%`
                                         : "51.5%",        color: "#8b949e" },
  ] : [];

  return (
    <div className="card">
      <span className="card-title">Model Info</span>

      {!info ? (
        <p className="text-sub text-xs">Loading...</p>
      ) : (
        <>
          <div className="space-y-1.5">
            {rows.map(({ label, value, color }) => (
              <div key={label} className="flex justify-between text-xs">
                <span className="text-sub">{label}</span>
                <span style={{ color: color ?? "#e6edf3" }}>{value}</span>
              </div>
            ))}
          </div>

          {/* Zone legend */}
          <div className="mt-3 pt-2 border-t border-border space-y-1">
            {[
              { zone: "ENGAGE",    color: "#f85149", desc: "arousal < −0.20" },
              { zone: "NEUTRAL",   color: "#e3b341", desc: "−0.20 ≤ x ≤ +0.35" },
              { zone: "CALM DOWN", color: "#3fb950", desc: "arousal > +0.35" },
            ].map(({ zone, color, desc }) => (
              <div key={zone} className="flex items-center gap-2 text-xs">
                <div className="w-2 h-2 rounded-full flex-shrink-0"
                     style={{ backgroundColor: color }} />
                <span style={{ color }}>{zone}</span>
                <span className="text-sub ml-auto">{desc}</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}