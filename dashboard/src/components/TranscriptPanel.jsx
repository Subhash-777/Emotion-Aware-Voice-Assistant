import { useRef, useEffect } from "react";

const ZONE_COLORS = { ENGAGE: "#f85149", NEUTRAL: "#e3b341", CALM_DOWN: "#3fb950" };
const ZONE_ICONS  = { ENGAGE: "⚡", NEUTRAL: "➡", CALM_DOWN: "🌿" };

const LANG_NAMES = {
  ta: "Tamil", hi: "Hindi", fr: "French", de: "German",
  es: "Spanish", zh: "Chinese", ja: "Japanese", ko: "Korean",
  ar: "Arabic", pt: "Portuguese", ru: "Russian", it: "Italian",
};

function AudioPlayer({ audioFile }) {
  if (!audioFile) return null;
  return (
    <audio controls className="w-full h-7 mt-1.5 opacity-80"
           src={`/audio/${audioFile}`} preload="none" />
  );
}

function TTSCard({ item }) {
  const col = ZONE_COLORS[item.zone] ?? "#8b949e";
  return (
    <div className="rounded-lg p-2.5 border animate-slide-up"
         style={{ borderColor: col + "40", backgroundColor: col + "0a" }}>
      <div className="flex items-center gap-2 mb-1">
        <span className="text-xs" style={{ color: col }}>
          {ZONE_ICONS[item.zone] ?? "?"} {item.zone} — System
        </span>
        <span className="text-sub text-xs ml-auto">turn {item.turn}</span>
      </div>
      <p className="text-sm text-text leading-relaxed">"{item.text}"</p>
      <AudioPlayer audioFile={item.audio_file} />
    </div>
  );
}

function SpeechCard({ item }) {
  return (
    <div className="rounded-lg p-2.5 border border-blue/20 bg-blue/5 animate-slide-up">
      <div className="flex items-center gap-2 mb-1">
        <span className="text-xs text-blue">🎙 You (English)</span>
        <span className="text-sub text-xs ml-auto">
          {new Date(item.timestamp).toLocaleTimeString()}
        </span>
      </div>
      <p className="text-sm text-text/80 leading-relaxed italic">
        {item.transcript || "(inaudible)"}
      </p>
    </div>
  );
}

function LanguageWarningCard({ item }) {
  const langName = LANG_NAMES[item.language] ?? item.language?.toUpperCase() ?? "Unknown";
  return (
    <div className="rounded-lg p-2.5 border border-yellow/40 bg-yellow/5 animate-slide-up">
      <div className="flex items-center gap-2 mb-1">
        <span className="text-xs text-yellow">⚠ Non-English Detected</span>
        <span className="text-sub text-xs ml-auto">
          {new Date(item.timestamp).toLocaleTimeString()}
        </span>
      </div>
      <p className="text-sm text-yellow/80">
        Language: <strong>{langName}</strong> ({item.language})
      </p>
      <p className="text-xs text-sub mt-0.5">
        No emotion prediction — English only.
      </p>
      {item.transcript && (
        <p className="text-xs text-sub/70 mt-1 italic">
          "{item.transcript}"
        </p>
      )}
    </div>
  );
}

export default function TranscriptPanel({ transcripts }) {
  const topRef = useRef(null);

  useEffect(() => {
    topRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcripts.length]);

  const ttsCount  = transcripts.filter(t => t.type === "tts").length;
  const warnCount = transcripts.filter(t => t.type === "language_warning").length;

  return (
    <div className="card flex flex-col h-full">
      <div className="flex items-center justify-between mb-3">
        <span className="card-title mb-0">Transcript</span>
        <div className="flex gap-2 text-xs text-sub">
          {warnCount > 0 && (
            <span className="text-yellow">{warnCount} lang warn</span>
          )}
          <span>{ttsCount} TTS turns</span>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto space-y-2 pr-1" style={{ maxHeight: "calc(100vh - 180px)" }}>
        <div ref={topRef} />
        {transcripts.length === 0 ? (
          <p className="text-sub text-xs text-center py-8">
            Speak to trigger a zone change...
          </p>
        ) : (
          transcripts.map((t, i) => {
            if (t.type === "tts")              return <TTSCard             key={i} item={t} />;
            if (t.type === "speech")           return <SpeechCard          key={i} item={t} />;
            if (t.type === "language_warning") return <LanguageWarningCard key={i} item={t} />;
            return null;
          })
        )}
      </div>
    </div>
  );
}