import { useEffect, useRef, useState, useCallback } from "react";

const WS_URL = "ws://localhost:8000/ws";

export function useWebSocket() {
  const [connected,    setConnected]    = useState(false);
  const [zone,         setZone]         = useState("NEUTRAL");
  const [zoneId,       setZoneId]       = useState(1);
  const [confidence,   setConfidence]   = useState(0);
  const [probs,        setProbs]        = useState({ ENGAGE: 0, NEUTRAL: 1, CALM_DOWN: 0 });
  const [rms,          setRms]          = useState(0);
  const [isSpeech,     setIsSpeech]     = useState(false);
  const [latency,      setLatency]      = useState(0);
  const [timeline,     setTimeline]     = useState([]);
  const [transcripts,  setTranscripts]  = useState([]);
  const [turnCount,    setTurnCount]    = useState(0);
  const [micActive,    setMicActive]    = useState(true);
  const [langEvent,    setLangEvent]    = useState(null);  // latest language result

  const wsRef        = useRef(null);
  const reconnectRef = useRef(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen  = () => { setConnected(true); clearTimeout(reconnectRef.current); };
    ws.onclose = () => { setConnected(false); reconnectRef.current = setTimeout(connect, 2000); };
    ws.onerror = () => ws.close();
    ws.onmessage = (e) => {
      try { handleMessage(JSON.parse(e.data)); } catch (_) {}
    };
  }, []);

  function handleMessage(msg) {
    switch (msg.type) {

      case "prediction":
        setRms(msg.rms ?? 0);
        setIsSpeech(msg.is_speech ?? false);
        setLatency(msg.latency_ms ?? 0);
        setConfidence(msg.confidence ?? 0);
        setProbs(msg.probabilities ?? { ENGAGE: 0, NEUTRAL: 1, CALM_DOWN: 0 });
        setTimeline(prev => [...prev.slice(-59), {
          t        : Date.now(),
          confidence: msg.confidence ?? 0,
          rms      : msg.rms ?? 0,
          engage   : msg.probabilities?.ENGAGE    ?? 0,
          neutral  : msg.probabilities?.NEUTRAL   ?? 0,
          calm     : msg.probabilities?.CALM_DOWN ?? 0,
          is_speech: msg.is_speech ?? false,
        }]);
        break;

      case "zone_update":
        setZone(msg.zone ?? "NEUTRAL");
        setZoneId(msg.zone_id ?? 1);
        setConfidence(msg.confidence ?? 0);
        setProbs(msg.probabilities ?? { ENGAGE: 0, NEUTRAL: 1, CALM_DOWN: 0 });
        break;

      case "tts_event":
        setTurnCount(msg.turn ?? 0);
        setTranscripts(prev => [{
          type      : "tts",
          turn      : msg.turn,
          zone      : msg.zone,
          text      : msg.tts_text,
          audio_file: msg.audio_file,
          timestamp : Date.now(),
        }, ...prev.slice(0, 29)]);
        break;

      case "language_event":
        setLangEvent(msg);
        if (msg.is_non_english) {
          // Push a language warning into transcript panel
          setTranscripts(prev => [{
            type      : "language_warning",
            language  : msg.language,
            transcript: msg.transcript,
            timestamp : Date.now(),
          }, ...prev.slice(0, 29)]);
        } else if (msg.transcript?.trim()) {
          // Show speech transcript
          setTranscripts(prev => [{
            type      : "speech",
            language  : "en",
            transcript: msg.transcript,
            timestamp : Date.now(),
          }, ...prev.slice(0, 29)]);
        }
        break;

      case "mic_state":
        setMicActive(msg.active ?? true);
        break;

      default:
        break;
    }
  }

  const toggleMic = useCallback(() => {
    const endpoint = micActive ? "/mic/pause" : "/mic/resume";
    fetch(`http://localhost:8000${endpoint}`, { method: "POST" })
      .then(r => r.json())
      .then(d => setMicActive(d.mic_active))
      .catch(() => {});
  }, [micActive]);

  useEffect(() => {
    connect();
    return () => { clearTimeout(reconnectRef.current); wsRef.current?.close(); };
  }, [connect]);

  return {
    connected, zone, zoneId, confidence, probs,
    rms, isSpeech, latency, timeline, transcripts,
    turnCount, micActive, langEvent, toggleMic,
  };
}