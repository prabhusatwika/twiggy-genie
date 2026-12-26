export type VoiceLocale = "en-IN" | "hi-IN";

export interface SpeechRecognitionResultItem {
  transcript: string;
}

export interface SpeechRecognitionResultListLike {
  length: number;
  [index: number]: {
    isFinal?: boolean;
    length: number;
    [index: number]: SpeechRecognitionResultItem;
  };
}

export interface SpeechRecognitionEventLike {
  resultIndex?: number;
  results: SpeechRecognitionResultListLike;
}

export interface SpeechRecognitionErrorEventLike {
  error: string;
}

export interface BrowserSpeechRecognition {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  maxAlternatives: number;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

export type SpeechRecognitionConstructor = new () => BrowserSpeechRecognition;

interface WindowWithSpeech extends Window {
  SpeechRecognition?: SpeechRecognitionConstructor;
  webkitSpeechRecognition?: SpeechRecognitionConstructor;
}

export function getSpeechRecognitionConstructor(): SpeechRecognitionConstructor | null {
  if (typeof window === "undefined") {
    return null;
  }
  const w = window as WindowWithSpeech;
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

export function isSpeechRecognitionSupported(): boolean {
  return getSpeechRecognitionConstructor() !== null;
}

export function isSpeechSynthesisSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.speechSynthesis?.speak === "function" &&
    typeof SpeechSynthesisUtterance !== "undefined"
  );
}

export function mapSpeechErrorToMessage(
  errorCode: string,
  locale: VoiceLocale
): string {
  switch (errorCode) {
    case "not-allowed":
    case "service-not-allowed":
      return locale === "hi-IN"
        ? "Microphone permission denied. Please allow microphone access or type in Hindi/English."
        : "Microphone permission denied. Please allow microphone access or type your message.";
    case "audio-capture":
      return "No microphone was detected. Please check your audio device or type your message.";
    case "no-speech":
      return locale === "hi-IN"
        ? "No speech detected in Hindi. Please try speaking again."
        : "No speech detected. Please try speaking again.";
    case "network":
      return "Speech recognition network error. Please try again or type your message.";
    default:
      return "Voice input could not complete. Please try again or use text input.";
  }
}

export function detectSpeechLocaleFromText(
  text: string,
  fallback: VoiceLocale
): VoiceLocale {
  if (/[\u0900-\u097F]/.test(text)) {
    return "hi-IN";
  }
  if (/[a-zA-Z]/.test(text) && fallback === "hi-IN") {
    return "en-IN";
  }
  return fallback;
}

export function selectVoiceForLocale(
  voices: SpeechSynthesisVoice[],
  locale: VoiceLocale
): SpeechSynthesisVoice | null {
  if (!voices || voices.length === 0) {
    return null;
  }
  const target = locale.toLowerCase();
  const langPrefix = target.split("-")[0];
  return (
    voices.find((v) => v.lang.toLowerCase() === target) ??
    voices.find((v) => v.lang.toLowerCase().startsWith(`${langPrefix}-`)) ??
    voices.find((v) => v.lang.toLowerCase() === langPrefix) ??
    null
  );
}

export function sanitizeTextForSpeech(text: string): string {
  let cleaned = text.replace(/```[\s\S]*?```/g, " ");
  // Remove balanced JSON object blocks (including nested braces) so raw tool/error JSON is never spoken.
  let out = "";
  let depth = 0;
  for (let i = 0; i < cleaned.length; i += 1) {
    const ch = cleaned[i];
    if (ch === "{") {
      depth += 1;
      continue;
    }
    if (ch === "}") {
      if (depth > 0) {
        depth -= 1;
        if (depth === 0) {
          out += " ";
        }
        continue;
      }
    }
    if (depth === 0) {
      out += ch;
    }
  }
  return out.replace(/\s+/g, " ").trim();
}

export interface ExtractedSpeechTranscripts {
  finalTranscript: string;
  interimTranscript: string;
}

/**
 * Extracts finalized and interim transcripts from a cumulative Web Speech API
 * `SpeechRecognitionEvent.results` list without duplicating earlier segments.
 */
export function extractSpeechTranscripts(
  event: SpeechRecognitionEventLike
): ExtractedSpeechTranscripts {
  const finalChunks: string[] = [];
  const interimChunks: string[] = [];

  for (let i = 0; i < event.results.length; i += 1) {
    const result = event.results[i];
    if (!result) {
      continue;
    }
    const item = result[0];
    const text = item?.transcript?.trim();
    if (!text) {
      continue;
    }
    if (result.isFinal === false) {
      interimChunks.push(text);
    } else {
      finalChunks.push(text);
    }
  }

  return {
    finalTranscript: finalChunks.join(" ").trim(),
    interimTranscript: interimChunks.join(" ").trim(),
  };
}

export function combineTranscriptWithBase(
  baseText: string,
  transcript: string
): string {
  const base = baseText.trim();
  const next = transcript.trim();
  if (!base) {
    return next;
  }
  if (!next) {
    return base;
  }
  return `${base} ${next}`;
}
