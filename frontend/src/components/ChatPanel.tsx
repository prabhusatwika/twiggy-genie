import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  MapPin,
  Mic,
  MicOff,
  Send,
  Sparkles,
  Square,
  Volume2,
  VolumeX,
  XCircle,
} from "lucide-react";
import {
  combineTranscriptWithBase,
  detectSpeechLocaleFromText,
  extractSpeechTranscripts,
  getSpeechRecognitionConstructor,
  isSpeechSynthesisSupported,
  mapSpeechErrorToMessage,
  sanitizeTextForSpeech,
  selectVoiceForLocale,
  type BrowserSpeechRecognition,
  type VoiceLocale,
} from "../lib/voice";
import type { PendingPreviewInfo, UserProfileResponse } from "../types/api";

export interface ToolProgressItem {
  tool_name: string;
  status: "running" | "done" | "error";
  error_code: string | null;
}

export interface ChatUiMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  toolEvents?: ToolProgressItem[];
  preview?: PendingPreviewInfo | null;
  orderId?: string | null;
  orderStatus?: string | null;
}

const TOOL_LABELS: Record<string, string> = {
  search_restaurants: "Searching restaurants...",
  get_menu: "Loading menu...",
  add_to_cart: "Adding items to cart...",
  view_cart: "Checking cart...",
  preview_order: "Preparing order preview...",
  place_order: "Placing order...",
  track_order: "Tracking order...",
  cancel_order: "Cancelling order...",
};

function formatToolLabel(toolName: string): string {
  return TOOL_LABELS[toolName] ?? `Running ${toolName}...`;
}

interface ChatPanelProps {
  profile: UserProfileResponse | null;
  messages: ChatUiMessage[];
  isStreaming: boolean;
  streamingTools: ToolProgressItem[];
  streamingPreview: PendingPreviewInfo | null;
  streamingReply: string | null;
  chatError: string | null;
  deliveryAddress: string;
  onDeliveryAddressChange: (address: string) => void;
  voiceLocale?: VoiceLocale;
  onVoiceLocaleChange?: (locale: VoiceLocale) => void;
  onSendMessage: (message: string) => Promise<void> | void;
  onCancelStream: () => void;
  onOpenSetup: () => void;
  className?: string;
}

export function ChatPanel({
  profile,
  messages,
  isStreaming,
  streamingTools,
  streamingPreview,
  streamingReply,
  chatError,
  deliveryAddress,
  onDeliveryAddressChange,
  voiceLocale: controlledVoiceLocale,
  onVoiceLocaleChange,
  onSendMessage,
  onCancelStream,
  onOpenSetup,
  className = "",
}: ChatPanelProps) {
  const [message, setMessage] = useState("");
  const [internalVoiceLocale, setInternalVoiceLocale] = useState<VoiceLocale>("en-IN");
  const voiceLocale = controlledVoiceLocale ?? internalVoiceLocale;
  const setVoiceLocale = (next: VoiceLocale) => {
    setInternalVoiceLocale(next);
    onVoiceLocaleChange?.(next);
  };
  const [isListening, setIsListening] = useState(false);
  const [interimTranscript, setInterimTranscript] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const baseMessageRef = useRef("");
  const lastCommittedFinalRef = useRef("");
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const userMessageRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const pendingTurnScrollRef = useRef(false);
  const lastScrolledUserMsgIdRef = useRef<string | null>(null);

  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      recognitionRef.current = null;
      if (isSpeechSynthesisSupported()) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const stopListening = () => {
    recognitionRef.current?.stop();
    setIsListening(false);
    setInterimTranscript("");
  };

  const handleToggleVoiceInput = () => {
    if (!profile || isStreaming) {
      return;
    }
    if (isListening) {
      stopListening();
      return;
    }

    const RecognitionCtor = getSpeechRecognitionConstructor();
    if (!RecognitionCtor) {
      setVoiceError(
        "Voice input is not supported in this browser. Please type your message."
      );
      return;
    }

    setVoiceError(null);
    setInterimTranscript("");
    baseMessageRef.current = message.trim();
    lastCommittedFinalRef.current = "";

    const recognition = new RecognitionCtor();
    recognition.lang = voiceLocale;
    recognition.interimResults = true;
    recognition.continuous = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      setIsListening(true);
    };
    recognition.onresult = (event) => {
      const { finalTranscript, interimTranscript: nextInterim } =
        extractSpeechTranscripts(event);
      setInterimTranscript(nextInterim);
      if (finalTranscript && finalTranscript !== lastCommittedFinalRef.current) {
        lastCommittedFinalRef.current = finalTranscript;
        setMessage(
          combineTranscriptWithBase(baseMessageRef.current, finalTranscript)
        );
      }
    };
    recognition.onerror = (event) => {
      setIsListening(false);
      setInterimTranscript("");
      if (event.error !== "aborted") {
        setVoiceError(mapSpeechErrorToMessage(event.error, voiceLocale));
      }
    };
    recognition.onend = () => {
      setIsListening(false);
      setInterimTranscript("");
      recognitionRef.current = null;
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch {
      setIsListening(false);
      setInterimTranscript("");
      recognitionRef.current = null;
      setVoiceError("Unable to start voice recognition. Please type your message.");
    }
  };

  const handleStopSpeaking = () => {
    if (isSpeechSynthesisSupported()) {
      window.speechSynthesis.cancel();
    }
    setSpeakingMessageId(null);
  };

  const handleSpeakMessage = (msg: ChatUiMessage) => {
    if (!isSpeechSynthesisSupported()) {
      setVoiceError("Voice playback is not supported in this browser.");
      return;
    }
    const cleanText = sanitizeTextForSpeech(msg.content);
    if (!cleanText) {
      return;
    }
    setVoiceError(null);
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(cleanText);
    const targetLocale = detectSpeechLocaleFromText(cleanText, voiceLocale);
    utterance.lang = targetLocale;
    const voices = window.speechSynthesis.getVoices?.() ?? [];
    const selectedVoice = selectVoiceForLocale(voices, targetLocale);
    if (selectedVoice) {
      utterance.voice = selectedVoice;
    }
    utterance.onend = () => {
      setSpeakingMessageId((curr) => (curr === msg.id ? null : curr));
    };
    utterance.onerror = () => {
      setSpeakingMessageId((curr) => (curr === msg.id ? null : curr));
    };

    setSpeakingMessageId(msg.id);
    window.speechSynthesis.speak(utterance);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = message.trim();
    if (!trimmed || !profile || isStreaming) {
      return;
    }
    if (isListening) {
      stopListening();
    }
    setInterimTranscript("");
    setMessage("");
    pendingTurnScrollRef.current = true;
    await onSendMessage(trimmed);
  };

  const hasContent = messages.length > 0 || isStreaming;

  useEffect(() => {
    if (messages.length === 0) {
      lastScrolledUserMsgIdRef.current = null;
      return;
    }
    if (!pendingTurnScrollRef.current) {
      return;
    }
    const latestUserMsg = [...messages].reverse().find((m) => m.role === "user");
    if (!latestUserMsg || latestUserMsg.id === lastScrolledUserMsgIdRef.current) {
      return;
    }
    const container = scrollContainerRef.current;
    const msgEl = userMessageRefs.current.get(latestUserMsg.id);
    if (!container || !msgEl) {
      return;
    }

    pendingTurnScrollRef.current = false;
    lastScrolledUserMsgIdRef.current = latestUserMsg.id;

    const containerRect = container.getBoundingClientRect();
    const msgRect = msgEl.getBoundingClientRect();
    const targetTop = Math.max(
      0,
      container.scrollTop + (msgRect.top - containerRect.top) - 16
    );
    if (typeof container.scrollTo === "function") {
      container.scrollTo({ top: targetTop, behavior: "auto" });
    } else {
      container.scrollTop = targetTop;
    }
  }, [messages]);

  return (
    <section
      aria-label="Genie Chat"
      className={`flex min-h-0 flex-col bg-slate-50 ${className}`}
    >
      {/* Message Thread Area */}
      <div
        ref={scrollContainerRef}
        aria-label="Chat messages"
        className="flex-1 overflow-y-auto p-4 sm:p-6"
      >
        {!hasContent ? (
          <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
            <div className="w-full rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-orange-50 text-orange-500">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="mt-4 text-lg font-semibold text-slate-900">
                Welcome to Twiggy Genie
              </h2>
              <p className="mt-1.5 text-sm text-slate-600">
                {profile
                  ? `Ready to search ${profile.city} restaurants matching your ${profile.diet} preferences.`
                  : "Start a session to search restaurants, build your cart, and place orders safely."}
              </p>

              {!profile && (
                <button
                  type="button"
                  onClick={onOpenSetup}
                  className="mt-4 rounded-xl bg-orange-500 px-4 py-2 text-sm font-semibold text-white hover:bg-orange-600"
                >
                  Configure Dietary Session
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-2xl space-y-4">
            {messages.map((msg) => (
              <div
                key={msg.id}
                ref={
                  msg.role === "user"
                    ? (el) => {
                        if (el) {
                          userMessageRefs.current.set(msg.id, el);
                        } else {
                          userMessageRefs.current.delete(msg.id);
                        }
                      }
                    : undefined
                }
                className={`flex flex-col ${
                  msg.role === "user" ? "items-end" : "items-start"
                }`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm shadow-xs ${
                    msg.role === "user"
                      ? "bg-slate-900 text-white"
                      : "border border-slate-200 bg-white text-slate-800"
                  }`}
                >
                  {msg.toolEvents && msg.toolEvents.length > 0 && (
                    <ul className="mb-2.5 space-y-1 border-b border-slate-100 pb-2 text-xs text-slate-500">
                      {msg.toolEvents.map((tool, idx) => (
                        <li
                          key={`${msg.id}-t-${idx}`}
                          className="flex items-center gap-1.5"
                        >
                          {tool.status === "error" ? (
                            <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-500" />
                          ) : (
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                          )}
                          <span>{formatToolLabel(tool.tool_name)}</span>
                          {tool.error_code && (
                            <span className="rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-medium text-rose-700">
                              {tool.error_code}
                            </span>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}

                  <p className="whitespace-pre-wrap leading-relaxed">
                    {msg.content}
                  </p>

                  {msg.role === "assistant" && msg.content.trim() && (
                    <div className="mt-2 flex items-center gap-2 border-t border-slate-100 pt-1.5">
                      {speakingMessageId === msg.id ? (
                        <button
                          type="button"
                          onClick={handleStopSpeaking}
                          aria-label="Stop speaking"
                          className="inline-flex items-center gap-1 rounded-lg border border-orange-200 bg-orange-50 px-2 py-1 text-[11px] font-medium text-orange-700 hover:bg-orange-100"
                        >
                          <VolumeX className="h-3.5 w-3.5" />
                          <span>Stop</span>
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => handleSpeakMessage(msg)}
                          aria-label="Listen to response"
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-100"
                        >
                          <Volume2 className="h-3.5 w-3.5" />
                          <span>Listen</span>
                        </button>
                      )}
                    </div>
                  )}

                  {msg.preview && (
                    <div className="mt-3 rounded-xl border border-orange-200 bg-orange-50/70 p-3 text-xs text-slate-700">
                      <div className="font-semibold text-slate-900">
                        Order Preview · {msg.preview.restaurant_name}
                      </div>
                      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1">
                        <span>Subtotal: ₹{msg.preview.subtotal}</span>
                        <span>Delivery: ₹{msg.preview.delivery_fee}</span>
                        <span className="font-semibold text-slate-900">
                          Total: ₹{msg.preview.total}
                        </span>
                        <span>ETA: {msg.preview.eta_minutes} min</span>
                      </div>
                      {msg.preview.requires_high_value_confirm && (
                        <p className="mt-1.5 font-medium text-amber-800">
                          High-value order (&gt; ₹2,000): please confirm exact total ₹
                          {msg.preview.total}.
                        </p>
                      )}
                    </div>
                  )}

                  {msg.orderId && (
                    <div className="mt-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs font-medium text-emerald-800">
                      Order confirmed · Status: {msg.orderStatus ?? "PLACED"}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {/* Active Streaming Progress Bubble */}
            {isStreaming && (
              <div className="flex flex-col items-start">
                <div
                  aria-live="polite"
                  className="max-w-[85%] rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-800 shadow-xs"
                >
                  {streamingTools.length > 0 ? (
                    <ul className="space-y-1.5 text-xs text-slate-600">
                      {streamingTools.map((tool, idx) => (
                        <li
                          key={`stream-t-${idx}`}
                          className="flex items-center gap-2"
                        >
                          {tool.status === "running" ? (
                            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-orange-500" />
                          ) : tool.status === "error" ? (
                            <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-500" />
                          ) : (
                            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-500" />
                          )}
                          <span>{formatToolLabel(tool.tool_name)}</span>
                          {tool.error_code && (
                            <span className="rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-medium text-rose-700">
                              {tool.error_code}
                            </span>
                          )}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <div className="flex items-center gap-2 text-xs text-slate-500">
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-orange-500" />
                      <span>Genie is thinking...</span>
                    </div>
                  )}

                  {streamingPreview && (
                    <div className="mt-2.5 rounded-xl border border-orange-200 bg-orange-50/70 p-2.5 text-xs text-slate-700">
                      <div className="font-semibold text-slate-900">
                        Preview Ready · {streamingPreview.restaurant_name}
                      </div>
                      <div className="mt-1">
                        Total: ₹{streamingPreview.total} · ETA:{" "}
                        {streamingPreview.eta_minutes} min
                      </div>
                    </div>
                  )}

                  {streamingReply && (
                    <p className="mt-2 whitespace-pre-wrap text-sm text-slate-800">
                      {streamingReply}
                    </p>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Error Banner */}
      {(chatError || voiceError) && (
        <div
          role="alert"
          className="mx-4 mb-2 flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs text-rose-700"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{chatError ?? voiceError}</span>
        </div>
      )}

      {/* Listening Indicator */}
      {isListening && (
        <div
          role="status"
          aria-live="polite"
          className="mx-4 mb-2 flex items-center gap-2 rounded-xl border border-orange-200 bg-orange-50 px-3.5 py-1.5 text-xs font-medium text-orange-800"
        >
          <span className="h-2 w-2 animate-pulse rounded-full bg-orange-500" />
          <span>
            {voiceLocale === "hi-IN"
              ? "Listening (Hindi - hi-IN)..."
              : "Listening (English - en-IN)..."}
            {interimTranscript ? ` "${interimTranscript}"` : ""}
          </span>
        </div>
      )}

      {/* Composer */}
      <div className="border-t border-slate-200 bg-white p-3 sm:p-4">
        <form
          onSubmit={handleSubmit}
          className="mx-auto max-w-2xl space-y-2.5"
        >
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5">
            <MapPin className="h-4 w-4 shrink-0 text-slate-400" />
            <input
              type="text"
              aria-label="Delivery address"
              placeholder="Delivery address (e.g. 12 MG Road, Indiranagar)"
              value={deliveryAddress}
              onChange={(e) => onDeliveryAddressChange(e.target.value)}
              disabled={!profile || isStreaming}
              className="w-full bg-transparent text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
            />
          </div>

          <div className="flex flex-wrap items-end gap-2">
            <select
              aria-label="Voice language"
              value={voiceLocale}
              onChange={(e) => setVoiceLocale(e.target.value as VoiceLocale)}
              disabled={!profile || isStreaming || isListening}
              className="rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-2.5 text-xs font-medium text-slate-700 focus:border-orange-500 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            >
              <option value="en-IN">EN (en-IN)</option>
              <option value="hi-IN">HI (hi-IN)</option>
            </select>
            <input
              type="text"
              aria-label="Chat message"
              placeholder={
                profile
                  ? voiceLocale === "hi-IN"
                    ? "Ask Genie in Hindi or English..."
                    : "Ask Genie for restaurants, menus, or dishes..."
                  : "Start a session to chat with Genie..."
              }
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              disabled={!profile || isStreaming}
              className="min-w-[180px] flex-1 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:cursor-not-allowed disabled:bg-slate-100"
            />
            <button
              type="button"
              onClick={handleToggleVoiceInput}
              disabled={!profile || isStreaming}
              aria-label={isListening ? "Stop voice input" : "Start voice input"}
              className={`inline-flex items-center justify-center gap-1.5 rounded-xl border px-3 py-2.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                isListening
                  ? "border-orange-400 bg-orange-50 text-orange-700 hover:bg-orange-100"
                  : "border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              {isListening ? (
                <MicOff className="h-4 w-4" />
              ) : (
                <Mic className="h-4 w-4" />
              )}
            </button>
            {isStreaming ? (
              <button
                type="button"
                onClick={onCancelStream}
                aria-label="Stop streaming"
                className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition-colors hover:bg-slate-100"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span className="hidden sm:inline">Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!profile || !message.trim() || isStreaming}
                aria-label="Send message"
                className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-orange-500 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-orange-600 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                <span className="hidden sm:inline">Send</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </section>
  );
}
