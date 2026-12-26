import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ChatPanel } from "./components/ChatPanel";
import { clearAuthToken, getAuthToken } from "./lib/apiClient";

const SAMPLE_PROFILE = {
  id: "11111111-1111-1111-1111-111111111111",
  is_eval: true,
  diet: "veg" as const,
  allergens: [],
  city: "Bengaluru",
  budget: 800,
  default_address: null,
  created_at: "2026-12-21T12:00:00Z",
};

function makeSseResponse(blocks: string[]): Response {
  const enc = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const b of blocks) {
        controller.enqueue(enc.encode(b));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function wrapFetchForChatTests(chatFetch: typeof fetch): typeof fetch {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url === "/api/cart") {
      return new Response(
        JSON.stringify({
          cart_id: null,
          restaurant_id: null,
          restaurant_name: null,
          is_open: null,
          items: [],
          item_count: 0,
          subtotal: 0,
          delivery_fee: 0,
          estimated_total: 0,
          eta_minutes: null,
          used_city_fallback: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (url === "/api/orders") {
      return new Response(JSON.stringify([]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return chatFetch(input, init);
  }) as unknown as typeof fetch;
}

describe("Live AI Chat & SSE integration", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
    window.sessionStorage.setItem("twiggy_genie_session_token", "live-tok-1");
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("handles multi-turn chat, conversation_id persistence, tool progress, preview, and new conversation reset", async () => {
    const user = userEvent.setup();
    const fetchMock = vi
      .fn()
      // 1. getMe on mount
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      // 2. Turn 1 SSE stream
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: tool_start\ndata: {"tool_name":"search_restaurants","arguments":{}}\n\n',
          'event: tool_result\ndata: {"tool_name":"search_restaurants","is_error":false,"error_code":null}\n\n',
          'event: tool_start\ndata: {"tool_name":"preview_order","arguments":{"delivery_address":"[REDACTED]"}}\n\n',
          'event: tool_result\ndata: {"tool_name":"preview_order","is_error":false,"error_code":null}\n\n',
          'event: preview\ndata: {"confirmation_id":"conf-1","restaurant_id":"R001","restaurant_name":"Green Leaf","subtotal":250,"delivery_fee":30,"total":280,"eta_minutes":25,"requires_high_value_confirm":false,"expires_at":"2026-12-21T13:00:00Z","delivery_address":"[REDACTED]"}\n\n',
          'event: message\ndata: {"conversation_id":"conv-101","reply":"Preview ready from Green Leaf."}\n\n',
          'event: done\ndata: {"conversation_id":"conv-101","reply":"Preview ready from Green Leaf.","pending_preview":{"confirmation_id":"conf-1","restaurant_id":"R001","restaurant_name":"Green Leaf","subtotal":250,"delivery_fee":30,"total":280,"eta_minutes":25,"requires_high_value_confirm":false,"expires_at":"2026-12-21T13:00:00Z","delivery_address":"[REDACTED]"},"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
        ])
      )
      // 3. Turn 2 SSE stream
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: message\ndata: {"conversation_id":"conv-101","reply":"Order placed!"}\n\n',
          'event: done\ndata: {"conversation_id":"conv-101","reply":"Order placed!","pending_preview":null,"order_id":"ord-1","order_status":"PLACED","tool_calls_executed":[]}\n\n',
        ])
      )
      // 4. Turn 3 after New Conversation
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: message\ndata: {"conversation_id":"conv-202","reply":"Started fresh!"}\n\n',
          'event: done\ndata: {"conversation_id":"conv-202","reply":"Started fresh!","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
        ])
      );
    globalThis.fetch = wrapFetchForChatTests(fetchMock);

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    // Turn 1
    await user.type(screen.getByLabelText("Chat message"), "Find veg food");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("Preview ready from Green Leaf.")).toBeInTheDocument();
    expect(screen.getByText("Searching restaurants...")).toBeInTheDocument();
    expect(screen.getByText("Preparing order preview...")).toBeInTheDocument();
    expect(screen.getByText(/Order Preview · Green Leaf/)).toBeInTheDocument();
    expect(screen.getByText(/Total: ₹280/)).toBeInTheDocument();

    // Turn 2 must send conversation_id: "conv-101"
    await user.type(screen.getByLabelText("Chat message"), "Yes, confirm my order.");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("Order placed!")).toBeInTheDocument();
    expect(screen.getByText(/Order confirmed · Status: PLACED/)).toBeInTheDocument();
    const turn2Body = JSON.parse(String(fetchMock.mock.calls[2]?.[1]?.body));
    expect(turn2Body.conversation_id).toBe("conv-101");

    // New Conversation resets active conversation ID and visible messages
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    expect(screen.queryByText("Order placed!")).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("Chat message"), "New order");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Started fresh!")).toBeInTheDocument();
    const turn3Body = JSON.parse(String(fetchMock.mock.calls[3]?.[1]?.body));
    expect(turn3Body.conversation_id).toBeNull();
  });

  it("handles 401 auth expiry and 503/SSE error responses safely", async () => {
    const user = userEvent.setup();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      // First chat -> 503
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Assistant unavailable" }), { status: 503 })
      )
      // Second chat -> SSE error event
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: error\ndata: {"code":"AGENT_UNAVAILABLE","message":"Model timeout"}\n\n',
        ])
      )
      // Third chat -> 401 auth expiry
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Expired" }), { status: 401 }));

    globalThis.fetch = wrapFetchForChatTests(fetchMock);

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Chat message"), "First");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Assistant unavailable");

    await user.type(screen.getByLabelText("Chat message"), "Second");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Model timeout");

    await user.type(screen.getByLabelText("Chat message"), "Third");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    await waitFor(() => {
      expect(getAuthToken()).toBeNull();
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });
  });

  it("prevents duplicate submissions while streaming and supports stream cancellation", async () => {
    const user = userEvent.setup();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockImplementationOnce((_url, init?: RequestInit) => {
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      });

    globalThis.fetch = wrapFetchForChatTests(fetchMock);

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Chat message"), "Slow query");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    // While streaming, Send button is gone (Stop is shown) and input is disabled
    expect(screen.queryByRole("button", { name: "Send message" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Chat message")).toBeDisabled();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Clicking Stop aborts cleanly and restores composer without corrupting user message
    await user.click(screen.getByRole("button", { name: "Stop streaming" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Request cancelled.");
    expect(screen.getByText("Slow query")).toBeInTheDocument();
    expect(screen.getByLabelText("Chat message")).not.toBeDisabled();
  });

  it("isolates late rejection/completion of aborted request when switching conversations mid-stream", async () => {
    const user = userEvent.setup();
    let rejectReqA!: (reason?: unknown) => void;
    let resolveReqB!: (res: Response) => void;

    const fetchMock = vi
      .fn()
      // 1. getMe
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      // 2. Conv A initial turn (creates conv-A in Sidebar)
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: message\ndata: {"conversation_id":"conv-A","reply":"Reply A1"}\n\n',
          'event: done\ndata: {"conversation_id":"conv-A","reply":"Reply A1","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
        ])
      )
      // 3. Conv B initial turn (creates conv-B in Sidebar)
      .mockResolvedValueOnce(
        makeSseResponse([
          'event: message\ndata: {"conversation_id":"conv-B","reply":"Reply B1"}\n\n',
          'event: done\ndata: {"conversation_id":"conv-B","reply":"Reply B1","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
        ])
      )
      // 4. Slow request in Conv A
      .mockImplementationOnce(
        () =>
          new Promise<Response>((_resolve, reject) => {
            rejectReqA = reject;
          })
      )
      // 5. Slow request in Conv B
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveReqB = resolve;
          })
      );

    globalThis.fetch = wrapFetchForChatTests(fetchMock);

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    // Create Conv A
    await user.type(screen.getByLabelText("Chat message"), "Conv A start");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Reply A1")).toBeInTheDocument();

    // Create Conv B
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    await user.type(screen.getByLabelText("Chat message"), "Conv B start");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Reply B1")).toBeInTheDocument();

    // Switch back to Conv A and start slow request A
    await user.click(screen.getByRole("button", { name: "Conv A start" }));
    expect(screen.getByText("Reply A1")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Chat message"), "Slow A2");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(screen.getByRole("button", { name: "Stop streaming" })).toBeInTheDocument();

    // Switch to Conv B BEFORE A finishes, and start request B
    await user.click(screen.getByRole("button", { name: "Conv B start" }));
    expect(screen.getByText("Reply B1")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Chat message"), "Msg B2");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(screen.getByRole("button", { name: "Stop streaming" })).toBeInTheDocument();

    // Reject A late after B has started
    rejectReqA(new DOMException("Aborted", "AbortError"));
    await Promise.resolve();
    await Promise.resolve();

    // A's rejection must NOT show error in B and must NOT reset B's loading state
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop streaming" })).toBeInTheDocument();

    // Now resolve B cleanly
    resolveReqB(
      makeSseResponse([
        'event: message\ndata: {"conversation_id":"conv-B","reply":"Reply B2"}\n\n',
        'event: done\ndata: {"conversation_id":"conv-B","reply":"Reply B2","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
      ])
    );

    expect(await screen.findByText("Reply B2")).toBeInTheDocument();
    expect(screen.queryByText("Reply A1")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("resets cleanly on New Conversation while streaming without leaking abort error", async () => {
    const user = userEvent.setup();
    let rejectSlow!: (reason?: unknown) => void;

    globalThis.fetch = wrapFetchForChatTests(
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(SAMPLE_PROFILE), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
        .mockImplementationOnce(
          () =>
            new Promise<Response>((_resolve, reject) => {
              rejectSlow = reject;
            })
        )
    );

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Chat message"), "In-flight msg");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(screen.getByRole("button", { name: "Stop streaming" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    rejectSlow(new DOMException("Aborted", "AbortError"));
    await Promise.resolve();

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByText("In-flight msg")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeInTheDocument();
  });

  it("supports en-IN and hi-IN speech recognition into editable input and handles errors and unsupported browsers", async () => {
    const user = userEvent.setup();
    const instances: Array<{
      lang: string;
      onstart: (() => void) | null;
      onend: (() => void) | null;
      onresult: ((e: { results: unknown }) => void) | null;
      onerror: ((e: { error: string }) => void) | null;
      start: () => void;
      stop: () => void;
      abort: () => void;
    }> = [];

    class MockSpeechRecognition {
      lang = "en-IN";
      interimResults = false;
      continuous = false;
      maxAlternatives = 1;
      onstart: (() => void) | null = null;
      onend: (() => void) | null = null;
      onresult: ((e: { results: unknown }) => void) | null = null;
      onerror: ((e: { error: string }) => void) | null = null;
      start = vi.fn(() => {
        this.onstart?.();
      });
      stop = vi.fn(() => {
        this.onend?.();
      });
      abort = vi.fn();
      constructor() {
        instances.push(this);
      }
    }

    const fetchMock = wrapFetchForChatTests(
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(SAMPLE_PROFILE), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
        .mockResolvedValueOnce(
          makeSseResponse([
            'event: message\ndata: {"reply":"यहाँ शाकाहारी विकल्प हैं।"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-hi","reply":"यहाँ शाकाहारी विकल्प हैं।","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
          ])
        )
    );
    globalThis.fetch = fetchMock;

    // 1. Unsupported browser fallback
    delete (window as unknown as Record<string, unknown>).SpeechRecognition;
    delete (window as unknown as Record<string, unknown>).webkitSpeechRecognition;

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /not supported in this browser/i
    );

    // Normal text input still works
    const input = screen.getByLabelText("Chat message") as HTMLInputElement;
    expect(input).not.toBeDisabled();

    // 2. Switch language to hi-IN, recognize speech, edit before sending
    (window as unknown as Record<string, unknown>).SpeechRecognition =
      MockSpeechRecognition;

    await user.selectOptions(screen.getByLabelText("Voice language"), "hi-IN");
    await user.click(screen.getByRole("button", { name: "Start voice input" }));

    expect(instances).toHaveLength(1);
    const rec0 = instances[0]!;
    expect(rec0.lang).toBe("hi-IN");
    expect(screen.getByRole("status")).toHaveTextContent(/Listening \(Hindi/i);

    act(() => {
      rec0.onresult?.({
        results: {
          length: 1,
          0: { length: 1, 0: { transcript: "मुझे पनीर बिरयानी" } },
        },
      });
      rec0.onend?.();
    });

    expect(input.value).toBe("मुझे पनीर बिरयानी");
    await user.type(input, " चाहिए");
    expect(input.value).toBe("मुझे पनीर बिरयानी चाहिए");

    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("यहाँ शाकाहारी विकल्प हैं।")).toBeInTheDocument();

    // 3. Permission denied error handling
    await user.selectOptions(screen.getByLabelText("Voice language"), "en-IN");
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    expect(instances).toHaveLength(2);
    const rec1 = instances[1]!;
    expect(rec1.lang).toBe("en-IN");
    act(() => {
      rec1.onerror?.({ error: "not-allowed" });
    });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Microphone permission denied/i
    );

    delete (window as unknown as Record<string, unknown>).SpeechRecognition;
  });

  it("supports speechSynthesis read-aloud with Hindi voice selection, JSON stripping, and stop-speaking", async () => {
    const user = userEvent.setup();
    const speakMock = vi.fn();
    const cancelMock = vi.fn();
    const mockHindiVoice = {
      lang: "hi-IN",
      name: "Google हिन्दी",
    } as SpeechSynthesisVoice;

    class MockUtterance {
      text: string;
      lang = "";
      voice: SpeechSynthesisVoice | null = null;
      onend: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(text: string) {
        this.text = text;
      }
    }

    (window as unknown as Record<string, unknown>).SpeechSynthesisUtterance =
      MockUtterance;
    Object.defineProperty(window, "speechSynthesis", {
      configurable: true,
      value: {
        speak: speakMock,
        cancel: cancelMock,
        getVoices: () => [mockHindiVoice],
      },
    });

    globalThis.fetch = wrapFetchForChatTests(
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(SAMPLE_PROFILE), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
        .mockResolvedValueOnce(
          makeSseResponse([
            'event: message\ndata: {"reply":"यहाँ मेन्यू है। {\\"error\\":{\\"code\\":\\"IGNORE\\"}}"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-tts","reply":"यहाँ मेन्यू है। {\\"error\\":{\\"code\\":\\"IGNORE\\"}}","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
          ])
        )
    );

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    await user.type(screen.getByLabelText("Chat message"), "मेन्यू दिखाओ");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByRole("button", { name: "Listen to response" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Listen to response" }));
    expect(speakMock).toHaveBeenCalledTimes(1);
    const spokenUtterance = speakMock.mock.calls[0]![0] as MockUtterance;
    expect(spokenUtterance.text).toBe("यहाँ मेन्यू है।");
    expect(spokenUtterance.lang).toBe("hi-IN");
    expect(spokenUtterance.voice).toBe(mockHindiVoice);

    // Stop speaking button appears and calls speechSynthesis.cancel()
    const stopBtn = screen.getByRole("button", { name: "Stop speaking" });
    await user.click(stopBtn);
    expect(cancelMock).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Listen to response" })).toBeInTheDocument();
  });

  it("deduplicates interim, cumulative, and repeated speech recognition results for en-IN and hi-IN", async () => {
    const user = userEvent.setup();
    const instances: Array<{
      lang: string;
      interimResults: boolean;
      onstart: (() => void) | null;
      onend: (() => void) | null;
      onresult: ((e: { resultIndex?: number; results: unknown }) => void) | null;
      onerror: ((e: { error: string }) => void) | null;
      start: () => void;
      stop: () => void;
      abort: () => void;
    }> = [];

    class MockSpeechRecognition {
      lang = "en-IN";
      interimResults = false;
      continuous = false;
      maxAlternatives = 1;
      onstart: (() => void) | null = null;
      onend: (() => void) | null = null;
      onresult: ((e: { resultIndex?: number; results: unknown }) => void) | null = null;
      onerror: ((e: { error: string }) => void) | null = null;
      start = vi.fn(() => {
        this.onstart?.();
      });
      stop = vi.fn(() => {
        this.onend?.();
      });
      abort = vi.fn();
      constructor() {
        instances.push(this);
      }
    }

    (window as unknown as Record<string, unknown>).SpeechRecognition =
      MockSpeechRecognition;

    globalThis.fetch = wrapFetchForChatTests(
      vi.fn().mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
    );

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    const input = screen.getByLabelText("Chat message") as HTMLInputElement;

    // 1. English (en-IN): multiple interim results -> final result -> duplicate final event -> onend
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    const recEn = instances[0]!;
    expect(recEn.lang).toBe("en-IN");
    expect(recEn.interimResults).toBe(true);

    const interimPartials = [
      "Find",
      "Find the",
      "Find the veget",
      "Find the vegetable",
      "Find the vegetable restaurants",
      "Find the vegetable restaurants in Hyderabad",
    ];
    for (const partial of interimPartials) {
      act(() => {
        recEn.onresult?.({
          resultIndex: 0,
          results: {
            length: 1,
            0: { isFinal: false, length: 1, 0: { transcript: partial } },
          },
        });
      });
      // Interim text is displayed in the listening banner, never inserted into the editable input
      expect(input.value).toBe("");
      expect(screen.getByRole("status")).toHaveTextContent(partial);
    }

    // Final result arrives for the sentence
    act(() => {
      recEn.onresult?.({
        resultIndex: 0,
        results: {
          length: 1,
          0: {
            isFinal: true,
            length: 1,
            0: { transcript: "Find the vegetarian restaurants in Hyderabad." },
          },
        },
      });
    });
    expect(input.value).toBe("Find the vegetarian restaurants in Hyderabad.");

    // Repeated cumulative onresult + onend must not duplicate
    act(() => {
      recEn.onresult?.({
        resultIndex: 0,
        results: {
          length: 1,
          0: {
            isFinal: true,
            length: 1,
            0: { transcript: "Find the vegetarian restaurants in Hyderabad." },
          },
        },
      });
      recEn.onend?.();
    });
    expect(input.value).toBe("Find the vegetarian restaurants in Hyderabad.");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();

    // 2. Recognition ending with only interim results leaves input untouched
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    const recInterimOnly = instances[1]!;
    act(() => {
      recInterimOnly.onresult?.({
        resultIndex: 0,
        results: {
          length: 1,
          0: { isFinal: false, length: 1, 0: { transcript: "partial noise" } },
        },
      });
      recInterimOnly.onend?.();
    });
    expect(input.value).toBe("Find the vegetarian restaurants in Hyderabad.");

    // 3. Hindi (hi-IN): preserves user-typed prefix and handles multiple distinct cumulative segments
    await user.clear(input);
    await user.type(input, "कृपया:");
    await user.selectOptions(screen.getByLabelText("Voice language"), "hi-IN");
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    const recHi = instances[2]!;
    expect(recHi.lang).toBe("hi-IN");

    act(() => {
      recHi.onresult?.({
        resultIndex: 0,
        results: {
          length: 1,
          0: { isFinal: true, length: 1, 0: { transcript: "शाकाहारी रेस्तरां दिखाओ।" } },
        },
      });
      recHi.onresult?.({
        resultIndex: 1,
        results: {
          length: 2,
          0: { isFinal: true, length: 1, 0: { transcript: "शाकाहारी रेस्तरां दिखाओ।" } },
          1: { isFinal: true, length: 1, 0: { transcript: "बजट 500 रुपये।" } },
        },
      });
      recHi.onend?.();
    });

    expect(input.value).toBe("कृपया: शाकाहारी रेस्तरां दिखाओ। बजट 500 रुपये।");

    delete (window as unknown as Record<string, unknown>).SpeechRecognition;
  });

  it("sends authoritative response_language when switching HI <-> EN across voice and typed turns", async () => {
    const user = userEvent.setup();
    const instances: Array<{
      lang: string;
      onstart: (() => void) | null;
      onend: (() => void) | null;
      onresult: ((e: { results: unknown }) => void) | null;
      onerror: ((e: { error: string }) => void) | null;
      start: () => void;
      stop: () => void;
      abort: () => void;
    }> = [];

    class MockSpeechRecognition {
      lang = "en-IN";
      interimResults = false;
      continuous = false;
      maxAlternatives = 1;
      onstart: (() => void) | null = null;
      onend: (() => void) | null = null;
      onresult: ((e: { results: unknown }) => void) | null = null;
      onerror: ((e: { error: string }) => void) | null = null;
      start = vi.fn(() => {
        this.onstart?.();
      });
      stop = vi.fn(() => {
        this.onend?.();
      });
      abort = vi.fn();
      constructor() {
        instances.push(this);
      }
    }
    (window as unknown as Record<string, unknown>).SpeechRecognition =
      MockSpeechRecognition;

    const sentPayloads: Array<{ message: string; response_language?: string | null }> = [];
    const baseFetch = wrapFetchForChatTests(
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify(SAMPLE_PROFILE), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
        .mockResolvedValueOnce(
          makeSseResponse([
            'event: message\ndata: {"reply":"यहाँ हैदराबाद के रेस्तरां हैं।"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-lang","reply":"यहाँ हैदराबाद के रेस्तरां हैं।","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
          ])
        )
        .mockResolvedValueOnce(
          makeSseResponse([
            'event: message\ndata: {"reply":"Here are the restaurants in Hyderabad."}\n\n',
            'event: done\ndata: {"conversation_id":"conv-lang","reply":"Here are the restaurants in Hyderabad.","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
          ])
        )
        .mockResolvedValueOnce(
          makeSseResponse([
            'event: message\ndata: {"reply":"मेन्यू यहाँ है।"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-lang","reply":"मेन्यू यहाँ है।","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[]}\n\n',
          ])
        )
    );

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/chat/stream") && typeof init?.body === "string") {
        sentPayloads.push(JSON.parse(init.body) as { message: string; response_language?: string | null });
      }
      return baseFetch(input, init);
    }) as typeof fetch;

    render(<App />);
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    // 1. HI voice turn
    await user.selectOptions(screen.getByLabelText("Voice language"), "hi-IN");
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    act(() => {
      instances[0]!.onresult?.({
        results: {
          length: 1,
          0: { isFinal: true, length: 1, 0: { transcript: "हैदराबाद के रेस्तरां दिखाओ" } },
        },
      });
      instances[0]!.onend?.();
    });
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("यहाँ हैदराबाद के रेस्तरां हैं।")).toBeInTheDocument();

    // 2. Switch HI -> EN and speak in English
    await user.selectOptions(screen.getByLabelText("Voice language"), "en-IN");
    await user.click(screen.getByRole("button", { name: "Start voice input" }));
    expect(instances[1]!.lang).toBe("en-IN");
    act(() => {
      instances[1]!.onresult?.({
        results: {
          length: 1,
          0: {
            isFinal: true,
            length: 1,
            0: { transcript: "Send me the list of restaurants that are in Hyderabad." },
          },
        },
      });
      instances[1]!.onend?.();
    });
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Here are the restaurants in Hyderabad.")).toBeInTheDocument();

    // 3. Switch EN -> HI and send typed message
    await user.selectOptions(screen.getByLabelText("Voice language"), "hi-IN");
    await user.type(screen.getByLabelText("Chat message"), "Show menu");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("मेन्यू यहाँ है।")).toBeInTheDocument();

    expect(sentPayloads.map((p) => p.response_language)).toEqual([
      "hi-IN",
      "en-IN",
      "hi-IN",
    ]);

    delete (window as unknown as Record<string, unknown>).SpeechRecognition;
  });
});

describe("ChatPanel turn-based chat scrolling", () => {
  it("positions new user questions near the top and never jumps to bottom during streaming, completion, or manual scrolling", async () => {
    const user = userEvent.setup();
    const onSendMessage = vi.fn();

    const baseProps = {
      profile: {
        ...SAMPLE_PROFILE,
        full_name: null,
      },
      messages: [
        { id: "m1", role: "user" as const, content: "Show restaurants" },
        { id: "m2", role: "assistant" as const, content: "1. Spice House\n2. Royal Corner" },
      ],
      isStreaming: false,
      streamingTools: [],
      streamingPreview: null,
      streamingReply: null,
      chatError: null,
      deliveryAddress: "",
      onDeliveryAddressChange: vi.fn(),
      onSendMessage,
      onCancelStream: vi.fn(),
      onOpenSetup: vi.fn(),
    };

    const { rerender } = render(<ChatPanel {...baseProps} />);
    const container = screen.getByLabelText("Chat messages");

    let scrollTopVal = 400;
    Object.defineProperty(container, "scrollTop", {
      configurable: true,
      get: () => scrollTopVal,
      set: (v: number) => {
        scrollTopVal = v;
      },
    });
    container.getBoundingClientRect = () =>
      ({ top: 100, bottom: 600, height: 500, left: 0, right: 600, width: 600, x: 0, y: 100, toJSON: () => ({}) }) as DOMRect;

    const scrollToSpy = vi.fn((opts: ScrollToOptions) => {
      if (typeof opts?.top === "number") {
        scrollTopVal = opts.top;
      }
    });
    container.scrollTo = scrollToSpy as unknown as typeof container.scrollTo;

    // 1. User submits first new question -> scroll positions that question near top
    await user.type(screen.getByLabelText("Chat message"), "Show menu of R004");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(onSendMessage).toHaveBeenCalledWith("Show menu of R004");

    const m3List = [
      ...baseProps.messages,
      { id: "m3", role: "user" as const, content: "Show menu of R004" },
    ];
    rerender(<ChatPanel {...baseProps} messages={m3List} isStreaming={true} />);

    const m3Wrapper = screen.getByText("Show menu of R004").closest("div.flex.flex-col") as HTMLElement;
    m3Wrapper.getBoundingClientRect = () =>
      ({ top: 616, bottom: 656, height: 40, left: 0, right: 500, width: 500, x: 0, y: 616, toJSON: () => ({}) }) as DOMRect;

    // Re-trigger with mocked rect by submitting a clean turn or verifying on next turn:
    // Note: first rerender already computed targetTop from jsdom default rect (0),
    // so let's verify exact positioning on a second turn with known rect!
    scrollToSpy.mockClear();

    // 2. Long streaming tokens arrive -> MUST NOT scroll to bottom or re-scroll
    rerender(
      <ChatPanel
        {...baseProps}
        messages={m3List}
        isStreaming={true}
        streamingReply={"Here is the menu:\n" + "Dish line\n".repeat(30)}
      />
    );
    expect(scrollToSpy).not.toHaveBeenCalled();

    // 3. Completed long response -> MUST NOT jump to bottom
    const m4List = [
      ...m3List,
      { id: "m4", role: "assistant" as const, content: "Here is the menu:\n" + "Dish line\n".repeat(30) },
    ];
    rerender(<ChatPanel {...baseProps} messages={m4List} isStreaming={false} streamingReply={null} />);
    expect(scrollToSpy).not.toHaveBeenCalled();

    // 4. Manual scroll down/up is never overridden
    scrollTopVal = 1200;
    rerender(<ChatPanel {...baseProps} messages={m4List} isStreaming={false} />);
    expect(scrollToSpy).not.toHaveBeenCalled();
    expect(scrollTopVal).toBe(1200);

    // 5. User submits a second question -> repositions viewport to the second turn's top
    await user.type(screen.getByLabelText("Chat message"), "Add paneer tikka");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(onSendMessage).toHaveBeenCalledWith("Add paneer tikka");

    const origGetBCR = HTMLElement.prototype.getBoundingClientRect;
    HTMLElement.prototype.getBoundingClientRect = function () {
      if (this.textContent?.includes("Add paneer tikka") && this.classList.contains("flex-col")) {
        return { top: 816, bottom: 856, height: 40, left: 0, right: 500, width: 500, x: 0, y: 816, toJSON: () => ({}) } as DOMRect;
      }
      return origGetBCR.call(this);
    };

    try {
      const m5List = [
        ...m4List,
        { id: "m5", role: "user" as const, content: "Add paneer tikka" },
      ];
      rerender(<ChatPanel {...baseProps} messages={m5List} isStreaming={true} />);
      // targetTop = 1200 + (816 - 100) - 16 = 1900
      expect(scrollToSpy).toHaveBeenCalledTimes(1);
      expect(scrollToSpy).toHaveBeenCalledWith({ top: 1900, behavior: "auto" });
    } finally {
      HTMLElement.prototype.getBoundingClientRect = origGetBCR;
    }
  });
});
