import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatStreamEvent } from "../types/api";
import {
  clearAuthToken,
  createEvalToken,
  getApiBaseUrl,
  getAuthToken,
  getMe,
  loginUser,
  registerUser,
  revokeToken,
  searchRestaurants,
  sendChat,
  setAuthToken,
  streamChat,
  updateProfile,
} from "./apiClient";

function makeStreamResponse(chunks: Uint8Array[], status = 200): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("apiClient", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("stores, retrieves, and revokes session tokens safely", async () => {
    expect(getAuthToken()).toBeNull();
    setAuthToken("  tok-123  ");
    expect(getAuthToken()).toBe("tok-123");

    const fetchMock = vi.fn().mockResolvedValueOnce(
      new Response(JSON.stringify({ revoked: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    globalThis.fetch = fetchMock;

    const res = await revokeToken();
    expect(res.revoked).toBe(true);
    expect(getAuthToken()).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/auth/revoke",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ Authorization: "Bearer tok-123" }),
      })
    );
  });

  it("rejects authenticated calls when token is missing without calling fetch", async () => {
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock;

    await expect(getMe()).rejects.toMatchObject({
      name: "ApiClientError",
      status: 401,
      isAuthError: true,
    });
    await expect(streamChat({ message: "hi" }, () => {})).rejects.toMatchObject({
      status: 401,
      isAuthError: true,
    });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("handles createEvalToken, Authorization header, and JSON requests", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "eval-tok-999" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            city: "Bengaluru",
            used_city_fallback: true,
            total: 1,
            restaurants: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            conversation_id: "c1",
            reply: "Hello!",
            pending_preview: null,
            order_id: null,
            order_status: null,
            tool_calls_executed: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );
    globalThis.fetch = fetchMock;

    const tokRes = await createEvalToken({ diet: "veg", city: "Bengaluru" });
    expect(tokRes.token).toBe("eval-tok-999");
    expect(getAuthToken()).toBe("eval-tok-999");

    const restRes = await searchRestaurants({ city: "Bengaluru", open_only: true });
    expect(restRes.total).toBe(1);
    expect(fetchMock.mock.calls[1]?.[0]).toBe("/api/restaurants?city=Bengaluru&open_only=true");
    expect(fetchMock.mock.calls[1]?.[1]).toMatchObject({
      headers: expect.objectContaining({ Authorization: "Bearer eval-tok-999" }),
    });

    const chatRes = await sendChat({ message: "Hi" });
    expect(chatRes.reply).toBe("Hello!");
  });

  it("maps HTTP 401, 422, and 503 responses to ApiClientError", async () => {
    setAuthToken("tok-abc");
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 }))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ detail: [{ loc: ["body", "message"], msg: "Field required" }] }),
          { status: 422 }
        )
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Model unavailable" }), { status: 503 })
      );
    globalThis.fetch = fetchMock;

    await expect(getMe()).rejects.toMatchObject({ status: 401, isAuthError: true });
    await expect(sendChat({ message: "" })).rejects.toMatchObject({
      status: 422,
      message: "Field required",
    });
    await expect(sendChat({ message: "hi" })).rejects.toMatchObject({
      status: 503,
      message: "Model unavailable",
    });
  });

  it("parses split SSE chunks, UTF-8 multibyte splits, CRLF, multiline data, and multiple events", async () => {
    setAuthToken("tok-sse");
    const enc = new TextEncoder();

    const frame1 = "event: tool_start\r\ndata: {\"tool_name\":\"search_restaurants\",\"arguments\":{}}\r\n\r\n";
    const frame2 =
      "event: tool_result\r\ndata: {\"tool_name\":\"search_restaurants\",\"is_error\":false,\"error_code\":null}\r\n\r\n";
    // Multiline data + UTF-8 rupee symbol '₹' (3 bytes: 0xE2 0x82 0xB9)
    const frame3 =
      "event: message\r\ndata: {\"conversation_id\":\"c1\",\r\ndata: \"reply\":\"Total ₹250\"}\r\n\r\n";
    const frame4 =
      "event: done\ndata: {\"conversation_id\":\"c1\",\"reply\":\"Total ₹250\",\"pending_preview\":null,\"order_id\":null,\"order_status\":null,\"tool_calls_executed\":[]}\n\n";

    // Combine frame1 + frame2 in one chunk, then split frame3 right inside the UTF-8 rupee symbol
    const b12 = enc.encode(frame1 + frame2);
    const b3 = enc.encode(frame3);
    const rupeePos = frame3.indexOf("₹");
    const prefixByteLen = enc.encode(frame3.slice(0, rupeePos)).length;
    const b3Part1 = b3.slice(0, prefixByteLen + 1); // splits 3-byte UTF-8 char
    const b3Part2 = b3.slice(prefixByteLen + 1);
    const b4 = enc.encode(frame4);

    globalThis.fetch = vi.fn().mockResolvedValueOnce(makeStreamResponse([b12, b3Part1, b3Part2, b4]));

    const events: ChatStreamEvent[] = [];
    await streamChat({ message: "Search" }, (ev) => events.push(ev));

    expect(events.map((e) => e.event)).toEqual(["tool_start", "tool_result", "message", "done"]);
    expect(events[2]).toEqual({
      event: "message",
      data: { conversation_id: "c1", reply: "Total ₹250" },
    });
  });

  it("handles malformed JSON, unexpected event names, and server error events safely", async () => {
    setAuthToken("tok-sse");
    const enc = new TextEncoder();
    const payload =
      "event: custom_ping\ndata: {\"ok\":true}\n\n" +
      "event: message\ndata: {not-valid-json\n\n" +
      "event: error\ndata: {\"code\":\"AGENT_UNAVAILABLE\",\"message\":\"Try again\"}\n\n";

    globalThis.fetch = vi.fn().mockResolvedValueOnce(makeStreamResponse([enc.encode(payload)]));

    const events: ChatStreamEvent[] = [];
    await streamChat({ message: "Hi" }, (ev) => events.push(ev));

    expect(events[0]).toEqual({ event: "unknown", rawEvent: "custom_ping", data: { ok: true } });
    expect(events[1]).toEqual({
      event: "error",
      data: {
        code: "MALFORMED_SSE_DATA",
        message: "Received malformed event payload from server.",
      },
    });
    expect(events[2]).toEqual({
      event: "error",
      data: { code: "AGENT_UNAVAILABLE", message: "Try again" },
    });
  });

  it("emits STREAM_TERMINATED when stream closes without done/error and propagates aborts", async () => {
    setAuthToken("tok-sse");
    const enc = new TextEncoder();

    // 1. Unexpected EOF without done or error
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(
        makeStreamResponse([enc.encode("event: tool_start\ndata: {\"tool_name\":\"view_cart\",\"arguments\":{}}\n\n")])
      );
    const events: ChatStreamEvent[] = [];
    await streamChat({ message: "Cart" }, (ev) => events.push(ev));
    expect(events.map((e) => e.event)).toEqual(["tool_start", "error"]);
    expect(events[1]).toEqual({
      event: "error",
      data: {
        code: "STREAM_TERMINATED",
        message: "Stream ended unexpectedly before completion.",
      },
    });

    // 2. AbortController cancels request cleanly
    const controller = new AbortController();
    globalThis.fetch = vi.fn().mockImplementationOnce((_url, init?: RequestInit) => {
      return new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });

    const promise = streamChat({ message: "Abort" }, () => {}, controller.signal);
    controller.abort();
    await expect(promise).rejects.toThrow();
  });

  it("normalizes VITE_API_BASE_URL for local dev and cross-origin deployments", async () => {
    try {
      vi.stubEnv("VITE_API_BASE_URL", "");
      expect(getApiBaseUrl()).toBe("/api");

      vi.stubEnv("VITE_API_BASE_URL", "/api");
      expect(getApiBaseUrl()).toBe("/api");

      vi.stubEnv("VITE_API_BASE_URL", "/api/");
      expect(getApiBaseUrl()).toBe("/api");

      vi.stubEnv("VITE_API_BASE_URL", "https://example.com/api");
      expect(getApiBaseUrl()).toBe("https://example.com/api");

      vi.stubEnv("VITE_API_BASE_URL", "https://example.com/api/");
      expect(getApiBaseUrl()).toBe("https://example.com/api");

      vi.stubEnv("VITE_API_BASE_URL", "https://example.com");
      expect(getApiBaseUrl()).toBe("https://example.com/api");

      vi.stubEnv("VITE_API_BASE_URL", "https://example.com/");
      expect(getApiBaseUrl()).toBe("https://example.com/api");

      const fetchMock = vi.fn().mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "tok-123" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
      vi.stubGlobal("fetch", fetchMock);
      await createEvalToken({ diet: "veg", allergens: [], city: "Hyderabad" });
      expect(fetchMock).toHaveBeenCalledWith(
        "https://example.com/api/eval/token",
        expect.objectContaining({ method: "POST" })
      );
    } finally {
      vi.unstubAllGlobals();
      vi.unstubAllEnvs();
    }
  });

  it("registers and logs in web users without existing token and stores returned token", async () => {
    const sampleUser = {
      id: "u-web-1",
      is_eval: false,
      full_name: "Aarav Sharma",
      diet: "veg",
      allergens: ["peanut"],
      city: "Hyderabad",
      budget: 600,
      default_address: "10 Jubilee Hills, Hyderabad",
      created_at: "2026-12-27T00:00:00Z",
    };

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "reg-tok-123", user: sampleUser }), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "login-tok-456", user: sampleUser }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    vi.stubGlobal("fetch", fetchMock);

    try {
      const regUser = await registerUser({
        full_name: "Aarav Sharma",
        email: "student@example.com",
        password: "StrongPassword123!",
        diet: "veg",
        allergens: ["peanut"],
        city: "Hyderabad",
        budget: 600,
        default_address: "10 Jubilee Hills, Hyderabad",
      });
      expect(regUser).toEqual(sampleUser);
      expect(getAuthToken()).toBe("reg-tok-123");
      expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/auth/register");
      expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ method: "POST" });
      expect(
        (fetchMock.mock.calls[0]?.[1]?.headers as Record<string, string>).Authorization
      ).toBeUndefined();

      clearAuthToken();
      const loggedUser = await loginUser({
        email: "student@example.com",
        password: "StrongPassword123!",
      });
      expect(loggedUser).toEqual(sampleUser);
      expect(getAuthToken()).toBe("login-tok-456");
      expect(fetchMock.mock.calls[1]?.[0]).toBe("/api/auth/login");
      expect(fetchMock.mock.calls[1]?.[1]).toMatchObject({ method: "POST" });
      expect(
        (fetchMock.mock.calls[1]?.[1]?.headers as Record<string, string>).Authorization
      ).toBeUndefined();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("updates profile with Bearer token, sends only supplied fields, and maps 401/409/422 errors", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    try {
      // Missing token rejects without calling fetch
      await expect(updateProfile({ city: "Mumbai" })).rejects.toMatchObject({
        status: 401,
        isAuthError: true,
      });
      expect(fetchMock).not.toHaveBeenCalled();

      // Authenticated PATCH sends only supplied fields
      setAuthToken("web-tok-789");
      const updatedUser = {
        id: "u-web-1",
        is_eval: false,
        diet: "jain",
        allergens: ["dairy"],
        city: "Mumbai",
        budget: null,
        default_address: "42 Marine Drive",
        created_at: "2026-12-27T00:00:00Z",
      };
      fetchMock
        .mockResolvedValueOnce(
          new Response(JSON.stringify(updatedUser), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          })
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({ detail: "An account with this email already exists." }),
            { status: 409 }
          )
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ detail: "Invalid email or password." }), {
            status: 401,
          })
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({ detail: [{ loc: ["body", "budget"], msg: "Input should be greater than 0" }] }),
            { status: 422 }
          )
        );

      const res = await updateProfile({
        city: "Mumbai",
        budget: null,
        default_address: "42 Marine Drive",
        diet: undefined,
      });
      expect(res).toEqual(updatedUser);
      expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/auth/me");
      expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({
        method: "PATCH",
        headers: expect.objectContaining({ Authorization: "Bearer web-tok-789" }),
        body: JSON.stringify({
          city: "Mumbai",
          budget: null,
          default_address: "42 Marine Drive",
        }),
      });

      await expect(
        registerUser({
          full_name: "Aarav Sharma",
          email: "student@example.com",
          password: "StrongPassword123!",
          city: "Pune",
        })
      ).rejects.toMatchObject({
        status: 409,
        isAuthError: false,
        message: "An account with this email already exists.",
      });

      await expect(
        loginUser({ email: "student@example.com", password: "WrongPassword!" })
      ).rejects.toMatchObject({
        status: 401,
        isAuthError: false,
        message: "Invalid email or password.",
      });

      await expect(updateProfile({ budget: 0 })).rejects.toMatchObject({
        status: 422,
        isAuthError: false,
        message: "Input should be greater than 0",
      });
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
