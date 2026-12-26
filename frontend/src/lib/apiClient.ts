import type {
  AddToCartRequest,
  AuthSessionResponse,
  CancelOrderRequest,
  CartResponse,
  ChatRequest,
  ChatResponse,
  ChatStreamEvent,
  EvalTokenRequest,
  EvalTokenResponse,
  LoginRequest,
  MenuResponse,
  OrderPreviewResponse,
  OrderResponse,
  PlaceOrderRequest,
  PreviewOrderRequest,
  RegisterRequest,
  RestaurantResponse,
  TokenRevokeResponse,
  UpdateCartItemRequest,
  UpdateProfileRequest,
  UserProfileResponse,
} from "../types/api";

const SESSION_TOKEN_KEY = "twiggy_genie_session_token";
let memoryTokenFallback: string | null = null;

export class ApiClientError extends Error {
  readonly status: number;
  readonly detail: unknown;
  readonly isAuthError: boolean;

  constructor(
    message: string,
    status: number,
    detail?: unknown,
    isAuthError = false
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.detail = detail;
    this.isAuthError = isAuthError;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  const raw = typeof configured === "string" && configured.trim() ? configured.trim() : "/api";
  const trimmed = raw.replace(/\/+$/, "");
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const parsed = new URL(trimmed);
      if (!parsed.pathname || parsed.pathname === "/") {
        return `${trimmed}/api`;
      }
    } catch {
      // Fall back to trimmed value if URL parsing fails.
    }
  }
  return trimmed;
}

export function getAuthToken(): string | null {
  try {
    const stored = window.sessionStorage.getItem(SESSION_TOKEN_KEY);
    return stored && stored.trim() ? stored.trim() : memoryTokenFallback;
  } catch {
    return memoryTokenFallback;
  }
}

export function setAuthToken(token: string): void {
  const cleaned = token.trim();
  memoryTokenFallback = cleaned || null;
  try {
    if (cleaned) {
      window.sessionStorage.setItem(SESSION_TOKEN_KEY, cleaned);
    } else {
      window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
    }
  } catch {
    // Ignore storage errors in restricted contexts; memory fallback remains active.
  }
}

export function clearAuthToken(): void {
  memoryTokenFallback = null;
  try {
    window.sessionStorage.removeItem(SESSION_TOKEN_KEY);
  } catch {
    // Ignore storage errors.
  }
}

function extractErrorMessage(
  status: number,
  body: unknown,
  requiresAuth = true
): string {
  if (status === 401 && requiresAuth) {
    return "Your session has expired. Please sign in again.";
  }
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const messages = detail
        .map((item) =>
          item && typeof item === "object" && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : ""
        )
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join("; ");
      }
    }
  }
  if (status === 401) {
    return "Incorrect email or password. Please try again.";
  }
  if (status === 503) {
    return "Service temporarily unavailable.";
  }
  return `Request failed with status ${status}.`;
}

async function parseErrorResponse(
  response: Response,
  requiresAuth = true
): Promise<ApiClientError> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const message = extractErrorMessage(response.status, body, requiresAuth);
  return new ApiClientError(
    message,
    response.status,
    body,
    requiresAuth && response.status === 401
  );
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  body?: unknown;
  requiresAuth?: boolean;
  signal?: AbortSignal;
}

async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, requiresAuth = true, signal } = options;
  const headers: Record<string, string> = {
    Accept: "application/json",
  };

  if (requiresAuth) {
    const token = getAuthToken();
    if (!token) {
      throw new ApiClientError("Authentication token is required.", 401, undefined, true);
    }
    headers.Authorization = `Bearer ${token}`;
  }

  let encodedBody: string | undefined;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    encodedBody = JSON.stringify(body);
  }

  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    method,
    headers,
    body: encodedBody,
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response, requiresAuth);
  }

  return (await response.json()) as T;
}

// --- Auth API ---

export async function createEvalToken(
  payload: EvalTokenRequest,
  signal?: AbortSignal
): Promise<EvalTokenResponse> {
  const result = await requestJson<EvalTokenResponse>("/eval/token", {
    method: "POST",
    body: payload,
    requiresAuth: false,
    signal,
  });
  setAuthToken(result.token);
  return result;
}

export async function registerUser(
  payload: RegisterRequest,
  signal?: AbortSignal
): Promise<UserProfileResponse> {
  const result = await requestJson<AuthSessionResponse>("/auth/register", {
    method: "POST",
    body: payload,
    requiresAuth: false,
    signal,
  });
  setAuthToken(result.token);
  return result.user;
}

export async function loginUser(
  payload: LoginRequest,
  signal?: AbortSignal
): Promise<UserProfileResponse> {
  const result = await requestJson<AuthSessionResponse>("/auth/login", {
    method: "POST",
    body: payload,
    requiresAuth: false,
    signal,
  });
  setAuthToken(result.token);
  return result.user;
}

export function getMe(signal?: AbortSignal): Promise<UserProfileResponse> {
  return requestJson<UserProfileResponse>("/auth/me", { signal });
}

export function updateProfile(
  payload: UpdateProfileRequest,
  signal?: AbortSignal
): Promise<UserProfileResponse> {
  const bodyPayload = Object.fromEntries(
    Object.entries(payload).filter(([, value]) => value !== undefined)
  );
  return requestJson<UserProfileResponse>("/auth/me", {
    method: "PATCH",
    body: bodyPayload,
    signal,
  });
}

export async function revokeToken(signal?: AbortSignal): Promise<TokenRevokeResponse> {
  try {
    return await requestJson<TokenRevokeResponse>("/auth/revoke", {
      method: "POST",
      signal,
    });
  } finally {
    clearAuthToken();
  }
}

// --- Catalog API ---

export interface SearchRestaurantsParams {
  city?: string;
  cuisine?: string;
  query?: string;
  min_rating?: number;
  max_price_band?: number;
  max_dish_price?: number;
  max_spice?: number;
  max_eta_minutes?: number;
  open_only?: boolean;
}

export function searchRestaurants(
  params: SearchRestaurantsParams = {},
  signal?: AbortSignal
): Promise<RestaurantResponse> {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") {
      qs.set(k, String(v));
    }
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<RestaurantResponse>(`/restaurants${suffix}`, { signal });
}

export function getMenu(restaurantId: string, signal?: AbortSignal): Promise<MenuResponse> {
  return requestJson<MenuResponse>(`/restaurants/${encodeURIComponent(restaurantId)}/menu`, {
    signal,
  });
}

// --- Cart & Orders API ---

export function getCart(signal?: AbortSignal): Promise<CartResponse> {
  return requestJson<CartResponse>("/cart", { signal });
}

export function addToCart(payload: AddToCartRequest, signal?: AbortSignal): Promise<CartResponse> {
  return requestJson<CartResponse>("/cart/items", {
    method: "POST",
    body: payload,
    signal,
  });
}

export function updateCartItem(
  dishId: string,
  payload: UpdateCartItemRequest,
  signal?: AbortSignal
): Promise<CartResponse> {
  return requestJson<CartResponse>(`/cart/items/${encodeURIComponent(dishId)}`, {
    method: "PATCH",
    body: payload,
    signal,
  });
}

export function removeCartItem(dishId: string, signal?: AbortSignal): Promise<CartResponse> {
  return requestJson<CartResponse>(`/cart/items/${encodeURIComponent(dishId)}`, {
    method: "DELETE",
    signal,
  });
}

export function clearCart(signal?: AbortSignal): Promise<CartResponse> {
  return requestJson<CartResponse>("/cart", { method: "DELETE", signal });
}

export function previewOrder(
  payload: PreviewOrderRequest = {},
  signal?: AbortSignal
): Promise<OrderPreviewResponse> {
  return requestJson<OrderPreviewResponse>("/orders/preview", {
    method: "POST",
    body: payload,
    signal,
  });
}

export function placeOrder(
  payload: PlaceOrderRequest,
  signal?: AbortSignal
): Promise<OrderResponse> {
  return requestJson<OrderResponse>("/orders", {
    method: "POST",
    body: payload,
    signal,
  });
}

export function listOrders(signal?: AbortSignal): Promise<OrderResponse[]> {
  return requestJson<OrderResponse[]>("/orders", { signal });
}

export function trackOrder(orderId: string, signal?: AbortSignal): Promise<OrderResponse> {
  return requestJson<OrderResponse>(`/orders/${encodeURIComponent(orderId)}`, { signal });
}

export function cancelOrder(
  orderId: string,
  payload: CancelOrderRequest = {},
  signal?: AbortSignal
): Promise<OrderResponse> {
  return requestJson<OrderResponse>(`/orders/${encodeURIComponent(orderId)}/cancel`, {
    method: "POST",
    body: payload,
    signal,
  });
}

// --- Chat & SSE Streaming ---

export function sendChat(payload: ChatRequest, signal?: AbortSignal): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/chat", {
    method: "POST",
    body: payload,
    signal,
  });
}

const KNOWN_SSE_EVENTS = new Set([
  "tool_start",
  "tool_result",
  "preview",
  "message",
  "done",
  "error",
]);

function parseSseFrame(rawFrame: string): ChatStreamEvent | null {
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of rawFrame.split("\n")) {
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice("event:".length).trim() || "message";
    } else if (line.startsWith("data:")) {
      // Per SSE spec, strip at most one leading space after 'data:'.
      const rawVal = line.slice("data:".length);
      dataLines.push(rawVal.startsWith(" ") ? rawVal.slice(1) : rawVal);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  const joined = dataLines.join("\n");
  let parsed: unknown;
  try {
    parsed = JSON.parse(joined);
  } catch {
    return {
      event: "error",
      data: {
        code: "MALFORMED_SSE_DATA",
        message: "Received malformed event payload from server.",
      },
    };
  }

  if (KNOWN_SSE_EVENTS.has(eventName)) {
    return {
      event: eventName,
      data: parsed,
    } as ChatStreamEvent;
  }

  return {
    event: "unknown",
    rawEvent: eventName,
    data: parsed,
  };
}

export async function streamChat(
  payload: ChatRequest,
  onEvent: (event: ChatStreamEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const token = getAuthToken();
  if (!token) {
    throw new ApiClientError("Authentication token is required.", 401, undefined, true);
  }

  const response = await fetch(`${getApiBaseUrl()}/chat/stream`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    throw await parseErrorResponse(response, true);
  }

  if (!response.body) {
    throw new ApiClientError("Streaming response body is unavailable.", 500);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedTerminal = false;

  const emitFrame = (frame: string) => {
    const parsed = parseSseFrame(frame);
    if (!parsed) {
      return;
    }
    if (parsed.event === "done" || parsed.event === "error") {
      receivedTerminal = true;
    }
    onEvent(parsed);
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      // Normalize CRLF/CR without splitting a '\r' | '\n' pair across chunk boundaries.
      const hasTrailingCr = buffer.endsWith("\r");
      const safeHead = hasTrailingCr ? buffer.slice(0, -1) : buffer;
      buffer =
        safeHead.replace(/\r\n/g, "\n").replace(/\r/g, "\n") + (hasTrailingCr ? "\r" : "");

      let sepIdx = buffer.indexOf("\n\n");
      while (sepIdx !== -1) {
        const frame = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        emitFrame(frame);
        sepIdx = buffer.indexOf("\n\n");
      }
    }

    buffer += decoder.decode().replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    if (buffer.trim()) {
      for (const trailing of buffer.split("\n\n")) {
        if (trailing.trim()) {
          emitFrame(trailing);
        }
      }
    }

    if (!receivedTerminal && !signal?.aborted) {
      onEvent({
        event: "error",
        data: {
          code: "STREAM_TERMINATED",
          message: "Stream ended unexpectedly before completion.",
        },
      });
    }
  } finally {
    try {
      await reader.cancel();
    } catch {
      // Ignore cancel errors on already closed streams.
    }
  }
}
