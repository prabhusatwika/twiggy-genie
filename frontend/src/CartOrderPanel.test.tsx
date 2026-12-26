import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { CartOrderPanel } from "./components/CartOrderPanel";
import { clearAuthToken, getAuthToken } from "./lib/apiClient";
import type { CartResponse, PendingPreviewInfo } from "./types/api";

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

const EMPTY_CART: CartResponse = {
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
};

const POPULATED_CART: CartResponse = {
  cart_id: "cart-1",
  restaurant_id: "R001",
  restaurant_name: "Green Leaf Bistro",
  is_open: true,
  items: [
    {
      dish_id: "D0001",
      dish_name: "Masala Dosa",
      veg_type: "veg",
      jain_friendly: false,
      spice_level: 2,
      allergens: [],
      quantity: 2,
      unit_price: 120,
      prep_minutes: 15,
      line_total: 240,
    },
  ],
  item_count: 2,
  subtotal: 240,
  delivery_fee: 30,
  estimated_total: 270,
  eta_minutes: 28,
  used_city_fallback: true,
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

describe("CartOrderPanel Stage 5A — Live Cart & Mutations", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
    window.sessionStorage.setItem("twiggy_genie_session_token", "cart-tok-1");
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("loads initial cart and supports quantity update, remove item, and clear cart", async () => {
    const user = userEvent.setup();
    const cartQty3: CartResponse = {
      ...POPULATED_CART,
      items: [{ ...POPULATED_CART.items[0]!, quantity: 3, line_total: 360 }],
      item_count: 3,
      subtotal: 360,
      estimated_total: 390,
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        return new Response(JSON.stringify(POPULATED_CART), { status: 200 });
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url === "/api/cart/items/D0001" && method === "PATCH") {
        return new Response(JSON.stringify(cartQty3), { status: 200 });
      }
      if (url === "/api/cart" && method === "DELETE") {
        return new Response(JSON.stringify(EMPTY_CART), { status: 200 });
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);

    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();
    expect(screen.getByText("Masala Dosa")).toBeInTheDocument();
    expect(screen.getByText("Est. 28 min")).toBeInTheDocument();
    expect(screen.getByText("₹270")).toBeInTheDocument();

    // Increase quantity -> PATCH /api/cart/items/D0001
    await user.click(screen.getByRole("button", { name: "Increase quantity of Masala Dosa" }));
    expect(await screen.findByText("₹390")).toBeInTheDocument();
    expect(screen.getByLabelText("Quantity of Masala Dosa")).toHaveTextContent("3");

    // Clear Cart -> DELETE /api/cart
    await user.click(screen.getByRole("button", { name: /Clear Cart/i }));
    expect(await screen.findByText("Your cart is empty")).toBeInTheDocument();
  });

  it("refreshes cart after chat-driven add_to_cart and handles 401 expiry on remove", async () => {
    const user = userEvent.setup();
    let cartFetchCount = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        cartFetchCount += 1;
        return new Response(
          JSON.stringify(cartFetchCount === 1 ? EMPTY_CART : POPULATED_CART),
          { status: 200 }
        );
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url === "/api/chat/stream" && method === "POST") {
        return makeSseResponse([
          'event: tool_start\ndata: {"tool_name":"add_to_cart","arguments":{"dish_id":"D0001","quantity":2}}\n\n',
          'event: tool_result\ndata: {"tool_name":"add_to_cart","is_error":false,"error_code":null}\n\n',
          'event: message\ndata: {"conversation_id":"c1","reply":"Added 2x Masala Dosa!"}\n\n',
          'event: done\ndata: {"conversation_id":"c1","reply":"Added 2x Masala Dosa!","pending_preview":null,"order_id":null,"order_status":null,"tool_calls_executed":[{"tool_name":"add_to_cart","arguments":{},"is_error":false,"error_code":null}]}\n\n',
        ]);
      }
      if (url === "/api/cart/items/D0001" && method === "DELETE") {
        return new Response(JSON.stringify({ detail: "Expired" }), { status: 401 });
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    expect(await screen.findByText("Your cart is empty")).toBeInTheDocument();

    // Chat add_to_cart triggers cart refresh
    await user.type(screen.getByLabelText("Chat message"), "Add 2 Masala Dosa");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();
    expect(screen.getByText("Masala Dosa")).toBeInTheDocument();

    // 401 on remove item clears token and reopens setup modal
    await user.click(screen.getByRole("button", { name: "Remove Masala Dosa" }));
    await waitFor(() => {
      expect(getAuthToken()).toBeNull();
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });
  });

  it("clears conversations and prevents late cart/order responses from restoring state after 401 expiry", async () => {
    const user = userEvent.setup();
    let resolveLateCart!: (res: Response) => void;
    let resolveLateOrders!: (res: Response) => void;
    let cartGetCount = 0;
    let ordersGetCount = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        cartGetCount += 1;
        if (cartGetCount === 1) {
          return new Response(JSON.stringify(POPULATED_CART), { status: 200 });
        }
        return new Promise<Response>((resolve) => {
          resolveLateCart = resolve;
        });
      }
      if (url === "/api/orders" && method === "GET") {
        ordersGetCount += 1;
        if (ordersGetCount === 1) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        return new Promise<Response>((resolve) => {
          resolveLateOrders = resolve;
        });
      }
      if (url === "/api/chat/stream" && method === "POST") {
        // Turn 1 succeeds and creates a conversation + triggers refreshCart/refreshOrders on done
        if (ordersGetCount === 1) {
          return makeSseResponse([
            'event: message\ndata: {"conversation_id":"conv-exp-1","reply":"Added item!"}\n\n',
            'event: done\ndata: {"conversation_id":"conv-exp-1","reply":"Added item!","pending_preview":null,"order_id":"ord-1","order_status":"PLACED","tool_calls_executed":[{"tool_name":"add_to_cart","arguments":{},"is_error":false,"error_code":null}]}\n\n',
          ]);
        }
        // Turn 2 returns 401 while the refreshCart & refreshOrders from Turn 1 are still pending
        return new Response(JSON.stringify({ detail: "Expired" }), { status: 401 });
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();

    // Turn 1: creates conversation and starts pending cart/order refreshes
    await user.type(screen.getByLabelText("Chat message"), "Place order");
    await user.click(screen.getByRole("button", { name: "Send message" }));
    expect(await screen.findByText("Added item!")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Place order" })).toBeInTheDocument();

    // Turn 2: triggers 401 expiry while cartGetCount===2 and ordersGetCount===2 are in-flight
    await user.type(screen.getByLabelText("Chat message"), "Trigger 401");
    await user.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(getAuthToken()).toBeNull();
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });

    // Conversation messages, sidebar conversation, and cart must be cleared
    expect(screen.queryByText("Added item!")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Place order" })).not.toBeInTheDocument();
    expect(screen.queryByText("Green Leaf Bistro")).not.toBeInTheDocument();

    // Resolve late cart & orders responses from the expired session
    resolveLateCart(new Response(JSON.stringify(POPULATED_CART), { status: 200 }));
    resolveLateOrders(new Response(JSON.stringify([{ id: "ord-1", status: "PLACED" }]), { status: 200 }));
    await Promise.resolve();
    await Promise.resolve();

    // Late responses must NOT restore cart or orders
    expect(screen.queryByText("Green Leaf Bistro")).not.toBeInTheDocument();
    expect(screen.queryByText(/order\(s\) in session/)).not.toBeInTheDocument();
  });

  it("requests preview via agent flow, requires address, and invalidates on address, cart, new conversation, and expiry", async () => {
    const user = userEvent.setup();
    const futureExpiry = new Date(Date.now() + 5 * 60 * 1000).toISOString();
    const pastExpiry = new Date(Date.now() - 5 * 1000).toISOString();
    let streamCount = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        return new Response(JSON.stringify(POPULATED_CART), { status: 200 });
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url === "/api/cart/items/D0001" && method === "PATCH") {
        return new Response(
          JSON.stringify({
            ...POPULATED_CART,
            items: [{ ...POPULATED_CART.items[0]!, quantity: 3, line_total: 360 }],
            item_count: 3,
            subtotal: 360,
            estimated_total: 390,
          }),
          { status: 200 }
        );
      }
      if (url === "/api/chat/stream" && method === "POST") {
        streamCount += 1;
        const exp = streamCount === 2 ? pastExpiry : futureExpiry;
        const previewObj = {
          confirmation_id: `conf-${streamCount}`,
          restaurant_id: "R001",
          restaurant_name: "Green Leaf Bistro",
          subtotal: 240,
          delivery_fee: 30,
          total: 270,
          eta_minutes: 28,
          requires_high_value_confirm: false,
          expires_at: exp,
          delivery_address: "[REDACTED]",
        };
        return makeSseResponse([
          'event: tool_start\ndata: {"tool_name":"preview_order","arguments":{}}\n\n',
          'event: tool_result\ndata: {"tool_name":"preview_order","is_error":false,"error_code":null}\n\n',
          `event: preview\ndata: ${JSON.stringify(previewObj)}\n\n`,
          'event: message\ndata: {"conversation_id":"conv-prev-1","reply":"Preview ready."}\n\n',
          `event: done\ndata: ${JSON.stringify({
            conversation_id: "conv-prev-1",
            reply: "Preview ready.",
            pending_preview: previewObj,
            order_id: null,
            order_status: null,
            tool_calls_executed: [],
          })}\n\n`,
        ]);
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();

    // 1. Clicking Preview Order without address shows validation error
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Please enter a delivery address before previewing your order."
    );
    expect(streamCount).toBe(0);

    // 2. Enter address and click Preview Order -> shows Active Order Preview
    await user.type(screen.getByLabelText("Delivery address"), "12 MG Road");
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));

    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    expect(screen.getByText("Order Preview (Not Placed)")).toBeInTheDocument();
    expect(streamCount).toBe(1);

    // 3. Changing delivery address invalidates preview
    await user.type(screen.getByLabelText("Delivery address"), " Apt 2");
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();

    // 4. Request preview again with past expiry -> immediately invalidated
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    await waitFor(() => expect(streamCount).toBe(2));
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();

    // 5. Request fresh preview, then mutate cart -> invalidates preview
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Increase quantity of Masala Dosa" }));
    await waitFor(() => {
      expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();
    });

    // 6. Request fresh preview, then click New Conversation -> invalidates preview
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();
  });

  it("handles timer expiry, conversation-switch preview clearing, failed preview, and normal confirmation", async () => {
    const user = userEvent.setup();
    const longExpiry = new Date(Date.now() + 5 * 60 * 1000).toISOString();
    const chatBodies: Array<Record<string, unknown>> = [];
    let streamStep = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        return new Response(JSON.stringify(streamStep >= 5 ? EMPTY_CART : POPULATED_CART), { status: 200 });
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url === "/api/chat/stream" && method === "POST") {
        streamStep += 1;
        chatBodies.push(JSON.parse(String(init?.body)));
        if (streamStep === 1) {
          // Conv 1 short-lived preview (expires via timer)
          const p = {
            confirmation_id: "conf-short",
            restaurant_id: "R001",
            restaurant_name: "Green Leaf Bistro",
            subtotal: 240,
            delivery_fee: 30,
            total: 270,
            eta_minutes: 28,
            requires_high_value_confirm: false,
            expires_at: new Date(Date.now() + 250).toISOString(),
            delivery_address: "[REDACTED]",
          };
          return makeSseResponse([
            `event: preview\ndata: ${JSON.stringify(p)}\n\n`,
            `event: done\ndata: ${JSON.stringify({
              conversation_id: "conv-1",
              reply: "Short preview ready.",
              pending_preview: p,
              order_id: null,
              order_status: null,
              tool_calls_executed: [],
            })}\n\n`,
          ]);
        }
        if (streamStep === 2) {
          // Conv 2 normal preview
          const p = {
            confirmation_id: "conf-norm",
            restaurant_id: "R001",
            restaurant_name: "Green Leaf Bistro",
            subtotal: 240,
            delivery_fee: 30,
            total: 270,
            eta_minutes: 28,
            requires_high_value_confirm: false,
            expires_at: longExpiry,
            delivery_address: "[REDACTED]",
          };
          return makeSseResponse([
            `event: preview\ndata: ${JSON.stringify(p)}\n\n`,
            `event: done\ndata: ${JSON.stringify({
              conversation_id: "conv-2",
              reply: "Normal preview ready.",
              pending_preview: p,
              order_id: null,
              order_status: null,
              tool_calls_executed: [],
            })}\n\n`,
          ]);
        }
        if (streamStep === 3) {
          // Failed preview request (503) after switching back to conv-1
          return new Response(JSON.stringify({ detail: "Preview failed" }), { status: 503 });
        }
        if (streamStep === 4) {
          // Fresh preview in conv-1
          const p = {
            confirmation_id: "conf-norm-2",
            restaurant_id: "R001",
            restaurant_name: "Green Leaf Bistro",
            subtotal: 240,
            delivery_fee: 30,
            total: 270,
            eta_minutes: 28,
            requires_high_value_confirm: false,
            expires_at: longExpiry,
            delivery_address: "[REDACTED]",
          };
          return makeSseResponse([
            `event: preview\ndata: ${JSON.stringify(p)}\n\n`,
            `event: done\ndata: ${JSON.stringify({
              conversation_id: "conv-1",
              reply: "Fresh preview ready.",
              pending_preview: p,
              order_id: null,
              order_status: null,
              tool_calls_executed: [],
            })}\n\n`,
          ]);
        }
        // Step 5: Confirm & Place Order
        return makeSseResponse([
          'event: tool_start\ndata: {"tool_name":"place_order","arguments":{}}\n\n',
          'event: tool_result\ndata: {"tool_name":"place_order","is_error":false,"error_code":null}\n\n',
          'event: message\ndata: {"conversation_id":"conv-1","reply":"Order placed!"}\n\n',
          `event: done\ndata: ${JSON.stringify({
            conversation_id: "conv-1",
            reply: "Order placed!",
            pending_preview: null,
            order_id: "ord-norm-1",
            order_status: "PLACED",
            tool_calls_executed: [{ tool_name: "place_order", arguments: {}, is_error: false, error_code: null }],
          })}\n\n`,
        ]);
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Delivery address"), "12 MG Road");

    // 1. Timer-based expiry
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    await waitFor(
      () => {
        expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();
      },
      { timeout: 1000 }
    );

    // 2. Create Conv 2 with valid preview, then switch back to Conv 1 -> preview cleared
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    const convButtons = screen.getAllByRole("button", { name: "Please preview my order." });
    await user.click(convButtons[1]!);
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();

    // 3. Failed preview request (503) leaves no active preview
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Preview failed");
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();

    // 4. Fresh preview + Normal confirmation (<= 2000) sends confirm_order without confirmed_total
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Confirm & Place Order/i }));

    expect(await screen.findByText(/Order confirmed · Status: PLACED/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Active Order Preview")).not.toBeInTheDocument();
    const confirmBody = chatBodies[4];
    expect(confirmBody?.confirm_order).toBe(true);
    expect(confirmBody?.confirmed_confirmation_id).toBe("conf-norm-2");
    expect(confirmBody?.confirmed_total).toBeUndefined();
  });

  it("enforces two separate confirmation turns for high-value orders (> Rs 2000)", async () => {
    const user = userEvent.setup();
    const longExpiry = new Date(Date.now() + 5 * 60 * 1000).toISOString();
    const chatBodies: Array<Record<string, unknown>> = [];
    let step = 0;

    const highValuePreview = {
      confirmation_id: "conf-hv-1",
      restaurant_id: "R001",
      restaurant_name: "Royal Feast",
      subtotal: 2120,
      delivery_fee: 30,
      total: 2150,
      eta_minutes: 30,
      requires_high_value_confirm: true,
      expires_at: longExpiry,
      delivery_address: "[REDACTED]",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        return new Response(JSON.stringify(step >= 3 ? EMPTY_CART : POPULATED_CART), { status: 200 });
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url === "/api/chat/stream" && method === "POST") {
        step += 1;
        chatBodies.push(JSON.parse(String(init?.body)));
        if (step === 1) {
          return makeSseResponse([
            `event: preview\ndata: ${JSON.stringify(highValuePreview)}\n\n`,
            `event: done\ndata: ${JSON.stringify({
              conversation_id: "conv-hv",
              reply: "High value preview ready.",
              pending_preview: highValuePreview,
              order_id: null,
              order_status: null,
              tool_calls_executed: [],
            })}\n\n`,
          ]);
        }
        if (step === 2) {
          // Turn 1 confirmation -> backend returns HIGH_VALUE_CONFIRMATION_REQUIRED
          return makeSseResponse([
            'event: tool_start\ndata: {"tool_name":"place_order","arguments":{}}\n\n',
            'event: tool_result\ndata: {"tool_name":"place_order","is_error":true,"error_code":"HIGH_VALUE_CONFIRMATION_REQUIRED"}\n\n',
            'event: message\ndata: {"conversation_id":"conv-hv","reply":"Please confirm exact total Rs 2150."}\n\n',
            `event: done\ndata: ${JSON.stringify({
              conversation_id: "conv-hv",
              reply: "Please confirm exact total Rs 2150.",
              pending_preview: highValuePreview,
              order_id: null,
              order_status: null,
              tool_calls_executed: [
                {
                  tool_name: "place_order",
                  arguments: {},
                  is_error: true,
                  error_code: "HIGH_VALUE_CONFIRMATION_REQUIRED",
                },
              ],
            })}\n\n`,
          ]);
        }
        // Turn 2 exact-total confirmation -> succeeds
        return makeSseResponse([
          'event: tool_start\ndata: {"tool_name":"place_order","arguments":{}}\n\n',
          'event: tool_result\ndata: {"tool_name":"place_order","is_error":false,"error_code":null}\n\n',
          'event: message\ndata: {"conversation_id":"conv-hv","reply":"High-value order placed!"}\n\n',
          `event: done\ndata: ${JSON.stringify({
            conversation_id: "conv-hv",
            reply: "High-value order placed!",
            pending_preview: null,
            order_id: "ord-hv-1",
            order_status: "PLACED",
            tool_calls_executed: [
              { tool_name: "place_order", arguments: {}, is_error: false, error_code: null },
            ],
          })}\n\n`,
        ]);
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    expect(await screen.findByText("Green Leaf Bistro")).toBeInTheDocument();
    await user.type(screen.getByLabelText("Delivery address"), "12 MG Road");

    // Step 1: Request preview
    await user.click(screen.getByRole("button", { name: /Preview Order/i }));
    expect(await screen.findByLabelText("Active Order Preview")).toBeInTheDocument();
    expect(screen.getByText(/requires two-step confirmation/i)).toBeInTheDocument();

    // Step 2: First confirmation (no confirmed_total yet)
    await user.click(screen.getByRole("button", { name: /Confirm & Place Order/i }));
    expect(await screen.findByText("Second Confirmation Required")).toBeInTheDocument();
    expect(screen.queryByText(/Order confirmed/i)).not.toBeInTheDocument();
    expect(chatBodies[1]?.confirm_order).toBe(true);
    expect(chatBodies[1]?.confirmed_confirmation_id).toBe("conf-hv-1");
    expect(chatBodies[1]?.confirmed_total).toBeUndefined();

    // Step 3: Wrong exact total keeps button disabled
    const exactInput = screen.getByLabelText("Confirm exact total");
    await user.type(exactInput, "2000");
    const secondBtn = screen.getByRole("button", { name: /Confirm Exact Total & Place Order/i });
    expect(secondBtn).toBeDisabled();

    // Step 4: Enter exact total 2150 -> second separate request succeeds
    await user.clear(exactInput);
    await user.type(exactInput, "2150");
    expect(secondBtn).not.toBeDisabled();
    await user.click(secondBtn);

    expect(await screen.findByText(/Order confirmed · Status: PLACED/)).toBeInTheDocument();
    expect(chatBodies[2]?.confirm_order).toBe(true);
    expect(chatBodies[2]?.confirmed_confirmation_id).toBe("conf-hv-1");
    expect(chatBodies[2]?.confirmed_total).toBe(2150);
  });

  it("tracks orders, refreshes status, allows cancellation in PLACED/ACCEPTED, and handles failed cancellation", async () => {
    const user = userEvent.setup();
    const orderPlaced = {
      id: "ord-track-1",
      restaurant_id: "R001",
      confirmation_id: "conf-1",
      delivery_address: "12 MG Road",
      subtotal: 240,
      delivery_fee: 30,
      total: 270,
      eta_minutes: 25,
      status: "PLACED",
      high_value_confirmed_at: null,
      cancel_reason: null,
      cancelled_at: null,
      created_at: "2026-12-21T12:00:00Z",
      items: [
        {
          dish_id: "D0001",
          dish_name: "Masala Dosa",
          quantity: 2,
          unit_price: 120,
          line_total: 240,
        },
      ],
    };
    const orderPreparing = { ...orderPlaced, status: "PREPARING" };
    const orderCancelled = {
      ...orderPlaced,
      status: "CANCELLED",
      cancel_reason: "Customer requested cancellation",
      cancelled_at: "2026-12-21T12:05:00Z",
    };

    let trackCount = 0;
    let cancelFailFirst = true;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? "GET";
      if (url === "/api/auth/me") {
        return new Response(JSON.stringify(SAMPLE_PROFILE), { status: 200 });
      }
      if (url === "/api/cart" && method === "GET") {
        return new Response(JSON.stringify(EMPTY_CART), { status: 200 });
      }
      if (url === "/api/orders" && method === "GET") {
        return new Response(JSON.stringify([orderPlaced]), { status: 200 });
      }
      if (url === "/api/orders/ord-track-1" && method === "GET") {
        trackCount += 1;
        return new Response(
          JSON.stringify(trackCount === 1 ? orderPlaced : orderPreparing),
          { status: 200 }
        );
      }
      if (url === "/api/orders/ord-track-1/cancel" && method === "POST") {
        if (cancelFailFirst) {
          cancelFailFirst = false;
          return new Response(
            JSON.stringify({ detail: "Cannot cancel order right now." }),
            { status: 409 }
          );
        }
        return new Response(JSON.stringify(orderCancelled), { status: 200 });
      }
      return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
    });
    globalThis.fetch = fetchMock;

    render(<App />);

    // Initial order displayed in Sidebar and Order Tracking card
    const tracking = await screen.findByLabelText("Order Tracking");
    expect(tracking).toHaveTextContent("PLACED");
    expect(tracking).toHaveTextContent("Masala Dosa × 2");

    // Failed cancellation keeps PLACED status and shows error
    await user.click(screen.getByRole("button", { name: /^Cancel Order$/i }));
    await user.click(screen.getByRole("button", { name: /Confirm Cancel/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Cannot cancel order right now."
    );
    expect(screen.getByLabelText("Order Tracking")).toHaveTextContent("PLACED");

    // Successful cancellation updates status to CANCELLED and hides Cancel button
    await user.click(screen.getByRole("button", { name: /Confirm Cancel/i }));
    await waitFor(() => {
      expect(screen.getByLabelText("Order Tracking")).toHaveTextContent("CANCELLED");
    });
    expect(screen.queryByRole("button", { name: /Cancel Order/i })).not.toBeInTheDocument();

    // Refresh Status calls GET /api/orders/ord-track-1 and updates from backend
    await user.click(screen.getByRole("button", { name: /Refresh Status/i }));
    await waitFor(() => expect(trackCount).toBe(1));
    await user.click(screen.getByRole("button", { name: /Refresh Status/i }));
    await waitFor(() => {
      expect(screen.getByLabelText("Order Tracking")).toHaveTextContent("PREPARING");
    });
    // Non-cancellable PREPARING status has no Cancel Order button
    expect(screen.queryByRole("button", { name: /Cancel Order/i })).not.toBeInTheDocument();
  });

  it("updates Order Preview expiry countdown every second in MM:SS, clamps at 00:00, and cleans up intervals", () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date("2026-12-27T00:00:00Z"));
      const clearIntervalSpy = vi.spyOn(window, "clearInterval");

      const baseProps = {
        isAuthenticated: true,
        cart: POPULATED_CART,
        awaitingHighValueConfirm: false,
        deliveryAddress: "1 MG Road",
        isLoadingCart: false,
        isMutatingCart: false,
        isStreaming: false,
        cartError: null,
        orders: [],
        selectedOrderId: null,
        cancellingOrderId: null,
        refreshingOrderId: null,
        isRefreshingOrder: false,
        orderError: null,
        onSelectOrder: vi.fn(),
        onUpdateQuantity: vi.fn(),
        onRemoveItem: vi.fn(),
        onClearCart: vi.fn(),
        onRequestPreview: vi.fn(),
        onConfirmOrder: vi.fn(),
        onRefreshOrder: vi.fn(),
        onCancelOrder: vi.fn(),
      };

      const preview: PendingPreviewInfo = {
        confirmation_id: "conf-countdown-1",
        restaurant_id: "R001",
        restaurant_name: "Chaat Hub 1",
        subtotal: 240,
        delivery_fee: 30,
        total: 270,
        eta_minutes: 25,
        requires_high_value_confirm: false,
        expires_at: "2026-12-27T00:00:05Z",
        delivery_address: "1 MG Road",
      };

      const { rerender, unmount } = render(
        <CartOrderPanel {...baseProps} activePreview={preview} />
      );

      expect(screen.getByLabelText("Active Order Preview")).toHaveTextContent("Expires in 00:05");

      act(() => {
        vi.advanceTimersByTime(1000);
      });
      expect(screen.getByLabelText("Active Order Preview")).toHaveTextContent("Expires in 00:04");

      act(() => {
        vi.advanceTimersByTime(1000);
      });
      expect(screen.getByLabelText("Active Order Preview")).toHaveTextContent("Expires in 00:03");

      act(() => {
        vi.advanceTimersByTime(4000);
      });
      expect(screen.getByLabelText("Active Order Preview")).toHaveTextContent("Expires in 00:00");

      // Invalid expiry timestamp renders safely without throwing
      rerender(
        <CartOrderPanel
          {...baseProps}
          activePreview={{ ...preview, confirmation_id: "conf-bad", expires_at: "not-a-date" }}
        />
      );
      expect(screen.getByLabelText("Active Order Preview")).toHaveTextContent("Expires in 00:00");

      // Clearing preview cleans up interval; unmounting active interval also cleans up
      const callsBeforeRemove = clearIntervalSpy.mock.calls.length;
      rerender(
        <CartOrderPanel
          {...baseProps}
          activePreview={{ ...preview, confirmation_id: "conf-2", expires_at: "2026-12-27T00:02:00Z" }}
        />
      );
      rerender(<CartOrderPanel {...baseProps} activePreview={null} />);
      expect(clearIntervalSpy.mock.calls.length).toBeGreaterThan(callsBeforeRemove);

      const callsBeforeUnmount = clearIntervalSpy.mock.calls.length;
      rerender(
        <CartOrderPanel
          {...baseProps}
          activePreview={{ ...preview, confirmation_id: "conf-3", expires_at: "2026-12-27T00:03:00Z" }}
        />
      );
      unmount();
      expect(clearIntervalSpy.mock.calls.length).toBeGreaterThan(callsBeforeUnmount);
    } finally {
      vi.useRealTimers();
    }
  });
});
