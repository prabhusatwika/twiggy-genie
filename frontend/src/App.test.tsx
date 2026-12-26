import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { clearAuthToken, getAuthToken } from "./lib/apiClient";

const SAMPLE_PROFILE = {
  id: "11111111-1111-1111-1111-111111111111",
  is_eval: true,
  full_name: null,
  diet: "jain" as const,
  allergens: ["peanut"],
  city: "Hyderabad",
  budget: 600,
  default_address: null,
  created_at: "2026-12-21T12:00:00Z",
};

describe("App authentication and responsive shell", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("renders three-column shell and completes session setup without exposing token", async () => {
    const user = userEvent.setup();
    const secretToken = "super-secret-eval-token-xyz";

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: secretToken }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    globalThis.fetch = fetchMock;

    render(<App />);

    // Shell regions present
    expect(screen.getByLabelText("Conversations")).toBeInTheDocument();
    expect(screen.getByLabelText("Genie Chat")).toBeInTheDocument();
    expect(screen.getByLabelText("Cart and Order Summary")).toBeInTheDocument();

    // Setup modal open when unauthenticated
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    // Select Jain, Peanut, Hyderabad, Budget 600
    await user.click(screen.getByRole("button", { name: /Jain/i }));
    await user.click(screen.getByLabelText("Peanut"));
    await user.selectOptions(screen.getByLabelText("City"), "Hyderabad");
    await user.type(screen.getByLabelText(/Budget/i), "600");
    await user.click(screen.getByRole("button", { name: /Start Ordering Session/i }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    // Token stored in sessionStorage, profile displayed, token NEVER exposed in DOM
    expect(getAuthToken()).toBe(secretToken);
    expect(screen.getByText("Active Session")).toBeInTheDocument();
    expect(screen.getByText(/Budget ₹600/)).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(secretToken);
  });

  it("displays safe error message when session creation fails", async () => {
    const user = userEvent.setup();
    globalThis.fetch = vi.fn().mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: "Service temporarily unavailable." }), {
        status: 503,
      })
    );

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Ordering Session/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Service temporarily unavailable."
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
  });

  it("logs out via revokeToken, clears token, and switches mobile tabs", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("twiggy_genie_session_token", "active-tok-1");

    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(SAMPLE_PROFILE), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ revoked: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );

    render(<App />);

    // Restores active session on mount
    expect(await screen.findByText("Active Session")).toBeInTheDocument();

    // Mobile tab switching updates visibility classes
    await user.click(screen.getByRole("button", { name: "Cart" }));
    expect(screen.getByLabelText("Cart and Order Summary")).toHaveClass("flex");
    expect(screen.getByLabelText("Genie Chat")).toHaveClass("hidden");

    await user.click(screen.getByRole("button", { name: "Chats" }));
    expect(screen.getByLabelText("Conversations")).toHaveClass("flex");

    // Sign out revokes token and reopens setup modal
    await user.click(screen.getByRole("button", { name: /Sign Out/i }));
    await waitFor(() => {
      expect(getAuthToken()).toBeNull();
      expect(screen.getByRole("dialog")).toBeInTheDocument();
    });
  });

  it("registers a web user, initializes deliveryAddress, and synchronizes profile updates without overwriting manual address", async () => {
    const user = userEvent.setup();
    const secretToken = "secret-reg-token-abc";
    const registeredUser = {
      id: "22222222-2222-2222-2222-222222222222",
      is_eval: false,
      full_name: "Aarav Sharma",
      diet: "veg" as const,
      allergens: ["dairy"],
      city: "Hyderabad",
      budget: 500,
      default_address: "10 Jubilee Hills, Hyderabad",
      created_at: "2026-12-27T00:00:00Z",
    };
    const updatedUser = {
      ...registeredUser,
      full_name: "Aarav K. Sharma",
      diet: "jain" as const,
      city: "Mumbai",
      budget: 750,
      default_address: "42 Marine Drive, Mumbai",
    };

    const emptyCart = {
      cart_id: null,
      restaurant_id: null,
      restaurant_name: null,
      is_open: null,
      items: [],
      item_count: 0,
      subtotal: 0,
      delivery_fee: 30,
      estimated_total: 30,
      eta_minutes: null,
      used_city_fallback: false,
    };

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: secretToken, user: registeredUser }), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(emptyCart), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(updatedUser), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await user.click(screen.getByRole("tab", { name: "Create Account" }));
    await user.type(screen.getByLabelText("Full Name"), "Aarav Sharma");
    await user.type(screen.getByLabelText("Email"), "webuser@example.com");
    await user.type(screen.getByLabelText(/Password/i), "StrongPass123!");
    await user.selectOptions(screen.getByLabelText("City"), "Hyderabad");
    await user.type(
      within(screen.getByRole("dialog")).getByLabelText(/Delivery Address/i),
      "10 Jubilee Hills, Hyderabad"
    );
    await user.click(screen.getByRole("button", { name: /^Create Account$/i }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(getAuthToken()).toBe(secretToken);
    expect(screen.getByText("Aarav Sharma")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(secretToken);

    // deliveryAddress in ChatPanel is initialized from profile.default_address
    const chatAddressInput = screen.getByPlaceholderText(/Delivery address/i);
    expect(chatAddressInput).toHaveValue("10 Jubilee Hills, Hyderabad");

    // Manually change deliveryAddress in chat; profile update must NOT overwrite it
    await user.clear(chatAddressInput);
    await user.type(chatAddressInput, "Custom Office Address");

    await user.click(screen.getByRole("button", { name: /Edit Profile/i }));
    await user.click(screen.getByRole("button", { name: /Jain/i }));
    await user.selectOptions(screen.getByLabelText("City"), "Mumbai");
    await user.click(screen.getByRole("button", { name: /Save Changes/i }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(screen.getByText("Mumbai")).toBeInTheDocument();
    expect(screen.getByText("42 Marine Drive, Mumbai")).toBeInTheDocument();
    expect(chatAddressInput).toHaveValue("Custom Office Address");
  });

  it("logs in via Sign In and handles expired session tokens on startup", async () => {
    const user = userEvent.setup();
    window.sessionStorage.setItem("twiggy_genie_session_token", "expired-tok-000");

    const loginProfile = {
      id: "33333333-3333-3333-3333-333333333333",
      is_eval: false,
      full_name: "Priya Nair",
      diet: "eggetarian" as const,
      allergens: [],
      city: "Pune",
      budget: 450,
      default_address: "5 FC Road, Pune",
      created_at: "2026-12-27T00:00:00Z",
    };

    const fetchMock = vi
      .fn()
      // Initial getMe() fails with 401 -> clears token and opens setup modal with expired notice
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Unauthorized" }), { status: 401 })
      )
      // First Sign In fails with 401 -> shows incorrect credentials, does not show expired notice
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Invalid email or password." }), { status: 401 })
      )
      // Second Sign In succeeds
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "fresh-login-tok", user: loginProfile }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            cart_id: null,
            restaurant_id: null,
            restaurant_name: null,
            is_open: null,
            items: [],
            item_count: 0,
            subtotal: 0,
            delivery_fee: 30,
            estimated_total: 30,
            eta_minutes: null,
            used_city_fallback: false,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    // Expired token cleared and onboarding modal shown with session-expired notice
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(
      "Your session has expired. Please sign in again."
    );
    expect(getAuthToken()).toBeNull();

    // Failed Sign In (401) shows incorrect-password error instead of session-expired error
    await user.click(screen.getByRole("tab", { name: "Sign In" }));
    await user.type(screen.getByLabelText("Email"), "pune@example.com");
    await user.type(screen.getByLabelText("Password"), "WrongPass!");
    await user.click(screen.getByRole("button", { name: /^Sign In$/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Incorrect password. Please try again."
    );

    // Retry Sign In with valid password succeeds
    const pwInput = screen.getByLabelText("Password");
    await user.clear(pwInput);
    await user.type(pwInput, "PunePass123!");
    await user.click(screen.getByRole("button", { name: /^Sign In$/i }));

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(getAuthToken()).toBe("fresh-login-tok");
    expect(screen.getByText("Priya Nair")).toBeInTheDocument();
    expect(screen.getByText("5 FC Road, Pune")).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Delivery address/i)).toHaveValue("5 FC Road, Pune");
    expect(document.body.textContent).not.toContain("fresh-login-tok");
  });
});
