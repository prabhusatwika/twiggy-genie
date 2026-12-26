import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { clearAuthToken, getAuthToken } from "./lib/apiClient";

const SAMPLE_PROFILE = {
  id: "11111111-1111-1111-1111-111111111111",
  is_eval: true,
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
});
