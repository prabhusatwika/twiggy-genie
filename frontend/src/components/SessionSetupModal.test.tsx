import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAuthToken, getAuthToken } from "../lib/apiClient";
import type { UserProfileResponse } from "../types/api";
import { SessionSetupModal } from "./SessionSetupModal";

const SAMPLE_WEB_USER: UserProfileResponse = {
  id: "22222222-2222-2222-2222-222222222222",
  is_eval: false,
  full_name: "Aarav Sharma",
  diet: "veg",
  allergens: ["peanut"],
  city: "Hyderabad",
  budget: 600,
  default_address: "10 Jubilee Hills, Hyderabad",
  created_at: "2026-12-27T00:00:00Z",
};

describe("SessionSetupModal", () => {
  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("defaults to Quick Session and preserves evaluation-token onboarding", async () => {
    const user = userEvent.setup();
    const onAuthenticated = vi.fn();
    const evalProfile: UserProfileResponse = {
      ...SAMPLE_WEB_USER,
      is_eval: true,
      full_name: null,
      diet: "jain",
      default_address: null,
    };

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ token: "eval-secret-token" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(evalProfile), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      );
    vi.stubGlobal("fetch", fetchMock);

    render(<SessionSetupModal isOpen={true} onAuthenticated={onAuthenticated} />);

    expect(screen.getByRole("tab", { name: "Quick Session" })).toHaveAttribute(
      "aria-selected",
      "true"
    );
    await user.click(screen.getByRole("button", { name: /Jain/i }));
    await user.click(screen.getByRole("button", { name: /Start Ordering Session/i }));

    await waitFor(() => {
      expect(onAuthenticated).toHaveBeenCalledWith(evalProfile);
    });
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/eval/token");
    expect(getAuthToken()).toBe("eval-secret-token");
    expect(document.body.textContent).not.toContain("eval-secret-token");
  });

  it("signs in via Sign In mode, prevents duplicate submits while loading, and hides token", async () => {
    const user = userEvent.setup();
    const onAuthenticated = vi.fn();
    let resolveLogin!: (res: Response) => void;
    const pendingFetch = new Promise<Response>((resolve) => {
      resolveLogin = resolve;
    });
    const fetchMock = vi.fn().mockReturnValueOnce(pendingFetch);
    vi.stubGlobal("fetch", fetchMock);

    render(<SessionSetupModal isOpen={true} onAuthenticated={onAuthenticated} />);

    await user.click(screen.getByRole("tab", { name: "Sign In" }));
    await user.type(screen.getByLabelText("Email"), "student@example.com");
    await user.type(screen.getByLabelText("Password"), "StrongPassword123!");

    const submitBtn = screen.getByRole("button", { name: /^Sign In$/i });
    await user.click(submitBtn);

    // Loading state disables button and prevents duplicate submission
    expect(screen.getByRole("button", { name: /Signing In.../i })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: /Signing In.../i }));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/auth/login",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          email: "student@example.com",
          password: "StrongPassword123!",
        }),
      })
    );

    resolveLogin(
      new Response(
        JSON.stringify({ token: "secret-login-jwt-xyz", user: SAMPLE_WEB_USER }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    await waitFor(() => {
      expect(onAuthenticated).toHaveBeenCalledWith(SAMPLE_WEB_USER);
    });
    expect(getAuthToken()).toBe("secret-login-jwt-xyz");
    expect(document.body.textContent).not.toContain("secret-login-jwt-xyz");
  });

  it("shows 401 incorrect-password error without Create Account prompt and 404 account-not-found with Create Account tab switch", async () => {
    const user = userEvent.setup();
    const onAuthenticated = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({ detail: "Incorrect password. Please try again." }),
            { status: 401 }
          )
        )
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({
              detail:
                "No account found with this email. Please create an account first.",
            }),
            { status: 404 }
          )
        )
    );

    render(<SessionSetupModal isOpen={true} onAuthenticated={onAuthenticated} />);

    // 1. Registered email + wrong password -> 401, no Create Account prompt
    await user.click(screen.getByRole("tab", { name: "Sign In" }));
    await user.type(screen.getByLabelText("Email"), "student@example.com");
    await user.type(screen.getByLabelText("Password"), "WrongPass!");
    await user.click(screen.getByRole("button", { name: /^Sign In$/i }));

    const alertWrongPw = await screen.findByRole("alert");
    expect(alertWrongPw).toHaveTextContent("Incorrect password. Please try again.");
    expect(alertWrongPw.querySelector("button")).toBeNull();
    expect(screen.getByRole("tab", { name: "Sign In" })).toHaveAttribute(
      "aria-selected",
      "true"
    );

    // 2. Unknown email -> 404 with Create Account action that switches tabs and retains email
    const emailInput = screen.getByLabelText("Email");
    await user.clear(emailInput);
    await user.type(emailInput, "unknown@example.com");
    await user.click(screen.getByRole("button", { name: /^Sign In$/i }));

    const alertNotFound = await screen.findByRole("alert");
    expect(alertNotFound).toHaveTextContent(
      "No account found with this email. Please create an account first."
    );
    const createAccountBtn = alertNotFound.querySelector("button");
    expect(createAccountBtn).not.toBeNull();
    expect(createAccountBtn).toHaveTextContent("Create Account");
    expect(onAuthenticated).not.toHaveBeenCalled();

    await user.click(createAccountBtn!);
    expect(screen.getByRole("tab", { name: "Create Account" })).toHaveAttribute(
      "aria-selected",
      "true"
    );
    expect(screen.getByLabelText("Full Name")).toBeInTheDocument();
    expect(screen.getByLabelText("Email")).toHaveValue("unknown@example.com");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("validates required full_name, creates account, and handles duplicate email 409 errors", async () => {
    const user = userEvent.setup();
    const onAuthenticated = vi.fn();
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ detail: "An account with this email already exists." }),
          { status: 409 }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({ token: "secret-signup-tok", user: SAMPLE_WEB_USER }),
          { status: 201, headers: { "Content-Type": "application/json" } }
        )
      );
    vi.stubGlobal("fetch", fetchMock);

    render(<SessionSetupModal isOpen={true} onAuthenticated={onAuthenticated} />);

    await user.click(screen.getByRole("tab", { name: "Create Account" }));

    // Blank full name is rejected before calling fetch
    await user.type(screen.getByLabelText("Email"), "student@example.com");
    await user.type(screen.getByLabelText(/Password/i), "StrongPassword123!");
    await user.click(screen.getByRole("button", { name: /^Create Account$/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Please enter your full name."
    );
    expect(fetchMock).not.toHaveBeenCalled();

    await user.type(screen.getByLabelText("Full Name"), "  Aarav Sharma  ");
    await user.click(screen.getByLabelText("Peanut"));
    await user.selectOptions(screen.getByLabelText("City"), "Hyderabad");
    await user.type(screen.getByLabelText(/Budget/i), "600");
    await user.type(
      screen.getByLabelText(/Delivery Address/i),
      "10 Jubilee Hills, Hyderabad"
    );

    // First submit returns 409 duplicate email
    await user.click(screen.getByRole("button", { name: /^Create Account$/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "An account with this email already exists. Please sign in instead."
    );
    expect(onAuthenticated).not.toHaveBeenCalled();

    // Second submit succeeds
    await user.click(screen.getByRole("button", { name: /^Create Account$/i }));
    await waitFor(() => {
      expect(onAuthenticated).toHaveBeenCalledWith(SAMPLE_WEB_USER);
    });
    expect(fetchMock.mock.calls[1]?.[0]).toBe("/api/auth/register");
    expect(fetchMock.mock.calls[1]?.[1]).toMatchObject({
      method: "POST",
      body: JSON.stringify({
        full_name: "Aarav Sharma",
        email: "student@example.com",
        password: "StrongPassword123!",
        diet: "veg",
        allergens: ["peanut"],
        city: "Hyderabad",
        budget: 600,
        default_address: "10 Jubilee Hills, Hyderabad",
      }),
    });
    expect(getAuthToken()).toBe("secret-signup-tok");
    expect(document.body.textContent).not.toContain("secret-signup-tok");
  });
});
