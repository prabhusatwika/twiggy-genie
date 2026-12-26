import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearAuthToken, setAuthToken } from "../lib/apiClient";
import type { UserProfileResponse } from "../types/api";
import { Sidebar } from "./Sidebar";

const INITIAL_PROFILE: UserProfileResponse = {
  id: "33333333-3333-3333-3333-333333333333",
  is_eval: false,
  full_name: "Aarav Sharma",
  diet: "veg",
  allergens: ["peanut"],
  city: "Hyderabad",
  budget: 500,
  default_address: "10 Jubilee Hills, Hyderabad",
  created_at: "2026-12-27T00:00:00Z",
};

describe("Sidebar profile display and ProfileEditModal", () => {
  beforeEach(() => {
    clearAuthToken();
    window.sessionStorage.clear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("displays profile including delivery address, preserves Sidebar actions, and edits all fields via updateProfile", async () => {
    const user = userEvent.setup();
    const secretToken = "tok-profile-secret-999";
    setAuthToken(secretToken);

    const updatedProfile: UserProfileResponse = {
      ...INITIAL_PROFILE,
      full_name: "Aarav K. Sharma",
      diet: "jain",
      allergens: ["peanut", "dairy"],
      city: "Mumbai",
      budget: 850,
      default_address: "42 Marine Drive, Mumbai",
    };

    let resolvePatch!: (res: Response) => void;
    const pendingPatch = new Promise<Response>((resolve) => {
      resolvePatch = resolve;
    });
    const fetchMock = vi.fn().mockReturnValueOnce(pendingPatch);
    vi.stubGlobal("fetch", fetchMock);

    const onProfileUpdated = vi.fn();
    const onNewConversation = vi.fn();
    const onLogout = vi.fn();

    render(
      <Sidebar
        profile={INITIAL_PROFILE}
        conversations={[]}
        activeConversationId={null}
        orders={[]}
        selectedOrderId={null}
        onSelectConversation={vi.fn()}
        onSelectOrder={vi.fn()}
        onNewConversation={onNewConversation}
        onOpenSetup={vi.fn()}
        onLogout={onLogout}
        onProfileUpdated={onProfileUpdated}
      />
    );

    // Displays profile fields without exposing token
    expect(screen.getByText("Active Session")).toBeInTheDocument();
    expect(screen.getByText("Aarav Sharma")).toBeInTheDocument();
    expect(screen.getByText("veg")).toBeInTheDocument();
    expect(screen.getByText("Hyderabad")).toBeInTheDocument();
    expect(screen.getByText(/Budget ₹500/)).toBeInTheDocument();
    expect(screen.getByText(/Allergens: peanut/)).toBeInTheDocument();
    expect(screen.getByText("10 Jubilee Hills, Hyderabad")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(secretToken);

    // Existing Sidebar actions remain intact
    await user.click(screen.getByRole("button", { name: /New Conversation/i }));
    expect(onNewConversation).toHaveBeenCalledTimes(1);

    // Open Edit Profile modal and verify prepopulated values
    await user.click(screen.getByRole("button", { name: /Edit Profile/i }));
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByLabelText("Full Name")).toHaveValue("Aarav Sharma");
    expect(screen.getByRole("button", { name: /Veg Vegetarian/i })).toHaveAttribute(
      "aria-pressed",
      "true"
    );
    expect(screen.getByLabelText("Peanut")).toBeChecked();
    expect(screen.getByLabelText("City")).toHaveValue("Hyderabad");
    expect(screen.getByLabelText(/Budget/i)).toHaveValue(500);
    expect(screen.getByLabelText(/Default Delivery Address/i)).toHaveValue(
      "10 Jubilee Hills, Hyderabad"
    );

    // Edit all profile fields
    const nameInput = screen.getByLabelText("Full Name");
    await user.clear(nameInput);
    await user.type(nameInput, "Aarav K. Sharma");
    await user.click(screen.getByRole("button", { name: /Jain/i }));
    await user.click(screen.getByLabelText("Dairy"));
    await user.selectOptions(screen.getByLabelText("City"), "Mumbai");
    const budgetInput = screen.getByLabelText(/Budget/i);
    await user.clear(budgetInput);
    await user.type(budgetInput, "850");
    const addrInput = screen.getByLabelText(/Default Delivery Address/i);
    await user.clear(addrInput);
    await user.type(addrInput, "42 Marine Drive, Mumbai");

    // Submit and verify loading state prevents duplicate submissions
    await user.click(screen.getByRole("button", { name: /Save Changes/i }));
    const savingBtn = screen.getByRole("button", { name: /Saving.../i });
    expect(savingBtn).toBeDisabled();
    await user.click(savingBtn);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/auth/me",
      expect.objectContaining({
        method: "PATCH",
        headers: expect.objectContaining({ Authorization: `Bearer ${secretToken}` }),
        body: JSON.stringify({
          full_name: "Aarav K. Sharma",
          diet: "jain",
          allergens: ["peanut", "dairy"],
          city: "Mumbai",
          budget: 850,
          default_address: "42 Marine Drive, Mumbai",
        }),
      })
    );

    resolvePatch(
      new Response(JSON.stringify(updatedProfile), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    await waitFor(() => {
      expect(onProfileUpdated).toHaveBeenCalledWith(updatedProfile);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Sign Out/i }));
    expect(onLogout).toHaveBeenCalledTimes(1);
  });

  it("displays API errors and keeps ProfileEditModal open on failure", async () => {
    const user = userEvent.setup();
    setAuthToken("tok-err-1");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            detail: [{ loc: ["body", "city"], msg: "city must not be empty." }],
          }),
          { status: 422 }
        )
      )
    );

    const onProfileUpdated = vi.fn();
    render(
      <Sidebar
        profile={INITIAL_PROFILE}
        conversations={[]}
        activeConversationId={null}
        orders={[]}
        selectedOrderId={null}
        onSelectConversation={vi.fn()}
        onSelectOrder={vi.fn()}
        onNewConversation={vi.fn()}
        onOpenSetup={vi.fn()}
        onLogout={vi.fn()}
        onProfileUpdated={onProfileUpdated}
      />
    );

    await user.click(screen.getByRole("button", { name: /Edit Profile/i }));
    await user.click(screen.getByRole("button", { name: /Save Changes/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "city must not be empty."
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(onProfileUpdated).not.toHaveBeenCalled();
  });
});
