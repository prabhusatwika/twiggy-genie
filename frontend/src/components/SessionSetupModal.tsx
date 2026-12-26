import { useState, type FormEvent } from "react";
import { Loader2, LogIn, ShieldCheck, UserPlus, UtensilsCrossed } from "lucide-react";
import {
  ApiClientError,
  createEvalToken,
  getMe,
  loginUser,
  registerUser,
} from "../lib/apiClient";
import type { Allergen, DietProfile, UserProfileResponse } from "../types/api";

type AuthMode = "quick" | "signin" | "signup";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const DIET_OPTIONS: { value: DietProfile; label: string; hint: string }[] = [
  { value: "veg", label: "Veg", hint: "Vegetarian only" },
  { value: "jain", label: "Jain", hint: "Strict Jain-friendly" },
  { value: "eggetarian", label: "Eggetarian", hint: "Veg + egg dishes" },
  { value: "nonveg", label: "Non-Veg", hint: "All dishes" },
];

const ALLERGEN_OPTIONS: { value: Allergen; label: string }[] = [
  { value: "dairy", label: "Dairy" },
  { value: "gluten", label: "Gluten" },
  { value: "soy", label: "Soy" },
  { value: "peanut", label: "Peanut" },
  { value: "tree_nut", label: "Tree Nut" },
  { value: "egg", label: "Egg" },
  { value: "shellfish", label: "Shellfish" },
];

const CITY_OPTIONS = [
  "Bengaluru",
  "Mumbai",
  "Delhi",
  "Hyderabad",
  "Chennai",
  "Pune",
];

interface SessionSetupModalProps {
  isOpen: boolean;
  onAuthenticated: (profile: UserProfileResponse) => void;
  onClose?: () => void;
  canDismiss?: boolean;
  notice?: string | null;
}

export function SessionSetupModal({
  isOpen,
  onAuthenticated,
  onClose,
  canDismiss = false,
  notice = null,
}: SessionSetupModalProps) {
  const [mode, setMode] = useState<AuthMode>("quick");
  const [fullName, setFullName] = useState<string>("");
  const [email, setEmail] = useState<string>("");
  const [password, setPassword] = useState<string>("");
  const [defaultAddress, setDefaultAddress] = useState<string>("");
  const [diet, setDiet] = useState<DietProfile>("veg");
  const [allergens, setAllergens] = useState<Allergen[]>([]);
  const [city, setCity] = useState<string>("Bengaluru");
  const [budgetInput, setBudgetInput] = useState<string>("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showCreateAccountAction, setShowCreateAccountAction] = useState(false);

  if (!isOpen) {
    return null;
  }

  const handleModeChange = (nextMode: AuthMode) => {
    if (submitting || nextMode === mode) {
      return;
    }
    setMode(nextMode);
    setError(null);
    setShowCreateAccountAction(false);
  };

  const toggleAllergen = (item: Allergen) => {
    setAllergens((prev) =>
      prev.includes(item) ? prev.filter((a) => a !== item) : [...prev, item]
    );
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submitting) {
      return;
    }
    setError(null);
    setShowCreateAccountAction(false);

    if (mode === "signin") {
      const trimmedEmail = email.trim();
      if (!trimmedEmail || !EMAIL_RE.test(trimmedEmail)) {
        setError("Please enter a valid email address.");
        return;
      }
      if (!password) {
        setError("Please enter your password.");
        return;
      }

      setSubmitting(true);
      try {
        const profile = await loginUser({
          email: trimmedEmail,
          password,
        });
        onAuthenticated(profile);
      } catch (err) {
        if (err instanceof ApiClientError) {
          if (err.status === 404) {
            setError(
              "No account found with this email. Please create an account first."
            );
            setShowCreateAccountAction(true);
          } else if (err.status === 401) {
            setError("Incorrect password. Please try again.");
          } else {
            setError(err.message);
          }
        } else {
          setError("Unable to sign in. Please try again.");
        }
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const parsedBudget = budgetInput.trim() ? Number(budgetInput.trim()) : null;
    if (
      parsedBudget !== null &&
      (!Number.isInteger(parsedBudget) || parsedBudget <= 0)
    ) {
      setError("Budget must be a positive whole number in rupees.");
      return;
    }

    if (mode === "signup") {
      const trimmedFullName = fullName.trim();
      if (!trimmedFullName) {
        setError("Please enter your full name.");
        return;
      }
      const trimmedEmail = email.trim();
      if (!trimmedEmail || !EMAIL_RE.test(trimmedEmail)) {
        setError("Please enter a valid email address.");
        return;
      }
      if (password.length < 8) {
        setError("Password must be at least 8 characters long.");
        return;
      }

      setSubmitting(true);
      try {
        const profile = await registerUser({
          full_name: trimmedFullName,
          email: trimmedEmail,
          password,
          diet,
          allergens,
          city,
          budget: parsedBudget,
          default_address: defaultAddress.trim() || null,
        });
        onAuthenticated(profile);
      } catch (err) {
        if (err instanceof ApiClientError) {
          if (err.status === 409) {
            setError("An account with this email already exists. Please sign in instead.");
          } else {
            setError(err.message);
          }
        } else {
          setError("Unable to create account. Please try again.");
        }
      } finally {
        setSubmitting(false);
      }
      return;
    }

    setSubmitting(true);
    try {
      await createEvalToken({
        diet,
        allergens,
        city,
        budget: parsedBudget,
      });
      const profile = await getMe();
      onAuthenticated(profile);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else {
        setError("Unable to start session. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const titleText =
    mode === "signin"
      ? "Sign In to Twiggy Genie"
      : mode === "signup"
        ? "Create Your Account"
        : "Start Your Genie Session";

  const subtitleText =
    mode === "signin"
      ? "Access your saved preferences, cart, and order history."
      : mode === "signup"
        ? "Save your dietary profile and delivery address for future orders."
        : "Preferences are enforced on the server for every search and order.";

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="session-setup-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs"
    >
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-orange-500 text-white">
              <UtensilsCrossed className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="session-setup-title"
                className="text-lg font-semibold text-slate-900"
              >
                {titleText}
              </h2>
              <p className="text-xs text-slate-500">{subtitleText}</p>
            </div>
          </div>
          {canDismiss && onClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-700"
            >
              Cancel
            </button>
          )}
        </div>

        {/* Mode Switcher */}
        <div
          role="tablist"
          aria-label="Authentication mode"
          className="mt-4 grid grid-cols-3 gap-1 rounded-xl bg-slate-100 p-1"
        >
          {(
            [
              { id: "quick", label: "Quick Session" },
              { id: "signin", label: "Sign In" },
              { id: "signup", label: "Create Account" },
            ] as const
          ).map((tab) => {
            const active = mode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                disabled={submitting}
                onClick={() => handleModeChange(tab.id)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed ${
                  active
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-5">
          {notice && (
            <div
              role="status"
              className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800"
            >
              {notice}
            </div>
          )}

          {(mode === "signin" || mode === "signup") && (
            <div className="space-y-4">
              {mode === "signup" && (
                <div>
                  <label
                    htmlFor="auth-full-name"
                    className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                  >
                    Full Name
                  </label>
                  <input
                    id="auth-full-name"
                    type="text"
                    autoComplete="name"
                    placeholder="Your full name"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    disabled={submitting}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
                  />
                </div>
              )}

              <div>
                <label
                  htmlFor="auth-email"
                  className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  Email
                </label>
                <input
                  id="auth-email"
                  type="email"
                  autoComplete="email"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  disabled={submitting}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
                />
              </div>

              <div>
                <label
                  htmlFor="auth-password"
                  className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                >
                  {mode === "signup" ? "Password (min 8 characters)" : "Password"}
                </label>
                <input
                  id="auth-password"
                  type="password"
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  placeholder={mode === "signup" ? "At least 8 characters" : "Enter your password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  disabled={submitting}
                  className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
                />
              </div>
            </div>
          )}

          {mode !== "signin" && (
            <>
              {/* Diet */}
              <fieldset>
                <legend className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                  Dietary Preference
                </legend>
                <div className="mt-2 grid grid-cols-2 gap-2">
                  {DIET_OPTIONS.map((opt) => {
                    const selected = diet === opt.value;
                    return (
                      <button
                        key={opt.value}
                        type="button"
                        aria-pressed={selected}
                        onClick={() => setDiet(opt.value)}
                        className={`rounded-xl border px-3 py-2.5 text-left transition-colors ${
                          selected
                            ? "border-orange-500 bg-orange-50 text-orange-900"
                            : "border-slate-200 bg-white text-slate-700 hover:border-slate-300"
                        }`}
                      >
                        <div className="text-sm font-medium">{opt.label}</div>
                        <div className="text-xs text-slate-500">{opt.hint}</div>
                      </button>
                    );
                  })}
                </div>
              </fieldset>

              {/* Allergens */}
              <fieldset>
                <legend className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                  Allergens to Exclude
                </legend>
                <div className="mt-2 flex flex-wrap gap-2">
                  {ALLERGEN_OPTIONS.map((opt) => {
                    const checked = allergens.includes(opt.value);
                    return (
                      <label
                        key={opt.value}
                        className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                          checked
                            ? "border-rose-500 bg-rose-50 text-rose-800"
                            : "border-slate-200 bg-slate-50 text-slate-700 hover:border-slate-300"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleAllergen(opt.value)}
                          className="sr-only"
                        />
                        {opt.label}
                      </label>
                    );
                  })}
                </div>
              </fieldset>

              {/* City & Budget */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="session-city"
                    className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                  >
                    City
                  </label>
                  <select
                    id="session-city"
                    value={city}
                    onChange={(e) => setCity(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-orange-500 focus:outline-none"
                  >
                    {CITY_OPTIONS.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="session-budget"
                    className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                  >
                    Budget (₹, optional)
                  </label>
                  <input
                    id="session-budget"
                    type="number"
                    min={1}
                    step={1}
                    placeholder="e.g. 500"
                    value={budgetInput}
                    onChange={(e) => setBudgetInput(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none"
                  />
                </div>
              </div>

              {mode === "signup" && (
                <div>
                  <label
                    htmlFor="auth-address"
                    className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
                  >
                    Delivery Address (optional)
                  </label>
                  <input
                    id="auth-address"
                    type="text"
                    placeholder="e.g. 10 Jubilee Hills, Hyderabad"
                    value={defaultAddress}
                    onChange={(e) => setDefaultAddress(e.target.value)}
                    disabled={submitting}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
                  />
                </div>
              )}
            </>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700"
            >
              <span>{error}</span>
              {showCreateAccountAction && (
                <button
                  type="button"
                  onClick={() => handleModeChange("signup")}
                  className="ml-1.5 font-semibold text-rose-800 underline hover:text-rose-900"
                >
                  Create Account
                </button>
              )}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-orange-500 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-orange-600 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {submitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                {mode === "signin"
                  ? "Signing In..."
                  : mode === "signup"
                    ? "Creating Account..."
                    : "Starting Session..."}
              </>
            ) : mode === "signin" ? (
              <>
                <LogIn className="h-4 w-4" />
                Sign In
              </>
            ) : mode === "signup" ? (
              <>
                <UserPlus className="h-4 w-4" />
                Create Account
              </>
            ) : (
              <>
                <ShieldCheck className="h-4 w-4" />
                Start Ordering Session
              </>
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
