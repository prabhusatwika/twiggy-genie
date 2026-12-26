import { useEffect, useState, type FormEvent } from "react";
import { Loader2, Save, UserCog } from "lucide-react";
import { ApiClientError, updateProfile } from "../lib/apiClient";
import type { Allergen, DietProfile, UserProfileResponse } from "../types/api";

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

interface ProfileEditModalProps {
  isOpen: boolean;
  profile: UserProfileResponse;
  onProfileUpdated: (profile: UserProfileResponse) => void;
  onClose: () => void;
}

export function ProfileEditModal({
  isOpen,
  profile,
  onProfileUpdated,
  onClose,
}: ProfileEditModalProps) {
  const [fullName, setFullName] = useState<string>(profile.full_name ?? "");
  const [diet, setDiet] = useState<DietProfile>(profile.diet);
  const [allergens, setAllergens] = useState<Allergen[]>(
    profile.allergens as Allergen[]
  );
  const [city, setCity] = useState<string>(profile.city);
  const [budgetInput, setBudgetInput] = useState<string>(
    profile.budget !== null ? String(profile.budget) : ""
  );
  const [defaultAddress, setDefaultAddress] = useState<string>(
    profile.default_address ?? ""
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) {
      return;
    }
    setFullName(profile.full_name ?? "");
    setDiet(profile.diet);
    setAllergens(profile.allergens as Allergen[]);
    setCity(profile.city);
    setBudgetInput(profile.budget !== null ? String(profile.budget) : "");
    setDefaultAddress(profile.default_address ?? "");
    setError(null);
  }, [isOpen, profile]);

  if (!isOpen) {
    return null;
  }

  const cityChoices = CITY_OPTIONS.includes(city)
    ? CITY_OPTIONS
    : [city, ...CITY_OPTIONS];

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

    const parsedBudget = budgetInput.trim() ? Number(budgetInput.trim()) : null;
    if (
      parsedBudget !== null &&
      (!Number.isInteger(parsedBudget) || parsedBudget <= 0)
    ) {
      setError("Budget must be a positive whole number in rupees.");
      return;
    }

    const trimmedFullName = fullName.trim();
    if (profile.full_name && !trimmedFullName) {
      setError("Full name must not be empty.");
      return;
    }

    setSubmitting(true);
    try {
      const updated = await updateProfile({
        ...(trimmedFullName ? { full_name: trimmedFullName } : {}),
        diet,
        allergens,
        city,
        budget: parsedBudget,
        default_address: defaultAddress.trim() || null,
      });
      onProfileUpdated(updated);
      onClose();
    } catch (err) {
      if (err instanceof ApiClientError) {
        setError(err.message);
      } else {
        setError("Unable to update profile. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="profile-edit-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs"
    >
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl border border-slate-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-orange-500 text-white">
              <UserCog className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="profile-edit-title"
                className="text-lg font-semibold text-slate-900"
              >
                Edit Profile
              </h2>
              <p className="text-xs text-slate-500">
                Update your dietary preferences, budget, and default address.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={submitting}
            className="rounded-lg px-2 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Cancel
          </button>
        </div>

        <form onSubmit={handleSubmit} noValidate className="mt-5 space-y-5">
          {/* Full Name */}
          <div>
            <label
              htmlFor="edit-profile-full-name"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
            >
              Full Name
            </label>
            <input
              id="edit-profile-full-name"
              type="text"
              autoComplete="name"
              placeholder="Your full name"
              value={fullName}
              disabled={submitting}
              onChange={(e) => setFullName(e.target.value)}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
            />
          </div>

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
                    disabled={submitting}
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
                      disabled={submitting}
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
                htmlFor="edit-profile-city"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                City
              </label>
              <select
                id="edit-profile-city"
                value={city}
                disabled={submitting}
                onChange={(e) => setCity(e.target.value)}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
              >
                {cityChoices.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="edit-profile-budget"
                className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
              >
                Budget (₹, optional)
              </label>
              <input
                id="edit-profile-budget"
                type="number"
                min={1}
                step={1}
                placeholder="e.g. 500"
                value={budgetInput}
                disabled={submitting}
                onChange={(e) => setBudgetInput(e.target.value)}
                className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
              />
            </div>
          </div>

          {/* Default Delivery Address */}
          <div>
            <label
              htmlFor="edit-profile-address"
              className="block text-xs font-semibold uppercase tracking-wider text-slate-600"
            >
              Default Delivery Address (optional)
            </label>
            <input
              id="edit-profile-address"
              type="text"
              placeholder="e.g. 10 Jubilee Hills, Hyderabad"
              value={defaultAddress}
              disabled={submitting}
              onChange={(e) => setDefaultAddress(e.target.value)}
              className="mt-1.5 w-full rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-orange-500 focus:outline-none disabled:bg-slate-50"
            />
          </div>

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700"
            >
              {error}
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
                Saving...
              </>
            ) : (
              <>
                <Save className="h-4 w-4" />
                Save Changes
              </>
            )}
          </button>
        </form>
      </div>
    </div>
  );
}
