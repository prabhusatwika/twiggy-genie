import { useState } from "react";
import {
  Home,
  LogOut,
  MapPin,
  MessageSquare,
  MessageSquarePlus,
  Pencil,
  Receipt,
  Shield,
  UtensilsCrossed,
} from "lucide-react";
import type { OrderResponse, UserProfileResponse } from "../types/api";
import { ProfileEditModal } from "./ProfileEditModal";

export interface ConversationSummary {
  id: string;
  title: string;
}

interface SidebarProps {
  profile: UserProfileResponse | null;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  orders: OrderResponse[];
  selectedOrderId: string | null;
  onSelectConversation: (conversationId: string) => void;
  onSelectOrder: (orderId: string) => void;
  onNewConversation: () => void;
  onOpenSetup: () => void;
  onLogout: () => void;
  onProfileUpdated?: (profile: UserProfileResponse) => void;
  isLoggingOut?: boolean;
  className?: string;
}

export function Sidebar({
  profile,
  conversations,
  activeConversationId,
  orders,
  selectedOrderId,
  onSelectConversation,
  onSelectOrder,
  onNewConversation,
  onOpenSetup,
  onLogout,
  onProfileUpdated,
  isLoggingOut = false,
  className = "",
}: SidebarProps) {
  const [isEditOpen, setIsEditOpen] = useState(false);
  return (
    <aside
      aria-label="Conversations"
      className={`flex flex-col border-r border-slate-200 bg-white ${className}`}
    >
      <div className="border-b border-slate-200 p-4">
        <button
          type="button"
          onClick={onNewConversation}
          disabled={!profile}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <MessageSquarePlus className="h-4 w-4" />
          New Conversation
        </button>
      </div>

      <div className="flex-1 space-y-6 overflow-y-auto p-4">
        {/* Session Conversations */}
        <section>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Conversations
          </h2>
          {conversations.length === 0 ? (
            <p className="mt-2 rounded-xl border border-dashed border-slate-200 bg-slate-50 p-3 text-xs text-slate-500">
              Active session conversations will appear here as you chat with Genie.
            </p>
          ) : (
            <ul className="mt-2 space-y-1">
              {conversations.map((conv) => {
                const active = conv.id === activeConversationId;
                return (
                  <li key={conv.id}>
                    <button
                      type="button"
                      onClick={() => onSelectConversation(conv.id)}
                      className={`flex w-full items-center gap-2 rounded-xl px-3 py-2 text-left text-xs font-medium transition-colors ${
                        active
                          ? "bg-orange-50 text-orange-900"
                          : "text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                      <span className="truncate">{conv.title}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Recent Orders */}
        <section>
          <h2 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <Receipt className="h-3.5 w-3.5" />
            Recent Orders
          </h2>
          {orders.length === 0 ? (
            <p className="mt-2 rounded-xl border border-dashed border-slate-200 bg-slate-50 p-3 text-xs text-slate-500">
              Placed orders and live status updates will appear here.
            </p>
          ) : (
            <ul className="mt-2 space-y-1.5">
              {orders.map((ord) => {
                const selected = ord.id === selectedOrderId;
                return (
                  <li key={ord.id}>
                    <button
                      type="button"
                      onClick={() => onSelectOrder(ord.id)}
                      className={`flex w-full items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition-colors ${
                        selected
                          ? "border-orange-300 bg-orange-50 text-slate-900"
                          : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      <span className="font-medium">
                        {ord.restaurant_id} · ₹{ord.total}
                      </span>
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                        {ord.status}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>

      {/* Active Session Profile */}
      <div className="border-t border-slate-200 bg-slate-50 p-4">
        {profile ? (
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                <Shield className="h-3.5 w-3.5 text-emerald-600" />
                Active Session
              </span>
              <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-medium text-emerald-800 capitalize">
                {profile.diet}
              </span>
            </div>

            {profile.full_name && (
              <div className="text-xs font-semibold text-slate-900">
                {profile.full_name}
              </div>
            )}

            <div className="space-y-1 text-xs text-slate-600">
              <div className="flex items-center gap-1.5">
                <MapPin className="h-3.5 w-3.5 text-slate-400" />
                <span>{profile.city}</span>
                {profile.budget !== null && (
                  <span className="text-slate-400">· Budget ₹{profile.budget}</span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <UtensilsCrossed className="h-3.5 w-3.5 text-slate-400" />
                <span>
                  Allergens:{" "}
                  {profile.allergens.length > 0
                    ? profile.allergens.join(", ")
                    : "None"}
                </span>
              </div>
              {profile.default_address && (
                <div className="flex items-start gap-1.5">
                  <Home className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
                  <span className="break-words">{profile.default_address}</span>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setIsEditOpen(true)}
                disabled={isLoggingOut}
                className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50"
              >
                <Pencil className="h-3.5 w-3.5" />
                Edit Profile
              </button>
              <button
                type="button"
                onClick={onLogout}
                disabled={isLoggingOut}
                className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50"
              >
                <LogOut className="h-3.5 w-3.5" />
                {isLoggingOut ? "Signing out..." : "Sign Out"}
              </button>
            </div>
          </div>
        ) : (
          <button
            type="button"
            onClick={onOpenSetup}
            className="w-full rounded-xl bg-orange-500 px-3 py-2 text-xs font-semibold text-white hover:bg-orange-600"
          >
            Start Session
          </button>
        )}
      </div>

      {profile && (
        <ProfileEditModal
          isOpen={isEditOpen}
          profile={profile}
          onProfileUpdated={(updated) => onProfileUpdated?.(updated)}
          onClose={() => setIsEditOpen(false)}
        />
      )}
    </aside>
  );
}
