import { useEffect, useState } from "react";
import {
  AlertCircle,
  Clock,
  Loader2,
  Minus,
  Plus,
  RefreshCw,
  ShieldCheck,
  ShoppingBag,
  Trash2,
} from "lucide-react";
import type { CartResponse, OrderResponse, PendingPreviewInfo } from "../types/api";

interface CartOrderPanelProps {
  isAuthenticated: boolean;
  cart: CartResponse | null;
  activePreview: PendingPreviewInfo | null;
  awaitingHighValueConfirm: boolean;
  deliveryAddress: string;
  isLoadingCart: boolean;
  isMutatingCart: boolean;
  isStreaming: boolean;
  cartError: string | null;
  orders: OrderResponse[];
  selectedOrderId: string | null;
  isRefreshingOrder: boolean;
  cancellingOrderId: string | null;
  orderError: string | null;
  onUpdateQuantity: (dishId: string, quantity: number) => void;
  onRemoveItem: (dishId: string) => void;
  onClearCart: () => void;
  onRequestPreview: () => void;
  onConfirmOrder: (exactTotal?: number) => void;
  onRefreshOrder: (orderId: string) => void;
  onCancelOrder: (orderId: string, reason?: string) => void;
  className?: string;
}

function formatPreviewCountdown(expiresAtIso: string, nowMs: number): string {
  const expiresMs = Date.parse(expiresAtIso);
  if (Number.isNaN(expiresMs)) {
    return "00:00";
  }
  const remainingSeconds = Math.max(0, Math.ceil((expiresMs - nowMs) / 1000));
  const mins = Math.floor(remainingSeconds / 60);
  const secs = remainingSeconds % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function CartOrderPanel({
  isAuthenticated,
  cart,
  activePreview,
  awaitingHighValueConfirm,
  deliveryAddress,
  isLoadingCart,
  isMutatingCart,
  isStreaming,
  cartError,
  orders,
  selectedOrderId,
  isRefreshingOrder,
  cancellingOrderId,
  orderError,
  onUpdateQuantity,
  onRemoveItem,
  onClearCart,
  onRequestPreview,
  onConfirmOrder,
  onRefreshOrder,
  onCancelOrder,
  className = "",
}: CartOrderPanelProps) {
  const [exactTotalInput, setExactTotalInput] = useState("");
  const [confirmCancelId, setConfirmCancelId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const items = cart?.items ?? [];
  const itemCount = cart?.item_count ?? 0;
  const trackedOrder =
    orders.find((o) => o.id === selectedOrderId) ?? orders[0] ?? null;
  const canCancelTrackedOrder =
    trackedOrder !== null &&
    (trackedOrder.status === "PLACED" || trackedOrder.status === "ACCEPTED");

  useEffect(() => {
    setExactTotalInput("");
  }, [activePreview?.confirmation_id, awaitingHighValueConfirm]);

  useEffect(() => {
    setConfirmCancelId(null);
  }, [trackedOrder?.id, trackedOrder?.status]);

  useEffect(() => {
    if (!activePreview?.expires_at) {
      return;
    }
    const expiresMs = Date.parse(activePreview.expires_at);
    setNowMs(Date.now());
    if (Number.isNaN(expiresMs) || expiresMs <= Date.now()) {
      return;
    }
    const timerId = window.setInterval(() => {
      const current = Date.now();
      setNowMs(current);
      if (current >= expiresMs) {
        window.clearInterval(timerId);
      }
    }, 1000);
    return () => window.clearInterval(timerId);
  }, [activePreview?.confirmation_id, activePreview?.expires_at]);

  return (
    <aside
      aria-label="Cart and Order Summary"
      className={`flex min-h-0 flex-col border-l border-slate-200 bg-white ${className}`}
    >
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
        <h2 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600">
          <ShoppingBag className="h-4 w-4 text-orange-500" />
          Cart &amp; Order Summary
        </h2>
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
          {itemCount} {itemCount === 1 ? "item" : "items"}
        </span>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {cartError && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700"
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{cartError}</span>
          </div>
        )}

        {isLoadingCart && !cart ? (
          <div className="flex items-center justify-center gap-2 rounded-2xl border border-slate-200 bg-slate-50 p-6 text-xs text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin text-orange-500" />
            <span>Loading cart...</span>
          </div>
        ) : items.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-slate-200 bg-slate-50 p-6 text-center">
            <ShoppingBag className="mx-auto h-8 w-8 text-slate-300" />
            <p className="mt-2 text-sm font-medium text-slate-700">
              Your cart is empty
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {isAuthenticated
                ? "Dishes you add via Genie will appear here with live pricing and ETA."
                : "Start a session to build your cart and preview orders."}
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {/* Restaurant Header & Clear */}
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-sm font-semibold text-slate-900">
                  {cart?.restaurant_name ?? "Selected Restaurant"}
                </p>
                {cart?.eta_minutes !== null && cart?.eta_minutes !== undefined && (
                  <p className="mt-0.5 flex items-center gap-1 text-xs text-slate-500">
                    <Clock className="h-3.5 w-3.5 text-slate-400" />
                    Est. {cart.eta_minutes} min
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={onClearCart}
                disabled={isMutatingCart}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-100 disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear Cart
              </button>
            </div>

            {/* Cart Items */}
            <ul className="space-y-2.5">
              {items.map((item) => (
                <li
                  key={item.dish_id}
                  className="rounded-xl border border-slate-200 bg-slate-50/70 p-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-slate-900">
                        {item.dish_name}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        ₹{item.unit_price} each ·{" "}
                        <span className="capitalize">{item.veg_type}</span> · Spice{" "}
                        {item.spice_level}/5
                      </p>
                    </div>
                    <span className="text-sm font-semibold text-slate-900">
                      ₹{item.line_total}
                    </span>
                  </div>

                  <div className="mt-2.5 flex items-center justify-between">
                    <div className="inline-flex items-center rounded-lg border border-slate-200 bg-white">
                      <button
                        type="button"
                        aria-label={`Decrease quantity of ${item.dish_name}`}
                        disabled={isMutatingCart}
                        onClick={() =>
                          onUpdateQuantity(item.dish_id, item.quantity - 1)
                        }
                        className="p-1.5 text-slate-600 hover:bg-slate-100 disabled:opacity-50"
                      >
                        <Minus className="h-3.5 w-3.5" />
                      </button>
                      <span
                        aria-label={`Quantity of ${item.dish_name}`}
                        className="min-w-[2rem] text-center text-xs font-semibold text-slate-900"
                      >
                        {item.quantity}
                      </span>
                      <button
                        type="button"
                        aria-label={`Increase quantity of ${item.dish_name}`}
                        disabled={isMutatingCart}
                        onClick={() =>
                          onUpdateQuantity(item.dish_id, item.quantity + 1)
                        }
                        className="p-1.5 text-slate-600 hover:bg-slate-100 disabled:opacity-50"
                      >
                        <Plus className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <button
                      type="button"
                      aria-label={`Remove ${item.dish_name}`}
                      disabled={isMutatingCart}
                      onClick={() => onRemoveItem(item.dish_id)}
                      className="text-xs font-medium text-rose-600 hover:text-rose-700 disabled:opacity-50"
                    >
                      Remove
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Order Summary */}
        <div className="rounded-2xl border border-slate-200 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Order Summary
          </h3>
          <dl className="mt-3 space-y-2 text-xs text-slate-600">
            <div className="flex justify-between">
              <dt>Subtotal</dt>
              <dd className="font-medium text-slate-900">
                ₹{cart?.subtotal ?? 0}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt>Delivery Fee</dt>
              <dd className="font-medium text-slate-900">
                ₹{cart?.delivery_fee ?? 0}
              </dd>
            </div>
            <div className="flex justify-between border-t border-slate-100 pt-2 text-sm font-semibold text-slate-900">
              <dt>Estimated Total</dt>
              <dd>₹{cart?.estimated_total ?? 0}</dd>
            </div>
          </dl>
        </div>

        {/* Preview Order Action & Authoritative Preview Card */}
        {items.length > 0 && (
          <button
            type="button"
            onClick={onRequestPreview}
            disabled={!isAuthenticated || isMutatingCart || isStreaming}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-orange-500 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-orange-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isStreaming ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Updating Preview...
              </>
            ) : (
              <>
                <ShieldCheck className="h-4 w-4" />
                Preview Order
              </>
            )}
          </button>
        )}

        {activePreview ? (
          <div
            aria-label="Active Order Preview"
            className="rounded-2xl border border-orange-200 bg-orange-50/70 p-4 text-xs text-slate-700"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-slate-900">
                Order Preview (Not Placed)
              </span>
              <span className="rounded-full bg-orange-100 px-2 py-0.5 text-[10px] font-medium text-orange-800">
                Expires in {formatPreviewCountdown(activePreview.expires_at, nowMs)}
              </span>
            </div>
            <p className="mt-1.5 font-medium text-slate-900">
              {activePreview.restaurant_name}
            </p>
            <dl className="mt-2 space-y-1">
              <div className="flex justify-between">
                <dt>Subtotal</dt>
                <dd>₹{activePreview.subtotal}</dd>
              </div>
              <div className="flex justify-between">
                <dt>Delivery Fee</dt>
                <dd>₹{activePreview.delivery_fee}</dd>
              </div>
              <div className="flex justify-between font-semibold text-slate-900">
                <dt>Preview Total</dt>
                <dd>₹{activePreview.total}</dd>
              </div>
              <div className="flex justify-between text-slate-500">
                <dt>Estimated ETA</dt>
                <dd>{activePreview.eta_minutes} min</dd>
              </div>
            </dl>
            {activePreview.requires_high_value_confirm && !awaitingHighValueConfirm && (
              <p className="mt-2 rounded-lg bg-amber-100/80 px-2.5 py-1.5 font-medium text-amber-900">
                High-value order (&gt; ₹2,000): requires two-step confirmation.
              </p>
            )}

            {activePreview.requires_high_value_confirm && awaitingHighValueConfirm ? (
              <div className="mt-3 space-y-2 rounded-xl border border-amber-300 bg-amber-50 p-3">
                <p className="font-semibold text-amber-950">
                  Second Confirmation Required
                </p>
                <p className="text-amber-900">
                  Enter the exact preview total{" "}
                  <span className="font-semibold">₹{activePreview.total}</span>{" "}
                  to authorize placement.
                </p>
                <input
                  type="number"
                  min={1}
                  step={1}
                  aria-label="Confirm exact total"
                  placeholder={`Enter ${activePreview.total}`}
                  value={exactTotalInput}
                  onChange={(e) => setExactTotalInput(e.target.value)}
                  disabled={isStreaming || isMutatingCart}
                  className="w-full rounded-lg border border-amber-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-orange-500 focus:outline-none"
                />
                <button
                  type="button"
                  disabled={
                    isStreaming ||
                    isMutatingCart ||
                    Number(exactTotalInput.trim()) !== activePreview.total
                  }
                  onClick={() => onConfirmOrder(Number(exactTotalInput.trim()))}
                  className="flex w-full items-center justify-center gap-1.5 rounded-xl bg-amber-600 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-amber-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Confirm Exact Total &amp; Place Order
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={isStreaming || isMutatingCart}
                onClick={() => onConfirmOrder()}
                className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <ShieldCheck className="h-4 w-4" />
                Confirm &amp; Place Order
              </button>
            )}
          </div>
        ) : (
          <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
            <div className="flex items-center gap-1.5 font-semibold text-slate-800">
              <ShieldCheck className="h-4 w-4 text-emerald-600" />
              Preview &amp; Confirmation
            </div>
            <p className="mt-1">
              {deliveryAddress.trim()
                ? "Click Preview Order to lock in an expiring 5-minute summary before placing your order."
                : "Enter a delivery address in chat, then click Preview Order."}
              {orders.length > 0 ? ` (${orders.length} order(s) in session)` : ""}
            </p>
          </div>
        )}

        {/* Order Tracking & Cancellation */}
        {trackedOrder && (
          <div
            aria-label="Order Tracking"
            className="rounded-2xl border border-slate-200 bg-white p-4 text-xs text-slate-700"
          >
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-semibold uppercase tracking-wider text-slate-600">
                Order Status
              </h3>
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-800">
                {trackedOrder.status}
              </span>
            </div>

            {orderError && (
              <div
                role="alert"
                className="mt-2 flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs text-rose-700"
              >
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                <span>{orderError}</span>
              </div>
            )}

            <div className="mt-2 space-y-1">
              <p className="font-medium text-slate-900">
                Restaurant {trackedOrder.restaurant_id} · ₹{trackedOrder.total}
              </p>
              <p className="text-slate-500">ETA: {trackedOrder.eta_minutes} min</p>
              {trackedOrder.items.length > 0 && (
                <ul className="mt-1.5 space-y-0.5 text-slate-600">
                  {trackedOrder.items.map((oi) => (
                    <li key={oi.dish_id} className="flex justify-between">
                      <span>
                        {oi.dish_name} × {oi.quantity}
                      </span>
                      <span>₹{oi.line_total}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onRefreshOrder(trackedOrder.id)}
                disabled={isRefreshingOrder}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${isRefreshingOrder ? "animate-spin" : ""}`}
                />
                {isRefreshingOrder ? "Refreshing..." : "Refresh Status"}
              </button>

              {canCancelTrackedOrder &&
                (confirmCancelId === trackedOrder.id ? (
                  <div className="flex flex-1 gap-1.5">
                    <button
                      type="button"
                      disabled={cancellingOrderId === trackedOrder.id}
                      onClick={() => onCancelOrder(trackedOrder.id, "Customer requested cancellation")}
                      className="flex-1 rounded-lg bg-rose-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                    >
                      {cancellingOrderId === trackedOrder.id ? "Cancelling..." : "Confirm Cancel"}
                    </button>
                    <button
                      type="button"
                      disabled={cancellingOrderId === trackedOrder.id}
                      onClick={() => setConfirmCancelId(null)}
                      className="rounded-lg border border-slate-200 px-2 py-1.5 text-xs text-slate-600 hover:bg-slate-50"
                    >
                      Keep
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    disabled={cancellingOrderId !== null}
                    onClick={() => setConfirmCancelId(trackedOrder.id)}
                    className="rounded-lg border border-rose-200 px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                  >
                    Cancel Order
                  </button>
                ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
