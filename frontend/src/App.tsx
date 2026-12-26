import { useEffect, useRef, useState } from "react";
import {
  Loader2,
  MessageSquare,
  ShoppingBag,
  Sparkles,
  UtensilsCrossed,
} from "lucide-react";
import { CartOrderPanel } from "./components/CartOrderPanel";
import {
  ChatPanel,
  type ChatUiMessage,
  type ToolProgressItem,
} from "./components/ChatPanel";
import { SessionSetupModal } from "./components/SessionSetupModal";
import { Sidebar, type ConversationSummary } from "./components/Sidebar";
import {
  ApiClientError,
  cancelOrder,
  clearAuthToken,
  clearCart,
  getAuthToken,
  getCart,
  getMe,
  listOrders,
  removeCartItem,
  revokeToken,
  streamChat,
  trackOrder,
  updateCartItem,
} from "./lib/apiClient";
import type { VoiceLocale } from "./lib/voice";
import type {
  CartResponse,
  OrderResponse,
  PendingPreviewInfo,
  UserProfileResponse,
} from "./types/api";

type MobileTab = "conversations" | "chat" | "cart";

interface StoredConversation extends ConversationSummary {
  messages: ChatUiMessage[];
}

export default function App() {
  const [mobileTab, setMobileTab] = useState<MobileTab>("chat");
  const [profile, setProfile] = useState<UserProfileResponse | null>(null);
  const [isRestoring, setIsRestoring] = useState<boolean>(() => Boolean(getAuthToken()));
  const [isSetupOpen, setIsSetupOpen] = useState<boolean>(() => !getAuthToken());
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const [isLoggingOut, setIsLoggingOut] = useState(false);

  const [conversations, setConversations] = useState<StoredConversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatUiMessage[]>([]);
  const [deliveryAddress, setDeliveryAddress] = useState("");

  const [cart, setCart] = useState<CartResponse | null>(null);
  const [orders, setOrders] = useState<OrderResponse[]>([]);
  const [selectedOrderId, setSelectedOrderId] = useState<string | null>(null);
  const [activePreview, setActivePreview] = useState<PendingPreviewInfo | null>(null);
  const [previewAddress, setPreviewAddress] = useState<string | null>(null);
  const [awaitingHighValueConfirm, setAwaitingHighValueConfirm] = useState(false);
  const [isLoadingCart, setIsLoadingCart] = useState(false);
  const [isMutatingCart, setIsMutatingCart] = useState(false);
  const [isRefreshingOrder, setIsRefreshingOrder] = useState(false);
  const [cancellingOrderId, setCancellingOrderId] = useState<string | null>(null);
  const [cartError, setCartError] = useState<string | null>(null);
  const [orderError, setOrderError] = useState<string | null>(null);

  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingTools, setStreamingTools] = useState<ToolProgressItem[]>([]);
  const [streamingPreview, setStreamingPreview] = useState<PendingPreviewInfo | null>(null);
  const [streamingReply, setStreamingReply] = useState<string | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [selectedLanguage, setSelectedLanguage] = useState<VoiceLocale>("en-IN");

  const streamAbortRef = useRef<AbortController | null>(null);
  const isSendingRef = useRef(false);
  const activeRequestIdRef = useRef(0);
  const cartRequestIdRef = useRef(0);
  const ordersRequestIdRef = useRef(0);
  const isMutatingCartRef = useRef(false);

  const clearPreviewState = () => {
    setActivePreview(null);
    setPreviewAddress(null);
    setAwaitingHighValueConfirm(false);
  };

  const handleAuthExpired = (noticeMessage?: string) => {
    activeRequestIdRef.current += 1;
    cartRequestIdRef.current += 1;
    ordersRequestIdRef.current += 1;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    isSendingRef.current = false;
    isMutatingCartRef.current = false;
    setIsStreaming(false);
    setIsMutatingCart(false);
    clearAuthToken();
    setProfile(null);
    setCart(null);
    setOrders([]);
    setSelectedOrderId(null);
    setOrderError(null);
    setIsRefreshingOrder(false);
    setCancellingOrderId(null);
    clearPreviewState();
    setCartError(null);
    setConversations([]);
    setActiveConversationId(null);
    setMessages([]);
    setDeliveryAddress("");
    clearPreviewState();
    setStreamingTools([]);
    setStreamingPreview(null);
    setStreamingReply(null);
    setChatError(null);
    setSessionNotice(noticeMessage ?? "Your session has expired. Please sign in again.");
    setIsSetupOpen(true);
  };

  const refreshCart = async (signal?: AbortSignal) => {
    cartRequestIdRef.current += 1;
    const reqId = cartRequestIdRef.current;
    setIsLoadingCart(true);
    try {
      const nextCart = await getCart(signal);
      if (cartRequestIdRef.current === reqId && !signal?.aborted) {
        setCart(nextCart);
        setCartError(null);
      }
    } catch (err) {
      if (signal?.aborted || cartRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof ApiClientError) {
        setCartError(err.message);
      }
    } finally {
      if (cartRequestIdRef.current === reqId) {
        setIsLoadingCart(false);
      }
    }
  };

  const refreshOrders = async (signal?: AbortSignal) => {
    ordersRequestIdRef.current += 1;
    const reqId = ordersRequestIdRef.current;
    try {
      const nextOrders = await listOrders(signal);
      if (ordersRequestIdRef.current === reqId && !signal?.aborted) {
        setOrders(nextOrders);
        setSelectedOrderId((prev) => {
          if (prev && nextOrders.some((o) => o.id === prev)) {
            return prev;
          }
          return nextOrders[0]?.id ?? null;
        });
      }
    } catch (err) {
      if (signal?.aborted || ordersRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      }
    }
  };

  useEffect(() => {
    const token = getAuthToken();
    if (!token) {
      setIsRestoring(false);
      setIsSetupOpen(true);
      return;
    }

    const controller = new AbortController();
    getMe(controller.signal)
      .then((user) => {
        setProfile(user);
        setDeliveryAddress((prev) =>
          prev.trim() ? prev : (user.default_address ?? "")
        );
        setIsSetupOpen(false);
        void refreshCart(controller.signal);
        void refreshOrders(controller.signal);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          handleAuthExpired();
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsRestoring(false);
        }
      });

    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!activePreview) {
      return;
    }
    const expiresMs = Date.parse(activePreview.expires_at);
    if (Number.isNaN(expiresMs) || expiresMs <= Date.now()) {
      clearPreviewState();
      return;
    }
    const timer = window.setTimeout(() => {
      clearPreviewState();
    }, expiresMs - Date.now());
    return () => window.clearTimeout(timer);
  }, [activePreview]);

  useEffect(() => {
    return () => {
      streamAbortRef.current?.abort();
    };
  }, []);

  const handleDeliveryAddressChange = (nextAddress: string) => {
    setDeliveryAddress(nextAddress);
    if (activePreview && nextAddress.trim() !== (previewAddress ?? "")) {
      clearPreviewState();
    }
  };
  const syncDeliveryAddressFromProfile = (
    nextUser: UserProfileResponse,
    previousDefaultAddress?: string | null
  ) => {
    const nextDefault = nextUser.default_address ?? "";
    setDeliveryAddress((prev) => {
      const trimmedPrev = prev.trim();
      const trimmedOldDefault = (previousDefaultAddress ?? "").trim();
      if (!trimmedPrev || (trimmedOldDefault && trimmedPrev === trimmedOldDefault)) {
        if (activePreview && nextDefault.trim() !== (previewAddress ?? "")) {
          clearPreviewState();
        }
        return nextDefault;
      }
      return prev;
    });
  };

  const handleAuthenticated = (user: UserProfileResponse) => {
    setProfile(user);
    syncDeliveryAddressFromProfile(user, profile?.default_address);
    setSessionNotice(null);
    setIsSetupOpen(false);
    setChatError(null);
    setCartError(null);
    clearPreviewState();
    void refreshCart();
    void refreshOrders();
  };

  const handleProfileUpdated = (updated: UserProfileResponse) => {
    const prevDefault = profile?.default_address;
    setProfile(updated);
    syncDeliveryAddressFromProfile(updated, prevDefault);
  };

  const handleLogout = async () => {
    activeRequestIdRef.current += 1;
    cartRequestIdRef.current += 1;
    ordersRequestIdRef.current += 1;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setIsLoggingOut(true);
    try {
      await revokeToken();
    } catch {
      clearAuthToken();
    } finally {
      isSendingRef.current = false;
      isMutatingCartRef.current = false;
      setIsStreaming(false);
      setIsMutatingCart(false);
      setProfile(null);
      setCart(null);
      setOrders([]);
      setSelectedOrderId(null);
      setOrderError(null);
      setIsRefreshingOrder(false);
      setCancellingOrderId(null);
      clearPreviewState();
      setCartError(null);
      setConversations([]);
      setActiveConversationId(null);
      setMessages([]);
      setDeliveryAddress("");
      setChatError(null);
      setSessionNotice(null);
      setIsSetupOpen(true);
      setIsLoggingOut(false);
    }
  };

  const handleNewConversation = () => {
    activeRequestIdRef.current += 1;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setIsStreaming(false);
    isSendingRef.current = false;
    setActiveConversationId(null);
    setMessages([]);
    clearPreviewState();
    setStreamingTools([]);
    setStreamingPreview(null);
    setStreamingReply(null);
    setChatError(null);
    setMobileTab("chat");
  };

  const handleSelectConversation = (conversationId: string) => {
    if (conversationId === activeConversationId) {
      setMobileTab("chat");
      return;
    }
    activeRequestIdRef.current += 1;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    setIsStreaming(false);
    isSendingRef.current = false;
    const found = conversations.find((c) => c.id === conversationId);
    if (found) {
      setActiveConversationId(found.id);
      setMessages(found.messages);
      clearPreviewState();
      setStreamingTools([]);
      setStreamingPreview(null);
      setStreamingReply(null);
      setChatError(null);
      setMobileTab("chat");
    }
  };

  const handleUpdateCartQuantity = async (dishId: string, quantity: number) => {
    if (!profile || isMutatingCartRef.current) {
      return;
    }
    isMutatingCartRef.current = true;
    setIsMutatingCart(true);
    setCartError(null);
    cartRequestIdRef.current += 1;
    const reqId = cartRequestIdRef.current;
    try {
      const updated = await updateCartItem(dishId, { quantity });
      if (cartRequestIdRef.current === reqId) {
        setCart(updated);
        clearPreviewState();
      }
    } catch (err) {
      if (cartRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof Error) {
        setCartError(err.message);
      }
    } finally {
      isMutatingCartRef.current = false;
      setIsMutatingCart(false);
    }
  };

  const handleRemoveCartItem = async (dishId: string) => {
    if (!profile || isMutatingCartRef.current) {
      return;
    }
    isMutatingCartRef.current = true;
    setIsMutatingCart(true);
    setCartError(null);
    cartRequestIdRef.current += 1;
    const reqId = cartRequestIdRef.current;
    try {
      const updated = await removeCartItem(dishId);
      if (cartRequestIdRef.current === reqId) {
        setCart(updated);
        clearPreviewState();
      }
    } catch (err) {
      if (cartRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof Error) {
        setCartError(err.message);
      }
    } finally {
      isMutatingCartRef.current = false;
      setIsMutatingCart(false);
    }
  };

  const handleClearCart = async () => {
    if (!profile || isMutatingCartRef.current) {
      return;
    }
    isMutatingCartRef.current = true;
    setIsMutatingCart(true);
    setCartError(null);
    cartRequestIdRef.current += 1;
    const reqId = cartRequestIdRef.current;
    try {
      const updated = await clearCart();
      if (cartRequestIdRef.current === reqId) {
        setCart(updated);
        clearPreviewState();
      }
    } catch (err) {
      if (cartRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof Error) {
        setCartError(err.message);
      }
    } finally {
      isMutatingCartRef.current = false;
      setIsMutatingCart(false);
    }
  };

  const handleRequestPreview = async () => {
    if (!profile || isSendingRef.current) {
      return;
    }
    if (!deliveryAddress.trim()) {
      setCartError("Please enter a delivery address before previewing your order.");
      return;
    }
    setCartError(null);
    await handleSendMessage("Please preview my order.", { isPreviewRequest: true });
  };

  const handleConfirmOrder = async (exactTotal?: number) => {
    if (!profile || !activePreview || isSendingRef.current) {
      return;
    }
    const expiresMs = Date.parse(activePreview.expires_at);
    if (Number.isNaN(expiresMs) || expiresMs <= Date.now()) {
      clearPreviewState();
      setCartError("Order preview has expired. Please request a fresh preview.");
      return;
    }
    setCartError(null);

    if (activePreview.requires_high_value_confirm && awaitingHighValueConfirm) {
      if (exactTotal === undefined || exactTotal !== activePreview.total) {
        setCartError(`Please enter the exact total amount ₹${activePreview.total}.`);
        return;
      }
      await handleSendMessage(
        `Yes, I confirm the exact total of Rs ${exactTotal}.`,
        {
          confirmOrder: true,
          confirmedConfirmationId: activePreview.confirmation_id,
          confirmedTotal: exactTotal,
        }
      );
      return;
    }

    await handleSendMessage("Yes, confirm my order.", {
      confirmOrder: true,
      confirmedConfirmationId: activePreview.confirmation_id,
    });
  };

  const handleSelectOrder = (orderId: string) => {
    setSelectedOrderId(orderId);
    setOrderError(null);
    setMobileTab("cart");
  };

  const handleRefreshOrder = async (orderId: string) => {
    if (!profile || isRefreshingOrder) {
      return;
    }
    setIsRefreshingOrder(true);
    setOrderError(null);
    ordersRequestIdRef.current += 1;
    const reqId = ordersRequestIdRef.current;
    try {
      const updated = await trackOrder(orderId);
      if (ordersRequestIdRef.current === reqId) {
        setOrders((prev) => prev.map((o) => (o.id === updated.id ? updated : o)));
      }
    } catch (err) {
      if (ordersRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof Error) {
        setOrderError(err.message);
      }
    } finally {
      if (ordersRequestIdRef.current === reqId) {
        setIsRefreshingOrder(false);
      }
    }
  };

  const handleCancelOrder = async (orderId: string, reason?: string) => {
    if (!profile || cancellingOrderId !== null) {
      return;
    }
    setCancellingOrderId(orderId);
    setOrderError(null);
    ordersRequestIdRef.current += 1;
    const reqId = ordersRequestIdRef.current;
    try {
      const updated = await cancelOrder(orderId, { reason: reason?.trim() || null });
      if (ordersRequestIdRef.current === reqId) {
        setOrders((prev) => prev.map((o) => (o.id === updated.id ? updated : o)));
      }
    } catch (err) {
      if (ordersRequestIdRef.current !== reqId) {
        return;
      }
      if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
      } else if (err instanceof Error) {
        setOrderError(err.message);
      }
    } finally {
      setCancellingOrderId(null);
    }
  };

  const handleCancelStream = () => {
    streamAbortRef.current?.abort();
  };

  const handleSendMessage = async (
    text: string,
    options?: {
      confirmOrder?: boolean;
      confirmedConfirmationId?: string;
      confirmedTotal?: number;
      isPreviewRequest?: boolean;
    }
  ) => {
    if (!profile || isSendingRef.current) {
      return;
    }

    activeRequestIdRef.current += 1;
    const requestId = activeRequestIdRef.current;

    isSendingRef.current = true;
    setIsStreaming(true);
    setChatError(null);
    setStreamingTools([]);
    setStreamingPreview(null);
    setStreamingReply(null);

    const userMsg: ChatUiMessage = {
      id: `user-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      role: "user",
      content: text,
    };
    const nextWithUser = [...messages, userMsg];
    setMessages(nextWithUser);

    const controller = new AbortController();
    streamAbortRef.current = controller;

    let localTools: ToolProgressItem[] = [];
    let localPreview: PendingPreviewInfo | null = null;
    let localConvId = activeConversationId;
    let finalized = false;

    const isActiveRequest = () =>
      activeRequestIdRef.current === requestId && !controller.signal.aborted;

    try {
      await streamChat(
        {
          conversation_id: activeConversationId,
          message: text,
          delivery_address: deliveryAddress.trim() ? deliveryAddress.trim() : null,
          response_language: selectedLanguage,
          ...(options?.confirmOrder
            ? {
                confirm_order: true,
                confirmed_confirmation_id: options.confirmedConfirmationId ?? null,
                ...(options.confirmedTotal !== undefined
                  ? { confirmed_total: options.confirmedTotal }
                  : {}),
              }
            : {}),
        },
        (event) => {
          if (!isActiveRequest()) {
            return;
          }
          if (event.event === "tool_start") {
            localTools = [
              ...localTools,
              {
                tool_name: event.data.tool_name,
                status: "running",
                error_code: null,
              },
            ];
            setStreamingTools(localTools);
          } else if (event.event === "tool_result") {
            const updated = [...localTools];
            for (let i = updated.length - 1; i >= 0; i -= 1) {
              const item = updated[i];
              if (item && item.tool_name === event.data.tool_name && item.status === "running") {
                updated[i] = {
                  ...item,
                  status: event.data.is_error ? "error" : "done",
                  error_code: event.data.error_code,
                };
                break;
              }
            }
            localTools = updated;
            setStreamingTools(localTools);
            if (!event.data.is_error && event.data.tool_name === "add_to_cart") {
              clearPreviewState();
              void refreshCart();
            } else if (
              event.data.is_error &&
              event.data.tool_name === "preview_order" &&
              options?.isPreviewRequest
            ) {
              clearPreviewState();
            } else if (
              event.data.is_error &&
              event.data.tool_name === "place_order" &&
              event.data.error_code === "HIGH_VALUE_CONFIRMATION_REQUIRED"
            ) {
              setAwaitingHighValueConfirm(true);
            }
          } else if (event.event === "preview") {
            localPreview = event.data;
            setStreamingPreview(localPreview);
            setActivePreview(localPreview);
            setPreviewAddress(deliveryAddress.trim() || null);
            setAwaitingHighValueConfirm(false);
          } else if (event.event === "message") {
            localConvId = event.data.conversation_id;
            setActiveConversationId(localConvId);
            setStreamingReply(event.data.reply);
          } else if (event.event === "done") {
            if (finalized) {
              return;
            }
            finalized = true;
            localConvId = event.data.conversation_id;
            setActiveConversationId(localConvId);

            const assistantMsg: ChatUiMessage = {
              id: `assistant-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              role: "assistant",
              content: event.data.reply,
              toolEvents: localTools,
              preview: event.data.pending_preview ?? localPreview,
              orderId: event.data.order_id,
              orderStatus: event.data.order_status,
            };
            const updatedMessages = [...nextWithUser, assistantMsg];
            setMessages(updatedMessages);
            setConversations((prev) => {
              const existingIdx = prev.findIndex((c) => c.id === localConvId);
              if (existingIdx !== -1) {
                const copy = [...prev];
                const existing = copy[existingIdx];
                if (existing) {
                  copy[existingIdx] = { ...existing, messages: updatedMessages };
                }
                return copy;
              }
              return [
                {
                  id: localConvId!,
                  title: text.slice(0, 42),
                  messages: updatedMessages,
                },
                ...prev,
              ];
            });
            const resolvedPreview = event.data.order_id
              ? null
              : event.data.pending_preview ?? (options?.isPreviewRequest ? localPreview : null);
            setActivePreview(resolvedPreview);
            setPreviewAddress(resolvedPreview ? deliveryAddress.trim() || null : null);
            if (!resolvedPreview) {
              setAwaitingHighValueConfirm(false);
            } else if (
              event.data.tool_calls_executed.some(
                (t) =>
                  t.is_error &&
                  t.tool_name === "place_order" &&
                  t.error_code === "HIGH_VALUE_CONFIRMATION_REQUIRED"
              )
            ) {
              setAwaitingHighValueConfirm(true);
            }

            if (
              event.data.order_id ||
              event.data.tool_calls_executed.some(
                (t) => !t.is_error && (t.tool_name === "add_to_cart" || t.tool_name === "place_order")
              )
            ) {
              void refreshCart();
            }
            if (event.data.order_id) {
              setSelectedOrderId(event.data.order_id);
              void refreshOrders();
            }
          } else if (event.event === "error") {
            if (options?.isPreviewRequest) {
              clearPreviewState();
            }
            setChatError(event.data.message);
          }
        },
        controller.signal
      );

      if (isActiveRequest() && !finalized && localConvId) {
        setConversations((prev) =>
          prev.map((c) => (c.id === localConvId ? { ...c, messages: nextWithUser } : c))
        );
      }
    } catch (err) {
      if (activeRequestIdRef.current !== requestId) {
        return;
      }
      if (options?.isPreviewRequest) {
        clearPreviewState();
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        setChatError("Request cancelled.");
      } else if (err instanceof ApiClientError && err.isAuthError) {
        handleAuthExpired();
        setChatError("Session expired. Please start a new session.");
      } else if (err instanceof Error) {
        setChatError(err.message);
      } else {
        setChatError("Unable to complete chat request.");
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      if (activeRequestIdRef.current === requestId) {
        isSendingRef.current = false;
        setIsStreaming(false);
        setStreamingTools([]);
        setStreamingPreview(null);
        setStreamingReply(null);
      }
    }
  };

  return (
    <div className="flex h-screen flex-col bg-slate-50 text-slate-900">
      {/* Top Header */}
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-orange-500 text-white shadow-sm">
            <UtensilsCrossed className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-slate-900">
              Twiggy Genie
            </h1>
            <p className="text-xs text-slate-500">AI Food Ordering Assistant</p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {isRestoring ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Restoring session...
            </span>
          ) : profile ? (
            <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
              {profile.city} · <span className="capitalize">{profile.diet}</span>
            </span>
          ) : (
            <button
              type="button"
              onClick={() => setIsSetupOpen(true)}
              className="rounded-full bg-orange-500 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-orange-600"
            >
              Start Session
            </button>
          )}
        </div>
      </header>

      {/* Mobile Navigation Tabs */}
      <nav
        aria-label="Mobile view switcher"
        className="grid grid-cols-3 border-b border-slate-200 bg-white lg:hidden"
      >
        <button
          type="button"
          onClick={() => setMobileTab("conversations")}
          className={`flex items-center justify-center gap-1.5 py-2.5 text-xs font-medium ${
            mobileTab === "conversations"
              ? "border-b-2 border-orange-500 text-orange-600"
              : "text-slate-600"
          }`}
        >
          <MessageSquare className="h-4 w-4" />
          Chats
        </button>
        <button
          type="button"
          onClick={() => setMobileTab("chat")}
          className={`flex items-center justify-center gap-1.5 py-2.5 text-xs font-medium ${
            mobileTab === "chat"
              ? "border-b-2 border-orange-500 text-orange-600"
              : "text-slate-600"
          }`}
        >
          <Sparkles className="h-4 w-4" />
          Genie
        </button>
        <button
          type="button"
          onClick={() => setMobileTab("cart")}
          className={`flex items-center justify-center gap-1.5 py-2.5 text-xs font-medium ${
            mobileTab === "cart"
              ? "border-b-2 border-orange-500 text-orange-600"
              : "text-slate-600"
          }`}
        >
          <ShoppingBag className="h-4 w-4" />
          Cart
        </button>
      </nav>

      {/* 3-Column Responsive Workspace */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[270px_1fr_340px]">
        <Sidebar
          profile={profile}
          conversations={conversations}
          activeConversationId={activeConversationId}
          orders={orders}
          selectedOrderId={selectedOrderId}
          onSelectConversation={handleSelectConversation}
          onSelectOrder={handleSelectOrder}
          onNewConversation={handleNewConversation}
          onOpenSetup={() => setIsSetupOpen(true)}
          onLogout={handleLogout}
          onProfileUpdated={handleProfileUpdated}
          isLoggingOut={isLoggingOut}
          className={
            mobileTab === "conversations" ? "flex min-h-0" : "hidden lg:flex lg:min-h-0"
          }
        />

        <ChatPanel
          profile={profile}
          messages={messages}
          isStreaming={isStreaming}
          streamingTools={streamingTools}
          streamingPreview={streamingPreview}
          streamingReply={streamingReply}
          chatError={chatError}
          deliveryAddress={deliveryAddress}
          onDeliveryAddressChange={handleDeliveryAddressChange}
          voiceLocale={selectedLanguage}
          onVoiceLocaleChange={setSelectedLanguage}
          onSendMessage={handleSendMessage}
          onCancelStream={handleCancelStream}
          onOpenSetup={() => setIsSetupOpen(true)}
          className={mobileTab === "chat" ? "flex min-h-0" : "hidden lg:flex lg:min-h-0"}
        />

        <CartOrderPanel
          isAuthenticated={Boolean(profile)}
          cart={cart}
          activePreview={activePreview}
          awaitingHighValueConfirm={awaitingHighValueConfirm}
          deliveryAddress={deliveryAddress}
          isLoadingCart={isLoadingCart}
          isMutatingCart={isMutatingCart}
          isStreaming={isStreaming}
          cartError={cartError}
          orders={orders}
          selectedOrderId={selectedOrderId}
          isRefreshingOrder={isRefreshingOrder}
          cancellingOrderId={cancellingOrderId}
          orderError={orderError}
          onUpdateQuantity={handleUpdateCartQuantity}
          onRemoveItem={handleRemoveCartItem}
          onClearCart={handleClearCart}
          onRequestPreview={handleRequestPreview}
          onConfirmOrder={handleConfirmOrder}
          onRefreshOrder={handleRefreshOrder}
          onCancelOrder={handleCancelOrder}
          className={mobileTab === "cart" ? "flex min-h-0" : "hidden lg:flex lg:min-h-0"}
        />
      </main>

      <SessionSetupModal
        isOpen={isSetupOpen}
        onAuthenticated={handleAuthenticated}
        onClose={() => setIsSetupOpen(false)}
        canDismiss={Boolean(profile)}
        notice={sessionNotice}
      />
    </div>
  );
}
