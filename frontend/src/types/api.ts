/** TypeScript API and SSE contracts matching FastAPI Pydantic schemas. */

export type DietProfile = "veg" | "jain" | "eggetarian" | "nonveg";

export type Allergen =
  | "dairy"
  | "gluten"
  | "soy"
  | "peanut"
  | "tree_nut"
  | "egg"
  | "shellfish";

export type OrderStatus =
  | "PLACED"
  | "ACCEPTED"
  | "PREPARING"
  | "OUT_FOR_DELIVERY"
  | "DELIVERED"
  | "CANCELLED";

// --- Auth ---

export interface EvalTokenRequest {
  diet: DietProfile;
  allergens?: Allergen[];
  city: string;
  budget?: number | null;
}

export interface EvalTokenResponse {
  token: string;
}

export interface RegisterRequest {
  full_name: string;
  email: string;
  password: string;
  diet?: DietProfile;
  allergens?: Allergen[];
  city: string;
  budget?: number | null;
  default_address?: string | null;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface UserProfileResponse {
  id: string;
  is_eval: boolean;
  full_name: string | null;
  diet: DietProfile;
  allergens: string[];
  city: string;
  budget: number | null;
  default_address: string | null;
  created_at: string;
}

export interface AuthSessionResponse {
  token: string;
  user: UserProfileResponse;
}

export interface UpdateProfileRequest {
  full_name?: string;
  diet?: DietProfile;
  allergens?: Allergen[];
  city?: string;
  budget?: number | null;
  default_address?: string | null;
}

export interface TokenRevokeResponse {
  revoked: boolean;
}

// --- Catalog ---

export interface RestaurantSummary {
  id: string;
  name: string;
  city: string;
  cuisine: string;
  description: string;
  rating: string | number;
  open_hours: string;
  is_open: boolean;
  can_order: boolean;
  price_band: number;
  estimated_eta_minutes: number;
  eta_is_estimated: boolean;
  used_city_fallback: boolean;
  compatible_dish_count: number;
}

export interface RestaurantResponse {
  city: string;
  used_city_fallback: boolean;
  total: number;
  restaurants: RestaurantSummary[];
}

export interface DishResponse {
  id: string;
  restaurant_id: string;
  name: string;
  veg_type: string;
  jain_friendly: boolean;
  spice_level: number;
  allergens: string[];
  price: number;
  prep_minutes: number;
  rating: string | number;
  delivery_eta_minutes: number;
}

export interface MenuResponse {
  restaurant_id: string;
  restaurant_name: string;
  city: string;
  cuisine: string;
  description: string;
  is_open: boolean;
  can_order: boolean;
  open_hours: string;
  price_band: number;
  rating: string | number;
  used_city_fallback: boolean;
  total_dishes: number;
  dishes: DishResponse[];
}

// --- Cart ---

export interface AddToCartRequest {
  dish_id: string;
  quantity?: number;
  replace_cart?: boolean;
}

export interface UpdateCartItemRequest {
  quantity: number;
}

export interface CartItemResponse {
  dish_id: string;
  dish_name: string;
  veg_type: string;
  jain_friendly: boolean;
  spice_level: number;
  allergens: string[];
  quantity: number;
  unit_price: number;
  prep_minutes: number;
  line_total: number;
}

export interface CartResponse {
  cart_id: string | null;
  restaurant_id: string | null;
  restaurant_name: string | null;
  is_open: boolean | null;
  items: CartItemResponse[];
  item_count: number;
  subtotal: number;
  delivery_fee: number;
  estimated_total: number;
  eta_minutes: number | null;
  used_city_fallback: boolean;
}

// --- Orders ---

export interface PreviewOrderRequest {
  delivery_address?: string | null;
  delivery_lat?: number | null;
  delivery_lng?: number | null;
}

export interface PreviewOrderItem {
  dish_id: string;
  dish_name: string;
  quantity: number;
  unit_price: number;
  line_total: number;
}

export interface OrderPreviewResponse {
  confirmation_id: string;
  restaurant_id: string;
  restaurant_name: string;
  delivery_address: string;
  items: PreviewOrderItem[];
  subtotal: number;
  delivery_fee: number;
  total: number;
  eta_minutes: number;
  requires_high_value_confirm: boolean;
  expires_at: string;
  snapshot_hash: string;
}

export interface PlaceOrderRequest {
  confirmation_id: string;
  delivery_address?: string | null;
  high_value_confirmed?: boolean;
  confirmed_total?: number | null;
}

export interface CancelOrderRequest {
  reason?: string | null;
}

export interface OrderItemResponse {
  dish_id: string;
  dish_name: string;
  quantity: number;
  unit_price: number;
  line_total: number;
}

export interface OrderResponse {
  id: string;
  restaurant_id: string;
  confirmation_id: string;
  delivery_address: string;
  subtotal: number;
  delivery_fee: number;
  total: number;
  eta_minutes: number;
  status: OrderStatus;
  high_value_confirmed_at: string | null;
  cancel_reason: string | null;
  cancelled_at: string | null;
  created_at: string;
  items: OrderItemResponse[];
}

// --- Chat & SSE ---

export interface ChatRequest {
  conversation_id?: string | null;
  message: string;
  delivery_address?: string | null;
  response_language?: "en-IN" | "hi-IN" | null;
  confirm_order?: boolean;
  confirmed_confirmation_id?: string | null;
  confirmed_total?: number | null;
}

export interface PendingPreviewInfo {
  confirmation_id: string;
  restaurant_id: string;
  restaurant_name: string;
  subtotal: number;
  delivery_fee: number;
  total: number;
  eta_minutes: number;
  requires_high_value_confirm: boolean;
  expires_at: string;
  delivery_address: string;
}

export interface ToolTraceItem {
  tool_name: string;
  arguments: Record<string, unknown>;
  is_error: boolean;
  error_code: string | null;
}

export interface ChatResponse {
  conversation_id: string;
  reply: string;
  pending_preview: PendingPreviewInfo | null;
  order_id: string | null;
  order_status: string | null;
  tool_calls_executed: ToolTraceItem[];
}

export interface ToolStartEventData {
  tool_name: string;
  arguments: Record<string, unknown>;
}

export interface ToolResultEventData {
  tool_name: string;
  is_error: boolean;
  error_code: string | null;
}

export interface ChatMessageEventData {
  conversation_id: string;
  reply: string;
}

export interface ChatStreamErrorData {
  code: string;
  message: string;
}

export type ChatStreamEvent =
  | { event: "tool_start"; data: ToolStartEventData }
  | { event: "tool_result"; data: ToolResultEventData }
  | { event: "preview"; data: PendingPreviewInfo }
  | { event: "message"; data: ChatMessageEventData }
  | { event: "done"; data: ChatResponse }
  | { event: "error"; data: ChatStreamErrorData }
  | { event: "unknown"; rawEvent: string; data: unknown };
