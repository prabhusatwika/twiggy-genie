# Twiggy Genie — System Architecture

## 1. Overview, Diagram & Stack

```mermaid
flowchart LR
  User["Browser (React 19 + Vite + EN/HI Voice)"] -->|"REST + SSE (/api/*)"| API["FastAPI App (backend/app/main.py)"]
  Eval["Evaluator / MCP Client"] -->|"POST /api/eval/token"| API
  Eval -->|"Streamable HTTP (/mcp + Bearer)"| MCP["MCP Server (mcp_server/server.py)"]
  API -->|"BearerAuthMCPMiddleware"| MCP
  API -->|"GenieAgentService (SSE)"| LLM["OpenAI-Compatible LLM (Gemini / Ollama)"]
  API -->|"MCP Client Loop"| MCP
  API -->|"SQLAlchemy Async"| DB["PostgreSQL 17 (11 Tables)"]
  MCP -->|"SQLAlchemy Async"| DB
```

- **Frontend:** Vite + React 19 + TypeScript + Tailwind CSS v4 (`frontend/`)
- **Backend:** FastAPI + Python 3.12 (`backend/`)
- **Database:** PostgreSQL 17 + SQLAlchemy 2.0 (async `psycopg` v3) + Alembic (`backend/alembic/`)
- **MCP Server:** Official Python MCP SDK (`FastMCP`) mounted at `/mcp` (`mcp_server/`)
- **Testing & Evals:** Pytest + `pytest-asyncio` + `httpx` (`backend/tests/`), Vitest + React Testing Library (`frontend/`), and the end-to-end harness (`evals/`)

## 2. Backend API Layers & CORS

- **Routers (`backend/app/api/`):**
  - `auth.py`: `/api/eval/token`, `/api/auth/register`, `/api/auth/login`, `/api/auth/me` (`GET`/`PATCH`), `/api/auth/revoke`
  - `catalog.py`: `GET /api/restaurants`, `GET /api/restaurants/{restaurant_id}/menu`
  - `cart.py`: `GET/DELETE /api/cart`, `POST /api/cart/items`, `PATCH/DELETE /api/cart/items/{dish_id}`
  - `orders.py`: `POST /api/orders/preview`, `POST /api/orders`, `GET /api/orders`, `GET /api/orders/{order_id}`, `POST /api/orders/{order_id}/cancel`
  - `chat.py`: `POST /api/chat`, `POST /api/chat/stream` (SSE)
  - `main.py`: `GET /health`, `CORSMiddleware` configured from `Settings.CORS_ORIGINS` (disallowing `*` in production), and `BearerAuthMCPMiddleware` mounted at `/`.

## 3. Authentication, Rate Limiting & Per-User Data Isolation

- **Web Users (`is_eval=False`):** Email normalized (`strip().lower()`), required `full_name` on registration (added via Alembic migration `0002_add_user_full_name` as nullable `users.full_name VARCHAR(120)` so existing/eval accounts remain compatible), Argon2id password hashing (`argon2-cffi` in `backend/app/core/security.py`), partial unique index `uq_users_email_not_null`. Login (`POST /api/auth/login`) returns `404` for unregistered emails and `401` for incorrect passwords while rejecting evaluation accounts.
- **Login Brute-Force Protection (`backend/app/core/rate_limit.py`):** `LoginRateLimiter` enforces an in-memory sliding window (`5` failed attempts per hashed normalized email and `15` per hashed client IP via `X-Forwarded-For` within `300s`, bounded to `10,000` buckets), returning HTTP `429` with `Retry-After` without storing raw credentials, emails, or IPs.
- **Eval Users (`is_eval=True`):** `POST /api/eval/token` creates an isolated user (`full_name=None`) and returns `{"token": "..."}`.
- **Bearer Tokens:** 256-bit `secrets.token_urlsafe(32)` tokens stored as SHA-256 digests in `api_tokens` with UTC `expires_at` and `revoked_at`. Every REST endpoint (`get_current_user`) and `/mcp` tool (`get_mcp_user_id`) resolves user identity exclusively from the Bearer token and scopes all queries by `user.id`.

## 4. PostgreSQL Schema & Catalog Discovery

- **11 Tables & Relationships:**
  - `users` ← `api_tokens` (`user_id`, `ON DELETE CASCADE`)
  - `users` ← `carts` (1:1 unique `user_id`), `carts` → `restaurants` (`restaurant_id`), `carts` ← `cart_items` → `dishes`
  - `users` ← `order_previews` → `restaurants` (single-use `confirmation_id` + `snapshot_hash` + `expires_at`)
  - `users` ← `orders` → `restaurants`, `orders` ← `order_items` → `dishes`, plus composite `(confirmation_id, user_id)` FK to `order_previews` and high-value confirmation CHECK constraint
  - `users` ← `conversations` (`state` JSONB) ← `conversation_messages` (role, content, `tool_calls`)
- **Catalog & ETA (`catalog_service.py`, `eta_service.py`):** Preserves `R001`–`R120` and `D0001`–`D3000`. Enforces diet (`veg`, `jain`, `eggetarian`, `nonveg`) and independent allergen exclusion (`dairy`, `gluten`, `soy`, `peanut`, `tree_nut`, `egg`, `shellfish`). Distance ETA uses Haversine distance (with city-centroid fallback) at `25 km/h` + `5 min` buffer + `min(prep_minutes)` for discovery or `max(prep_minutes)` for cart/order. Closed restaurants (`is_open = false`) cannot accept orders.

## 5. Cart, Order Placement & Lifecycle Simulator

- **Cart & Order (`cart_service.py`, `order_service.py`):** One restaurant per cart (`409` conflict unless `replace_cart=true`), consistent row locking (`carts → dishes → restaurants`), server-side ₹30 flat delivery fee, expiring single-use `confirmation_id` with SHA-256 canonical cart snapshot, and immutable `order_items`.
- **Lifecycle Simulator (`_reconcile_order_lifecycle()`):** Driven by cumulative elapsed time from `Order.created_at` (`ORDER_ACCEPT_SECONDS=15`, `ORDER_PREPARE_SECONDS=60`, `ORDER_OUT_FOR_DELIVERY_SECONDS=120`, `ORDER_DELIVER_SECONDS=180`, configurable and validated at startup). Executed under `SELECT ... FOR UPDATE` inside `track_order()`, `list_orders()`, and `cancel_order()` (before cancellation eligibility checks), advancing sequentially through `PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED` without ever advancing `CANCELLED` or `DELIVERED` orders.

## 6. MCP Streamable HTTP Server (`/mcp`)

- `mcp_server/server.py` exposes the 8 mandatory tools (`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) using stateless Streamable HTTP (`stateless_http=True`, `json_response=True`) and `TransportSecuritySettings` (`MCP_ALLOWED_HOSTS`).
- `mcp_server/auth.py` validates Bearer tokens on `/mcp` requests and propagates user identity via `ContextVar` (reset in `finally`), opening a fresh `AsyncSession` per tool call.

## 7. AI Agent Orchestration & Guardrails

- **Orchestrator (`backend/app/services/agent_service.py`):** Uses `OpenAICompatibleLLMClient` (`backend/app/services/llm_client.py`) with `AGENT_MAX_TOOL_ROUNDS=6` and `AGENT_HISTORY_LIMIT=20`, persisting `Conversation.state` (`pending_preview`, `delivery_address`, `last_order_id`, and advisory `workflow` stage/intent metadata).
- **Deterministic Guardrails:**
  - Intent-based cart mutation gate (`BROWSING_INTENT_ONLY`, `CLARIFICATION_REQUIRED`).
  - Menu-before-cart & semantic dish-intent gate (`DISH_NOT_IN_INSPECTED_MENU`, `DISH_INTENT_MISMATCH`), plus pre-call `get_menu` validation and duplicate-failing-call breaker (`DUPLICATE_FAILED_CALL`).
  - Two-turn exact-total confirmation for orders > ₹2,000 (`initial_confirm_turn_id != turn_id` + exact `confirmed_total`).
  - `<untrusted_restaurant_data>` wrapping on catalog descriptions and `_apply_reply_grounding_guard()` on assistant replies.

## 8. Frontend & Evaluation Architecture

- **Frontend (`frontend/src/`):** Connects via `apiClient.ts` (normalizing `VITE_API_BASE_URL`), provides 3-tab auth (`Quick Session`, `Sign In`, `Create Account`) in `SessionSetupModal.tsx` and profile updates in `ProfileEditModal.tsx`, renders SSE `POST /api/chat/stream` events (`tool_start`, `tool_result`, `preview`, `message`, `done`, `error`) with visible tool-execution status, uses turn-based top-anchored chat scrolling in `ChatPanel.tsx` (positioning new user questions near the top without jumping to the bottom of long replies), supports English (`en-IN`) and Hindi (`hi-IN`) Web Speech recognition and `speechSynthesis` in `voice.ts`, and manages live cart mutations, preview expiry countdowns, two-stage high-value confirmation, and order tracking/cancellation.
- **Evaluation Harness (`evals/`):** Loads the 40 intents directly from the read-only ZIP (`evals/loader.py`), runs multi-turn scenarios against the real FastAPI + `/mcp` app on `twiggy_genie_test` (`evals/runner.py`, `evals/security_scenarios.py`), and scores constraint violations and behavioral expectations (`evals/scorer.py`), keeping scripted and live results strictly separated.

## 9. Production Configuration, Trade-Offs & Limitations

- **Runtime vs. Test Settings (`backend/app/core/config.py`):** `DATABASE_URL`, `JWT_SECRET_KEY`, and `EVAL_API_SECRET` are required at startup and reject `CHANGE_ME` placeholders. `TEST_DATABASE_URL` is optional at runtime so production does not require a test database, while `async_test_database_url` still strictly enforces a separate `*test*` database when tests or `evals` run.
- **Database & Migrations:** Production requires persistent PostgreSQL 17, initialized with `alembic -c backend/alembic.ini upgrade head` (including `0002_add_user_full_name`) and `python -m backend.app.db.seed`.
- **Backend, MCP & SSE Routing:** `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000` serves `GET /health`, `/api/*`, and Streamable HTTP `/mcp` (protected by `BearerAuthMCPMiddleware` and `MCP_ALLOWED_HOSTS`). `POST /api/chat/stream` emits `text/event-stream` with `Cache-Control: no-cache` and `X-Accel-Buffering: no`; reverse proxies must disable buffering and allow idle timeouts above `LLM_TIMEOUT_SECONDS`.
- **Frontend Static Build:** `npm run build` compiles `frontend/dist/`, using `VITE_API_BASE_URL` (default `/api` for same-origin reverse-proxy setups, or an absolute API URL with matching `CORS_ORIGINS`).
- **LLM & Eval Secret Posture:** Local Ollama (`http://localhost:11434/v1`) is for development; production requires a reachable OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). Keep `EVAL_REQUIRE_SECRET=false` for competition evaluator compatibility, or set `EVAL_REQUIRE_SECRET=true` only when the evaluator is configured to send `X-Eval-Secret` (otherwise `POST /api/eval/token` returns `HTTP 401`).
- **Engineering Trade-Offs & Limitations:**
  - *In-memory `LoginRateLimiter`:* Avoids paid Redis/external stores and fits single-instance Render Free, meaning rate-limit counters reset on process restart and do not share state across multi-worker horizontal scaling.
  - *Distinct `401`/`404` login responses:* Improves UX by directing unregistered users to **Create Account** while keeping user IDs/metadata out of error bodies, trading off strict email-existence opacity.
  - *Render Free cold starts:* Free-tier backend instances spin down when idle, causing an initial ~30–45s wake-up delay before `/health` returns `200`.
  - *`sessionStorage` Bearer tokens:* Keeps tokens scoped to the browser tab and never rendered in the DOM, meaning sessions do not persist across closed browser tabs.
