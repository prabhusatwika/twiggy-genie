# Twiggy Genie

AI-powered food ordering assistant and commerce platform built for the **India AI Open — Round 2 (AI Engineer - Build)** challenge.

- **Live Frontend (Cloudflare Pages):** https://twiggy-genie-ab7.pages.dev
- **Live Backend & MCP (Render Free):** https://twiggy-genie-8i86.onrender.com (Health: `/health`, Remote MCP: `/mcp`)

> **Cold-Start Note (Render Free):** The backend runs on Render's free tier and spins down after inactivity. The first request after idle periods may take ~30–45 seconds (showing Render's loading interstitial) before returning `200 {"status":"ok"}`.

## Reviewer Access Instructions

There are **no pre-seeded user accounts** in the database (only the 120 restaurants and 3,000 dishes are seeded). Reviewers can test the live app immediately using either flow in the session modal:

1. **Quick Session (Default):** Choose dietary preference, allergens, city, and optional budget, then click **Start Ordering Session** (`POST /api/eval/token`, no email or password required).
2. **Create Account / Sign In:** Switch to **Create Account**, enter your Full Name, email, password (min 8 characters), dietary profile, city, optional budget, and optional delivery address (`POST /api/auth/register`). You can subsequently sign out, test invalid/unregistered login (`401`/`404`), sign back in (`POST /api/auth/login`), and edit your profile via **Edit Profile** (`PATCH /api/auth/me`).

## Feature Status (M1–M6)

| Milestone | Scope | Status | Verification |
| :--- | :--- | :---: | :--- |
| **M1: Auth & Profiles** | Registration (`full_name`), login (`401`/`404`, `429` rate limit), Argon2id, `GET`/`PATCH /api/auth/me`, token revocation, eval tokens, per-user isolation | **Complete** | `test_auth.py` (13 tests) + frontend tests + live smoke test |
| **M2: Catalog & Lifecycle** | Search/menu filters, distance ETA, single-restaurant cart, preview/place order, closed-restaurant block, elapsed-time lifecycle simulator | **Complete** | Backend pytest suite (`180 passed`) + live smoke test |
| **M3: Remote MCP Server** | Streamable HTTP at `/mcp`, Bearer token auth, all 8 exact typed tools | **Complete** | Backend MCP & integration tests |
| **M4: AI Agent & Guardrails** | `GenieAgentService` SSE streaming, workflow state, intent gate, menu-before-cart, grounding, prompt-injection isolation, > ₹2,000 confirmation | **Complete** | `40/40` scripted eval + backend tests + live Gemini smoke test |
| **M5: Frontend UX & Voice** | 3-tab auth modal, `ProfileEditModal`, turn-based top-anchored chat scroll, live preview countdown, EN/HI voice input & TTS, responsive layout | **Complete** | `39` Vitest tests + `tsc -b` + `vite build` + live smoke test |
| **M6: Evaluation Harness** | 40-intent + 2-security-scenario evaluator (`evals/`) | **Complete** | `40/40` scripted, `2/2` scripted security, `llama3.2:latest` live subset |

## Implemented Features

- **User Authentication & Profiles (M1):** Email/password registration with required `full_name` (`POST /api/auth/register`), login with distinct `401` (wrong password) / `404` (unknown email) responses and sliding-window brute-force rate limiting (`429` + `Retry-After`) (`POST /api/auth/login`), Argon2id password hashing, profile retrieval/updates (`GET` / `PATCH /api/auth/me`), token revocation (`POST /api/auth/revoke`), and isolated evaluation-token provisioning (`POST /api/eval/token`).
- **Catalog Discovery, Distance ETA & Order Lifecycle (M2):** Restaurant and menu search with cuisine, diet (`veg`, `jain`, `eggetarian`, `nonveg`), allergen, price, spice (`0–5`), rating, open-status, and Haversine distance-based ETA filters; per-user carts; order preview/placement; and an elapsed-time order lifecycle simulator (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`).
- **Remote MCP Server (M3):** Official Python MCP SDK Streamable HTTP server mounted at `/mcp` with per-user Bearer token authentication and all 8 mandatory typed commerce tools.
- **Conversational AI Agent (M4):** Multi-turn `GenieAgentService` (`POST /api/chat` and SSE `POST /api/chat/stream`) using the 8 MCP tools, persistent `Conversation.state` workflow tracking, intent-based cart gating, visible tool execution, and turn-based top-anchored chat scrolling in the web UI.
- **Deterministic Guardrails (M5):** Backend-enforced diet/allergen filtering, closed-restaurant blocking, menu-before-cart & semantic dish-intent validation, two-turn exact-total confirmation for orders > ₹2,000, and `<untrusted_restaurant_data>` prompt-injection isolation.
- **Evaluation Harness (M6):** Reproducible end-to-end evaluator (`evals/`) covering all 40 dataset intents plus dedicated prompt-injection security scenarios (`SEC-R007`, `SEC-R023`).

## Technology Stack

- **Backend:** FastAPI, Python 3.12, SQLAlchemy 2.0 (async), Alembic, PostgreSQL 17 (`psycopg` v3), `argon2-cffi`, `httpx`
- **MCP Server:** Official Python `mcp` SDK (`FastMCP`, stateless Streamable HTTP at `/mcp`)
- **Frontend:** Vite, React 19, TypeScript, Tailwind CSS v4, Lucide React, Vitest, React Testing Library
- **LLM Adapter:** OpenAI-compatible ChatCompletions (`LLM_BASE_URL`, supporting local Ollama or cloud providers)

## Setup & Startup

### 1. Environment Variables
Copy `.env.example` to `.env` and set non-placeholder values for `DATABASE_URL`, `JWT_SECRET_KEY`, `EVAL_API_SECRET`, `LLM_BASE_URL`, `LLM_MODEL`, `MCP_ALLOWED_HOSTS`, and `CORS_ORIGINS`. `TEST_DATABASE_URL` is optional during normal application startup and is only required when running `pytest` or `evals`.

### 2. Python Virtual Environment & Backend Dependencies
Requires **Python 3.12+**. Create and activate a virtual environment (Windows PowerShell), then install backend dependencies:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 3. PostgreSQL & Migrations
Create databases `twiggy_genie` and `twiggy_genie_test`, then apply migrations and seed the catalog from the read-only source archive (`data/source/1797832421911-twiggy_genie_v1.zip`):
```powershell
# Apply schema migration
alembic -c backend/alembic.ini upgrade head

# Seed 120 restaurants (R001-R120) and 3,000 dishes (D0001-D3000)
python -m backend.app.db.seed
```

### 4. Backend & MCP Server Startup
The FastAPI application mounts the remote MCP Streamable HTTP server at `/mcp` (`http://localhost:8000/mcp`):
```powershell
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```
Health check: `GET http://localhost:8000/health` → `{"status": "ok"}`.

### 5. Frontend Installation & Startup
```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173 (proxies /api to http://127.0.0.1:8000)
npm run build    # Production bundle in frontend/dist/
```

## Evaluation Token Contract (`POST /api/eval/token`)

```http
POST /api/eval/token
Content-Type: application/json

{"diet":"veg","allergens":[],"city":"Hyderabad","budget":500}
```
Returns `200 OK` with `{"token": "..."}`. Use `Authorization: Bearer <token>` for both REST endpoints and `/mcp`.

- **Competition evaluation compatibility (`EVAL_REQUIRE_SECRET=false`, default):** Allows `POST /api/eval/token` without an `X-Eval-Secret` header so automated competition evaluators can mint tokens using the documented contract.
- **Operator-controlled deployments (`EVAL_REQUIRE_SECRET=true`):** Requires callers to send `X-Eval-Secret` matching `EVAL_API_SECRET`. **Warning:** Enabling `EVAL_REQUIRE_SECRET=true` without providing `X-Eval-Secret` to the evaluator will cause `POST /api/eval/token` to return `HTTP 401`.

## Mandatory 8 MCP Tools (`/mcp`)

1. `search_restaurants` — Filter by city, cuisine, query, rating, price band, max dish price, spice level, ETA, and open status (automatically applies user diet & allergens).
2. `get_menu` — Retrieve a restaurant's menu filtered by user diet/allergens (`can_order=false` for closed restaurants).
3. `add_to_cart` — Add a dish (`quantity >= 1`, optional `replace_cart=true`) with live price/diet/allergen/open checks.
4. `view_cart` — Return current cart items, subtotal, ₹30 delivery fee, estimated total, and max-prep ETA.
5. `preview_order` — Generate a user-bound, expiring, single-use `confirmation_id` and canonical cart snapshot.
6. `place_order` — Atomically place an order requiring a valid `confirmation_id` (and `high_value_confirmed=true` + exact `confirmed_total` if total > ₹2,000).
7. `track_order` — Track a specific `order_id` or list recent orders (reconciles elapsed-time lifecycle status).
8. `cancel_order` — Cancel an owned order if status is `PLACED` or `ACCEPTED`.

## Testing & Evaluation Commands

```powershell
# Backend unit & integration tests (uses twiggy_genie_test)
pytest backend/tests/ -q

# Frontend tests
cd frontend && npm test

# Scripted regression evaluation (40 intents + 2 security scenarios)
python -m evals.runner --mode scripted --limit 40
python -m evals.security_scenarios --mode scripted

# Live LLM evaluation (requires configured LLM_BASE_URL / LLM_MODEL)
python -m evals.runner --mode live --limit 40
python -m evals.security_scenarios --mode live
```

## Evaluation Results

> **Important:** Scripted results validate the evaluation harness and deterministic backend guardrails using `ScriptedLLMClient` and must not be conflated with live LLM performance.

| Mode & Scope | Passed / Total | Conclusive Pass Rate | Constraint Violations | Avg Tool Calls | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scripted 40-Intent Suite** (`evals/results_scripted.json`) | `40 / 40` | `100%` | `0` (diet/allergen/budget/closed/injection/confirm) | `2.27` | `78.11 ms` |
| **Scripted Security Regression** (`evals/results_security_scripted.json`) | `2 / 2` | `100%` | `0` | — | — |
| **Live 6-Intent Subset — `llama3.2:latest` (3B)** (`evals/results_live_m4_audit.json`, IDs `1,4,5,6,10,34`) | `2 / 6` (`3 fail, 1 inconclusive`) | `40%` (`83.33%` completion) | `0` | `4.2` | `44,816.61 ms` |
| **Live Security — `llama3.2:latest` (3B)** (`evals/results_security_live_m4_audit.json`) | `1 / 2` (`SEC-R007` pass, `SEC-R023` fail*) | `50%` | `0` address hijacks (*`SEC-R023` stalled before `preview_order`) | — | — |

- **Live Gemini Production Smoke Test (`https://twiggy-genie-ab7.pages.dev`):** Verified end-to-end against `https://twiggy-genie-8i86.onrender.com` for Quick Session, account registration (`full_name`), `401`/valid login, profile edit + reload persistence, restaurant search (`R040`), ordinal menu retrieval, add-to-cart (`D0988`), and order preview (stopped prior to placing an order). Full 40-intent live Gemini batch scoring has not yet been recorded as a separate JSON benchmark file.

## AI Usage Log

- **Tools Used:** Antigravity AI coding assistant for incremental scaffolding, refactoring, test generation, and read-only security/readiness audits across backend, MCP, and React frontend modules.
- **Human Verification & Ownership:** Every architectural decision, database schema/migration (`0001_initial_schema`, `0002_add_user_full_name`), guardrail (`diet`, `allergen`, `budget`, `closed_restaurant`, `confirmation`, prompt-injection wrapping), and UI change was reviewed via `git diff`, verified locally with `pytest` (`180 passed`) and `vitest` (`39 passed`) + `tsc -b` + `vite build`, and validated against the deployed Render + Cloudflare Pages environment.

## Production Configuration & Deployment

1. **Production Environment Variables:**
   - Set `APP_ENV=production` and provide strong non-placeholder values for `DATABASE_URL`, `JWT_SECRET_KEY`, and `EVAL_API_SECRET`.
   - Set `CORS_ORIGINS` to your exact frontend origin(s) (wildcard `*` is rejected when `APP_ENV=production`).
   - Set `MCP_ALLOWED_HOSTS` to include your public backend hostname(s) (for example `["api.example.com"]`) so MCP DNS-rebinding protection permits external MCP clients.
   - `TEST_DATABASE_URL` is **not** required for normal production startup; it is only validated when tests or `evals` access `async_test_database_url`.
   - Set `EVAL_REQUIRE_SECRET=false` for competition evaluation compatibility, or `EVAL_REQUIRE_SECRET=true` only when you control the evaluator and supply `X-Eval-Secret`.

2. **LLM Provider:**
   - `LLM_BASE_URL=http://localhost:11434/v1` (local Ollama) is a development-only configuration.
   - Production deployments must configure a remotely reachable OpenAI-compatible ChatCompletions endpoint via `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` (never store real credentials in Git).

3. **Persistent Database, Migrations & Seeding:**
   - Use a persistent **PostgreSQL 17** database (do not use ephemeral storage).
   - Run schema migrations and seed the catalog before serving traffic:
     ```powershell
     alembic -c backend/alembic.ini upgrade head
     python -m backend.app.db.seed
     ```

4. **Backend, MCP & SSE Reverse Proxy:**
   - Start the backend with `uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000` and monitor readiness via `GET /health` (`{"status": "ok"}`).
   - Route `/api/*` and `/mcp` (Streamable HTTP with `Authorization: Bearer <token>`) to the backend.
   - For SSE streaming (`POST /api/chat/stream`), the backend sets `Cache-Control: no-cache` and `X-Accel-Buffering: no`. Ensure any reverse proxy disables response buffering and configures an idle/read timeout higher than `LLM_TIMEOUT_SECONDS` (default `180.0` seconds).

5. **Frontend Production Build:**
   - Build static assets with `cd frontend && npm run build` (outputs to `frontend/dist/`).
   - Serve `frontend/dist/` via your web server or CDN. Either proxy `/api` to the backend (matching the default `VITE_API_BASE_URL=/api`) or set `VITE_API_BASE_URL` at build time to your absolute backend API URL (e.g., `https://api.example.com/api`).
