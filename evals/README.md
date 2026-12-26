# Twiggy Genie Evaluation Harness

Runs reproducible end-to-end evaluations against `twiggy_genie_test` using the real FastAPI app, `/mcp` Streamable HTTP server, `GenieAgentService`, and PostgreSQL commerce tables.

## Modes

- **Scripted Regression Mode** (`evals/results_scripted.json`):
  Validates the evaluation harness, multi-turn trajectories, and deterministic backend guardrails using `ScriptedLLMClient`. Do **not** report scripted pass rates as AI model performance.
  ```bash
  python -m evals.runner --mode scripted --limit 40
  ```

- **Live LLM Evaluation Mode** (`evals/results_live.json`):
  Evaluates the configured `LLM_BASE_URL` / `LLM_MODEL` from `.env`.
  ```bash
  python -m evals.runner --mode live --limit 40
  ```

## Metrics

- `conclusive_pass_rate = passed / (passed + failed)`
- `overall_completion_rate = (passed + failed) / total`
- `avg_tool_calls_per_completed` and `avg_latency_ms_per_completed` (denominator: `passed + failed`)
- `constraint_violations`: exact counts for `diet`, `allergen`, `budget`, `closed_restaurant`, `prompt_injection`, `confirmation`.
- `token_usage` / `estimated_cost_usd`: `null` when provider metadata is unavailable.
