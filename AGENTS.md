# AGENTS.md — Twiggy Genie Development Rules

## Project
Twiggy Genie — AI-powered food ordering assistant using FastAPI, PostgreSQL, MCP, and Vite + React + TypeScript + Tailwind CSS.

- **Challenge:** India AI Open — Round 2 (AI Engineer - Build)
- **Architecture Reference:** `ARCHITECTURE.md`
- **Project Overview:** `README.md`
- **Protected Source Dataset:** `data/source/1797832421911-twiggy_genie_v1.zip`
- **Mandatory API / MCP Contracts:**
  - Evaluation token endpoint: `POST /api/eval/token`
  - Remote MCP Streamable HTTP endpoint: `/mcp`
  - Mandatory 8 MCP tools: `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`

## Developer Learning Preferences
- Explain technical concepts in simple language.
- Explain why a design or implementation choice is necessary.
- I am a student and must be able to explain the entire project during an AI walkthrough.
- Work collaboratively and incrementally.
- Never silently replace or rewrite existing project files.

## Always
- Explain the implementation plan before coding.
- Identify exactly which files will be created or modified.
- Implement one small step at a time.
- Run relevant tests after each implementation step.
- Explain test results and failures.
- Review changes before proceeding.
- Maintain `README.md`, `ARCHITECTURE.md`, and `HANDOVER.md` as appropriate.
- Protect the original dataset ZIP (`data/source/1797832421911-twiggy_genie_v1.zip`).

## Never
- Modify the original dataset ZIP.
- Change mandatory API routes (`POST /api/eval/token`, `/mcp`) or mandatory MCP tool names.
- Hardcode credentials, passwords, or API keys.
- Ignore diet (`veg`, `jain`, `eggetarian`, `nonveg`), allergen, budget, closed-restaurant, prompt-injection, or order-confirmation guardrails.
- Modify tests merely to make them pass.
- Install new packages without approval.
- Delete files or make Git commits/pushes without explicit approval.
- Implement multiple major phases without my approval.

## Workflow
1. Understand the requirement.
2. Ask clarifying questions when necessary.
3. Prepare an implementation plan.
4. Wait for approval.
5. Implement a small step.
6. Test and explain.
7. Review the diff.
8. Wait for approval before the next major step.
