# AGENTS.md — option-kernel Working Contract

> Hard budget: keep this file <= 100 lines. No changelogs, RCA logs, or per-file whitelists here.

## Mission

`option-kernel` is a **small, strongly typed, zero-bloat deterministic safety kernel and typed AI-agent runtime for US equity options trading**. It distills production lessons from running multi-leg autonomous options systems while strictly avoiding meta-governance bloat.

## Non-Negotiable Invariants

1. **Priority order — Survive -> Consistent -> Profit:**
   - Account-wide exposure includes open positions + in-flight orders + assignment/delivery obligations.
   - Missing market data, OI, or Greeks are represented as explicit `unknown` — **never coerced to `0`**.
   - Verified risk-reducing exits are **never** blocked by entry risk caps or cooldowns.
   - One risk has **one active executor** at a time.
2. **Gate Taxonomy A–G:**
   - Only **Class A** (account risk), **Class B** (execution correctness), and broker-unenforced **Class C** may synchronously block an order.
   - **Class D** (data quality) degrades with `unknown`; **Class E** (strategy), **Class F** (promotion/sizing), and **Class G** (audit/metadata) must **never** synchronously reject an order.
3. **Deterministic Kernel vs. LLM Boundary:**
   - Deterministic Python owns all math, Greeks aggregation, risk limits, sizing, lifecycle transitions, and broker payloads.
   - LLM agents receive compact typed packets and emit strict Pydantic enums/schemas only. Never parse free-text prose with regex guards or attach synchronous order kills to citation formatting.
4. **Anti-Bloat & Single-Source Upstream Rules:**
   - **Subtract before adding:** delete or replace broken logic instead of stacking overlay/bypass layers.
   - **Single source of truth (Extract → Backfeed → Reuse):** generic options math, risk gates, structures, cascade, allocation, and reconciliation live *once* here and are consumed downstream via package/submodule — never forked in parallel. Backfeed sanitized generic fixes and invariant tests only; **never** commit private credentials, account IDs, proprietary alpha parameters, or internal private RCAs into this public repo.
   - **Single tool config:** `pyproject.toml` owns lint, strict pyright, and pytest config — no duplicate file whitelists or AST fingerprint locks.
   - **Docs stay current in the same change:** update affected `docs/architecture/*.md`, `README.md`, and `CHANGELOG.md` whenever public primitives or behavior change.
   - **Zero mandatory infra:** `option_kernel.core` depends only on `pydantic`. Local tests and paper sandboxes run with `uv run pytest` and zero Docker containers.
   - **Strict typing everywhere:** zero `Any`, `dict[str, Any]`, or untyped payload dicts at module boundaries.

## Verification Commands

```bash
uv run ruff check src tests examples
uv run pyright
uv run pytest
```
