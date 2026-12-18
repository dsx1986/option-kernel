# 00 — Overview & Hard-Won Lessons

## 1. The Problem With Today's Options Automation

Most open-source trading stacks fall into one of two failure modes:

1. **Toy stock-centric wrappers:** They treat options contracts like equities—sizing trades one at a time, coercing missing Greeks or open interest to `0`, ignoring in-flight fills and early-assignment obligations, and letting LLM prompts emit free-form strings that break downstream parsers.
2. **Meta-governance monoliths:** Production autonomous options systems that grow organically under rapid AI-assisted iteration tend to invert their code ratio—ending up with **95% bureaucracy** (audit frameworks, competing overlays, duplicate lint/type whitelists, dozens of infrastructure containers, and brittle text-citation guards) wrapped around **5% actual options math, risk, and execution logic**.

`option-kernel` is a clean-slate open-source reboot designed to keep the **battle-tested 5% core** while structurally preventing the **95% meta-system bloat**.

---

## 2. Six Failure Modes We Explicitly Design Against

| Failure Mode Observed in Production | How It Breaks Trading & Velocity | `option-kernel` Countermeasure |
|---|---|---|
| **1. Never delete; stack bypass overlays** | Adding a preference/override layer on top of stale gates triggers cascading patches across chain fetch, risk, allocator, and dispatch. | **Subtract before adding.** Exactly 4 pipeline stages; one place owns each decision. |
| **2. Meta-governance & duplicate whitelists** | Hand-maintained multi-thousand-line lint/type file lists, AST hash locks, and 10-minute serial commit hooks turn 1-line fixes into 10-file meta-PRs. | **Single config truth (`pyproject.toml`).** Fast `<60s` CI, zero AST locks, behavior-focused invariant tests. |
| **3. Treating LLMs as fragile text compilers** | Letting an LLM write free text like `"intraday_only (1DTE)"` or forcing it to parrot internal citation paths—then killing valid orders on regex/citation mismatch. | **Strict Pydantic enums/schemas only.** Deterministic code attaches provenance; Class G audit never blocks an order. |
| **4. God Objects & dual-truth engines** | Hundreds of mixin files sharing mutable `self` state plus competing execution truth tables create 40s cold starts and reconciliation deadlocks. | **Immutable value objects + narrow protocols.** Pure functions in `core`, explicit dependency injection, single write authority per account. |
| **5. Reference-architecture infra sprawl** | Coupling core trading to 7 databases, 2 message brokers, stream processors, and orchestration clusters makes local dev and paper testing painfully slow. | **Zero mandatory infra for `core`.** Pure Python + Pydantic v2; optional storage/broker adapters live behind thin interfaces. |
| **6. Coercing missing data to zero** | Treating missing OI, missing Greeks, or unqueried dividend calendars as `0` makes risky accounts look flat and safe. | **Explicit three-valued truth (`pass / fail / unknown`).** `Measured[T]` makes unknown states unrepresentable as `0` at the type level. |

---

## 3. Core Design Thesis

> **A trading safety kernel should be small enough for one engineer to read in an afternoon, strict enough to make unsafe states unrepresentable, and decoupled enough to plug into any quantitative or AI-assisted options workflow.**

`option-kernel` therefore splits cleanly into three layers:

1. **`option_kernel.core`** — Pure deterministic library (`pydantic` only). Usable standalone by any Python options bot, backtester, or research script.
2. **`option_kernel.agent`** — Strongly typed input/output schemas for LLM-assisted decision making (model-agnostic; works with OpenAI Responses/Structured Outputs, Anthropic, local models, or deterministic rule engines).
3. **`option_kernel.runtime`** — Thin orchestration pipeline and zero-Docker paper/replay sandbox proving the contracts end-to-end.
