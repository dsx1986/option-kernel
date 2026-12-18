# Contributing to option-kernel

Thank you for your interest in `option-kernel`!

## Core Design Values

Before opening a PR, please read [AGENTS.md](AGENTS.md) and [docs/architecture/00-overview-and-lessons.md](docs/architecture/00-overview-and-lessons.md). Our review bar prioritizes **small, composable, strongly typed deterministic code** over feature sprawl:

1. **Subtract before adding**: fix or replace defective logic directly instead of stacking bypass/overlay layers.
2. **Declare Gate Class (A–G)** for any new check that evaluates orders or recommendations. Only Class A, Class B, and broker-unenforced Class C may synchronously block orders.
3. **Never coerce missing data to zero**: use explicit `TriState` / `Measured[T]` unknown semantics.
4. **Zero heavy dependencies in `option_kernel.core`**: keep `core` pure Python + Pydantic v2.
5. **Behavior-focused tests**: test safety invariants and end-to-end contracts, not brittle internal file layouts.

## Development Setup

```bash
git clone https://github.com/dsx1986/option-kernel.git
cd option-kernel
uv sync --extra dev
uv run ruff check src tests examples
uv run pyright
uv run pytest
```

## Licensing & Contributor Agreement

`option-kernel` is dual-licensed under **AGPL-3.0** and an optional **commercial license**. By submitting a pull request to this repository, you confirm that you have the right to contribute the code and grant the project maintainer a perpetual, worldwide, non-exclusive, royalty-free copyright and patent license to distribute and re-license your contribution under both AGPL-3.0 and commercial licensing terms.

## Pull Request Checklist

- [ ] Scope is focused and does not introduce unnecessary abstractions or runtime services.
- [ ] All new/modified boundaries use strict Pydantic/dataclass/Literal types (no `Any`).
- [ ] Any new gate explicitly declares its `GateClass` and includes a failing-when-broken invariant test.
- [ ] `ruff`, `pyright`, and `pytest` pass locally.
