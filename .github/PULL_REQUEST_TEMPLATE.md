## Summary

<!-- Describe what this PR changes and why. -->

## Gate & Invariant Impact

- [ ] Does this add or modify a gate? If yes, state its `GateClass` (A–G): `N/A`
- [ ] Does this preserve reduce-only exit immunity?
- [ ] Does this avoid coercing missing data/Greeks to `0`?

## Verification

- [ ] `uv run ruff check src tests examples`
- [ ] `uv run pyright`
- [ ] `uv run pytest`
