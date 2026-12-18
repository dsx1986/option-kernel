# Architecture Documentation

This directory holds the **current-state** v1 architectural design of `option-kernel`. Each document focuses on one core boundary and stays concise by design.

| # | Document | Focus |
|---|---|---|
| 00 | [Overview & Hard-Won Lessons](00-overview-and-lessons.md) | Why `option-kernel` was built from scratch, what failed in production autonomous options systems, and the anti-bloat principles enforced here |
| 01 | [Survive → Consistent → Profit](01-survive-consistent-profit.md) | Account-wide risk budgeting, in-flight & assignment obligations, three-valued `pass / fail / unknown` semantics, and reduce-only exit immunity |
| 02 | [Gate Taxonomy (A–G) & 4-Stage Pipeline](02-gate-taxonomy-and-pipeline.md) | The 7 gate classes, synchronous vs. non-blocking enforcement, and the 4-stage decision pipeline |
| 03 | [Lifecycle, Multi-Leg Truth & Reconciliation](03-lifecycle-and-reconciliation.md) | Thesis lineage, intact spread vs. broken/residual leg truth, late fills, and single active executor leases |
| 04 | [Deterministic Kernel × LLM Boundary](04-deterministic-kernel-and-llm-boundary.md) | Compact typed packets, strict Pydantic enums/schemas, deterministic provenance, and zero free-text regex guards |
| 05 | [Roadmap & Module Boundaries](05-roadmap-and-module-boundaries.md) | Package layout (`core` / `agent` / `runtime`), zero-Docker local loop, and v0.1 → v0.4 milestones |
