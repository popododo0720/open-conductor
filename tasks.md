# Tasks

One task = one PR. Squash-merge to `main` after local checks and CI pass.

- [x] **T01**: Bootstrap OSS repository, architecture design, Draft 2020-12 JSON Schema contracts, typed Python stdlib boundary parsers, CLI, `scripts/check.sh`, and GitHub Actions CI.
- [x] **T02**: Secret/PII scrubber and BYOM/BYOS public hygiene guard (`open_conductor.scrubber`).
- [x] **T03**: Trajectory Vault (atomic JSONL storage, optional Parquet bridge, Dream-RSI lineage graph) + `everystate` TLA+ spec & trace conformance.
- [x] **T04**: 3x Admission Filter (Sealed Eval + PR merge + 24h incident-free evaluator & promotion state machine) + `everystate` TLA+ spec & trace conformance.
- [ ] **T05**: UCB1 Dynamic Router with abstract-slot circuit breaker and failure/rate-limit fallback + `everystate` TLA+ spec & trace conformance.
- [ ] **T06**: Daily sleep-time compaction across the 8 Git harness parts, `PITFALLS.md`/`RUNBOOK.md`, and idempotent 30-day pruning.
- [ ] **T07**: Weekly evolution engine (Dream-RSI $0 offline replay, Harness^2 8 parts, Propose-Probe-Compose, Golden + hidden Holdout gates).
- [ ] **T08**: Conditional replacement (Render & Delta-Filtered LoRA re-distillation pipeline driver and canary rollback) + `everystate` TLA+ spec & trace conformance.
- [ ] **T09**: Factory integration adapter & shared contract conformance checks (`popododo0720/factory` alignment).
