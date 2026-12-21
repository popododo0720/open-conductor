# Tasks

One task = one PR. Squash-merge to `main` after local checks and CI pass.

- [x] **T01**: Bootstrap OSS repository, architecture design, Draft 2020-12 JSON Schema contracts, typed Python stdlib boundary parsers, CLI, `scripts/check.sh`, and GitHub Actions CI.
- [x] **T02**: Secret/PII scrubber and BYOM/BYOS public hygiene guard (`open_conductor.scrubber`).
- [x] **T03**: Trajectory Vault (atomic JSONL storage, optional Parquet bridge, Dream-RSI lineage graph) + `everystate` TLA+ spec & trace conformance.
- [x] **T04**: 3x Admission Filter (Sealed Eval + PR merge + 24h incident-free evaluator & promotion state machine) + `everystate` TLA+ spec & trace conformance.
- [x] **T05**: UCB1 Dynamic Router with abstract-slot circuit breaker and failure/rate-limit fallback + `everystate` TLA+ spec & trace conformance.
- [x] **T06**: Daily sleep-time compaction across the 8 Git harness parts, `PITFALLS.md`/`RUNBOOK.md`, and idempotent 30-day pruning.
- [x] **T07**: Weekly evolution engine (Dream-RSI $0 offline replay, Harness^2 8 parts, Propose-Probe-Compose, Golden + hidden Holdout gates).
- [x] **T08**: Conditional replacement (Render & Delta-Filtered LoRA re-distillation pipeline driver and canary rollback) + `everystate` TLA+ spec & trace conformance.
- [x] **T09**: Factory integration adapter & shared contract conformance checks (`popododo0720/factory` alignment).
- [x] **T10**: Live Factory HTTP/SSE bridge (`factory-sync`), overlay-gated end-to-end cycle (`run-cycle`), and zero-local-inference fallback.
- [x] **T11**: Pluggable Agent Adapter Architecture & Registry (`open_conductor.adapters`), `adapter_plugin.schema.json`, isolated optional `claude` plugin, dynamic plugin discovery/hot-swap, and `adapters` CLI commands.
- [x] **T12**: Align pluggable adapter defaults (`default_harness_name`, `/opt/factory-harness/plugin` `run`/`keeper`, `--include-optional` for Claude) and `factoryd` `{image, adapter, keeper?}` export with Factory PR #209.
- [x] **T13**: Align Factory HTTP/record wire contract (int64 record IDs, RecordPage next/end, nested TurnState, usage.cost_usd, AgentList/LoginList), multi-agent per-slot attribution, and live factory-verify CLI.
- [x] **T14**: Crash-safe incremental sync state (`sync_state.schema.json`, `SyncStateStore`), `fetch_records_incremental`, monotonic `TrajectoryVault.promote`, login-aware UCB1 routing (`filter_ready_slots`), same-harness `apply_route_to_factory`, CLI commands (`promote-vault`, `evolve-weekly`, `serve`), and non-root `Dockerfile` + GHCR `image` workflow.
- [x] **T15**: Built-in `OmpCliAdapter` (`omp-cli-v1`) and cross-cycle incremental Factory retry lineage (`existing_records` / `factory_record_id`) with idempotent replay across `pipeline`, `factory-import`, `factory-sync`, and `serve`.
- [x] **T16**: Fix deleted/one_task agent slot attribution (`get_agent`, `resolve_agent_slot_map`, `drop_unmapped_agents`) and restore UCB1 circuit-breaker/rate-limit backoff state via `seed_from_records(..., now=...)` with `all-slots-circuit-open` guard.
- [x] **T17**: Close feedback loop — inject bounded, scrubbed, idempotent compacted `PITFALLS.md`/`RUNBOOK.md` guidance summaries into Factory agent `instructions` via same-harness `apply_route_to_factory`, and automate monotonic 3x admission tracking (`--admission-evidence` + `admission_event` -> `apply_admission_promotions`) in `run-cycle` and `serve`.
- [x] **T18**: Close Dream-RSI evolution loop: record tunable `policy_params` (`exploration_c`, `harness_revision`, `prompt_revision`, per-turn `payload.policy_params`) instead of metadata-only keys, filter metadata from `propose_harness_mutations`, and apply Golden/Holdout-gated `evolve-weekly` patches to all 8 Harness^2 files and `router_policy.json` with deterministic PR creation and `--dry-run` support.
- [x] **T19**: Non-destructive, idempotent, byte-bounded compacted guidance block merging (`merge_compacted_instructions`, `GUIDANCE_BLOCK_START`/`GUIDANCE_BLOCK_END`) in `apply_route_to_factory` so `--apply-route` preserves existing Factory agent base instructions.
