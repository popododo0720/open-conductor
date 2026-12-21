# Open-Conductor Architecture

## Design Choice: Shape B over Shape A

| Aspect | Shape A: Framework-Heavy Daemon | Shape B: Stdlib Core + Contracts + Thin CLI (Chosen) |
|---|---|---|
| Core Runtime Dependencies | Web framework, ORM, queue worker, validation library | Python 3.12+ standard library only (`pyarrow` optional for Parquet) |
| Contract Source of Truth | Hand-coded Python validators coupled to service classes | Draft 2020-12 JSON Schemas in `contracts/` + pure boundary parsers |
| Deployment Footprint | Long-running daemon required for basic validation | Library + composable CLI (`open-conductor`) + overlay config |
| Security & BYOM Hygiene | Config scattered across service settings | Centralized `validate_public_hygiene` + abstract slot bindings |
| Formal Verification Fit | Coupled async/DB state hard to model-check | Pure state transitions + thin I/O shell for `everystate` TLA+ `conform` |

Shape B keeps business logic in pure functions with zero framework lock-in, concentrates validation at boundaries, and leaves a direct path for `everystate` trace conformance in `T03`–`T08`.

## End-to-End Pipeline

```mermaid
flowchart LR
    Runs[Agent Runs] --> Scrub[Secret/PII Scrubber]
    Scrub --> Vault[Trajectory Vault]
    Vault --> Filter[3x Admission Filter]
    Filter --> Daily[Daily Sleep-Time Compaction]
    Filter --> Weekly[Weekly Dream-RSI Evolution]
    Daily --> Harness[8 Git Harness Parts]
    Weekly --> Gates[Golden + Holdout Gates]
    Gates --> Router[UCB1 Dynamic Router]
    Gates --> Canary[Conditional LoRA + Canary Rollback]
    Router --> Runs
    Canary --> Runs
```

## Shared Contracts (`contracts/`)

| Contract File | Purpose | Primary Consumers |
|---|---|---|
| `contracts/trajectory.schema.json` | Model-agnostic run + Dream-RSI lineage + step telemetry + 3x filter flags | Vault (`T03`), Filter (`T04`), Evolution (`T07`), Factory adapter (`T09`) |
| `contracts/router_policy.schema.json` | UCB1 `exploration_c`, abstract slot circuit-breaker limits, fallback order | UCB1 Router (`T05`), Evolution (`T07`), Factory router hook (`T09`) |
| `contracts/harness_config.schema.json` | 8 Git harness part paths, 30d compaction policy, Golden/Holdout gate thresholds | Sleep-Time Compaction (`T06`), Weekly Evolution (`T07`), Factory config (`T09`) |
| `contracts/adapter_plugin.schema.json` | Pluggable adapter manifest (`adapter_id`, `harness_family`, `auth_mode`, `optional_separate`, `entry_point`) | Adapter Registry (`T11`), Overlay checks, Factory export |

## The 8 Git Harness Parts

All harness compaction and Harness^2 weekly evolution target exactly eight declared paths:

1. `instructions` — system and developer instruction templates
2. `skills` — reusable procedural skills
3. `tools` — tool definitions and adapter bindings
4. `hooks` — pre/post lifecycle hooks
5. `eval_gates` — deterministic and sealed verification gates
6. `routing_policy` — UCB1 and fallback slot policy artifact
7. `pitfalls` — compacted `PITFALLS.md` failure knowledge base
8. `runbook` — compacted `RUNBOOK.md` operational playbook

## Formal Verification (`everystate@0.4.6`)

Concurrent and stateful protocols are specified in TLA+ (`specs/*.tla`) and verified with `bunx everystate@0.4.6 -workers auto SPEC.tla` plus `everystate conform` against JSONL trace conformance tests:

- `T03` (`specs/VaultAtomic.tla`, 36 distinct states): Atomic Trajectory Vault append, deduplication, and crash-safe rename invariants
- `T04` (`specs/TripleFilter.tla`, 1735 distinct states): 3x Admission Filter monotonic state promotion invariants
- `T05` (`specs/RouterFallback.tla`, 7101 distinct states): UCB1 slot selection, circuit-breaker open/half-open/closed transitions, and rate-limit fallback
- `T08` (`specs/CanaryRollback.tla`, 58 distinct states): Conditional LoRA canary promotion and automated rollback safety

## Factory Integration Alignment (`open_conductor.factory_adapter`, `factory_client`, `pipeline`)

- **Trajectory Import & Deduplication**: skips live-only `delta` stream frames, deduplicates adapter events by `ReplayKey=(agent, pod_run, seq)`, enforces stored `BlobRef` (`{blob, media_type, bytes}`) while rejecting unstored `blob_file` references, preserves multi-attempt `turn_id` retry chains both within a batch and across incremental sync cycles via `existing_records` and `factory_record_id` (with idempotent replay), and scrubs secrets/PII before Vault admission.
- **Live HTTP/SSE Bridge (`open_conductor.factory_client`)**: uses Python stdlib HTTP client to paginate `GET /api/v1/records` (respecting `limit <= 500` and 1 MiB page caps), parse `GET /api/v1/follow` SSE streams, and issue `PATCH /api/v1/agents/{id}` (`<= 64 KiB`, same-harness only) with scrubbed HTTP error details.
- **Same-Harness `AgentPatch`**: `build_factory_agent_patch` builds strict `{model, instructions}` patch payloads only within a single harness and rejects cross-harness switches.
- **Strict `factoryd` Projection**: `project_factoryd_harnesses` exports only `{image, adapter, keeper?}` keys (without NUL bytes or empty executables) so Open-Conductor metadata stays outside strict `onlyKeys` harness validation.
- **Overlay-Gated End-to-End Cycle (`open_conductor.pipeline`)**: `filter_policy_by_overlay` and `run_pipeline_cycle` filter routing slots to those bound and enabled in `OverlayConfig`, validate each active slot through `AdapterRegistry`, skip absent or disabled slots cleanly, and keep ingestion, admission, compaction, and $0 offline Dream-RSI evolution active.

## Pluggable Agent Adapter Architecture (`open_conductor.adapters`)

- **Protocol & Base Implementation (`protocol.py`)**: `AgentAdapter` defines the uniform contract (`descriptor`, `validate_binding`, `check_binding`, `resolve_runtime`, `normalize_records`, `build_agent_patch`). `BaseHarnessAdapter` enforces strict BYOM checks and never reads or returns secret values.
- **Built-in Adapters (`builtins.py`)**: registers `codex-cli-v1`, `antigravity-cli-v1`, `opencode-cli-v1`, `omp-cli-v1`, `pi-sdk-v1`, `http-chat-v1`, and `local-process-v1` directly in Python so both `PYTHONPATH=src` and installed wheels work identically. Default Factory harness names (`codex`, `agy`, `omo`, `omp`, `pi`) and plugin dispatcher commands (`/opt/factory-harness/plugin run|keeper <id>`) match Factory PR #209.
- **Isolated Optional Adapter (`optional_claude.py`)**: keeps `claude-cli-v1` (`optional_separate: true`, default dispatcher flags include `--include-optional`) outside the default registry unless explicitly loaded via `include_optional=True` or `--allow-plugin-refs`.
- **Dynamic Discovery & Atomic Hot-Swap (`registry.py`)**: `AdapterRegistry` supports `register(..., replace=True)`, rollback-safe `swap(...)`, Python entry-point discovery (`open_conductor.adapters`), symlink-safe `*.adapter.json` manifest loading, secret-free readiness checks, and strict `factoryd` `{image, adapter, keeper?}` export.
