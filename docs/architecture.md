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

## Formal Verification Plan (`everystate@0.4.6`)

Concurrent and stateful protocols will be specified in TLA+ (`specs/*.tla`) and verified with `bunx everystate@0.4.6 -workers auto SPEC.tla` plus `everystate conform` against test JSONL traces:

- `T03`: Atomic Trajectory Vault append, deduplication, and crash-safe rename invariants
- `T04`: 3x Admission Filter monotonic state promotion invariants
- `T05`: UCB1 slot selection, circuit-breaker open/half-open/closed transitions, and rate-limit fallback
- `T08`: Conditional LoRA canary promotion and automated rollback safety
