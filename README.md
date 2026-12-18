# open-conductor

Self-improving routing, memory compaction, and harness evolution pipeline for coding agents, built for public open-source BYOM/BYOS deployments.

## Scope

- **Code only in this repository**: model endpoints, credentials, hardware profiles, private trajectories, and adapter weights live strictly outside git in local overlays (`overlays/local/`).
- **Zero-dependency core**: Python 3.12+ standard library core with typed boundary parsers (`open_conductor.contracts`) and optional extras (`parquet` via `pyarrow`).
- **Abstract slots**: routing policies operate on logical slot identifiers (`slot-primary`, `slot-fast`, `slot-local`) bound at runtime by local overlays.

## Pipeline Subsystems

1. **Secret/PII Scrubber & Hygiene Guard**: sanitizes trajectories and blocks private IPs, secrets, or local paths from public artifacts.
2. **Trajectory Vault**: atomic model-agnostic JSONL storage (plus optional Parquet export) with Dream-RSI attempt lineage (`parent_attempt_id`, `policy_params`, `eval_score`).
3. **3x Admission Filter**: promotes only scrubbed successful trajectories that passed Sealed Eval, PR merge, and 24h incident-free checks.
4. **UCB1 Dynamic Router**: selects abstract slots with exploration/exploitation balance plus consecutive-failure circuit breaking and rate-limit fallback.
5. **Daily Sleep-Time Compaction**: updates the 8 Git harness parts, `PITFALLS.md`, and `RUNBOOK.md`, and idempotently prunes stale entries past 30 days.
6. **Weekly Evolution Engine**: runs $0 offline Dream-RSI replay, Harness^2 optimization across all 8 parts, Propose-Probe-Compose, and Golden + hidden Holdout gates.
7. **Conditional Replacement**: triggers Render & Delta-Filtered LoRA re-distillation only when threshold gates fire, with automated canary rollback.

## Quickstart

Run local verification checks:

```bash
./scripts/check.sh
```

Validate a contract file with the CLI:

```bash
PYTHONPATH=src python3 -m open_conductor validate-contract overlay overlays/example/overlay.example.json
```

## Documentation

- [Architecture & Design Rationale](docs/architecture.md)
- [Engineering & Collaboration Rules](AGENTS.md)
- [Task Roadmap](tasks.md)
- [JSON Schema Contracts](contracts/)
- [Example Local Overlay](overlays/example/overlay.example.json)
