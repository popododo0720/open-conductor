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
8. **Factory Integration Adapter**: converts Factory append-only event streams (`ReplayKey`, `BlobRef`, multi-attempt `turn_id`) into scrubbed Vault trajectories, emits same-harness `AgentPatch` payloads, and projects strict `{image, adapter, keeper?}` harness entries.

## Quickstart

Run local verification checks:

```bash
./scripts/check.sh
```

Validate a contract file with the CLI:

```bash
PYTHONPATH=src python3 -m open_conductor validate-contract overlay overlays/example/overlay.example.json
```

## CLI Subcommands

- `validate-contract`: validate `trajectory`, `router-policy`, `harness-config`, `overlay`, `adapter-plugin`, or `sync-state` JSON payloads.
- `scrub-trajectory`: redact secrets/PII/non-public hosts and emit scrubbed trajectory JSON.
- `vault-stats`: report record counts, 3x-admitted count, Dream-RSI root count, and per-slot distribution.
- `filter-vault`: export only 3x-admitted scrubbed records from a Vault JSONL file.
- `promote-vault`: evaluate and monotonically promote 3x admission flags (`sealed_eval_passed`, `pr_merged`, `incident_free_24h`) on a Vault record.
- `route-select`: select the next abstract slot with UCB1 scoring and circuit/backoff state.
- `compact`: run idempotent daily sleep-time compaction on `PITFALLS.md` and `RUNBOOK.md`.
- `replay-evolution`: execute $0 Dream-RSI offline replay and propose Harness^2 mutations.
- `evolve-weekly`: execute weekly Propose-Probe-Compose evolution using Golden and hidden Holdout probe JSON results, with optional `--apply`/`--dry-run` patching across all 8 Harness^2 files and `router_policy.json` plus deterministic `--create-pr` planning/execution.
- `factory-import`: import Factory NDJSON event streams into scrubbed Vault records or JSONL.
- `factory-sync`: pull paginated records from a live Factory API server (`FACTORY_SERVER_URL` / `FACTORY_TOKEN`) into scrubbed JSONL or a Vault, with optional `--overlay` multi-agent slot mapping and `--state-file` incremental cursor persistence.
- `factory-verify`: verify live Factory agents, logins, and records against an overlay configuration (supports `--strict`).
- `run-cycle`: execute one end-to-end cycle (optional incremental sync/import via `--state-file`, automated 3x admission via `--admission-evidence`, login-aware UCB1 selection, optional same-harness `--apply-route` with non-destructive compacted `PITFALLS.md`/`RUNBOOK.md` guidance block merging, sleep compaction, and $0 Dream-RSI evolution).
- `serve`: run the live incremental Open-Conductor loop continuously against Factory with automated 3x admission promotion (`--admission-evidence`), non-destructive compacted guidance block merging (`--apply-route`), clean `SIGTERM`/`SIGINT` shutdown, and JSONL cycle logs.
- `adapters list|inspect|check|export-factory`: discover, inspect, validate env readiness (without printing secrets), and export enabled slots to strict `factoryd` `{image, adapter, keeper?}` harness entries.

## Pluggable Agent Adapter Architecture

All agent integrations sit behind the `AgentAdapter` protocol and `AdapterRegistry` (`open_conductor.adapters`), so newer agent backends can be dropped in or swapped without changing core routing or evolution code:

- **Default built-in adapters**: `codex-cli-v1`, `antigravity-cli-v1`, `opencode-cli-v1`, `omp-cli-v1`, `pi-sdk-v1`, `http-chat-v1`, and `local-process-v1`.
- **Isolated optional adapter**: `claude-cli-v1` lives in `open_conductor.adapters.optional_claude` (`optional_separate: true`) and is excluded by default unless loaded with `--include-optional` or `--allow-plugin-refs`.
- **Dynamic plugins**: register drop-in adapters via Python entry points (`open_conductor.adapters`), `*.adapter.json` manifests (`--plugin-dir`), or `AdapterRegistry.swap(...)` for atomic replacement.
- **Multi-agent example**: see `overlays/example/multi-agent.overlay.example.json` (with `slot-claude` disabled by default), `overlays/example/multi-agent.policy.example.json`, and `overlays/example/harness.example.json`.

## Running Without a Local Inference Server

No local inference host or GPU is required to run Open-Conductor:
- Omit unbound local slots (such as `slot-local`) in your deployment's `overlays/local/overlay.json` (excluded from git).
- Pass `--overlay <path>` to `route-select` or `run-cycle`: Open-Conductor filters out unbound slots cleanly, keeps Vault ingest, 3x admission, daily sleep compaction, and $0 Dream-RSI evolution active, and skips local LoRA distillation until a local slot is bound.

## Container Usage

Build and run the non-root container image (`UID 10001`):

```bash
docker build -t open-conductor:local .
docker run --rm open-conductor:local --version
```

Mount a persistent volume at `/var/lib/open-conductor` when running `serve` with `--state-file /var/lib/open-conductor/state.json`.

## Documentation

- [Architecture & Design Rationale](docs/architecture.md)
- [Engineering & Collaboration Rules](AGENTS.md)
- [Task Roadmap](tasks.md)
- [JSON Schema Contracts](contracts/)
- [Example Local Overlay](overlays/example/overlay.example.json)
