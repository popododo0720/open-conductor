from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

from open_conductor import __version__
from open_conductor.adapters import create_default_registry
from open_conductor.admission import (
    AdmissionEvidence,
    AdmissionState,
    evaluate_admission,
    filter_admitted_records,
    parse_admission_evidence_file,
)
from open_conductor.compaction import (
    render_compacted_instructions_summary,
    run_sleep_compaction,
)
from open_conductor.contracts import (
    parse_adapter_plugin_manifest,
    parse_harness_config,
    parse_json_file,
    parse_overlay_config,
    parse_router_policy,
    parse_trajectory_record,
    scrub_trajectory_payload,
    trajectory_to_dict,
    validate_public_hygiene,
    write_text_atomic,
)
from open_conductor.evolution import (
    EvolutionApplyResult,
    EvolutionPrResult,
    HarnessProposal,
    apply_evolution_plan,
    build_tunable_policy_params,
    create_evolution_pr,
    dream_rsi_offline_replay,
    propose_harness_mutations,
    run_weekly_evolution,
)
from open_conductor.factory_adapter import FactoryConversionResult, convert_factory_records
from open_conductor.factory_client import (
    FACTORY_MAX_RECORD_PAGE_BYTES,
    FactoryAgentSummary,
    FactoryApiClient,
    FactoryClientConfig,
    FactoryLoginSummary,
)
from open_conductor.pipeline import (
    apply_route_to_factory,
    filter_policy_by_overlay,
    resolve_agent_slot_map,
    run_pipeline_cycle,
    verify_factory_live,
)
from open_conductor.router import UCB1Router
from open_conductor.scrubber import scrub_text
from open_conductor.state import SyncStateStore, parse_sync_state
from open_conductor.types import (
    AdapterHealthStatus,
    AttemptId,
    ContractError,
    PolicyId,
    PolicyParamValue,
    SlotId,
    TaskKey,
)
from open_conductor.vault import AppendStatus, TrajectoryVault

ValidatorFn = Callable[[Mapping[str, object]], object]

_VALIDATORS: dict[str, ValidatorFn] = {
    "trajectory": parse_trajectory_record,
    "router-policy": parse_router_policy,
    "harness-config": parse_harness_config,
    "overlay": parse_overlay_config,
    "adapter-plugin": parse_adapter_plugin_manifest,
    "sync-state": parse_sync_state,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open-conductor",
        description="Open-Conductor contract validation and pipeline CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"open-conductor {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")

    validate_parser = subparsers.add_parser(
        "validate-contract",
        help="Validate a JSON payload against a typed Open-Conductor contract.",
    )
    validate_parser.add_argument("kind", choices=sorted(_VALIDATORS))
    validate_parser.add_argument("path", type=Path)

    scrub_parser = subparsers.add_parser(
        "scrub-trajectory",
        help="Scrub secrets and PII from a trajectory JSON file.",
    )
    scrub_parser.add_argument("path", type=Path)
    scrub_parser.add_argument("--output", type=Path, default=None)

    stats_parser = subparsers.add_parser(
        "vault-stats",
        help="Print JSON statistics for a Trajectory Vault JSONL file.",
    )
    stats_parser.add_argument("path", type=Path)

    filter_parser = subparsers.add_parser(
        "filter-vault",
        help="Write only 3x-admitted scrubbed records from a Trajectory Vault.",
    )
    filter_parser.add_argument("path", type=Path)
    filter_parser.add_argument("--output", type=Path, default=None)

    route_parser = subparsers.add_parser(
        "route-select",
        help="Select an abstract slot using UCB1 routing policy and optional vault history.",
    )
    route_parser.add_argument("policy_path", type=Path)
    route_parser.add_argument("--vault", type=Path, default=None)
    route_parser.add_argument("--overlay", type=Path, default=None)
    route_parser.add_argument("--plugin-dir", type=Path, default=None)
    route_parser.add_argument("--include-optional", action="store_true")
    route_parser.add_argument("--allow-plugin-refs", action="store_true")

    compact_parser = subparsers.add_parser(
        "compact",
        help="Run idempotent daily sleep-time compaction on PITFALLS and RUNBOOK files.",
    )
    compact_parser.add_argument("config_path", type=Path)
    compact_parser.add_argument("vault_path", type=Path)
    compact_parser.add_argument("--repo-root", type=Path, required=True)
    compact_parser.add_argument("--now", type=str, default=None)

    replay_parser = subparsers.add_parser(
        "replay-evolution",
        help="Run $0 Dream-RSI offline replay and propose Harness^2 mutations.",
    )
    replay_parser.add_argument("vault_path", type=Path)

    factory_parser = subparsers.add_parser(
        "factory-import",
        help="Import factory NDJSON records into scrubbed TrajectoryRecords or a Vault.",
    )
    factory_parser.add_argument("records_path", type=Path)
    factory_parser.add_argument("--slot-id", required=True)
    factory_parser.add_argument("--policy-id", required=True)
    factory_parser.add_argument("--task-key", required=True)
    factory_parser.add_argument("--policy", type=Path, default=None)
    factory_parser.add_argument("--harness-config", type=Path, default=None)
    factory_parser.add_argument("--repo-root", type=Path, default=None)
    factory_parser.add_argument("--output", type=Path, default=None)

    sync_parser = subparsers.add_parser(
        "factory-sync",
        help="Pull records from a live Factory API server into scrubbed JSONL or a Vault.",
    )
    sync_parser.add_argument("--server-url", type=str, default=None)
    sync_parser.add_argument("--token-env", type=str, default="FACTORY_TOKEN")
    sync_parser.add_argument("--slot-id", type=str, default=None)
    sync_parser.add_argument("--overlay", type=Path, default=None)
    sync_parser.add_argument("--plugin-dir", type=Path, default=None)
    sync_parser.add_argument("--include-optional", action="store_true")
    sync_parser.add_argument("--allow-plugin-refs", action="store_true")
    sync_parser.add_argument("--agent", type=str, default=None)
    sync_parser.add_argument("--types", type=str, default=None)
    sync_parser.add_argument("--policy-id", required=True)
    sync_parser.add_argument("--task-key", required=True)
    sync_parser.add_argument("--limit", type=int, default=100)
    sync_parser.add_argument("--max-pages", type=int, default=20)
    sync_parser.add_argument("--after", type=str, default=None)
    sync_parser.add_argument("--state-file", type=Path, default=None)
    sync_parser.add_argument("--policy", type=Path, default=None)
    sync_parser.add_argument("--harness-config", type=Path, default=None)
    sync_parser.add_argument("--repo-root", type=Path, default=None)
    sync_parser.add_argument("--output", type=Path, default=None)

    verify_parser = subparsers.add_parser(
        "factory-verify",
        help="Verify live Factory agents, logins, and records against an overlay.",
    )
    verify_parser.add_argument("overlay_path", type=Path)
    verify_parser.add_argument("--server-url", type=str, default=None)
    verify_parser.add_argument("--token-env", type=str, default="FACTORY_TOKEN")
    verify_parser.add_argument("--limit", type=int, default=50)
    verify_parser.add_argument("--plugin-dir", type=Path, default=None)
    verify_parser.add_argument("--include-optional", action="store_true")
    verify_parser.add_argument("--allow-plugin-refs", action="store_true")
    verify_parser.add_argument("--strict", action="store_true")

    cycle_parser = subparsers.add_parser(
        "run-cycle",
        help="Run one end-to-end routing, compaction, and Dream-RSI evolution cycle.",
    )
    cycle_parser.add_argument("policy_path", type=Path)
    cycle_parser.add_argument("harness_config_path", type=Path)
    cycle_parser.add_argument("vault_path", type=Path)
    cycle_parser.add_argument("--repo-root", type=Path, required=True)
    cycle_parser.add_argument("--overlay", type=Path, default=None)
    cycle_parser.add_argument("--factory-records", type=Path, default=None)
    cycle_parser.add_argument("--server-url", type=str, default=None)
    cycle_parser.add_argument("--token-env", type=str, default="FACTORY_TOKEN")
    cycle_parser.add_argument("--slot-id", type=str, default=None)
    cycle_parser.add_argument("--task-key", type=str, default=None)
    cycle_parser.add_argument("--now", type=str, default=None)
    cycle_parser.add_argument("--state-file", type=Path, default=None)
    cycle_parser.add_argument("--admission-evidence", type=Path, default=None)
    cycle_parser.add_argument("--apply-route", action="store_true")
    cycle_parser.add_argument("--limit", type=int, default=100)
    cycle_parser.add_argument("--max-pages", type=int, default=20)
    cycle_parser.add_argument("--plugin-dir", type=Path, default=None)
    cycle_parser.add_argument("--include-optional", action="store_true")
    cycle_parser.add_argument("--allow-plugin-refs", action="store_true")

    promote_parser = subparsers.add_parser(
        "promote-vault",
        help="Evaluate and monotonically promote 3x admission flags on a vault record.",
    )
    promote_parser.add_argument("vault_path", type=Path)
    promote_parser.add_argument("--attempt-id", type=str, required=True)
    promote_parser.add_argument("--sealed-eval", choices=["passed", "failed"], default=None)
    promote_parser.add_argument("--pr-merged-at", type=str, default=None)
    promote_parser.add_argument("--pr-closed-unmerged", action="store_true")
    promote_parser.add_argument("--incident", action="store_true")
    promote_parser.add_argument("--now", type=str, default=None)

    evolve_parser = subparsers.add_parser(
        "evolve-weekly",
        help="Run Dream-RSI weekly evolution with Golden and hidden Holdout probe results.",
    )
    evolve_parser.add_argument("harness_config_path", type=Path)
    evolve_parser.add_argument("vault_path", type=Path)
    evolve_parser.add_argument("--probes", type=Path, required=True)
    evolve_parser.add_argument("--repo-root", type=Path, default=None)
    evolve_parser.add_argument("--router-policy", type=Path, default=None)
    evolve_parser.add_argument("--apply", action="store_true")
    evolve_parser.add_argument("--dry-run", action="store_true")
    evolve_parser.add_argument("--create-pr", action="store_true")
    evolve_parser.add_argument("--base-branch", type=str, default="main")

    serve_parser = subparsers.add_parser(
        "serve",
        help="Continuously run live incremental Open-Conductor cycles against Factory.",
    )
    serve_parser.add_argument("policy_path", type=Path)
    serve_parser.add_argument("harness_config_path", type=Path)
    serve_parser.add_argument("vault_path", type=Path)
    serve_parser.add_argument("--repo-root", type=Path, required=True)
    serve_parser.add_argument("--overlay", type=Path, default=None)
    serve_parser.add_argument("--server-url", type=str, default=None)
    serve_parser.add_argument("--token-env", type=str, default="FACTORY_TOKEN")
    serve_parser.add_argument("--state-file", type=Path, default=None)
    serve_parser.add_argument("--admission-evidence", type=Path, default=None)
    serve_parser.add_argument("--apply-route", action="store_true")
    serve_parser.add_argument("--slot-id", type=str, default=None)
    serve_parser.add_argument("--task-key", type=str, default=None)
    serve_parser.add_argument("--plugin-dir", type=Path, default=None)
    serve_parser.add_argument("--include-optional", action="store_true")
    serve_parser.add_argument("--allow-plugin-refs", action="store_true")
    serve_parser.add_argument("--limit", type=int, default=100)
    serve_parser.add_argument("--max-pages", type=int, default=20)
    serve_parser.add_argument("--interval-seconds", type=float, default=60.0)
    serve_parser.add_argument("--max-cycles", type=int, default=0)
    serve_parser.add_argument("--fail-fast", action="store_true")

    adapters_parser = subparsers.add_parser(
        "adapters",
        help="List, inspect, check, and export pluggable agent adapter plugins.",
    )
    adapters_sub = adapters_parser.add_subparsers(dest="adapters_command")

    adapters_list = adapters_sub.add_parser(
        "list",
        help="List registered adapter plugins.",
    )
    adapters_list.add_argument("--include-optional", action="store_true")
    adapters_list.add_argument("--plugin-dir", type=Path, default=None)

    adapters_inspect = adapters_sub.add_parser(
        "inspect",
        help="Print metadata descriptor for a single adapter plugin.",
    )
    adapters_inspect.add_argument("adapter_id", type=str)
    adapters_inspect.add_argument("--include-optional", action="store_true")
    adapters_inspect.add_argument("--plugin-dir", type=Path, default=None)

    adapters_check = adapters_sub.add_parser(
        "check",
        help="Check overlay slot bindings and environment readiness without exposing secrets.",
    )
    adapters_check.add_argument("overlay_path", type=Path)
    adapters_check.add_argument("--include-optional", action="store_true")
    adapters_check.add_argument("--plugin-dir", type=Path, default=None)
    adapters_check.add_argument("--allow-plugin-refs", action="store_true")
    adapters_check.add_argument("--strict", action="store_true")

    adapters_export = adapters_sub.add_parser(
        "export-factory",
        help="Export enabled overlay bindings as strict factoryd {image, adapter, keeper?}.",
    )
    adapters_export.add_argument("overlay_path", type=Path)
    adapters_export.add_argument("--include-optional", action="store_true")
    adapters_export.add_argument("--plugin-dir", type=Path, default=None)
    adapters_export.add_argument("--allow-plugin-refs", action="store_true")

    return parser


def _handle_validate_contract(kind: str, path: Path) -> int:
    validator = _VALIDATORS[kind]
    try:
        payload = parse_json_file(path)
        validator(payload)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{kind}: valid ({path})")
    return 0


def _handle_scrub_trajectory(path: Path, output: Path | None) -> int:
    try:
        payload = parse_json_file(path)
        result = scrub_trajectory_payload(payload)
        serialized = json.dumps(trajectory_to_dict(result.record), indent=2) + "\n"
        if output is not None:
            write_text_atomic(output, serialized)
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if output is not None:
        print(f"scrubbed: {output} (findings={len(result.findings)})")
    else:
        sys.stdout.write(serialized)
    return 0


def _handle_vault_stats(path: Path) -> int:
    try:
        stats = TrajectoryVault(path).stats()
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = {
        "total_records": stats.total_records,
        "triple_filtered": stats.triple_filtered,
        "roots": stats.roots,
        "slots": dict(stats.slots),
    }
    print(json.dumps(payload))
    return 0


def _handle_filter_vault(path: Path, output: Path | None) -> int:
    try:
        records = TrajectoryVault(path).load_all()
        admitted = filter_admitted_records(records)
        lines = [json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in admitted]
        content = "\n".join(lines) + ("\n" if lines else "")
        if output is not None:
            write_text_atomic(output, content)
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if output is not None:
        print(f"filtered: {output} (admitted={len(admitted)}/{len(records)})")
    else:
        sys.stdout.write(content)
    return 0


def _parse_rfc3339_now(raw_now: str | None) -> datetime:
    if raw_now is None:
        return datetime.now(UTC)
    try:
        return datetime.fromisoformat(raw_now)
    except ValueError as exc:
        raise ContractError("--now must be an RFC 3339 timestamp") from exc


def _read_ndjson_records(path: Path) -> list[dict[str, object]]:
    raw_text = path.read_text(encoding="utf-8")
    raw_records: list[dict[str, object]] = []
    for line_no, line in enumerate(raw_text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        loaded: object = json.loads(stripped)
        if not isinstance(loaded, Mapping):
            raise ContractError(f"{path}:{line_no}: expected JSON object")
        item: dict[str, object] = {}
        for key, value in loaded.items():
            if not isinstance(key, str):
                raise ContractError(f"{path}:{line_no}: keys must be strings")
            item[key] = value
        raw_records.append(item)
    return raw_records


def _write_converted_records(
    result: FactoryConversionResult,
    output: Path | None,
    *,
    next_cursor: str | None = None,
) -> int:
    if output is not None:
        vault = TrajectoryVault(output)
        added = 0
        for rec in result.records:
            if vault.append(rec) is AppendStatus.ADDED:
                added += 1
        summary: dict[str, object] = {
            "imported": len(result.records),
            "added": added,
            "skipped_deltas": result.skipped_deltas,
            "deduplicated_events": result.deduplicated_events,
            "unmapped_agent_records": result.unmapped_agent_records,
            "fallback_triggers": [trig.value for trig in result.fallback_triggers],
        }
        if next_cursor is not None:
            summary["next_cursor"] = next_cursor
        print(json.dumps(summary))
        return added
    lines = [json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in result.records]
    sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))
    return len(result.records)


def _handle_route_select(
    policy_path: Path,
    vault_path: Path | None,
    overlay_path: Path | None = None,
    plugin_dir: Path | None = None,
    include_optional: bool = False,
    allow_plugin_refs: bool = False,
) -> int:
    try:
        policy = parse_router_policy(parse_json_file(policy_path))
        overlay = (
            parse_overlay_config(parse_json_file(overlay_path))
            if overlay_path is not None
            else None
        )
        registry = (
            create_default_registry(
                include_optional=include_optional,
                plugin_dir=plugin_dir,
            )
            if overlay is not None
            else None
        )
        active_policy, skipped = filter_policy_by_overlay(
            policy,
            overlay,
            registry=registry,
            load_plugins=allow_plugin_refs,
        )
        router = UCB1Router(active_policy)
        if vault_path is not None:
            router.seed_from_records(TrajectoryVault(vault_path).load_all())
        decision = router.select_slot(now=datetime.now(UTC))
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload: dict[str, object] = {
        "slot_id": str(decision.slot_id),
        "ucb_score": None if math.isinf(decision.ucb_score) else round(decision.ucb_score, 6),
        "used_fallback": decision.used_fallback,
        "reason": decision.reason,
    }
    if overlay_path is not None:
        payload["skipped_unbound_slots"] = [str(sid) for sid in skipped]
    print(json.dumps(payload, allow_nan=False))
    return 0


def _handle_compact(
    config_path: Path,
    vault_path: Path,
    repo_root: Path,
    raw_now: str | None,
) -> int:
    try:
        config = parse_harness_config(parse_json_file(config_path))
        records = TrajectoryVault(vault_path).load_all()
        now_dt = _parse_rfc3339_now(raw_now)
        report = run_sleep_compaction(repo_root, config, records, now=now_dt)
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "pruned_count": report.pruned_count,
        "retained_count": report.retained_count,
        "pitfalls_entries": report.pitfalls_entries,
        "runbook_entries": report.runbook_entries,
        "touched_parts": [part.value for part in report.touched_parts],
        "files_written": list(report.files_written),
    }
    print(json.dumps(payload))
    return 0


def _handle_replay_evolution(vault_path: Path) -> int:
    try:
        records = TrajectoryVault(vault_path).load_all()
        samples = dream_rsi_offline_replay(records)
        proposals = propose_harness_mutations(samples)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "sample_count": len(samples),
        "proposal_count": len(proposals),
        "proposals": [
            {
                "proposal_id": prop.proposal_id,
                "target_part": prop.target_part.value,
                "estimated_gain": prop.estimated_gain,
                "patch": dict(prop.patch),
            }
            for prop in proposals
        ],
    }
    print(json.dumps(payload))
    return 0


def _load_optional_tunable_policy_params(
    policy_path: Path | None,
    harness_config_path: Path | None,
    repo_root: Path | None,
) -> dict[str, PolicyParamValue] | None:
    if policy_path is None and harness_config_path is None and repo_root is None:
        return None
    if (harness_config_path is None) != (repo_root is None):
        raise ContractError("--harness-config and --repo-root must be provided together")
    policy = (
        parse_router_policy(parse_json_file(policy_path))
        if policy_path is not None
        else None
    )
    harness_config = (
        parse_harness_config(parse_json_file(harness_config_path))
        if harness_config_path is not None
        else None
    )
    return build_tunable_policy_params(
        policy,
        harness_config=harness_config,
        repo_root=repo_root,
    )


def _handle_factory_import(
    records_path: Path,
    slot_id: str,
    policy_id: str,
    task_key: str,
    output: Path | None,
    policy_path: Path | None = None,
    harness_config_path: Path | None = None,
    repo_root: Path | None = None,
) -> int:
    try:
        raw_records = _read_ndjson_records(records_path)
        if not slot_id.strip() or not policy_id.strip() or not task_key.strip():
            raise ContractError("slot_id, policy_id, and task_key must be non-empty")
        tunable_params = _load_optional_tunable_policy_params(
            policy_path,
            harness_config_path,
            repo_root,
        )
        existing_records = (
            TrajectoryVault(output).load_all()
            if output is not None and output.exists()
            else ()
        )
        result = convert_factory_records(
            raw_records,
            slot_id=SlotId(slot_id),
            policy_id=PolicyId(policy_id),
            task_key=TaskKey(task_key),
            existing_records=existing_records,
            policy_params=tunable_params,
        )
        _write_converted_records(result, output)
    except (ContractError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _parse_types_arg(raw_types: str | None) -> tuple[str, ...] | None:
    if raw_types is None:
        return None
    parts = tuple(item.strip() for item in raw_types.split(",") if item.strip())
    return parts or None


def _handle_factory_sync(
    server_url: str | None,
    token_env: str,
    slot_id: str | None,
    policy_id: str,
    task_key: str,
    limit: int,
    max_pages: int,
    after: str | None,
    output: Path | None,
    overlay_path: Path | None = None,
    plugin_dir: Path | None = None,
    include_optional: bool = False,
    allow_plugin_refs: bool = False,
    agent: str | None = None,
    raw_types: str | None = None,
    state_file: Path | None = None,
    policy_path: Path | None = None,
    harness_config_path: Path | None = None,
    repo_root: Path | None = None,
) -> int:
    try:
        resolved_url = (
            server_url if server_url is not None else os.environ.get("FACTORY_SERVER_URL")
        )
        if not resolved_url:
            raise ContractError("server_url or FACTORY_SERVER_URL environment variable is required")
        if slot_id is None and overlay_path is None:
            raise ContractError("either --slot-id or --overlay is required")
        if slot_id is not None and not slot_id.strip():
            raise ContractError("slot_id must be non-empty")
        if not policy_id.strip() or not task_key.strip():
            raise ContractError("policy_id and task_key must be non-empty")

        state_store = SyncStateStore(state_file) if state_file is not None else None
        initial_after = after
        if initial_after is None and state_store is not None:
            initial_after = state_store.load().last_record_cursor

        client = FactoryApiClient(
            FactoryClientConfig(
                server_url=resolved_url,
                token_env=token_env or None,
                max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
            )
        )
        overlay = (
            parse_overlay_config(parse_json_file(overlay_path))
            if overlay_path is not None
            else None
        )
        registry = (
            create_default_registry(
                include_optional=include_optional,
                plugin_dir=plugin_dir,
            )
            if overlay is not None
            else None
        )
        agents: tuple[FactoryAgentSummary, ...] = ()
        fallback_slot_id: SlotId
        if overlay is not None:
            enabled_slots = [
                sid for sid in sorted(overlay.slots.keys(), key=str) if overlay.slots[sid].enabled
            ]
            if not enabled_slots:
                raise ContractError("overlay defines no enabled slots")
            try:
                agents = client.list_agents()
            except ContractError as exc:
                if "HTTP 404" not in str(exc):
                    raise
            fallback_slot_id = SlotId(slot_id) if slot_id is not None else enabled_slots[0]
        else:
            assert slot_id is not None
            fallback_slot_id = SlotId(slot_id)

        batch = client.fetch_records_incremental(
            limit=limit,
            max_pages=max_pages,
            after=initial_after,
            agent=agent,
            types=_parse_types_arg(raw_types),
        )
        resolved_agent_slot_map: dict[str, SlotId] | None = None
        if overlay is not None:
            resolved_agent_slot_map = resolve_agent_slot_map(
                overlay,
                agents=agents,
                raw_records=batch.records,
                client=client,
                registry=registry,
                load_plugins=allow_plugin_refs,
            )
        tunable_params = _load_optional_tunable_policy_params(
            policy_path,
            harness_config_path,
            repo_root,
        )
        existing_records = (
            TrajectoryVault(output).load_all()
            if output is not None and output.exists()
            else ()
        )
        result = convert_factory_records(
            batch.records,
            slot_id=fallback_slot_id,
            policy_id=PolicyId(policy_id),
            task_key=TaskKey(task_key),
            agent_slot_map=resolved_agent_slot_map,
            existing_records=existing_records,
            drop_unmapped_agents=overlay is not None,
            policy_params=tunable_params,
        )
        _write_converted_records(result, output, next_cursor=batch.next_after)
        if state_store is not None:
            state_store.advance(
                last_record_cursor=batch.next_after,
                run_at=datetime.now(UTC),
                selected_slot=None,
                imported_count=len(result.records),
            )
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _handle_factory_verify(
    overlay_path: Path,
    server_url: str | None,
    token_env: str,
    limit: int,
    plugin_dir: Path | None,
    include_optional: bool,
    allow_plugin_refs: bool,
    strict: bool,
) -> int:
    try:
        resolved_url = (
            server_url if server_url is not None else os.environ.get("FACTORY_SERVER_URL")
        )
        if not resolved_url:
            raise ContractError("server_url or FACTORY_SERVER_URL environment variable is required")
        overlay = parse_overlay_config(parse_json_file(overlay_path))
        registry = create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        client = FactoryApiClient(
            FactoryClientConfig(
                server_url=resolved_url,
                token_env=token_env or None,
                max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
            )
        )
        report = verify_factory_live(
            client,
            overlay,
            registry=registry,
            load_plugins=allow_plugin_refs,
            record_limit=limit,
        )
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "overlay_id": overlay.overlay_id,
        "ok": report.ok,
        "agents_count": report.agents_count,
        "active_harnesses": list(report.active_harnesses),
        "expected_harnesses": list(report.expected_harnesses),
        "missing_harnesses": list(report.missing_harnesses),
        "unexpected_disabled_harnesses": list(report.unexpected_disabled_harnesses),
        "mapped_agents": {k: str(v) for k, v in report.mapped_agents.items()},
        "logins": [
            {
                "id": login.login_id,
                "harness": login.harness,
                "group": login.group,
                "state": login.state_type,
                "why": login.why,
            }
            for login in report.logins
        ],
        "records_fetched": report.records_fetched,
        "converted_trajectories": report.converted_trajectories,
        "skipped_deltas": report.skipped_deltas,
        "deduplicated_events": report.deduplicated_events,
        "unmapped_agent_records": report.unmapped_agent_records,
        "fallback_triggers": list(report.fallback_triggers),
    }
    print(json.dumps(payload))
    if report.unexpected_disabled_harnesses or (strict and not report.ok):
        return 2
    return 0


def _execute_single_cycle(
    policy_path: Path,
    harness_config_path: Path,
    vault_path: Path,
    repo_root: Path,
    overlay_path: Path | None,
    factory_records_path: Path | None,
    server_url: str | None,
    token_env: str,
    slot_id: str | None,
    task_key: str | None,
    now_dt: datetime,
    *,
    state_file: Path | None = None,
    admission_evidence_path: Path | None = None,
    apply_route: bool = False,
    limit: int = 100,
    max_pages: int = 20,
    plugin_dir: Path | None = None,
    include_optional: bool = False,
    allow_plugin_refs: bool = False,
) -> dict[str, object]:
    if factory_records_path is not None and server_url is not None:
        raise ContractError("cannot combine --factory-records and --server-url")
    policy = parse_router_policy(parse_json_file(policy_path))
    harness_config = parse_harness_config(parse_json_file(harness_config_path))
    overlay = (
        parse_overlay_config(parse_json_file(overlay_path))
        if overlay_path is not None
        else None
    )
    registry = (
        create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        if overlay is not None
        else None
    )
    state_store = SyncStateStore(state_file) if state_file is not None else None
    raw_records: Sequence[Mapping[str, object]] = ()
    agents: tuple[FactoryAgentSummary, ...] = ()
    logins: tuple[FactoryLoginSummary, ...] = ()
    agent_slot_map: dict[str, SlotId] = {}
    next_cursor: str | None = None
    live_client: FactoryApiClient | None = None
    if factory_records_path is not None:
        raw_records = _read_ndjson_records(factory_records_path)
    elif server_url is not None:
        live_client = FactoryApiClient(
            FactoryClientConfig(
                server_url=server_url,
                token_env=token_env or None,
                max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
            )
        )
        if overlay is not None:
            try:
                agents = live_client.list_agents()
            except ContractError as exc:
                if "HTTP 404" not in str(exc):
                    raise
        try:
            logins = live_client.list_logins()
        except ContractError as exc:
            if "HTTP 404" not in str(exc):
                raise
        initial_after = (
            state_store.load().last_record_cursor if state_store is not None else None
        )
        batch = live_client.fetch_records_incremental(
            limit=limit,
            max_pages=max_pages,
            after=initial_after,
        )
        raw_records = batch.records
        next_cursor = batch.next_after
        if overlay is not None:
            agent_slot_map = resolve_agent_slot_map(
                overlay,
                agents=agents,
                raw_records=raw_records,
                client=live_client,
                registry=registry,
                load_plugins=allow_plugin_refs,
            )

    ingest_slot: SlotId | None = None
    if slot_id is not None:
        if not slot_id.strip():
            raise ContractError("--slot-id must be non-empty")
        ingest_slot = SlotId(slot_id)
    ingest_task: TaskKey | None = None
    if task_key is not None:
        if not task_key.strip():
            raise ContractError("--task-key must be non-empty")
        ingest_task = TaskKey(task_key)

    admission_updates = (
        parse_admission_evidence_file(admission_evidence_path)
        if admission_evidence_path is not None
        else ()
    )
    has_live_overlay = overlay is not None and live_client is not None
    report = run_pipeline_cycle(
        policy,
        harness_config,
        vault_path,
        repo_root,
        overlay=overlay,
        registry=registry,
        load_plugins=allow_plugin_refs,
        raw_factory_records=raw_records,
        factory_logins=logins,
        agent_slot_map=agent_slot_map if has_live_overlay else None,
        ingest_slot_id=ingest_slot,
        ingest_task_key=ingest_task,
        now=now_dt,
        next_cursor=next_cursor,
        drop_unmapped_agents=has_live_overlay,
        admission_updates=admission_updates,
    )
    applied_patches: tuple[str, ...] = ()
    if (
        apply_route
        and live_client is not None
        and overlay is not None
        and report.route_reason != "all-slots-circuit-open"
    ):
        compacted_instructions = render_compacted_instructions_summary(repo_root, harness_config)
        applied_patches = apply_route_to_factory(
            live_client,
            agents,
            overlay,
            report.selected_slot,
            registry=registry,
            load_plugins=allow_plugin_refs,
            instructions=compacted_instructions,
        )
    if state_store is not None:
        state_store.advance(
            last_record_cursor=report.next_cursor,
            run_at=now_dt,
            selected_slot=report.selected_slot,
            imported_count=report.imported_records,
        )

    return {
        "imported_records": report.imported_records,
        "vault_added": report.vault_added,
        "vault_total": report.vault_total,
        "admitted_count": report.admitted_count,
        "active_slots": [str(sid) for sid in report.active_slots],
        "skipped_unbound_slots": [str(sid) for sid in report.skipped_unbound_slots],
        "unready_slots": [str(sid) for sid in report.unready_slots],
        "selected_slot": str(report.selected_slot),
        "route_reason": report.route_reason,
        "applied_patches": list(applied_patches),
        "next_cursor": report.next_cursor,
        "unmapped_agent_records": report.unmapped_agent_records,
        "promoted_attempts": [str(aid) for aid in report.promoted_attempts],
        "newly_admitted_attempts": [str(aid) for aid in report.newly_admitted_attempts],
        "compaction_files_written": list(report.compaction_files_written),
        "replay_samples": report.replay_samples,
        "evolution_proposals": report.evolution_proposals,
        "distillation_ready": report.distillation_ready,
    }


def _handle_run_cycle(
    policy_path: Path,
    harness_config_path: Path,
    vault_path: Path,
    repo_root: Path,
    overlay_path: Path | None,
    factory_records_path: Path | None,
    server_url: str | None,
    token_env: str,
    slot_id: str | None,
    task_key: str | None,
    raw_now: str | None,
    state_file: Path | None = None,
    apply_route: bool = False,
    limit: int = 100,
    max_pages: int = 20,
    plugin_dir: Path | None = None,
    include_optional: bool = False,
    allow_plugin_refs: bool = False,
    admission_evidence_path: Path | None = None,
) -> int:
    try:
        now_dt = _parse_rfc3339_now(raw_now)
        payload = _execute_single_cycle(
            policy_path,
            harness_config_path,
            vault_path,
            repo_root,
            overlay_path,
            factory_records_path,
            server_url,
            token_env,
            slot_id,
            task_key,
            now_dt,
            state_file=state_file,
            admission_evidence_path=admission_evidence_path,
            apply_route=apply_route,
            limit=limit,
            max_pages=max_pages,
            plugin_dir=plugin_dir,
            include_optional=include_optional,
            allow_plugin_refs=allow_plugin_refs,
        )
    except (ContractError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(payload))
    return 0


def _handle_promote_vault(
    vault_path: Path,
    attempt_id_str: str,
    sealed_eval: str | None,
    pr_merged_at_raw: str | None,
    pr_closed_unmerged: bool,
    incident_reported: bool,
    raw_now: str | None,
) -> int:
    try:
        if not attempt_id_str.strip():
            raise ContractError("--attempt-id must be non-empty")
        attempt_id = AttemptId(attempt_id_str)
        vault = TrajectoryVault(vault_path)
        record = vault.get(attempt_id)
        if record is None:
            raise ContractError(f"unknown attempt_id {attempt_id!r}")
        now_dt = _parse_rfc3339_now(raw_now)
        pr_merged_at: datetime | None = None
        if pr_merged_at_raw is not None:
            pr_merged_at = _parse_rfc3339_now(pr_merged_at_raw)

        if sealed_eval == "passed":
            sealed_val: bool | None = True
        elif sealed_eval == "failed":
            sealed_val = False
        elif record.sealed_eval_passed:
            sealed_val = True
        else:
            sealed_val = None

        decision = evaluate_admission(
            AdmissionEvidence(
                attempt_id=attempt_id,
                scrubbed=record.scrubbed,
                outcome=record.outcome,
                sealed_eval_passed=sealed_val,
                pr_merged_at=pr_merged_at,
                pr_closed_unmerged=pr_closed_unmerged,
                incident_reported=incident_reported,
            ),
            now=now_dt,
        )
        promote_sealed: bool | None = True if sealed_val is True else None
        promote_merged: bool | None = (
            True
            if pr_merged_at is not None
            and decision.state in (AdmissionState.PR_MERGED, AdmissionState.ADMITTED)
            else None
        )
        promote_incident_free: bool | None = (
            True if decision.state is AdmissionState.ADMITTED else None
        )
        updated = record
        if any(
            flag is not None
            for flag in (promote_sealed, promote_merged, promote_incident_free)
        ):
            updated = vault.promote(
                attempt_id,
                sealed_eval_passed=promote_sealed,
                pr_merged=promote_merged,
                incident_free_24h=promote_incident_free,
            )
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "attempt_id": str(updated.attempt_id),
        "state": decision.state.value,
        "admitted": decision.admitted,
        "reason": decision.reason,
        "passes_triple_filter": updated.passes_triple_filter(),
    }
    print(json.dumps(payload))
    return 0


def _require_probe_rate(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ContractError(f"{field}: expected finite number in [0.0, 1.0]")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ContractError(f"{field}: expected finite number in [0.0, 1.0]")
    return num


def _handle_evolve_weekly(
    harness_config_path: Path,
    vault_path: Path,
    probes_path: Path,
    *,
    repo_root: Path | None = None,
    router_policy_path: Path | None = None,
    apply_patches: bool = False,
    dry_run: bool = False,
    create_pr: bool = False,
    base_branch: str = "main",
) -> int:
    try:
        if apply_patches and dry_run:
            raise ContractError("cannot combine --apply and --dry-run")
        if create_pr and not (apply_patches or dry_run):
            raise ContractError("--create-pr requires --apply or --dry-run")
        if (apply_patches or dry_run or create_pr) and repo_root is None:
            raise ContractError(
                "--repo-root is required when using --apply, --dry-run, or --create-pr"
            )
        config = parse_harness_config(parse_json_file(harness_config_path))
        records = TrajectoryVault(vault_path).load_all()
        probes_raw = parse_json_file(probes_path)
        validate_public_hygiene(probes_raw, field="probes")
        allowed_keys = frozenset(
            {
                "baseline_golden",
                "baseline_holdout",
                "default_golden",
                "default_holdout",
                "proposals",
            }
        )
        extra = sorted(frozenset(probes_raw.keys()) - allowed_keys)
        if extra:
            raise ContractError(f"probes: unexpected keys: {', '.join(extra)}")
        if "baseline_golden" not in probes_raw or "baseline_holdout" not in probes_raw:
            raise ContractError("probes: baseline_golden and baseline_holdout are required")
        base_golden = _require_probe_rate(probes_raw["baseline_golden"], "probes.baseline_golden")
        base_holdout = _require_probe_rate(
            probes_raw["baseline_holdout"], "probes.baseline_holdout"
        )
        default_golden = (
            _require_probe_rate(probes_raw["default_golden"], "probes.default_golden")
            if "default_golden" in probes_raw
            else base_golden
        )
        default_holdout = (
            _require_probe_rate(probes_raw["default_holdout"], "probes.default_holdout")
            if "default_holdout" in probes_raw
            else base_holdout
        )
        per_proposal: dict[str, tuple[float, float]] = {}
        if "proposals" in probes_raw:
            raw_map = probes_raw["proposals"]
            if not isinstance(raw_map, Mapping):
                raise ContractError("probes.proposals: expected JSON object")
            for prop_id, entry in raw_map.items():
                if not isinstance(prop_id, str) or not prop_id.strip():
                    raise ContractError("probes.proposals: keys must be non-empty strings")
                if not isinstance(entry, Mapping):
                    raise ContractError(f"probes.proposals.{prop_id}: expected JSON object")
                entry_keys = frozenset(entry.keys())
                if entry_keys != frozenset({"golden", "holdout"}):
                    raise ContractError(
                        f"probes.proposals.{prop_id}: exact keys golden, holdout required"
                    )
                cand_g = _require_probe_rate(entry["golden"], f"probes.proposals.{prop_id}.golden")
                cand_h = _require_probe_rate(
                    entry["holdout"], f"probes.proposals.{prop_id}.holdout"
                )
                per_proposal[prop_id] = (cand_g, cand_h)

        def _probe_fn(proposal: HarnessProposal) -> tuple[float, float]:
            return per_proposal.get(proposal.proposal_id, (default_golden, default_holdout))

        plan = run_weekly_evolution(
            records,
            config,
            probe_fn=_probe_fn,
            baseline_golden=base_golden,
            baseline_holdout=base_holdout,
        )
        apply_result: EvolutionApplyResult | None = None
        pr_result: EvolutionPrResult | None = None
        if apply_patches or dry_run:
            assert repo_root is not None
            apply_result = apply_evolution_plan(
                plan,
                config,
                repo_root,
                router_policy_path=router_policy_path,
                dry_run=dry_run,
            )
            if create_pr:
                pr_result = create_evolution_pr(
                    apply_result,
                    repo_root,
                    base_branch=base_branch,
                    dry_run=dry_run,
                )
    except (ContractError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload: dict[str, object] = {
        "accepted_proposals": [prop.proposal_id for prop in plan.accepted_proposals],
        "rejected_proposals": [prop.proposal_id for prop in plan.rejected_proposals],
        "touched_parts": [part.value for part in plan.touched_parts],
        "composed_patch": {
            part.value: dict(patch) for part, patch in plan.composed_patch.items()
        },
        "probe_outcomes": [
            {
                "proposal_id": out.proposal_id,
                "target_part": out.target_part.value,
                "golden_pass_rate": out.golden_pass_rate,
                "holdout_pass_rate": out.holdout_pass_rate,
                "passed_golden": out.passed_golden,
                "passed_holdout": out.passed_holdout,
                "accepted": out.accepted,
                "reason": out.reason,
            }
            for out in plan.probe_outcomes
        ],
    }
    if apply_result is not None:
        payload["apply"] = {
            "dry_run": apply_result.dry_run,
            "plan_digest": apply_result.plan_digest,
            "files_written": list(apply_result.files_written),
            "changes": [
                {
                    "part": change.part.value,
                    "relative_path": change.relative_path,
                    "before_sha256": change.before_sha256,
                    "after_sha256": change.after_sha256,
                    "changed": change.changed,
                    "applied_keys": list(change.applied_keys),
                }
                for change in apply_result.changes
            ],
            "branch_name": apply_result.branch_name,
            "commit_title": apply_result.commit_title,
            "pr_title": apply_result.pr_title,
        }
    if pr_result is not None:
        payload["pr"] = {
            "dry_run": pr_result.dry_run,
            "executed": pr_result.executed,
            "branch_name": pr_result.branch_name,
            "base_branch": pr_result.base_branch,
            "commit_title": pr_result.commit_title,
            "pr_title": pr_result.pr_title,
            "pr_body": pr_result.pr_body,
            "commands": [list(cmd) for cmd in pr_result.commands],
            "pr_url": pr_result.pr_url,
        }
    print(json.dumps(payload))
    return 0


def _handle_serve(
    policy_path: Path,
    harness_config_path: Path,
    vault_path: Path,
    repo_root: Path,
    overlay_path: Path | None,
    server_url: str | None,
    token_env: str,
    state_file: Path | None,
    apply_route: bool,
    slot_id: str | None,
    task_key: str | None,
    plugin_dir: Path | None,
    include_optional: bool,
    allow_plugin_refs: bool,
    limit: int,
    max_pages: int,
    interval_seconds: float,
    max_cycles: int,
    fail_fast: bool,
    admission_evidence_path: Path | None = None,
) -> int:
    resolved_url = server_url if server_url is not None else os.environ.get("FACTORY_SERVER_URL")
    if not resolved_url:
        print(
            "error: server_url or FACTORY_SERVER_URL environment variable is required",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(interval_seconds) or interval_seconds < 0.0:
        print("error: --interval-seconds must be a finite number >= 0", file=sys.stderr)
        return 2
    if isinstance(max_cycles, bool) or max_cycles < 0:
        print("error: --max-cycles must be an integer >= 0", file=sys.stderr)
        return 2

    stop_event = threading.Event()

    def _on_signal(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        stop_event.set()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    cycle_num = 0
    try:
        while not stop_event.is_set() and (max_cycles == 0 or cycle_num < max_cycles):
            cycle_num += 1
            try:
                payload = _execute_single_cycle(
                    policy_path,
                    harness_config_path,
                    vault_path,
                    repo_root,
                    overlay_path,
                    None,
                    resolved_url,
                    token_env,
                    slot_id,
                    task_key,
                    datetime.now(UTC),
                    state_file=state_file,
                    admission_evidence_path=admission_evidence_path,
                    apply_route=apply_route,
                    limit=limit,
                    max_pages=max_pages,
                    plugin_dir=plugin_dir,
                    include_optional=include_optional,
                    allow_plugin_refs=allow_plugin_refs,
                )
                print(json.dumps({"cycle": cycle_num, **payload}), flush=True)
            except (ContractError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                safe_msg, _ = scrub_text(str(exc), field="serve.error")
                print(
                    json.dumps({"cycle": cycle_num, "error": safe_msg}),
                    file=sys.stderr,
                    flush=True,
                )
                if fail_fast:
                    return 2
            if max_cycles != 0 and cycle_num >= max_cycles:
                break
            if interval_seconds > 0.0:
                stop_event.wait(interval_seconds)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
    return 0


def _handle_adapters_list(include_optional: bool, plugin_dir: Path | None) -> int:
    try:
        registry = create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        descriptors = registry.list_descriptors(include_optional=include_optional)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"adapters": [desc.to_dict() for desc in descriptors]}))
    return 0


def _handle_adapters_inspect(
    adapter_id: str,
    include_optional: bool,
    plugin_dir: Path | None,
) -> int:
    try:
        registry = create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        descriptor = registry.get(adapter_id).descriptor
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(descriptor.to_dict()))
    return 0


def _handle_adapters_check(
    overlay_path: Path,
    include_optional: bool,
    plugin_dir: Path | None,
    allow_plugin_refs: bool,
    strict: bool,
) -> int:
    try:
        overlay = parse_overlay_config(parse_json_file(overlay_path))
        registry = create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        items = registry.check_overlay(overlay, load_plugins=allow_plugin_refs)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = {
        "overlay_id": overlay.overlay_id,
        "slots": [
            {
                "slot_id": str(item.slot_id),
                "adapter_id": item.adapter_id,
                "enabled": item.enabled,
                "status": item.status.value,
                "missing_env": list(item.missing_env),
                "detail": item.detail,
            }
            for item in items
        ],
    }
    print(json.dumps(payload))
    hard_failure_statuses = {
        AdapterHealthStatus.UNKNOWN_ADAPTER,
        AdapterHealthStatus.OPTIONAL_UNLOADED,
    }
    for item in items:
        if item.enabled and item.status in hard_failure_statuses:
            return 2
        if strict and item.enabled and item.status is not AdapterHealthStatus.READY:
            return 2
    return 0


def _handle_adapters_export_factory(
    overlay_path: Path,
    include_optional: bool,
    plugin_dir: Path | None,
    allow_plugin_refs: bool,
) -> int:
    try:
        overlay = parse_overlay_config(parse_json_file(overlay_path))
        registry = create_default_registry(
            include_optional=include_optional,
            plugin_dir=plugin_dir,
        )
        harnesses = registry.project_overlay_to_factoryd(
            overlay,
            load_plugins=allow_plugin_refs,
        )
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"harnesses": harnesses}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "validate-contract":
        kind: str = args.kind
        path: Path = args.path
        return _handle_validate_contract(kind, path)
    if args.command == "scrub-trajectory":
        in_path: Path = args.path
        out_path: Path | None = args.output
        return _handle_scrub_trajectory(in_path, out_path)
    if args.command == "vault-stats":
        vault_path: Path = args.path
        return _handle_vault_stats(vault_path)
    if args.command == "filter-vault":
        filter_in: Path = args.path
        filter_out: Path | None = args.output
        return _handle_filter_vault(filter_in, filter_out)
    if args.command == "route-select":
        policy_path: Path = args.policy_path
        opt_vault: Path | None = args.vault
        opt_overlay: Path | None = args.overlay
        opt_plugin_dir: Path | None = args.plugin_dir
        opt_include: bool = args.include_optional
        opt_allow_refs: bool = args.allow_plugin_refs
        return _handle_route_select(
            policy_path,
            opt_vault,
            opt_overlay,
            opt_plugin_dir,
            opt_include,
            opt_allow_refs,
        )
    if args.command == "compact":
        cfg_path: Path = args.config_path
        v_path: Path = args.vault_path
        root_path: Path = args.repo_root
        raw_now: str | None = args.now
        return _handle_compact(cfg_path, v_path, root_path, raw_now)
    if args.command == "replay-evolution":
        replay_vault: Path = args.vault_path
        return _handle_replay_evolution(replay_vault)
    if args.command == "factory-import":
        rec_path: Path = args.records_path
        slot_arg: str = args.slot_id
        policy_arg: str = args.policy_id
        task_arg: str = args.task_key
        out_vault: Path | None = args.output
        imp_policy: Path | None = args.policy
        imp_harness: Path | None = args.harness_config
        imp_repo_root: Path | None = args.repo_root
        return _handle_factory_import(
            rec_path,
            slot_arg,
            policy_arg,
            task_arg,
            out_vault,
            imp_policy,
            imp_harness,
            imp_repo_root,
        )
    if args.command == "factory-sync":
        sync_url: str | None = args.server_url
        sync_token_env: str = args.token_env
        sync_slot: str | None = args.slot_id
        sync_policy: str = args.policy_id
        sync_task: str = args.task_key
        sync_limit: int = args.limit
        sync_pages: int = args.max_pages
        sync_after: str | None = args.after
        sync_output: Path | None = args.output
        sync_overlay: Path | None = args.overlay
        sync_plugin_dir: Path | None = args.plugin_dir
        sync_include_opt: bool = args.include_optional
        sync_allow_refs: bool = args.allow_plugin_refs
        sync_agent: str | None = args.agent
        sync_types: str | None = args.types
        sync_state_file: Path | None = args.state_file
        sync_policy_path: Path | None = args.policy
        sync_harness_path: Path | None = args.harness_config
        sync_repo_root: Path | None = args.repo_root
        return _handle_factory_sync(
            sync_url,
            sync_token_env,
            sync_slot,
            sync_policy,
            sync_task,
            sync_limit,
            sync_pages,
            sync_after,
            sync_output,
            sync_overlay,
            sync_plugin_dir,
            sync_include_opt,
            sync_allow_refs,
            sync_agent,
            sync_types,
            sync_state_file,
            sync_policy_path,
            sync_harness_path,
            sync_repo_root,
        )
    if args.command == "factory-verify":
        v_overlay: Path = args.overlay_path
        v_url: str | None = args.server_url
        v_token_env: str = args.token_env
        v_limit: int = args.limit
        v_plugin_dir: Path | None = args.plugin_dir
        v_include_opt: bool = args.include_optional
        v_allow_refs: bool = args.allow_plugin_refs
        v_strict: bool = args.strict
        return _handle_factory_verify(
            v_overlay,
            v_url,
            v_token_env,
            v_limit,
            v_plugin_dir,
            v_include_opt,
            v_allow_refs,
            v_strict,
        )
    if args.command == "run-cycle":
        c_policy: Path = args.policy_path
        c_harness: Path = args.harness_config_path
        c_vault: Path = args.vault_path
        c_root: Path = args.repo_root
        c_overlay: Path | None = args.overlay
        c_records: Path | None = args.factory_records
        c_url: str | None = args.server_url
        c_token_env: str = args.token_env
        c_slot: str | None = args.slot_id
        c_task: str | None = args.task_key
        c_now: str | None = args.now
        c_state_file: Path | None = args.state_file
        c_apply_route: bool = args.apply_route
        c_limit: int = args.limit
        c_max_pages: int = args.max_pages
        c_plugin_dir: Path | None = args.plugin_dir
        c_include: bool = args.include_optional
        c_allow_refs: bool = args.allow_plugin_refs
        c_admission: Path | None = args.admission_evidence
        return _handle_run_cycle(
            c_policy,
            c_harness,
            c_vault,
            c_root,
            c_overlay,
            c_records,
            c_url,
            c_token_env,
            c_slot,
            c_task,
            c_now,
            c_state_file,
            c_apply_route,
            c_limit,
            c_max_pages,
            c_plugin_dir,
            c_include,
            c_allow_refs,
            c_admission,
        )
    if args.command == "promote-vault":
        p_vault: Path = args.vault_path
        p_attempt: str = args.attempt_id
        p_sealed: str | None = args.sealed_eval
        p_merged_at: str | None = args.pr_merged_at
        p_closed: bool = args.pr_closed_unmerged
        p_incident: bool = args.incident
        p_now: str | None = args.now
        return _handle_promote_vault(
            p_vault,
            p_attempt,
            p_sealed,
            p_merged_at,
            p_closed,
            p_incident,
            p_now,
        )
    if args.command == "evolve-weekly":
        ew_harness: Path = args.harness_config_path
        ew_vault: Path = args.vault_path
        ew_probes: Path = args.probes
        ew_repo_root: Path | None = args.repo_root
        ew_router_policy: Path | None = args.router_policy
        ew_apply: bool = args.apply
        ew_dry_run: bool = args.dry_run
        ew_create_pr: bool = args.create_pr
        ew_base_branch: str = args.base_branch
        return _handle_evolve_weekly(
            ew_harness,
            ew_vault,
            ew_probes,
            repo_root=ew_repo_root,
            router_policy_path=ew_router_policy,
            apply_patches=ew_apply,
            dry_run=ew_dry_run,
            create_pr=ew_create_pr,
            base_branch=ew_base_branch,
        )
    if args.command == "serve":
        s_policy: Path = args.policy_path
        s_harness: Path = args.harness_config_path
        s_vault: Path = args.vault_path
        s_root: Path = args.repo_root
        s_overlay: Path | None = args.overlay
        s_url: str | None = args.server_url
        s_token_env: str = args.token_env
        s_state_file: Path | None = args.state_file
        s_apply_route: bool = args.apply_route
        s_slot: str | None = args.slot_id
        s_task: str | None = args.task_key
        s_plugin_dir: Path | None = args.plugin_dir
        s_include: bool = args.include_optional
        s_allow_refs: bool = args.allow_plugin_refs
        s_limit: int = args.limit
        s_max_pages: int = args.max_pages
        s_interval: float = args.interval_seconds
        s_max_cycles: int = args.max_cycles
        s_fail_fast: bool = args.fail_fast
        s_admission: Path | None = args.admission_evidence
        return _handle_serve(
            s_policy,
            s_harness,
            s_vault,
            s_root,
            s_overlay,
            s_url,
            s_token_env,
            s_state_file,
            s_apply_route,
            s_slot,
            s_task,
            s_plugin_dir,
            s_include,
            s_allow_refs,
            s_limit,
            s_max_pages,
            s_interval,
            s_max_cycles,
            s_fail_fast,
            s_admission,
        )
    if args.command == "adapters":
        subcmd: str | None = args.adapters_command
        if subcmd == "list":
            l_include: bool = args.include_optional
            l_plugin_dir: Path | None = args.plugin_dir
            return _handle_adapters_list(l_include, l_plugin_dir)
        if subcmd == "inspect":
            i_id: str = args.adapter_id
            i_include: bool = args.include_optional
            i_plugin_dir: Path | None = args.plugin_dir
            return _handle_adapters_inspect(i_id, i_include, i_plugin_dir)
        if subcmd == "check":
            k_overlay: Path = args.overlay_path
            k_include: bool = args.include_optional
            k_plugin_dir: Path | None = args.plugin_dir
            k_allow_refs: bool = args.allow_plugin_refs
            k_strict: bool = args.strict
            return _handle_adapters_check(
                k_overlay, k_include, k_plugin_dir, k_allow_refs, k_strict
            )
        if subcmd == "export-factory":
            e_overlay: Path = args.overlay_path
            e_include: bool = args.include_optional
            e_plugin_dir: Path | None = args.plugin_dir
            e_allow_refs: bool = args.allow_plugin_refs
            return _handle_adapters_export_factory(
                e_overlay, e_include, e_plugin_dir, e_allow_refs
            )
        parser.print_help(sys.stderr)
        return 2
    parser.print_help(sys.stderr)
    return 2
