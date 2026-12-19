from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from open_conductor import __version__
from open_conductor.adapters import create_default_registry
from open_conductor.admission import filter_admitted_records
from open_conductor.compaction import run_sleep_compaction
from open_conductor.contracts import (
    parse_adapter_plugin_manifest,
    parse_harness_config,
    parse_json_file,
    parse_overlay_config,
    parse_router_policy,
    parse_trajectory_record,
    scrub_trajectory_payload,
    trajectory_to_dict,
    write_text_atomic,
)
from open_conductor.evolution import dream_rsi_offline_replay, propose_harness_mutations
from open_conductor.factory_adapter import FactoryConversionResult, convert_factory_records
from open_conductor.factory_client import (
    FACTORY_MAX_RECORD_PAGE_BYTES,
    FactoryAgentSummary,
    FactoryApiClient,
    FactoryClientConfig,
)
from open_conductor.pipeline import (
    filter_policy_by_overlay,
    map_agents_to_slots,
    run_pipeline_cycle,
    verify_factory_live,
)
from open_conductor.router import UCB1Router
from open_conductor.types import AdapterHealthStatus, ContractError, PolicyId, SlotId, TaskKey
from open_conductor.vault import AppendStatus, TrajectoryVault

ValidatorFn = Callable[[Mapping[str, object]], object]

_VALIDATORS: dict[str, ValidatorFn] = {
    "trajectory": parse_trajectory_record,
    "router-policy": parse_router_policy,
    "harness-config": parse_harness_config,
    "overlay": parse_overlay_config,
    "adapter-plugin": parse_adapter_plugin_manifest,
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
    cycle_parser.add_argument("--plugin-dir", type=Path, default=None)
    cycle_parser.add_argument("--include-optional", action="store_true")
    cycle_parser.add_argument("--allow-plugin-refs", action="store_true")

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


def _write_converted_records(result: FactoryConversionResult, output: Path | None) -> None:
    if output is not None:
        vault = TrajectoryVault(output)
        added = 0
        for rec in result.records:
            if vault.append(rec) is AppendStatus.ADDED:
                added += 1
        summary = {
            "imported": len(result.records),
            "added": added,
            "skipped_deltas": result.skipped_deltas,
            "deduplicated_events": result.deduplicated_events,
            "fallback_triggers": [trig.value for trig in result.fallback_triggers],
        }
        print(json.dumps(summary))
    else:
        lines = [json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in result.records]
        sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))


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


def _handle_factory_import(
    records_path: Path,
    slot_id: str,
    policy_id: str,
    task_key: str,
    output: Path | None,
) -> int:
    try:
        raw_records = _read_ndjson_records(records_path)
        if not slot_id.strip() or not policy_id.strip() or not task_key.strip():
            raise ContractError("slot_id, policy_id, and task_key must be non-empty")

        result = convert_factory_records(
            raw_records,
            slot_id=SlotId(slot_id),
            policy_id=PolicyId(policy_id),
            task_key=TaskKey(task_key),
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

        client = FactoryApiClient(
            FactoryClientConfig(
                server_url=resolved_url,
                token_env=token_env or None,
                max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
            )
        )
        agent_slot_map: dict[str, SlotId] = {}
        fallback_slot_id: SlotId
        if overlay_path is not None:
            overlay = parse_overlay_config(parse_json_file(overlay_path))
            registry = create_default_registry(
                include_optional=include_optional,
                plugin_dir=plugin_dir,
            )
            enabled_slots = [
                sid for sid in sorted(overlay.slots.keys(), key=str) if overlay.slots[sid].enabled
            ]
            if not enabled_slots:
                raise ContractError("overlay defines no enabled slots")
            agents: tuple[FactoryAgentSummary, ...] = ()
            try:
                agents = client.list_agents()
            except ContractError as exc:
                if "HTTP 404" not in str(exc):
                    raise
            agent_slot_map = map_agents_to_slots(
                agents,
                overlay,
                registry=registry,
                load_plugins=allow_plugin_refs,
            )
            fallback_slot_id = SlotId(slot_id) if slot_id is not None else enabled_slots[0]
        else:
            assert slot_id is not None
            fallback_slot_id = SlotId(slot_id)

        raw_records = client.fetch_all_records(
            limit=limit,
            max_pages=max_pages,
            after=after,
            agent=agent,
            types=_parse_types_arg(raw_types),
        )
        result = convert_factory_records(
            raw_records,
            slot_id=fallback_slot_id,
            policy_id=PolicyId(policy_id),
            task_key=TaskKey(task_key),
            agent_slot_map=agent_slot_map or None,
        )
        _write_converted_records(result, output)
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
        "fallback_triggers": list(report.fallback_triggers),
    }
    print(json.dumps(payload))
    if report.unexpected_disabled_harnesses or (strict and not report.ok):
        return 2
    return 0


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
    plugin_dir: Path | None = None,
    include_optional: bool = False,
    allow_plugin_refs: bool = False,
) -> int:
    try:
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
        now_dt = _parse_rfc3339_now(raw_now)
        raw_records: Sequence[Mapping[str, object]] = ()
        agent_slot_map: dict[str, SlotId] = {}
        if factory_records_path is not None:
            raw_records = _read_ndjson_records(factory_records_path)
        elif server_url is not None:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=server_url,
                    token_env=token_env or None,
                    max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
                )
            )
            if overlay is not None:
                agents: tuple[FactoryAgentSummary, ...] = ()
                try:
                    agents = client.list_agents()
                except ContractError as exc:
                    if "HTTP 404" not in str(exc):
                        raise
                agent_slot_map = map_agents_to_slots(
                    agents,
                    overlay,
                    registry=registry,
                    load_plugins=allow_plugin_refs,
                )
            raw_records = client.fetch_all_records()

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

        report = run_pipeline_cycle(
            policy,
            harness_config,
            vault_path,
            repo_root,
            overlay=overlay,
            registry=registry,
            load_plugins=allow_plugin_refs,
            raw_factory_records=raw_records,
            agent_slot_map=agent_slot_map or None,
            ingest_slot_id=ingest_slot,
            ingest_task_key=ingest_task,
            now=now_dt,
        )
    except (ContractError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "imported_records": report.imported_records,
        "vault_added": report.vault_added,
        "vault_total": report.vault_total,
        "admitted_count": report.admitted_count,
        "active_slots": [str(sid) for sid in report.active_slots],
        "skipped_unbound_slots": [str(sid) for sid in report.skipped_unbound_slots],
        "selected_slot": str(report.selected_slot),
        "route_reason": report.route_reason,
        "compaction_files_written": list(report.compaction_files_written),
        "replay_samples": report.replay_samples,
        "evolution_proposals": report.evolution_proposals,
        "distillation_ready": report.distillation_ready,
    }
    print(json.dumps(payload))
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
        return _handle_factory_import(rec_path, slot_arg, policy_arg, task_arg, out_vault)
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
        c_plugin_dir: Path | None = args.plugin_dir
        c_include: bool = args.include_optional
        c_allow_refs: bool = args.allow_plugin_refs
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
            c_plugin_dir,
            c_include,
            c_allow_refs,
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
