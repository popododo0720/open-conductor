from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from open_conductor import __version__
from open_conductor.admission import filter_admitted_records
from open_conductor.compaction import run_sleep_compaction
from open_conductor.contracts import (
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
from open_conductor.factory_adapter import convert_factory_records
from open_conductor.router import UCB1Router
from open_conductor.types import ContractError, PolicyId, SlotId, TaskKey
from open_conductor.vault import AppendStatus, TrajectoryVault

ValidatorFn = Callable[[Mapping[str, object]], object]

_VALIDATORS: dict[str, ValidatorFn] = {
    "trajectory": parse_trajectory_record,
    "router-policy": parse_router_policy,
    "harness-config": parse_harness_config,
    "overlay": parse_overlay_config,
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


def _handle_route_select(policy_path: Path, vault_path: Path | None) -> int:
    try:
        policy = parse_router_policy(parse_json_file(policy_path))
        router = UCB1Router(policy)
        if vault_path is not None:
            router.seed_from_records(TrajectoryVault(vault_path).load_all())
        decision = router.select_slot(now=datetime.now(UTC))
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "slot_id": str(decision.slot_id),
        "ucb_score": None if math.isinf(decision.ucb_score) else round(decision.ucb_score, 6),
        "used_fallback": decision.used_fallback,
        "reason": decision.reason,
    }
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
        if raw_now is not None:
            try:
                now_dt = datetime.fromisoformat(raw_now)
            except ValueError as exc:
                raise ContractError("--now must be an RFC 3339 timestamp") from exc
        else:
            now_dt = datetime.now(UTC)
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
        raw_text = records_path.read_text(encoding="utf-8")
        raw_records: list[Mapping[str, object]] = []
        for line_no, line in enumerate(raw_text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            loaded: object = json.loads(stripped)
            if not isinstance(loaded, Mapping):
                raise ContractError(f"{records_path}:{line_no}: expected JSON object")
            item: dict[str, object] = {}
            for key, value in loaded.items():
                if not isinstance(key, str):
                    raise ContractError(f"{records_path}:{line_no}: keys must be strings")
                item[key] = value
            raw_records.append(item)

        if not slot_id.strip() or not policy_id.strip() or not task_key.strip():
            raise ContractError("slot_id, policy_id, and task_key must be non-empty")

        result = convert_factory_records(
            raw_records,
            slot_id=SlotId(slot_id),
            policy_id=PolicyId(policy_id),
            task_key=TaskKey(task_key),
        )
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
            lines = [
                json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in result.records
            ]
            sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))
    except (ContractError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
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
        return _handle_route_select(policy_path, opt_vault)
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
    parser.print_help(sys.stderr)
    return 2
