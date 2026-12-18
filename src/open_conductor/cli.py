from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from open_conductor import __version__
from open_conductor.admission import filter_admitted_records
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
from open_conductor.types import ContractError
from open_conductor.vault import TrajectoryVault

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
    parser.print_help(sys.stderr)
    return 2
