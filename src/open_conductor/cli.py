from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from open_conductor import __version__
from open_conductor.contracts import (
    parse_harness_config,
    parse_json_file,
    parse_overlay_config,
    parse_router_policy,
    parse_trajectory_record,
)
from open_conductor.types import ContractError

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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command != "validate-contract":
        parser.print_help(sys.stderr)
        return 2

    kind: str = args.kind
    path: Path = args.path
    validator = _VALIDATORS[kind]
    try:
        payload = parse_json_file(path)
        validator(payload)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{kind}: valid ({path})")
    return 0
