from __future__ import annotations

import contextlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from open_conductor.scrubber import RedactionFinding, check_byom_hygiene, scrub_mapping
from open_conductor.types import (
    AdapterAuthMode,
    AdapterCapability,
    AdapterId,
    AdapterPluginManifest,
    AttemptId,
    CompactionConfig,
    ContractError,
    EvolutionGateConfig,
    HarnessConfig,
    HarnessPart,
    LocalSlotBinding,
    Outcome,
    OverlayConfig,
    PolicyId,
    PolicyParamValue,
    RouterPolicy,
    RunId,
    SlotId,
    SlotSpec,
    StepKind,
    TaskKey,
    TrajectoryRecord,
    TrajectoryStep,
)

SCHEMA_VERSION = "1.0"

_SLOT_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_ENV_REF_RE = re.compile(r"^\$\{[A-Z][A-Z0-9_]{1,63}\}$")
_CLI_ENDPOINT_RE = re.compile(r"^cli://[a-z][a-z0-9_-]{1,63}$")
_ENTRY_POINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")

_TRAJECTORY_KEYS = frozenset(
    {
        "schema_version",
        "attempt_id",
        "parent_attempt_id",
        "run_id",
        "task_key",
        "slot_id",
        "policy_id",
        "policy_params",
        "eval_score",
        "sealed_eval_passed",
        "pr_merged",
        "incident_free_24h",
        "scrubbed",
        "outcome",
        "created_at",
        "steps",
    }
)
_STEP_KEYS = frozenset({"step_index", "kind", "ok", "latency_ms", "token_count"})
_ROUTER_POLICY_KEYS = frozenset(
    {"schema_version", "policy_id", "exploration_c", "slots", "fallback_order"}
)
_SLOT_SPEC_KEYS = frozenset(
    {
        "slot_id",
        "priority",
        "max_consecutive_failures",
        "cooldown_seconds",
        "rate_limit_backoff_seconds",
    }
)
_HARNESS_CONFIG_KEYS = frozenset({"schema_version", "parts", "compaction", "evolution"})
_HARNESS_PART_KEYS = frozenset(part.value for part in HarnessPart)
_COMPACTION_KEYS = frozenset({"prune_after_days", "pitfalls_file", "runbook_file"})
_EVOLUTION_KEYS = frozenset(
    {"golden_min_pass_rate", "holdout_min_pass_rate", "max_regression_delta"}
)
_OVERLAY_KEYS = frozenset({"schema_version", "overlay_id", "slots"})
_OVERLAY_SLOT_REQUIRED_KEYS = frozenset({"endpoint_ref", "model_ref", "api_key_env", "adapter"})
_OVERLAY_SLOT_OPTIONAL_KEYS = frozenset(
    {
        "enabled",
        "harness_name",
        "plugin_ref",
        "factory_image",
        "factory_adapter",
        "factory_keeper",
        "options",
    }
)
_ADAPTER_MANIFEST_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "adapter_id",
        "harness_family",
        "protocol_version",
        "auth_mode",
        "optional_separate",
        "capabilities",
        "entry_point",
    }
)
_ADAPTER_MANIFEST_OPTIONAL_KEYS = frozenset(
    {
        "default_harness_name",
        "default_adapter_cmd",
        "default_keeper_cmd",
        "required_env_vars",
        "description",
    }
)


@dataclass(frozen=True, slots=True)
class TrajectoryScrubResult:
    record: TrajectoryRecord
    findings: tuple[RedactionFinding, ...]
    changed: bool


def validate_public_hygiene(value: object, *, field: str = "payload") -> None:
    """Reject secrets, inline URL credentials, local hostnames, and non-public IP literals."""
    findings = check_byom_hygiene(value, field=field)
    if findings:
        first = findings[0]
        raise ContractError(f"{first.field}: {first.category} detected ({first.count})")


def _require_mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{field}: expected JSON object")
    out: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ContractError(f"{field}: object keys must be strings")
        out[key] = item
    return out


def _require_sequence(value: object, field: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ContractError(f"{field}: expected JSON array")
    return value


def _require_exact_keys(
    data: Mapping[str, object],
    expected: frozenset[str],
    field: str,
) -> None:
    actual = frozenset(data.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ContractError(f"{field}: missing required keys: {', '.join(missing)}")
    if extra:
        raise ContractError(f"{field}: unexpected keys: {', '.join(extra)}")


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field}: expected non-empty string")
    return value


def _require_schema_version(value: object, field: str) -> str:
    version = _require_str(value, field)
    if version != SCHEMA_VERSION:
        raise ContractError(f"{field}: unsupported schema_version {version!r}")
    return version


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ContractError(f"{field}: expected boolean")
    return value


def _require_int(value: object, field: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{field}: expected integer")
    if minimum is not None and value < minimum:
        raise ContractError(f"{field}: expected integer >= {minimum}")
    return value


def _require_float(
    value: object,
    field: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ContractError(f"{field}: expected finite number")
    num = float(value)
    if not math.isfinite(num):
        raise ContractError(f"{field}: number must be finite")
    if minimum is not None and num < minimum:
        raise ContractError(f"{field}: expected number >= {minimum}")
    if maximum is not None and num > maximum:
        raise ContractError(f"{field}: expected number <= {maximum}")
    return num


def _require_slot_id(value: object, field: str) -> SlotId:
    text = _require_str(value, field)
    if _SLOT_ID_RE.fullmatch(text) is None:
        raise ContractError(f"{field}: invalid abstract slot_id {text!r}")
    return SlotId(text)


def _require_relative_path(value: object, field: str) -> str:
    text = _require_str(value, field)
    if text.startswith("/") or "\\" in text or (len(text) >= 2 and text[1] == ":"):
        raise ContractError(f"{field}: expected repository-relative POSIX path")
    parts = PurePosixPath(text).parts
    if not parts or ".." in parts:
        raise ContractError(f"{field}: path traversal is not allowed")
    return text


def _require_rfc3339_datetime(value: object, field: str) -> datetime:
    text = _require_str(value, field)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ContractError(f"{field}: invalid RFC 3339 timestamp") from exc
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        raise ContractError(f"{field}: timestamp must include timezone offset")
    return parsed


def _parse_policy_params(value: object, field: str) -> Mapping[str, PolicyParamValue]:
    raw_map = _require_mapping(value, field)
    parsed: dict[str, PolicyParamValue] = {}
    for key, item in raw_map.items():
        if isinstance(item, bool | str | int):
            parsed[key] = item
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ContractError(f"{field}.{key}: float must be finite")
            parsed[key] = item
        else:
            raise ContractError(f"{field}.{key}: expected string, number, or boolean")
    return MappingProxyType(parsed)


def _parse_step(raw: object, idx: int) -> TrajectoryStep:
    field = f"trajectory.steps[{idx}]"
    data = _require_mapping(raw, field)
    _require_exact_keys(data, _STEP_KEYS, field)
    raw_kind = _require_str(data["kind"], f"{field}.kind")
    try:
        kind = StepKind(raw_kind)
    except ValueError as exc:
        raise ContractError(f"{field}.kind: unsupported step kind {raw_kind!r}") from exc
    return TrajectoryStep(
        step_index=_require_int(data["step_index"], f"{field}.step_index", minimum=0),
        kind=kind,
        ok=_require_bool(data["ok"], f"{field}.ok"),
        latency_ms=_require_int(data["latency_ms"], f"{field}.latency_ms", minimum=0),
        token_count=_require_int(data["token_count"], f"{field}.token_count", minimum=0),
    )


def parse_trajectory_record(raw: Mapping[str, object]) -> TrajectoryRecord:
    """Validate and parse a raw JSON mapping into an immutable TrajectoryRecord."""
    data = _require_mapping(raw, "trajectory")
    _require_exact_keys(data, _TRAJECTORY_KEYS, "trajectory")
    validate_public_hygiene(data, field="trajectory")

    attempt_id = AttemptId(_require_str(data["attempt_id"], "trajectory.attempt_id"))
    raw_parent = data["parent_attempt_id"]
    parent_attempt_id: AttemptId | None = None
    if raw_parent is not None:
        parent_attempt_id = AttemptId(_require_str(raw_parent, "trajectory.parent_attempt_id"))
        if parent_attempt_id == attempt_id:
            raise ContractError("trajectory.parent_attempt_id: cannot equal attempt_id")

    raw_score = data["eval_score"]
    eval_score: float | None = None
    if raw_score is not None:
        eval_score = _require_float(raw_score, "trajectory.eval_score", minimum=0.0, maximum=1.0)

    raw_outcome = _require_str(data["outcome"], "trajectory.outcome")
    try:
        outcome = Outcome(raw_outcome)
    except ValueError as exc:
        raise ContractError(f"trajectory.outcome: unsupported outcome {raw_outcome!r}") from exc

    raw_steps = _require_sequence(data["steps"], "trajectory.steps")
    steps: list[TrajectoryStep] = []
    prev_index = -1
    for idx, raw_step in enumerate(raw_steps):
        step = _parse_step(raw_step, idx)
        if step.step_index <= prev_index:
            raise ContractError(f"trajectory.steps[{idx}].step_index: must be strictly increasing")
        prev_index = step.step_index
        steps.append(step)

    return TrajectoryRecord(
        schema_version=_require_schema_version(
            data["schema_version"], "trajectory.schema_version"
        ),
        attempt_id=attempt_id,
        parent_attempt_id=parent_attempt_id,
        run_id=RunId(_require_str(data["run_id"], "trajectory.run_id")),
        task_key=TaskKey(_require_str(data["task_key"], "trajectory.task_key")),
        slot_id=_require_slot_id(data["slot_id"], "trajectory.slot_id"),
        policy_id=PolicyId(_require_str(data["policy_id"], "trajectory.policy_id")),
        policy_params=_parse_policy_params(data["policy_params"], "trajectory.policy_params"),
        eval_score=eval_score,
        sealed_eval_passed=_require_bool(
            data["sealed_eval_passed"], "trajectory.sealed_eval_passed"
        ),
        pr_merged=_require_bool(data["pr_merged"], "trajectory.pr_merged"),
        incident_free_24h=_require_bool(data["incident_free_24h"], "trajectory.incident_free_24h"),
        scrubbed=_require_bool(data["scrubbed"], "trajectory.scrubbed"),
        outcome=outcome,
        created_at=_require_rfc3339_datetime(data["created_at"], "trajectory.created_at"),
        steps=tuple(steps),
    )


def parse_router_policy(raw: Mapping[str, object]) -> RouterPolicy:
    """Validate and parse a raw JSON mapping into an immutable RouterPolicy."""
    data = _require_mapping(raw, "router_policy")
    _require_exact_keys(data, _ROUTER_POLICY_KEYS, "router_policy")
    validate_public_hygiene(data, field="router_policy")

    raw_slots = _require_sequence(data["slots"], "router_policy.slots")
    if not raw_slots:
        raise ContractError("router_policy.slots: must define at least one slot")

    slots: list[SlotSpec] = []
    seen_slots: set[SlotId] = set()
    for idx, raw_slot in enumerate(raw_slots):
        field = f"router_policy.slots[{idx}]"
        slot_map = _require_mapping(raw_slot, field)
        _require_exact_keys(slot_map, _SLOT_SPEC_KEYS, field)
        slot_id = _require_slot_id(slot_map["slot_id"], f"{field}.slot_id")
        if slot_id in seen_slots:
            raise ContractError(f"{field}.slot_id: duplicate slot_id {slot_id!r}")
        seen_slots.add(slot_id)
        slots.append(
            SlotSpec(
                slot_id=slot_id,
                priority=_require_int(slot_map["priority"], f"{field}.priority", minimum=0),
                max_consecutive_failures=_require_int(
                    slot_map["max_consecutive_failures"],
                    f"{field}.max_consecutive_failures",
                    minimum=1,
                ),
                cooldown_seconds=_require_int(
                    slot_map["cooldown_seconds"], f"{field}.cooldown_seconds", minimum=0
                ),
                rate_limit_backoff_seconds=_require_int(
                    slot_map["rate_limit_backoff_seconds"],
                    f"{field}.rate_limit_backoff_seconds",
                    minimum=0,
                ),
            )
        )

    raw_fallback = _require_sequence(data["fallback_order"], "router_policy.fallback_order")
    if not raw_fallback:
        raise ContractError("router_policy.fallback_order: must define at least one slot")

    fallback_order: list[SlotId] = []
    seen_fallback: set[SlotId] = set()
    for idx, item in enumerate(raw_fallback):
        slot_id = _require_slot_id(item, f"router_policy.fallback_order[{idx}]")
        if slot_id not in seen_slots:
            raise ContractError(
                f"router_policy.fallback_order[{idx}]: unknown slot_id {slot_id!r}"
            )
        if slot_id in seen_fallback:
            raise ContractError(
                f"router_policy.fallback_order[{idx}]: duplicate slot_id {slot_id!r}"
            )
        seen_fallback.add(slot_id)
        fallback_order.append(slot_id)

    return RouterPolicy(
        schema_version=_require_schema_version(
            data["schema_version"], "router_policy.schema_version"
        ),
        policy_id=PolicyId(_require_str(data["policy_id"], "router_policy.policy_id")),
        exploration_c=_require_float(
            data["exploration_c"], "router_policy.exploration_c", minimum=0.0
        ),
        slots=tuple(slots),
        fallback_order=tuple(fallback_order),
    )


def parse_harness_config(raw: Mapping[str, object]) -> HarnessConfig:
    """Validate and parse a raw JSON mapping into an immutable HarnessConfig."""
    data = _require_mapping(raw, "harness_config")
    _require_exact_keys(data, _HARNESS_CONFIG_KEYS, "harness_config")
    validate_public_hygiene(data, field="harness_config")

    raw_parts = _require_mapping(data["parts"], "harness_config.parts")
    _require_exact_keys(raw_parts, _HARNESS_PART_KEYS, "harness_config.parts")
    parts: dict[HarnessPart, str] = {}
    for part in HarnessPart:
        parts[part] = _require_relative_path(
            raw_parts[part.value], f"harness_config.parts.{part.value}"
        )

    raw_compaction = _require_mapping(data["compaction"], "harness_config.compaction")
    _require_exact_keys(raw_compaction, _COMPACTION_KEYS, "harness_config.compaction")
    compaction = CompactionConfig(
        prune_after_days=_require_int(
            raw_compaction["prune_after_days"],
            "harness_config.compaction.prune_after_days",
            minimum=1,
        ),
        pitfalls_file=_require_relative_path(
            raw_compaction["pitfalls_file"],
            "harness_config.compaction.pitfalls_file",
        ),
        runbook_file=_require_relative_path(
            raw_compaction["runbook_file"],
            "harness_config.compaction.runbook_file",
        ),
    )

    raw_evolution = _require_mapping(data["evolution"], "harness_config.evolution")
    _require_exact_keys(raw_evolution, _EVOLUTION_KEYS, "harness_config.evolution")
    evolution = EvolutionGateConfig(
        golden_min_pass_rate=_require_float(
            raw_evolution["golden_min_pass_rate"],
            "harness_config.evolution.golden_min_pass_rate",
            minimum=0.0,
            maximum=1.0,
        ),
        holdout_min_pass_rate=_require_float(
            raw_evolution["holdout_min_pass_rate"],
            "harness_config.evolution.holdout_min_pass_rate",
            minimum=0.0,
            maximum=1.0,
        ),
        max_regression_delta=_require_float(
            raw_evolution["max_regression_delta"],
            "harness_config.evolution.max_regression_delta",
            minimum=0.0,
            maximum=1.0,
        ),
    )

    return HarnessConfig(
        schema_version=_require_schema_version(
            data["schema_version"], "harness_config.schema_version"
        ),
        parts=MappingProxyType(parts),
        compaction=compaction,
        evolution=evolution,
    )


def _require_allowed_keys(
    data: Mapping[str, object],
    required: frozenset[str],
    optional: frozenset[str],
    field: str,
) -> None:
    actual = frozenset(data.keys())
    missing = sorted(required - actual)
    extra = sorted(actual - (required | optional))
    if missing:
        raise ContractError(f"{field}: missing required keys: {', '.join(missing)}")
    if extra:
        raise ContractError(f"{field}: unexpected keys: {', '.join(extra)}")


def _parse_adapter_command(value: object, field: str) -> tuple[str, ...]:
    raw_cmd = _require_sequence(value, field)
    if not raw_cmd:
        raise ContractError(f"{field}: must contain at least one element")
    parsed: list[str] = []
    for idx, item in enumerate(raw_cmd):
        if not isinstance(item, str) or "\x00" in item:
            raise ContractError(f"{field}[{idx}]: expected string without NUL")
        if idx == 0 and not item.strip():
            raise ContractError(f"{field}[0]: executable must be non-empty")
        parsed.append(item)
    return tuple(parsed)


def parse_overlay_config(raw: Mapping[str, object]) -> OverlayConfig:
    """Validate and parse a local overlay JSON mapping with BYOM/BYOS hygiene rules."""
    data = _require_mapping(raw, "overlay")
    _require_exact_keys(data, _OVERLAY_KEYS, "overlay")
    validate_public_hygiene(data, field="overlay")

    raw_slots = _require_mapping(data["slots"], "overlay.slots")
    if not raw_slots:
        raise ContractError("overlay.slots: must define at least one slot binding")

    slots: dict[SlotId, LocalSlotBinding] = {}
    for raw_slot_id, raw_binding in raw_slots.items():
        slot_id = _require_slot_id(raw_slot_id, f"overlay.slots.{raw_slot_id}")
        field = f"overlay.slots.{slot_id}"
        binding = _require_mapping(raw_binding, field)
        _require_allowed_keys(
            binding, _OVERLAY_SLOT_REQUIRED_KEYS, _OVERLAY_SLOT_OPTIONAL_KEYS, field
        )

        endpoint_ref = _require_str(binding["endpoint_ref"], f"{field}.endpoint_ref")
        if (
            _ENV_REF_RE.fullmatch(endpoint_ref) is None
            and not endpoint_ref.startswith("https://")
            and _CLI_ENDPOINT_RE.fullmatch(endpoint_ref) is None
        ):
            raise ContractError(
                f"{field}.endpoint_ref: must be an ${{ENV_VAR}} ref, https:// URL, or cli:// ref"
            )

        model_ref = _require_str(binding["model_ref"], f"{field}.model_ref")
        raw_api_key_env = binding["api_key_env"]
        api_key_env: str | None = None
        if raw_api_key_env is not None:
            api_key_env = _require_str(raw_api_key_env, f"{field}.api_key_env")
            if _ENV_NAME_RE.fullmatch(api_key_env) is None:
                raise ContractError(f"{field}.api_key_env: must be an environment variable name")

        adapter = _require_str(binding["adapter"], f"{field}.adapter")
        if _SLOT_ID_RE.fullmatch(adapter) is None:
            raise ContractError(f"{field}.adapter: invalid adapter identifier {adapter!r}")

        enabled = (
            _require_bool(binding["enabled"], f"{field}.enabled")
            if "enabled" in binding
            else True
        )

        harness_name: str | None = None
        if "harness_name" in binding and binding["harness_name"] is not None:
            raw_harness = _require_str(binding["harness_name"], f"{field}.harness_name")
            if _SLOT_ID_RE.fullmatch(raw_harness) is None:
                raise ContractError(
                    f"{field}.harness_name: invalid harness name {raw_harness!r}"
                )
            harness_name = raw_harness

        plugin_ref: str | None = None
        if "plugin_ref" in binding and binding["plugin_ref"] is not None:
            raw_plugin_ref = _require_str(binding["plugin_ref"], f"{field}.plugin_ref")
            if _ENTRY_POINT_RE.fullmatch(raw_plugin_ref) is None:
                raise ContractError(
                    f"{field}.plugin_ref: expected 'module.path:attribute' entry point"
                )
            plugin_ref = raw_plugin_ref

        factory_image: str | None = None
        if "factory_image" in binding and binding["factory_image"] is not None:
            raw_image = _require_str(binding["factory_image"], f"{field}.factory_image")
            if "\x00" in raw_image or any(ch.isspace() for ch in raw_image):
                raise ContractError(
                    f"{field}.factory_image: image reference cannot contain spaces or NUL"
                )
            factory_image = raw_image

        factory_adapter: tuple[str, ...] = ()
        if "factory_adapter" in binding and binding["factory_adapter"] is not None:
            raw_cmd = _require_sequence(binding["factory_adapter"], f"{field}.factory_adapter")
            if raw_cmd:
                factory_adapter = _parse_adapter_command(raw_cmd, f"{field}.factory_adapter")

        factory_keeper: tuple[str, ...] = ()
        if "factory_keeper" in binding and binding["factory_keeper"] is not None:
            factory_keeper = _parse_adapter_command(
                binding["factory_keeper"], f"{field}.factory_keeper"
            )

        options: Mapping[str, PolicyParamValue] = MappingProxyType({})
        if "options" in binding and binding["options"] is not None:
            options = _parse_policy_params(binding["options"], f"{field}.options")

        slots[slot_id] = LocalSlotBinding(
            endpoint_ref=endpoint_ref,
            model_ref=model_ref,
            api_key_env=api_key_env,
            adapter=adapter,
            enabled=enabled,
            harness_name=harness_name,
            plugin_ref=plugin_ref,
            factory_image=factory_image,
            factory_adapter=factory_adapter,
            factory_keeper=factory_keeper,
            options=options,
        )

    return OverlayConfig(
        schema_version=_require_schema_version(data["schema_version"], "overlay.schema_version"),
        overlay_id=_require_str(data["overlay_id"], "overlay.overlay_id"),
        slots=MappingProxyType(slots),
    )


def parse_adapter_plugin_manifest(raw: Mapping[str, object]) -> AdapterPluginManifest:
    """Validate and parse an adapter plugin manifest into an immutable AdapterPluginManifest."""
    data = _require_mapping(raw, "adapter_plugin")
    _require_allowed_keys(
        data, _ADAPTER_MANIFEST_REQUIRED_KEYS, _ADAPTER_MANIFEST_OPTIONAL_KEYS, "adapter_plugin"
    )
    validate_public_hygiene(data, field="adapter_plugin")

    raw_adapter_id = _require_str(data["adapter_id"], "adapter_plugin.adapter_id")
    if _SLOT_ID_RE.fullmatch(raw_adapter_id) is None:
        raise ContractError(f"adapter_plugin.adapter_id: invalid identifier {raw_adapter_id!r}")

    harness_family = _require_str(data["harness_family"], "adapter_plugin.harness_family")
    if _SLOT_ID_RE.fullmatch(harness_family) is None:
        raise ContractError(
            f"adapter_plugin.harness_family: invalid identifier {harness_family!r}"
        )

    protocol_version = _require_int(
        data["protocol_version"], "adapter_plugin.protocol_version", minimum=1
    )

    raw_auth_mode = _require_str(data["auth_mode"], "adapter_plugin.auth_mode")
    try:
        auth_mode = AdapterAuthMode(raw_auth_mode)
    except ValueError as exc:
        raise ContractError(
            f"adapter_plugin.auth_mode: unsupported auth mode {raw_auth_mode!r}"
        ) from exc

    optional_separate = _require_bool(
        data["optional_separate"], "adapter_plugin.optional_separate"
    )

    raw_caps = _require_sequence(data["capabilities"], "adapter_plugin.capabilities")
    capabilities: list[AdapterCapability] = []
    seen_caps: set[AdapterCapability] = set()
    for idx, raw_cap in enumerate(raw_caps):
        cap_str = _require_str(raw_cap, f"adapter_plugin.capabilities[{idx}]")
        try:
            cap = AdapterCapability(cap_str)
        except ValueError as exc:
            raise ContractError(
                f"adapter_plugin.capabilities[{idx}]: unsupported capability {cap_str!r}"
            ) from exc
        if cap in seen_caps:
            raise ContractError(
                f"adapter_plugin.capabilities[{idx}]: duplicate capability {cap_str!r}"
            )
        seen_caps.add(cap)
        capabilities.append(cap)

    entry_point = _require_str(data["entry_point"], "adapter_plugin.entry_point")
    if _ENTRY_POINT_RE.fullmatch(entry_point) is None:
        raise ContractError(
            "adapter_plugin.entry_point: expected 'module.path:attribute' entry point"
        )

    default_harness_name: str | None = None
    if "default_harness_name" in data:
        raw_harness = _require_str(
            data["default_harness_name"], "adapter_plugin.default_harness_name"
        )
        if _SLOT_ID_RE.fullmatch(raw_harness) is None:
            raise ContractError(
                f"adapter_plugin.default_harness_name: invalid identifier {raw_harness!r}"
            )
        default_harness_name = raw_harness

    default_adapter_cmd: tuple[str, ...] = ()
    if "default_adapter_cmd" in data:
        default_adapter_cmd = _parse_adapter_command(
            data["default_adapter_cmd"], "adapter_plugin.default_adapter_cmd"
        )

    default_keeper_cmd: tuple[str, ...] = ()
    if "default_keeper_cmd" in data:
        default_keeper_cmd = _parse_adapter_command(
            data["default_keeper_cmd"], "adapter_plugin.default_keeper_cmd"
        )

    required_env_vars: list[str] = []
    if "required_env_vars" in data:
        raw_envs = _require_sequence(
            data["required_env_vars"], "adapter_plugin.required_env_vars"
        )
        seen_envs: set[str] = set()
        for idx, raw_env in enumerate(raw_envs):
            env_name = _require_str(raw_env, f"adapter_plugin.required_env_vars[{idx}]")
            if _ENV_NAME_RE.fullmatch(env_name) is None:
                raise ContractError(
                    f"adapter_plugin.required_env_vars[{idx}]: invalid env var name {env_name!r}"
                )
            if env_name in seen_envs:
                raise ContractError(
                    f"adapter_plugin.required_env_vars[{idx}]: duplicate env var {env_name!r}"
                )
            seen_envs.add(env_name)
            required_env_vars.append(env_name)

    description: str | None = None
    if "description" in data:
        description = _require_str(data["description"], "adapter_plugin.description")

    return AdapterPluginManifest(
        schema_version=_require_schema_version(
            data["schema_version"], "adapter_plugin.schema_version"
        ),
        adapter_id=AdapterId(raw_adapter_id),
        harness_family=harness_family,
        protocol_version=protocol_version,
        auth_mode=auth_mode,
        optional_separate=optional_separate,
        capabilities=tuple(capabilities),
        entry_point=entry_point,
        default_harness_name=default_harness_name,
        default_adapter_cmd=default_adapter_cmd,
        default_keeper_cmd=default_keeper_cmd,
        required_env_vars=tuple(required_env_vars),
        description=description,
    )


def parse_json_file(path: Path) -> dict[str, object]:
    """Read a UTF-8 JSON file and require a top-level JSON object."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"{path}: unable to read file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ContractError(f"{path}: invalid UTF-8 encoding") from exc

    try:
        loaded: object = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path}: invalid JSON: {exc.msg}") from exc

    return dict(_require_mapping(loaded, str(path)))


def load_contract_schema(name: str, *, contracts_dir: Path | None = None) -> dict[str, object]:
    """Load a Draft 2020-12 JSON Schema file from the contracts directory."""
    if _SLOT_ID_RE.fullmatch(name) is None:
        raise ContractError(f"schema name {name!r} is invalid")
    base_dir = (
        contracts_dir
        if contracts_dir is not None
        else Path(__file__).resolve().parents[2] / "contracts"
    )
    schema_path = base_dir / f"{name}.schema.json"
    return parse_json_file(schema_path)


def router_policy_to_dict(policy: RouterPolicy) -> dict[str, object]:
    """Serialize an immutable RouterPolicy to a JSON-compatible dictionary."""
    return {
        "schema_version": policy.schema_version,
        "policy_id": str(policy.policy_id),
        "exploration_c": policy.exploration_c,
        "slots": [
            {
                "slot_id": str(slot.slot_id),
                "priority": slot.priority,
                "max_consecutive_failures": slot.max_consecutive_failures,
                "cooldown_seconds": slot.cooldown_seconds,
                "rate_limit_backoff_seconds": slot.rate_limit_backoff_seconds,
            }
            for slot in policy.slots
        ],
        "fallback_order": [str(slot_id) for slot_id in policy.fallback_order],
    }


def trajectory_to_dict(record: TrajectoryRecord) -> dict[str, object]:
    """Serialize an immutable TrajectoryRecord to a JSON-compatible dictionary."""
    created = record.created_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return {
        "schema_version": record.schema_version,
        "attempt_id": str(record.attempt_id),
        "parent_attempt_id": (
            str(record.parent_attempt_id) if record.parent_attempt_id is not None else None
        ),
        "run_id": str(record.run_id),
        "task_key": str(record.task_key),
        "slot_id": str(record.slot_id),
        "policy_id": str(record.policy_id),
        "policy_params": dict(record.policy_params),
        "eval_score": record.eval_score,
        "sealed_eval_passed": record.sealed_eval_passed,
        "pr_merged": record.pr_merged,
        "incident_free_24h": record.incident_free_24h,
        "scrubbed": record.scrubbed,
        "outcome": record.outcome.value,
        "created_at": created,
        "steps": [
            {
                "step_index": step.step_index,
                "kind": step.kind.value,
                "ok": step.ok,
                "latency_ms": step.latency_ms,
                "token_count": step.token_count,
            }
            for step in record.steps
        ],
    }


def scrub_trajectory_payload(raw: Mapping[str, object]) -> TrajectoryScrubResult:
    """Scrub secrets and PII from a raw trajectory payload, then parse and validate it."""
    data = _require_mapping(raw, "trajectory")
    result = scrub_mapping(data, field="trajectory")
    scrubbed_map = _require_mapping(result.value, "trajectory")
    mutable = dict(scrubbed_map)
    changed = result.changed
    if "scrubbed" in mutable:
        raw_scrubbed = _require_bool(mutable["scrubbed"], "trajectory.scrubbed")
        if not raw_scrubbed:
            mutable["scrubbed"] = True
            changed = True
    record = parse_trajectory_record(mutable)
    return TrajectoryScrubResult(record=record, findings=result.findings, changed=changed)


def write_text_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text atomically via a temporary file in the target directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
