from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from open_conductor.contracts import scrub_trajectory_payload, validate_public_hygiene
from open_conductor.types import (
    ContractError,
    Outcome,
    PolicyId,
    PolicyParamValue,
    SlotId,
    TaskKey,
    TrajectoryRecord,
)

FACTORY_DEFAULT_COOLING_SECONDS = 300
FACTORY_MAX_SAFE_INT = 9007199254740991

_FACTORY_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_TURN_ATTEMPT_RE = re.compile(r"\A(.+)\.a([1-9][0-9]*)\Z")
_VALID_STEP_KINDS = frozenset({"plan", "tool", "edit", "verify", "review"})


class FactoryRecordSource(StrEnum):
    SERVER = "server"
    ADAPTER = "adapter"
    DERIVED = "derived"


class FactoryAdapterOutcome(StrEnum):
    COMPLETED = "completed"
    ABORTED = "aborted"
    FAILED = "failed"
    LIMITED = "limited"
    AUTH_REQUIRED = "auth_required"


class FactoryFallbackTrigger(StrEnum):
    LIMITED = "limited"
    AUTH_REQUIRED = "auth_required"
    POD_STARTING = "pod_starting"
    LOGIN_NOT_READY = "login_not_ready"
    CAPACITY = "capacity"
    CRASHED = "crashed"
    ABORT_GRACE = "abort_grace"
    TURN_MISMATCH = "turn_mismatch"
    REPLACED = "replaced"
    BAD_MESSAGE = "bad_message"
    NOT_DELIVERED = "not_delivered"
    IDLE = "idle"
    EVICTED = "evicted"
    AGENT_DONE = "agent_done"
    START_FAILED = "start_failed"
    POD_GONE = "pod_gone"
    POD_EXITED = "pod_exited"


@dataclass(frozen=True, slots=True)
class FactoryReplayKey:
    agent_id: str
    pod_run: str
    seq: int


@dataclass(frozen=True, slots=True)
class FactoryUsage:
    input_tokens: int
    output_tokens: int
    cache_read: int = 0
    cache_write: int = 0
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class FactoryBlobRef:
    blob: str
    media_type: str
    bytes_size: int


@dataclass(frozen=True, slots=True)
class FactoryAgentPatch:
    model: str
    instructions: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"model": self.model}
        if self.instructions is not None:
            out["instructions"] = self.instructions
        return out


@dataclass(frozen=True, slots=True)
class FactoryConversionResult:
    records: tuple[TrajectoryRecord, ...]
    skipped_deltas: int
    deduplicated_events: int
    fallback_triggers: tuple[FactoryFallbackTrigger, ...]
    unmapped_agent_records: int = 0


def validate_factory_id(value: str, *, field: str = "id") -> str:
    """Validate factory identifier syntax (^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$)."""
    if not isinstance(value, str) or _FACTORY_ID_RE.fullmatch(value) is None:
        raise ContractError(f"{field}: invalid factory identifier {value!r}")
    return value


def _require_str_mapping(raw: object, field: str) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise ContractError(f"{field}: expected object")
    parsed: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ContractError(f"{field}: keys must be strings")
        parsed[key] = value
    return parsed


def _parse_tunable_policy_params(
    raw: object,
    field: str,
) -> dict[str, PolicyParamValue]:
    mapping = _require_str_mapping(raw, field)
    parsed: dict[str, PolicyParamValue] = {}
    for key, value in mapping.items():
        if not key.strip():
            raise ContractError(f"{field}: keys must be non-empty strings")
        if isinstance(value, bool | str | int):
            parsed[key] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ContractError(f"{field}.{key}: float must be finite")
            parsed[key] = value
        else:
            raise ContractError(f"{field}.{key}: expected string, number, or boolean")
    return parsed


def _require_safe_int(value: object, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{field}: expected integer")
    if value < minimum or value > FACTORY_MAX_SAFE_INT:
        raise ContractError(
            f"{field}: integer out of safe range [{minimum}, {FACTORY_MAX_SAFE_INT}]"
        )
    return value


def parse_factory_blob_ref(raw: Mapping[str, object]) -> FactoryBlobRef:
    """Validate and parse a stored factory BlobRef object."""
    expected = frozenset({"blob", "media_type", "bytes"})
    actual = frozenset(raw.keys())
    if actual != expected:
        raise ContractError("blob_ref: exact keys blob, media_type, bytes are required")
    blob = raw["blob"]
    if not isinstance(blob, str) or _SHA256_RE.fullmatch(blob) is None:
        raise ContractError("blob_ref.blob: expected 64-char lowercase hex sha256")
    media_type = raw["media_type"]
    if not isinstance(media_type, str) or not media_type.strip():
        raise ContractError("blob_ref.media_type: expected non-empty string")
    size = _require_safe_int(raw["bytes"], "blob_ref.bytes", minimum=0)
    return FactoryBlobRef(blob=blob, media_type=media_type, bytes_size=size)


def _parse_factory_usage(raw: object, field: str) -> FactoryUsage:
    usage = _require_str_mapping(raw, field)
    for required in ("input", "output"):
        if required not in usage:
            raise ContractError(f"{field}: missing required key {required!r}")
    allowed = frozenset({"input", "output", "cache_read", "cache_write", "cost_usd"})
    extra = sorted(frozenset(usage.keys()) - allowed)
    if extra:
        raise ContractError(f"{field}: unexpected usage keys: {', '.join(extra)}")
    cost_usd: float | None = None
    if "cost_usd" in usage:
        raw_cost = usage["cost_usd"]
        if isinstance(raw_cost, bool) or not isinstance(raw_cost, int | float):
            raise ContractError(f"{field}.cost_usd: expected non-negative number")
        if not math.isfinite(float(raw_cost)) or float(raw_cost) < 0.0:
            raise ContractError(f"{field}.cost_usd: must be finite and >= 0")
        cost_usd = float(raw_cost)
    return FactoryUsage(
        input_tokens=_require_safe_int(usage["input"], f"{field}.input"),
        output_tokens=_require_safe_int(usage["output"], f"{field}.output"),
        cache_read=_require_safe_int(usage.get("cache_read", 0), f"{field}.cache_read"),
        cache_write=_require_safe_int(usage.get("cache_write", 0), f"{field}.cache_write"),
        cost_usd=cost_usd,
    )


def map_factory_outcome(
    outcome: FactoryAdapterOutcome,
    *,
    retry_after_s: int = 0,
) -> tuple[Outcome, int | None, FactoryFallbackTrigger | None]:
    """Map factory adapter turn_end outcome to Open-Conductor Outcome and backoff."""
    safe_retry_after = _require_safe_int(retry_after_s, "retry_after_s", minimum=0)
    if outcome is FactoryAdapterOutcome.COMPLETED:
        return (Outcome.SUCCESS, None, None)
    if outcome is FactoryAdapterOutcome.ABORTED:
        return (Outcome.CANCELLED, None, None)
    if outcome is FactoryAdapterOutcome.FAILED:
        return (Outcome.FAILURE, None, None)
    if outcome is FactoryAdapterOutcome.LIMITED:
        cooling = (
            safe_retry_after if safe_retry_after > 0 else FACTORY_DEFAULT_COOLING_SECONDS
        )
        return (Outcome.RATE_LIMITED, cooling, FactoryFallbackTrigger.LIMITED)
    return (Outcome.FAILURE, None, FactoryFallbackTrigger.AUTH_REQUIRED)


def convert_factory_records(
    raw_records: Sequence[Mapping[str, object]],
    *,
    slot_id: SlotId,
    policy_id: PolicyId,
    task_key: TaskKey,
    agent_slot_map: Mapping[str, SlotId] | None = None,
    existing_records: Sequence[TrajectoryRecord] = (),
    drop_unmapped_agents: bool = False,
    policy_params: Mapping[str, PolicyParamValue] | None = None,
) -> FactoryConversionResult:
    """Convert factory event records into scrubbed Open-Conductor TrajectoryRecords."""
    base_policy_params: dict[str, PolicyParamValue] = (
        _parse_tunable_policy_params(policy_params, "policy_params")
        if policy_params is not None
        else {}
    )
    seen_keys: set[FactoryReplayKey] = set()
    skipped_deltas = 0
    deduplicated_events = 0
    unmapped_agent_records = 0
    fallback_triggers: list[FactoryFallbackTrigger] = []
    pending_steps: dict[str, list[dict[str, object]]] = {}
    attempt_counts: dict[str, int] = {}
    existing_by_record_id: dict[tuple[str, str], TrajectoryRecord] = {}
    existing_legacy: dict[tuple[str, str, Outcome, SlotId], TrajectoryRecord] = {}
    for existing in existing_records:
        match = _TURN_ATTEMPT_RE.fullmatch(str(existing.attempt_id))
        if match is None:
            continue
        turn_key = match.group(1)
        attempt_num = int(match.group(2))
        attempt_counts[turn_key] = max(attempt_counts.get(turn_key, 0), attempt_num)
        raw_existing_id = existing.policy_params.get("factory_record_id")
        if isinstance(raw_existing_id, str) and raw_existing_id:
            existing_by_record_id[(turn_key, raw_existing_id)] = existing
        else:
            created_iso = existing.created_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
            existing_legacy[(turn_key, created_iso, existing.outcome, existing.slot_id)] = existing
    records: list[TrajectoryRecord] = []

    for idx, rec in enumerate(raw_records):
        field = f"records[{idx}]"
        raw_id = rec.get("id")
        if isinstance(raw_id, bool):
            raise ContractError(f"{field}.id: expected string or non-negative integer")
        if isinstance(raw_id, int):
            rec_id = str(_require_safe_int(raw_id, f"{field}.id", minimum=0))
        elif isinstance(raw_id, str):
            rec_id = validate_factory_id(raw_id, field=f"{field}.id")
        else:
            raise ContractError(f"{field}.id: expected string or non-negative integer")

        raw_source = rec.get("source")
        if not isinstance(raw_source, str):
            raise ContractError(f"{field}.source: expected string")
        try:
            source = FactoryRecordSource(raw_source)
        except ValueError as exc:
            raise ContractError(f"{field}.source: invalid source {raw_source!r}") from exc

        rec_type = rec.get("type")
        if not isinstance(rec_type, str) or not rec_type.strip():
            raise ContractError(f"{field}.type: expected non-empty string")

        at_value = rec.get("at")
        if not isinstance(at_value, str) or not at_value.strip():
            raise ContractError(f"{field}.at: expected RFC 3339 string")

        payload = _require_str_mapping(rec.get("payload"), f"{field}.payload")

        if rec_type == "delta":
            skipped_deltas += 1
            continue

        raw_agent = rec.get("agent")
        raw_pod_run = rec.get("pod_run")
        raw_seq = rec.get("seq")
        rec_agent: str | None = None
        if raw_agent not in (None, ""):
            if not isinstance(raw_agent, str):
                raise ContractError(f"{field}.agent: expected string")
            rec_agent = validate_factory_id(raw_agent, field=f"{field}.agent")

        if (
            source is FactoryRecordSource.ADAPTER
            and raw_agent not in (None, "")
            and raw_pod_run not in (None, "")
            and raw_seq is not None
        ):
            if not isinstance(raw_pod_run, str):
                raise ContractError(f"{field}: agent and pod_run must be strings")
            replay_key = FactoryReplayKey(
                agent_id=rec_agent if rec_agent is not None else "",
                pod_run=validate_factory_id(raw_pod_run, field=f"{field}.pod_run"),
                seq=_require_safe_int(raw_seq, f"{field}.seq", minimum=0),
            )
            if replay_key in seen_keys:
                deduplicated_events += 1
                continue
            seen_keys.add(replay_key)

        raw_turn = rec.get("turn")
        turn_id = (
            validate_factory_id(raw_turn, field=f"{field}.turn")
            if isinstance(raw_turn, str) and raw_turn
            else rec_id
        )

        if "blob_file" in payload:
            raise ContractError(f"{field}.payload: unstored blob_file must be stored as BlobRef")

        if "blob" in payload:
            parse_factory_blob_ref(payload)

        attachments = payload.get("attachments")
        if isinstance(attachments, Sequence) and not isinstance(
            attachments, str | bytes | bytearray
        ):
            for att_idx, att_item in enumerate(attachments):
                att_field = f"{field}.payload.attachments[{att_idx}]"
                att_map = _require_str_mapping(att_item, att_field)
                if "blob_file" in att_map:
                    raise ContractError(
                        f"{att_field}: unstored blob_file must be stored as BlobRef"
                    )
                if "blob" in att_map:
                    parse_factory_blob_ref(att_map)

        if "cost_usd" in payload:
            raw_cost = payload["cost_usd"]
            if isinstance(raw_cost, bool) or not isinstance(raw_cost, int | float):
                raise ContractError(f"{field}.payload.cost_usd: expected non-negative number")
            if not math.isfinite(float(raw_cost)) or float(raw_cost) < 0.0:
                raise ContractError(f"{field}.payload.cost_usd: must be finite and >= 0")

        if rec_type == "turn_state":
            raw_state = payload.get("state")
            q_reason: object = None
            if isinstance(raw_state, Mapping) and raw_state.get("type") == "queued":
                q_reason = raw_state.get("reason")
            elif raw_state == "queued":
                q_reason = payload.get("reason")
            if isinstance(q_reason, str) and q_reason:
                try:
                    fallback_triggers.append(FactoryFallbackTrigger(q_reason))
                except ValueError as exc:
                    raise ContractError(
                        f"{field}.payload.reason: unknown trigger {q_reason!r}"
                    ) from exc

        if rec_type == "pod_stopped":
            stop_reason = payload.get("reason")
            if not isinstance(stop_reason, str) or not stop_reason:
                raise ContractError(f"{field}.payload.reason: expected non-empty reason")
            try:
                fallback_triggers.append(FactoryFallbackTrigger(stop_reason))
            except ValueError as exc:
                raise ContractError(
                    f"{field}.payload.reason: unknown pod_stopped reason {stop_reason!r}"
                ) from exc

        if rec_type == "step_end":
            token_count = 0
            if "usage" in payload:
                usage = _parse_factory_usage(payload["usage"], f"{field}.payload.usage")
                token_count = usage.input_tokens + usage.output_tokens
            raw_kind = payload.get("kind")
            step_kind = (
                raw_kind if isinstance(raw_kind, str) and raw_kind in _VALID_STEP_KINDS else "tool"
            )
            step_ok = payload.get("ok")
            is_ok = step_ok if isinstance(step_ok, bool) else True
            raw_latency = payload.get("latency_ms", 0)
            latency = _require_safe_int(raw_latency, f"{field}.payload.latency_ms", minimum=0)
            steps_for_turn = pending_steps.setdefault(turn_id, [])
            steps_for_turn.append(
                {
                    "step_index": len(steps_for_turn),
                    "kind": step_kind,
                    "ok": is_ok,
                    "latency_ms": latency,
                    "token_count": token_count,
                }
            )
            continue

        if rec_type == "turn_end":
            raw_outcome = payload.get("outcome")
            if not isinstance(raw_outcome, str):
                raise ContractError(f"{field}.payload.outcome: expected string")
            try:
                adapter_outcome = FactoryAdapterOutcome(raw_outcome)
            except ValueError as exc:
                raise ContractError(
                    f"{field}.payload.outcome: invalid outcome {raw_outcome!r}"
                ) from exc

            if adapter_outcome is FactoryAdapterOutcome.FAILED:
                err_text = payload.get("error")
                if not isinstance(err_text, str) or not err_text.strip():
                    raise ContractError(f"{field}.payload.error: failed outcome requires error")

            retry_after_s = 0
            if "retry_after_s" in payload:
                if adapter_outcome is not FactoryAdapterOutcome.LIMITED:
                    raise ContractError(
                        f"{field}.payload.retry_after_s: allowed only on limited outcome"
                    )
                retry_after_s = _require_safe_int(
                    payload["retry_after_s"],
                    f"{field}.payload.retry_after_s",
                    minimum=0,
                )

            mapped_outcome, backoff_s, trigger = map_factory_outcome(
                adapter_outcome, retry_after_s=retry_after_s
            )
            if trigger is not None:
                fallback_triggers.append(trigger)

            if (
                agent_slot_map is not None
                and rec_agent is not None
                and rec_agent not in agent_slot_map
                and drop_unmapped_agents
            ):
                unmapped_agent_records += 1
                pending_steps.pop(turn_id, [])
                continue

            effective_slot = (
                agent_slot_map.get(rec_agent, slot_id)
                if rec_agent is not None and agent_slot_map is not None
                else slot_id
            )
            try:
                parsed_at = datetime.fromisoformat(at_value)
            except ValueError as exc:
                raise ContractError(
                    f"{field}.at: invalid RFC 3339 timestamp {at_value!r}"
                ) from exc
            if parsed_at.tzinfo is None or parsed_at.tzinfo.utcoffset(parsed_at) is None:
                raise ContractError(f"{field}.at: timestamp must include timezone offset")
            normalized_at = parsed_at.astimezone(UTC).isoformat().replace("+00:00", "Z")

            matched_existing = existing_by_record_id.get((turn_id, rec_id))
            if matched_existing is None:
                matched_existing = existing_legacy.get(
                    (turn_id, normalized_at, mapped_outcome, effective_slot)
                )
            if matched_existing is not None:
                pending_steps.pop(turn_id, [])
                records.append(matched_existing)
                continue

            next_attempt = attempt_counts.get(turn_id, 0) + 1
            attempt_counts[turn_id] = next_attempt
            attempt_id = f"{turn_id}.a{next_attempt}"
            parent_id = f"{turn_id}.a{next_attempt - 1}" if next_attempt > 1 else None
            record_policy_params: dict[str, object] = dict(base_policy_params)
            raw_payload_params = payload.get("policy_params")
            if raw_payload_params is not None:
                record_policy_params.update(
                    _parse_tunable_policy_params(
                        raw_payload_params,
                        f"{field}.payload.policy_params",
                    )
                )
            record_policy_params["factory_source"] = source.value
            record_policy_params["factory_record_id"] = rec_id
            if backoff_s is not None:
                record_policy_params["retry_backoff_s"] = backoff_s
            if rec_agent is not None:
                record_policy_params["factory_agent"] = rec_agent

            steps = pending_steps.pop(turn_id, [])
            raw_trajectory: dict[str, object] = {
                "schema_version": "1.0",
                "attempt_id": attempt_id,
                "parent_attempt_id": parent_id,
                "run_id": f"run-{turn_id}",
                "task_key": str(task_key),
                "slot_id": str(effective_slot),
                "policy_id": str(policy_id),
                "policy_params": record_policy_params,
                "eval_score": 1.0 if mapped_outcome is Outcome.SUCCESS else 0.0,
                "sealed_eval_passed": False,
                "pr_merged": False,
                "incident_free_24h": False,
                "scrubbed": False,
                "outcome": mapped_outcome.value,
                "created_at": at_value,
                "steps": steps,
            }
            scrubbed = scrub_trajectory_payload(raw_trajectory)
            existing_by_record_id[(turn_id, rec_id)] = scrubbed.record
            records.append(scrubbed.record)

    return FactoryConversionResult(
        records=tuple(records),
        skipped_deltas=skipped_deltas,
        deduplicated_events=deduplicated_events,
        fallback_triggers=tuple(fallback_triggers),
        unmapped_agent_records=unmapped_agent_records,
    )


def build_factory_agent_patch(
    *,
    current_harness: str,
    target_harness: str,
    model: str,
    instructions: str | None = None,
) -> dict[str, object]:
    """Build a strict PATCH /api/v1/agents/{id} body for same-harness hot-swaps."""
    if not current_harness.strip() or not target_harness.strip():
        raise ContractError("current_harness and target_harness must be non-empty")
    if current_harness != target_harness:
        raise ContractError("cross-harness hot-swap requires creating a separate agent")
    if not model.strip():
        raise ContractError("model must be non-empty")
    if "\x00" in model or (instructions is not None and "\x00" in instructions):
        raise ContractError("NUL bytes are not allowed in AgentPatch")
    patch = FactoryAgentPatch(model=model, instructions=instructions)
    validate_public_hygiene(patch.to_dict(), field="factory.agent_patch")
    return patch.to_dict()


def _validate_factory_command(raw: object, field: str) -> list[str]:
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, str | bytes | bytearray)
        or not raw
    ):
        raise ContractError(f"{field}: expected non-empty string list")
    args: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or "\x00" in item:
            raise ContractError(f"{field}[{idx}]: expected string without NUL")
        if idx == 0 and not item.strip():
            raise ContractError(f"{field}[0]: executable must be non-empty")
        args.append(item)
    return args


def project_factoryd_harnesses(
    harnesses: Mapping[str, Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Project Open-Conductor harness configs to strict factoryd {image, adapter, keeper?}."""
    projected: dict[str, dict[str, object]] = {}
    for name, cfg in harnesses.items():
        if not name.strip() or "\x00" in name:
            raise ContractError(f"invalid harness name {name!r}")
        raw_image = cfg.get("image")
        if not isinstance(raw_image, str) or not raw_image.strip() or "\x00" in raw_image:
            raise ContractError(f"harnesses.{name}.image: expected non-empty string without NUL")
        adapter_args = _validate_factory_command(
            cfg.get("adapter"), f"harnesses.{name}.adapter"
        )
        entry: dict[str, object] = {"image": raw_image, "adapter": adapter_args}
        if "keeper" in cfg and cfg["keeper"] is not None:
            entry["keeper"] = _validate_factory_command(
                cfg["keeper"], f"harnesses.{name}.keeper"
            )
        validate_public_hygiene(entry, field=f"harnesses.{name}")
        projected[name] = entry
    return projected
