from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path

from open_conductor.contracts import validate_public_hygiene
from open_conductor.types import AttemptId, ContractError, Outcome, TrajectoryRecord
from open_conductor.vault import TraceObserver, TrajectoryVault

DEFAULT_INCIDENT_FREE_WINDOW = timedelta(hours=24)


class AdmissionState(StrEnum):
    PENDING = "pending"
    SEALED_PASSED = "sealed_passed"
    PR_MERGED = "pr_merged"
    ADMITTED = "admitted"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class AdmissionEvidence:
    attempt_id: AttemptId
    scrubbed: bool
    outcome: Outcome
    sealed_eval_passed: bool | None
    pr_merged_at: datetime | None
    pr_closed_unmerged: bool = False
    incident_reported: bool = False


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    attempt_id: AttemptId
    state: AdmissionState
    admitted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class AdmissionEvidenceUpdate:
    attempt_id: AttemptId
    sealed_eval_passed: bool | None = None
    pr_merged_at: datetime | None = None
    pr_closed_unmerged: bool = False
    incident_reported: bool = False


@dataclass(frozen=True, slots=True)
class AdmissionPromotionReport:
    evaluated: int
    promoted_attempts: tuple[AttemptId, ...]
    newly_admitted: tuple[AttemptId, ...]
    rejected_attempts: tuple[AttemptId, ...]


def _require_aware_datetime(value: datetime, field: str) -> None:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ContractError(f"{field}: datetime must include timezone offset")


def evaluate_admission(
    evidence: AdmissionEvidence,
    *,
    now: datetime,
    window: timedelta = DEFAULT_INCIDENT_FREE_WINDOW,
) -> AdmissionDecision:
    """Evaluate 3x admission gates (scrubbed + success + sealed eval + PR merge + incident-free)."""
    _require_aware_datetime(now, "now")
    if window <= timedelta(0):
        raise ContractError("window: must be strictly positive")
    if evidence.pr_merged_at is not None:
        _require_aware_datetime(evidence.pr_merged_at, "pr_merged_at")
        if now < evidence.pr_merged_at:
            raise ContractError("now: cannot precede pr_merged_at")

    if not evidence.scrubbed:
        return AdmissionDecision(evidence.attempt_id, AdmissionState.REJECTED, False, "unscrubbed")
    if evidence.outcome is not Outcome.SUCCESS:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.REJECTED, False, "non-success-outcome"
        )
    if evidence.incident_reported:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.REJECTED, False, "incident-reported"
        )
    if evidence.sealed_eval_passed is False:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.REJECTED, False, "sealed-eval-failed"
        )
    if evidence.pr_closed_unmerged:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.REJECTED, False, "pr-closed-unmerged"
        )
    if evidence.sealed_eval_passed is None:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.PENDING, False, "awaiting-sealed-eval"
        )
    if evidence.pr_merged_at is None:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.SEALED_PASSED, False, "awaiting-pr-merge"
        )
    if now - evidence.pr_merged_at < window:
        return AdmissionDecision(
            evidence.attempt_id, AdmissionState.PR_MERGED, False, "awaiting-incident-free-window"
        )
    return AdmissionDecision(evidence.attempt_id, AdmissionState.ADMITTED, True, "admitted")


@dataclass(slots=True)
class _TrackedAttempt:
    scrubbed: bool
    outcome: Outcome
    state: AdmissionState
    sealed_eval_passed: bool | None = None
    pr_merged_at: datetime | None = None
    merged_tick: int = -1
    pr_closed_unmerged: bool = False
    incident_reported: bool = False
    reason: str = "awaiting-sealed-eval"


class AdmissionTracker:
    def __init__(
        self,
        *,
        window: timedelta = DEFAULT_INCIDENT_FREE_WINDOW,
        start_time: datetime | None = None,
        trace_observer: TraceObserver | None = None,
    ) -> None:
        if window <= timedelta(0):
            raise ContractError("window: must be strictly positive")
        if start_time is not None:
            _require_aware_datetime(start_time, "start_time")
        self._window = window
        self._start_time = start_time
        self._trace_observer = trace_observer
        self._init_emitted = False
        self._clock = 0
        self._tick_unit = window / 2
        self._entries: dict[AttemptId, _TrackedAttempt] = {}

    def _snapshot_state(self) -> dict[str, object]:
        state_map: dict[str, str] = {}
        scrubbed_map: dict[str, bool] = {}
        sealed_map: dict[str, str] = {}
        merged_map: dict[str, int] = {}
        incident_map: dict[str, bool] = {}
        for aid, entry in self._entries.items():
            key = str(aid)
            state_map[key] = entry.state.value
            scrubbed_map[key] = entry.scrubbed
            if entry.sealed_eval_passed is True:
                sealed_map[key] = "pass"
            elif entry.sealed_eval_passed is False:
                sealed_map[key] = "fail"
            else:
                sealed_map[key] = "none"
            merged_map[key] = entry.merged_tick
            incident_map[key] = entry.incident_reported
        return {
            "state": state_map,
            "scrubbed": scrubbed_map,
            "sealed": sealed_map,
            "mergedAt": merged_map,
            "incident": incident_map,
            "clock": self._clock,
        }

    def _emit_init_if_needed(self) -> None:
        if self._trace_observer is not None and not self._init_emitted:
            self._trace_observer({"state": self._snapshot_state()})
            self._init_emitted = True

    def _emit_action(self, action: str, params: Sequence[str] = ()) -> None:
        if self._trace_observer is None:
            return
        self._emit_init_if_needed()
        payload: dict[str, object] = {
            "action": action,
            "state": self._snapshot_state(),
        }
        if params:
            payload["params"] = list(params)
        self._trace_observer(payload)

    def _advance_clock_to(self, now: datetime) -> None:
        if self._start_time is None:
            self._start_time = now
            return
        if now < self._start_time:
            raise ContractError("now: cannot precede tracker start_time")
        target_tick = int((now - self._start_time) // self._tick_unit)
        while self._clock < target_tick:
            self._clock += 1
            self._emit_action("Tick")

    def _require_entry(self, attempt_id: AttemptId) -> _TrackedAttempt:
        entry = self._entries.get(attempt_id)
        if entry is None:
            raise ContractError(f"unknown attempt_id {attempt_id!r}")
        return entry

    def register(
        self,
        attempt_id: AttemptId,
        *,
        scrubbed: bool,
        outcome: Outcome,
    ) -> AdmissionState:
        if attempt_id in self._entries:
            raise ContractError(f"duplicate attempt_id {attempt_id!r}")
        initial_state = AdmissionState.PENDING
        reason = "awaiting-sealed-eval"
        if not scrubbed:
            initial_state = AdmissionState.REJECTED
            reason = "unscrubbed"
        elif outcome is not Outcome.SUCCESS:
            initial_state = AdmissionState.REJECTED
            reason = "non-success-outcome"
        self._entries[attempt_id] = _TrackedAttempt(
            scrubbed=scrubbed,
            outcome=outcome,
            state=initial_state,
            reason=reason,
        )
        return initial_state

    def record_sealed_eval(self, attempt_id: AttemptId, *, passed: bool) -> AdmissionState:
        entry = self._require_entry(attempt_id)
        self._emit_init_if_needed()
        if entry.state in (AdmissionState.ADMITTED, AdmissionState.REJECTED):
            return entry.state
        if entry.state is not AdmissionState.PENDING or entry.sealed_eval_passed is not None:
            raise ContractError(f"{attempt_id!r}: sealed eval already recorded")
        entry.sealed_eval_passed = passed
        if passed:
            entry.state = AdmissionState.SEALED_PASSED
            entry.reason = "awaiting-pr-merge"
            self._emit_action("PassSealed", (str(attempt_id),))
        else:
            entry.state = AdmissionState.REJECTED
            entry.reason = "sealed-eval-failed"
            self._emit_action("FailSealed", (str(attempt_id),))
        return entry.state

    def record_pr_merged(self, attempt_id: AttemptId, *, merged_at: datetime) -> AdmissionState:
        _require_aware_datetime(merged_at, "merged_at")
        entry = self._require_entry(attempt_id)
        self._emit_init_if_needed()
        if entry.state in (AdmissionState.ADMITTED, AdmissionState.REJECTED):
            return entry.state
        if entry.state is not AdmissionState.SEALED_PASSED or entry.pr_merged_at is not None:
            raise ContractError(f"{attempt_id!r}: PR merge requires SEALED_PASSED state")
        self._advance_clock_to(merged_at)
        entry.pr_merged_at = merged_at
        entry.merged_tick = self._clock
        entry.state = AdmissionState.PR_MERGED
        entry.reason = "awaiting-incident-free-window"
        self._emit_action("MergePR", (str(attempt_id),))
        return entry.state

    def record_pr_closed_unmerged(self, attempt_id: AttemptId) -> AdmissionState:
        entry = self._require_entry(attempt_id)
        self._emit_init_if_needed()
        if entry.state in (AdmissionState.ADMITTED, AdmissionState.REJECTED):
            return entry.state
        if entry.state not in (AdmissionState.PENDING, AdmissionState.SEALED_PASSED):
            raise ContractError(f"{attempt_id!r}: cannot close unmerged from {entry.state.value}")
        entry.pr_closed_unmerged = True
        entry.state = AdmissionState.REJECTED
        entry.reason = "pr-closed-unmerged"
        self._emit_action("CloseUnmerged", (str(attempt_id),))
        return entry.state

    def record_incident(self, attempt_id: AttemptId) -> AdmissionState:
        entry = self._require_entry(attempt_id)
        self._emit_init_if_needed()
        if entry.state in (AdmissionState.ADMITTED, AdmissionState.REJECTED):
            return entry.state
        entry.incident_reported = True
        entry.state = AdmissionState.REJECTED
        entry.reason = "incident-reported"
        self._emit_action("ReportIncident", (str(attempt_id),))
        return entry.state

    def evaluate(self, attempt_id: AttemptId, *, now: datetime) -> AdmissionDecision:
        _require_aware_datetime(now, "now")
        entry = self._require_entry(attempt_id)
        self._emit_init_if_needed()
        self._advance_clock_to(now)

        if entry.state is AdmissionState.ADMITTED:
            return AdmissionDecision(attempt_id, AdmissionState.ADMITTED, True, entry.reason)
        if entry.state is AdmissionState.REJECTED:
            return AdmissionDecision(attempt_id, AdmissionState.REJECTED, False, entry.reason)

        decision = evaluate_admission(
            AdmissionEvidence(
                attempt_id=attempt_id,
                scrubbed=entry.scrubbed,
                outcome=entry.outcome,
                sealed_eval_passed=entry.sealed_eval_passed,
                pr_merged_at=entry.pr_merged_at,
                pr_closed_unmerged=entry.pr_closed_unmerged,
                incident_reported=entry.incident_reported,
            ),
            now=now,
            window=self._window,
        )
        entry.state = decision.state
        entry.reason = decision.reason
        if decision.state is AdmissionState.ADMITTED:
            self._emit_action("Admit", (str(attempt_id),))
        return decision


def filter_admitted_records(records: Sequence[TrajectoryRecord]) -> tuple[TrajectoryRecord, ...]:
    """Return scrubbed, successful records that satisfy all 3x admission gates."""
    return tuple(record for record in records if record.passes_triple_filter())


def _parse_optional_rfc3339(raw: object, field: str) -> datetime | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ContractError(f"{field}: expected RFC 3339 string or null")
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ContractError(f"{field}: invalid RFC 3339 timestamp {raw!r}") from exc
    _require_aware_datetime(parsed, field)
    return parsed


def parse_admission_evidence_mapping(
    raw: Mapping[str, object],
    *,
    field: str = "admission_evidence",
) -> AdmissionEvidenceUpdate:
    """Validate and parse a JSON mapping into an AdmissionEvidenceUpdate."""
    if not isinstance(raw, Mapping):
        raise ContractError(f"{field}: expected JSON object")
    data: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ContractError(f"{field}: object keys must be strings")
        data[key] = value
    validate_public_hygiene(data, field=field)

    raw_attempt = data.get("attempt_id")
    if not isinstance(raw_attempt, str) or not raw_attempt.strip() or "\x00" in raw_attempt:
        raise ContractError(f"{field}.attempt_id: expected non-empty string")

    raw_sealed = data.get("sealed_eval_passed")
    if raw_sealed is not None and not isinstance(raw_sealed, bool):
        raise ContractError(f"{field}.sealed_eval_passed: expected boolean or null")

    pr_merged_at = _parse_optional_rfc3339(data.get("pr_merged_at"), f"{field}.pr_merged_at")

    raw_closed = data.get("pr_closed_unmerged", False)
    if not isinstance(raw_closed, bool):
        raise ContractError(f"{field}.pr_closed_unmerged: expected boolean")

    raw_incident = data.get("incident_reported", False)
    if not isinstance(raw_incident, bool):
        raise ContractError(f"{field}.incident_reported: expected boolean")

    return AdmissionEvidenceUpdate(
        attempt_id=AttemptId(raw_attempt),
        sealed_eval_passed=raw_sealed,
        pr_merged_at=pr_merged_at,
        pr_closed_unmerged=raw_closed,
        incident_reported=raw_incident,
    )


def parse_admission_evidence_file(path: Path) -> tuple[AdmissionEvidenceUpdate, ...]:
    """Load admission evidence updates from a JSON or JSONL file; returns empty if absent."""
    if not path.exists():
        return ()
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"{path}: unable to read admission evidence: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ContractError(f"{path}: invalid UTF-8 in admission evidence") from exc

    stripped = raw_text.strip()
    if not stripped:
        return ()

    try:
        loaded: object = json.loads(stripped)
    except json.JSONDecodeError:
        loaded = None

    if isinstance(loaded, list):
        items: list[AdmissionEvidenceUpdate] = []
        for idx, item in enumerate(loaded):
            if not isinstance(item, Mapping):
                raise ContractError(f"{path}[{idx}]: expected JSON object")
            items.append(
                parse_admission_evidence_mapping(item, field=f"admission_evidence[{idx}]")
            )
        return tuple(items)

    if isinstance(loaded, Mapping):
        if "evidence" in loaded:
            raw_list = loaded["evidence"]
            if not isinstance(raw_list, Sequence) or isinstance(raw_list, str | bytes | bytearray):
                raise ContractError(f"{path}.evidence: expected JSON array")
            items = []
            for idx, item in enumerate(raw_list):
                if not isinstance(item, Mapping):
                    raise ContractError(f"{path}.evidence[{idx}]: expected JSON object")
                items.append(
                    parse_admission_evidence_mapping(
                        item, field=f"admission_evidence.evidence[{idx}]"
                    )
                )
            return tuple(items)
        return (parse_admission_evidence_mapping(loaded, field="admission_evidence"),)

    updates: list[AdmissionEvidenceUpdate] = []
    for line_no, line in enumerate(raw_text.splitlines(), 1):
        entry_line = line.strip()
        if not entry_line:
            continue
        try:
            obj: object = json.loads(entry_line)
        except json.JSONDecodeError as exc:
            raise ContractError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(obj, Mapping):
            raise ContractError(f"{path}:{line_no}: expected JSON object")
        updates.append(
            parse_admission_evidence_mapping(obj, field=f"admission_evidence:{line_no}")
        )
    return tuple(updates)


def extract_admission_updates_from_factory_records(
    raw_records: Sequence[Mapping[str, object]],
) -> tuple[AdmissionEvidenceUpdate, ...]:
    """Extract 3x admission evidence updates from Factory admission_event records."""
    updates: list[AdmissionEvidenceUpdate] = []
    for idx, rec in enumerate(raw_records):
        if rec.get("type") != "admission_event":
            continue
        payload = rec.get("payload")
        if not isinstance(payload, Mapping):
            raise ContractError(f"records[{idx}].payload: expected object for admission_event")
        updates.append(
            parse_admission_evidence_mapping(
                payload,
                field=f"records[{idx}].payload",
            )
        )
    return tuple(updates)


def _merge_evidence_updates(
    updates: Sequence[AdmissionEvidenceUpdate],
) -> dict[AttemptId, AdmissionEvidenceUpdate]:
    merged: dict[AttemptId, AdmissionEvidenceUpdate] = {}
    for item in updates:
        prev = merged.get(item.attempt_id)
        if prev is None:
            merged[item.attempt_id] = item
            continue
        sealed: bool | None
        if prev.sealed_eval_passed is False or item.sealed_eval_passed is False:
            sealed = False
        elif prev.sealed_eval_passed is True or item.sealed_eval_passed is True:
            sealed = True
        else:
            sealed = None

        merged_at = prev.pr_merged_at
        if item.pr_merged_at is not None and (
            merged_at is None or item.pr_merged_at < merged_at
        ):
            merged_at = item.pr_merged_at

        merged[item.attempt_id] = AdmissionEvidenceUpdate(
            attempt_id=item.attempt_id,
            sealed_eval_passed=sealed,
            pr_merged_at=merged_at,
            pr_closed_unmerged=prev.pr_closed_unmerged or item.pr_closed_unmerged,
            incident_reported=prev.incident_reported or item.incident_reported,
        )
    return merged


def apply_admission_promotions(
    vault: TrajectoryVault,
    updates: Sequence[AdmissionEvidenceUpdate],
    *,
    now: datetime,
    window: timedelta = DEFAULT_INCIDENT_FREE_WINDOW,
) -> AdmissionPromotionReport:
    """Evaluate 3x admission updates and monotonically promote matching vault records."""
    _require_aware_datetime(now, "now")
    if not updates:
        return AdmissionPromotionReport(
            evaluated=0,
            promoted_attempts=(),
            newly_admitted=(),
            rejected_attempts=(),
        )

    merged_updates = _merge_evidence_updates(updates)
    records_by_id = {rec.attempt_id: rec for rec in vault.load_all()}

    evaluated = 0
    promoted: list[AttemptId] = []
    newly_admitted: list[AttemptId] = []
    rejected: list[AttemptId] = []

    for attempt_id in sorted(merged_updates, key=str):
        record = records_by_id.get(attempt_id)
        if record is None:
            continue
        evaluated += 1
        upd = merged_updates[attempt_id]
        if upd.pr_merged_at is not None and now < upd.pr_merged_at:
            continue

        sealed_val: bool | None
        if record.sealed_eval_passed:
            sealed_val = True
        else:
            sealed_val = upd.sealed_eval_passed

        decision = evaluate_admission(
            AdmissionEvidence(
                attempt_id=attempt_id,
                scrubbed=record.scrubbed,
                outcome=record.outcome,
                sealed_eval_passed=sealed_val,
                pr_merged_at=upd.pr_merged_at,
                pr_closed_unmerged=upd.pr_closed_unmerged,
                incident_reported=upd.incident_reported,
            ),
            now=now,
            window=window,
        )
        if decision.state is AdmissionState.REJECTED:
            rejected.append(attempt_id)
            continue

        want_sealed = (
            True
            if sealed_val is True
            and not record.sealed_eval_passed
            and decision.state
            in (
                AdmissionState.SEALED_PASSED,
                AdmissionState.PR_MERGED,
                AdmissionState.ADMITTED,
            )
            else None
        )
        want_merged = (
            True
            if upd.pr_merged_at is not None
            and not record.pr_merged
            and decision.state in (AdmissionState.PR_MERGED, AdmissionState.ADMITTED)
            else None
        )
        want_incident_free = (
            True
            if decision.state is AdmissionState.ADMITTED and not record.incident_free_24h
            else None
        )

        if any(flag is not None for flag in (want_sealed, want_merged, want_incident_free)):
            was_admitted = record.passes_triple_filter()
            updated = vault.promote(
                attempt_id,
                sealed_eval_passed=want_sealed,
                pr_merged=want_merged,
                incident_free_24h=want_incident_free,
            )
            promoted.append(attempt_id)
            if not was_admitted and updated.passes_triple_filter():
                newly_admitted.append(attempt_id)

    return AdmissionPromotionReport(
        evaluated=evaluated,
        promoted_attempts=tuple(promoted),
        newly_admitted=tuple(newly_admitted),
        rejected_attempts=tuple(rejected),
    )
