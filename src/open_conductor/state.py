from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from open_conductor.contracts import (
    SCHEMA_VERSION,
    parse_json_file,
    validate_public_hygiene,
    write_text_atomic,
)
from open_conductor.types import ContractError, SlotId

_SLOT_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_SYNC_STATE_KEYS = frozenset(
    {
        "schema_version",
        "last_record_cursor",
        "last_run_at",
        "last_selected_slot",
        "total_cycles",
        "total_records_imported",
    }
)


@dataclass(frozen=True, slots=True)
class SyncState:
    schema_version: str = SCHEMA_VERSION
    last_record_cursor: str | None = None
    last_run_at: datetime | None = None
    last_selected_slot: SlotId | None = None
    total_cycles: int = 0
    total_records_imported: int = 0


def _require_aware(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ContractError(f"{field}: timestamp must include timezone offset")
    return value


def _require_non_negative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{field}: expected integer >= 0")
    return value


def parse_sync_state(raw: Mapping[str, object]) -> SyncState:
    """Validate and parse a JSON mapping into an immutable SyncState."""
    if not isinstance(raw, Mapping):
        raise ContractError("sync_state: expected JSON object")
    data: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ContractError("sync_state: object keys must be strings")
        data[key] = value
    actual = frozenset(data.keys())
    missing = sorted(_SYNC_STATE_KEYS - actual)
    extra = sorted(actual - _SYNC_STATE_KEYS)
    if missing:
        raise ContractError(f"sync_state: missing required keys: {', '.join(missing)}")
    if extra:
        raise ContractError(f"sync_state: unexpected keys: {', '.join(extra)}")
    validate_public_hygiene(data, field="sync_state")

    raw_version = data["schema_version"]
    if not isinstance(raw_version, str) or raw_version != SCHEMA_VERSION:
        raise ContractError(f"sync_state.schema_version: unsupported {raw_version!r}")

    raw_cursor = data["last_record_cursor"]
    cursor: str | None = None
    if raw_cursor is not None:
        if not isinstance(raw_cursor, str) or not raw_cursor.strip() or "\x00" in raw_cursor:
            raise ContractError(
                "sync_state.last_record_cursor: expected non-empty string without NUL"
            )
        cursor = raw_cursor

    raw_run_at = data["last_run_at"]
    run_at: datetime | None = None
    if raw_run_at is not None:
        if not isinstance(raw_run_at, str) or not raw_run_at.strip():
            raise ContractError("sync_state.last_run_at: expected RFC 3339 string or null")
        try:
            parsed = datetime.fromisoformat(raw_run_at)
        except ValueError as exc:
            raise ContractError("sync_state.last_run_at: invalid RFC 3339 timestamp") from exc
        run_at = _require_aware(parsed, "sync_state.last_run_at")

    raw_slot = data["last_selected_slot"]
    selected_slot: SlotId | None = None
    if raw_slot is not None:
        if not isinstance(raw_slot, str) or _SLOT_ID_RE.fullmatch(raw_slot) is None:
            raise ContractError(
                f"sync_state.last_selected_slot: invalid abstract slot_id {raw_slot!r}"
            )
        selected_slot = SlotId(raw_slot)

    return SyncState(
        schema_version=raw_version,
        last_record_cursor=cursor,
        last_run_at=run_at,
        last_selected_slot=selected_slot,
        total_cycles=_require_non_negative_int(data["total_cycles"], "sync_state.total_cycles"),
        total_records_imported=_require_non_negative_int(
            data["total_records_imported"], "sync_state.total_records_imported"
        ),
    )


def sync_state_to_dict(state: SyncState) -> dict[str, object]:
    """Serialize an immutable SyncState to a JSON-compatible dictionary."""
    last_run: str | None = None
    if state.last_run_at is not None:
        aware = _require_aware(state.last_run_at, "sync_state.last_run_at")
        last_run = aware.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return {
        "schema_version": state.schema_version,
        "last_record_cursor": state.last_record_cursor,
        "last_run_at": last_run,
        "last_selected_slot": (
            str(state.last_selected_slot) if state.last_selected_slot is not None else None
        ),
        "total_cycles": state.total_cycles,
        "total_records_imported": state.total_records_imported,
    }


class SyncStateStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> SyncState:
        """Load persisted sync state or return initial defaults when absent."""
        if not self._path.exists():
            return SyncState()
        return parse_sync_state(parse_json_file(self._path))

    def save(self, state: SyncState) -> None:
        """Validate and persist sync state atomically."""
        validated = parse_sync_state(sync_state_to_dict(state))
        serialized = json.dumps(sync_state_to_dict(validated), indent=2, sort_keys=True) + "\n"
        write_text_atomic(self._path, serialized)

    def advance(
        self,
        *,
        last_record_cursor: str | None,
        run_at: datetime,
        selected_slot: SlotId | None,
        imported_count: int,
    ) -> SyncState:
        """Advance persisted cursor and counters after a completed cycle."""
        aware_run_at = _require_aware(run_at, "run_at")
        safe_imported = _require_non_negative_int(imported_count, "imported_count")
        current = self.load()
        next_cursor = (
            last_record_cursor if last_record_cursor is not None else current.last_record_cursor
        )
        updated = SyncState(
            schema_version=SCHEMA_VERSION,
            last_record_cursor=next_cursor,
            last_run_at=aware_run_at,
            last_selected_slot=(
                selected_slot if selected_slot is not None else current.last_selected_slot
            ),
            total_cycles=current.total_cycles + 1,
            total_records_imported=current.total_records_imported + safe_imported,
        )
        self.save(updated)
        return updated
