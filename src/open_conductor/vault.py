from __future__ import annotations

import contextlib
import importlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast

from open_conductor.contracts import parse_trajectory_record, trajectory_to_dict
from open_conductor.types import AttemptId, ContractError, TrajectoryRecord

TraceObserver = Callable[[dict[str, object]], None]


class AppendStatus(StrEnum):
    ADDED = "added"
    DUPLICATE = "duplicate"


class VaultConflictError(ContractError):
    """Raised when appending a conflicting record for an existing attempt_id."""


@dataclass(frozen=True, slots=True)
class VaultStats:
    total_records: int
    triple_filtered: int
    roots: int
    slots: Mapping[str, int]


class _ParquetTable(Protocol):
    def to_pylist(self) -> list[dict[str, object]]: ...


class _PyArrowModule(Protocol):
    def table(self, mapping: Mapping[str, Sequence[object]]) -> object: ...


class _ParquetModule(Protocol):
    def write_table(self, table: object, where: str) -> None: ...
    def read_table(self, source: str) -> _ParquetTable: ...


def _import_pyarrow() -> tuple[_PyArrowModule, _ParquetModule]:
    try:
        pa_mod = cast(_PyArrowModule, importlib.import_module("pyarrow"))
        pq_mod = cast(_ParquetModule, importlib.import_module("pyarrow.parquet"))
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pyarrow is required for Parquet support; install open-conductor[parquet]"
        ) from exc
    return pa_mod, pq_mod


class TrajectoryVault:
    def __init__(
        self,
        path: Path,
        *,
        writer_id: str = "w1",
        trace_observer: TraceObserver | None = None,
    ) -> None:
        self._path = path
        self._writer_id = writer_id
        self._trace_observer = trace_observer
        if self._trace_observer is not None:
            existing_ids = sorted(str(rec.attempt_id) for rec in self.load_all())
            self._trace_observer(
                {
                    "state": {
                        "committed": existing_ids,
                        "staged": {"w1": "none", "w2": "none"},
                    }
                }
            )

    @property
    def path(self) -> Path:
        return self._path

    def _emit_trace(
        self,
        action: str,
        params: Sequence[str],
        committed: Sequence[str],
        staged_attempt: str,
    ) -> None:
        if self._trace_observer is None:
            return
        staged_map = {"w1": "none", "w2": "none"}
        if self._writer_id in staged_map:
            staged_map[self._writer_id] = staged_attempt
        payload: dict[str, object] = {
            "action": action,
            "state": {
                "committed": sorted(committed),
                "staged": staged_map,
            },
        }
        if params:
            payload["params"] = list(params)
        self._trace_observer(payload)

    def recover(self) -> int:
        """Remove stale temporary write files in the vault directory and return count."""
        removed = 0
        parent = self._path.parent
        prefix = f".{self._path.name}.tmp."
        if parent.exists():
            for entry in parent.iterdir():
                if entry.is_file() and entry.name.startswith(prefix):
                    entry.unlink()
                    removed += 1
        committed = [str(rec.attempt_id) for rec in self.load_all()]
        self._emit_trace("Recover", (), committed, "none")
        return removed

    def load_all(self) -> tuple[TrajectoryRecord, ...]:
        """Load and validate all trajectory records from the JSONL backing file."""
        if not self._path.exists():
            return ()
        try:
            raw_text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ContractError(f"{self._path}: unable to read vault: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ContractError(f"{self._path}: invalid UTF-8 in vault") from exc

        records: list[TrajectoryRecord] = []
        by_id: dict[AttemptId, dict[str, object]] = {}
        for line_no, line in enumerate(raw_text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                loaded: object = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ContractError(f"{self._path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(loaded, Mapping):
                raise ContractError(f"{self._path}:{line_no}: expected JSON object")
            raw_map: dict[str, object] = {}
            for key, value in loaded.items():
                if not isinstance(key, str):
                    raise ContractError(f"{self._path}:{line_no}: keys must be strings")
                raw_map[key] = value
            record = parse_trajectory_record(raw_map)
            serialized = trajectory_to_dict(record)
            if record.attempt_id in by_id:
                if by_id[record.attempt_id] != serialized:
                    raise VaultConflictError(
                        f"{self._path}:{line_no}: conflicting attempt_id {record.attempt_id!r}"
                    )
                continue
            by_id[record.attempt_id] = serialized
            records.append(record)
        return tuple(records)

    def get(self, attempt_id: AttemptId) -> TrajectoryRecord | None:
        for record in self.load_all():
            if record.attempt_id == attempt_id:
                return record
        return None

    def append(self, record: TrajectoryRecord, *, require_parent: bool = False) -> AppendStatus:
        """Atomically append a scrubbed trajectory record to the vault."""
        if not record.scrubbed:
            raise ContractError("vault requires scrubbed trajectory records")

        existing = self.load_all()
        by_id: dict[AttemptId, TrajectoryRecord] = {rec.attempt_id: rec for rec in existing}
        new_serialized = trajectory_to_dict(record)

        if record.attempt_id in by_id:
            if trajectory_to_dict(by_id[record.attempt_id]) == new_serialized:
                return AppendStatus.DUPLICATE
            raise VaultConflictError(
                f"conflicting trajectory already exists for {record.attempt_id!r}"
            )

        if record.parent_attempt_id is not None:
            if require_parent and record.parent_attempt_id not in by_id:
                raise ContractError(f"missing parent_attempt_id {record.parent_attempt_id!r}")
            cursor: AttemptId | None = record.parent_attempt_id
            seen: set[AttemptId] = {record.attempt_id}
            while cursor is not None:
                if cursor in seen:
                    raise ContractError(f"lineage cycle detected at {cursor!r}")
                seen.add(cursor)
                parent_rec = by_id.get(cursor)
                cursor = parent_rec.parent_attempt_id if parent_rec is not None else None

        existing_ids = [str(rec.attempt_id) for rec in existing]
        lines = [
            json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in (*existing, record)
        ]
        content = "\n".join(lines) + "\n"

        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._path.name}.tmp.", dir=self._path.parent)
        tmp_path = Path(tmp_name)
        self._emit_trace(
            "Stage",
            (self._writer_id, str(record.attempt_id)),
            existing_ids,
            str(record.attempt_id),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            self._emit_trace("Crash", (self._writer_id,), existing_ids, "none")
            raise

        self._emit_trace(
            "Commit",
            (self._writer_id,),
            [*existing_ids, str(record.attempt_id)],
            "none",
        )
        return AppendStatus.ADDED

    def promote(
        self,
        attempt_id: AttemptId,
        *,
        sealed_eval_passed: bool | None = None,
        pr_merged: bool | None = None,
        incident_free_24h: bool | None = None,
    ) -> TrajectoryRecord:
        """Monotonically promote 3x admission flags on an existing scrubbed record."""
        existing = self.load_all()
        target_idx: int | None = None
        for idx, rec in enumerate(existing):
            if rec.attempt_id == attempt_id:
                target_idx = idx
                break
        if target_idx is None:
            raise ContractError(f"unknown attempt_id {attempt_id!r}")

        current = existing[target_idx]
        if sealed_eval_passed is False and current.sealed_eval_passed:
            raise ContractError(f"{attempt_id!r}: cannot downgrade sealed_eval_passed")
        if pr_merged is False and current.pr_merged:
            raise ContractError(f"{attempt_id!r}: cannot downgrade pr_merged")
        if incident_free_24h is False and current.incident_free_24h:
            raise ContractError(f"{attempt_id!r}: cannot downgrade incident_free_24h")

        next_sealed = (
            current.sealed_eval_passed if sealed_eval_passed is None else sealed_eval_passed
        )
        next_merged = current.pr_merged if pr_merged is None else pr_merged
        next_incident_free = (
            current.incident_free_24h if incident_free_24h is None else incident_free_24h
        )
        updated_dict = trajectory_to_dict(current)
        updated_dict["sealed_eval_passed"] = next_sealed
        updated_dict["pr_merged"] = next_merged
        updated_dict["incident_free_24h"] = next_incident_free
        updated = parse_trajectory_record(updated_dict)

        updated_records = list(existing)
        updated_records[target_idx] = updated
        lines = [json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in updated_records]
        content = "\n".join(lines) + "\n"

        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self._path.name}.tmp.", dir=self._path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise
        return updated

    def lineage(self, attempt_id: AttemptId) -> tuple[TrajectoryRecord, ...]:
        """Return Dream-RSI lineage ordered from root ancestor to target attempt."""
        by_id = {rec.attempt_id: rec for rec in self.load_all()}
        if attempt_id not in by_id:
            raise ContractError(f"unknown attempt_id {attempt_id!r}")
        chain: list[TrajectoryRecord] = []
        visited: set[AttemptId] = set()
        cursor: AttemptId | None = attempt_id
        while cursor is not None:
            if cursor in visited:
                raise ContractError(f"lineage cycle detected at {cursor!r}")
            visited.add(cursor)
            current = by_id.get(cursor)
            if current is None:
                break
            chain.append(current)
            cursor = current.parent_attempt_id
        chain.reverse()
        return tuple(chain)

    def children(self, attempt_id: AttemptId) -> tuple[TrajectoryRecord, ...]:
        """Return direct child attempts sorted deterministically by created_at and attempt_id."""
        matches = [rec for rec in self.load_all() if rec.parent_attempt_id == attempt_id]
        matches.sort(key=lambda rec: (rec.created_at, str(rec.attempt_id)))
        return tuple(matches)

    def best_descendant(self, root_id: AttemptId) -> TrajectoryRecord | None:
        """Return the highest-scoring scored attempt in the subtree rooted at root_id."""
        records = self.load_all()
        by_id = {rec.attempt_id: rec for rec in records}
        if root_id not in by_id:
            raise ContractError(f"unknown attempt_id {root_id!r}")

        children_map: dict[AttemptId, list[TrajectoryRecord]] = {}
        for rec in records:
            if rec.parent_attempt_id is not None:
                children_map.setdefault(rec.parent_attempt_id, []).append(rec)

        subtree: list[TrajectoryRecord] = []
        queue: list[AttemptId] = [root_id]
        visited: set[AttemptId] = set()
        while queue:
            current_id = queue.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)
            current = by_id.get(current_id)
            if current is None:
                continue
            subtree.append(current)
            for child in children_map.get(current_id, ()):
                if child.attempt_id not in visited:
                    queue.append(child.attempt_id)

        scored = [rec for rec in subtree if rec.eval_score is not None]
        if not scored:
            return None
        scored.sort(
            key=lambda rec: (
                -(rec.eval_score if rec.eval_score is not None else -1.0),
                str(rec.attempt_id),
            )
        )
        return scored[0]

    def stats(self) -> VaultStats:
        """Compute summary counts for the vault."""
        records = self.load_all()
        slot_counts: dict[str, int] = {}
        triple_filtered = 0
        roots = 0
        for rec in records:
            if rec.passes_triple_filter():
                triple_filtered += 1
            if rec.parent_attempt_id is None:
                roots += 1
            slot_key = str(rec.slot_id)
            slot_counts[slot_key] = slot_counts.get(slot_key, 0) + 1
        return VaultStats(
            total_records=len(records),
            triple_filtered=triple_filtered,
            roots=roots,
            slots=MappingProxyType(dict(sorted(slot_counts.items()))),
        )

    def export_parquet(self, target: Path) -> int:
        """Export vault records atomically to a Parquet file using optional pyarrow."""
        pa_mod, pq_mod = _import_pyarrow()
        records = self.load_all()
        columns: dict[str, list[object]] = {
            "attempt_id": [str(rec.attempt_id) for rec in records],
            "parent_attempt_id": [
                str(rec.parent_attempt_id) if rec.parent_attempt_id is not None else None
                for rec in records
            ],
            "run_id": [str(rec.run_id) for rec in records],
            "task_key": [str(rec.task_key) for rec in records],
            "slot_id": [str(rec.slot_id) for rec in records],
            "policy_id": [str(rec.policy_id) for rec in records],
            "eval_score": [rec.eval_score for rec in records],
            "outcome": [rec.outcome.value for rec in records],
            "created_at": [rec.created_at.isoformat() for rec in records],
            "payload_json": [
                json.dumps(trajectory_to_dict(rec), sort_keys=True) for rec in records
            ],
        }
        table = pa_mod.table(columns)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=target.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            pq_mod.write_table(table, str(tmp_path))
            os.replace(tmp_path, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise
        return len(records)

    def import_parquet(self, source: Path) -> int:
        """Import trajectory records from a Parquet export into this vault."""
        _, pq_mod = _import_pyarrow()
        table = pq_mod.read_table(str(source))
        added = 0
        for row in table.to_pylist():
            raw_json = row.get("payload_json")
            if not isinstance(raw_json, str):
                raise ContractError(f"{source}: row missing string payload_json column")
            loaded: object = json.loads(raw_json)
            if not isinstance(loaded, Mapping):
                raise ContractError(f"{source}: payload_json must decode to an object")
            raw_map: dict[str, object] = {}
            for key, value in loaded.items():
                if not isinstance(key, str):
                    raise ContractError(f"{source}: payload keys must be strings")
                raw_map[key] = value
            record = parse_trajectory_record(raw_map)
            if self.append(record) is AppendStatus.ADDED:
                added += 1
        return added
