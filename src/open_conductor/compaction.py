from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from open_conductor.contracts import write_text_atomic
from open_conductor.scrubber import scrub_text
from open_conductor.types import (
    AttemptId,
    ContractError,
    HarnessConfig,
    HarnessPart,
    Outcome,
    TrajectoryRecord,
)

_ENTRY_HEADER_RE = re.compile(r"^## \[([A-Za-z0-9_-]+)\] (.+)$")
_EVOLUTION_BLOCK_START = "<!-- open-conductor:evolution:start -->"
_EVOLUTION_BLOCK_END = "<!-- open-conductor:evolution:end -->"


@dataclass(frozen=True, slots=True)
class KnowledgeEntry:
    entry_id: str
    target_part: HarnessPart
    title: str
    guidance: str
    last_seen: datetime
    source_attempts: tuple[AttemptId, ...]


@dataclass(frozen=True, slots=True)
class CompactionReport:
    pruned_count: int
    retained_count: int
    pitfalls_entries: int
    runbook_entries: int
    touched_parts: tuple[HarnessPart, ...]
    files_written: tuple[str, ...]


def _require_aware_datetime(value: datetime, field: str) -> None:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ContractError(f"{field}: datetime must include timezone offset")


def _single_line(text: str) -> str:
    return " ".join(text.split())


def _merge_pair(cur: KnowledgeEntry, inc: KnowledgeEntry) -> KnowledgeEntry:
    attempts = tuple(
        AttemptId(aid)
        for aid in sorted({str(x) for x in (*cur.source_attempts, *inc.source_attempts)})
    )
    winner = inc if inc.last_seen >= cur.last_seen else cur
    return KnowledgeEntry(
        entry_id=cur.entry_id,
        target_part=winner.target_part,
        title=winner.title,
        guidance=winner.guidance,
        last_seen=winner.last_seen,
        source_attempts=attempts,
    )


def render_knowledge_markdown(entries: Sequence[KnowledgeEntry], *, heading: str) -> str:
    """Render deterministic Markdown for compacted pitfalls or runbook entries."""
    ordered = sorted(entries, key=lambda item: item.entry_id)
    lines: list[str] = [f"# {heading}", ""]
    for entry in ordered:
        last_seen = entry.last_seen.astimezone(UTC).isoformat().replace("+00:00", "Z")
        attempts = ", ".join(str(aid) for aid in entry.source_attempts)
        lines.extend(
            [
                f"## [{entry.entry_id}] {_single_line(entry.title)}",
                f"- part: {entry.target_part.value}",
                f"- last_seen: {last_seen}",
                f"- attempts: {attempts}",
                f"- guidance: {_single_line(entry.guidance)}",
                "",
            ]
        )
    return "\n".join(lines)


def _extract_evolution_block(text: str) -> str | None:
    start_count = text.count(_EVOLUTION_BLOCK_START)
    end_count = text.count(_EVOLUTION_BLOCK_END)
    if start_count != 1 or end_count != 1:
        return None
    start_idx = text.find(_EVOLUTION_BLOCK_START)
    end_idx = text.find(_EVOLUTION_BLOCK_END)
    if end_idx <= start_idx:
        return None
    return text[start_idx : end_idx + len(_EVOLUTION_BLOCK_END)]


def parse_knowledge_markdown(text: str) -> tuple[KnowledgeEntry, ...]:
    """Parse structured Markdown entries emitted by render_knowledge_markdown."""
    entries: list[KnowledgeEntry] = []
    cur_id: str | None = None
    cur_title: str | None = None
    fields: dict[str, str] = {}
    in_evolution_block = False

    def _flush() -> None:
        if cur_id is None or cur_title is None:
            return
        for required in ("part", "last_seen", "attempts", "guidance"):
            if required not in fields:
                raise ContractError(f"entry {cur_id!r}: missing {required} field")
        try:
            part = HarnessPart(fields["part"])
        except ValueError as exc:
            raise ContractError(f"entry {cur_id!r}: invalid part {fields['part']!r}") from exc
        try:
            last_seen = datetime.fromisoformat(fields["last_seen"])
        except ValueError as exc:
            raise ContractError(f"entry {cur_id!r}: invalid last_seen timestamp") from exc
        _require_aware_datetime(last_seen, f"entry.{cur_id}.last_seen")
        raw_attempts = [item.strip() for item in fields["attempts"].split(",") if item.strip()]
        attempts = tuple(AttemptId(aid) for aid in sorted(set(raw_attempts)))
        entries.append(
            KnowledgeEntry(
                entry_id=cur_id,
                target_part=part,
                title=cur_title,
                guidance=fields["guidance"],
                last_seen=last_seen,
                source_attempts=attempts,
            )
        )

    for line in text.splitlines():
        stripped = line.strip()
        if stripped == _EVOLUTION_BLOCK_START:
            _flush()
            cur_id = None
            cur_title = None
            fields = {}
            in_evolution_block = True
            continue
        if in_evolution_block:
            if stripped == _EVOLUTION_BLOCK_END:
                in_evolution_block = False
            continue
        if not stripped or stripped.startswith("# "):
            continue
        header_match = _ENTRY_HEADER_RE.fullmatch(stripped)
        if header_match is not None:
            _flush()
            cur_id = header_match.group(1)
            cur_title = header_match.group(2).strip()
            fields = {}
            continue
        if cur_id is not None and stripped.startswith("- ") and ":" in stripped:
            key_part, val_part = stripped[2:].split(":", 1)
            fields[key_part.strip()] = val_part.strip()

    _flush()
    return tuple(entries)


def extract_entries_from_trajectories(
    records: Sequence[TrajectoryRecord],
) -> tuple[KnowledgeEntry, ...]:
    """Derive scrubbed pitfall and runbook knowledge entries from trajectory records."""
    by_id: dict[str, KnowledgeEntry] = {}
    for rec in records:
        if not rec.scrubbed:
            continue
        entry: KnowledgeEntry | None = None
        if rec.outcome is not Outcome.SUCCESS:
            failed_step = next((step.kind.value for step in rec.steps if not step.ok), "none")
            raw_key = f"{rec.task_key}|{rec.outcome.value}|{failed_step}"
            digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
            title, _ = scrub_text(f"{rec.task_key} ({rec.outcome.value})", field="compaction.title")
            guidance, _ = scrub_text(
                f"slot={rec.slot_id} outcome={rec.outcome.value} failed_step={failed_step}",
                field="compaction.guidance",
            )
            entry = KnowledgeEntry(
                entry_id=f"pitfall-{digest}",
                target_part=HarnessPart.PITFALLS,
                title=_single_line(title),
                guidance=_single_line(guidance),
                last_seen=rec.created_at,
                source_attempts=(rec.attempt_id,),
            )
        elif rec.passes_triple_filter():
            raw_key = f"{rec.task_key}|{rec.slot_id}|{rec.policy_id}"
            digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
            score_text = f"{rec.eval_score:.3f}" if rec.eval_score is not None else "n/a"
            title, _ = scrub_text(f"{rec.task_key} ({rec.slot_id})", field="compaction.title")
            guidance, _ = scrub_text(
                f"slot={rec.slot_id} policy={rec.policy_id} eval_score={score_text}",
                field="compaction.guidance",
            )
            entry = KnowledgeEntry(
                entry_id=f"runbook-{digest}",
                target_part=HarnessPart.RUNBOOK,
                title=_single_line(title),
                guidance=_single_line(guidance),
                last_seen=rec.created_at,
                source_attempts=(rec.attempt_id,),
            )

        if entry is None:
            continue
        existing = by_id.get(entry.entry_id)
        by_id[entry.entry_id] = _merge_pair(existing, entry) if existing is not None else entry

    return tuple(by_id[eid] for eid in sorted(by_id))


def merge_and_prune_entries(
    existing: Sequence[KnowledgeEntry],
    incoming: Sequence[KnowledgeEntry],
    *,
    now: datetime,
    prune_after_days: int,
) -> tuple[tuple[KnowledgeEntry, ...], int]:
    """Merge knowledge entries idempotently and prune entries older than prune_after_days."""
    _require_aware_datetime(now, "now")
    if prune_after_days < 1:
        raise ContractError("prune_after_days must be >= 1")

    merged: dict[str, KnowledgeEntry] = {}
    for entry in (*existing, *incoming):
        _require_aware_datetime(entry.last_seen, f"entry.{entry.entry_id}.last_seen")
        prev = merged.get(entry.entry_id)
        merged[entry.entry_id] = _merge_pair(prev, entry) if prev is not None else entry

    cutoff = timedelta(days=prune_after_days)
    retained: list[KnowledgeEntry] = []
    pruned = 0
    for entry_id in sorted(merged):
        entry = merged[entry_id]
        if now - entry.last_seen > cutoff:
            pruned += 1
        else:
            retained.append(entry)
    return tuple(retained), pruned


def _resolve_repo_relative(root: Path, rel_path: str) -> Path:
    candidate = (root / rel_path).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ContractError(f"path escapes repository root: {rel_path!r}")
    return candidate


def run_sleep_compaction(
    repo_root: Path,
    config: HarnessConfig,
    records: Sequence[TrajectoryRecord],
    *,
    now: datetime,
) -> CompactionReport:
    """Run idempotent daily sleep-time compaction over PITFALLS and RUNBOOK harness parts."""
    _require_aware_datetime(now, "now")
    resolved_root = repo_root.resolve()

    for rel in config.parts.values():
        _resolve_repo_relative(resolved_root, rel)
    pitfalls_path = _resolve_repo_relative(resolved_root, config.compaction.pitfalls_file)
    runbook_path = _resolve_repo_relative(resolved_root, config.compaction.runbook_file)

    existing_pitfalls = (
        parse_knowledge_markdown(pitfalls_path.read_text(encoding="utf-8"))
        if pitfalls_path.exists()
        else ()
    )
    existing_runbook = (
        parse_knowledge_markdown(runbook_path.read_text(encoding="utf-8"))
        if runbook_path.exists()
        else ()
    )

    extracted = extract_entries_from_trajectories(records)
    incoming_pitfalls = [item for item in extracted if item.target_part is HarnessPart.PITFALLS]
    incoming_runbook = [item for item in extracted if item.target_part is HarnessPart.RUNBOOK]

    retained_pitfalls, pruned_pitfalls = merge_and_prune_entries(
        existing_pitfalls,
        incoming_pitfalls,
        now=now,
        prune_after_days=config.compaction.prune_after_days,
    )
    retained_runbook, pruned_runbook = merge_and_prune_entries(
        existing_runbook,
        incoming_runbook,
        now=now,
        prune_after_days=config.compaction.prune_after_days,
    )

    targets: tuple[tuple[HarnessPart, Path, str, str], ...] = (
        (
            HarnessPart.PITFALLS,
            pitfalls_path,
            config.compaction.pitfalls_file,
            render_knowledge_markdown(retained_pitfalls, heading="Pitfalls"),
        ),
        (
            HarnessPart.RUNBOOK,
            runbook_path,
            config.compaction.runbook_file,
            render_knowledge_markdown(retained_runbook, heading="Runbook"),
        ),
    )

    touched: list[HarnessPart] = []
    written: list[str] = []
    for part, target_path, rel_label, rendered in targets:
        current = target_path.read_text(encoding="utf-8") if target_path.exists() else None
        rendered_out = rendered
        if current is not None:
            evo_block = _extract_evolution_block(current)
            if evo_block is not None:
                rendered_out = f"{rendered.rstrip()}\n\n{evo_block}\n"
        if current != rendered_out:
            write_text_atomic(target_path, rendered_out)
            touched.append(part)
            written.append(rel_label)

    return CompactionReport(
        pruned_count=pruned_pitfalls + pruned_runbook,
        retained_count=len(retained_pitfalls) + len(retained_runbook),
        pitfalls_entries=len(retained_pitfalls),
        runbook_entries=len(retained_runbook),
        touched_parts=tuple(touched),
        files_written=tuple(written),
    )
