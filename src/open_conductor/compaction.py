from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from open_conductor.contracts import validate_public_hygiene, write_text_atomic
from open_conductor.scrubber import scrub_text
from open_conductor.types import (
    AttemptId,
    ContractError,
    HarnessConfig,
    HarnessPart,
    Outcome,
    TrajectoryRecord,
)

DEFAULT_INSTRUCTIONS_MAX_BYTES = 4096
DEFAULT_MERGED_INSTRUCTIONS_MAX_BYTES = 32768
GUIDANCE_BLOCK_START = "<!-- open-conductor:guidance:start -->"
GUIDANCE_BLOCK_END = "<!-- open-conductor:guidance:end -->"
_GUIDANCE_HEADER = "[Open-Conductor Compacted Guidance]"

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


def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()


def render_compacted_instructions_summary(
    repo_root: Path,
    config: HarnessConfig,
    *,
    max_bytes: int = DEFAULT_INSTRUCTIONS_MAX_BYTES,
    max_entries_per_section: int = 8,
) -> str | None:
    """Render a bounded, scrubbed, deterministic instruction summary from PITFALLS and RUNBOOK."""
    if isinstance(max_bytes, bool) or max_bytes < 1 or max_bytes > 32768:
        raise ContractError("max_bytes: must be an integer in [1, 32768]")
    if isinstance(max_entries_per_section, bool) or max_entries_per_section < 1:
        raise ContractError("max_entries_per_section: must be an integer >= 1")

    resolved_root = repo_root.resolve()
    pitfalls_path = _resolve_repo_relative(resolved_root, config.compaction.pitfalls_file)
    runbook_path = _resolve_repo_relative(resolved_root, config.compaction.runbook_file)

    pitfalls = (
        parse_knowledge_markdown(pitfalls_path.read_text(encoding="utf-8"))
        if pitfalls_path.exists()
        else ()
    )
    runbook = (
        parse_knowledge_markdown(runbook_path.read_text(encoding="utf-8"))
        if runbook_path.exists()
        else ()
    )
    if not pitfalls and not runbook:
        return None

    ordered_pitfalls = sorted(
        pitfalls, key=lambda item: (-item.last_seen.timestamp(), item.entry_id)
    )[:max_entries_per_section]
    ordered_runbook = sorted(
        runbook, key=lambda item: (-item.last_seen.timestamp(), item.entry_id)
    )[:max_entries_per_section]

    lines: list[str] = [_GUIDANCE_HEADER]
    if ordered_pitfalls:
        lines.append("Pitfalls:")
        for entry in ordered_pitfalls:
            lines.append(f"- {_single_line(entry.title)}: {_single_line(entry.guidance)}")
    if ordered_runbook:
        lines.append("Runbook:")
        for entry in ordered_runbook:
            lines.append(f"- {_single_line(entry.title)}: {_single_line(entry.guidance)}")

    scrubbed_lines: list[str] = []
    for line in lines:
        cleaned, _ = scrub_text(line.replace("\x00", ""), field="compaction.instructions")
        scrubbed_lines.append(cleaned)

    kept: list[str] = []
    for line in scrubbed_lines:
        candidate = "\n".join((*kept, line))
        if len(candidate.encode("utf-8")) <= max_bytes:
            kept.append(line)
        else:
            break

    rendered = "\n".join(kept) if kept else _truncate_utf8_bytes(scrubbed_lines[0], max_bytes)
    if not rendered.strip():
        return None
    validate_public_hygiene({"instructions": rendered}, field="compaction.instructions")
    return rendered


def _strip_managed_guidance_block(existing: str) -> str:
    start_idx = existing.find(GUIDANCE_BLOCK_START)
    if start_idx != -1:
        end_idx = existing.find(GUIDANCE_BLOCK_END, start_idx + len(GUIDANCE_BLOCK_START))
        if end_idx != -1:
            before = existing[:start_idx].rstrip()
            after = existing[end_idx + len(GUIDANCE_BLOCK_END) :].lstrip()
            return f"{before}\n\n{after}" if before and after else before or after

    if existing.strip().startswith(_GUIDANCE_HEADER):
        return ""
    legacy_sep = f"\n\n{_GUIDANCE_HEADER}"
    legacy_idx = existing.find(legacy_sep)
    if legacy_idx != -1:
        return existing[:legacy_idx].rstrip()
    return existing.strip()


def _fit_wrapped_guidance_block(guidance: str, max_bytes: int) -> str | None:
    cleaned = guidance.replace("\x00", "").strip()
    if cleaned.startswith(GUIDANCE_BLOCK_START) and cleaned.endswith(GUIDANCE_BLOCK_END):
        inner = cleaned[
            len(GUIDANCE_BLOCK_START) : len(cleaned) - len(GUIDANCE_BLOCK_END)
        ].strip()
    else:
        inner = cleaned
    if not inner:
        return None

    scrubbed_lines = [
        scrub_text(line.replace("\x00", ""), field="compaction.instructions")[0]
        for line in inner.splitlines()
    ]
    prefix = f"{GUIDANCE_BLOCK_START}\n"
    suffix = f"\n{GUIDANCE_BLOCK_END}"
    overhead = len(prefix.encode("utf-8")) + len(suffix.encode("utf-8"))
    if max_bytes <= overhead:
        return None

    inner_budget = max_bytes - overhead
    kept: list[str] = []
    for line in scrubbed_lines:
        candidate = "\n".join((*kept, line))
        if len(candidate.encode("utf-8")) <= inner_budget:
            kept.append(line)
        else:
            break

    if kept:
        body = "\n".join(kept)
    else:
        truncated = _truncate_utf8_bytes(scrubbed_lines[0], inner_budget)
        if not truncated:
            return None
        body = truncated
    return f"{prefix}{body}{suffix}"


def merge_compacted_instructions(
    existing_instructions: str | None,
    guidance: str | None,
    *,
    max_total_bytes: int = DEFAULT_MERGED_INSTRUCTIONS_MAX_BYTES,
) -> str | None:
    """Merge compacted guidance into agent instructions without clobbering base text."""
    if isinstance(max_total_bytes, bool) or max_total_bytes < 1 or max_total_bytes > 60000:
        raise ContractError("max_total_bytes: must be an integer in [1, 60000]")
    if guidance is None or not guidance.strip():
        return None

    cleaned_existing = (existing_instructions or "").replace("\x00", "")
    base = _strip_managed_guidance_block(cleaned_existing)
    if not base:
        return _fit_wrapped_guidance_block(guidance, max_total_bytes)

    remaining = max_total_bytes - len(base.encode("utf-8")) - 2
    block = _fit_wrapped_guidance_block(guidance, remaining) if remaining > 0 else None
    if block is None:
        has_managed = (
            GUIDANCE_BLOCK_START in cleaned_existing or _GUIDANCE_HEADER in cleaned_existing
        )
        return base if has_managed else cleaned_existing
    return f"{base}\n\n{block}"
