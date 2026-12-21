from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from open_conductor.contracts import (
    parse_json_file,
    parse_router_policy,
    router_policy_to_dict,
    validate_public_hygiene,
    write_text_atomic,
)
from open_conductor.scrubber import scrub_text
from open_conductor.types import (
    AttemptId,
    ContractError,
    EvolutionGateConfig,
    HarnessConfig,
    HarnessPart,
    PolicyParamValue,
    RouterPolicy,
    SlotId,
    TrajectoryRecord,
)

EVOLUTION_BLOCK_START = "<!-- open-conductor:evolution:start -->"
EVOLUTION_BLOCK_END = "<!-- open-conductor:evolution:end -->"

METADATA_POLICY_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "factory_source",
        "factory_record_id",
        "factory_agent",
        "retry_backoff_s",
    }
)
REVISION_POLICY_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "harness_revision",
        "prompt_revision",
    }
)
NON_MUTATION_POLICY_PARAM_KEYS: frozenset[str] = (
    METADATA_POLICY_PARAM_KEYS | REVISION_POLICY_PARAM_KEYS
)

_SLOT_INT_FIELDS: frozenset[str] = frozenset(
    {"max_consecutive_failures", "cooldown_seconds", "rate_limit_backoff_seconds"}
)
_SLOT_TUNABLE_FIELDS: frozenset[str] = frozenset(
    {"priority", "max_consecutive_failures", "cooldown_seconds", "rate_limit_backoff_seconds"}
)
_EVOLUTION_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)
_GIT_BRANCH_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z")

CommandRunner = Callable[[Sequence[str], Path], str]


@dataclass(frozen=True, slots=True)
class ReplaySample:
    root_attempt_id: AttemptId
    best_attempt_id: AttemptId
    baseline_score: float
    best_score: float
    score_gain: float
    winning_slot: SlotId
    winning_policy_params: Mapping[str, PolicyParamValue]


@dataclass(frozen=True, slots=True)
class HarnessProposal:
    proposal_id: str
    target_part: HarnessPart
    summary: str
    patch: Mapping[str, PolicyParamValue]
    estimated_gain: float


@dataclass(frozen=True, slots=True)
class ProbeOutcome:
    proposal_id: str
    target_part: HarnessPart
    golden_pass_rate: float
    holdout_pass_rate: float
    baseline_golden_rate: float
    baseline_holdout_rate: float
    passed_golden: bool
    passed_holdout: bool
    accepted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ComposedEvolutionPlan:
    accepted_proposals: tuple[HarnessProposal, ...]
    rejected_proposals: tuple[HarnessProposal, ...]
    probe_outcomes: tuple[ProbeOutcome, ...]
    touched_parts: tuple[HarnessPart, ...]
    composed_patch: Mapping[HarnessPart, Mapping[str, PolicyParamValue]]


@dataclass(frozen=True, slots=True)
class PatchFileChange:
    part: HarnessPart
    relative_path: str
    before_sha256: str | None
    after_sha256: str
    changed: bool
    applied_keys: tuple[str, ...]
    content: str


@dataclass(frozen=True, slots=True)
class EvolutionApplyResult:
    dry_run: bool
    plan_digest: str
    changes: tuple[PatchFileChange, ...]
    files_written: tuple[str, ...]
    branch_name: str
    commit_title: str
    pr_title: str
    pr_body: str


@dataclass(frozen=True, slots=True)
class EvolutionPrResult:
    dry_run: bool
    executed: bool
    branch_name: str
    base_branch: str
    commit_title: str
    pr_title: str
    pr_body: str
    commands: tuple[tuple[str, ...], ...]
    pr_url: str | None = None


def _require_rate(value: float, field: str) -> float:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ContractError(f"{field}: pass rate must be finite in [0.0, 1.0]")
    return float(value)


def _validate_policy_param_value(value: object, field: str) -> PolicyParamValue:
    if isinstance(value, bool | str | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{field}: float must be finite")
        return value
    raise ContractError(f"{field}: expected string, number, or boolean")


def _resolve_repo_relative(root: Path, rel_path: str) -> Path:
    if (
        not rel_path
        or rel_path.startswith("/")
        or "\\" in rel_path
        or (len(rel_path) >= 2 and rel_path[1] == ":")
    ):
        raise ContractError(f"path escapes repository root: {rel_path!r}")
    candidate = (root / rel_path).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ContractError(f"path escapes repository root: {rel_path!r}")
    return candidate


def _validate_git_branch_name(name: str, *, field: str) -> str:
    if (
        not isinstance(name, str)
        or _GIT_BRANCH_RE.fullmatch(name) is None
        or ".." in name
        or "//" in name
        or name.endswith("/")
        or name.endswith(".lock")
    ):
        raise ContractError(f"{field}: invalid git branch name {name!r}")
    return name


def _hash_harness_target(root: Path, candidate: Path) -> str:
    if not candidate.exists():
        return "missing"
    if candidate.is_file():
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    if candidate.is_dir():
        entries: list[list[str]] = []
        for child in sorted(candidate.rglob("*"), key=lambda item: item.as_posix()):
            resolved_child = child.resolve()
            if not resolved_child.is_relative_to(root):
                raise ContractError(f"path escapes repository root: {child!s}")
            if resolved_child.is_file():
                rel = resolved_child.relative_to(root).as_posix()
                digest = hashlib.sha256(resolved_child.read_bytes()).hexdigest()
                entries.append([rel, digest])
        encoded = json.dumps(entries, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    raise ContractError(f"unsupported harness target type: {candidate}")


def compute_harness_revisions(
    repo_root: Path,
    config: HarnessConfig,
) -> tuple[str, str]:
    """Compute deterministic (harness_revision, prompt_revision) hashes for Harness^2 parts."""
    resolved_root = repo_root.resolve()
    manifest: list[list[str]] = []
    prompt_revision = "missing"
    for part in sorted(config.parts, key=lambda item: item.value):
        rel_path = config.parts[part]
        candidate = _resolve_repo_relative(resolved_root, rel_path)
        digest = _hash_harness_target(resolved_root, candidate)
        manifest.append([part.value, rel_path, digest])
        if part is HarnessPart.INSTRUCTIONS:
            prompt_revision = digest[:12] if digest != "missing" else "missing"
    encoded = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    harness_revision = hashlib.sha256(encoded).hexdigest()[:12]
    return harness_revision, prompt_revision


def build_tunable_policy_params(
    policy: RouterPolicy | None = None,
    *,
    harness_config: HarnessConfig | None = None,
    repo_root: Path | None = None,
    extra_params: Mapping[str, PolicyParamValue] | None = None,
) -> dict[str, PolicyParamValue]:
    """Build validated tunable policy parameters for trajectory recording."""
    params: dict[str, PolicyParamValue] = {}
    if policy is not None:
        params["exploration_c"] = policy.exploration_c
    if harness_config is not None or repo_root is not None:
        if harness_config is None or repo_root is None:
            raise ContractError("harness_config and repo_root must be provided together")
        harness_rev, prompt_rev = compute_harness_revisions(repo_root, harness_config)
        params["harness_revision"] = harness_rev
        params["prompt_revision"] = prompt_rev
    if extra_params is not None:
        for key, raw_val in extra_params.items():
            if not isinstance(key, str) or not key.strip():
                raise ContractError("policy_params: keys must be non-empty strings")
            params[key] = _validate_policy_param_value(raw_val, f"policy_params.{key}")
    validate_public_hygiene(params, field="policy_params")
    return params


def dream_rsi_offline_replay(records: Sequence[TrajectoryRecord]) -> tuple[ReplaySample, ...]:
    """Replay scrubbed Dream-RSI attempt lineages offline to rank winning policy gains."""
    scrubbed = [rec for rec in records if rec.scrubbed]
    by_id: dict[AttemptId, TrajectoryRecord] = {rec.attempt_id: rec for rec in scrubbed}
    children_map: dict[AttemptId, list[TrajectoryRecord]] = {}
    roots: list[TrajectoryRecord] = []
    for rec in scrubbed:
        if rec.parent_attempt_id is None:
            roots.append(rec)
        else:
            children_map.setdefault(rec.parent_attempt_id, []).append(rec)

    samples: list[ReplaySample] = []
    for root in roots:
        if root.eval_score is None:
            continue
        subtree: list[TrajectoryRecord] = []
        queue: list[AttemptId] = [root.attempt_id]
        visited: set[AttemptId] = set()
        while queue:
            current_id = queue.pop(0)
            if current_id in visited:
                continue
            visited.add(current_id)
            current = by_id.get(current_id)
            if current is None:
                continue
            if current.eval_score is not None:
                subtree.append(current)
            for child in children_map.get(current_id, ()):
                if child.attempt_id not in visited:
                    queue.append(child.attempt_id)

        if not subtree:
            continue
        subtree.sort(
            key=lambda rec: (
                -(rec.eval_score if rec.eval_score is not None else -1.0),
                str(rec.attempt_id),
            )
        )
        best = subtree[0]
        assert best.eval_score is not None
        gain = round(best.eval_score - root.eval_score, 6)
        samples.append(
            ReplaySample(
                root_attempt_id=root.attempt_id,
                best_attempt_id=best.attempt_id,
                baseline_score=root.eval_score,
                best_score=best.eval_score,
                score_gain=gain,
                winning_slot=best.slot_id,
                winning_policy_params=MappingProxyType(dict(best.policy_params)),
            )
        )

    samples.sort(key=lambda item: (-item.score_gain, str(item.root_attempt_id)))
    return tuple(samples)


def _route_param_key(key: str) -> tuple[HarnessPart, str]:
    for part in HarnessPart:
        prefix = f"part_{part.value}_"
        if key.startswith(prefix) and len(key) > len(prefix):
            return part, key.removeprefix(prefix)
    return HarnessPart.ROUTING_POLICY, key


def propose_harness_mutations(
    replay_samples: Sequence[ReplaySample],
    *,
    allowed_parts: Sequence[HarnessPart] = tuple(HarnessPart),
) -> tuple[HarnessProposal, ...]:
    """Propose Harness^2 parameter mutations across allowed parts from positive replay gains."""
    allowed = frozenset(allowed_parts)
    proposals: list[HarnessProposal] = []
    for sample in replay_samples:
        if sample.score_gain <= 0.0:
            continue
        per_part: dict[HarnessPart, dict[str, PolicyParamValue]] = {}
        for raw_key, value in sample.winning_policy_params.items():
            if raw_key in NON_MUTATION_POLICY_PARAM_KEYS:
                continue
            target_part, param_name = _route_param_key(raw_key)
            if target_part not in allowed:
                continue
            if (
                target_part is HarnessPart.ROUTING_POLICY
                and param_name in NON_MUTATION_POLICY_PARAM_KEYS
            ):
                continue
            per_part.setdefault(target_part, {})[param_name] = value

        for part in sorted(per_part, key=lambda item: item.value):
            patch_dict = per_part[part]
            validate_public_hygiene(patch_dict, field=f"evolution.{part.value}")
            seed = f"{sample.root_attempt_id}|{sample.best_attempt_id}|{part.value}"
            digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
            proposals.append(
                HarnessProposal(
                    proposal_id=f"prop-{part.value}-{digest}",
                    target_part=part,
                    summary=(
                        f"{part.value}: apply {sample.best_attempt_id} "
                        f"(+{sample.score_gain:.3f} over {sample.root_attempt_id})"
                    ),
                    patch=MappingProxyType(dict(sorted(patch_dict.items()))),
                    estimated_gain=sample.score_gain,
                )
            )
    return tuple(proposals)


def probe_proposal(
    proposal: HarnessProposal,
    *,
    gate: EvolutionGateConfig,
    baseline_golden: float,
    baseline_holdout: float,
    candidate_golden: float,
    candidate_holdout: float,
) -> ProbeOutcome:
    """Evaluate a proposal against Golden and hidden Holdout pass-rate and regression gates."""
    base_g = _require_rate(baseline_golden, "baseline_golden")
    base_h = _require_rate(baseline_holdout, "baseline_holdout")
    cand_g = _require_rate(candidate_golden, "candidate_golden")
    cand_h = _require_rate(candidate_holdout, "candidate_holdout")

    passed_golden = (
        cand_g >= gate.golden_min_pass_rate
        and (base_g - cand_g) <= gate.max_regression_delta
    )
    passed_holdout = (
        cand_h >= gate.holdout_min_pass_rate
        and (base_h - cand_h) <= gate.max_regression_delta
    )
    accepted = passed_golden and passed_holdout
    if accepted:
        reason = "accepted"
    elif not passed_golden and not passed_holdout:
        reason = "golden-and-holdout-failed"
    elif not passed_golden:
        reason = "golden-gate-failed"
    else:
        reason = "holdout-gate-failed"

    return ProbeOutcome(
        proposal_id=proposal.proposal_id,
        target_part=proposal.target_part,
        golden_pass_rate=cand_g,
        holdout_pass_rate=cand_h,
        baseline_golden_rate=base_g,
        baseline_holdout_rate=base_h,
        passed_golden=passed_golden,
        passed_holdout=passed_holdout,
        accepted=accepted,
        reason=reason,
    )


def compose_evolution(
    proposals: Sequence[HarnessProposal],
    outcomes: Sequence[ProbeOutcome],
) -> ComposedEvolutionPlan:
    """Compose accepted proposals per harness part with deterministic conflict resolution."""
    by_id: dict[str, ProbeOutcome] = {}
    for outcome in outcomes:
        if outcome.proposal_id in by_id:
            raise ContractError(f"duplicate probe outcome for {outcome.proposal_id!r}")
        by_id[outcome.proposal_id] = outcome

    accepted: list[HarnessProposal] = []
    rejected: list[HarnessProposal] = []
    for proposal in proposals:
        matched = by_id.get(proposal.proposal_id)
        if matched is None:
            raise ContractError(f"missing probe outcome for {proposal.proposal_id!r}")
        if matched.accepted:
            accepted.append(proposal)
        else:
            rejected.append(proposal)

    prioritized = sorted(accepted, key=lambda prop: (-prop.estimated_gain, prop.proposal_id))
    composed: dict[HarnessPart, dict[str, PolicyParamValue]] = {}
    for prop in prioritized:
        part_patch = composed.setdefault(prop.target_part, {})
        for key, value in prop.patch.items():
            if key not in part_patch:
                part_patch[key] = value

    frozen_composed = MappingProxyType(
        {
            part: MappingProxyType(dict(sorted(composed[part].items())))
            for part in sorted(composed, key=lambda item: item.value)
        }
    )
    touched = tuple(sorted(composed, key=lambda item: item.value))
    return ComposedEvolutionPlan(
        accepted_proposals=tuple(accepted),
        rejected_proposals=tuple(rejected),
        probe_outcomes=tuple(outcomes),
        touched_parts=touched,
        composed_patch=frozen_composed,
    )


def run_weekly_evolution(
    records: Sequence[TrajectoryRecord],
    config: HarnessConfig,
    *,
    probe_fn: Callable[[HarnessProposal], tuple[float, float]],
    baseline_golden: float,
    baseline_holdout: float,
) -> ComposedEvolutionPlan:
    """Execute Dream-RSI replay and Propose-Probe-Compose across configured harness parts."""
    samples = dream_rsi_offline_replay(records)
    proposals = propose_harness_mutations(samples, allowed_parts=tuple(config.parts.keys()))
    outcomes: list[ProbeOutcome] = []
    for proposal in proposals:
        cand_golden, cand_holdout = probe_fn(proposal)
        outcomes.append(
            probe_proposal(
                proposal,
                gate=config.evolution,
                baseline_golden=baseline_golden,
                baseline_holdout=baseline_holdout,
                candidate_golden=cand_golden,
                candidate_holdout=cand_holdout,
            )
        )
    return compose_evolution(proposals, outcomes)


def _apply_router_policy_patch(
    target_path: Path,
    patch: Mapping[str, PolicyParamValue],
) -> str:
    if not target_path.exists():
        raise ContractError(f"routing_policy: target file does not exist: {target_path}")
    if target_path.is_dir():
        raise ContractError(f"routing_policy: expected file, found directory: {target_path}")
    policy = parse_router_policy(parse_json_file(target_path))
    policy_id = str(policy.policy_id)
    exploration_c = policy.exploration_c
    slots_list: list[dict[str, object]] = [
        {
            "slot_id": str(slot.slot_id),
            "priority": slot.priority,
            "max_consecutive_failures": slot.max_consecutive_failures,
            "cooldown_seconds": slot.cooldown_seconds,
            "rate_limit_backoff_seconds": slot.rate_limit_backoff_seconds,
        }
        for slot in policy.slots
    ]
    slots_by_id: dict[str, dict[str, object]] = {
        str(slot.slot_id): slots_list[idx] for idx, slot in enumerate(policy.slots)
    }
    fallback_order: list[str] = [str(slot_id) for slot_id in policy.fallback_order]

    for key, value in sorted(patch.items()):
        if key == "exploration_c":
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ContractError("routing_policy.exploration_c: expected finite number >= 0")
            num = float(value)
            if not math.isfinite(num) or num < 0.0:
                raise ContractError("routing_policy.exploration_c: expected finite number >= 0")
            exploration_c = num
        elif key == "policy_id":
            if not isinstance(value, str) or not value.strip():
                raise ContractError("routing_policy.policy_id: expected non-empty string")
            policy_id = value
        elif key == "fallback_order":
            if not isinstance(value, str) or not value.strip():
                raise ContractError(
                    "routing_policy.fallback_order: expected comma-separated slot IDs"
                )
            items = [item.strip() for item in value.split(",") if item.strip()]
            if not items:
                raise ContractError("routing_policy.fallback_order: expected at least one slot ID")
            fallback_order = items
        elif key in _SLOT_INT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContractError(f"routing_policy.{key}: expected integer")
            for slot_dict in slots_list:
                slot_dict[key] = value
        elif key.startswith("slot."):
            parts = key.split(".")
            if len(parts) != 3:
                raise ContractError(f"routing_policy.{key}: expected 'slot.<slot_id>.<field>'")
            _, slot_name, field_name = parts
            if field_name not in _SLOT_TUNABLE_FIELDS:
                raise ContractError(
                    f"routing_policy.{key}: unsupported slot field {field_name!r}"
                )
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContractError(f"routing_policy.{key}: expected integer")
            slot_target = slots_by_id.get(slot_name)
            if slot_target is None:
                raise ContractError(f"routing_policy.{key}: unknown slot_id {slot_name!r}")
            slot_target[field_name] = value
        else:
            raise ContractError(f"routing_policy: unsupported tunable parameter {key!r}")

    candidate: dict[str, object] = {
        "schema_version": policy.schema_version,
        "policy_id": policy_id,
        "exploration_c": exploration_c,
        "slots": slots_list,
        "fallback_order": fallback_order,
    }
    validate_public_hygiene(candidate, field="evolution.apply.routing_policy")
    validated = parse_router_policy(candidate)
    return json.dumps(router_policy_to_dict(validated), indent=2) + "\n"


def _apply_json_part_patch(
    target_path: Path,
    patch: Mapping[str, PolicyParamValue],
    *,
    part: HarnessPart,
) -> str:
    if target_path.exists():
        if target_path.is_dir():
            raise ContractError(f"{part.value}: expected file, found directory: {target_path}")
        existing: dict[str, object] = parse_json_file(target_path)
    else:
        existing = {}
    updated: dict[str, object] = dict(existing)
    for key, value in sorted(patch.items()):
        updated[key] = value
    validate_public_hygiene(updated, field=f"evolution.apply.{part.value}")
    return json.dumps(updated, indent=2, sort_keys=True) + "\n"


def _render_evolution_markdown_block(
    part: HarnessPart,
    params: Mapping[str, PolicyParamValue],
) -> str:
    body = json.dumps(dict(sorted(params.items())), indent=2, sort_keys=True)
    return "\n".join(
        [
            EVOLUTION_BLOCK_START,
            f"### Open-Conductor Evolved Parameters ({part.value})",
            "",
            "```json",
            body,
            "```",
            EVOLUTION_BLOCK_END,
        ]
    )


def _apply_markdown_part_patch(
    target_path: Path,
    patch: Mapping[str, PolicyParamValue],
    *,
    part: HarnessPart,
) -> str:
    if target_path.exists() and target_path.is_dir():
        raise ContractError(f"{part.value}: expected file, found directory: {target_path}")
    existing_text = target_path.read_text(encoding="utf-8") if target_path.exists() else None
    if existing_text is None:
        merged = dict(sorted(patch.items()))
        validate_public_hygiene(merged, field=f"evolution.apply.{part.value}")
        return _render_evolution_markdown_block(part, merged) + "\n"

    start_count = existing_text.count(EVOLUTION_BLOCK_START)
    end_count = existing_text.count(EVOLUTION_BLOCK_END)
    if start_count == 0 and end_count == 0:
        merged = dict(sorted(patch.items()))
        validate_public_hygiene(merged, field=f"evolution.apply.{part.value}")
        block = _render_evolution_markdown_block(part, merged)
        if not existing_text.strip():
            return block + "\n"
        return f"{existing_text.rstrip()}\n\n{block}\n"

    if start_count != 1 or end_count != 1:
        raise ContractError(f"{part.value}: malformed open-conductor evolution block")
    start_idx = existing_text.find(EVOLUTION_BLOCK_START)
    end_idx = existing_text.find(EVOLUTION_BLOCK_END)
    if end_idx <= start_idx:
        raise ContractError(f"{part.value}: malformed open-conductor evolution block")

    inner = existing_text[start_idx + len(EVOLUTION_BLOCK_START) : end_idx]
    fence_match = _EVOLUTION_JSON_FENCE_RE.search(inner)
    if fence_match is None:
        raise ContractError(f"{part.value}: missing JSON payload in evolution block")
    try:
        loaded: object = json.loads(fence_match.group(1))
    except json.JSONDecodeError as exc:
        raise ContractError(
            f"{part.value}: invalid JSON in evolution block: {exc.msg}"
        ) from exc
    if not isinstance(loaded, Mapping):
        raise ContractError(f"{part.value}: evolution block JSON must be an object")

    merged_existing: dict[str, PolicyParamValue] = {}
    for raw_k, raw_v in loaded.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ContractError(f"{part.value}: evolution block keys must be non-empty strings")
        merged_existing[raw_k] = _validate_policy_param_value(raw_v, f"{part.value}.{raw_k}")
    for key, value in sorted(patch.items()):
        merged_existing[key] = value
    validate_public_hygiene(merged_existing, field=f"evolution.apply.{part.value}")

    block = _render_evolution_markdown_block(part, merged_existing)
    updated_text = (
        existing_text[:start_idx] + block + existing_text[end_idx + len(EVOLUTION_BLOCK_END) :]
    )
    if not updated_text.endswith("\n"):
        updated_text += "\n"
    return updated_text


def _build_pr_body(
    plan: ComposedEvolutionPlan,
    plan_digest: str,
    changes: Sequence[PatchFileChange],
) -> str:
    lines: list[str] = [
        "## Dream-RSI Weekly Evolution Patch",
        "",
        f"- Plan digest: `{plan_digest}`",
        f"- Accepted proposals: {len(plan.accepted_proposals)}",
        f"- Rejected proposals: {len(plan.rejected_proposals)}",
        "",
        "### Applied Files",
    ]
    changed_only = [item for item in changes if item.changed]
    if changed_only:
        for item in changed_only:
            keys_str = ", ".join(item.applied_keys)
            lines.append(f"- `{item.relative_path}` ({item.part.value}): `{keys_str}`")
    else:
        lines.append("- (no file changes)")
    lines.extend(["", "### Gate Outcomes"])
    if plan.probe_outcomes:
        for outcome in plan.probe_outcomes:
            status = "accepted" if outcome.accepted else f"rejected ({outcome.reason})"
            lines.append(
                f"- `{outcome.proposal_id}` ({outcome.target_part.value}): "
                f"golden={outcome.golden_pass_rate:.3f} "
                f"holdout={outcome.holdout_pass_rate:.3f} [{status}]"
            )
    else:
        lines.append("- (no proposals evaluated)")
    return "\n".join(lines) + "\n"


def apply_evolution_plan(
    plan: ComposedEvolutionPlan,
    config: HarnessConfig,
    repo_root: Path,
    *,
    router_policy_path: Path | None = None,
    dry_run: bool = False,
) -> EvolutionApplyResult:
    """Apply accepted Golden/Holdout-gated patches to Harness^2 files and router_policy.json."""
    if not repo_root.exists() or not repo_root.is_dir():
        raise ContractError(f"repo_root must be an existing directory: {repo_root}")
    resolved_root = repo_root.resolve()
    for rel in config.parts.values():
        _resolve_repo_relative(resolved_root, rel)

    for part in sorted(plan.composed_patch, key=lambda item: item.value):
        validate_public_hygiene(plan.composed_patch[part], field=f"evolution.apply.{part.value}")

    digest_payload = {
        "accepted_proposals": [prop.proposal_id for prop in plan.accepted_proposals],
        "composed_patch": {
            part.value: dict(sorted(plan.composed_patch[part].items()))
            for part in sorted(plan.composed_patch, key=lambda item: item.value)
        },
    }
    encoded_plan = json.dumps(
        digest_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    plan_digest = hashlib.sha256(encoded_plan).hexdigest()[:12]
    branch_name = f"evolution/weekly-{plan_digest}"
    commit_title = f"chore(evolution): apply gated weekly patch {plan_digest}"
    pr_title = f"chore(evolution): weekly Harness^2 patch ({plan_digest})"

    planned_writes: list[tuple[Path, PatchFileChange]] = []
    for part in sorted(plan.composed_patch, key=lambda item: item.value):
        patch = plan.composed_patch[part]
        if not patch:
            continue
        if part is HarnessPart.ROUTING_POLICY:
            if router_policy_path is not None:
                target_path = router_policy_path.resolve()
                rel_label = (
                    target_path.relative_to(resolved_root).as_posix()
                    if target_path.is_relative_to(resolved_root)
                    else target_path.as_posix()
                )
            else:
                target_path = _resolve_repo_relative(
                    resolved_root, config.parts[HarnessPart.ROUTING_POLICY]
                )
                rel_label = target_path.relative_to(resolved_root).as_posix()
            rendered = _apply_router_policy_patch(target_path, patch)
        else:
            rel = config.parts[part]
            base_target = _resolve_repo_relative(resolved_root, rel)
            if base_target.is_dir() or not base_target.suffix:
                target_path = _resolve_repo_relative(
                    resolved_root, f"{rel.rstrip('/')}/evolution_params.json"
                )
                rel_label = target_path.relative_to(resolved_root).as_posix()
                rendered = _apply_json_part_patch(target_path, patch, part=part)
            elif base_target.suffix.lower() == ".json":
                target_path = base_target
                rel_label = target_path.relative_to(resolved_root).as_posix()
                rendered = _apply_json_part_patch(target_path, patch, part=part)
            else:
                target_path = base_target
                rel_label = target_path.relative_to(resolved_root).as_posix()
                rendered = _apply_markdown_part_patch(target_path, patch, part=part)

        validate_public_hygiene(rendered, field=f"evolution.apply.{part.value}")
        before_text = target_path.read_text(encoding="utf-8") if target_path.exists() else None
        before_sha = (
            hashlib.sha256(before_text.encode("utf-8")).hexdigest()
            if before_text is not None
            else None
        )
        after_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        planned_writes.append(
            (
                target_path,
                PatchFileChange(
                    part=part,
                    relative_path=rel_label,
                    before_sha256=before_sha,
                    after_sha256=after_sha,
                    changed=before_text != rendered,
                    applied_keys=tuple(sorted(patch.keys())),
                    content=rendered,
                ),
            )
        )

    changes = tuple(change for _, change in planned_writes)
    pr_body = _build_pr_body(plan, plan_digest, changes)
    validate_public_hygiene((pr_title, pr_body), field="evolution.pr")

    files_written: list[str] = []
    if not dry_run:
        for target_path, change in planned_writes:
            if change.changed:
                write_text_atomic(target_path, change.content)
                files_written.append(change.relative_path)

    return EvolutionApplyResult(
        dry_run=dry_run,
        plan_digest=plan_digest,
        changes=changes,
        files_written=tuple(files_written),
        branch_name=branch_name,
        commit_title=commit_title,
        pr_title=pr_title,
        pr_body=pr_body,
    )


def _default_command_runner(cmd: Sequence[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        safe_err, _ = scrub_text(str(exc), field="evolution.pr.exec")
        raise ContractError(f"command {cmd[0]!r} failed to start: {safe_err}") from exc
    if proc.returncode != 0:
        raw_detail = (proc.stderr or proc.stdout).strip()
        safe_detail, _ = scrub_text(raw_detail, field="evolution.pr.stderr")
        raise ContractError(
            f"command {' '.join(cmd[:2])!r} failed (exit {proc.returncode}): {safe_detail}"
        )
    return proc.stdout


def create_evolution_pr(
    apply_result: EvolutionApplyResult,
    repo_root: Path,
    *,
    base_branch: str = "main",
    dry_run: bool = False,
    runner: CommandRunner | None = None,
) -> EvolutionPrResult:
    """Create or plan a deterministic git branch, commit, push, and PR for evolution patches."""
    if not repo_root.exists() or not repo_root.is_dir():
        raise ContractError(f"repo_root must be an existing directory: {repo_root}")
    resolved_root = repo_root.resolve()
    valid_base = _validate_git_branch_name(base_branch, field="base_branch")
    valid_branch = _validate_git_branch_name(apply_result.branch_name, field="branch_name")

    changed_files = tuple(
        change.relative_path for change in apply_result.changes if change.changed
    )
    if not changed_files:
        return EvolutionPrResult(
            dry_run=dry_run,
            executed=False,
            branch_name=valid_branch,
            base_branch=valid_base,
            commit_title=apply_result.commit_title,
            pr_title=apply_result.pr_title,
            pr_body=apply_result.pr_body,
            commands=(),
            pr_url=None,
        )

    for rel_path in changed_files:
        _resolve_repo_relative(resolved_root, rel_path)

    commands: tuple[tuple[str, ...], ...] = (
        ("git", "checkout", "-B", valid_branch),
        ("git", "add", "--", *changed_files),
        ("git", "commit", "-m", apply_result.commit_title),
        ("git", "push", "-u", "origin", valid_branch),
        (
            "gh",
            "pr",
            "create",
            "--base",
            valid_base,
            "--head",
            valid_branch,
            "--title",
            apply_result.pr_title,
            "--body",
            apply_result.pr_body,
        ),
    )
    if dry_run:
        return EvolutionPrResult(
            dry_run=True,
            executed=False,
            branch_name=valid_branch,
            base_branch=valid_base,
            commit_title=apply_result.commit_title,
            pr_title=apply_result.pr_title,
            pr_body=apply_result.pr_body,
            commands=commands,
            pr_url=None,
        )

    if apply_result.dry_run:
        raise ContractError("cannot execute evolution PR creation from a dry-run apply result")

    effective_runner = runner if runner is not None else _default_command_runner
    last_stdout = ""
    for cmd in commands:
        last_stdout = effective_runner(cmd, resolved_root)
    lines = [line.strip() for line in last_stdout.splitlines() if line.strip()]
    pr_url = lines[-1] if lines else None
    return EvolutionPrResult(
        dry_run=False,
        executed=True,
        branch_name=valid_branch,
        base_branch=valid_base,
        commit_title=apply_result.commit_title,
        pr_title=apply_result.pr_title,
        pr_body=apply_result.pr_body,
        commands=commands,
        pr_url=pr_url,
    )
