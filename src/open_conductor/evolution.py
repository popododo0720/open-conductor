from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from open_conductor.contracts import validate_public_hygiene
from open_conductor.types import (
    AttemptId,
    ContractError,
    EvolutionGateConfig,
    HarnessConfig,
    HarnessPart,
    PolicyParamValue,
    SlotId,
    TrajectoryRecord,
)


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


def _require_rate(value: float, field: str) -> float:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ContractError(f"{field}: pass rate must be finite in [0.0, 1.0]")
    return float(value)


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
            target_part, param_name = _route_param_key(raw_key)
            if target_part not in allowed:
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
