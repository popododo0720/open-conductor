from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from open_conductor.contracts import validate_public_hygiene
from open_conductor.types import AttemptId, ContractError, SlotId, TaskKey, TrajectoryRecord
from open_conductor.vault import TraceObserver


class CanaryStage(StrEnum):
    IDLE = "idle"
    RENDERED = "rendered"
    CANARY = "canary"
    PROMOTED = "promoted"
    ROLLED_BACK = "rolled_back"


@dataclass(frozen=True, slots=True)
class DeltaFilterConfig:
    min_score_delta: float = 0.05
    min_examples: int = 10
    require_triple_filter: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_score_delta) or self.min_score_delta < 0.0:
            raise ContractError("min_score_delta must be finite and >= 0.0")
        if self.min_examples < 1:
            raise ContractError("min_examples must be >= 1")


@dataclass(frozen=True, slots=True)
class RenderedExample:
    prompt_attempt_id: AttemptId
    chosen_attempt_id: AttemptId
    slot_id: SlotId
    task_key: TaskKey
    score_delta: float
    target_eval_score: float


@dataclass(frozen=True, slots=True)
class DistillationManifest:
    candidate_id: str
    base_slot: SlotId
    artifact_ref: str
    example_count: int
    mean_score_delta: float
    delta_passed: bool
    examples: tuple[RenderedExample, ...]


def render_delta_filtered_examples(
    records: Sequence[TrajectoryRecord],
    *,
    config: DeltaFilterConfig,
) -> tuple[RenderedExample, ...]:
    """Render positive-delta training examples from scrubbed parent-child attempt pairs."""
    scrubbed = [rec for rec in records if rec.scrubbed]
    by_id: dict[AttemptId, TrajectoryRecord] = {rec.attempt_id: rec for rec in scrubbed}
    rendered: list[RenderedExample] = []

    for child in scrubbed:
        if child.parent_attempt_id is None:
            continue
        if config.require_triple_filter and not child.passes_triple_filter():
            continue
        parent = by_id.get(child.parent_attempt_id)
        if parent is None or parent.eval_score is None or child.eval_score is None:
            continue
        delta = round(child.eval_score - parent.eval_score, 6)
        if delta < config.min_score_delta:
            continue
        rendered.append(
            RenderedExample(
                prompt_attempt_id=parent.attempt_id,
                chosen_attempt_id=child.attempt_id,
                slot_id=child.slot_id,
                task_key=child.task_key,
                score_delta=delta,
                target_eval_score=child.eval_score,
            )
        )

    rendered.sort(key=lambda item: (-item.score_delta, str(item.chosen_attempt_id)))
    return tuple(rendered)


def build_distillation_manifest(
    *,
    candidate_id: str,
    base_slot: SlotId,
    artifact_ref: str,
    records: Sequence[TrajectoryRecord],
    config: DeltaFilterConfig,
) -> DistillationManifest:
    """Build a code-only distillation manifest gated by delta-filter example count."""
    if not candidate_id.strip():
        raise ContractError("candidate_id must be a non-empty string")
    if not artifact_ref.strip():
        raise ContractError("artifact_ref must be a non-empty string")
    validate_public_hygiene(artifact_ref, field="distillation.artifact_ref")

    examples = render_delta_filtered_examples(records, config=config)
    mean_delta = (
        round(sum(item.score_delta for item in examples) / len(examples), 6)
        if examples
        else 0.0
    )
    return DistillationManifest(
        candidate_id=candidate_id,
        base_slot=base_slot,
        artifact_ref=artifact_ref,
        example_count=len(examples),
        mean_score_delta=mean_delta,
        delta_passed=len(examples) >= config.min_examples,
        examples=examples,
    )


class CanaryController:
    def __init__(
        self,
        *,
        min_canary_samples: int = 2,
        max_error_count: int = 1,
        trace_observer: TraceObserver | None = None,
    ) -> None:
        if min_canary_samples < 1:
            raise ContractError("min_canary_samples must be >= 1")
        if max_error_count < 0:
            raise ContractError("max_error_count must be >= 0")
        self._min_canary_samples = min_canary_samples
        self._max_error_count = max_error_count
        self._trace_observer = trace_observer

        self._stage = CanaryStage.IDLE
        self._active_candidate = "base"
        self._canary_candidate = "none"
        self._canary_traffic = 0
        self._samples = 0
        self._errors = 0
        self._delta_passed = False

        if self._trace_observer is not None:
            self._trace_observer({"state": self._snapshot_state()})

    @property
    def stage(self) -> CanaryStage:
        return self._stage

    @property
    def active_candidate(self) -> str:
        return self._active_candidate

    @property
    def canary_candidate(self) -> str:
        return self._canary_candidate

    @property
    def canary_traffic(self) -> int:
        return self._canary_traffic

    @property
    def samples(self) -> int:
        return self._samples

    @property
    def errors(self) -> int:
        return self._errors

    def _snapshot_state(self) -> dict[str, object]:
        return {
            "stage": self._stage.value,
            "activeCandidate": self._active_candidate,
            "canaryCandidate": self._canary_candidate,
            "canaryTraffic": self._canary_traffic,
            "samples": self._samples,
            "errors": self._errors,
            "deltaPassed": self._delta_passed,
        }

    def _emit_action(self, action: str, params: Sequence[object] = ()) -> None:
        if self._trace_observer is None:
            return
        payload: dict[str, object] = {
            "action": action,
            "state": self._snapshot_state(),
        }
        if params:
            payload["params"] = list(params)
        self._trace_observer(payload)

    def render(self, manifest: DistillationManifest) -> CanaryStage:
        if self._stage not in (CanaryStage.IDLE, CanaryStage.PROMOTED, CanaryStage.ROLLED_BACK):
            raise ContractError(f"cannot render candidate from stage {self._stage.value!r}")
        self._stage = CanaryStage.RENDERED
        self._canary_candidate = manifest.candidate_id
        self._canary_traffic = 0
        self._samples = 0
        self._errors = 0
        self._delta_passed = manifest.delta_passed
        self._emit_action("RenderCandidate", (manifest.candidate_id, manifest.delta_passed))
        return self._stage

    def start_canary(self) -> CanaryStage:
        if self._stage is not CanaryStage.RENDERED or not self._delta_passed:
            raise ContractError("canary requires a delta-passed rendered candidate")
        self._stage = CanaryStage.CANARY
        self._canary_traffic = 10
        self._samples = 0
        self._errors = 0
        self._emit_action("StartCanary")
        return self._stage

    def discard_rendered(self) -> CanaryStage:
        if self._stage is not CanaryStage.RENDERED or self._delta_passed:
            raise ContractError("discard_rendered requires a delta-failed rendered candidate")
        self._stage = CanaryStage.IDLE
        self._canary_candidate = "none"
        self._canary_traffic = 0
        self._emit_action("DiscardRendered")
        return self._stage

    def record_canary_outcome(self, *, ok: bool) -> CanaryStage:
        if self._stage is not CanaryStage.CANARY:
            raise ContractError("cannot record canary outcome outside canary stage")
        self._samples = min(self._min_canary_samples, self._samples + 1)
        if ok:
            self._emit_action("RecordCanarySuccess")
            return self._stage
        self._errors = min(self._max_error_count + 1, self._errors + 1)
        self._emit_action("RecordCanaryError")
        if self._errors > self._max_error_count:
            return self.rollback()
        return self._stage

    def rollback(self) -> CanaryStage:
        if self._stage is not CanaryStage.CANARY or self._errors <= self._max_error_count:
            raise ContractError("rollback requires canary stage with error budget breached")
        self._stage = CanaryStage.ROLLED_BACK
        self._canary_candidate = "none"
        self._canary_traffic = 0
        self._emit_action("Rollback")
        return self._stage

    def promote(self) -> CanaryStage:
        if (
            self._stage is not CanaryStage.CANARY
            or not self._delta_passed
            or self._samples < self._min_canary_samples
            or self._errors > self._max_error_count
        ):
            raise ContractError("promote requires healthy canary meeting minimum sample count")
        self._stage = CanaryStage.PROMOTED
        self._active_candidate = self._canary_candidate
        self._canary_candidate = "none"
        self._canary_traffic = 100
        self._emit_action("Promote")
        return self._stage
