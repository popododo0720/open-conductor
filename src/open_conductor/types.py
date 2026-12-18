from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import NewType

AttemptId = NewType("AttemptId", str)
RunId = NewType("RunId", str)
TaskKey = NewType("TaskKey", str)
SlotId = NewType("SlotId", str)
PolicyId = NewType("PolicyId", str)

PolicyParamValue = str | int | float | bool


class ContractError(ValueError):
    """Raised when an external payload or config violates a contract boundary."""


class Outcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


class StepKind(StrEnum):
    PLAN = "plan"
    TOOL = "tool"
    EDIT = "edit"
    VERIFY = "verify"
    REVIEW = "review"


class HarnessPart(StrEnum):
    INSTRUCTIONS = "instructions"
    SKILLS = "skills"
    TOOLS = "tools"
    HOOKS = "hooks"
    EVAL_GATES = "eval_gates"
    ROUTING_POLICY = "routing_policy"
    PITFALLS = "pitfalls"
    RUNBOOK = "runbook"


@dataclass(frozen=True, slots=True)
class TrajectoryStep:
    step_index: int
    kind: StepKind
    ok: bool
    latency_ms: int
    token_count: int


@dataclass(frozen=True, slots=True)
class TrajectoryRecord:
    schema_version: str
    attempt_id: AttemptId
    parent_attempt_id: AttemptId | None
    run_id: RunId
    task_key: TaskKey
    slot_id: SlotId
    policy_id: PolicyId
    policy_params: Mapping[str, PolicyParamValue]
    eval_score: float | None
    sealed_eval_passed: bool
    pr_merged: bool
    incident_free_24h: bool
    scrubbed: bool
    outcome: Outcome
    created_at: datetime
    steps: tuple[TrajectoryStep, ...]

    def passes_triple_filter(self) -> bool:
        """Return whether the record satisfies scrubbing, success, and all 3x promotion gates."""
        return (
            self.scrubbed
            and self.outcome is Outcome.SUCCESS
            and self.sealed_eval_passed
            and self.pr_merged
            and self.incident_free_24h
        )


@dataclass(frozen=True, slots=True)
class SlotSpec:
    slot_id: SlotId
    priority: int
    max_consecutive_failures: int
    cooldown_seconds: int
    rate_limit_backoff_seconds: int


@dataclass(frozen=True, slots=True)
class RouterPolicy:
    schema_version: str
    policy_id: PolicyId
    exploration_c: float
    slots: tuple[SlotSpec, ...]
    fallback_order: tuple[SlotId, ...]


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    prune_after_days: int
    pitfalls_file: str
    runbook_file: str


@dataclass(frozen=True, slots=True)
class EvolutionGateConfig:
    golden_min_pass_rate: float
    holdout_min_pass_rate: float
    max_regression_delta: float


@dataclass(frozen=True, slots=True)
class HarnessConfig:
    schema_version: str
    parts: Mapping[HarnessPart, str]
    compaction: CompactionConfig
    evolution: EvolutionGateConfig


@dataclass(frozen=True, slots=True)
class LocalSlotBinding:
    endpoint_ref: str
    model_ref: str
    api_key_env: str | None
    adapter: str


@dataclass(frozen=True, slots=True)
class OverlayConfig:
    schema_version: str
    overlay_id: str
    slots: Mapping[SlotId, LocalSlotBinding]
