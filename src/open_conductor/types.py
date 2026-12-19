from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import NewType

AttemptId = NewType("AttemptId", str)
RunId = NewType("RunId", str)
TaskKey = NewType("TaskKey", str)
SlotId = NewType("SlotId", str)
PolicyId = NewType("PolicyId", str)
AdapterId = NewType("AdapterId", str)

PolicyParamValue = str | int | float | bool


def _empty_options() -> Mapping[str, PolicyParamValue]:
    return MappingProxyType({})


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


class AdapterAuthMode(StrEnum):
    OAUTH_SUBSCRIPTION = "oauth_subscription"
    API_KEY = "api_key"
    OPENAI_COMPAT = "openai_compat"
    LOCAL_PROCESS = "local_process"
    NONE = "none"


class AdapterCapability(StrEnum):
    STREAMING = "streaming"
    SESSION_RESUME = "session_resume"
    MODEL_HOTSWAP = "model_hotswap"
    TOOL_CALLS = "tool_calls"
    REASONING = "reasoning"
    BLOB_ATTACHMENTS = "blob_attachments"
    OPENAI_COMPAT = "openai_compat"


class AdapterHealthStatus(StrEnum):
    READY = "ready"
    DISABLED = "disabled"
    OPTIONAL_UNLOADED = "optional_unloaded"
    MISSING_ENV = "missing_env"
    UNKNOWN_ADAPTER = "unknown_adapter"


@dataclass(frozen=True, slots=True)
class LocalSlotBinding:
    endpoint_ref: str
    model_ref: str
    api_key_env: str | None
    adapter: str
    enabled: bool = True
    harness_name: str | None = None
    plugin_ref: str | None = None
    factory_image: str | None = None
    factory_adapter: tuple[str, ...] = ()
    factory_keeper: tuple[str, ...] = ()
    options: Mapping[str, PolicyParamValue] = field(default_factory=_empty_options)


@dataclass(frozen=True, slots=True)
class AdapterPluginManifest:
    schema_version: str
    adapter_id: AdapterId
    harness_family: str
    protocol_version: int
    auth_mode: AdapterAuthMode
    optional_separate: bool
    capabilities: tuple[AdapterCapability, ...]
    entry_point: str
    default_harness_name: str | None = None
    default_adapter_cmd: tuple[str, ...] = ()
    default_keeper_cmd: tuple[str, ...] = ()
    required_env_vars: tuple[str, ...] = ()
    description: str | None = None


@dataclass(frozen=True, slots=True)
class OverlayConfig:
    schema_version: str
    overlay_id: str
    slots: Mapping[SlotId, LocalSlotBinding]
