from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from open_conductor.types import (
    ContractError,
    Outcome,
    RouterPolicy,
    SlotId,
    SlotSpec,
    TrajectoryRecord,
)
from open_conductor.vault import TraceObserver


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class SlotStats:
    slot_id: SlotId
    pulls: int
    reward_sum: float
    consecutive_failures: int
    circuit: CircuitState
    blocked_until: datetime | None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    slot_id: SlotId
    ucb_score: float
    used_fallback: bool
    reason: str


class NoAvailableSlotError(ContractError):
    """Raised when every configured routing slot is open or in backoff."""


def _require_aware_datetime(value: datetime, field: str) -> None:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ContractError(f"{field}: datetime must include timezone offset")


def compute_ucb1_score(
    *,
    reward_sum: float,
    pulls: int,
    total_pulls: int,
    exploration_c: float,
) -> float:
    """Compute UCB1 score for an abstract slot, returning +inf for unpulled slots."""
    if pulls < 0 or total_pulls < 0:
        raise ContractError("pulls and total_pulls must be non-negative")
    if not math.isfinite(reward_sum) or not math.isfinite(exploration_c) or exploration_c < 0.0:
        raise ContractError("reward_sum must be finite and exploration_c must be >= 0")
    if pulls == 0:
        return math.inf
    effective_total = max(total_pulls, pulls, 1)
    mean_reward = reward_sum / pulls
    return mean_reward + exploration_c * math.sqrt(math.log(effective_total) / pulls)


@dataclass(slots=True)
class _SlotRuntime:
    spec: SlotSpec
    pulls: int = 0
    reward_sum: float = 0.0
    consecutive_failures: int = 0
    circuit: CircuitState = CircuitState.CLOSED
    blocked_until: datetime | None = None
    blocked_tick: int = 0


class UCB1Router:
    def __init__(
        self,
        policy: RouterPolicy,
        *,
        start_time: datetime | None = None,
        tick_seconds: int = 30,
        trace_observer: TraceObserver | None = None,
    ) -> None:
        if start_time is not None:
            _require_aware_datetime(start_time, "start_time")
        if tick_seconds < 1:
            raise ContractError("tick_seconds must be >= 1")
        self._policy = policy
        self._start_time = start_time
        self._tick_seconds = tick_seconds
        self._trace_observer = trace_observer
        self._init_emitted = False
        self._clock = 0
        self._last_selected = "none"
        self._fallback_rank = {
            slot_id: idx for idx, slot_id in enumerate(policy.fallback_order)
        }
        self._states: dict[SlotId, _SlotRuntime] = {
            spec.slot_id: _SlotRuntime(spec=spec) for spec in policy.slots
        }

    def _snapshot_trace_state(self) -> dict[str, object]:
        return {
            "circuit": {
                str(sid): rt.circuit.value for sid, rt in self._states.items()
            },
            "failures": {
                str(sid): rt.consecutive_failures for sid, rt in self._states.items()
            },
            "blockedUntil": {
                str(sid): rt.blocked_tick for sid, rt in self._states.items()
            },
            "lastSelected": self._last_selected,
            "clock": self._clock,
        }

    def _emit_init_if_needed(self) -> None:
        if self._trace_observer is not None and not self._init_emitted:
            self._trace_observer({"state": self._snapshot_trace_state()})
            self._init_emitted = True

    def _emit_action(self, action: str, params: Sequence[str] = ()) -> None:
        if self._trace_observer is None:
            return
        self._emit_init_if_needed()
        payload: dict[str, object] = {
            "action": action,
            "state": self._snapshot_trace_state(),
        }
        if params:
            payload["params"] = list(params)
        self._trace_observer(payload)

    def _advance_clock_to(self, now: datetime) -> None:
        if self._start_time is None:
            self._start_time = now
            return
        if now < self._start_time:
            raise ContractError("now: cannot precede router start_time")
        target_tick = int((now - self._start_time).total_seconds() // self._tick_seconds)
        while self._clock < target_tick:
            self._clock += 1
            self._emit_action("Tick")

    def _probe_expired_circuits(self, now: datetime) -> None:
        for slot_id, rt in self._states.items():
            if (
                rt.circuit is CircuitState.OPEN
                and rt.blocked_until is not None
                and now >= rt.blocked_until
            ):
                rt.circuit = CircuitState.HALF_OPEN
                self._emit_action("ProbeHalfOpen", (str(slot_id),))

    def seed_from_records(
        self,
        records: Sequence[TrajectoryRecord],
        *,
        now: datetime | None = None,
    ) -> None:
        """Warm-start slot statistics and optionally circuit-breaker state from history."""
        if now is None:
            for rec in records:
                rt = self._states.get(rec.slot_id)
                if rt is None:
                    continue
                rt.pulls += 1
                if rec.eval_score is not None:
                    rt.reward_sum += rec.eval_score
                elif rec.outcome is Outcome.SUCCESS:
                    rt.reward_sum += 1.0
            return

        _require_aware_datetime(now, "now")
        ordered = sorted(records, key=lambda item: (item.created_at, str(item.attempt_id)))
        for rec in ordered:
            rt = self._states.get(rec.slot_id)
            if rt is None or rec.created_at > now:
                continue
            rt.pulls += 1
            if rec.eval_score is not None:
                rt.reward_sum += rec.eval_score
            elif rec.outcome is Outcome.SUCCESS:
                rt.reward_sum += 1.0

            if rt.circuit is CircuitState.OPEN and rt.blocked_until is not None:
                if rec.created_at >= rt.blocked_until:
                    rt.circuit = CircuitState.HALF_OPEN
                else:
                    continue

            if rec.outcome is Outcome.SUCCESS:
                rt.consecutive_failures = 0
                rt.circuit = CircuitState.CLOSED
                rt.blocked_until = None
                rt.blocked_tick = 0
            elif rec.outcome is Outcome.RATE_LIMITED:
                raw_retry = rec.policy_params.get("retry_backoff_s")
                retry_after_s = (
                    raw_retry
                    if isinstance(raw_retry, int)
                    and not isinstance(raw_retry, bool)
                    and raw_retry >= 0
                    else 0
                )
                backoff = max(rt.spec.rate_limit_backoff_seconds, retry_after_s)
                rt.circuit = CircuitState.OPEN
                rt.blocked_until = rec.created_at + timedelta(seconds=backoff)
            elif rec.outcome is Outcome.FAILURE:
                next_fails = min(
                    rt.spec.max_consecutive_failures,
                    rt.consecutive_failures + 1,
                )
                should_open = (
                    rt.circuit is CircuitState.HALF_OPEN
                    or next_fails >= rt.spec.max_consecutive_failures
                )
                if should_open:
                    rt.consecutive_failures = rt.spec.max_consecutive_failures
                    rt.circuit = CircuitState.OPEN
                    rt.blocked_until = rec.created_at + timedelta(
                        seconds=rt.spec.cooldown_seconds
                    )
                else:
                    rt.consecutive_failures = next_fails
                    rt.circuit = CircuitState.CLOSED

    def select_slot(self, *, now: datetime) -> RouteDecision:
        """Select the highest-scoring eligible abstract slot or fall back safely."""
        _require_aware_datetime(now, "now")
        self._emit_init_if_needed()
        self._advance_clock_to(now)
        self._probe_expired_circuits(now)

        eligible = [
            rt for rt in self._states.values() if rt.circuit is not CircuitState.OPEN
        ]
        if not eligible:
            raise NoAvailableSlotError("all routing slots are currently open or in backoff")

        total_pulls = sum(rt.pulls for rt in self._states.values())
        scored: list[tuple[float, int, int, str, SlotId, float]] = []
        fallback_default = len(self._policy.fallback_order)
        for rt in eligible:
            score = compute_ucb1_score(
                reward_sum=rt.reward_sum,
                pulls=rt.pulls,
                total_pulls=total_pulls,
                exploration_c=self._policy.exploration_c,
            )
            fb_rank = self._fallback_rank.get(rt.spec.slot_id, fallback_default)
            scored.append(
                (-score, rt.spec.priority, fb_rank, str(rt.spec.slot_id), rt.spec.slot_id, score)
            )
        scored.sort()
        _, _, _, _, chosen_id, chosen_score = scored[0]

        primary_slot = self._policy.fallback_order[0]
        primary_open = self._states[primary_slot].circuit is CircuitState.OPEN
        used_fallback = primary_open and chosen_id != primary_slot
        if used_fallback:
            reason = "fallback-circuit-open"
        elif math.isinf(chosen_score):
            reason = "ucb1-explore"
        else:
            reason = "ucb1-exploit"

        self._last_selected = str(chosen_id)
        self._emit_action("Select", (str(chosen_id),))
        return RouteDecision(
            slot_id=chosen_id,
            ucb_score=chosen_score,
            used_fallback=used_fallback,
            reason=reason,
        )

    def record_outcome(
        self,
        slot_id: SlotId,
        outcome: Outcome,
        *,
        now: datetime,
        reward: float | None = None,
        retry_after_seconds: int | None = None,
    ) -> SlotStats:
        """Record execution outcome and update UCB1 statistics and circuit-breaker state."""
        _require_aware_datetime(now, "now")
        rt = self._states.get(slot_id)
        if rt is None:
            raise ContractError(f"unknown slot_id {slot_id!r}")
        if reward is not None and (not math.isfinite(reward) or reward < 0.0 or reward > 1.0):
            raise ContractError("reward must be a finite number in [0.0, 1.0]")
        if retry_after_seconds is not None and retry_after_seconds < 0:
            raise ContractError("retry_after_seconds must be >= 0")

        self._emit_init_if_needed()
        self._advance_clock_to(now)
        self._probe_expired_circuits(now)

        if rt.circuit is CircuitState.OPEN:
            raise ContractError(f"slot {slot_id!r} circuit is open")

        effective_reward = (
            reward
            if reward is not None
            else (1.0 if outcome is Outcome.SUCCESS else 0.0)
        )
        rt.pulls += 1
        rt.reward_sum += effective_reward
        if self._last_selected == str(slot_id):
            self._last_selected = "none"

        if outcome is Outcome.SUCCESS:
            rt.consecutive_failures = 0
            rt.circuit = CircuitState.CLOSED
            rt.blocked_until = None
            rt.blocked_tick = 0
            self._emit_action("RecordSuccess", (str(slot_id),))
        elif outcome is Outcome.RATE_LIMITED:
            backoff = max(rt.spec.rate_limit_backoff_seconds, retry_after_seconds or 0)
            rt.circuit = CircuitState.OPEN
            rt.blocked_until = now + timedelta(seconds=backoff)
            tick_delta = max(1, (backoff + self._tick_seconds - 1) // self._tick_seconds)
            rt.blocked_tick = self._clock + tick_delta
            self._emit_action("RecordRateLimit", (str(slot_id),))
        else:
            next_fails = min(rt.spec.max_consecutive_failures, rt.consecutive_failures + 1)
            should_open = (
                rt.circuit is CircuitState.HALF_OPEN
                or next_fails >= rt.spec.max_consecutive_failures
            )
            if should_open:
                rt.consecutive_failures = rt.spec.max_consecutive_failures
                rt.circuit = CircuitState.OPEN
                cooldown = rt.spec.cooldown_seconds
                rt.blocked_until = now + timedelta(seconds=cooldown)
                tick_delta = max(1, (cooldown + self._tick_seconds - 1) // self._tick_seconds)
                rt.blocked_tick = self._clock + tick_delta
            else:
                rt.consecutive_failures = next_fails
                rt.circuit = CircuitState.CLOSED
            self._emit_action("RecordFailure", (str(slot_id),))

        return SlotStats(
            slot_id=slot_id,
            pulls=rt.pulls,
            reward_sum=rt.reward_sum,
            consecutive_failures=rt.consecutive_failures,
            circuit=rt.circuit,
            blocked_until=rt.blocked_until,
        )

    def snapshot(self) -> dict[SlotId, SlotStats]:
        """Return an immutable snapshot of current statistics per abstract slot."""
        return {
            slot_id: SlotStats(
                slot_id=slot_id,
                pulls=rt.pulls,
                reward_sum=rt.reward_sum,
                consecutive_failures=rt.consecutive_failures,
                circuit=rt.circuit,
                blocked_until=rt.blocked_until,
            )
            for slot_id, rt in self._states.items()
        }
