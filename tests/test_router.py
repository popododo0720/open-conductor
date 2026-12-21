from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from open_conductor import (
    CircuitState,
    ContractError,
    NoAvailableSlotError,
    Outcome,
    RouterPolicy,
    SlotId,
    TrajectoryRecord,
    UCB1Router,
    compute_ucb1_score,
    parse_router_policy,
    parse_trajectory_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_bunx() -> str | None:
    on_path = shutil.which("bunx")
    if on_path is not None:
        return on_path
    bundled = (
        Path.home()
        / ".config"
        / "OpenBot"
        / "provider-runtimes"
        / "bun"
        / "linux-x64"
        / "1.4.5"
        / "bin"
        / "bunx"
    )
    if bundled.is_file():
        return str(bundled)
    return None


def _make_policy(
    slot_ids: tuple[str, ...] = ("slot-primary", "slot-fast"),
    *,
    max_fails: int = 2,
    cooldown: int = 60,
    rl_backoff: int = 60,
) -> RouterPolicy:
    slots = [
        {
            "slot_id": sid,
            "priority": idx + 1,
            "max_consecutive_failures": max_fails,
            "cooldown_seconds": cooldown,
            "rate_limit_backoff_seconds": rl_backoff,
        }
        for idx, sid in enumerate(slot_ids)
    ]
    return parse_router_policy(
        {
            "schema_version": "1.0",
            "policy_id": "ucb1-v1",
            "exploration_c": 1.4,
            "slots": slots,
            "fallback_order": list(slot_ids),
        }
    )


def _make_record(attempt_id: str, slot_id: str, eval_score: float) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": None,
            "run_id": f"run-{attempt_id}",
            "task_key": "repo/task-05",
            "slot_id": slot_id,
            "policy_id": "ucb1-v1",
            "policy_params": {"exploration_c": 1.4},
            "eval_score": eval_score,
            "sealed_eval_passed": True,
            "pr_merged": True,
            "incident_free_24h": True,
            "scrubbed": True,
            "outcome": "success",
            "created_at": "2026-12-18T12:00:00Z",
            "steps": [],
        }
    )


class TestRouter(unittest.TestCase):
    def test_ucb1_exploration_and_exploitation(self) -> None:
        self.assertTrue(
            math.isinf(
                compute_ucb1_score(reward_sum=0.0, pulls=0, total_pulls=0, exploration_c=1.4)
            )
        )
        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        router = UCB1Router(_make_policy(), start_time=t0)

        first = router.select_slot(now=t0)
        self.assertEqual(first.slot_id, SlotId("slot-primary"))
        self.assertEqual(first.reason, "ucb1-explore")
        router.record_outcome(SlotId("slot-primary"), Outcome.SUCCESS, now=t0, reward=0.3)

        second = router.select_slot(now=t0)
        self.assertEqual(second.slot_id, SlotId("slot-fast"))
        self.assertEqual(second.reason, "ucb1-explore")
        router.record_outcome(SlotId("slot-fast"), Outcome.SUCCESS, now=t0, reward=0.95)

        third = router.select_slot(now=t0)
        self.assertEqual(third.slot_id, SlotId("slot-fast"))
        self.assertEqual(third.reason, "ucb1-exploit")
        self.assertFalse(third.used_fallback)

    def test_circuit_breaker_rate_limit_fallback_and_half_open_recovery(self) -> None:
        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        router = UCB1Router(_make_policy(max_fails=2, cooldown=60, rl_backoff=30), start_time=t0)
        primary = SlotId("slot-primary")
        fast = SlotId("slot-fast")

        router.record_outcome(primary, Outcome.FAILURE, now=t0)
        self.assertEqual(router.snapshot()[primary].circuit, CircuitState.CLOSED)
        router.record_outcome(primary, Outcome.FAILURE, now=t0)
        self.assertEqual(router.snapshot()[primary].circuit, CircuitState.OPEN)

        fallback_dec = router.select_slot(now=t0)
        self.assertEqual(fallback_dec.slot_id, fast)
        self.assertTrue(fallback_dec.used_fallback)
        self.assertEqual(fallback_dec.reason, "fallback-circuit-open")

        router.record_outcome(fast, Outcome.RATE_LIMITED, now=t0, retry_after_seconds=90)
        fast_stats = router.snapshot()[fast]
        self.assertEqual(fast_stats.circuit, CircuitState.OPEN)
        self.assertEqual(fast_stats.blocked_until, t0 + timedelta(seconds=90))

        with self.assertRaises(NoAvailableSlotError):
            router.select_slot(now=t0 + timedelta(seconds=30))

        after_cooldown = router.select_slot(now=t0 + timedelta(seconds=60))
        self.assertEqual(after_cooldown.slot_id, primary)
        self.assertEqual(router.snapshot()[primary].circuit, CircuitState.HALF_OPEN)

        router.record_outcome(primary, Outcome.FAILURE, now=t0 + timedelta(seconds=60))
        self.assertEqual(router.snapshot()[primary].circuit, CircuitState.OPEN)

        router.record_outcome(
            primary,
            Outcome.SUCCESS,
            now=t0 + timedelta(seconds=120),
            reward=1.0,
        )
        self.assertEqual(router.snapshot()[primary].circuit, CircuitState.CLOSED)
        self.assertEqual(router.snapshot()[primary].consecutive_failures, 0)

    def test_seed_from_records_and_invalid_inputs(self) -> None:
        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        router = UCB1Router(_make_policy(), start_time=t0)
        router.seed_from_records(
            (
                _make_record("a1", "slot-primary", 0.2),
                _make_record("a2", "slot-fast", 0.9),
            )
        )
        decision = router.select_slot(now=t0)
        self.assertEqual(decision.slot_id, SlotId("slot-fast"))

        with self.assertRaises(ContractError):
            router.record_outcome(SlotId("unknown"), Outcome.SUCCESS, now=t0)

    def test_seed_from_records_with_now_restores_circuit_and_backoff(self) -> None:
        t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
        primary = SlotId("slot-primary")
        fast = SlotId("slot-fast")

        def _rec(
            attempt_id: str,
            slot_id: str,
            outcome: str,
            offset_s: int,
            *,
            eval_score: float = 0.0,
            policy_params: dict[str, object] | None = None,
        ) -> TrajectoryRecord:
            ts = (t0 + timedelta(seconds=offset_s)).isoformat().replace("+00:00", "Z")
            return parse_trajectory_record(
                {
                    "schema_version": "1.0",
                    "attempt_id": attempt_id,
                    "parent_attempt_id": None,
                    "run_id": f"run-{attempt_id}",
                    "task_key": "repo/t16",
                    "slot_id": slot_id,
                    "policy_id": "ucb1-v1",
                    "policy_params": policy_params or {"factory_source": "adapter"},
                    "eval_score": eval_score,
                    "sealed_eval_passed": False,
                    "pr_merged": False,
                    "incident_free_24h": False,
                    "scrubbed": True,
                    "outcome": outcome,
                    "created_at": ts,
                    "steps": [],
                }
            )

        router_fail = UCB1Router(_make_policy(max_fails=2, cooldown=60, rl_backoff=60))
        router_fail.seed_from_records(
            (
                _rec("f2", "slot-primary", "failure", 5),
                _rec("f1", "slot-primary", "failure", 0),
                _rec("future", "slot-fast", "rate_limited", 100),
            ),
            now=t0 + timedelta(seconds=30),
        )
        snap_fail = router_fail.snapshot()
        self.assertEqual(snap_fail[primary].circuit, CircuitState.OPEN)
        self.assertEqual(snap_fail[primary].blocked_until, t0 + timedelta(seconds=65))
        self.assertEqual(snap_fail[fast].pulls, 0)
        self.assertEqual(snap_fail[fast].circuit, CircuitState.CLOSED)
        decision = router_fail.select_slot(now=t0 + timedelta(seconds=30))
        self.assertEqual(decision.slot_id, fast)
        self.assertTrue(decision.used_fallback)

        router_rl = UCB1Router(_make_policy(max_fails=2, cooldown=60, rl_backoff=60))
        router_rl.seed_from_records(
            (
                _rec(
                    "rl1",
                    "slot-primary",
                    "rate_limited",
                    0,
                    policy_params={"retry_backoff_s": 120},
                ),
            ),
            now=t0 + timedelta(seconds=90),
        )
        snap_rl = router_rl.snapshot()
        self.assertEqual(snap_rl[primary].circuit, CircuitState.OPEN)
        self.assertEqual(snap_rl[primary].blocked_until, t0 + timedelta(seconds=120))
        self.assertEqual(router_rl.select_slot(now=t0 + timedelta(seconds=90)).slot_id, fast)

        router_recover = UCB1Router(_make_policy(max_fails=2, cooldown=60, rl_backoff=60))
        router_recover.seed_from_records(
            (
                _rec("r1", "slot-primary", "failure", 0),
                _rec("r2", "slot-primary", "failure", 5),
                _rec("r3", "slot-primary", "success", 70, eval_score=1.0),
            ),
            now=t0 + timedelta(seconds=80),
        )
        snap_rec = router_recover.snapshot()
        self.assertEqual(snap_rec[primary].circuit, CircuitState.CLOSED)
        self.assertEqual(snap_rec[primary].consecutive_failures, 0)
        self.assertIsNone(snap_rec[primary].blocked_until)

    def test_everystate_conform_router_trace(self) -> None:
        bunx = _find_bunx()
        if bunx is None:
            self.skipTest("bunx not installed")

        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        trace: list[dict[str, object]] = []
        policy = _make_policy(("s1", "s2"), max_fails=2, cooldown=60, rl_backoff=60)
        router = UCB1Router(policy, start_time=t0, tick_seconds=30, trace_observer=trace.append)
        s1 = SlotId("s1")
        s2 = SlotId("s2")

        first = router.select_slot(now=t0)
        self.assertEqual(first.slot_id, s1)
        router.record_outcome(s1, Outcome.FAILURE, now=t0)
        router.record_outcome(s1, Outcome.FAILURE, now=t0)

        fallback = router.select_slot(now=t0)
        self.assertEqual(fallback.slot_id, s2)
        self.assertTrue(fallback.used_fallback)
        router.record_outcome(s2, Outcome.RATE_LIMITED, now=t0)

        with self.assertRaises(NoAvailableSlotError):
            router.select_slot(now=t0 + timedelta(seconds=30))

        recovered = router.select_slot(now=t0 + timedelta(seconds=60))
        router.record_outcome(recovered.slot_id, Outcome.SUCCESS, now=t0 + timedelta(seconds=60))

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = Path(tmpdir) / "router-trace.jsonl"
            trace_file.write_text(
                "\n".join(json.dumps(item) for item in trace) + "\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PATH"] = f"{Path(bunx).parent}:{env.get('PATH', '')}"
            proc = subprocess.run(
                [
                    bunx,
                    "everystate@0.4.6",
                    "conform",
                    "-trace",
                    str(trace_file),
                    str(REPO_ROOT / "specs" / "RouterFallback.tla"),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"stdout={proc.stdout}\nstderr={proc.stderr}",
            )
