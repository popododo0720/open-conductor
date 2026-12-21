from __future__ import annotations

import unittest

from open_conductor.contracts import parse_trajectory_record
from open_conductor.factory_adapter import (
    FACTORY_DEFAULT_COOLING_SECONDS,
    FACTORY_MAX_SAFE_INT,
    FactoryAdapterOutcome,
    FactoryFallbackTrigger,
    build_factory_agent_patch,
    convert_factory_records,
    map_factory_outcome,
    parse_factory_blob_ref,
    project_factoryd_harnesses,
    validate_factory_id,
)
from open_conductor.types import AttemptId, ContractError, Outcome, PolicyId, SlotId, TaskKey


def _valid_sha256() -> str:
    return "a" * 64


class TestFactoryAdapter(unittest.TestCase):
    def test_replay_key_dedup_and_delta_skip(self) -> None:
        raw_records: list[dict[str, object]] = [
            {
                "id": "ev_01",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-18T12:00:00Z",
                "type": "delta",
                "payload": {"text": "partial"},
            },
            {
                "id": "ev_02",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 2,
                "at": "2026-12-18T12:00:01Z",
                "type": "step_end",
                "payload": {
                    "kind": "edit",
                    "ok": True,
                    "latency_ms": 120,
                    "usage": {"input": 100, "output": 25, "cache_read": 10},
                },
            },
            {
                "id": "ev_03",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 2,
                "at": "2026-12-18T12:00:01Z",
                "type": "step_end",
                "payload": {
                    "kind": "edit",
                    "ok": True,
                    "latency_ms": 120,
                    "usage": {"input": 100, "output": 25},
                },
            },
            {
                "id": "ev_04",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 3,
                "at": "2026-12-18T12:00:02Z",
                "type": "step_end",
                "payload": {
                    "kind": "verify",
                    "ok": True,
                    "latency_ms": 80,
                    "usage": {"input": 40, "output": 10},
                },
            },
            {
                "id": "ev_05",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 4,
                "at": "2026-12-18T12:00:03Z",
                "type": "turn_end",
                "payload": {"outcome": "completed", "cost_usd": 0.015},
            },
        ]
        result = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("repo/t09-dedup"),
        )
        self.assertEqual(result.skipped_deltas, 1)
        self.assertEqual(result.deduplicated_events, 1)
        self.assertEqual(len(result.records), 1)
        record = result.records[0]
        self.assertEqual(str(record.attempt_id), "tu_01.a1")
        self.assertIsNone(record.parent_attempt_id)
        self.assertEqual(len(record.steps), 2)
        self.assertEqual(record.steps[0].token_count, 125)
        self.assertEqual(record.steps[1].token_count, 50)
        self.assertEqual(record.outcome, Outcome.SUCCESS)

    def test_multi_attempt_lineage_and_cooling_default(self) -> None:
        raw_records: list[dict[str, object]] = [
            {
                "id": "ev_10",
                "turn": "tu_01",
                "source": "adapter",
                "at": "2026-12-18T12:01:00Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 0},
            },
            {
                "id": "ev_11",
                "turn": "tu_01",
                "source": "server",
                "at": "2026-12-18T12:01:05Z",
                "type": "turn_state",
                "payload": {"state": "queued", "reason": "login_not_ready"},
            },
            {
                "id": "ev_12",
                "turn": "tu_01",
                "source": "adapter",
                "at": "2026-12-18T12:06:10Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]
        result = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-fast"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("repo/t09-retry"),
        )
        self.assertEqual(len(result.records), 2)
        first, second = result.records
        self.assertEqual(first.outcome, Outcome.RATE_LIMITED)
        self.assertEqual(first.policy_params["retry_backoff_s"], FACTORY_DEFAULT_COOLING_SECONDS)
        self.assertIsNone(first.parent_attempt_id)
        self.assertEqual(str(second.attempt_id), "tu_01.a2")
        self.assertEqual(str(second.parent_attempt_id), "tu_01.a1")
        self.assertEqual(second.outcome, Outcome.SUCCESS)
        self.assertEqual(
            result.fallback_triggers,
            (FactoryFallbackTrigger.LIMITED, FactoryFallbackTrigger.LOGIN_NOT_READY),
        )

    def test_validation_errors_and_blob_ref(self) -> None:
        blob = parse_factory_blob_ref(
            {"blob": _valid_sha256(), "media_type": "text/plain", "bytes": 42}
        )
        self.assertEqual(blob.bytes_size, 42)
        self.assertEqual(validate_factory_id("tu_01.ok-1"), "tu_01.ok-1")

        mapped = map_factory_outcome(FactoryAdapterOutcome.AUTH_REQUIRED)
        self.assertEqual(mapped, (Outcome.FAILURE, None, FactoryFallbackTrigger.AUTH_REQUIRED))

        invalid_cases: list[list[dict[str, object]]] = [
            [
                {
                    "id": "-bad",
                    "source": "server",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed"},
                }
            ],
            [
                {
                    "id": "ev_20",
                    "source": "adapter",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "failed", "error": "   "},
                }
            ],
            [
                {
                    "id": "ev_21",
                    "source": "adapter",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed", "retry_after_s": 5},
                }
            ],
            [
                {
                    "id": "ev_22",
                    "source": "server",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "pod_stopped",
                    "payload": {"reason": "unknown_stop_reason"},
                }
            ],
            [
                {
                    "id": "ev_23",
                    "agent": "ag_01",
                    "pod_run": "pr_01",
                    "seq": FACTORY_MAX_SAFE_INT + 1,
                    "source": "adapter",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed"},
                }
            ],
            [
                {
                    "id": "ev_24",
                    "source": "server",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {
                        "outcome": "completed",
                        "blob_file": "raw.bin",
                        "media_type": "application/octet-stream",
                    },
                }
            ],
            [
                {
                    "id": "ev_25",
                    "source": "server",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {
                        "outcome": "completed",
                        "attachments": [{"blob": "not-sha256", "media_type": "text/plain"}],
                    },
                }
            ],
        ]
        for case in invalid_cases:
            with self.assertRaises(ContractError):
                convert_factory_records(
                    case,
                    slot_id=SlotId("slot-primary"),
                    policy_id=PolicyId("ucb1-v1"),
                    task_key=TaskKey("repo/bad"),
                )

    def test_scrubs_dirty_task_key_on_import(self) -> None:
        token = "sk-" + "f" * 24
        result = convert_factory_records(
            [
                {
                    "id": "ev_30",
                    "source": "adapter",
                    "at": "2026-12-18T12:00:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed"},
                }
            ],
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey(f"repo/fix token {token} user dev@example.com"),
        )
        record = result.records[0]
        self.assertTrue(record.scrubbed)
        self.assertNotIn(token, str(record.task_key))
        self.assertNotIn("dev@example.com", str(record.task_key))

    def test_agent_patch_same_harness_and_rejects_cross_harness(self) -> None:
        minimal = build_factory_agent_patch(
            current_harness="worker-a",
            target_harness="worker-a",
            model="slot-fast-tier",
        )
        self.assertEqual(minimal, {"model": "slot-fast-tier"})

        with_instructions = build_factory_agent_patch(
            current_harness="worker-a",
            target_harness="worker-a",
            model="slot-primary-tier",
            instructions="Follow deterministic checks.",
        )
        self.assertEqual(
            with_instructions,
            {"model": "slot-primary-tier", "instructions": "Follow deterministic checks."},
        )

        with self.assertRaises(ContractError):
            build_factory_agent_patch(
                current_harness="worker-a",
                target_harness="worker-b",
                model="slot-fast-tier",
            )
        with self.assertRaises(ContractError):
            build_factory_agent_patch(
                current_harness="worker-a",
                target_harness="worker-a",
                model="bad\x00model",
            )

    def test_project_factoryd_harnesses_strict_only_keys(self) -> None:
        projected = project_factoryd_harnesses(
            {
                "default-worker": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["python3", "-m", "adapter_entry"],
                    "pricing_tier": "standard",
                    "fallback_slot": "slot-fast",
                }
            }
        )
        self.assertEqual(
            projected,
            {
                "default-worker": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["python3", "-m", "adapter_entry"],
                }
            },
        )

        with_keeper = project_factoryd_harnesses(
            {
                "default-worker": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["/opt/factory-harness/plugin", "run", "codex-cli-v1"],
                    "keeper": ["/opt/factory-harness/plugin", "keeper", "codex-cli-v1"],
                    "pricing_tier": "standard",
                }
            }
        )
        self.assertEqual(
            with_keeper,
            {
                "default-worker": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["/opt/factory-harness/plugin", "run", "codex-cli-v1"],
                    "keeper": ["/opt/factory-harness/plugin", "keeper", "codex-cli-v1"],
                }
            },
        )

        bad_configs: list[dict[str, dict[str, object]]] = [
            {"h": {"image": "ghcr.io/example/worker:v1", "adapter": []}},
            {"h": {"image": "ghcr.io/example/worker:v1", "adapter": ["", "arg"]}},
            {"h": {"image": "ghcr.io/example/worker:v1", "adapter": ["ok\x00bad"]}},
            {"h": {"image": "https://127.0.0.1/worker:v1", "adapter": ["runner"]}},
            {"h": {"image": "ghcr.io/example/worker:v1", "adapter": ["runner"], "keeper": []}},
            {
                "h": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["runner"],
                    "keeper": ["", "arg"],
                }
            },
            {
                "h": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["runner"],
                    "keeper": ["ok\x00bad"],
                }
            },
            {
                "h": {
                    "image": "ghcr.io/example/worker:v1",
                    "adapter": ["runner"],
                    "keeper": ["keeper", "https://192.168.1.20/auth"],
                }
            },
        ]
        for cfg in bad_configs:
            with self.assertRaises(ContractError):
                project_factoryd_harnesses(cfg)

    def test_live_wire_int64_id_cost_usd_nested_turn_state_and_agent_slot_map(self) -> None:
        with self.assertRaises(ContractError):
            validate_factory_id("ag_1\n")

        raw_records: list[dict[str, object]] = [
            {
                "id": 101,
                "agent": "ag_codex",
                "turn": "tu_101",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-19T11:00:00Z",
                "type": "step_end",
                "payload": {
                    "kind": "edit",
                    "ok": True,
                    "latency_ms": 200,
                    "usage": {"input": 50, "output": 15, "cost_usd": 0.004},
                },
            },
            {
                "id": 102,
                "agent": "ag_codex",
                "turn": "tu_101",
                "source": "server",
                "at": "2026-12-19T11:00:01Z",
                "type": "turn_state",
                "payload": {"state": {"type": "queued", "reason": "login_not_ready"}},
            },
            {
                "id": 103,
                "agent": "ag_codex",
                "turn": "tu_101",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 2,
                "at": "2026-12-19T11:00:02Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
            {
                "id": 104,
                "agent": "ag_pi",
                "turn": "",
                "source": "adapter",
                "pod_run": "pr_02",
                "seq": 1,
                "at": "2026-12-19T11:00:03Z",
                "type": "turn_end",
                "payload": {"outcome": "failed", "error": "missing key"},
            },
            {
                "id": 105,
                "agent": "ag_unknown",
                "turn": "tu_105",
                "source": "adapter",
                "pod_run": "",
                "seq": None,
                "at": "2026-12-19T11:00:04Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]
        result = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-fallback"),
            policy_id=PolicyId("ucb1-multi-v1"),
            task_key=TaskKey("factory/live"),
            agent_slot_map={
                "ag_codex": SlotId("slot-codex"),
                "ag_pi": SlotId("slot-pi"),
            },
        )
        self.assertEqual(len(result.records), 3)
        first, second, third = result.records
        self.assertEqual(first.slot_id, SlotId("slot-codex"))
        self.assertEqual(first.policy_params["factory_agent"], "ag_codex")
        self.assertEqual(first.steps[0].token_count, 65)
        self.assertEqual(second.slot_id, SlotId("slot-pi"))
        self.assertEqual(str(second.attempt_id), "104.a1")
        self.assertEqual(third.slot_id, SlotId("slot-fallback"))
        self.assertEqual(
            result.fallback_triggers,
            (FactoryFallbackTrigger.LOGIN_NOT_READY,),
        )

        bad_records: tuple[dict[str, object], ...] = (
            {
                "id": True,
                "source": "server",
                "at": "2026-12-19T11:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
            {
                "id": -1,
                "source": "server",
                "at": "2026-12-19T11:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
            {
                "id": 106,
                "source": "adapter",
                "at": "2026-12-19T11:00:00Z",
                "type": "step_end",
                "payload": {"usage": {"input": 1, "output": 1, "cost_usd": -0.1}},
            },
        )
        for bad_record in bad_records:
            with self.assertRaises(ContractError):
                convert_factory_records(
                    [bad_record],
                    slot_id=SlotId("slot-fallback"),
                    policy_id=PolicyId("ucb1-multi-v1"),
                    task_key=TaskKey("factory/bad"),
                )

    def test_cross_cycle_existing_records_links_retries_and_is_idempotent(self) -> None:
        batch1_raw: list[dict[str, object]] = [
            {
                "id": 10,
                "agent": "ag_codex",
                "turn": "tu_r",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-20T10:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 60},
            }
        ]
        batch1 = convert_factory_records(
            batch1_raw,
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/retry"),
        )
        self.assertEqual(len(batch1.records), 1)
        first = batch1.records[0]
        self.assertEqual(first.attempt_id, AttemptId("tu_r.a1"))
        self.assertIsNone(first.parent_attempt_id)
        self.assertEqual(first.outcome, Outcome.RATE_LIMITED)
        self.assertEqual(first.policy_params["factory_record_id"], "10")

        replayed = convert_factory_records(
            batch1_raw,
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/retry"),
            existing_records=batch1.records,
        )
        self.assertEqual(replayed.records, batch1.records)

        batch2_raw: list[dict[str, object]] = [
            {
                "id": 11,
                "agent": "ag_codex",
                "turn": "tu_r",
                "source": "adapter",
                "pod_run": "pr_02",
                "seq": 1,
                "at": "2026-12-20T10:02:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            }
        ]
        batch2 = convert_factory_records(
            batch2_raw,
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/retry"),
            existing_records=batch1.records,
        )
        self.assertEqual(len(batch2.records), 1)
        second = batch2.records[0]
        self.assertEqual(second.attempt_id, AttemptId("tu_r.a2"))
        self.assertEqual(second.parent_attempt_id, AttemptId("tu_r.a1"))
        self.assertEqual(second.outcome, Outcome.SUCCESS)
        self.assertEqual(second.policy_params["factory_record_id"], "11")

        legacy_record = parse_trajectory_record(
            {
                "schema_version": "1.0",
                "attempt_id": "tu_legacy.a1",
                "parent_attempt_id": None,
                "run_id": "run-tu_legacy",
                "task_key": "factory/retry",
                "slot_id": "slot-primary",
                "policy_id": "ucb1-v1",
                "policy_params": {"factory_source": "adapter"},
                "eval_score": 0.0,
                "sealed_eval_passed": False,
                "pr_merged": False,
                "incident_free_24h": False,
                "scrubbed": True,
                "outcome": "rate_limited",
                "created_at": "2026-12-20T09:00:00Z",
                "steps": [],
            }
        )
        legacy_replay_and_retry: list[dict[str, object]] = [
            {
                "id": 20,
                "agent": "ag_codex",
                "turn": "tu_legacy",
                "source": "adapter",
                "pod_run": "pr_03",
                "seq": 1,
                "at": "2026-12-20T09:00:00+00:00",
                "type": "turn_end",
                "payload": {"outcome": "limited"},
            },
            {
                "id": 21,
                "agent": "ag_codex",
                "turn": "tu_legacy",
                "source": "adapter",
                "pod_run": "pr_04",
                "seq": 1,
                "at": "2026-12-20T09:05:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]
        legacy_res = convert_factory_records(
            legacy_replay_and_retry,
            slot_id=SlotId("slot-primary"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/retry"),
            existing_records=(legacy_record,),
        )
        self.assertEqual(len(legacy_res.records), 2)
        self.assertEqual(legacy_res.records[0], legacy_record)
        self.assertEqual(legacy_res.records[1].attempt_id, AttemptId("tu_legacy.a2"))
        self.assertEqual(legacy_res.records[1].parent_attempt_id, AttemptId("tu_legacy.a1"))
        self.assertEqual(legacy_res.records[1].outcome, Outcome.SUCCESS)

    def test_drop_unmapped_agents_drops_or_falls_back(self) -> None:
        raw_records: list[dict[str, object]] = [
            {
                "id": 30,
                "agent": "ag_known",
                "turn": "tu_known",
                "source": "adapter",
                "pod_run": "pr_k1",
                "seq": 1,
                "at": "2026-12-20T11:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
            {
                "id": 31,
                "agent": "ag_unknown",
                "turn": "tu_unknown",
                "source": "adapter",
                "pod_run": "pr_u1",
                "seq": 1,
                "at": "2026-12-20T11:01:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]
        agent_map = {"ag_known": SlotId("slot-codex")}

        dropped = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-fallback"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/attr"),
            agent_slot_map=agent_map,
            drop_unmapped_agents=True,
        )
        self.assertEqual(len(dropped.records), 1)
        self.assertEqual(dropped.records[0].slot_id, SlotId("slot-codex"))
        self.assertEqual(dropped.unmapped_agent_records, 1)

        fallback = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-fallback"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/attr"),
            agent_slot_map=agent_map,
        )
        self.assertEqual(len(fallback.records), 2)
        self.assertEqual(fallback.records[1].slot_id, SlotId("slot-fallback"))
        self.assertEqual(fallback.unmapped_agent_records, 0)

    def test_convert_factory_records_records_tunable_and_payload_policy_params(self) -> None:
        raw_records: list[dict[str, object]] = [
            {
                "id": 40,
                "agent": "ag_codex",
                "turn": "tu_tunable",
                "source": "adapter",
                "pod_run": "pr_t1",
                "seq": 1,
                "at": "2026-12-20T12:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "failed", "error": "compile"},
            },
            {
                "id": 41,
                "agent": "ag_codex",
                "turn": "tu_tunable",
                "source": "adapter",
                "pod_run": "pr_t2",
                "seq": 1,
                "at": "2026-12-20T12:01:00Z",
                "type": "turn_end",
                "payload": {
                    "outcome": "completed",
                    "policy_params": {
                        "exploration_c": 1.1,
                        "part_instructions_concise": True,
                        "factory_record_id": "spoofed",
                    },
                },
            },
        ]
        result = convert_factory_records(
            raw_records,
            slot_id=SlotId("slot-codex"),
            policy_id=PolicyId("ucb1-v1"),
            task_key=TaskKey("factory/tunable"),
            policy_params={
                "exploration_c": 1.414,
                "harness_revision": "rev012345678",
                "prompt_revision": "prm012345678",
            },
        )
        self.assertEqual(len(result.records), 2)
        first, second = result.records
        self.assertEqual(first.policy_params["exploration_c"], 1.414)
        self.assertEqual(first.policy_params["harness_revision"], "rev012345678")
        self.assertEqual(first.policy_params["prompt_revision"], "prm012345678")
        self.assertEqual(first.policy_params["factory_record_id"], "40")

        self.assertEqual(second.policy_params["exploration_c"], 1.1)
        self.assertEqual(second.policy_params["part_instructions_concise"], True)
        self.assertEqual(second.policy_params["harness_revision"], "rev012345678")
        self.assertEqual(second.policy_params["factory_record_id"], "41")

        with self.assertRaises(ContractError):
            convert_factory_records(
                raw_records,
                slot_id=SlotId("slot-codex"),
                policy_id=PolicyId("ucb1-v1"),
                task_key=TaskKey("factory/tunable"),
                policy_params={"exploration_c": float("nan")},
            )
