from __future__ import annotations

import math
import unittest
from datetime import UTC, datetime
from pathlib import Path

from open_conductor import (
    AttemptId,
    ContractError,
    HarnessPart,
    Outcome,
    PolicyId,
    RunId,
    SlotId,
    StepKind,
    TaskKey,
    TrajectoryRecord,
    load_contract_schema,
    parse_adapter_plugin_manifest,
    parse_harness_config,
    parse_json_file,
    parse_overlay_config,
    parse_router_policy,
    parse_trajectory_record,
    validate_public_hygiene,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_trajectory() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "attempt_id": "att-002",
        "parent_attempt_id": "att-001",
        "run_id": "run-123",
        "task_key": "repo/task-01",
        "slot_id": "slot-primary",
        "policy_id": "ucb1-v1",
        "policy_params": {"exploration_c": 1.4, "retries": 2, "dry_run": False},
        "eval_score": 0.92,
        "sealed_eval_passed": True,
        "pr_merged": True,
        "incident_free_24h": True,
        "scrubbed": True,
        "outcome": "success",
        "created_at": "2026-12-18T12:00:00Z",
        "steps": [
            {
                "step_index": 0,
                "kind": "plan",
                "ok": True,
                "latency_ms": 120,
                "token_count": 300,
            },
            {
                "step_index": 1,
                "kind": "verify",
                "ok": True,
                "latency_ms": 450,
                "token_count": 150,
            },
        ],
    }


def _sample_router_policy() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "policy_id": "ucb1-v1",
        "exploration_c": 1.414,
        "slots": [
            {
                "slot_id": "slot-primary",
                "priority": 1,
                "max_consecutive_failures": 3,
                "cooldown_seconds": 60,
                "rate_limit_backoff_seconds": 30,
            },
            {
                "slot_id": "slot-fast",
                "priority": 2,
                "max_consecutive_failures": 2,
                "cooldown_seconds": 30,
                "rate_limit_backoff_seconds": 15,
            },
        ],
        "fallback_order": ["slot-primary", "slot-fast"],
    }


def _sample_parts() -> dict[str, str]:
    return {
        "instructions": "AGENTS.md",
        "skills": ".agents/skills",
        "tools": "harness/tools.json",
        "hooks": "harness/hooks.json",
        "eval_gates": "harness/eval_gates.json",
        "routing_policy": "harness/routing_policy.json",
        "pitfalls": "PITFALLS.md",
        "runbook": "RUNBOOK.md",
    }


def _sample_compaction() -> dict[str, object]:
    return {
        "prune_after_days": 30,
        "pitfalls_file": "PITFALLS.md",
        "runbook_file": "RUNBOOK.md",
    }


def _sample_harness_config() -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "parts": _sample_parts(),
        "compaction": _sample_compaction(),
        "evolution": {
            "golden_min_pass_rate": 0.95,
            "holdout_min_pass_rate": 0.9,
            "max_regression_delta": 0.02,
        },
    }


class TestContracts(unittest.TestCase):
    def test_load_all_contract_schemas(self) -> None:
        expected_schema = "https://json-schema.org/draft/2020-12/schema"
        for name in ("trajectory", "router_policy", "harness_config", "adapter_plugin"):
            schema = load_contract_schema(name, contracts_dir=REPO_ROOT / "contracts")
            self.assertEqual(schema.get("$schema"), expected_schema)
            self.assertEqual(schema.get("type"), "object")
            self.assertEqual(schema.get("additionalProperties"), False)

    def test_parse_trajectory_record_valid(self) -> None:
        record = parse_trajectory_record(_sample_trajectory())
        self.assertEqual(record.attempt_id, AttemptId("att-002"))
        self.assertEqual(record.parent_attempt_id, AttemptId("att-001"))
        self.assertEqual(record.run_id, RunId("run-123"))
        self.assertEqual(record.task_key, TaskKey("repo/task-01"))
        self.assertEqual(record.slot_id, SlotId("slot-primary"))
        self.assertEqual(record.policy_id, PolicyId("ucb1-v1"))
        self.assertEqual(record.outcome, Outcome.SUCCESS)
        self.assertEqual(record.created_at, datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC))
        self.assertEqual(len(record.steps), 2)
        self.assertEqual(record.steps[1].kind, StepKind.VERIFY)
        self.assertTrue(record.passes_triple_filter())

    def test_triple_filter_truth_table(self) -> None:
        base = _sample_trajectory()
        for sealed in (False, True):
            for merged in (False, True):
                for clean_24h in (False, True):
                    payload = dict(base)
                    payload["sealed_eval_passed"] = sealed
                    payload["pr_merged"] = merged
                    payload["incident_free_24h"] = clean_24h
                    record = parse_trajectory_record(payload)
                    self.assertEqual(
                        record.passes_triple_filter(),
                        sealed and merged and clean_24h,
                    )

        unscrubbed = dict(base)
        unscrubbed["scrubbed"] = False
        self.assertFalse(parse_trajectory_record(unscrubbed).passes_triple_filter())

        failed = dict(base)
        failed["outcome"] = "failure"
        self.assertFalse(parse_trajectory_record(failed).passes_triple_filter())

    def test_trajectory_rejects_invalid_variants(self) -> None:
        self_loop = _sample_trajectory()
        self_loop["parent_attempt_id"] = "att-002"
        with self.assertRaises(ContractError):
            parse_trajectory_record(self_loop)

        bool_latency = _sample_trajectory()
        bool_latency["steps"] = [
            {
                "step_index": 0,
                "kind": "plan",
                "ok": True,
                "latency_ms": True,
                "token_count": 10,
            }
        ]
        with self.assertRaises(ContractError):
            parse_trajectory_record(bool_latency)

        nan_score = _sample_trajectory()
        nan_score["eval_score"] = math.nan
        with self.assertRaises(ContractError):
            parse_trajectory_record(nan_score)

        naive_dt = _sample_trajectory()
        naive_dt["created_at"] = "2026-12-18T12:00:00"
        with self.assertRaises(ContractError):
            parse_trajectory_record(naive_dt)

        extra_key = _sample_trajectory()
        extra_key["unexpected"] = 1
        with self.assertRaises(ContractError):
            parse_trajectory_record(extra_key)

        duplicate_steps = _sample_trajectory()
        duplicate_steps["steps"] = [
            {
                "step_index": 1,
                "kind": "plan",
                "ok": True,
                "latency_ms": 10,
                "token_count": 10,
            },
            {
                "step_index": 1,
                "kind": "edit",
                "ok": True,
                "latency_ms": 10,
                "token_count": 10,
            },
        ]
        with self.assertRaises(ContractError):
            parse_trajectory_record(duplicate_steps)

    def test_parse_router_policy_valid_and_invalid(self) -> None:
        policy = parse_router_policy(_sample_router_policy())
        self.assertEqual(policy.policy_id, PolicyId("ucb1-v1"))
        self.assertEqual(policy.fallback_order, (SlotId("slot-primary"), SlotId("slot-fast")))

        unknown_fallback = _sample_router_policy()
        unknown_fallback["fallback_order"] = ["slot-primary", "slot-missing"]
        with self.assertRaises(ContractError):
            parse_router_policy(unknown_fallback)

        duplicate_slot = _sample_router_policy()
        duplicate_slot["slots"] = [
            {
                "slot_id": "slot-primary",
                "priority": 1,
                "max_consecutive_failures": 2,
                "cooldown_seconds": 10,
                "rate_limit_backoff_seconds": 5,
            },
            {
                "slot_id": "slot-primary",
                "priority": 2,
                "max_consecutive_failures": 2,
                "cooldown_seconds": 10,
                "rate_limit_backoff_seconds": 5,
            },
        ]
        with self.assertRaises(ContractError):
            parse_router_policy(duplicate_slot)

        negative_c = _sample_router_policy()
        negative_c["exploration_c"] = -0.1
        with self.assertRaises(ContractError):
            parse_router_policy(negative_c)

    def test_parse_harness_config_valid_and_invalid(self) -> None:
        cfg = parse_harness_config(_sample_harness_config())
        self.assertEqual(set(cfg.parts.keys()), set(HarnessPart))
        self.assertEqual(cfg.compaction.prune_after_days, 30)

        missing_part = _sample_harness_config()
        parts_copy = _sample_parts()
        parts_copy.pop("runbook")
        missing_part["parts"] = parts_copy
        with self.assertRaises(ContractError):
            parse_harness_config(missing_part)

        traversal = _sample_harness_config()
        parts_traversal = _sample_parts()
        parts_traversal["runbook"] = "../RUNBOOK.md"
        traversal["parts"] = parts_traversal
        with self.assertRaises(ContractError):
            parse_harness_config(traversal)

        abs_path = _sample_harness_config()
        compaction_copy = _sample_compaction()
        compaction_copy["pitfalls_file"] = "/tmp/PITFALLS.md"
        abs_path["compaction"] = compaction_copy
        with self.assertRaises(ContractError):
            parse_harness_config(abs_path)

    def test_parse_example_overlay_and_reject_unsafe(self) -> None:
        example_path = REPO_ROOT / "overlays" / "example" / "overlay.example.json"
        raw = parse_json_file(example_path)
        overlay = parse_overlay_config(raw)
        self.assertEqual(overlay.overlay_id, "example-local")
        self.assertIn(SlotId("slot-primary"), overlay.slots)
        self.assertIsNone(overlay.slots[SlotId("slot-local")].api_key_env)

        bad_key_env: dict[str, object] = {
            "schema_version": "1.0",
            "overlay_id": "bad",
            "slots": {
                "slot-primary": {
                    "endpoint_ref": "${CONDUCTOR_PRIMARY_ENDPOINT}",
                    "model_ref": "${CONDUCTOR_PRIMARY_MODEL}",
                    "api_key_env": "sk-" + "a" * 24,
                    "adapter": "http-chat-v1",
                }
            },
        }
        with self.assertRaises(ContractError):
            parse_overlay_config(bad_key_env)

        private_ip = ".".join(("10", "0", "0", "1"))
        bad_endpoint: dict[str, object] = {
            "schema_version": "1.0",
            "overlay_id": "bad-ip",
            "slots": {
                "slot-primary": {
                    "endpoint_ref": f"https://{private_ip}:8443/v1",
                    "model_ref": "${CONDUCTOR_PRIMARY_MODEL}",
                    "api_key_env": "CONDUCTOR_PRIMARY_API_KEY",
                    "adapter": "http-chat-v1",
                }
            },
        }
        with self.assertRaises(ContractError):
            parse_overlay_config(bad_endpoint)

    def test_validate_public_hygiene_rejects_secrets_and_private_ips(self) -> None:
        private_v4 = ".".join(("192", "168", "1", "10"))
        loopback_v4 = ".".join(("127", "0", "0", "1"))
        token_sk = "sk-" + "a" * 24
        token_gh = "ghp_" + "a" * 36
        token_aws = "AKIA" + "0" * 16

        for bad in (
            f"endpoint={private_v4}",
            f"http://{loopback_v4}:8080/v1",
            "https://[::1]:8080/v1",
            "https://localhost:8080/v1",
            "https://user:pass@example.com/v1",
            {"nested": [token_sk]},
            {"nested": token_gh},
            {"nested": token_aws},
        ):
            with self.assertRaises(ContractError):
                validate_public_hygiene(bad)

        record: TrajectoryRecord = parse_trajectory_record(_sample_trajectory())
        self.assertTrue(record.scrubbed)

    def test_parse_multi_agent_overlay_and_adapter_manifest(self) -> None:
        multi_path = REPO_ROOT / "overlays" / "example" / "multi-agent.overlay.example.json"
        overlay = parse_overlay_config(parse_json_file(multi_path))
        self.assertTrue(overlay.slots[SlotId("slot-codex")].enabled)
        self.assertTrue(overlay.slots[SlotId("slot-antigravity")].enabled)
        self.assertTrue(overlay.slots[SlotId("slot-opencode")].enabled)
        self.assertTrue(overlay.slots[SlotId("slot-pi")].enabled)
        self.assertFalse(overlay.slots[SlotId("slot-claude")].enabled)
        self.assertEqual(
            overlay.slots[SlotId("slot-codex")].factory_keeper,
            ("/opt/factory-harness/plugin", "keeper", "codex-cli-v1"),
        )
        self.assertEqual(
            overlay.slots[SlotId("slot-claude")].factory_keeper,
            ("/opt/factory-harness/plugin", "keeper", "claude-cli-v1", "--include-optional"),
        )

        bad_keeper_overlay: dict[str, object] = {
            "schema_version": "1.0",
            "overlay_id": "bad-keeper",
            "slots": {
                "slot-codex": {
                    "endpoint_ref": "cli://codex",
                    "model_ref": "${CONDUCTOR_CODEX_MODEL}",
                    "api_key_env": None,
                    "adapter": "codex-cli-v1",
                    "factory_keeper": [],
                }
            },
        }
        with self.assertRaises(ContractError):
            parse_overlay_config(bad_keeper_overlay)

        valid_manifest: dict[str, object] = {
            "schema_version": "1.0",
            "adapter_id": "custom-cli-v1",
            "harness_family": "custom",
            "protocol_version": 1,
            "auth_mode": "oauth_subscription",
            "optional_separate": False,
            "capabilities": ["streaming", "tool_calls"],
            "entry_point": "my_pkg.adapter:create_adapter",
            "default_harness_name": "custom",
            "default_adapter_cmd": ["/opt/factory-harness/plugin", "run", "custom-cli-v1"],
            "default_keeper_cmd": ["/opt/factory-harness/plugin", "keeper", "custom-cli-v1"],
            "required_env_vars": ["CUSTOM_MODEL_REF"],
            "description": "Custom adapter manifest.",
        }
        parsed = parse_adapter_plugin_manifest(valid_manifest)
        self.assertEqual(str(parsed.adapter_id), "custom-cli-v1")
        self.assertEqual(parsed.default_harness_name, "custom")
        self.assertEqual(
            parsed.default_keeper_cmd,
            ("/opt/factory-harness/plugin", "keeper", "custom-cli-v1"),
        )

        bad_harness = dict(valid_manifest)
        bad_harness["default_harness_name"] = "BAD NAME"
        with self.assertRaises(ContractError):
            parse_adapter_plugin_manifest(bad_harness)

        bad_entry = dict(valid_manifest)
        bad_entry["entry_point"] = "not-a-valid-ref"
        with self.assertRaises(ContractError):
            parse_adapter_plugin_manifest(bad_entry)

        dup_caps = dict(valid_manifest)
        dup_caps["capabilities"] = ["streaming", "streaming"]
        with self.assertRaises(ContractError):
            parse_adapter_plugin_manifest(dup_caps)
