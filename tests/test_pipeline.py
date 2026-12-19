from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

from open_conductor.adapters import create_default_registry
from open_conductor.pipeline import filter_policy_by_overlay, run_pipeline_cycle
from open_conductor.types import (
    CompactionConfig,
    ContractError,
    EvolutionGateConfig,
    HarnessConfig,
    HarnessPart,
    LocalSlotBinding,
    OverlayConfig,
    PolicyId,
    RouterPolicy,
    SlotId,
    SlotSpec,
    TaskKey,
)
from open_conductor.vault import TrajectoryVault


def _router_policy() -> RouterPolicy:
    return RouterPolicy(
        schema_version="1.0",
        policy_id=PolicyId("ucb1-v1"),
        exploration_c=1.414,
        slots=(
            SlotSpec(
                slot_id=SlotId("slot-primary"),
                priority=1,
                max_consecutive_failures=3,
                cooldown_seconds=60,
                rate_limit_backoff_seconds=30,
            ),
            SlotSpec(
                slot_id=SlotId("slot-fast"),
                priority=2,
                max_consecutive_failures=3,
                cooldown_seconds=60,
                rate_limit_backoff_seconds=30,
            ),
            SlotSpec(
                slot_id=SlotId("slot-local"),
                priority=3,
                max_consecutive_failures=3,
                cooldown_seconds=60,
                rate_limit_backoff_seconds=30,
            ),
        ),
        fallback_order=(
            SlotId("slot-local"),
            SlotId("slot-primary"),
            SlotId("slot-fast"),
        ),
    )


def _remote_only_overlay() -> OverlayConfig:
    return OverlayConfig(
        schema_version="1.0",
        overlay_id="remote-only-vm",
        slots=MappingProxyType(
            {
                SlotId("slot-primary"): LocalSlotBinding(
                    endpoint_ref="${CONDUCTOR_PRIMARY_ENDPOINT}",
                    model_ref="${CONDUCTOR_PRIMARY_MODEL}",
                    api_key_env="CONDUCTOR_PRIMARY_API_KEY",
                    adapter="http-chat-v1",
                ),
                SlotId("slot-fast"): LocalSlotBinding(
                    endpoint_ref="${CONDUCTOR_FAST_ENDPOINT}",
                    model_ref="${CONDUCTOR_FAST_MODEL}",
                    api_key_env="CONDUCTOR_FAST_API_KEY",
                    adapter="http-chat-v1",
                ),
            }
        ),
    )


def _harness_config() -> HarnessConfig:
    parts = MappingProxyType(
        {
            HarnessPart.INSTRUCTIONS: "AGENTS.md",
            HarnessPart.SKILLS: ".agents/skills",
            HarnessPart.TOOLS: "harness/tools.json",
            HarnessPart.HOOKS: "harness/hooks.json",
            HarnessPart.EVAL_GATES: "harness/eval_gates.json",
            HarnessPart.ROUTING_POLICY: "harness/routing_policy.json",
            HarnessPart.PITFALLS: "PITFALLS.md",
            HarnessPart.RUNBOOK: "RUNBOOK.md",
        }
    )
    return HarnessConfig(
        schema_version="1.0",
        parts=parts,
        compaction=CompactionConfig(
            prune_after_days=30,
            pitfalls_file="PITFALLS.md",
            runbook_file="RUNBOOK.md",
        ),
        evolution=EvolutionGateConfig(
            golden_min_pass_rate=0.95,
            holdout_min_pass_rate=0.9,
            max_regression_delta=0.02,
        ),
    )


class TestPipeline(unittest.TestCase):
    def test_filter_policy_by_overlay_skips_absent_local_slot(self) -> None:
        policy = _router_policy()
        filtered, skipped = filter_policy_by_overlay(policy, _remote_only_overlay())
        self.assertEqual(skipped, (SlotId("slot-local"),))
        self.assertEqual(
            tuple(slot.slot_id for slot in filtered.slots),
            (SlotId("slot-primary"), SlotId("slot-fast")),
        )
        self.assertEqual(
            filtered.fallback_order,
            (SlotId("slot-primary"), SlotId("slot-fast")),
        )

        only_local_fallback = RouterPolicy(
            schema_version="1.0",
            policy_id=policy.policy_id,
            exploration_c=policy.exploration_c,
            slots=policy.slots,
            fallback_order=(SlotId("slot-local"),),
        )
        rebuilt, rebuilt_skipped = filter_policy_by_overlay(
            only_local_fallback, _remote_only_overlay()
        )
        self.assertEqual(rebuilt_skipped, (SlotId("slot-local"),))
        self.assertEqual(
            rebuilt.fallback_order,
            (SlotId("slot-primary"), SlotId("slot-fast")),
        )

        disjoint_overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="other",
            slots=MappingProxyType(
                {
                    SlotId("slot-other"): LocalSlotBinding(
                        endpoint_ref="${OTHER_ENDPOINT}",
                        model_ref="${OTHER_MODEL}",
                        api_key_env=None,
                        adapter="http-chat-v1",
                    )
                }
            ),
        )
        with self.assertRaises(ContractError):
            filter_policy_by_overlay(policy, disjoint_overlay)

    def test_run_pipeline_cycle_end_to_end_without_local_inference(self) -> None:
        token = "sk-" + "g" * 24
        now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
        raw_factory_records: list[dict[str, object]] = [
            {
                "id": "ev_00",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-18T11:55:00Z",
                "type": "delta",
                "payload": {"text": "stream"},
            },
            {
                "id": "ev_01",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 2,
                "at": "2026-12-18T11:55:01Z",
                "type": "step_end",
                "payload": {"kind": "verify", "ok": False, "latency_ms": 40},
            },
            {
                "id": "ev_01_dup",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 2,
                "at": "2026-12-18T11:55:01Z",
                "type": "step_end",
                "payload": {"kind": "verify", "ok": False, "latency_ms": 40},
            },
            {
                "id": "ev_02",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 3,
                "at": "2026-12-18T11:55:02Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 0},
            },
            {
                "id": "ev_03",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 4,
                "at": "2026-12-18T11:58:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            root.mkdir()
            vault_path = Path(tmpdir) / "vault.jsonl"

            report = run_pipeline_cycle(
                _router_policy(),
                _harness_config(),
                vault_path,
                root,
                overlay=_remote_only_overlay(),
                raw_factory_records=raw_factory_records,
                ingest_task_key=TaskKey(f"factory/t10 token {token} dev@example.com"),
                now=now,
                local_distillation_slot=SlotId("slot-local"),
            )
            self.assertEqual(report.imported_records, 2)
            self.assertEqual(report.vault_added, 2)
            self.assertEqual(report.vault_total, 2)
            self.assertEqual(report.admitted_count, 0)
            self.assertEqual(report.active_slots, (SlotId("slot-primary"), SlotId("slot-fast")))
            self.assertEqual(report.skipped_unbound_slots, (SlotId("slot-local"),))
            self.assertIn(report.selected_slot, (SlotId("slot-primary"), SlotId("slot-fast")))
            self.assertEqual(report.compaction_files_written, ("PITFALLS.md", "RUNBOOK.md"))
            self.assertEqual(report.replay_samples, 1)
            self.assertEqual(report.evolution_proposals, 1)
            self.assertFalse(report.distillation_ready)

            vault_records = TrajectoryVault(vault_path).load_all()
            self.assertEqual(len(vault_records), 2)
            for rec in vault_records:
                self.assertTrue(rec.scrubbed)
                self.assertNotIn(token, str(rec.task_key))
                self.assertNotIn("dev@example.com", str(rec.task_key))

            second_report = run_pipeline_cycle(
                _router_policy(),
                _harness_config(),
                vault_path,
                root,
                overlay=_remote_only_overlay(),
                now=now,
                local_distillation_slot=SlotId("slot-local"),
            )
            self.assertEqual(second_report.imported_records, 0)
            self.assertEqual(second_report.vault_added, 0)
            self.assertEqual(second_report.compaction_files_written, ())
            self.assertFalse(second_report.distillation_ready)

    def test_multi_agent_cycle_skips_disabled_claude_slot(self) -> None:
        policy = RouterPolicy(
            schema_version="1.0",
            policy_id=PolicyId("ucb1-multi"),
            exploration_c=1.0,
            slots=(
                SlotSpec(SlotId("slot-codex"), 1, 3, 60, 30),
                SlotSpec(SlotId("slot-antigravity"), 2, 3, 60, 30),
                SlotSpec(SlotId("slot-pi"), 3, 3, 60, 30),
                SlotSpec(SlotId("slot-claude"), 4, 3, 60, 30),
            ),
            fallback_order=(
                SlotId("slot-claude"),
                SlotId("slot-codex"),
                SlotId("slot-antigravity"),
                SlotId("slot-pi"),
            ),
        )
        overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="multi-no-claude",
            slots=MappingProxyType(
                {
                    SlotId("slot-codex"): LocalSlotBinding(
                        endpoint_ref="cli://codex",
                        model_ref="${CONDUCTOR_CODEX_MODEL}",
                        api_key_env=None,
                        adapter="codex-cli-v1",
                        enabled=True,
                        harness_name="codex",
                    ),
                    SlotId("slot-antigravity"): LocalSlotBinding(
                        endpoint_ref="cli://antigravity",
                        model_ref="${CONDUCTOR_AGY_MODEL}",
                        api_key_env=None,
                        adapter="antigravity-cli-v1",
                        enabled=True,
                        harness_name="agy",
                    ),
                    SlotId("slot-pi"): LocalSlotBinding(
                        endpoint_ref="${CONDUCTOR_PI_ENDPOINT}",
                        model_ref="${CONDUCTOR_PI_MODEL}",
                        api_key_env="CONDUCTOR_PI_API_KEY",
                        adapter="pi-sdk-v1",
                        enabled=True,
                        harness_name="pi",
                    ),
                    SlotId("slot-claude"): LocalSlotBinding(
                        endpoint_ref="cli://claude",
                        model_ref="${CONDUCTOR_CLAUDE_MODEL}",
                        api_key_env=None,
                        adapter="claude-cli-v1",
                        enabled=False,
                        harness_name="claude",
                    ),
                }
            ),
        )
        reg = create_default_registry(discover_entry_points=False)
        filtered, skipped = filter_policy_by_overlay(policy, overlay, registry=reg)
        self.assertEqual(skipped, (SlotId("slot-claude"),))
        self.assertEqual(
            filtered.fallback_order,
            (SlotId("slot-codex"), SlotId("slot-antigravity"), SlotId("slot-pi")),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            root.mkdir()
            report = run_pipeline_cycle(
                policy,
                _harness_config(),
                Path(tmpdir) / "vault.jsonl",
                root,
                overlay=overlay,
                registry=reg,
                raw_factory_records=[
                    {
                        "id": "ev_multi_1",
                        "turn": "tu_multi_1",
                        "source": "adapter",
                        "at": "2026-12-19T10:00:00Z",
                        "type": "turn_end",
                        "payload": {"outcome": "completed"},
                    }
                ],
                ingest_slot_id=SlotId("slot-codex"),
                now=datetime(2026, 12, 19, 10, 5, 0, tzinfo=UTC),
            )
            self.assertEqual(report.imported_records, 1)
            self.assertEqual(report.skipped_unbound_slots, (SlotId("slot-claude"),))
            self.assertNotEqual(report.selected_slot, SlotId("slot-claude"))
