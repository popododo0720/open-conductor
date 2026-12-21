from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType

from open_conductor.adapters import create_default_registry
from open_conductor.compaction import (
    GUIDANCE_BLOCK_END,
    GUIDANCE_BLOCK_START,
    merge_compacted_instructions,
)
from open_conductor.evolution import dream_rsi_offline_replay, propose_harness_mutations
from open_conductor.factory_client import (
    FactoryAgentSummary,
    FactoryApiClient,
    FactoryClientConfig,
    FactoryLoginSummary,
)
from open_conductor.pipeline import (
    apply_route_to_factory,
    filter_policy_by_overlay,
    filter_ready_slots,
    map_agents_to_slots,
    resolve_agent_slot_map,
    run_pipeline_cycle,
    verify_factory_live,
)
from open_conductor.types import (
    AttemptId,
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

    def test_map_agents_to_slots_and_verify_factory_live(self) -> None:
        overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="multi-live",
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
                    SlotId("slot-opencode"): LocalSlotBinding(
                        endpoint_ref="cli://opencode",
                        model_ref="${CONDUCTOR_OMO_MODEL}",
                        api_key_env=None,
                        adapter="opencode-cli-v1",
                        enabled=True,
                        harness_name="omo",
                    ),
                    SlotId("slot-pi"): LocalSlotBinding(
                        endpoint_ref="${CONDUCTOR_PI_ENDPOINT}",
                        model_ref="deepseek/deepseek-chat",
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
        agents = (
            FactoryAgentSummary("ag_codex", "plug-codex", "codex", "default"),
            FactoryAgentSummary("ag_agy", "plug-agy", "agy", "default"),
            FactoryAgentSummary("ag_omo", "plug-omo", "omo", "opencode/big-pickle"),
            FactoryAgentSummary("ag_pi", "plug-pi", "pi", "deepseek/deepseek-chat"),
            FactoryAgentSummary("ag_del", "old-codex", "codex", "default", deleted=True),
        )
        reg = create_default_registry(discover_entry_points=False)
        mapped = map_agents_to_slots(agents, overlay, registry=reg)
        self.assertEqual(
            mapped,
            {
                "ag_codex": SlotId("slot-codex"),
                "ag_agy": SlotId("slot-antigravity"),
                "ag_omo": SlotId("slot-opencode"),
                "ag_pi": SlotId("slot-pi"),
            },
        )

        class _VerifyHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/api/v1/agents"):
                    body: dict[str, object] = {
                        "agents": [
                            {
                                "id": "ag_codex",
                                "name": "plug-codex",
                                "harness": "codex",
                                "model": "default",
                            },
                            {
                                "id": "ag_agy",
                                "name": "plug-agy",
                                "harness": "agy",
                                "model": "default",
                            },
                            {
                                "id": "ag_omo",
                                "name": "plug-omo",
                                "harness": "omo",
                                "model": "opencode/big-pickle",
                            },
                            {
                                "id": "ag_pi",
                                "name": "plug-pi",
                                "harness": "pi",
                                "model": "deepseek/deepseek-chat",
                            },
                        ],
                        "next": "",
                        "end": True,
                    }
                elif self.path.startswith("/api/v1/logins"):
                    body = {"logins": []}
                elif self.path.startswith("/api/v1/records"):
                    body = {
                        "records": [
                            {
                                "id": 1,
                                "agent": "ag_omo",
                                "turn": "tu_1",
                                "source": "adapter",
                                "pod_run": "pr_1",
                                "seq": 1,
                                "at": "2026-12-19T11:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                            {
                                "id": 2,
                                "agent": "ag_codex",
                                "turn": "tu_2",
                                "source": "adapter",
                                "pod_run": "pr_2",
                                "seq": 1,
                                "at": "2026-12-19T11:00:01Z",
                                "type": "turn_end",
                                "payload": {"outcome": "auth_required"},
                            },
                        ],
                        "next": 3,
                        "end": True,
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _VerifyHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            live = verify_factory_live(client, overlay, registry=reg)
            self.assertTrue(live.ok)
            self.assertEqual(live.agents_count, 4)
            self.assertEqual(live.active_harnesses, ("agy", "codex", "omo", "pi"))
            self.assertEqual(live.missing_harnesses, ())
            self.assertEqual(live.unexpected_disabled_harnesses, ())
            self.assertEqual(live.converted_trajectories, 2)
            self.assertEqual(live.fallback_triggers, ("auth_required",))
        finally:
            server.shutdown()
            server.server_close()

        policy = RouterPolicy(
            schema_version="1.0",
            policy_id=PolicyId("ucb1-multi"),
            exploration_c=1.0,
            slots=(
                SlotSpec(SlotId("slot-codex"), 1, 3, 60, 30),
                SlotSpec(SlotId("slot-antigravity"), 2, 3, 60, 30),
                SlotSpec(SlotId("slot-opencode"), 3, 3, 60, 30),
                SlotSpec(SlotId("slot-pi"), 4, 3, 60, 30),
                SlotSpec(SlotId("slot-claude"), 5, 3, 60, 30),
            ),
            fallback_order=(
                SlotId("slot-codex"),
                SlotId("slot-antigravity"),
                SlotId("slot-opencode"),
                SlotId("slot-pi"),
                SlotId("slot-claude"),
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            root.mkdir()
            vault_path = Path(tmpdir) / "vault.jsonl"
            run_pipeline_cycle(
                policy,
                _harness_config(),
                vault_path,
                root,
                overlay=overlay,
                registry=reg,
                agent_slot_map=mapped,
                raw_factory_records=[
                    {
                        "id": 10,
                        "agent": "ag_codex",
                        "turn": "tu_10",
                        "source": "adapter",
                        "pod_run": "pr_c",
                        "seq": 1,
                        "at": "2026-12-19T11:00:00Z",
                        "type": "turn_end",
                        "payload": {"outcome": "completed"},
                    },
                    {
                        "id": 11,
                        "agent": "ag_pi",
                        "turn": "tu_11",
                        "source": "adapter",
                        "pod_run": "pr_p",
                        "seq": 1,
                        "at": "2026-12-19T11:00:01Z",
                        "type": "turn_end",
                        "payload": {"outcome": "completed"},
                    },
                ],
                now=datetime(2026, 12, 19, 11, 5, 0, tzinfo=UTC),
            )
            slots_seen = {rec.slot_id for rec in TrajectoryVault(vault_path).load_all()}
            self.assertEqual(slots_seen, {SlotId("slot-codex"), SlotId("slot-pi")})

    def test_filter_ready_slots_and_fallback_when_all_unready(self) -> None:
        policy = RouterPolicy(
            schema_version="1.0",
            policy_id=PolicyId("ucb1-ready"),
            exploration_c=1.0,
            slots=(
                SlotSpec(SlotId("slot-codex"), 1, 3, 60, 30),
                SlotSpec(SlotId("slot-antigravity"), 2, 3, 60, 30),
                SlotSpec(SlotId("slot-opencode"), 3, 3, 60, 30),
            ),
            fallback_order=(
                SlotId("slot-antigravity"),
                SlotId("slot-codex"),
                SlotId("slot-opencode"),
            ),
        )
        overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="ready-check",
            slots=MappingProxyType(
                {
                    SlotId("slot-codex"): LocalSlotBinding(
                        endpoint_ref="cli://codex",
                        model_ref="gpt-example",
                        api_key_env=None,
                        adapter="codex-cli-v1",
                        harness_name="codex",
                    ),
                    SlotId("slot-antigravity"): LocalSlotBinding(
                        endpoint_ref="cli://antigravity",
                        model_ref="agy-example",
                        api_key_env=None,
                        adapter="antigravity-cli-v1",
                        harness_name="agy",
                    ),
                    SlotId("slot-opencode"): LocalSlotBinding(
                        endpoint_ref="cli://opencode",
                        model_ref="omo-example",
                        api_key_env=None,
                        adapter="opencode-cli-v1",
                        harness_name="omo",
                    ),
                }
            ),
        )
        reg = create_default_registry(discover_entry_points=False)
        logins = (
            FactoryLoginSummary("lg_c", "codex", "grp-codex", "ready"),
            FactoryLoginSummary("lg_a", "agy", "grp-agy", "needs_human"),
            FactoryLoginSummary("lg_o", "omo", "grp-omo", "cooling"),
        )
        filtered, unready = filter_ready_slots(policy, overlay, logins, registry=reg)
        self.assertEqual(tuple(s.slot_id for s in filtered.slots), (SlotId("slot-codex"),))
        self.assertEqual(
            unready,
            (SlotId("slot-antigravity"), SlotId("slot-opencode")),
        )
        self.assertEqual(filtered.fallback_order, (SlotId("slot-codex"),))

        all_down = (
            FactoryLoginSummary("lg_c", "codex", "grp-codex", "needs_human"),
            FactoryLoginSummary("lg_a", "agy", "grp-agy", "needs_human"),
            FactoryLoginSummary("lg_o", "omo", "grp-omo", "needs_human"),
        )
        fallback_policy, all_unready = filter_ready_slots(policy, overlay, all_down, registry=reg)
        self.assertEqual(fallback_policy, policy)
        self.assertEqual(
            all_unready,
            (
                SlotId("slot-codex"),
                SlotId("slot-antigravity"),
                SlotId("slot-opencode"),
            ),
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
                factory_logins=logins,
                next_cursor="42",
                now=datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC),
            )
            self.assertEqual(report.selected_slot, SlotId("slot-codex"))
            self.assertEqual(
                report.unready_slots,
                (SlotId("slot-antigravity"), SlotId("slot-opencode")),
            )
            self.assertEqual(report.next_cursor, "42")

    def test_apply_route_to_factory_patches_same_harness_only(self) -> None:
        patched_calls: list[tuple[str, dict[str, object]]] = []

        class _PatchHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_PATCH(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(raw_obj, dict)
                patched_calls.append((self.path, {str(k): v for k, v in raw_obj.items()}))
                reply = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _PatchHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            overlay = OverlayConfig(
                schema_version="1.0",
                overlay_id="route-apply",
                slots=MappingProxyType(
                    {
                        SlotId("slot-codex"): LocalSlotBinding(
                            endpoint_ref="cli://codex",
                            model_ref="target-model-v2",
                            api_key_env=None,
                            adapter="codex-cli-v1",
                            harness_name="codex",
                        ),
                        SlotId("slot-opencode"): LocalSlotBinding(
                            endpoint_ref="cli://opencode",
                            model_ref="${CONDUCTOR_OMO_MODEL}",
                            api_key_env=None,
                            adapter="opencode-cli-v1",
                            harness_name="omo",
                        ),
                    }
                ),
            )
            agents = (
                FactoryAgentSummary("ag_c1", "codex-1", "codex", "old-model"),
                FactoryAgentSummary("ag_c2", "codex-2", "codex", "target-model-v2"),
                FactoryAgentSummary("ag_c3", "codex-3", "codex", "old-model", deleted=True),
                FactoryAgentSummary("ag_o1", "omo-1", "omo", "other-model"),
            )
            reg = create_default_registry(discover_entry_points=False)
            patched = apply_route_to_factory(
                client, agents, overlay, SlotId("slot-codex"), registry=reg
            )
            self.assertEqual(patched, ("ag_c1",))
            self.assertEqual(
                patched_calls,
                [("/api/v1/agents/ag_c1", {"model": "target-model-v2"})],
            )
            skipped_env_ref = apply_route_to_factory(
                client, agents, overlay, SlotId("slot-opencode"), registry=reg
            )
            self.assertEqual(skipped_env_ref, ())
        finally:
            server.shutdown()
            server.server_close()

    def test_incremental_multi_cycle_retry_preserves_lineage_and_emits_proposals(self) -> None:
        policy = _router_policy()
        overlay = _remote_only_overlay()
        harness_cfg = _harness_config()
        reg = create_default_registry(discover_entry_points=False)

        cycle1_raw: list[dict[str, object]] = [
            {
                "id": 10,
                "agent": "ag_primary",
                "turn": "tu_retry_1",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-20T12:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 30},
            }
        ]
        cycle2_raw: list[dict[str, object]] = [
            {
                "id": 11,
                "agent": "ag_primary",
                "turn": "tu_retry_1",
                "source": "adapter",
                "pod_run": "pr_02",
                "seq": 1,
                "at": "2026-12-20T12:01:00Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            root = Path(tmpdir) / "repo"
            root.mkdir()

            r1 = run_pipeline_cycle(
                policy,
                harness_cfg,
                vault_path,
                root,
                overlay=overlay,
                registry=reg,
                raw_factory_records=cycle1_raw,
                now=datetime(2026, 12, 20, 12, 0, 30, tzinfo=UTC),
            )
            self.assertEqual(r1.vault_added, 1)
            self.assertEqual(r1.vault_total, 1)

            r2 = run_pipeline_cycle(
                policy,
                harness_cfg,
                vault_path,
                root,
                overlay=overlay,
                registry=reg,
                raw_factory_records=cycle2_raw,
                now=datetime(2026, 12, 20, 12, 1, 30, tzinfo=UTC),
            )
            self.assertEqual(r2.vault_added, 1)
            self.assertEqual(r2.vault_total, 2)
            self.assertEqual(r2.replay_samples, 1)
            self.assertEqual(r2.evolution_proposals, 1)

            stored = TrajectoryVault(vault_path).load_all()
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored[0].attempt_id, AttemptId("tu_retry_1.a1"))
            self.assertIsNone(stored[0].parent_attempt_id)
            self.assertEqual(stored[1].attempt_id, AttemptId("tu_retry_1.a2"))
            self.assertEqual(stored[1].parent_attempt_id, AttemptId("tu_retry_1.a1"))

            r3 = run_pipeline_cycle(
                policy,
                harness_cfg,
                vault_path,
                root,
                overlay=overlay,
                registry=reg,
                raw_factory_records=cycle2_raw,
                now=datetime(2026, 12, 20, 12, 2, 0, tzinfo=UTC),
            )
            self.assertEqual(r3.vault_added, 0)
            self.assertEqual(r3.vault_total, 2)

    def test_resolve_agent_slot_map_deleted_created_and_http_lookup(self) -> None:
        overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="t16-resolve",
            slots=MappingProxyType(
                {
                    SlotId("slot-codex"): LocalSlotBinding(
                        endpoint_ref="cli://codex",
                        model_ref="codex-m",
                        api_key_env=None,
                        adapter="codex-cli-v1",
                        harness_name="codex",
                    ),
                    SlotId("slot-omp"): LocalSlotBinding(
                        endpoint_ref="cli://omp",
                        model_ref="omp-m",
                        api_key_env=None,
                        adapter="omp-cli-v1",
                        harness_name="omp",
                    ),
                    SlotId("slot-opencode"): LocalSlotBinding(
                        endpoint_ref="cli://opencode",
                        model_ref="omo-m",
                        api_key_env=None,
                        adapter="opencode-cli-v1",
                        harness_name="omo",
                    ),
                }
            ),
        )
        reg = create_default_registry(discover_entry_points=False)

        class _LookupHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/v1/agents/ag_hist":
                    body = json.dumps(
                        {
                            "id": "ag_hist",
                            "name": "hist-omo",
                            "harness": "omo",
                            "model": "omo-m",
                            "deleted_at": "2026-12-20T00:00:00Z",
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _LookupHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            agents = (
                FactoryAgentSummary("ag_del", "del-codex", "codex", "codex-m", deleted=True),
            )
            raw_records: list[dict[str, object]] = [
                {
                    "id": 1,
                    "agent": "ag_created",
                    "source": "server",
                    "at": "2026-12-20T12:00:00Z",
                    "type": "agent_created",
                    "payload": {"harness": "omp", "model": "omp-m"},
                },
                {
                    "id": 2,
                    "agent": "ag_hist",
                    "turn": "tu_h",
                    "source": "adapter",
                    "at": "2026-12-20T12:01:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed"},
                },
                {
                    "id": 3,
                    "agent": "ag_404",
                    "turn": "tu_404",
                    "source": "adapter",
                    "at": "2026-12-20T12:02:00Z",
                    "type": "turn_end",
                    "payload": {"outcome": "completed"},
                },
            ]
            resolved = resolve_agent_slot_map(
                overlay,
                agents=agents,
                raw_records=raw_records,
                client=client,
                registry=reg,
            )
            self.assertEqual(resolved["ag_del"], SlotId("slot-codex"))
            self.assertEqual(resolved["ag_created"], SlotId("slot-omp"))
            self.assertEqual(resolved["ag_hist"], SlotId("slot-opencode"))
            self.assertNotIn("ag_404", resolved)
        finally:
            server.shutdown()
            server.server_close()

    def test_run_pipeline_cycle_all_slots_circuit_open_and_verify_drops_unmapped(self) -> None:
        policy = _router_policy()
        overlay = _remote_only_overlay()
        harness_cfg = _harness_config()
        reg = create_default_registry(discover_entry_points=False)

        raw_records: list[dict[str, object]] = [
            {
                "id": 1,
                "agent": "ag_p",
                "turn": "tu_p",
                "source": "adapter",
                "pod_run": "pr_1",
                "seq": 1,
                "at": "2026-12-20T12:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 300},
            },
            {
                "id": 2,
                "agent": "ag_f",
                "turn": "tu_f",
                "source": "adapter",
                "pod_run": "pr_2",
                "seq": 1,
                "at": "2026-12-20T12:00:05Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 300},
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            root = Path(tmpdir) / "repo"
            root.mkdir()
            report = run_pipeline_cycle(
                policy,
                harness_cfg,
                vault_path,
                root,
                overlay=overlay,
                registry=reg,
                raw_factory_records=raw_records,
                agent_slot_map={
                    "ag_p": SlotId("slot-primary"),
                    "ag_f": SlotId("slot-fast"),
                },
                drop_unmapped_agents=True,
                now=datetime(2026, 12, 20, 12, 0, 30, tzinfo=UTC),
            )
            self.assertEqual(report.route_reason, "all-slots-circuit-open")
            self.assertEqual(report.selected_slot, SlotId("slot-primary"))

        class _VerifyHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/api/v1/agents?"):
                    body: dict[str, object] = {
                        "agents": [
                            {
                                "id": "ag_codex",
                                "name": "codex-1",
                                "harness": "codex",
                                "model": "codex-m",
                            }
                        ],
                        "next": "",
                        "end": True,
                    }
                elif self.path == "/api/v1/logins":
                    body = {"logins": []}
                elif self.path.startswith("/api/v1/records?"):
                    body = {
                        "records": [
                            {
                                "id": 10,
                                "agent": "ag_codex",
                                "turn": "tu_1",
                                "source": "adapter",
                                "at": "2026-12-20T12:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                            {
                                "id": 11,
                                "agent": "ag_missing",
                                "turn": "tu_2",
                                "source": "adapter",
                                "at": "2026-12-20T12:01:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                        ],
                        "next": 11,
                        "end": True,
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        verify_overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="verify-drop",
            slots=MappingProxyType(
                {
                    SlotId("slot-codex"): LocalSlotBinding(
                        endpoint_ref="cli://codex",
                        model_ref="codex-m",
                        api_key_env=None,
                        adapter="codex-cli-v1",
                        harness_name="codex",
                    )
                }
            ),
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), _VerifyHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            live = verify_factory_live(client, verify_overlay, registry=reg)
            self.assertEqual(live.converted_trajectories, 1)
            self.assertEqual(live.unmapped_agent_records, 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_run_pipeline_cycle_records_tunable_policy_params_on_vault_trajectories(self) -> None:
        raw_records: list[dict[str, object]] = [
            {
                "id": 70,
                "agent": "ag_01",
                "turn": "tu_evo_1",
                "source": "adapter",
                "pod_run": "pr_e1",
                "seq": 1,
                "at": "2026-12-20T12:00:00Z",
                "type": "turn_end",
                "payload": {"outcome": "limited", "retry_after_s": 30},
            },
            {
                "id": 71,
                "agent": "ag_01",
                "turn": "tu_evo_1",
                "source": "adapter",
                "pod_run": "pr_e2",
                "seq": 1,
                "at": "2026-12-20T12:01:00Z",
                "type": "turn_end",
                "payload": {
                    "outcome": "completed",
                    "policy_params": {"exploration_c": 1.2},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "repo"
            root.mkdir()
            (root / "AGENTS.md").write_text("# Agents\nConcise rules.\n", encoding="utf-8")
            vault_path = Path(tmpdir) / "vault.jsonl"

            report = run_pipeline_cycle(
                _router_policy(),
                _harness_config(),
                vault_path,
                root,
                overlay=_remote_only_overlay(),
                raw_factory_records=raw_records,
                now=datetime(2026, 12, 20, 12, 5, 0, tzinfo=UTC),
            )
            self.assertEqual(report.replay_samples, 1)
            self.assertEqual(report.evolution_proposals, 1)

            stored = TrajectoryVault(vault_path).load_all()
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored[0].policy_params["exploration_c"], 1.414)
            self.assertEqual(stored[1].policy_params["exploration_c"], 1.2)
            self.assertIn("harness_revision", stored[1].policy_params)
            self.assertIn("prompt_revision", stored[1].policy_params)
            self.assertNotEqual(stored[1].policy_params["prompt_revision"], "missing")

            samples = dream_rsi_offline_replay(stored)
            proposals = propose_harness_mutations(samples)
            self.assertEqual(len(proposals), 1)
            self.assertEqual(proposals[0].target_part, HarnessPart.ROUTING_POLICY)
            self.assertEqual(dict(proposals[0].patch), {"exploration_c": 1.2})

    def test_apply_route_to_factory_injects_instructions_idempotently(self) -> None:
        patched_calls: list[tuple[str, dict[str, object]]] = []

        class _InstrPatchHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_PATCH(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(raw_obj, dict)
                patched_calls.append((self.path, {str(k): v for k, v in raw_obj.items()}))
                reply = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _InstrPatchHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            overlay = OverlayConfig(
                schema_version="1.0",
                overlay_id="route-instr",
                slots=MappingProxyType(
                    {
                        SlotId("slot-codex"): LocalSlotBinding(
                            endpoint_ref="cli://codex",
                            model_ref="target-model-v2",
                            api_key_env=None,
                            adapter="codex-cli-v1",
                            harness_name="codex",
                        ),
                    }
                ),
            )
            guidance_v1 = "[Open-Conductor Compacted Guidance]\nPitfalls:\n- task: avoid timeout"
            guidance_v2 = "[Open-Conductor Compacted Guidance]\nRunbook:\n- task: run check.sh"
            base_role = "You are a Go specialist."
            expected_none = merge_compacted_instructions(None, guidance_v1)
            expected_base = merge_compacted_instructions(base_role, guidance_v1)
            expected_base_v2 = merge_compacted_instructions(expected_base, guidance_v2)
            assert expected_none is not None
            assert expected_base is not None
            assert expected_base_v2 is not None
            agents = (
                FactoryAgentSummary(
                    "ag_needs_instr",
                    "codex-1",
                    "codex",
                    "target-model-v2",
                    instructions=None,
                ),
                FactoryAgentSummary(
                    "ag_with_base",
                    "codex-2",
                    "codex",
                    "target-model-v2",
                    instructions=base_role,
                ),
                FactoryAgentSummary(
                    "ag_same",
                    "codex-3",
                    "codex",
                    "target-model-v2",
                    instructions=expected_base,
                ),
            )
            reg = create_default_registry(discover_entry_points=False)
            patched = apply_route_to_factory(
                client,
                agents,
                overlay,
                SlotId("slot-codex"),
                registry=reg,
                instructions=guidance_v1,
            )
            self.assertEqual(patched, ("ag_needs_instr", "ag_with_base"))
            self.assertEqual(
                patched_calls,
                [
                    (
                        "/api/v1/agents/ag_needs_instr",
                        {"model": "target-model-v2", "instructions": expected_none},
                    ),
                    (
                        "/api/v1/agents/ag_with_base",
                        {"model": "target-model-v2", "instructions": expected_base},
                    ),
                ],
            )
            self.assertTrue(expected_base.startswith(f"{base_role}\n\n{GUIDANCE_BLOCK_START}\n"))
            self.assertTrue(expected_base.endswith(f"\n{GUIDANCE_BLOCK_END}"))

            patched_calls.clear()
            updated_agents = (
                FactoryAgentSummary(
                    "ag_with_base",
                    "codex-2",
                    "codex",
                    "target-model-v2",
                    instructions=expected_base,
                ),
            )
            patched_v2 = apply_route_to_factory(
                client,
                updated_agents,
                overlay,
                SlotId("slot-codex"),
                registry=reg,
                instructions=guidance_v2,
            )
            self.assertEqual(patched_v2, ("ag_with_base",))
            self.assertEqual(
                patched_calls,
                [
                    (
                        "/api/v1/agents/ag_with_base",
                        {"model": "target-model-v2", "instructions": expected_base_v2},
                    )
                ],
            )
            self.assertTrue(expected_base_v2.startswith(f"{base_role}\n\n{GUIDANCE_BLOCK_START}\n"))
            self.assertNotIn("avoid timeout", expected_base_v2)
            self.assertIn("run check.sh", expected_base_v2)
        finally:
            server.shutdown()
            server.server_close()
