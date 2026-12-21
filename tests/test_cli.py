from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from open_conductor.compaction import GUIDANCE_BLOCK_END, GUIDANCE_BLOCK_START

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "open_conductor", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _valid_samples() -> tuple[tuple[str, dict[str, object]], ...]:
    trajectory: dict[str, object] = {
        "schema_version": "1.0",
        "attempt_id": "att-001",
        "parent_attempt_id": None,
        "run_id": "run-001",
        "task_key": "repo/task-01",
        "slot_id": "slot-primary",
        "policy_id": "ucb1-v1",
        "policy_params": {"exploration_c": 1.4},
        "eval_score": 1.0,
        "sealed_eval_passed": True,
        "pr_merged": True,
        "incident_free_24h": True,
        "scrubbed": True,
        "outcome": "success",
        "created_at": "2026-12-18T12:00:00Z",
        "steps": [],
    }
    router_policy: dict[str, object] = {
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
            }
        ],
        "fallback_order": ["slot-primary"],
    }
    harness_config: dict[str, object] = {
        "schema_version": "1.0",
        "parts": {
            "instructions": "AGENTS.md",
            "skills": ".agents/skills",
            "tools": "harness/tools.json",
            "hooks": "harness/hooks.json",
            "eval_gates": "harness/eval_gates.json",
            "routing_policy": "harness/routing_policy.json",
            "pitfalls": "PITFALLS.md",
            "runbook": "RUNBOOK.md",
        },
        "compaction": {
            "prune_after_days": 30,
            "pitfalls_file": "PITFALLS.md",
            "runbook_file": "RUNBOOK.md",
        },
        "evolution": {
            "golden_min_pass_rate": 0.95,
            "holdout_min_pass_rate": 0.9,
            "max_regression_delta": 0.02,
        },
    }
    return (
        ("trajectory", trajectory),
        ("router-policy", router_policy),
        ("harness-config", harness_config),
    )


class TestCli(unittest.TestCase):
    def test_version_flag(self) -> None:
        proc = _run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("open-conductor 0.1.0", proc.stdout)

    def test_validate_example_overlay(self) -> None:
        proc = _run_cli("validate-contract", "overlay", "overlays/example/overlay.example.json")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("overlay: valid", proc.stdout)

    def test_validate_valid_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for kind, payload in _valid_samples():
                target = Path(tmpdir) / f"{kind}.json"
                target.write_text(json.dumps(payload), encoding="utf-8")
                proc = _run_cli("validate-contract", kind, str(target))
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                self.assertIn(f"{kind}: valid", proc.stdout)

    def test_validate_invalid_payload_returns_exit_2(self) -> None:
        bad_payload = dict(_valid_samples()[0][1])
        bad_payload["schema_version"] = "9.9"
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "bad.json"
            target.write_text(json.dumps(bad_payload), encoding="utf-8")
            proc = _run_cli("validate-contract", "trajectory", str(target))
            self.assertEqual(proc.returncode, 2)
            self.assertTrue(proc.stderr.startswith("error:"))

    def test_missing_file_returns_exit_2(self) -> None:
        proc = _run_cli("validate-contract", "trajectory", "nonexistent-file.json")
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("error:"))

    def test_no_subcommand_returns_exit_2(self) -> None:
        proc = _run_cli()
        self.assertEqual(proc.returncode, 2)

    def test_scrub_trajectory_stdout_and_atomic_output(self) -> None:
        token = "sk-" + "d" * 24
        dirty = dict(_valid_samples()[0][1])
        dirty["task_key"] = f"repo/fix token {token} mail a@example.com"
        dirty["scrubbed"] = False

        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = Path(tmpdir) / "dirty.json"
            out_path = Path(tmpdir) / "nested" / "clean.json"
            src_path.write_text(json.dumps(dirty), encoding="utf-8")

            stdout_proc = _run_cli("scrub-trajectory", str(src_path))
            self.assertEqual(stdout_proc.returncode, 0, msg=stdout_proc.stderr)
            parsed_stdout = json.loads(stdout_proc.stdout)
            self.assertTrue(parsed_stdout["scrubbed"])
            self.assertNotIn(token, stdout_proc.stdout)
            self.assertNotIn("a@example.com", stdout_proc.stdout)

            file_proc = _run_cli(
                "scrub-trajectory",
                str(src_path),
                "--output",
                str(out_path),
            )
            self.assertEqual(file_proc.returncode, 0, msg=file_proc.stderr)
            self.assertIn("scrubbed:", file_proc.stdout)
            self.assertTrue(out_path.exists())
            parsed_out = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(parsed_out["scrubbed"])
            self.assertNotIn(token, out_path.read_text(encoding="utf-8"))

    def test_vault_stats_command(self) -> None:
        sample = _valid_samples()[0][1]
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            vault_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            proc = _run_cli("vault-stats", str(vault_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            stats = json.loads(proc.stdout)
            self.assertEqual(stats["total_records"], 1)
            self.assertEqual(stats["triple_filtered"], 1)
            self.assertEqual(stats["roots"], 1)
            self.assertEqual(stats["slots"], {"slot-primary": 1})

    def test_filter_vault_command(self) -> None:
        admitted_rec = dict(_valid_samples()[0][1])
        rejected_rec = dict(_valid_samples()[0][1])
        rejected_rec["attempt_id"] = "att-002"
        rejected_rec["pr_merged"] = False
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            out_path = Path(tmpdir) / "admitted.jsonl"
            vault_path.write_text(
                json.dumps(admitted_rec) + "\n" + json.dumps(rejected_rec) + "\n",
                encoding="utf-8",
            )
            proc = _run_cli("filter-vault", str(vault_path), "--output", str(out_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("admitted=1/2", proc.stdout)
            lines = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["attempt_id"], "att-001")

    def test_route_select_command(self) -> None:
        _, router_policy, _ = (item[1] for item in _valid_samples())
        sample_rec = _valid_samples()[0][1]
        with tempfile.TemporaryDirectory() as tmpdir:
            policy_path = Path(tmpdir) / "policy.json"
            vault_path = Path(tmpdir) / "vault.jsonl"
            policy_path.write_text(json.dumps(router_policy), encoding="utf-8")
            vault_path.write_text(json.dumps(sample_rec) + "\n", encoding="utf-8")

            proc = _run_cli("route-select", str(policy_path), "--vault", str(vault_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            decision = json.loads(proc.stdout)
            self.assertEqual(decision["slot_id"], "slot-primary")
            self.assertFalse(decision["used_fallback"])

    def test_compact_command(self) -> None:
        sample_rec, _, harness_cfg = (item[1] for item in _valid_samples())
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "repo"
            repo_dir.mkdir()
            cfg_path = Path(tmpdir) / "harness.json"
            vault_path = Path(tmpdir) / "vault.jsonl"
            cfg_path.write_text(json.dumps(harness_cfg), encoding="utf-8")
            vault_path.write_text(json.dumps(sample_rec) + "\n", encoding="utf-8")

            proc = _run_cli(
                "compact",
                str(cfg_path),
                str(vault_path),
                "--repo-root",
                str(repo_dir),
                "--now",
                "2026-12-18T12:00:00Z",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["runbook_entries"], 1)
            self.assertEqual(report["files_written"], ["PITFALLS.md", "RUNBOOK.md"])
            self.assertTrue((repo_dir / "RUNBOOK.md").exists())

            second = _run_cli(
                "compact",
                str(cfg_path),
                str(vault_path),
                "--repo-root",
                str(repo_dir),
                "--now",
                "2026-12-18T12:00:00Z",
            )
            self.assertEqual(second.returncode, 0, msg=second.stderr)
            self.assertEqual(json.loads(second.stdout)["files_written"], [])

    def test_replay_evolution_command(self) -> None:
        root_rec = dict(_valid_samples()[0][1])
        root_rec["attempt_id"] = "att-root"
        root_rec["eval_score"] = 0.6
        child_rec = dict(_valid_samples()[0][1])
        child_rec["attempt_id"] = "att-child"
        child_rec["parent_attempt_id"] = "att-root"
        child_rec["eval_score"] = 0.9
        child_rec["policy_params"] = {"exploration_c": 1.2}
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            vault_path.write_text(
                json.dumps(root_rec) + "\n" + json.dumps(child_rec) + "\n",
                encoding="utf-8",
            )
            proc = _run_cli("replay-evolution", str(vault_path))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["sample_count"], 1)
            self.assertEqual(summary["proposal_count"], 1)
            self.assertEqual(summary["proposals"][0]["target_part"], "routing_policy")

    def test_factory_import_command(self) -> None:
        events = [
            {
                "id": "ev_01",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 1,
                "at": "2026-12-18T12:00:00Z",
                "type": "delta",
                "payload": {"text": "stream"},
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
                    "kind": "verify",
                    "ok": True,
                    "latency_ms": 50,
                    "usage": {"input": 20, "output": 5},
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
                "payload": {"kind": "verify", "ok": True, "latency_ms": 50},
            },
            {
                "id": "ev_04",
                "agent": "ag_01",
                "turn": "tu_01",
                "source": "adapter",
                "pod_run": "pr_01",
                "seq": 3,
                "at": "2026-12-18T12:00:02Z",
                "type": "turn_end",
                "payload": {"outcome": "completed"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            ndjson_path = Path(tmpdir) / "factory.ndjson"
            vault_path = Path(tmpdir) / "vault.jsonl"
            ndjson_path.write_text(
                "\n".join(json.dumps(item) for item in events) + "\n",
                encoding="utf-8",
            )

            proc = _run_cli(
                "factory-import",
                str(ndjson_path),
                "--slot-id",
                "slot-primary",
                "--policy-id",
                "ucb1-v1",
                "--task-key",
                "repo/t09",
                "--output",
                str(vault_path),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["imported"], 1)
            self.assertEqual(summary["added"], 1)
            self.assertEqual(summary["skipped_deltas"], 1)
            self.assertEqual(summary["deduplicated_events"], 1)
            self.assertTrue(vault_path.exists())

            stdout_proc = _run_cli(
                "factory-import",
                str(ndjson_path),
                "--slot-id",
                "slot-primary",
                "--policy-id",
                "ucb1-v1",
                "--task-key",
                "repo/t09",
            )
            self.assertEqual(stdout_proc.returncode, 0, msg=stdout_proc.stderr)
            exported_lines = stdout_proc.stdout.strip().splitlines()
            self.assertEqual(len(exported_lines), 1)
            self.assertEqual(json.loads(exported_lines[0])["attempt_id"], "tu_01.a1")

    def test_factory_sync_and_run_cycle_commands(self) -> None:
        _, base_policy, harness_cfg = (item[1] for item in _valid_samples())
        multi_policy = dict(base_policy)
        multi_policy["slots"] = [
            {
                "slot_id": "slot-primary",
                "priority": 1,
                "max_consecutive_failures": 3,
                "cooldown_seconds": 60,
                "rate_limit_backoff_seconds": 30,
            },
            {
                "slot_id": "slot-local",
                "priority": 2,
                "max_consecutive_failures": 3,
                "cooldown_seconds": 60,
                "rate_limit_backoff_seconds": 30,
            },
        ]
        multi_policy["fallback_order"] = ["slot-local", "slot-primary"]

        overlay = {
            "schema_version": "1.0",
            "overlay_id": "vm-no-local",
            "slots": {
                "slot-primary": {
                    "endpoint_ref": "${CONDUCTOR_PRIMARY_ENDPOINT}",
                    "model_ref": "${CONDUCTOR_PRIMARY_MODEL}",
                    "api_key_env": "CONDUCTOR_PRIMARY_API_KEY",
                    "adapter": "http-chat-v1",
                }
            },
        }

        class _RecordsHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path != "/api/v1/records":
                    self.send_response(404)
                    self.end_headers()
                    return
                after_vals = parse_qs(parsed.query).get("after")
                after = after_vals[0] if after_vals else None
                payload: dict[str, object]
                if after is None:
                    payload = {
                        "records": [
                            {
                                "id": "ev_01",
                                "turn": "tu_01",
                                "source": "adapter",
                                "at": "2026-12-18T12:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            }
                        ],
                        "next_cursor": None,
                    }
                else:
                    payload = {"records": [], "next_cursor": None}
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordsHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir) / "repo"
                root.mkdir()
                policy_path = Path(tmpdir) / "policy.json"
                harness_path = Path(tmpdir) / "harness.json"
                overlay_path = Path(tmpdir) / "overlay.json"
                vault_path = Path(tmpdir) / "vault.jsonl"

                policy_path.write_text(json.dumps(multi_policy), encoding="utf-8")
                harness_path.write_text(json.dumps(harness_cfg), encoding="utf-8")
                overlay_path.write_text(json.dumps(overlay), encoding="utf-8")

                server_url = f"http://127.0.0.1:{server.server_port}"
                sync_proc = _run_cli(
                    "factory-sync",
                    "--server-url",
                    server_url,
                    "--slot-id",
                    "slot-primary",
                    "--policy-id",
                    "ucb1-v1",
                    "--task-key",
                    "factory/vm-test",
                    "--output",
                    str(vault_path),
                )
                self.assertEqual(sync_proc.returncode, 0, msg=sync_proc.stderr)
                sync_summary = json.loads(sync_proc.stdout)
                self.assertEqual(sync_summary["imported"], 1)
                self.assertEqual(sync_summary["added"], 1)

                route_proc = _run_cli(
                    "route-select",
                    str(policy_path),
                    "--vault",
                    str(vault_path),
                    "--overlay",
                    str(overlay_path),
                )
                self.assertEqual(route_proc.returncode, 0, msg=route_proc.stderr)
                route_payload = json.loads(route_proc.stdout)
                self.assertEqual(route_payload["slot_id"], "slot-primary")
                self.assertEqual(route_payload["skipped_unbound_slots"], ["slot-local"])

                cycle_proc = _run_cli(
                    "run-cycle",
                    str(policy_path),
                    str(harness_path),
                    str(vault_path),
                    "--repo-root",
                    str(root),
                    "--overlay",
                    str(overlay_path),
                    "--server-url",
                    server_url,
                    "--task-key",
                    "factory/vm-test",
                    "--now",
                    "2026-12-18T12:10:00Z",
                )
                self.assertEqual(cycle_proc.returncode, 0, msg=cycle_proc.stderr)
                cycle_payload = json.loads(cycle_proc.stdout)
                self.assertEqual(cycle_payload["imported_records"], 1)
                self.assertEqual(cycle_payload["vault_added"], 0)
                self.assertEqual(cycle_payload["vault_total"], 1)
                self.assertEqual(cycle_payload["active_slots"], ["slot-primary"])
                self.assertEqual(cycle_payload["skipped_unbound_slots"], ["slot-local"])
                self.assertEqual(cycle_payload["selected_slot"], "slot-primary")
                self.assertFalse(cycle_payload["distillation_ready"])
        finally:
            server.shutdown()
            server.server_close()

    def test_adapters_cli_commands_and_plugin_dir(self) -> None:
        multi_overlay = "overlays/example/multi-agent.overlay.example.json"
        val_proc = _run_cli("validate-contract", "overlay", multi_overlay)
        self.assertEqual(val_proc.returncode, 0, msg=val_proc.stderr)

        list_proc = _run_cli("adapters", "list")
        self.assertEqual(list_proc.returncode, 0, msg=list_proc.stderr)
        default_ids = {item["adapter_id"] for item in json.loads(list_proc.stdout)["adapters"]}
        self.assertIn("codex-cli-v1", default_ids)
        self.assertIn("antigravity-cli-v1", default_ids)
        self.assertIn("omp-cli-v1", default_ids)
        self.assertIn("pi-sdk-v1", default_ids)
        self.assertNotIn("claude-cli-v1", default_ids)

        list_opt = _run_cli("adapters", "list", "--include-optional")
        self.assertEqual(list_opt.returncode, 0, msg=list_opt.stderr)
        opt_ids = {item["adapter_id"] for item in json.loads(list_opt.stdout)["adapters"]}
        self.assertIn("claude-cli-v1", opt_ids)

        inspect_proc = _run_cli("adapters", "inspect", "codex-cli-v1")
        self.assertEqual(inspect_proc.returncode, 0, msg=inspect_proc.stderr)
        self.assertEqual(json.loads(inspect_proc.stdout)["harness_family"], "codex")

        inspect_omp = _run_cli("adapters", "inspect", "omp-cli-v1")
        self.assertEqual(inspect_omp.returncode, 0, msg=inspect_omp.stderr)
        self.assertEqual(json.loads(inspect_omp.stdout)["harness_family"], "omp")

        check_proc = _run_cli("adapters", "check", multi_overlay)
        self.assertEqual(check_proc.returncode, 0, msg=check_proc.stderr)
        checked_slots = {
            item["slot_id"]: item for item in json.loads(check_proc.stdout)["slots"]
        }
        self.assertEqual(checked_slots["slot-claude"]["status"], "disabled")

        export_proc = _run_cli("adapters", "export-factory", multi_overlay)
        self.assertEqual(export_proc.returncode, 0, msg=export_proc.stderr)
        exported = json.loads(export_proc.stdout)["harnesses"]
        self.assertEqual(set(exported.keys()), {"codex", "agy", "omo", "pi"})
        for entry in exported.values():
            self.assertEqual(set(entry.keys()), {"image", "adapter", "keeper"})
            self.assertEqual(entry["adapter"][0], "/opt/factory-harness/plugin")
            self.assertEqual(entry["keeper"][0], "/opt/factory-harness/plugin")

        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "plugins"
            plugin_dir.mkdir()
            mod_name = "oc_cli_dropin_mod"
            (plugin_dir / f"{mod_name}.py").write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "from open_conductor.adapters import (",
                        "    AdapterDescriptor,",
                        "    BaseHarnessAdapter,",
                        ")",
                        "from open_conductor.types import (",
                        "    AdapterAuthMode,",
                        "    AdapterCapability,",
                        "    AdapterId,",
                        ")",
                        "def create_dropin() -> BaseHarnessAdapter:",
                        "    return BaseHarnessAdapter(",
                        "        AdapterDescriptor(",
                        "            adapter_id=AdapterId('cli-dropin-v1'),",
                        "            harness_family='dropin',",
                        "            protocol_version=1,",
                        "            auth_mode=AdapterAuthMode.API_KEY,",
                        "            optional_separate=False,",
                        "            capabilities=(AdapterCapability.STREAMING,),",
                        "            default_adapter_cmd=('/harness/dropin/adapter',),",
                        "            description='CLI test drop-in plugin.',",
                        "        )",
                        "    )",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            manifest = {
                "schema_version": "1.0",
                "adapter_id": "cli-dropin-v1",
                "harness_family": "dropin",
                "protocol_version": 1,
                "auth_mode": "api_key",
                "optional_separate": False,
                "capabilities": ["streaming"],
                "entry_point": f"{mod_name}:create_dropin",
            }
            manifest_path = plugin_dir / "dropin.adapter.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            validate_manifest = _run_cli("validate-contract", "adapter-plugin", str(manifest_path))
            self.assertEqual(validate_manifest.returncode, 0, msg=validate_manifest.stderr)

            env = dict(os.environ)
            env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{plugin_dir}"
            plugin_list = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "open_conductor",
                    "adapters",
                    "list",
                    "--plugin-dir",
                    str(plugin_dir),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(plugin_list.returncode, 0, msg=plugin_list.stderr)
            plugin_ids = {
                item["adapter_id"] for item in json.loads(plugin_list.stdout)["adapters"]
            }
            self.assertIn("cli-dropin-v1", plugin_ids)

            policy = {
                "schema_version": "1.0",
                "policy_id": "ucb1-dropin",
                "exploration_c": 1.0,
                "slots": [
                    {
                        "slot_id": "slot-dropin",
                        "priority": 1,
                        "max_consecutive_failures": 3,
                        "cooldown_seconds": 60,
                        "rate_limit_backoff_seconds": 30,
                    }
                ],
                "fallback_order": ["slot-dropin"],
            }
            overlay = {
                "schema_version": "1.0",
                "overlay_id": "dropin-ov",
                "slots": {
                    "slot-dropin": {
                        "endpoint_ref": "${DROPIN_ENDPOINT}",
                        "model_ref": "${DROPIN_MODEL}",
                        "api_key_env": None,
                        "adapter": "cli-dropin-v1",
                    }
                },
            }
            policy_path = Path(tmpdir) / "policy.json"
            overlay_path = Path(tmpdir) / "overlay.json"
            harness_path = Path(tmpdir) / "harness.json"
            vault_path = Path(tmpdir) / "vault.jsonl"
            repo_dir = Path(tmpdir) / "repo"
            repo_dir.mkdir()
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            overlay_path.write_text(json.dumps(overlay), encoding="utf-8")
            harness_path.write_text(json.dumps(_valid_samples()[2][1]), encoding="utf-8")

            route_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "open_conductor",
                    "route-select",
                    str(policy_path),
                    "--overlay",
                    str(overlay_path),
                    "--plugin-dir",
                    str(plugin_dir),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(route_proc.returncode, 0, msg=route_proc.stderr)
            self.assertEqual(json.loads(route_proc.stdout)["slot_id"], "slot-dropin")

            cycle_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "open_conductor",
                    "run-cycle",
                    str(policy_path),
                    str(harness_path),
                    str(vault_path),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    str(overlay_path),
                    "--plugin-dir",
                    str(plugin_dir),
                    "--now",
                    "2026-12-19T10:00:00Z",
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cycle_proc.returncode, 0, msg=cycle_proc.stderr)
            self.assertEqual(json.loads(cycle_proc.stdout)["selected_slot"], "slot-dropin")

    def test_factory_verify_sync_overlay_and_run_cycle_with_live_wire_shape(self) -> None:
        multi_overlay = "overlays/example/multi-agent.overlay.example.json"
        multi_policy = "overlays/example/multi-agent.policy.example.json"
        harness_cfg = "overlays/example/harness.example.json"

        state: dict[str, bool] = {"include_claude": False, "omit_pi": False}

        class _FactoryWireHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/agents":
                    agents: list[dict[str, object]] = [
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
                    ]
                    if not state["omit_pi"]:
                        agents.append(
                            {
                                "id": "ag_pi",
                                "name": "plug-pi",
                                "harness": "pi",
                                "model": "deepseek/deepseek-chat",
                            }
                        )
                    if state["include_claude"]:
                        agents.append(
                            {
                                "id": "ag_claude",
                                "name": "plug-claude",
                                "harness": "claude",
                                "model": "default",
                            }
                        )
                    body: dict[str, object] = {"agents": agents, "next": "", "end": True}
                elif parsed.path == "/api/v1/logins":
                    body = {
                        "logins": [
                            {
                                "id": "lg_01",
                                "harness": "codex",
                                "group": "grp-codex",
                                "state": {"type": "needs_human", "why": "missing_credential"},
                            }
                        ]
                    }
                elif parsed.path == "/api/v1/records":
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
                                "type": "step_end",
                                "payload": {
                                    "kind": "tool",
                                    "ok": True,
                                    "usage": {"input": 10, "output": 5, "cost_usd": 0.0},
                                },
                            },
                            {
                                "id": 2,
                                "agent": "ag_omo",
                                "turn": "tu_1",
                                "source": "server",
                                "at": "2026-12-19T11:00:01Z",
                                "type": "turn_state",
                                "payload": {
                                    "state": {"type": "queued", "reason": "pod_starting"}
                                },
                            },
                            {
                                "id": 3,
                                "agent": "ag_omo",
                                "turn": "tu_1",
                                "source": "adapter",
                                "pod_run": "pr_1",
                                "seq": 2,
                                "at": "2026-12-19T11:00:02Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                            {
                                "id": 4,
                                "agent": "ag_pi",
                                "turn": "tu_2",
                                "source": "adapter",
                                "pod_run": "pr_2",
                                "seq": 1,
                                "at": "2026-12-19T11:00:03Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                        ],
                        "next": 5,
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

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FactoryWireHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server_url = f"http://127.0.0.1:{server.server_port}"
            verify_ok = _run_cli(
                "factory-verify",
                multi_overlay,
                "--server-url",
                server_url,
                "--strict",
            )
            self.assertEqual(verify_ok.returncode, 0, msg=verify_ok.stderr)
            verify_payload = json.loads(verify_ok.stdout)
            self.assertTrue(verify_payload["ok"])
            self.assertEqual(verify_payload["converted_trajectories"], 2)
            self.assertEqual(verify_payload["fallback_triggers"], ["pod_starting"])

            state["omit_pi"] = True
            verify_missing_strict = _run_cli(
                "factory-verify",
                multi_overlay,
                "--server-url",
                server_url,
                "--strict",
            )
            self.assertEqual(verify_missing_strict.returncode, 2)
            self.assertEqual(
                json.loads(verify_missing_strict.stdout)["missing_harnesses"], ["pi"]
            )
            state["omit_pi"] = False

            state["include_claude"] = True
            verify_claude = _run_cli(
                "factory-verify",
                multi_overlay,
                "--server-url",
                server_url,
            )
            self.assertEqual(verify_claude.returncode, 2)
            self.assertEqual(
                json.loads(verify_claude.stdout)["unexpected_disabled_harnesses"], ["claude"]
            )
            state["include_claude"] = False

            with tempfile.TemporaryDirectory() as tmpdir:
                sync_vault = Path(tmpdir) / "sync.jsonl"
                sync_proc = _run_cli(
                    "factory-sync",
                    "--server-url",
                    server_url,
                    "--overlay",
                    multi_overlay,
                    "--policy-id",
                    "ucb1-multi-v1",
                    "--task-key",
                    "factory/wire",
                    "--output",
                    str(sync_vault),
                )
                self.assertEqual(sync_proc.returncode, 0, msg=sync_proc.stderr)
                synced_lines = [
                    json.loads(line)
                    for line in sync_vault.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(
                    {item["slot_id"] for item in synced_lines},
                    {"slot-opencode", "slot-pi"},
                )

                cycle_vault = Path(tmpdir) / "cycle.jsonl"
                repo_dir = Path(tmpdir) / "repo"
                repo_dir.mkdir()
                cycle_proc = _run_cli(
                    "run-cycle",
                    multi_policy,
                    harness_cfg,
                    str(cycle_vault),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    multi_overlay,
                    "--server-url",
                    server_url,
                    "--now",
                    "2026-12-19T11:05:00Z",
                )
                self.assertEqual(cycle_proc.returncode, 0, msg=cycle_proc.stderr)
                cycle_payload = json.loads(cycle_proc.stdout)
                self.assertEqual(cycle_payload["imported_records"], 2)
                self.assertEqual(cycle_payload["skipped_unbound_slots"], ["slot-claude"])
                cycle_lines = [
                    json.loads(line)
                    for line in cycle_vault.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(
                    {item["slot_id"] for item in cycle_lines},
                    {"slot-opencode", "slot-pi"},
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_t14_incremental_state_login_routing_apply_route_and_serve(self) -> None:
        multi_policy = str(REPO_ROOT / "overlays" / "example" / "multi-agent.policy.example.json")
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")
        patched: list[tuple[str, dict[str, object]]] = []
        seen_after: list[str | None] = []

        class _LiveRuntimeHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/agents":
                    body: dict[str, object] = {
                        "agents": [
                            {
                                "id": "ag_codex",
                                "name": "plug-codex",
                                "harness": "codex",
                                "model": "old-model",
                            },
                            {
                                "id": "ag_omo",
                                "name": "plug-omo",
                                "harness": "omo",
                                "model": "free-model",
                            },
                        ],
                        "next": "",
                        "end": True,
                    }
                elif parsed.path == "/api/v1/logins":
                    body = {
                        "logins": [
                            {
                                "id": "lg_c",
                                "harness": "codex",
                                "group": "grp-codex",
                                "state": {"type": "ready"},
                            },
                            {
                                "id": "lg_o",
                                "harness": "omo",
                                "group": "grp-omo",
                                "state": {"type": "needs_human", "why": "missing"},
                            },
                        ]
                    }
                elif parsed.path == "/api/v1/records":
                    after_vals = parse_qs(parsed.query).get("after")
                    after = after_vals[0] if after_vals else None
                    seen_after.append(after)
                    if after is None:
                        body = {
                            "records": [
                                {
                                    "id": 100,
                                    "agent": "ag_codex",
                                    "turn": "tu_inc_1",
                                    "source": "adapter",
                                    "pod_run": "pr_inc",
                                    "seq": 1,
                                    "at": "2026-12-20T12:00:00Z",
                                    "type": "turn_end",
                                    "payload": {"outcome": "completed"},
                                }
                            ],
                            "next": 100,
                            "end": True,
                        }
                    else:
                        body = {"records": [], "next": 100, "end": True}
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

            def do_PATCH(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(raw_obj, dict)
                patched.append((self.path, {str(k): v for k, v in raw_obj.items()}))
                encoded = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveRuntimeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server_url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                overlay_path = tmp / "overlay.json"
                overlay_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "overlay_id": "t14-live",
                            "slots": {
                                "slot-codex": {
                                    "enabled": True,
                                    "endpoint_ref": "cli://codex",
                                    "model_ref": "codex-target-model",
                                    "api_key_env": None,
                                    "adapter": "codex-cli-v1",
                                    "harness_name": "codex",
                                },
                                "slot-opencode": {
                                    "enabled": True,
                                    "endpoint_ref": "cli://opencode",
                                    "model_ref": "free-model",
                                    "api_key_env": None,
                                    "adapter": "opencode-cli-v1",
                                    "harness_name": "omo",
                                },
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                vault_path = tmp / "vault.jsonl"
                state_path = tmp / "state.json"
                repo_dir = tmp / "repo"
                repo_dir.mkdir()

                serve_proc = _run_cli(
                    "serve",
                    multi_policy,
                    harness_cfg,
                    str(vault_path),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    str(overlay_path),
                    "--server-url",
                    server_url,
                    "--state-file",
                    str(state_path),
                    "--apply-route",
                    "--interval-seconds",
                    "0",
                    "--max-cycles",
                    "2",
                )
                self.assertEqual(serve_proc.returncode, 0, msg=serve_proc.stderr)
                cycle_outputs = [
                    json.loads(line)
                    for line in serve_proc.stdout.splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(cycle_outputs), 2)
                self.assertEqual(cycle_outputs[0]["imported_records"], 1)
                self.assertEqual(cycle_outputs[0]["selected_slot"], "slot-codex")
                self.assertEqual(cycle_outputs[0]["unready_slots"], ["slot-opencode"])
                self.assertEqual(cycle_outputs[0]["applied_patches"], ["ag_codex"])
                self.assertEqual(cycle_outputs[0]["next_cursor"], "100")
                self.assertEqual(cycle_outputs[1]["imported_records"], 0)
                self.assertEqual(cycle_outputs[1]["next_cursor"], "100")
                self.assertEqual(seen_after, [None, "100"])
                self.assertEqual(
                    patched,
                    [
                        ("/api/v1/agents/ag_codex", {"model": "codex-target-model"}),
                        ("/api/v1/agents/ag_codex", {"model": "codex-target-model"}),
                    ],
                )

                validate_state = _run_cli("validate-contract", "sync-state", str(state_path))
                self.assertEqual(validate_state.returncode, 0, msg=validate_state.stderr)
                persisted = json.loads(state_path.read_text(encoding="utf-8"))
                self.assertEqual(persisted["total_cycles"], 2)
                self.assertEqual(persisted["total_records_imported"], 1)
                self.assertEqual(persisted["last_record_cursor"], "100")

                promote_pending = _run_cli(
                    "promote-vault",
                    str(vault_path),
                    "--attempt-id",
                    "tu_inc_1.a1",
                    "--sealed-eval",
                    "passed",
                    "--now",
                    "2026-12-20T12:10:00Z",
                )
                self.assertEqual(promote_pending.returncode, 0, msg=promote_pending.stderr)
                self.assertEqual(json.loads(promote_pending.stdout)["state"], "sealed_passed")

                promote_admitted = _run_cli(
                    "promote-vault",
                    str(vault_path),
                    "--attempt-id",
                    "tu_inc_1.a1",
                    "--pr-merged-at",
                    "2026-12-20T12:15:00Z",
                    "--now",
                    "2026-12-21T12:15:00Z",
                )
                self.assertEqual(promote_admitted.returncode, 0, msg=promote_admitted.stderr)
                admitted_payload = json.loads(promote_admitted.stdout)
                self.assertTrue(admitted_payload["admitted"])
                self.assertTrue(admitted_payload["passes_triple_filter"])

                sync_vault = tmp / "sync.jsonl"
                sync_state = tmp / "sync-state.json"
                sync_proc = _run_cli(
                    "factory-sync",
                    "--server-url",
                    server_url,
                    "--slot-id",
                    "slot-codex",
                    "--policy-id",
                    "ucb1-multi-v1",
                    "--task-key",
                    "factory/sync",
                    "--state-file",
                    str(sync_state),
                    "--output",
                    str(sync_vault),
                )
                self.assertEqual(sync_proc.returncode, 0, msg=sync_proc.stderr)
                self.assertEqual(json.loads(sync_proc.stdout)["next_cursor"], "100")

                sync_proc_2 = _run_cli(
                    "factory-sync",
                    "--server-url",
                    server_url,
                    "--slot-id",
                    "slot-codex",
                    "--policy-id",
                    "ucb1-multi-v1",
                    "--task-key",
                    "factory/sync",
                    "--state-file",
                    str(sync_state),
                    "--output",
                    str(sync_vault),
                )
                self.assertEqual(sync_proc_2.returncode, 0, msg=sync_proc_2.stderr)
                self.assertEqual(json.loads(sync_proc_2.stdout)["imported"], 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_evolve_weekly_cli_accepts_and_rejects_proposals(self) -> None:
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vault_path = tmp / "vault.jsonl"
            root: dict[str, object] = {
                "schema_version": "1.0",
                "attempt_id": "att-r",
                "parent_attempt_id": None,
                "run_id": "run-r",
                "task_key": "repo/evo",
                "slot_id": "slot-codex",
                "policy_id": "ucb1-v1",
                "policy_params": {"part_instructions_concise": False},
                "eval_score": 0.5,
                "sealed_eval_passed": True,
                "pr_merged": True,
                "incident_free_24h": True,
                "scrubbed": True,
                "outcome": "success",
                "created_at": "2026-12-20T10:00:00Z",
                "steps": [],
            }
            better = dict(root)
            better["attempt_id"] = "att-b"
            better["parent_attempt_id"] = "att-r"
            better["policy_params"] = {"part_instructions_concise": True}
            better["eval_score"] = 0.9
            vault_path.write_text(
                json.dumps(root) + "\n" + json.dumps(better) + "\n",
                encoding="utf-8",
            )

            pass_probes = tmp / "pass.json"
            pass_probes.write_text(
                json.dumps(
                    {
                        "baseline_golden": 0.95,
                        "baseline_holdout": 0.9,
                        "default_golden": 0.97,
                        "default_holdout": 0.92,
                    }
                ),
                encoding="utf-8",
            )
            ok_proc = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stderr)
            ok_payload = json.loads(ok_proc.stdout)
            self.assertEqual(ok_payload["touched_parts"], ["instructions"])
            self.assertEqual(len(ok_payload["accepted_proposals"]), 1)
            self.assertEqual(
                ok_payload["composed_patch"],
                {"instructions": {"concise": True}},
            )

            bad_probes = tmp / "bad.json"
            bad_probes.write_text(
                json.dumps(
                    {
                        "baseline_golden": 0.95,
                        "baseline_holdout": 0.9,
                        "default_golden": 0.96,
                        "default_holdout": 0.85,
                    }
                ),
                encoding="utf-8",
            )
            rej_proc = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(bad_probes),
            )
            self.assertEqual(rej_proc.returncode, 0, msg=rej_proc.stderr)
            rej_payload = json.loads(rej_proc.stdout)
            self.assertEqual(rej_payload["accepted_proposals"], [])
            self.assertEqual(len(rej_payload["rejected_proposals"]), 1)
            self.assertEqual(
                rej_payload["probe_outcomes"][0]["reason"],
                "holdout-gate-failed",
            )

            invalid_probes = tmp / "invalid.json"
            invalid_probes.write_text(
                json.dumps({"baseline_golden": 1.5, "baseline_holdout": 0.9}),
                encoding="utf-8",
            )
            err_proc = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(invalid_probes),
            )
            self.assertEqual(err_proc.returncode, 2)
            self.assertTrue(err_proc.stderr.startswith("error:"))

    def test_t15_serve_cross_cycle_retry_lineage_and_proposals(self) -> None:
        multi_policy = str(REPO_ROOT / "overlays" / "example" / "multi-agent.policy.example.json")
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")

        class _CrossCycleHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/agents":
                    body: dict[str, object] = {
                        "agents": [
                            {
                                "id": "ag_codex",
                                "name": "plug-codex",
                                "harness": "codex",
                                "model": "codex-target-model",
                            }
                        ],
                        "next": "",
                        "end": True,
                    }
                elif parsed.path == "/api/v1/logins":
                    body = {
                        "logins": [
                            {
                                "id": "lg_c",
                                "harness": "codex",
                                "group": "grp-codex",
                                "state": {"type": "ready"},
                            }
                        ]
                    }
                elif parsed.path == "/api/v1/records":
                    after_vals = parse_qs(parsed.query).get("after")
                    after = after_vals[0] if after_vals else None
                    if after is None:
                        body = {
                            "records": [
                                {
                                    "id": 10,
                                    "agent": "ag_codex",
                                    "turn": "tu_cross_1",
                                    "source": "adapter",
                                    "pod_run": "pr_c1",
                                    "seq": 1,
                                    "at": "2026-12-20T12:00:00Z",
                                    "type": "turn_end",
                                    "payload": {"outcome": "limited", "retry_after_s": 60},
                                }
                            ],
                            "next": 10,
                            "end": True,
                        }
                    elif after == "10":
                        body = {
                            "records": [
                                {
                                    "id": 11,
                                    "agent": "ag_codex",
                                    "turn": "tu_cross_1",
                                    "source": "adapter",
                                    "pod_run": "pr_c2",
                                    "seq": 1,
                                    "at": "2026-12-20T12:02:00Z",
                                    "type": "turn_end",
                                    "payload": {"outcome": "completed"},
                                }
                            ],
                            "next": 11,
                            "end": True,
                        }
                    else:
                        body = {"records": [], "next": 11, "end": True}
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

        server = ThreadingHTTPServer(("127.0.0.1", 0), _CrossCycleHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server_url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                overlay_path = tmp / "overlay.json"
                overlay_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "overlay_id": "t15-cross-cycle",
                            "slots": {
                                "slot-codex": {
                                    "enabled": True,
                                    "endpoint_ref": "cli://codex",
                                    "model_ref": "codex-target-model",
                                    "api_key_env": None,
                                    "adapter": "codex-cli-v1",
                                    "harness_name": "codex",
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                vault_path = tmp / "vault.jsonl"
                state_path = tmp / "state.json"
                repo_dir = tmp / "repo"
                repo_dir.mkdir()

                serve_proc = _run_cli(
                    "serve",
                    multi_policy,
                    harness_cfg,
                    str(vault_path),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    str(overlay_path),
                    "--server-url",
                    server_url,
                    "--state-file",
                    str(state_path),
                    "--interval-seconds",
                    "0",
                    "--max-cycles",
                    "2",
                    "--fail-fast",
                )
                self.assertEqual(serve_proc.returncode, 0, msg=serve_proc.stderr)
                cycle_outputs = [
                    json.loads(line)
                    for line in serve_proc.stdout.splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(cycle_outputs), 2)
                self.assertEqual(cycle_outputs[0]["vault_added"], 1)
                self.assertEqual(cycle_outputs[0]["vault_total"], 1)
                self.assertEqual(cycle_outputs[1]["vault_added"], 1)
                self.assertEqual(cycle_outputs[1]["vault_total"], 2)
                self.assertEqual(cycle_outputs[1]["evolution_proposals"], 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_t16_run_cycle_skips_apply_route_when_circuit_open_and_drops_unmapped(self) -> None:
        multi_policy = str(REPO_ROOT / "overlays" / "example" / "multi-agent.policy.example.json")
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")
        patched: list[tuple[str, dict[str, object]]] = []

        class _CircuitOpenHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/agents":
                    body: dict[str, object] = {
                        "agents": [
                            {
                                "id": "ag_codex",
                                "name": "plug-codex",
                                "harness": "codex",
                                "model": "old-model",
                            }
                        ],
                        "next": "",
                        "end": True,
                    }
                elif parsed.path == "/api/v1/logins":
                    body = {
                        "logins": [
                            {
                                "id": "lg_c",
                                "harness": "codex",
                                "group": "grp-codex",
                                "state": {"type": "ready"},
                            }
                        ]
                    }
                elif parsed.path == "/api/v1/records":
                    body = {
                        "records": [
                            {
                                "id": 50,
                                "agent": "ag_codex",
                                "turn": "tu_open_1",
                                "source": "adapter",
                                "pod_run": "pr_o1",
                                "seq": 1,
                                "at": "2026-12-20T12:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "limited", "retry_after_s": 300},
                            },
                            {
                                "id": 51,
                                "agent": "ag_gone",
                                "turn": "tu_gone_1",
                                "source": "adapter",
                                "pod_run": "pr_g1",
                                "seq": 1,
                                "at": "2026-12-20T12:00:05Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            },
                        ],
                        "next": 51,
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

            def do_PATCH(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(raw_obj, dict)
                patched.append((self.path, {str(k): v for k, v in raw_obj.items()}))
                encoded = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _CircuitOpenHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server_url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                overlay_path = tmp / "overlay.json"
                overlay_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "overlay_id": "t16-circuit-open",
                            "slots": {
                                "slot-codex": {
                                    "enabled": True,
                                    "endpoint_ref": "cli://codex",
                                    "model_ref": "codex-target-model",
                                    "api_key_env": None,
                                    "adapter": "codex-cli-v1",
                                    "harness_name": "codex",
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                vault_path = tmp / "vault.jsonl"
                repo_dir = tmp / "repo"
                repo_dir.mkdir()

                proc = _run_cli(
                    "run-cycle",
                    multi_policy,
                    harness_cfg,
                    str(vault_path),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    str(overlay_path),
                    "--server-url",
                    server_url,
                    "--now",
                    "2026-12-20T12:00:30Z",
                    "--apply-route",
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["route_reason"], "all-slots-circuit-open")
                self.assertEqual(payload["applied_patches"], [])
                self.assertEqual(payload["imported_records"], 1)
                self.assertEqual(payload["unmapped_agent_records"], 1)
                self.assertEqual(patched, [])
        finally:
            server.shutdown()
            server.server_close()

    def test_t18_evolve_weekly_apply_dry_run_pr_and_tunable_import(self) -> None:
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")
        multi_policy = str(REPO_ROOT / "overlays" / "example" / "multi-agent.policy.example.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo = tmp / "repo"
            repo.mkdir()
            (repo / "AGENTS.md").write_text("# Agents\nBase instructions.\n", encoding="utf-8")
            (repo / ".agents" / "skills").mkdir(parents=True)
            (repo / "harness").mkdir(parents=True)
            router_policy_file = repo / "harness" / "routing_policy.json"
            router_policy_file.write_text(
                Path(multi_policy).read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            ndjson_path = tmp / "records.ndjson"
            ndjson_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": 1,
                                "agent": "ag_codex",
                                "turn": "tu_t18",
                                "source": "adapter",
                                "pod_run": "pr_1",
                                "seq": 1,
                                "at": "2026-12-20T10:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "limited", "retry_after_s": 30},
                            }
                        ),
                        json.dumps(
                            {
                                "id": 2,
                                "agent": "ag_codex",
                                "turn": "tu_t18",
                                "source": "adapter",
                                "pod_run": "pr_2",
                                "seq": 1,
                                "at": "2026-12-20T10:02:00Z",
                                "type": "turn_end",
                                "payload": {
                                    "outcome": "completed",
                                    "policy_params": {
                                        "exploration_c": 1.1,
                                        "part_instructions_concise": True,
                                        "part_skills_verify": "strict",
                                        "part_tools_timeout_s": 40,
                                    },
                                },
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            vault_path = tmp / "vault.jsonl"
            imp_proc = _run_cli(
                "factory-import",
                str(ndjson_path),
                "--slot-id",
                "slot-codex",
                "--policy-id",
                "ucb1-multi-v1",
                "--task-key",
                "factory/t18",
                "--policy",
                str(router_policy_file),
                "--harness-config",
                harness_cfg,
                "--repo-root",
                str(repo),
                "--output",
                str(vault_path),
            )
            self.assertEqual(imp_proc.returncode, 0, msg=imp_proc.stderr)
            vault_lines = [
                json.loads(line)
                for line in vault_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(vault_lines), 2)
            self.assertEqual(vault_lines[0]["policy_params"]["exploration_c"], 1.414)
            self.assertIn("harness_revision", vault_lines[0]["policy_params"])
            self.assertIn("prompt_revision", vault_lines[0]["policy_params"])
            self.assertEqual(vault_lines[1]["policy_params"]["exploration_c"], 1.1)

            pass_probes = tmp / "pass.json"
            pass_probes.write_text(
                json.dumps(
                    {
                        "baseline_golden": 0.95,
                        "baseline_holdout": 0.9,
                        "default_golden": 0.97,
                        "default_holdout": 0.93,
                    }
                ),
                encoding="utf-8",
            )
            dry_proc = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
                "--repo-root",
                str(repo),
                "--dry-run",
                "--create-pr",
                "--base-branch",
                "main",
            )
            self.assertEqual(dry_proc.returncode, 0, msg=dry_proc.stderr)
            dry_payload = json.loads(dry_proc.stdout)
            self.assertTrue(dry_payload["apply"]["dry_run"])
            self.assertEqual(dry_payload["apply"]["files_written"], [])
            self.assertEqual(len(dry_payload["apply"]["changes"]), 4)
            self.assertTrue(dry_payload["pr"]["dry_run"])
            self.assertFalse(dry_payload["pr"]["executed"])
            self.assertEqual(len(dry_payload["pr"]["commands"]), 5)
            self.assertEqual(
                json.loads(router_policy_file.read_text(encoding="utf-8"))["exploration_c"],
                1.414,
            )

            fail_probes = tmp / "fail.json"
            fail_probes.write_text(
                json.dumps(
                    {
                        "baseline_golden": 0.95,
                        "baseline_holdout": 0.9,
                        "default_golden": 0.97,
                        "default_holdout": 0.80,
                    }
                ),
                encoding="utf-8",
            )
            rej_apply = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(fail_probes),
                "--repo-root",
                str(repo),
                "--apply",
            )
            self.assertEqual(rej_apply.returncode, 0, msg=rej_apply.stderr)
            rej_payload = json.loads(rej_apply.stdout)
            self.assertEqual(rej_payload["apply"]["files_written"], [])
            self.assertEqual(
                json.loads(router_policy_file.read_text(encoding="utf-8"))["exploration_c"],
                1.414,
            )

            apply_proc = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
                "--repo-root",
                str(repo),
                "--apply",
            )
            self.assertEqual(apply_proc.returncode, 0, msg=apply_proc.stderr)
            apply_payload = json.loads(apply_proc.stdout)
            self.assertFalse(apply_payload["apply"]["dry_run"])
            self.assertEqual(len(apply_payload["apply"]["files_written"]), 4)
            self.assertIn("harness/routing_policy.json", apply_payload["apply"]["files_written"])
            self.assertIn("AGENTS.md", apply_payload["apply"]["files_written"])
            self.assertIn(
                ".agents/skills/evolution_params.json",
                apply_payload["apply"]["files_written"],
            )
            self.assertIn("harness/tools.json", apply_payload["apply"]["files_written"])
            self.assertEqual(
                json.loads(router_policy_file.read_text(encoding="utf-8"))["exploration_c"],
                1.1,
            )

            validate_updated = _run_cli(
                "validate-contract",
                "router-policy",
                str(router_policy_file),
            )
            self.assertEqual(validate_updated.returncode, 0, msg=validate_updated.stderr)

            bad_combo = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
                "--repo-root",
                str(repo),
                "--apply",
                "--dry-run",
            )
            self.assertEqual(bad_combo.returncode, 2)
            missing_root = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
                "--apply",
            )
            self.assertEqual(missing_root.returncode, 2)
            bad_pr = _run_cli(
                "evolve-weekly",
                harness_cfg,
                str(vault_path),
                "--probes",
                str(pass_probes),
                "--repo-root",
                str(repo),
                "--create-pr",
            )
            self.assertEqual(bad_pr.returncode, 2)

    def test_t17_serve_auto_promotes_3x_admission_and_injects_compacted_instructions(self) -> None:
        multi_policy = str(REPO_ROOT / "overlays" / "example" / "multi-agent.policy.example.json")
        harness_cfg = str(REPO_ROOT / "overlays" / "example" / "harness.example.json")
        now_utc = datetime.now(UTC)
        rec_ok_ts = (now_utc - timedelta(hours=26)).isoformat().replace("+00:00", "Z")
        rec_fail_ts = (now_utc - timedelta(hours=25, minutes=30)).isoformat().replace("+00:00", "Z")
        merged_ts = (now_utc - timedelta(hours=25)).isoformat().replace("+00:00", "Z")
        agent_state: dict[str, object] = {
            "id": "ag_codex",
            "name": "plug-codex",
            "harness": "codex",
            "model": "codex-target-model",
            "instructions": "You are a dedicated Codex worker.",
        }
        patched: list[tuple[str, dict[str, object]]] = []

        class _FeedbackLoopHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/v1/agents":
                    body: dict[str, object] = {
                        "agents": [dict(agent_state)],
                        "next": "",
                        "end": True,
                    }
                elif parsed.path == "/api/v1/logins":
                    body = {
                        "logins": [
                            {
                                "id": "lg_c",
                                "harness": "codex",
                                "group": "grp-codex",
                                "state": {"type": "ready"},
                            }
                        ]
                    }
                elif parsed.path == "/api/v1/records":
                    after_vals = parse_qs(parsed.query).get("after")
                    after = after_vals[0] if after_vals else None
                    if after is None:
                        body = {
                            "records": [
                                {
                                    "id": 70,
                                    "agent": "ag_codex",
                                    "turn": "tu_fb_ok",
                                    "source": "adapter",
                                    "pod_run": "pr_fb1",
                                    "seq": 1,
                                    "at": rec_ok_ts,
                                    "type": "turn_end",
                                    "payload": {"outcome": "completed"},
                                },
                                {
                                    "id": 71,
                                    "agent": "ag_codex",
                                    "turn": "tu_fb_fail",
                                    "source": "adapter",
                                    "pod_run": "pr_fb2",
                                    "seq": 1,
                                    "at": rec_fail_ts,
                                    "type": "turn_end",
                                    "payload": {"outcome": "failed", "error": "timeout"},
                                },
                            ],
                            "next": 71,
                            "end": True,
                        }
                    else:
                        body = {"records": [], "next": 71, "end": True}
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

            def do_PATCH(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_obj: object = json.loads(self.rfile.read(length).decode("utf-8"))
                assert isinstance(raw_obj, dict)
                patch_dict = {str(k): v for k, v in raw_obj.items()}
                patched.append((self.path, patch_dict))
                if "model" in patch_dict:
                    agent_state["model"] = patch_dict["model"]
                if "instructions" in patch_dict:
                    agent_state["instructions"] = patch_dict["instructions"]
                encoded = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _FeedbackLoopHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            server_url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                overlay_path = tmp / "overlay.json"
                overlay_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "overlay_id": "t17-feedback",
                            "slots": {
                                "slot-codex": {
                                    "enabled": True,
                                    "endpoint_ref": "cli://codex",
                                    "model_ref": "codex-target-model",
                                    "api_key_env": None,
                                    "adapter": "codex-cli-v1",
                                    "harness_name": "codex",
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                evidence_path = tmp / "admission.jsonl"
                evidence_path.write_text(
                    json.dumps(
                        {
                            "attempt_id": "tu_fb_ok.a1",
                            "sealed_eval_passed": True,
                            "pr_merged_at": merged_ts,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                vault_path = tmp / "vault.jsonl"
                state_path = tmp / "state.json"
                repo_dir = tmp / "repo"
                repo_dir.mkdir()

                proc = _run_cli(
                    "serve",
                    multi_policy,
                    harness_cfg,
                    str(vault_path),
                    "--repo-root",
                    str(repo_dir),
                    "--overlay",
                    str(overlay_path),
                    "--server-url",
                    server_url,
                    "--state-file",
                    str(state_path),
                    "--admission-evidence",
                    str(evidence_path),
                    "--apply-route",
                    "--interval-seconds",
                    "0",
                    "--max-cycles",
                    "2",
                    "--fail-fast",
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                cycles = [
                    json.loads(line)
                    for line in proc.stdout.splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(cycles), 2)
                self.assertEqual(cycles[0]["promoted_attempts"], ["tu_fb_ok.a1"])
                self.assertEqual(cycles[0]["newly_admitted_attempts"], ["tu_fb_ok.a1"])
                self.assertEqual(cycles[0]["admitted_count"], 1)
                self.assertEqual(cycles[0]["applied_patches"], ["ag_codex"])
                self.assertEqual(cycles[1]["promoted_attempts"], [])
                self.assertEqual(cycles[1]["newly_admitted_attempts"], [])
                self.assertEqual(cycles[1]["applied_patches"], [])
                self.assertEqual(len(patched), 1)
                patch_path, patch_body = patched[0]
                self.assertEqual(patch_path, "/api/v1/agents/ag_codex")
                self.assertEqual(patch_body["model"], "codex-target-model")
                instr = patch_body["instructions"]
                self.assertIsInstance(instr, str)
                assert isinstance(instr, str)
                expected_prefix = f"You are a dedicated Codex worker.\n\n{GUIDANCE_BLOCK_START}\n"
                self.assertTrue(instr.startswith(expected_prefix))
                self.assertIn("[Open-Conductor Compacted Guidance]", instr)
                self.assertIn("Pitfalls:", instr)
                self.assertIn("Runbook:", instr)
                self.assertTrue(instr.endswith(f"\n{GUIDANCE_BLOCK_END}"))
        finally:
            server.shutdown()
            server.server_close()
