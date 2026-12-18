from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
