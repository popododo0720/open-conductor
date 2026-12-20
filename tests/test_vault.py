from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from open_conductor import (
    AppendStatus,
    AttemptId,
    ContractError,
    TrajectoryRecord,
    TrajectoryVault,
    VaultConflictError,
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


def _make_record(
    attempt_id: str,
    *,
    parent_attempt_id: str | None = None,
    eval_score: float | None = 0.85,
    scrubbed: bool = True,
    slot_id: str = "slot-primary",
    created_at: str = "2026-12-18T12:00:00Z",
) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": parent_attempt_id,
            "run_id": f"run-{attempt_id}",
            "task_key": "repo/task-01",
            "slot_id": slot_id,
            "policy_id": "ucb1-v1",
            "policy_params": {"exploration_c": 1.4},
            "eval_score": eval_score,
            "sealed_eval_passed": True,
            "pr_merged": True,
            "incident_free_24h": True,
            "scrubbed": scrubbed,
            "outcome": "success",
            "created_at": created_at,
            "steps": [
                {
                    "step_index": 0,
                    "kind": "verify",
                    "ok": True,
                    "latency_ms": 100,
                    "token_count": 50,
                }
            ],
        }
    )


class TestVault(unittest.TestCase):
    def test_append_idempotence_conflict_and_unscrubbed_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = TrajectoryVault(Path(tmpdir) / "vault.jsonl")
            rec = _make_record("att-001")
            self.assertEqual(vault.append(rec), AppendStatus.ADDED)
            self.assertEqual(vault.append(rec), AppendStatus.DUPLICATE)
            self.assertEqual(len(vault.load_all()), 1)
            self.assertEqual(vault.get(AttemptId("att-001")), rec)

            conflicting = _make_record("att-001", eval_score=0.5)
            with self.assertRaises(VaultConflictError):
                vault.append(conflicting)

            unscrubbed = _make_record("att-002", scrubbed=False)
            with self.assertRaises(ContractError):
                vault.append(unscrubbed)

    def test_dream_rsi_lineage_children_and_best_descendant(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = TrajectoryVault(Path(tmpdir) / "vault.jsonl")
            root = _make_record("att-root", eval_score=0.60, created_at="2026-12-18T10:00:00Z")
            child_a = _make_record(
                "att-child-a",
                parent_attempt_id="att-root",
                eval_score=0.92,
                created_at="2026-12-18T11:00:00Z",
            )
            child_b = _make_record(
                "att-child-b",
                parent_attempt_id="att-root",
                eval_score=0.92,
                created_at="2026-12-18T11:05:00Z",
            )
            grandchild = _make_record(
                "att-grand",
                parent_attempt_id="att-child-b",
                eval_score=0.97,
                slot_id="slot-fast",
                created_at="2026-12-18T12:00:00Z",
            )
            orphan = _make_record(
                "att-orphan",
                parent_attempt_id="missing-parent",
                eval_score=0.99,
            )

            for item in (root, child_b, child_a, grandchild):
                vault.append(item, require_parent=True)

            with self.assertRaises(ContractError):
                vault.append(orphan, require_parent=True)

            self.assertEqual(
                [r.attempt_id for r in vault.lineage(AttemptId("att-grand"))],
                [AttemptId("att-root"), AttemptId("att-child-b"), AttemptId("att-grand")],
            )
            self.assertEqual(
                [r.attempt_id for r in vault.children(AttemptId("att-root"))],
                [AttemptId("att-child-a"), AttemptId("att-child-b")],
            )
            best = vault.best_descendant(AttemptId("att-root"))
            self.assertIsNotNone(best)
            assert best is not None
            self.assertEqual(best.attempt_id, AttemptId("att-grand"))

            stats = vault.stats()
            self.assertEqual(stats.total_records, 4)
            self.assertEqual(stats.triple_filtered, 4)
            self.assertEqual(stats.roots, 1)
            self.assertEqual(dict(stats.slots), {"slot-fast": 1, "slot-primary": 3})

    def test_recover_cleans_stale_tmp_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            vault = TrajectoryVault(vault_path)
            vault.append(_make_record("a1"))
            stale_a = Path(tmpdir) / ".vault.jsonl.tmp.stale1"
            stale_b = Path(tmpdir) / ".vault.jsonl.tmp.stale2"
            stale_a.write_text("partial", encoding="utf-8")
            stale_b.write_text("partial", encoding="utf-8")

            removed = vault.recover()
            self.assertEqual(removed, 2)
            self.assertFalse(stale_a.exists())
            self.assertFalse(stale_b.exists())
            self.assertEqual(len(vault.load_all()), 1)

    def test_parquet_missing_optional_dependency_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = TrajectoryVault(Path(tmpdir) / "vault.jsonl")
            vault.append(_make_record("a1"))
            with mock.patch("open_conductor.vault.importlib.import_module") as import_mock:
                import_mock.side_effect = ModuleNotFoundError("pyarrow")
                with self.assertRaises(RuntimeError):
                    vault.export_parquet(Path(tmpdir) / "vault.parquet")
                with self.assertRaises(RuntimeError):
                    vault.import_parquet(Path(tmpdir) / "vault.parquet")

    def test_everystate_conform_vault_trace(self) -> None:
        bunx = _find_bunx()
        if bunx is None:
            self.skipTest("bunx not installed")

        trace: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            vault_path = Path(tmpdir) / "vault.jsonl"
            vault = TrajectoryVault(vault_path, writer_id="w1", trace_observer=trace.append)
            self.assertEqual(vault.append(_make_record("a1")), AppendStatus.ADDED)

            with mock.patch("open_conductor.vault.os.replace", side_effect=OSError("io")), \
                    self.assertRaises(OSError):
                vault.append(_make_record("a2"))

            stale = Path(tmpdir) / ".vault.jsonl.tmp.crashed"
            stale.write_text("partial", encoding="utf-8")
            self.assertEqual(vault.recover(), 1)
            self.assertEqual(vault.append(_make_record("a2")), AppendStatus.ADDED)
            loaded_ids = [r.attempt_id for r in vault.load_all()]
            self.assertEqual(loaded_ids, [AttemptId("a1"), AttemptId("a2")])

            trace_file = Path(tmpdir) / "vault-trace.jsonl"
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
                    str(REPO_ROOT / "specs" / "VaultAtomic.tla"),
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

    def test_promote_is_monotonic_and_atomic(self) -> None:
        raw_pending = parse_trajectory_record(
            {
                "schema_version": "1.0",
                "attempt_id": "att-prom",
                "parent_attempt_id": None,
                "run_id": "run-prom",
                "task_key": "repo/task-prom",
                "slot_id": "slot-primary",
                "policy_id": "ucb1-v1",
                "policy_params": {"exploration_c": 1.0},
                "eval_score": 1.0,
                "sealed_eval_passed": False,
                "pr_merged": False,
                "incident_free_24h": False,
                "scrubbed": True,
                "outcome": "success",
                "created_at": "2026-12-20T10:00:00Z",
                "steps": [],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = TrajectoryVault(Path(tmpdir) / "vault.jsonl")
            vault.append(raw_pending)

            with self.assertRaises(ContractError):
                vault.promote(AttemptId("missing"), sealed_eval_passed=True)

            step1 = vault.promote(AttemptId("att-prom"), sealed_eval_passed=True)
            self.assertTrue(step1.sealed_eval_passed)
            self.assertFalse(step1.passes_triple_filter())

            with self.assertRaises(ContractError):
                vault.promote(AttemptId("att-prom"), sealed_eval_passed=False)

            step2 = vault.promote(
                AttemptId("att-prom"),
                pr_merged=True,
                incident_free_24h=True,
            )
            self.assertTrue(step2.passes_triple_filter())
            reloaded = vault.get(AttemptId("att-prom"))
            self.assertEqual(reloaded, step2)

            with self.assertRaises(ContractError):
                vault.promote(AttemptId("att-prom"), pr_merged=False)
            with self.assertRaises(ContractError):
                vault.promote(AttemptId("att-prom"), incident_free_24h=False)
