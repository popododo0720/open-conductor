from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from open_conductor import (
    GUIDANCE_BLOCK_END,
    GUIDANCE_BLOCK_START,
    ContractError,
    HarnessConfig,
    HarnessPart,
    TrajectoryRecord,
    merge_compacted_instructions,
    parse_harness_config,
    parse_knowledge_markdown,
    parse_trajectory_record,
    render_compacted_instructions_summary,
    run_sleep_compaction,
)


def _harness_config(*, prune_after_days: int = 30) -> HarnessConfig:
    return parse_harness_config(
        {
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
                "prune_after_days": prune_after_days,
                "pitfalls_file": "PITFALLS.md",
                "runbook_file": "RUNBOOK.md",
            },
            "evolution": {
                "golden_min_pass_rate": 0.95,
                "holdout_min_pass_rate": 0.9,
                "max_regression_delta": 0.02,
            },
        }
    )


def _record(
    attempt_id: str,
    *,
    task_key: str,
    outcome: str,
    created_at: datetime,
    scrubbed: bool = True,
    admitted: bool = True,
) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": None,
            "run_id": f"run-{attempt_id}",
            "task_key": task_key,
            "slot_id": "slot-primary",
            "policy_id": "ucb1-v1",
            "policy_params": {"exploration_c": 1.4},
            "eval_score": 0.92 if outcome == "success" else 0.1,
            "sealed_eval_passed": admitted,
            "pr_merged": admitted,
            "incident_free_24h": admitted,
            "scrubbed": scrubbed,
            "outcome": outcome,
            "created_at": created_at.isoformat().replace("+00:00", "Z"),
            "steps": [
                {
                    "step_index": 0,
                    "kind": "verify",
                    "ok": outcome == "success",
                    "latency_ms": 100,
                    "token_count": 50,
                }
            ],
        }
    )


class TestCompaction(unittest.TestCase):
    def test_sleep_compaction_prunes_30d_and_is_idempotent(self) -> None:
        now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
        stale_31d = _record(
            "att-old",
            task_key="repo/stale-task",
            outcome="failure",
            created_at=now - timedelta(days=31),
        )
        fresh_29d = _record(
            "att-29d",
            task_key="repo/fresh-pitfall",
            outcome="timeout",
            created_at=now - timedelta(days=29),
        )
        good_run = _record(
            "att-good",
            task_key="repo/good-task",
            outcome="success",
            created_at=now - timedelta(days=1),
            admitted=True,
        )
        unscrubbed = _record(
            "att-dirty",
            task_key="repo/dirty",
            outcome="failure",
            created_at=now,
            scrubbed=False,
        )
        unadmitted_success = _record(
            "att-unadmitted",
            task_key="repo/pending",
            outcome="success",
            created_at=now,
            admitted=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = _harness_config(prune_after_days=30)

            first = run_sleep_compaction(
                root,
                cfg,
                (stale_31d, fresh_29d, good_run, unscrubbed, unadmitted_success),
                now=now,
            )
            self.assertEqual(first.pruned_count, 1)
            self.assertEqual(first.pitfalls_entries, 1)
            self.assertEqual(first.runbook_entries, 1)
            self.assertEqual(first.retained_count, 2)
            self.assertEqual(set(first.touched_parts), {HarnessPart.PITFALLS, HarnessPart.RUNBOOK})
            self.assertEqual(set(first.files_written), {"PITFALLS.md", "RUNBOOK.md"})

            pitfalls_bytes = (root / "PITFALLS.md").read_bytes()
            runbook_bytes = (root / "RUNBOOK.md").read_bytes()
            self.assertEqual(len(parse_knowledge_markdown(pitfalls_bytes.decode("utf-8"))), 1)
            self.assertEqual(len(parse_knowledge_markdown(runbook_bytes.decode("utf-8"))), 1)

            second = run_sleep_compaction(
                root,
                cfg,
                (stale_31d, fresh_29d, good_run, unscrubbed, unadmitted_success),
                now=now,
            )
            self.assertEqual(second.files_written, ())
            self.assertEqual(second.touched_parts, ())
            self.assertEqual((root / "PITFALLS.md").read_bytes(), pitfalls_bytes)
            self.assertEqual((root / "RUNBOOK.md").read_bytes(), runbook_bytes)

            refreshed = _record(
                "att-refresh",
                task_key="repo/fresh-pitfall",
                outcome="timeout",
                created_at=now,
            )
            third = run_sleep_compaction(root, cfg, (refreshed,), now=now + timedelta(days=5))
            self.assertEqual(third.pruned_count, 0)
            self.assertEqual(third.pitfalls_entries, 1)
            parsed = parse_knowledge_markdown((root / "PITFALLS.md").read_text(encoding="utf-8"))
            self.assertEqual(len(parsed[0].source_attempts), 2)

    def test_symlink_escape_is_rejected(self) -> None:
        now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as outside:
            root = Path(tmpdir)
            escape_target = Path(outside) / "escape.md"
            escape_target.write_text("outside", encoding="utf-8")
            (root / "PITFALLS.md").symlink_to(escape_target)
            with self.assertRaises(ContractError):
                run_sleep_compaction(root, _harness_config(), (), now=now)

    def test_compaction_preserves_evolution_block_in_pitfalls_and_runbook(self) -> None:
        now = datetime(2026, 12, 18, 12, 0, 0, tzinfo=UTC)
        cfg = _harness_config()
        evo_block = "\n".join(
            [
                "<!-- open-conductor:evolution:start -->",
                "### Open-Conductor Evolved Parameters (pitfalls)",
                "",
                "```json",
                '{\n  "limit": 25\n}',
                "```",
                "<!-- open-conductor:evolution:end -->",
            ]
        )
        failed_rec = _record(
            "att-fail",
            task_key="repo/comp-evo",
            outcome="failure",
            created_at=now,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "PITFALLS.md").write_text(f"# Pitfalls\n\n{evo_block}\n", encoding="utf-8")

            first = run_sleep_compaction(root, cfg, (failed_rec,), now=now)
            self.assertEqual(first.pitfalls_entries, 1)
            content = (root / "PITFALLS.md").read_text(encoding="utf-8")
            self.assertIn("<!-- open-conductor:evolution:start -->", content)
            self.assertIn('"limit": 25', content)
            self.assertEqual(len(parse_knowledge_markdown(content)), 1)

            second = run_sleep_compaction(root, cfg, (failed_rec,), now=now)
            self.assertEqual(second.files_written, ())

    def test_render_compacted_instructions_summary_bounded_and_deterministic(self) -> None:
        now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
        cfg = _harness_config(prune_after_days=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertIsNone(render_compacted_instructions_summary(root, cfg))

            fail_rec = _record(
                "att-fail-1",
                task_key="repo/flaky-check",
                outcome="failure",
                created_at=now - timedelta(hours=1),
            )
            good_rec = _record(
                "att-good-1",
                task_key="repo/stable-fix",
                outcome="success",
                created_at=now,
                admitted=True,
            )
            run_sleep_compaction(root, cfg, (fail_rec, good_rec), now=now)

            summary = render_compacted_instructions_summary(root, cfg)
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertIn("[Open-Conductor Compacted Guidance]", summary)
            self.assertIn("Pitfalls:", summary)
            self.assertIn("Runbook:", summary)
            self.assertIn("repo/flaky-check", summary)
            self.assertIn("repo/stable-fix", summary)
            self.assertEqual(summary, render_compacted_instructions_summary(root, cfg))

            bounded = render_compacted_instructions_summary(root, cfg, max_bytes=96)
            self.assertIsNotNone(bounded)
            assert bounded is not None
            self.assertLessEqual(len(bounded.encode("utf-8")), 96)

    def test_merge_compacted_instructions_preserves_base_and_is_idempotent(self) -> None:
        self.assertIsNone(merge_compacted_instructions("Base role.", None))
        self.assertIsNone(merge_compacted_instructions("Base role.", "   \n  "))

        g1 = "[Open-Conductor Compacted Guidance]\nPitfalls:\n- task: avoid timeout"
        g2 = "[Open-Conductor Compacted Guidance]\nRunbook:\n- task: run check.sh"

        wrapped = merge_compacted_instructions(None, g1)
        self.assertIsNotNone(wrapped)
        assert wrapped is not None
        self.assertTrue(wrapped.startswith(f"{GUIDANCE_BLOCK_START}\n"))
        self.assertTrue(wrapped.endswith(f"\n{GUIDANCE_BLOCK_END}"))
        self.assertEqual(merge_compacted_instructions(wrapped, g1), wrapped)

        base = "You are a dedicated Codex worker."
        merged_v1 = merge_compacted_instructions(base, g1)
        self.assertIsNotNone(merged_v1)
        assert merged_v1 is not None
        self.assertTrue(merged_v1.startswith(f"{base}\n\n{GUIDANCE_BLOCK_START}\n"))
        self.assertIn("avoid timeout", merged_v1)
        self.assertTrue(merged_v1.endswith(f"\n{GUIDANCE_BLOCK_END}"))
        self.assertEqual(merge_compacted_instructions(merged_v1, g1), merged_v1)

        merged_v2 = merge_compacted_instructions(merged_v1, g2)
        self.assertIsNotNone(merged_v2)
        assert merged_v2 is not None
        self.assertTrue(merged_v2.startswith(f"{base}\n\n{GUIDANCE_BLOCK_START}\n"))
        self.assertNotIn("avoid timeout", merged_v2)
        self.assertIn("run check.sh", merged_v2)
        self.assertEqual(merged_v2.count(GUIDANCE_BLOCK_START), 1)
        self.assertEqual(merged_v2.count(GUIDANCE_BLOCK_END), 1)

        legacy_only = f"{g1}"
        migrated_only = merge_compacted_instructions(legacy_only, g2)
        self.assertEqual(migrated_only, f"{GUIDANCE_BLOCK_START}\n{g2}\n{GUIDANCE_BLOCK_END}")

        legacy_with_base = f"{base}\n\n{g1}"
        migrated = merge_compacted_instructions(legacy_with_base, g2)
        self.assertEqual(migrated, merged_v2)

        tight = merge_compacted_instructions(base, g1, max_total_bytes=160)
        self.assertIsNotNone(tight)
        assert tight is not None
        self.assertTrue(tight.startswith(f"{base}\n\n{GUIDANCE_BLOCK_START}\n"))
        self.assertTrue(tight.endswith(f"\n{GUIDANCE_BLOCK_END}"))
        self.assertLessEqual(len(tight.encode("utf-8")), 160)

        full_base = "X" * 120
        preserved = merge_compacted_instructions(full_base, g1, max_total_bytes=120)
        self.assertEqual(preserved, full_base)

        for bad in (0, True, 60001):
            with self.assertRaises(ContractError):
                merge_compacted_instructions(base, g1, max_total_bytes=bad)
