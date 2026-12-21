from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from open_conductor import (
    EVOLUTION_BLOCK_END,
    EVOLUTION_BLOCK_START,
    AttemptId,
    ContractError,
    HarnessConfig,
    HarnessPart,
    HarnessProposal,
    RouterPolicy,
    TrajectoryRecord,
    apply_evolution_plan,
    build_tunable_policy_params,
    compute_harness_revisions,
    create_evolution_pr,
    dream_rsi_offline_replay,
    parse_harness_config,
    parse_router_policy,
    parse_trajectory_record,
    probe_proposal,
    propose_harness_mutations,
    router_policy_to_dict,
    run_weekly_evolution,
)


def _harness_config() -> HarnessConfig:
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
                "prune_after_days": 30,
                "pitfalls_file": "PITFALLS.md",
                "runbook_file": "RUNBOOK.md",
            },
            "evolution": {
                "golden_min_pass_rate": 0.90,
                "holdout_min_pass_rate": 0.85,
                "max_regression_delta": 0.02,
            },
        }
    )


def _record(
    attempt_id: str,
    *,
    parent_attempt_id: str | None = None,
    eval_score: float = 0.7,
    policy_params: dict[str, object] | None = None,
) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": parent_attempt_id,
            "run_id": f"run-{attempt_id}",
            "task_key": "repo/evo-01",
            "slot_id": "slot-primary",
            "policy_id": "ucb1-v1",
            "policy_params": policy_params or {"exploration_c": 1.4},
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


class TestEvolution(unittest.TestCase):
    def test_dream_rsi_replay_and_all_eight_harness_parts(self) -> None:
        root_a = _record("a0", eval_score=0.60)
        child_a1 = _record(
            "a1",
            parent_attempt_id="a0",
            eval_score=0.88,
            policy_params={
                "exploration_c": 1.2,
                "part_instructions_style": "concise",
                "part_skills_verify": "strict",
                "part_tools_timeout_s": 30,
                "part_hooks_pre_commit": True,
                "part_eval_gates_strict": True,
                "part_pitfalls_limit": 25,
                "part_runbook_compact": True,
            },
        )
        child_a2 = _record(
            "a2",
            parent_attempt_id="a0",
            eval_score=0.88,
            policy_params={"exploration_c": 2.0},
        )

        samples = dream_rsi_offline_replay((root_a, child_a2, child_a1))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].best_attempt_id, AttemptId("a1"))
        self.assertAlmostEqual(samples[0].score_gain, 0.28)

        proposals = propose_harness_mutations(samples)
        parts = {prop.target_part for prop in proposals}
        self.assertEqual(parts, set(HarnessPart))

    def test_golden_pass_holdout_fail_and_regression_gates(self) -> None:
        cfg = _harness_config()
        root = _record("r0", eval_score=0.6)
        improved = _record(
            "r1",
            parent_attempt_id="r0",
            eval_score=0.95,
            policy_params={
                "exploration_c": 1.1,
                "part_instructions_tone": "direct",
            },
        )

        def _probe(proposal: HarnessProposal) -> tuple[float, float]:
            if proposal.target_part is HarnessPart.INSTRUCTIONS:
                return (0.96, 0.70)
            return (0.95, 0.90)

        plan = run_weekly_evolution(
            (root, improved),
            cfg,
            probe_fn=_probe,
            baseline_golden=0.90,
            baseline_holdout=0.86,
        )
        self.assertEqual(len(plan.accepted_proposals), 1)
        self.assertEqual(len(plan.rejected_proposals), 1)
        self.assertEqual(plan.touched_parts, (HarnessPart.ROUTING_POLICY,))
        self.assertEqual(plan.composed_patch[HarnessPart.ROUTING_POLICY]["exploration_c"], 1.1)

        prop = plan.accepted_proposals[0]
        regressed = probe_proposal(
            prop,
            gate=cfg.evolution,
            baseline_golden=0.96,
            baseline_holdout=0.92,
            candidate_golden=0.92,
            candidate_holdout=0.92,
        )
        self.assertFalse(regressed.accepted)
        self.assertEqual(regressed.reason, "golden-gate-failed")

        with self.assertRaises(ContractError):
            probe_proposal(
                prop,
                gate=cfg.evolution,
                baseline_golden=1.5,
                baseline_holdout=0.9,
                candidate_golden=0.95,
                candidate_holdout=0.9,
            )

    def test_metadata_and_revision_keys_excluded_from_proposals(self) -> None:
        root = _record("m0", eval_score=0.0, policy_params={"factory_source": "adapter"})
        metadata_only = _record(
            "m1",
            parent_attempt_id="m0",
            eval_score=1.0,
            policy_params={
                "factory_source": "adapter",
                "factory_record_id": "42",
                "factory_agent": "ag_codex",
                "retry_backoff_s": 60,
                "harness_revision": "abc123def456",
                "prompt_revision": "987654fedcba",
            },
        )
        samples = dream_rsi_offline_replay((root, metadata_only))
        self.assertEqual(len(samples), 1)
        self.assertEqual(propose_harness_mutations(samples), ())

        mixed = _record(
            "m2",
            parent_attempt_id="m0",
            eval_score=1.0,
            policy_params={
                "factory_source": "adapter",
                "factory_record_id": "43",
                "factory_agent": "ag_codex",
                "harness_revision": "abc123def456",
                "prompt_revision": "987654fedcba",
                "exploration_c": 1.25,
            },
        )
        mixed_samples = dream_rsi_offline_replay((root, mixed))
        proposals = propose_harness_mutations(mixed_samples)
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].target_part, HarnessPart.ROUTING_POLICY)
        self.assertEqual(dict(proposals[0].patch), {"exploration_c": 1.25})

    def test_compute_harness_revisions_and_build_tunable_policy_params(self) -> None:
        cfg = _harness_config()
        policy: RouterPolicy = parse_router_policy(
            {
                "schema_version": "1.0",
                "policy_id": "ucb1-v1",
                "exploration_c": 1.35,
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
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            rev0, prompt0 = compute_harness_revisions(root, cfg)
            self.assertEqual(len(rev0), 12)
            self.assertEqual(prompt0, "missing")

            (root / "AGENTS.md").write_text("# Agents\nFollow rules.\n", encoding="utf-8")
            skills_dir = root / ".agents" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "triage.md").write_text("# Triage\n", encoding="utf-8")

            rev1, prompt1 = compute_harness_revisions(root, cfg)
            self.assertNotEqual(rev1, rev0)
            self.assertNotEqual(prompt1, "missing")
            self.assertEqual(len(prompt1), 12)
            self.assertEqual((rev1, prompt1), compute_harness_revisions(root, cfg))

            params = build_tunable_policy_params(
                policy,
                harness_config=cfg,
                repo_root=root,
                extra_params={"part_instructions_concise": True},
            )
            self.assertEqual(params["exploration_c"], 1.35)
            self.assertEqual(params["harness_revision"], rev1)
            self.assertEqual(params["prompt_revision"], prompt1)
            self.assertEqual(params["part_instructions_concise"], True)

            with self.assertRaises(ContractError):
                build_tunable_policy_params(policy, harness_config=cfg)
            private_ip = ".".join(("192", "168", "1", "5"))
            with self.assertRaises(ContractError):
                build_tunable_policy_params(
                    policy,
                    extra_params={"bad_host": f"http://{private_ip}:8000"},
                )

    def test_apply_evolution_plan_all_eight_parts_dry_run_apply_and_idempotency(self) -> None:
        cfg = _harness_config()
        root_rec = _record("e0", eval_score=0.50)
        best_rec = _record(
            "e1",
            parent_attempt_id="e0",
            eval_score=0.95,
            policy_params={
                "exploration_c": 1.15,
                "slot.slot-primary.cooldown_seconds": 90,
                "part_instructions_style": "concise",
                "part_skills_verify": "strict",
                "part_tools_timeout_s": 45,
                "part_hooks_pre_commit": True,
                "part_eval_gates_strict": True,
                "part_pitfalls_limit": 20,
                "part_runbook_compact": True,
            },
        )
        plan = run_weekly_evolution(
            (root_rec, best_rec),
            cfg,
            probe_fn=lambda _: (0.96, 0.92),
            baseline_golden=0.91,
            baseline_holdout=0.86,
        )
        self.assertEqual(set(plan.touched_parts), set(HarnessPart))

        base_policy = {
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
                    "max_consecutive_failures": 3,
                    "cooldown_seconds": 60,
                    "rate_limit_backoff_seconds": 30,
                },
            ],
            "fallback_order": ["slot-primary", "slot-fast"],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            (repo / "AGENTS.md").write_text("# Agents\n\nExisting rules.\n", encoding="utf-8")
            (repo / "PITFALLS.md").write_text("# Pitfalls\n", encoding="utf-8")
            (repo / "RUNBOOK.md").write_text("# Runbook\n", encoding="utf-8")
            (repo / ".agents" / "skills").mkdir(parents=True)
            (repo / "harness").mkdir(parents=True)
            (repo / "harness" / "tools.json").write_text(
                json.dumps({"existing_tool": "ruff"}, indent=2) + "\n",
                encoding="utf-8",
            )
            policy_file = repo / "harness" / "routing_policy.json"
            policy_file.write_text(json.dumps(base_policy, indent=2) + "\n", encoding="utf-8")
            before_agents = (repo / "AGENTS.md").read_text(encoding="utf-8")
            before_policy = policy_file.read_text(encoding="utf-8")

            dry = apply_evolution_plan(plan, cfg, repo, dry_run=True)
            self.assertTrue(dry.dry_run)
            self.assertEqual(dry.files_written, ())
            self.assertEqual(len(dry.changes), 8)
            self.assertTrue(all(item.changed for item in dry.changes))
            self.assertEqual((repo / "AGENTS.md").read_text(encoding="utf-8"), before_agents)
            self.assertEqual(policy_file.read_text(encoding="utf-8"), before_policy)
            self.assertFalse((repo / ".agents" / "skills" / "evolution_params.json").exists())

            applied = apply_evolution_plan(plan, cfg, repo, dry_run=False)
            self.assertFalse(applied.dry_run)
            self.assertEqual(applied.plan_digest, dry.plan_digest)
            self.assertEqual(applied.branch_name, f"evolution/weekly-{applied.plan_digest}")
            self.assertEqual(len(applied.files_written), 8)
            self.assertIn(".agents/skills/evolution_params.json", applied.files_written)
            self.assertIn("harness/routing_policy.json", applied.files_written)

            parsed_policy = parse_router_policy(
                json.loads(policy_file.read_text(encoding="utf-8"))
            )
            self.assertAlmostEqual(parsed_policy.exploration_c, 1.15)
            self.assertEqual(parsed_policy.slots[0].cooldown_seconds, 90)
            self.assertEqual(parsed_policy.slots[1].cooldown_seconds, 60)

            tools_data = json.loads((repo / "harness" / "tools.json").read_text(encoding="utf-8"))
            self.assertEqual(tools_data, {"existing_tool": "ruff", "timeout_s": 45})
            skills_data = json.loads(
                (repo / ".agents" / "skills" / "evolution_params.json").read_text(encoding="utf-8")
            )
            self.assertEqual(skills_data, {"verify": "strict"})

            agents_text = (repo / "AGENTS.md").read_text(encoding="utf-8")
            self.assertIn("Existing rules.", agents_text)
            self.assertIn(EVOLUTION_BLOCK_START, agents_text)
            self.assertIn(EVOLUTION_BLOCK_END, agents_text)
            self.assertIn('"style": "concise"', agents_text)

            second = apply_evolution_plan(plan, cfg, repo, dry_run=False)
            self.assertEqual(second.files_written, ())
            self.assertTrue(all(not item.changed for item in second.changes))

            follow_up = run_weekly_evolution(
                (
                    _record("f0", eval_score=0.5),
                    _record(
                        "f1",
                        parent_attempt_id="f0",
                        eval_score=0.9,
                        policy_params={"part_instructions_verify": "always"},
                    ),
                ),
                cfg,
                probe_fn=lambda _: (0.96, 0.92),
                baseline_golden=0.91,
                baseline_holdout=0.86,
            )
            merged = apply_evolution_plan(follow_up, cfg, repo, dry_run=False)
            self.assertEqual(merged.files_written, ("AGENTS.md",))
            updated_agents = (repo / "AGENTS.md").read_text(encoding="utf-8")
            self.assertIn('"style": "concise"', updated_agents)
            self.assertIn('"verify": "always"', updated_agents)

    def test_apply_evolution_plan_override_rejection_hygiene_and_pr(self) -> None:
        cfg = _harness_config()
        root_rec = _record("g0", eval_score=0.4)
        cand_rec = _record(
            "g1",
            parent_attempt_id="g0",
            eval_score=0.95,
            policy_params={
                "exploration_c": 1.05,
                "rate_limit_backoff_seconds": 45,
                "fallback_order": "slot-fast,slot-primary",
                "part_tools_retries": 2,
            },
        )
        rejected_plan = run_weekly_evolution(
            (root_rec, cand_rec),
            cfg,
            probe_fn=lambda _: (0.96, 0.70),
            baseline_golden=0.91,
            baseline_holdout=0.86,
        )
        accepted_plan = run_weekly_evolution(
            (root_rec, cand_rec),
            cfg,
            probe_fn=lambda _: (0.96, 0.92),
            baseline_golden=0.91,
            baseline_holdout=0.86,
        )
        policy_obj = parse_router_policy(
            {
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
                        "max_consecutive_failures": 3,
                        "cooldown_seconds": 60,
                        "rate_limit_backoff_seconds": 30,
                    },
                ],
                "fallback_order": ["slot-primary", "slot-fast"],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Path(tmpdir)
            custom_policy = repo / "router_policy.json"
            custom_policy.write_text(
                json.dumps(router_policy_to_dict(policy_obj), indent=2) + "\n",
                encoding="utf-8",
            )

            no_op = apply_evolution_plan(
                rejected_plan,
                cfg,
                repo,
                router_policy_path=custom_policy,
                dry_run=False,
            )
            self.assertEqual(no_op.files_written, ())
            self.assertEqual(no_op.changes, ())
            no_op_pr = create_evolution_pr(no_op, repo, dry_run=False)
            self.assertFalse(no_op_pr.executed)
            self.assertEqual(no_op_pr.commands, ())

            dry_apply = apply_evolution_plan(
                accepted_plan,
                cfg,
                repo,
                router_policy_path=custom_policy,
                dry_run=True,
            )
            dry_pr = create_evolution_pr(dry_apply, repo, base_branch="main", dry_run=True)
            self.assertTrue(dry_pr.dry_run)
            self.assertFalse(dry_pr.executed)
            self.assertEqual(len(dry_pr.commands), 5)
            self.assertEqual(
                dry_pr.commands[0],
                ("git", "checkout", "-B", dry_apply.branch_name),
            )
            self.assertEqual(
                dry_pr.commands[1],
                ("git", "add", "--", "router_policy.json", "harness/tools.json"),
            )
            self.assertEqual(dry_pr.commands[4][0:4], ("gh", "pr", "create", "--base"))

            with self.assertRaises(ContractError):
                create_evolution_pr(dry_apply, repo, dry_run=False)
            with self.assertRaises(ContractError):
                create_evolution_pr(dry_apply, repo, base_branch="bad..branch", dry_run=True)

            applied = apply_evolution_plan(
                accepted_plan,
                cfg,
                repo,
                router_policy_path=custom_policy,
                dry_run=False,
            )
            self.assertEqual(applied.files_written, ("router_policy.json", "harness/tools.json"))
            updated_policy = parse_router_policy(
                json.loads(custom_policy.read_text(encoding="utf-8"))
            )
            self.assertAlmostEqual(updated_policy.exploration_c, 1.05)
            self.assertEqual(
                [str(sid) for sid in updated_policy.fallback_order],
                ["slot-fast", "slot-primary"],
            )
            self.assertTrue(
                all(slot.rate_limit_backoff_seconds == 45 for slot in updated_policy.slots)
            )

            recorded_cmds: list[tuple[str, ...]] = []

            def _stub_runner(cmd: Sequence[str], cwd: Path) -> str:
                self.assertEqual(cwd, repo.resolve())
                recorded_cmds.append(tuple(cmd))
                if cmd[0] == "gh":
                    return "https://github.com/example/open-conductor/pull/99\n"
                return ""

            exec_pr = create_evolution_pr(
                applied,
                repo,
                base_branch="main",
                dry_run=False,
                runner=_stub_runner,
            )
            self.assertTrue(exec_pr.executed)
            self.assertEqual(len(recorded_cmds), 5)
            self.assertEqual(exec_pr.pr_url, "https://github.com/example/open-conductor/pull/99")

            bad_plan = run_weekly_evolution(
                (
                    _record("b0", eval_score=0.4),
                    _record(
                        "b1",
                        parent_attempt_id="b0",
                        eval_score=0.95,
                        policy_params={
                            "unsupported_key": 99,
                            "part_tools_should_not_write": True,
                        },
                    ),
                ),
                cfg,
                probe_fn=lambda _: (0.96, 0.92),
                baseline_golden=0.91,
                baseline_holdout=0.86,
            )
            tools_before = (repo / "harness" / "tools.json").read_text(encoding="utf-8")
            with self.assertRaises(ContractError):
                apply_evolution_plan(
                    bad_plan,
                    cfg,
                    repo,
                    router_policy_path=custom_policy,
                    dry_run=False,
                )
            self.assertEqual(
                (repo / "harness" / "tools.json").read_text(encoding="utf-8"),
                tools_before,
            )
