from __future__ import annotations

import unittest

from open_conductor import (
    AttemptId,
    ContractError,
    HarnessConfig,
    HarnessPart,
    HarnessProposal,
    TrajectoryRecord,
    dream_rsi_offline_replay,
    parse_harness_config,
    parse_trajectory_record,
    probe_proposal,
    propose_harness_mutations,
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
