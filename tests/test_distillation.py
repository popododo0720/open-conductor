from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from open_conductor import (
    CanaryController,
    CanaryStage,
    ContractError,
    DeltaFilterConfig,
    SlotId,
    TrajectoryRecord,
    build_distillation_manifest,
    parse_trajectory_record,
    render_delta_filtered_examples,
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


def _record(
    attempt_id: str,
    *,
    parent_attempt_id: str | None = None,
    eval_score: float = 0.6,
    admitted: bool = True,
) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": parent_attempt_id,
            "run_id": f"run-{attempt_id}",
            "task_key": "repo/distill-01",
            "slot_id": "slot-local",
            "policy_id": "ucb1-v1",
            "policy_params": {"exploration_c": 1.4},
            "eval_score": eval_score,
            "sealed_eval_passed": admitted,
            "pr_merged": admitted,
            "incident_free_24h": admitted,
            "scrubbed": True,
            "outcome": "success",
            "created_at": "2026-12-18T12:00:00Z",
            "steps": [],
        }
    )


class TestDistillation(unittest.TestCase):
    def test_delta_filter_and_manifest_hygiene(self) -> None:
        parent = _record("p1", eval_score=0.60)
        good_child = _record("c1", parent_attempt_id="p1", eval_score=0.82, admitted=True)
        tiny_gain = _record("c2", parent_attempt_id="p1", eval_score=0.62, admitted=True)
        unadmitted = _record("c3", parent_attempt_id="p1", eval_score=0.95, admitted=False)

        cfg = DeltaFilterConfig(min_score_delta=0.10, min_examples=1, require_triple_filter=True)
        examples = render_delta_filtered_examples(
            (parent, good_child, tiny_gain, unadmitted),
            config=cfg,
        )
        self.assertEqual(len(examples), 1)
        self.assertEqual(str(examples[0].chosen_attempt_id), "c1")
        self.assertAlmostEqual(examples[0].score_delta, 0.22)

        manifest = build_distillation_manifest(
            candidate_id="c1",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c1",
            records=(parent, good_child),
            config=cfg,
        )
        self.assertTrue(manifest.delta_passed)

        private_ip = ".".join(("10", "0", "0", "5"))
        with self.assertRaises(ContractError):
            build_distillation_manifest(
                candidate_id="c1",
                base_slot=SlotId("slot-local"),
                artifact_ref=f"https://{private_ip}/weights",
                records=(parent, good_child),
                config=cfg,
            )

    def test_canary_rollback_and_promotion(self) -> None:
        parent = _record("p1", eval_score=0.50)
        good_child = _record("c1", parent_attempt_id="p1", eval_score=0.85)
        fail_manifest = build_distillation_manifest(
            candidate_id="c1",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c1",
            records=(parent, good_child),
            config=DeltaFilterConfig(min_score_delta=0.1, min_examples=5),
        )
        self.assertFalse(fail_manifest.delta_passed)

        controller = CanaryController(min_canary_samples=2, max_error_count=1)
        controller.render(fail_manifest)
        with self.assertRaises(ContractError):
            controller.start_canary()
        self.assertEqual(controller.discard_rendered(), CanaryStage.IDLE)

        pass_manifest = build_distillation_manifest(
            candidate_id="c1",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c1",
            records=(parent, good_child),
            config=DeltaFilterConfig(min_score_delta=0.1, min_examples=1),
        )
        controller.render(pass_manifest)
        controller.start_canary()
        self.assertEqual(controller.canary_traffic, 10)
        controller.record_canary_outcome(ok=False)
        self.assertEqual(controller.stage, CanaryStage.CANARY)
        controller.record_canary_outcome(ok=False)
        self.assertEqual(controller.stage, CanaryStage.ROLLED_BACK)
        self.assertEqual(controller.canary_traffic, 0)
        self.assertEqual(controller.active_candidate, "base")

    def test_everystate_conform_canary_trace(self) -> None:
        bunx = _find_bunx()
        if bunx is None:
            self.skipTest("bunx not installed")

        parent = _record("p1", eval_score=0.50)
        child = _record("c1", parent_attempt_id="p1", eval_score=0.90)
        bad_manifest = build_distillation_manifest(
            candidate_id="c1",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c1",
            records=(parent, child),
            config=DeltaFilterConfig(min_score_delta=0.1, min_examples=5),
        )
        good_manifest_1 = build_distillation_manifest(
            candidate_id="c1",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c1",
            records=(parent, child),
            config=DeltaFilterConfig(min_score_delta=0.1, min_examples=1),
        )
        good_manifest_2 = build_distillation_manifest(
            candidate_id="c2",
            base_slot=SlotId("slot-local"),
            artifact_ref="${CONDUCTOR_OVERLAY_DIR}/adapters/c2",
            records=(parent, child),
            config=DeltaFilterConfig(min_score_delta=0.1, min_examples=1),
        )

        trace: list[dict[str, object]] = []
        ctrl = CanaryController(
            min_canary_samples=2,
            max_error_count=1,
            trace_observer=trace.append,
        )
        ctrl.render(bad_manifest)
        ctrl.discard_rendered()

        ctrl.render(good_manifest_1)
        ctrl.start_canary()
        ctrl.record_canary_outcome(ok=False)
        ctrl.record_canary_outcome(ok=False)
        self.assertEqual(ctrl.stage, CanaryStage.ROLLED_BACK)

        ctrl.render(good_manifest_2)
        ctrl.start_canary()
        ctrl.record_canary_outcome(ok=True)
        ctrl.record_canary_outcome(ok=True)
        self.assertEqual(ctrl.promote(), CanaryStage.PROMOTED)
        self.assertEqual(ctrl.active_candidate, "c2")
        self.assertEqual(ctrl.canary_traffic, 100)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = Path(tmpdir) / "canary-trace.jsonl"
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
                    str(REPO_ROOT / "specs" / "CanaryRollback.tla"),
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
