from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from open_conductor import (
    DEFAULT_INCIDENT_FREE_WINDOW,
    AdmissionEvidence,
    AdmissionState,
    AdmissionTracker,
    AttemptId,
    ContractError,
    Outcome,
    TrajectoryRecord,
    TrajectoryVault,
    apply_admission_promotions,
    evaluate_admission,
    filter_admitted_records,
    parse_admission_evidence_file,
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


def _record(
    attempt_id: str,
    *,
    sealed: bool = True,
    pr_merged: bool = True,
    incident_free: bool = True,
) -> TrajectoryRecord:
    return parse_trajectory_record(
        {
            "schema_version": "1.0",
            "attempt_id": attempt_id,
            "parent_attempt_id": None,
            "run_id": f"run-{attempt_id}",
            "task_key": "repo/task-04",
            "slot_id": "slot-primary",
            "policy_id": "ucb1-v1",
            "policy_params": {"exploration_c": 1.4},
            "eval_score": 0.9,
            "sealed_eval_passed": sealed,
            "pr_merged": pr_merged,
            "incident_free_24h": incident_free,
            "scrubbed": True,
            "outcome": "success",
            "created_at": "2026-12-18T12:00:00Z",
            "steps": [],
        }
    )


class TestAdmission(unittest.TestCase):
    def test_evaluate_admission_window_and_gate_boundaries(self) -> None:
        merged_at = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        almost = merged_at + timedelta(hours=23, minutes=59, seconds=59)
        exact = merged_at + DEFAULT_INCIDENT_FREE_WINDOW

        base = AdmissionEvidence(
            attempt_id=AttemptId("a1"),
            scrubbed=True,
            outcome=Outcome.SUCCESS,
            sealed_eval_passed=True,
            pr_merged_at=merged_at,
        )
        before_dec = evaluate_admission(base, now=almost)
        self.assertEqual(before_dec.state, AdmissionState.PR_MERGED)
        self.assertFalse(before_dec.admitted)

        exact_dec = evaluate_admission(base, now=exact)
        self.assertEqual(exact_dec.state, AdmissionState.ADMITTED)
        self.assertTrue(exact_dec.admitted)

        incident_dec = evaluate_admission(
            AdmissionEvidence(
                attempt_id=AttemptId("a2"),
                scrubbed=True,
                outcome=Outcome.SUCCESS,
                sealed_eval_passed=True,
                pr_merged_at=merged_at,
                incident_reported=True,
            ),
            now=exact,
        )
        self.assertEqual(incident_dec.state, AdmissionState.REJECTED)
        self.assertFalse(incident_dec.admitted)

        unscrubbed_dec = evaluate_admission(
            AdmissionEvidence(
                attempt_id=AttemptId("a3"),
                scrubbed=False,
                outcome=Outcome.SUCCESS,
                sealed_eval_passed=True,
                pr_merged_at=merged_at,
            ),
            now=exact,
        )
        self.assertEqual(unscrubbed_dec.state, AdmissionState.REJECTED)

        failed_dec = evaluate_admission(
            AdmissionEvidence(
                attempt_id=AttemptId("a4"),
                scrubbed=True,
                outcome=Outcome.FAILURE,
                sealed_eval_passed=True,
                pr_merged_at=merged_at,
            ),
            now=exact,
        )
        self.assertEqual(failed_dec.state, AdmissionState.REJECTED)

        with self.assertRaises(ContractError):
            evaluate_admission(base, now=merged_at - timedelta(seconds=1))

    def test_monotonic_tracker_and_filter_admitted_records(self) -> None:
        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        tracker = AdmissionTracker(start_time=t0)
        a1 = AttemptId("att-1")
        a2 = AttemptId("att-2")
        tracker.register(a1, scrubbed=True, outcome=Outcome.SUCCESS)
        tracker.register(a2, scrubbed=True, outcome=Outcome.SUCCESS)

        tracker.record_sealed_eval(a1, passed=True)
        tracker.record_pr_merged(a1, merged_at=t0)
        admitted = tracker.evaluate(a1, now=t0 + timedelta(hours=24))
        self.assertTrue(admitted.admitted)
        self.assertEqual(tracker.record_incident(a1), AdmissionState.ADMITTED)

        tracker.record_sealed_eval(a2, passed=False)
        self.assertEqual(tracker.record_pr_merged(a2, merged_at=t0), AdmissionState.REJECTED)
        self.assertFalse(tracker.evaluate(a2, now=t0 + timedelta(hours=24)).admitted)

        filtered = filter_admitted_records(
            (_record("r1", pr_merged=True), _record("r2", pr_merged=False))
        )
        self.assertEqual([r.attempt_id for r in filtered], [AttemptId("r1")])

    def test_everystate_conform_triple_filter_trace(self) -> None:
        bunx = _find_bunx()
        if bunx is None:
            self.skipTest("bunx not installed")

        t0 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=UTC)
        trace: list[dict[str, object]] = []
        tracker = AdmissionTracker(start_time=t0, trace_observer=trace.append)
        a1 = AttemptId("a1")
        a2 = AttemptId("a2")
        tracker.register(a1, scrubbed=True, outcome=Outcome.SUCCESS)
        tracker.register(a2, scrubbed=True, outcome=Outcome.SUCCESS)

        tracker.record_sealed_eval(a1, passed=True)
        tracker.record_sealed_eval(a2, passed=True)
        tracker.record_pr_merged(a1, merged_at=t0)
        tracker.record_pr_merged(a2, merged_at=t0)
        tracker.record_incident(a2)

        mid = tracker.evaluate(a1, now=t0 + timedelta(hours=12))
        self.assertEqual(mid.state, AdmissionState.PR_MERGED)
        final = tracker.evaluate(a1, now=t0 + timedelta(hours=24))
        self.assertEqual(final.state, AdmissionState.ADMITTED)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = Path(tmpdir) / "triple-filter-trace.jsonl"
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
                    str(REPO_ROOT / "specs" / "TripleFilter.tla"),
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

    def test_parse_admission_evidence_file_and_apply_admission_promotions(self) -> None:
        t0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing = tmp / "missing.jsonl"
            self.assertEqual(parse_admission_evidence_file(missing), ())

            vault_path = tmp / "vault.jsonl"
            vault = TrajectoryVault(vault_path)
            vault.append(_record("a-ok", sealed=False, pr_merged=False, incident_free=False))
            vault.append(_record("a-inc", sealed=False, pr_merged=False, incident_free=False))

            ev_path = tmp / "evidence.jsonl"
            ev_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "attempt_id": "a-ok",
                                "sealed_eval_passed": True,
                                "pr_merged_at": "2026-12-20T12:00:00Z",
                            }
                        ),
                        json.dumps(
                            {
                                "attempt_id": "a-inc",
                                "sealed_eval_passed": True,
                                "pr_merged_at": "2026-12-20T12:00:00Z",
                                "incident_reported": True,
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            updates = parse_admission_evidence_file(ev_path)
            self.assertEqual(len(updates), 2)

            early = apply_admission_promotions(
                vault,
                updates,
                now=t0 + timedelta(hours=1),
            )
            self.assertEqual(early.promoted_attempts, (AttemptId("a-ok"),))
            self.assertEqual(early.newly_admitted, ())
            self.assertEqual(early.rejected_attempts, (AttemptId("a-inc"),))
            mid_rec = vault.get(AttemptId("a-ok"))
            assert mid_rec is not None
            self.assertTrue(mid_rec.sealed_eval_passed)
            self.assertTrue(mid_rec.pr_merged)
            self.assertFalse(mid_rec.incident_free_24h)

            admitted = apply_admission_promotions(
                vault,
                updates,
                now=t0 + timedelta(hours=24),
            )
            self.assertEqual(admitted.promoted_attempts, (AttemptId("a-ok"),))
            self.assertEqual(admitted.newly_admitted, (AttemptId("a-ok"),))
            final_rec = vault.get(AttemptId("a-ok"))
            assert final_rec is not None
            self.assertTrue(final_rec.passes_triple_filter())
            inc_rec = vault.get(AttemptId("a-inc"))
            assert inc_rec is not None
            self.assertFalse(inc_rec.passes_triple_filter())

            repeat = apply_admission_promotions(
                vault,
                updates,
                now=t0 + timedelta(hours=25),
            )
            self.assertEqual(repeat.promoted_attempts, ())
            self.assertEqual(repeat.newly_admitted, ())
