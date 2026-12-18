from __future__ import annotations

import unittest

from open_conductor import (
    ContractError,
    check_byom_hygiene,
    scrub_mapping,
    scrub_text,
    scrub_trajectory_payload,
)


def _dirty_trajectory() -> dict[str, object]:
    private_ip = ".".join(("10", "0", "0", "8"))
    token = "sk-" + "z" * 24
    return {
        "schema_version": "1.0",
        "attempt_id": "att-010",
        "parent_attempt_id": None,
        "run_id": "run-010",
        "task_key": f"repo/fix email admin@example.com path /home/dev/repo token {token}",
        "slot_id": "slot-primary",
        "policy_id": "ucb1-v1",
        "policy_params": {
            "endpoint_note": f"https://user:secret@{private_ip}:8443/v1",
            "phone_note": "+1-555-234-5678",
        },
        "eval_score": 0.91,
        "sealed_eval_passed": True,
        "pr_merged": True,
        "incident_free_24h": True,
        "scrubbed": False,
        "outcome": "success",
        "created_at": "2026-12-18T12:00:00Z",
        "steps": [
            {
                "step_index": 0,
                "kind": "tool",
                "ok": True,
                "latency_ms": 50,
                "token_count": 100,
            }
        ],
    }


class TestScrubber(unittest.TestCase):
    def test_scrub_text_redacts_secrets_ips_urls_and_pii(self) -> None:
        token_sk = "sk-" + "a" * 24
        token_gh = "ghp_" + "b" * 36
        token_aws = "AKIA" + "0" * 16
        token_slack = "xoxb-" + "12345-abcde"
        pem_block = (
            "-----BEGIN PRIVATE KEY-----\n"
            "MIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8=\n"
            "-----END PRIVATE KEY-----"
        )
        private_ip = ".".join(("192", "168", "1", "42"))
        loopback_ip = ".".join(("127", "0", "0", "1"))
        home_path = "/home/" + "alice/src/secret.env"
        local_svc_path = "/var/lib/" + "openbot/data/vault.jsonl"

        sample = (
            f"tokens={token_sk} {token_gh} {token_aws} {token_slack} "
            f"bearer Bearer {'c' * 20} "
            f"pem={pem_block} "
            f"url=https://admin:pw@localhost:8080/api "
            f"ip={private_ip} {loopback_ip} "
            f"mail=dev.person@example.org phone=010-1234-5678 "
            f"paths={home_path} {local_svc_path}"
        )

        scrubbed, findings = scrub_text(sample, field="log")
        self.assertTrue(findings)
        for sensitive in (
            token_sk,
            token_gh,
            token_aws,
            token_slack,
            "MIIBVQIBADAN",
            "admin:pw",
            "localhost",
            private_ip,
            loopback_ip,
            "dev.person@example.org",
            "010-1234-5678",
            "/home/alice",
            "/var/lib/openbot",
        ):
            self.assertNotIn(sensitive, scrubbed)

        self.assertIn("[REDACTED:SECRET]", scrubbed)
        self.assertIn("[REDACTED:IP]", scrubbed)
        self.assertIn("[REDACTED:EMAIL]", scrubbed)
        self.assertIn("[REDACTED:PHONE]", scrubbed)
        self.assertIn("[REDACTED:PATH]", scrubbed)

        second_pass, second_findings = scrub_text(scrubbed, field="log")
        self.assertEqual(second_pass, scrubbed)
        self.assertEqual(second_findings, ())

        for finding in findings:
            self.assertGreaterEqual(finding.count, 1)
            self.assertEqual(finding.field, "log")

    def test_scrub_preserves_safe_timestamps_public_urls_and_slots(self) -> None:
        safe = (
            "slot-primary run at 2026-12-18T12:00:00Z via https://api.example.com/v1 "
            "repo=src/open_conductor/cli.py"
        )
        scrubbed, findings = scrub_text(safe)
        self.assertEqual(scrubbed, safe)
        self.assertEqual(findings, ())

    def test_scrub_mapping_is_immutable_and_idempotent(self) -> None:
        private_ip = ".".join(("10", "1", "2", "3"))
        payload: dict[str, object] = {
            "endpoint": f"http://{private_ip}:8000/v1",
            "items": ["contact user@example.com", 42, True, None],
        }
        first = scrub_mapping(payload)
        self.assertTrue(first.changed)
        self.assertEqual(payload["endpoint"], f"http://{private_ip}:8000/v1")

        second = scrub_mapping(first.value)
        self.assertFalse(second.changed)
        self.assertEqual(second.findings, ())
        self.assertEqual(second.value, first.value)

    def test_scrub_trajectory_payload_marks_scrubbed_and_validates(self) -> None:
        dirty = _dirty_trajectory()
        result = scrub_trajectory_payload(dirty)
        self.assertTrue(result.changed)
        self.assertTrue(result.record.scrubbed)
        self.assertTrue(result.record.passes_triple_filter())
        self.assertNotIn("admin@example.com", str(result.record.task_key))
        self.assertEqual(check_byom_hygiene(result.record.policy_params), ())

        invalid = dict(dirty)
        invalid.pop("attempt_id")
        with self.assertRaises(ContractError):
            scrub_trajectory_payload(invalid)

        missing_scrubbed = dict(dirty)
        missing_scrubbed.pop("scrubbed")
        with self.assertRaises(ContractError):
            scrub_trajectory_payload(missing_scrubbed)
