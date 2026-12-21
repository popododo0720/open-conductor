from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from open_conductor.factory_client import (
    FACTORY_MAX_PAGE_BYTES,
    FACTORY_MAX_PATCH_BYTES,
    FACTORY_MAX_RECORD_PAGE_BYTES,
    FactoryApiClient,
    FactoryClientConfig,
    parse_factory_agent_response,
    parse_factory_agents_response,
    parse_factory_logins_response,
    parse_factory_records_response,
    parse_sse_record_lines,
    validate_factory_server_url,
)
from open_conductor.types import ContractError


class _ServerState:
    def __init__(self) -> None:
        self.auth_headers: list[str | None] = []
        self.patch_bodies: list[dict[str, object]] = []
        self.request_count = 0


def _make_handler(
    state: _ServerState,
    *,
    leaked_token: str,
) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            state.request_count += 1
            state.auth_headers.append(self.headers.get("Authorization"))
            parsed = urlsplit(self.path)
            if parsed.path == "/api/v1/records":
                params = parse_qs(parsed.query)
                after_vals = params.get("after")
                after = after_vals[0] if after_vals else None
                if after == "oversized":
                    payload = b"{" + b'"records":[]' + b" " * (FACTORY_MAX_PAGE_BYTES + 32) + b"}"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                body: dict[str, object]
                if after is None:
                    body = {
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
                        "next_cursor": "cur-2",
                    }
                elif after == "cur-2":
                    body = {
                        "records": [
                            {
                                "id": "ev_02",
                                "turn": "tu_02",
                                "source": "adapter",
                                "at": "2026-12-18T12:00:10Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            }
                        ],
                        "next_cursor": None,
                    }
                else:
                    body = {"records": [], "next_cursor": None}
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            self.send_response(404)
            self.end_headers()

        def do_PATCH(self) -> None:
            state.request_count += 1
            state.auth_headers.append(self.headers.get("Authorization"))
            if self.path == "/api/v1/agents/ag_unauth":
                err = json.dumps({"error": f"denied token {leaked_token}"}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            raw_loaded: object = json.loads(raw.decode("utf-8"))
            assert isinstance(raw_loaded, dict)
            patch_dict: dict[str, object] = {
                str(key): value for key, value in raw_loaded.items()
            }
            state.patch_bodies.append(patch_dict)
            reply = json.dumps(
                {"ok": True, "agent": "ag_01", "model": patch_dict["model"]}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    return _Handler


class TestFactoryClient(unittest.TestCase):
    def test_fetch_all_records_paginated_and_sends_bearer_token(self) -> None:
        token_env = "OPEN_CONDUCTOR_TEST_FACTORY_TOKEN"
        token_value = "factory-test-token-value-123"
        state = _ServerState()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), _make_handler(state, leaked_token=token_value)
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        prev_token = os.environ.get(token_env)
        os.environ[token_env] = token_value
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=token_env,
                )
            )
            records = client.fetch_all_records(limit=1, max_pages=5)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["id"], "ev_01")
            self.assertEqual(records[1]["id"], "ev_02")
            self.assertEqual(
                state.auth_headers,
                [f"Bearer {token_value}", f"Bearer {token_value}"],
            )
        finally:
            if prev_token is None:
                os.environ.pop(token_env, None)
            else:
                os.environ[token_env] = prev_token
            server.shutdown()
            server.server_close()

    def test_patch_agent_and_error_scrubbing_and_size_caps(self) -> None:
        token_env = "OPEN_CONDUCTOR_TEST_FACTORY_TOKEN"
        token_value = "secret-bearer-token-abc987"
        state = _ServerState()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), _make_handler(state, leaked_token=token_value)
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        prev_token = os.environ.get(token_env)
        os.environ[token_env] = token_value
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}/",
                    token_env=token_env,
                )
            )
            resp = client.patch_agent(
                agent_id="ag_01",
                current_harness="worker-a",
                target_harness="worker-a",
                model="slot-fast",
                instructions="Keep diffs minimal.",
            )
            self.assertEqual(resp["ok"], True)
            self.assertEqual(
                state.patch_bodies,
                [{"model": "slot-fast", "instructions": "Keep diffs minimal."}],
            )

            before_count = state.request_count
            with self.assertRaises(ContractError):
                client.patch_agent(
                    agent_id="ag_01",
                    current_harness="worker-a",
                    target_harness="worker-b",
                    model="slot-fast",
                )
            with self.assertRaises(ContractError):
                client.patch_agent(
                    agent_id="ag_01",
                    current_harness="worker-a",
                    target_harness="worker-a",
                    model="slot-fast",
                    instructions="x" * (FACTORY_MAX_PATCH_BYTES + 1),
                )
            self.assertEqual(state.request_count, before_count)

            with self.assertRaises(ContractError) as exc_ctx:
                client.patch_agent(
                    agent_id="ag_unauth",
                    current_harness="worker-a",
                    target_harness="worker-a",
                    model="slot-fast",
                )
            self.assertIn("HTTP 401", str(exc_ctx.exception))
            self.assertNotIn(token_value, str(exc_ctx.exception))

            with self.assertRaises(ContractError):
                client.fetch_records_page(limit=10, after="oversized")
        finally:
            if prev_token is None:
                os.environ.pop(token_env, None)
            else:
                os.environ[token_env] = prev_token
            server.shutdown()
            server.server_close()

    def test_parse_sse_record_lines_and_response_parser(self) -> None:
        lines = [
            ": keepalive",
            "event: record",
            "id: 1",
            'data: {"id": "ev_01", "source": "server",',
            'data:  "at": "2026-12-18T12:00:00Z", "type": "turn_end", "payload": {}}',
            "",
            'data: {"id": "ev_02", "source": "adapter", "type": "delta", "payload": {}}',
        ]
        records = parse_sse_record_lines(lines)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["id"], "ev_01")
        self.assertEqual(records[1]["id"], "ev_02")

        with self.assertRaises(ContractError):
            parse_sse_record_lines(["data: [1, 2, 3]", ""])

        page = parse_factory_records_response(b'[{"id": "ev_01"}]')
        self.assertEqual(len(page.records), 1)
        self.assertIsNone(page.next_cursor)

    def test_validate_factory_server_url_and_config_validation(self) -> None:
        self.assertEqual(
            validate_factory_server_url("https://factory.example.com/v1/"),
            "https://factory.example.com/v1",
        )
        for bad_url in (
            "",
            "ftp://factory.example.com",
            "https://user:pass@factory.example.com",
            "https://factory.example.com?x=1",
            "https://factory.example.com#frag",
            "https://factory.example.com/bad\x00",
        ):
            with self.assertRaises(ContractError):
                validate_factory_server_url(bad_url)

        with self.assertRaises(ContractError):
            FactoryClientConfig(server_url="https://factory.example.com", token_env="bad_lower")
        with self.assertRaises(ContractError):
            FactoryClientConfig(server_url="https://factory.example.com", timeout_seconds=0.0)
        with self.assertRaises(ContractError):
            FactoryClientConfig(
                server_url="https://factory.example.com",
                max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES + 1,
            )

    def test_live_api_record_page_agents_logins_and_filters(self) -> None:
        captured_queries: list[dict[str, list[str]]] = []

        class _LiveHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                params = parse_qs(parsed.query)
                if parsed.path == "/api/v1/records":
                    captured_queries.append(params)
                    after_vals = params.get("after")
                    after = after_vals[0] if after_vals else None
                    if after is None:
                        body: dict[str, object] = {
                            "records": [],
                            "next": 2,
                            "end": False,
                        }
                    else:
                        body = {
                            "records": [
                                {
                                    "id": 3,
                                    "agent": "ag_01",
                                    "turn": "tu_03",
                                    "source": "adapter",
                                    "at": "2026-12-19T11:00:00Z",
                                    "type": "turn_end",
                                    "payload": {"outcome": "completed"},
                                }
                            ],
                            "next": 4,
                            "end": True,
                        }
                elif parsed.path == "/api/v1/agents":
                    after_vals = params.get("after")
                    after = after_vals[0] if after_vals else None
                    if after is None:
                        body = {
                            "agents": [
                                {
                                    "id": "ag_01",
                                    "name": "plug-codex",
                                    "harness": "codex",
                                    "model": "default",
                                    "grants": {"secret_refs": [], "login_group": "grp-codex"},
                                }
                            ],
                            "after": "",
                            "name": "",
                            "next": "ag_01",
                            "end": False,
                        }
                    else:
                        body = {
                            "agents": [
                                {
                                    "id": "ag_02",
                                    "name": "plug-pi",
                                    "harness": "pi",
                                    "model": "deepseek/deepseek-chat",
                                    "deleted_at": "2026-12-19T11:01:00Z",
                                }
                            ],
                            "after": "ag_01",
                            "name": "",
                            "next": "ag_02",
                            "end": True,
                        }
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

        server = ThreadingHTTPServer(("127.0.0.1", 0), _LiveHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                    max_page_bytes=FACTORY_MAX_RECORD_PAGE_BYTES,
                )
            )
            records = client.fetch_all_records(
                limit=10,
                max_pages=5,
                agent="ag_01",
                types=("step_end", "turn_end"),
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["id"], 3)
            self.assertEqual(captured_queries[0]["agent"], ["ag_01"])
            self.assertEqual(captured_queries[0]["types"], ["step_end,turn_end"])
            self.assertEqual(captured_queries[1]["after"], ["2"])

            agents = client.list_agents(limit=1, max_pages=5)
            self.assertEqual(len(agents), 2)
            self.assertEqual(agents[0].login_group, "grp-codex")
            self.assertFalse(agents[0].deleted)
            self.assertTrue(agents[1].deleted)

            logins = client.list_logins()
            self.assertEqual(len(logins), 1)
            self.assertEqual(logins[0].state_type, "needs_human")
            self.assertEqual(logins[0].why, "missing_credential")

            parsed_page = parse_factory_records_response(
                json.dumps({"records": [], "next": 5, "end": False}).encode("utf-8")
            )
            self.assertFalse(parsed_page.end)
            self.assertEqual(parsed_page.next_cursor, "5")

            with self.assertRaises(ContractError):
                parse_factory_records_response(
                    json.dumps({"records": [], "next": True, "end": False}).encode("utf-8")
                )
            with self.assertRaises(ContractError):
                parse_factory_agents_response(b'{"agents": "bad"}')
            with self.assertRaises(ContractError):
                parse_factory_logins_response(
                    b'{"logins": [{"id": "lg_1", "harness": "codex", "group": "g", "state": {}}]}'
                )

            batch = client.fetch_records_incremental(
                limit=10,
                max_pages=5,
                agent="ag_01",
                types=("step_end", "turn_end"),
            )
            self.assertEqual(len(batch.records), 1)
            self.assertEqual(batch.next_after, "4")
            self.assertTrue(batch.reached_end)
            self.assertEqual(batch.pages_fetched, 2)
        finally:
            server.shutdown()
            server.server_close()

    def test_fetch_records_incremental_tracks_resume_cursor_across_calls(self) -> None:
        seen_after: list[str | None] = []

        class _IncHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                params = parse_qs(parsed.query)
                after_vals = params.get("after")
                after = after_vals[0] if after_vals else None
                seen_after.append(after)
                if after is None:
                    body: dict[str, object] = {
                        "records": [
                            {
                                "id": 10,
                                "source": "adapter",
                                "at": "2026-12-20T10:00:00Z",
                                "type": "turn_end",
                                "payload": {"outcome": "completed"},
                            }
                        ],
                        "next": 10,
                        "end": True,
                    }
                else:
                    body = {"records": [], "next": 10, "end": True}
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _IncHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            first = client.fetch_records_incremental(limit=10, max_pages=2)
            self.assertEqual(len(first.records), 1)
            self.assertEqual(first.next_after, "10")
            self.assertTrue(first.reached_end)

            second = client.fetch_records_incremental(
                limit=10,
                max_pages=2,
                after=first.next_after,
            )
            self.assertEqual(second.records, ())
            self.assertEqual(second.next_after, "10")
            self.assertEqual(seen_after, [None, "10"])

            parsed_list = parse_factory_records_response(json.dumps([{"id": 7}]).encode("utf-8"))
            self.assertEqual(parsed_list.resume_cursor, "7")
            self.assertIsNone(parsed_list.next_cursor)

            parsed_legacy = parse_factory_records_response(
                json.dumps({"records": [{"id": "ev_9"}], "next_cursor": None}).encode("utf-8")
            )
            self.assertEqual(parsed_legacy.resume_cursor, "ev_9")
        finally:
            server.shutdown()
            server.server_close()

    def test_parse_factory_agent_response_and_get_agent(self) -> None:
        direct = parse_factory_agent_response(
            json.dumps(
                {
                    "id": "ag_direct",
                    "name": "codex-1",
                    "harness": "codex",
                    "model": "model-a",
                }
            ).encode("utf-8")
        )
        self.assertEqual(direct.agent_id, "ag_direct")
        self.assertEqual(direct.harness, "codex")
        self.assertFalse(direct.deleted)

        wrapped = parse_factory_agent_response(
            json.dumps(
                {
                    "agent": {
                        "id": "ag_wrapped",
                        "name": "omp-1",
                        "harness": "omp",
                        "model": "model-b",
                        "deleted_at": "2026-12-20T00:00:00Z",
                    }
                }
            ).encode("utf-8")
        )
        self.assertEqual(wrapped.agent_id, "ag_wrapped")
        self.assertEqual(wrapped.harness, "omp")
        self.assertTrue(wrapped.deleted)

        class _SingleAgentHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/api/v1/agents/ag_deleted":
                    encoded = json.dumps(
                        {
                            "agent": {
                                "id": "ag_deleted",
                                "name": "one-task-1",
                                "harness": "codex",
                                "model": "model-c",
                                "deleted_at": "2026-12-20T01:00:00Z",
                            }
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                self.send_response(404)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _SingleAgentHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = FactoryApiClient(
                FactoryClientConfig(
                    server_url=f"http://127.0.0.1:{server.server_port}",
                    token_env=None,
                )
            )
            fetched = client.get_agent("ag_deleted")
            self.assertEqual(fetched.agent_id, "ag_deleted")
            self.assertEqual(fetched.harness, "codex")
            self.assertTrue(fetched.deleted)
            with self.assertRaisesRegex(ContractError, "HTTP 404"):
                client.get_agent("ag_missing")
        finally:
            server.shutdown()
            server.server_close()
