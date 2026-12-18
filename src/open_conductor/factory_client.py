from __future__ import annotations

import contextlib
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from open_conductor.factory_adapter import build_factory_agent_patch, validate_factory_id
from open_conductor.scrubber import scrub_text
from open_conductor.types import ContractError

FACTORY_RECORDS_MAX_LIMIT = 500
FACTORY_MAX_PAGE_BYTES = 1024 * 1024
FACTORY_MAX_PATCH_BYTES = 64 * 1024

_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass(frozen=True, slots=True)
class FactoryRecordsPage:
    records: tuple[Mapping[str, object], ...]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class FactoryClientConfig:
    server_url: str
    token_env: str | None = "FACTORY_TOKEN"
    timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        normalized_url = validate_factory_server_url(self.server_url)
        object.__setattr__(self, "server_url", normalized_url)
        if self.token_env is not None and _ENV_NAME_RE.fullmatch(self.token_env) is None:
            raise ContractError("token_env must match ^[A-Z][A-Z0-9_]*$")
        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0.0
        ):
            raise ContractError("timeout_seconds must be a finite number > 0")


def validate_factory_server_url(url: str) -> str:
    """Validate and normalize a Factory HTTP(S) base URL without credentials or query parts."""
    if not url or "\x00" in url or any(ch.isspace() for ch in url):
        raise ContractError("server_url: must be a non-empty HTTP(S) URL without spaces or NUL")
    if "?" in url or "#" in url:
        raise ContractError("server_url: query and fragment components are not allowed")
    try:
        parsed = urllib.parse.urlsplit(url)
        _ = parsed.port
    except ValueError as exc:
        raise ContractError(f"server_url: invalid URL {url!r}") from exc
    if parsed.scheme not in {"http", "https"}:
        raise ContractError("server_url: scheme must be http or https")
    if not parsed.hostname:
        raise ContractError("server_url: hostname is required")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ContractError("server_url: userinfo credentials are not allowed")
    if parsed.query or parsed.fragment:
        raise ContractError("server_url: query and fragment components are not allowed")
    normalized_path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, normalized_path, "", ""))


def _to_str_dict(raw: object, field: str) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise ContractError(f"{field}: expected JSON object")
    out: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ContractError(f"{field}: object keys must be strings")
        out[key] = value
    return out


def parse_factory_records_response(body: bytes) -> FactoryRecordsPage:
    """Parse a bounded GET /api/v1/records JSON body into records and optional cursor."""
    if len(body) > FACTORY_MAX_PAGE_BYTES:
        raise ContractError(f"factory records response exceeds {FACTORY_MAX_PAGE_BYTES} bytes")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractError("factory records response is not valid UTF-8") from exc
    try:
        loaded: object = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"factory records response is invalid JSON: {exc.msg}") from exc

    if isinstance(loaded, list):
        records = tuple(
            _to_str_dict(item, f"factory.records[{idx}]") for idx, item in enumerate(loaded)
        )
        return FactoryRecordsPage(records=records, next_cursor=None)

    root = _to_str_dict(loaded, "factory.records_response")
    raw_records = root.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, str | bytes | bytearray):
        raise ContractError("factory.records_response.records: expected JSON array")
    records = tuple(
        _to_str_dict(item, f"factory.records[{idx}]") for idx, item in enumerate(raw_records)
    )

    raw_cursor = root.get("next_cursor")
    next_cursor: str | None
    if raw_cursor is None or raw_cursor == "":
        next_cursor = None
    elif isinstance(raw_cursor, str):
        next_cursor = raw_cursor
    else:
        raise ContractError("factory.records_response.next_cursor: expected string or null")

    return FactoryRecordsPage(records=records, next_cursor=next_cursor)


def _flush_sse_frame(data_lines: list[str], frame_idx: int) -> dict[str, object] | None:
    if not data_lines:
        return None
    joined = "\n".join(data_lines)
    data_lines.clear()
    if not joined.strip():
        return None
    try:
        loaded: object = json.loads(joined)
    except json.JSONDecodeError as exc:
        raise ContractError(f"sse.frame[{frame_idx}]: invalid JSON: {exc.msg}") from exc
    return _to_str_dict(loaded, f"sse.frame[{frame_idx}]")


def parse_sse_record_lines(lines: Sequence[str]) -> tuple[dict[str, object], ...]:
    """Parse SSE GET /api/v1/follow lines into Factory JSON record dicts."""
    parsed: list[dict[str, object]] = []
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            flushed = _flush_sse_frame(data_lines, len(parsed))
            if flushed is not None:
                parsed.append(flushed)
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            payload = line.removeprefix("data:")
            if payload.startswith(" "):
                payload = payload[1:]
            data_lines.append(payload)

    flushed = _flush_sse_frame(data_lines, len(parsed))
    if flushed is not None:
        parsed.append(flushed)
    return tuple(parsed)


class FactoryApiClient:
    def __init__(self, config: FactoryClientConfig) -> None:
        self._config = config

    def _current_token(self) -> str | None:
        if self._config.token_env is None:
            return None
        token = os.environ.get(self._config.token_env)
        if not token:
            return None
        return token

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        token = self._current_token()
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _scrub_error_detail(self, raw_bytes: bytes) -> str:
        snippet = raw_bytes[:512].decode("utf-8", errors="replace")
        token = self._current_token()
        if token is not None and token in snippet:
            snippet = snippet.replace(token, "[REDACTED:SECRET]")
        scrubbed, _ = scrub_text(snippet, field="factory.http_error")
        return scrubbed.strip()

    def fetch_records_page(
        self,
        *,
        limit: int = 100,
        after: str | None = None,
    ) -> FactoryRecordsPage:
        """Fetch one page from GET /api/v1/records within Factory's limit and 1 MiB cap."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ContractError("limit must be an integer")
        if limit < 1 or limit > FACTORY_RECORDS_MAX_LIMIT:
            raise ContractError(f"limit must be in [1, {FACTORY_RECORDS_MAX_LIMIT}]")
        params: dict[str, str] = {"limit": str(limit)}
        if after is not None:
            if not after or "\x00" in after:
                raise ContractError("after cursor must be a non-empty string without NUL")
            params["after"] = after

        query = urllib.parse.urlencode(params)
        url = f"{self._config.server_url}/api/v1/records?{query}"
        request = urllib.request.Request(url, headers=self._auth_headers(), method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                body = bytes(response.read(FACTORY_MAX_PAGE_BYTES + 1))
        except urllib.error.HTTPError as exc:
            with contextlib.closing(exc):
                detail = self._scrub_error_detail(bytes(exc.read(512)))
            raise ContractError(f"factory GET /api/v1/records HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ContractError(f"factory GET /api/v1/records failed: {exc}") from exc

        return parse_factory_records_response(body)

    def fetch_all_records(
        self,
        *,
        limit: int = 100,
        max_pages: int = 20,
        after: str | None = None,
    ) -> tuple[dict[str, object], ...]:
        """Paginate GET /api/v1/records until exhausted, loop detected, or max_pages reached."""
        if isinstance(max_pages, bool) or max_pages < 1:
            raise ContractError("max_pages must be an integer >= 1")
        collected: list[dict[str, object]] = []
        seen_cursors: set[str] = set()
        cursor = after
        if cursor is not None:
            seen_cursors.add(cursor)

        for _ in range(max_pages):
            page = self.fetch_records_page(limit=limit, after=cursor)
            collected.extend(dict(rec) for rec in page.records)
            if page.next_cursor is None or page.next_cursor in seen_cursors:
                break
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor

        return tuple(collected)

    def patch_agent(
        self,
        *,
        agent_id: str,
        current_harness: str,
        target_harness: str,
        model: str,
        instructions: str | None = None,
    ) -> dict[str, object]:
        """Send a strict same-harness PATCH /api/v1/agents/{id} update."""
        safe_id = validate_factory_id(agent_id, field="agent_id")
        patch_body = build_factory_agent_patch(
            current_harness=current_harness,
            target_harness=target_harness,
            model=model,
            instructions=instructions,
        )
        encoded = json.dumps(patch_body, separators=(",", ":")).encode("utf-8")
        if len(encoded) > FACTORY_MAX_PATCH_BYTES:
            raise ContractError(f"AgentPatch body exceeds {FACTORY_MAX_PATCH_BYTES} bytes")

        quoted_id = urllib.parse.quote(safe_id, safe="")
        url = f"{self._config.server_url}/api/v1/agents/{quoted_id}"
        headers = {**self._auth_headers(), "Content-Type": "application/json"}
        request = urllib.request.Request(
            url, data=encoded, headers=headers, method="PATCH"
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                raw_response = bytes(response.read(FACTORY_MAX_PAGE_BYTES + 1))
        except urllib.error.HTTPError as exc:
            with contextlib.closing(exc):
                detail = self._scrub_error_detail(bytes(exc.read(512)))
            raise ContractError(
                f"factory PATCH /api/v1/agents/{safe_id} HTTP {exc.code}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ContractError(f"factory PATCH /api/v1/agents/{safe_id} failed: {exc}") from exc

        if len(raw_response) > FACTORY_MAX_PAGE_BYTES:
            raise ContractError(f"factory PATCH response exceeds {FACTORY_MAX_PAGE_BYTES} bytes")
        if not raw_response.strip():
            return {}
        try:
            loaded: object = json.loads(raw_response.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ContractError(f"factory PATCH response invalid JSON: {exc}") from exc
        return _to_str_dict(loaded, "factory.patch_response")
