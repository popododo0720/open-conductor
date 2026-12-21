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
FACTORY_RECORDS_MAX_TYPES = 32
FACTORY_MAX_PAGE_BYTES = 1024 * 1024
FACTORY_MAX_RECORD_PAGE_BYTES = 34 * 1024 * 1024
FACTORY_MAX_PATCH_BYTES = 64 * 1024

_ENV_NAME_RE = re.compile(r"\A[A-Z][A-Z0-9_]*\Z")


@dataclass(frozen=True, slots=True)
class FactoryRecordsPage:
    records: tuple[Mapping[str, object], ...]
    next_cursor: str | None
    end: bool = True
    resume_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class FactorySyncBatch:
    records: tuple[dict[str, object], ...]
    next_after: str | None
    pages_fetched: int
    reached_end: bool


@dataclass(frozen=True, slots=True)
class FactoryAgentSummary:
    agent_id: str
    name: str
    harness: str
    model: str
    login_group: str | None = None
    deleted: bool = False
    instructions: str | None = None


@dataclass(frozen=True, slots=True)
class FactoryAgentsPage:
    agents: tuple[FactoryAgentSummary, ...]
    next_cursor: str | None
    end: bool = True


@dataclass(frozen=True, slots=True)
class FactoryLoginSummary:
    login_id: str
    harness: str
    group: str
    state_type: str
    why: str | None = None


@dataclass(frozen=True, slots=True)
class FactoryClientConfig:
    server_url: str
    token_env: str | None = "FACTORY_TOKEN"
    timeout_seconds: float = 15.0
    max_page_bytes: int = FACTORY_MAX_PAGE_BYTES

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
        if (
            isinstance(self.max_page_bytes, bool)
            or not isinstance(self.max_page_bytes, int)
            or self.max_page_bytes < 1
            or self.max_page_bytes > FACTORY_MAX_RECORD_PAGE_BYTES
        ):
            raise ContractError(
                f"max_page_bytes must be in [1, {FACTORY_MAX_RECORD_PAGE_BYTES}]"
            )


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


def _decode_json_body(body: bytes, *, max_bytes: int, label: str) -> object:
    if len(body) > max_bytes:
        raise ContractError(f"{label} exceeds {max_bytes} bytes")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractError(f"{label} is not valid UTF-8") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{label} is invalid JSON: {exc.msg}") from exc


def _last_record_id(records: Sequence[Mapping[str, object]]) -> str | None:
    if not records:
        return None
    raw_id = records[-1].get("id")
    if isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, int) and raw_id >= 0:
        return str(raw_id)
    if isinstance(raw_id, str) and raw_id:
        return raw_id
    return None


def parse_factory_records_response(
    body: bytes,
    *,
    max_bytes: int = FACTORY_MAX_PAGE_BYTES,
) -> FactoryRecordsPage:
    """Parse a bounded GET /api/v1/records JSON body into records and pagination state."""
    loaded = _decode_json_body(body, max_bytes=max_bytes, label="factory records response")

    if isinstance(loaded, list):
        records = tuple(
            _to_str_dict(item, f"factory.records[{idx}]") for idx, item in enumerate(loaded)
        )
        return FactoryRecordsPage(
            records=records,
            next_cursor=None,
            end=True,
            resume_cursor=_last_record_id(records),
        )

    root = _to_str_dict(loaded, "factory.records_response")
    raw_records = root.get("records")
    if not isinstance(raw_records, Sequence) or isinstance(raw_records, str | bytes | bytearray):
        raise ContractError("factory.records_response.records: expected JSON array")
    records = tuple(
        _to_str_dict(item, f"factory.records[{idx}]") for idx, item in enumerate(raw_records)
    )

    if "end" in root or "next" in root:
        end_value = True
        if "end" in root:
            raw_end = root["end"]
            if not isinstance(raw_end, bool):
                raise ContractError("factory.records_response.end: expected boolean")
            end_value = raw_end
        parsed_next: str | None = None
        raw_next = root.get("next")
        if raw_next is None:
            parsed_next = None
        elif isinstance(raw_next, bool):
            raise ContractError("factory.records_response.next: expected string or integer")
        elif isinstance(raw_next, int):
            if raw_next < 0:
                raise ContractError("factory.records_response.next: expected integer >= 0")
            parsed_next = str(raw_next)
        elif isinstance(raw_next, str):
            parsed_next = raw_next or None
        else:
            raise ContractError("factory.records_response.next: expected string or integer")
        next_cursor = None if end_value else parsed_next
        resume_cursor = parsed_next if parsed_next is not None else _last_record_id(records)
        return FactoryRecordsPage(
            records=records,
            next_cursor=next_cursor,
            end=end_value,
            resume_cursor=resume_cursor,
        )

    raw_cursor = root.get("next_cursor")
    next_cursor_legacy: str | None
    if raw_cursor is None or raw_cursor == "":
        next_cursor_legacy = None
    elif isinstance(raw_cursor, str):
        next_cursor_legacy = raw_cursor
    else:
        raise ContractError("factory.records_response.next_cursor: expected string or null")

    resume_legacy = (
        next_cursor_legacy if next_cursor_legacy is not None else _last_record_id(records)
    )
    return FactoryRecordsPage(
        records=records,
        next_cursor=next_cursor_legacy,
        end=next_cursor_legacy is None,
        resume_cursor=resume_legacy,
    )


def _parse_factory_agent_summary(
    agent_map: Mapping[str, object],
    field: str,
) -> FactoryAgentSummary:
    raw_id = agent_map.get("id")
    if not isinstance(raw_id, str):
        raise ContractError(f"{field}.id: expected string")
    agent_id = validate_factory_id(raw_id, field=f"{field}.id")

    raw_name = agent_map.get("name")
    raw_harness = agent_map.get("harness")
    raw_model = agent_map.get("model")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ContractError(f"{field}.name: expected non-empty string")
    if not isinstance(raw_harness, str) or not raw_harness.strip():
        raise ContractError(f"{field}.harness: expected non-empty string")
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise ContractError(f"{field}.model: expected non-empty string")

    login_group: str | None = None
    raw_grants = agent_map.get("grants")
    if raw_grants is not None:
        grants_map = _to_str_dict(raw_grants, f"{field}.grants")
        raw_login_group = grants_map.get("login_group")
        if isinstance(raw_login_group, str) and raw_login_group.strip():
            login_group = raw_login_group

    deleted = bool(agent_map.get("deleted_at"))
    raw_instructions = agent_map.get("instructions")
    instructions = raw_instructions if isinstance(raw_instructions, str) else None
    return FactoryAgentSummary(
        agent_id=agent_id,
        name=raw_name,
        harness=raw_harness,
        model=raw_model,
        login_group=login_group,
        deleted=deleted,
        instructions=instructions,
    )


def parse_factory_agent_response(
    body: bytes,
    *,
    max_bytes: int = FACTORY_MAX_PAGE_BYTES,
) -> FactoryAgentSummary:
    """Parse a bounded GET /api/v1/agents/{id} JSON body into an agent summary."""
    loaded = _decode_json_body(body, max_bytes=max_bytes, label="factory agent response")
    root = _to_str_dict(loaded, "factory.agent_response")
    if "agent" in root and "id" not in root:
        agent_map = _to_str_dict(root["agent"], "factory.agent_response.agent")
        return _parse_factory_agent_summary(agent_map, "factory.agent_response.agent")
    return _parse_factory_agent_summary(root, "factory.agent_response")


def parse_factory_agents_response(
    body: bytes,
    *,
    max_bytes: int = FACTORY_MAX_PAGE_BYTES,
) -> FactoryAgentsPage:
    """Parse a bounded GET /api/v1/agents JSON body into agent summaries and cursor state."""
    loaded = _decode_json_body(body, max_bytes=max_bytes, label="factory agents response")
    root = _to_str_dict(loaded, "factory.agents_response")
    raw_agents = root.get("agents")
    if not isinstance(raw_agents, Sequence) or isinstance(raw_agents, str | bytes | bytearray):
        raise ContractError("factory.agents_response.agents: expected JSON array")

    agents: list[FactoryAgentSummary] = []
    for idx, item in enumerate(raw_agents):
        field = f"factory.agents[{idx}]"
        agent_map = _to_str_dict(item, field)
        agents.append(_parse_factory_agent_summary(agent_map, field))

    end_value = True
    if "end" in root:
        raw_end = root["end"]
        if not isinstance(raw_end, bool):
            raise ContractError("factory.agents_response.end: expected boolean")
        end_value = raw_end

    raw_next = root.get("next")
    next_cursor: str | None = None
    if raw_next is not None:
        if not isinstance(raw_next, str):
            raise ContractError("factory.agents_response.next: expected string")
        if not end_value and raw_next:
            next_cursor = raw_next

    return FactoryAgentsPage(agents=tuple(agents), next_cursor=next_cursor, end=end_value)


def parse_factory_logins_response(
    body: bytes,
    *,
    max_bytes: int = FACTORY_MAX_PAGE_BYTES,
) -> tuple[FactoryLoginSummary, ...]:
    """Parse a bounded GET /api/v1/logins JSON body into login state summaries."""
    loaded = _decode_json_body(body, max_bytes=max_bytes, label="factory logins response")
    root = _to_str_dict(loaded, "factory.logins_response")
    raw_logins = root.get("logins")
    if not isinstance(raw_logins, Sequence) or isinstance(raw_logins, str | bytes | bytearray):
        raise ContractError("factory.logins_response.logins: expected JSON array")

    logins: list[FactoryLoginSummary] = []
    for idx, item in enumerate(raw_logins):
        field = f"factory.logins[{idx}]"
        login_map = _to_str_dict(item, field)
        raw_id = login_map.get("id")
        if not isinstance(raw_id, str):
            raise ContractError(f"{field}.id: expected string")
        login_id = validate_factory_id(raw_id, field=f"{field}.id")

        raw_harness = login_map.get("harness")
        raw_group = login_map.get("group")
        if not isinstance(raw_harness, str) or not raw_harness.strip():
            raise ContractError(f"{field}.harness: expected non-empty string")
        if not isinstance(raw_group, str) or not raw_group.strip():
            raise ContractError(f"{field}.group: expected non-empty string")

        state_map = _to_str_dict(login_map.get("state"), f"{field}.state")
        raw_state_type = state_map.get("type")
        if not isinstance(raw_state_type, str) or not raw_state_type.strip():
            raise ContractError(f"{field}.state.type: expected non-empty string")
        raw_why = state_map.get("why")
        why: str | None = raw_why if isinstance(raw_why, str) and raw_why else None
        logins.append(
            FactoryLoginSummary(
                login_id=login_id,
                harness=raw_harness,
                group=raw_group,
                state_type=raw_state_type,
                why=why,
            )
        )
    return tuple(logins)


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

    def _get_bytes(self, path: str, *, label: str) -> bytes:
        url = f"{self._config.server_url}{path}"
        request = urllib.request.Request(url, headers=self._auth_headers(), method="GET")
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                return bytes(response.read(self._config.max_page_bytes + 1))
        except urllib.error.HTTPError as exc:
            with contextlib.closing(exc):
                detail = self._scrub_error_detail(bytes(exc.read(512)))
            raise ContractError(f"factory GET {label} HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ContractError(f"factory GET {label} failed: {exc}") from exc

    def fetch_records_page(
        self,
        *,
        limit: int = 100,
        after: str | None = None,
        agent: str | None = None,
        types: Sequence[str] | None = None,
    ) -> FactoryRecordsPage:
        """Fetch one page from GET /api/v1/records within Factory's limit and page cap."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ContractError("limit must be an integer")
        if limit < 1 or limit > FACTORY_RECORDS_MAX_LIMIT:
            raise ContractError(f"limit must be in [1, {FACTORY_RECORDS_MAX_LIMIT}]")
        params: dict[str, str] = {"limit": str(limit)}
        if after is not None:
            if not after or "\x00" in after:
                raise ContractError("after cursor must be a non-empty string without NUL")
            params["after"] = after
        if agent is not None:
            params["agent"] = validate_factory_id(agent, field="agent")
        if types is not None:
            if len(types) > FACTORY_RECORDS_MAX_TYPES:
                raise ContractError(
                    f"types must contain at most {FACTORY_RECORDS_MAX_TYPES} entries"
                )
            validated_types: list[str] = []
            for idx, item in enumerate(types):
                if not item or "\x00" in item or "," in item:
                    raise ContractError(
                        f"types[{idx}]: must be a non-empty string without commas or NUL"
                    )
                validated_types.append(item)
            if validated_types:
                params["types"] = ",".join(validated_types)

        query = urllib.parse.urlencode(params)
        body = self._get_bytes(f"/api/v1/records?{query}", label="/api/v1/records")
        return parse_factory_records_response(body, max_bytes=self._config.max_page_bytes)

    def fetch_records_incremental(
        self,
        *,
        limit: int = 100,
        max_pages: int = 20,
        after: str | None = None,
        agent: str | None = None,
        types: Sequence[str] | None = None,
    ) -> FactorySyncBatch:
        """Paginate GET /api/v1/records and return collected records with resume cursor."""
        if isinstance(max_pages, bool) or max_pages < 1:
            raise ContractError("max_pages must be an integer >= 1")
        collected: list[dict[str, object]] = []
        seen_cursors: set[str] = set()
        cursor = after
        watermark = after
        pages_fetched = 0
        reached_end = False
        if cursor is not None:
            seen_cursors.add(cursor)

        for _ in range(max_pages):
            page = self.fetch_records_page(
                limit=limit, after=cursor, agent=agent, types=types
            )
            pages_fetched += 1
            collected.extend(dict(rec) for rec in page.records)
            if page.resume_cursor is not None:
                watermark = page.resume_cursor
            else:
                last_id = _last_record_id(page.records)
                if last_id is not None:
                    watermark = last_id
            if page.end or page.next_cursor is None or page.next_cursor in seen_cursors:
                reached_end = page.end or page.next_cursor is None
                break
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor

        return FactorySyncBatch(
            records=tuple(collected),
            next_after=watermark,
            pages_fetched=pages_fetched,
            reached_end=reached_end,
        )

    def fetch_all_records(
        self,
        *,
        limit: int = 100,
        max_pages: int = 20,
        after: str | None = None,
        agent: str | None = None,
        types: Sequence[str] | None = None,
    ) -> tuple[dict[str, object], ...]:
        """Paginate GET /api/v1/records until end, loop detected, or max_pages reached."""
        return self.fetch_records_incremental(
            limit=limit,
            max_pages=max_pages,
            after=after,
            agent=agent,
            types=types,
        ).records

    def fetch_agents_page(
        self,
        *,
        limit: int = 100,
        after: str | None = None,
        name: str | None = None,
    ) -> FactoryAgentsPage:
        """Fetch one page from GET /api/v1/agents."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ContractError("limit must be an integer")
        if limit < 1 or limit > FACTORY_RECORDS_MAX_LIMIT:
            raise ContractError(f"limit must be in [1, {FACTORY_RECORDS_MAX_LIMIT}]")
        params: dict[str, str] = {"limit": str(limit)}
        if after is not None:
            params["after"] = validate_factory_id(after, field="after")
        if name is not None:
            if not name.strip() or "\x00" in name:
                raise ContractError("name must be a non-empty string without NUL")
            params["name"] = name

        query = urllib.parse.urlencode(params)
        body = self._get_bytes(f"/api/v1/agents?{query}", label="/api/v1/agents")
        return parse_factory_agents_response(body, max_bytes=self._config.max_page_bytes)

    def list_agents(
        self,
        *,
        limit: int = 100,
        max_pages: int = 20,
        name: str | None = None,
    ) -> tuple[FactoryAgentSummary, ...]:
        """Paginate GET /api/v1/agents until end, loop detected, or max_pages reached."""
        if isinstance(max_pages, bool) or max_pages < 1:
            raise ContractError("max_pages must be an integer >= 1")
        collected: list[FactoryAgentSummary] = []
        seen_cursors: set[str] = set()
        cursor: str | None = None

        for _ in range(max_pages):
            page = self.fetch_agents_page(limit=limit, after=cursor, name=name)
            collected.extend(page.agents)
            if page.end or page.next_cursor is None or page.next_cursor in seen_cursors:
                break
            seen_cursors.add(page.next_cursor)
            cursor = page.next_cursor

        return tuple(collected)

    def get_agent(self, agent_id: str) -> FactoryAgentSummary:
        """Fetch a single agent summary from GET /api/v1/agents/{id}."""
        safe_id = validate_factory_id(agent_id, field="agent_id")
        encoded_id = urllib.parse.quote(safe_id, safe="")
        body = self._get_bytes(
            f"/api/v1/agents/{encoded_id}",
            label=f"/api/v1/agents/{safe_id}",
        )
        return parse_factory_agent_response(body, max_bytes=self._config.max_page_bytes)

    def list_logins(self) -> tuple[FactoryLoginSummary, ...]:
        """List configured login groups and states from GET /api/v1/logins."""
        body = self._get_bytes("/api/v1/logins", label="/api/v1/logins")
        return parse_factory_logins_response(body, max_bytes=self._config.max_page_bytes)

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
