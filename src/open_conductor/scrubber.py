from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

_IPV4_RE = re.compile(r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![0-9.])")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])"
    r"(?:\+\d{1,3}[-.\s])?"
    r"(?:\(\d{1,4}\)[-.\s]?|\d{2,3}[-.\s])"
    r"\d{3,4}[-.\s]\d{4}"
    r"(?![A-Za-z0-9_-])"
)
_PATH_RE = re.compile(
    r"(?:/(?:home|Users)/[A-Za-z0-9._-]+(?:/[^\s\"'<>]*)?"
    r"|/var/lib/openbot(?:/[^\s\"'<>]*)?"
    r"|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+(?:\\[^\s\"'<>]*)?)"
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r"[\s\S]*?"
    r"-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("api-key-prefix", re.compile(r"\b[sr]k-[A-Za-z0-9_-]{16,}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("bearer-token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}")),
)

_REDACTED_URL_CREDS = "REDACTED_URL_CREDS"
_REDACTED_LOCAL_HOST = "REDACTED_LOCAL_HOST"
_REDACTED_IP = "REDACTED_IP"


@dataclass(frozen=True, slots=True)
class RedactionFinding:
    field: str
    category: str
    count: int


@dataclass(frozen=True, slots=True)
class ScrubResult:
    value: object
    findings: tuple[RedactionFinding, ...]
    changed: bool


def is_non_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_unspecified
        or addr.is_multicast
    )


def _check_hygiene_string(
    text: str,
    *,
    field: str,
    findings: list[RedactionFinding],
) -> None:
    for label, pattern in _SECRET_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            findings.append(RedactionFinding(field=field, category=label, count=len(matches)))

    non_public_v4 = 0
    for ip_match in _IPV4_RE.finditer(text):
        try:
            addr = ipaddress.ip_address(ip_match.group(0))
        except ValueError:
            continue
        if is_non_public_ip(addr):
            non_public_v4 += 1
    if non_public_v4:
        findings.append(
            RedactionFinding(field=field, category="non-public-ip", count=non_public_v4)
        )

    inline_creds = 0
    local_hosts = 0
    url_non_public_ips = 0
    for url_match in _URL_RE.finditer(text):
        try:
            parsed = urlsplit(url_match.group(0))
        except ValueError:
            continue
        if (parsed.username is not None or parsed.password is not None) and not (
            parsed.username == _REDACTED_URL_CREDS and parsed.password is None
        ):
            inline_creds += 1
        hostname = parsed.hostname
        if hostname is None:
            continue
        lowered = hostname.lower()
        if lowered == "localhost" or lowered.endswith(".local"):
            local_hosts += 1
            continue
        try:
            host_ip = ipaddress.ip_address(hostname)
        except ValueError:
            continue
        if is_non_public_ip(host_ip):
            url_non_public_ips += 1

    if inline_creds:
        findings.append(
            RedactionFinding(field=field, category="url-credentials", count=inline_creds)
        )
    if local_hosts:
        findings.append(RedactionFinding(field=field, category="local-host", count=local_hosts))
    if url_non_public_ips:
        findings.append(
            RedactionFinding(field=field, category="non-public-ip", count=url_non_public_ips)
        )


def check_byom_hygiene(value: object, *, field: str = "payload") -> tuple[RedactionFinding, ...]:
    """Inspect a nested JSON-like value for secrets, inline creds, local hosts, and private IPs."""
    findings: list[RedactionFinding] = []

    def _walk(item: object, cur_field: str) -> None:
        if isinstance(item, str):
            _check_hygiene_string(item, field=cur_field, findings=findings)
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                if isinstance(key, str):
                    _check_hygiene_string(key, field=f"{cur_field}.<key>", findings=findings)
                    _walk(child, f"{cur_field}.{key}")
                else:
                    _walk(child, cur_field)
            return
        if isinstance(item, Sequence) and not isinstance(item, str | bytes | bytearray):
            for idx, child in enumerate(item):
                _walk(child, f"{cur_field}[{idx}]")

    _walk(value, field)
    return tuple(findings)


def _replace_host_in_netloc(netloc: str, hostname: str, replacement: str) -> str:
    bracketed = f"[{hostname}]"
    if bracketed in netloc:
        return netloc.replace(bracketed, replacement, 1)
    return netloc.replace(hostname, replacement, 1)


def _scrub_url(raw_url: str, counts: dict[str, int]) -> str:
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        return raw_url
    netloc = parsed.netloc
    if not netloc:
        return raw_url

    if (
        (parsed.username is not None or parsed.password is not None)
        and not (parsed.username == _REDACTED_URL_CREDS and parsed.password is None)
        and "@" in netloc
    ):
        _, hostpart = netloc.rsplit("@", 1)
        netloc = f"{_REDACTED_URL_CREDS}@{hostpart}"
        counts["url-credentials"] = counts.get("url-credentials", 0) + 1

    hostname = parsed.hostname
    if hostname is not None:
        lowered = hostname.lower()
        if lowered == "localhost" or lowered.endswith(".local"):
            netloc = _replace_host_in_netloc(netloc, hostname, _REDACTED_LOCAL_HOST)
            counts["local-host"] = counts.get("local-host", 0) + 1
        else:
            try:
                host_ip = ipaddress.ip_address(hostname)
            except ValueError:
                host_ip = None
            if host_ip is not None and is_non_public_ip(host_ip):
                replacement = (
                    _REDACTED_IP
                    if isinstance(host_ip, ipaddress.IPv4Address)
                    else _REDACTED_LOCAL_HOST
                )
                category = (
                    "non-public-ip"
                    if isinstance(host_ip, ipaddress.IPv4Address)
                    else "local-host"
                )
                netloc = _replace_host_in_netloc(netloc, hostname, replacement)
                counts[category] = counts.get(category, 0) + 1

    if netloc == parsed.netloc:
        return raw_url
    return parsed._replace(netloc=netloc).geturl()


def scrub_text(text: str, *, field: str = "text") -> tuple[str, tuple[RedactionFinding, ...]]:
    """Deterministically redact secrets, URL creds, private IPs, emails, phones, and user paths."""
    counts: dict[str, int] = {}
    current = text

    current, pem_count = _PEM_BLOCK_RE.subn("[REDACTED:SECRET]", current)
    if pem_count:
        counts["private-key"] = counts.get("private-key", 0) + pem_count

    for label, pattern in _SECRET_PATTERNS:
        current, matched = pattern.subn("[REDACTED:SECRET]", current)
        if matched:
            counts[label] = counts.get(label, 0) + matched

    current = _URL_RE.sub(lambda match: _scrub_url(match.group(0), counts), current)

    def _scrub_ipv4(match: re.Match[str]) -> str:
        raw_ip = match.group(0)
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            return raw_ip
        if is_non_public_ip(addr):
            counts["non-public-ip"] = counts.get("non-public-ip", 0) + 1
            return "[REDACTED:IP]"
        return raw_ip

    current = _IPV4_RE.sub(_scrub_ipv4, current)

    for category, pattern, token in (
        ("email", _EMAIL_RE, "[REDACTED:EMAIL]"),
        ("phone", _PHONE_RE, "[REDACTED:PHONE]"),
        ("user-path", _PATH_RE, "[REDACTED:PATH]"),
    ):
        current, matched = pattern.subn(token, current)
        if matched:
            counts[category] = counts.get(category, 0) + matched

    findings = tuple(
        RedactionFinding(field=field, category=category, count=count)
        for category, count in sorted(counts.items())
    )
    return current, findings


def scrub_mapping(value: object, *, field: str = "payload") -> ScrubResult:
    """Recursively scrub strings in a mapping or sequence without mutating inputs."""
    findings: list[RedactionFinding] = []
    changed = False

    def _walk(item: object, cur_field: str) -> object:
        nonlocal changed
        if isinstance(item, str):
            scrubbed, item_findings = scrub_text(item, field=cur_field)
            if scrubbed != item:
                changed = True
            findings.extend(item_findings)
            return scrubbed
        if isinstance(item, Mapping):
            out: dict[object, object] = {}
            for key, child in item.items():
                next_key: object = key
                if isinstance(key, str):
                    scrubbed_key, key_findings = scrub_text(key, field=f"{cur_field}.<key>")
                    if scrubbed_key != key:
                        changed = True
                    findings.extend(key_findings)
                    next_key = scrubbed_key
                out[next_key] = _walk(child, f"{cur_field}.{next_key}")
            return out
        if isinstance(item, Sequence) and not isinstance(item, str | bytes | bytearray):
            return [_walk(child, f"{cur_field}[{idx}]") for idx, child in enumerate(item)]
        return item

    scrubbed_value = _walk(value, field)
    return ScrubResult(value=scrubbed_value, findings=tuple(findings), changed=changed)
