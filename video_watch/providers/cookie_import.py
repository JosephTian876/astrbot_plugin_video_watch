"""Universal browser credential parser supporting Copy as cURL, Netscape cookies.txt,
Cookie-Editor/EditThisCookie JSON, and raw Cookie header strings (pure stdlib).

Security contract:
- Never logs raw cookie values or refresh tokens.
- Pure parsing only; callers validate credentials against upstream APIs before persisting.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from collections.abc import Mapping
from typing import Any

_SAMESITE_MAP: dict[str, str] = {
    "strict": "Strict",
    "lax": "Lax",
    "none": "None",
    "no_restriction": "None",
    "unspecified": "Lax",
}

_CURL_START_RE = re.compile(
    r"^\s*(?:curl(?:\.exe)?\b|Invoke-(?:WebRequest|RestMethod)\b|iwr\b|\$session\s*=)",
    re.IGNORECASE,
)
_CURL_CMD_CONT_RE = re.compile(r"\^[ \t]*\r?\n")
_CURL_BASH_CONT_RE = re.compile(r"\\[ \t]*\r?\n")
_PS_CONT_RE = re.compile(r"`[ \t]*\r?\n")

_PS_COOKIE_OBJ_RE = re.compile(
    r"System\.Net\.Cookie\(\s*([\"'])(?P<name>[^\"']+)\1\s*,\s*([\"'])(?P<val>[^\"']*)\3"
    r"(?:\s*,\s*([\"'])(?P<path>[^\"']*)\5)?(?:\s*,\s*([\"'])(?P<domain>[^\"']*)\7)?\s*\)",
    re.IGNORECASE,
)
_PS_COOKIE_HDR_RE = re.compile(
    r"([\"'])cookie\1\s*=\s*([\"'])(?P<val>.*?)\2",
    re.IGNORECASE | re.DOTALL,
)
_CURL_HEADER_FALLBACK_RE = re.compile(
    r"(?:-H|--header)\s+(?:([\"'])(?P<hdr>.*?)\1)",
    re.IGNORECASE | re.DOTALL,
)
_CURL_COOKIE_FLAG_FALLBACK_RE = re.compile(
    r"(?:-b|--cookie)\s+(?:([\"'])(?P<val>.*?)\1)",
    re.IGNORECASE | re.DOTALL,
)
_REFRESH_TOKEN_TEXT_RE = re.compile(
    r"""(?:["']?(?:ac_time_value|refresh_token)["']?\s*[:=]\s*["']?([A-Za-z0-9_.-]{6,128})["']?)""",
    re.IGNORECASE,
)


def _normalize_domain(domain: str) -> str:
    return (domain or "").strip().lower().lstrip(".")


def _domain_matches(domain: str, suffixes: tuple[str, ...]) -> bool:
    if not suffixes:
        return True
    norm = _normalize_domain(domain)
    if not norm:
        return False
    for raw_suf in suffixes:
        suf = _normalize_domain(raw_suf)
        if not suf:
            continue
        if norm == suf or norm.endswith("." + suf):
            return True
    return False


def _is_netscape_line(line: str) -> bool:
    raw = line.rstrip("\r\n")
    if not raw:
        return False
    if raw.lower().startswith("#httponly_"):
        raw = raw[len("#httponly_") :]
    elif raw.startswith("#"):
        return False
    parts = raw.split("\t")
    if len(parts) < 7:
        return False
    return parts[1].strip().upper() in ("TRUE", "FALSE") and parts[3].strip().upper() in (
        "TRUE",
        "FALSE",
    )


def detect_import_format(raw_text: str) -> str:
    """Classify credential text into 'curl' | 'netscape' | 'json' | 'header' | 'empty'."""
    text = (raw_text or "").strip()
    if not text:
        return "empty"

    if text.startswith("[") or text.startswith("{"):
        try:
            decoded = json.loads(text)
            if isinstance(decoded, (list, dict)):
                return "json"
        except json.JSONDecodeError:
            pass

    if (
        _CURL_START_RE.match(text)
        or "System.Net.Cookie" in text
        or re.search(r"\bInvoke-(?:WebRequest|RestMethod)\b", text, re.IGNORECASE)
        or (
            re.search(r"(?:^|\s)curl(?:\.exe)?\s+", text, re.IGNORECASE)
            and re.search(r"(?:\s|^)(?:-H|--header|-b|--cookie)\s+", text)
        )
    ):
        return "curl"

    lower_head = text[:256].lower()
    if "# netscape http cookie file" in lower_head or "# http cookie file" in lower_head:
        return "netscape"
    for line in text.splitlines()[:40]:
        if _is_netscape_line(line):
            return "netscape"

    return "header"


def _parse_kv_string(
    raw_kv: str,
    *,
    default_domain: str,
) -> list[dict[str, Any]]:
    text = (raw_kv or "").strip()
    if not text:
        return []
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    items: list[dict[str, Any]] = []
    # Support both `;`-delimited single header and newline-delimited `k=v` pairs
    if ";" in text:
        segments = text.split(";")
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cookie_lines = [ln for ln in lines if ln.lower().startswith("cookie:")]
        if cookie_lines:
            segments = []
            for cl in cookie_lines:
                segments.extend(cl.split(":", 1)[1].strip().split(";"))
        else:
            segments = lines

    for part in segments:
        chunk = part.strip()
        if not chunk or "=" not in chunk:
            continue
        name, value = chunk.split("=", 1)
        name = name.strip()
        if not name or any(ch.isspace() for ch in name):
            continue
        items.append(
            {
                "name": name,
                "value": value.strip(),
                "domain": default_domain,
                "path": "/",
                "_explicit_domain": False,
            }
        )
    return items


def _parse_json_cookies(
    text: str,
    *,
    default_domain: str,
) -> list[dict[str, Any]]:
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return []

    if isinstance(decoded, Mapping):
        if isinstance(decoded.get("cookies"), list):
            decoded = decoded["cookies"]
        else:
            # Plain key-value JSON object like {"SESSDATA": "...", "bili_jct": "..."}
            kv_items: list[dict[str, Any]] = []
            for k, v in decoded.items():
                name = str(k or "").strip()
                if not name or name.lower() in ("ac_time_value", "refresh_token"):
                    continue
                if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    kv_items.append(
                        {
                            "name": name,
                            "value": str(v),
                            "domain": default_domain,
                            "path": "/",
                            "_explicit_domain": False,
                        }
                    )
            return kv_items

    if not isinstance(decoded, list):
        return []

    out: list[dict[str, Any]] = []
    for entry in decoded:
        if not isinstance(entry, Mapping):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        value = str(entry.get("value") if entry.get("value") is not None else "")
        raw_domain = str(entry.get("domain") or "").strip()
        has_domain = bool(raw_domain)
        domain = raw_domain or default_domain
        path = str(entry.get("path") or "/").strip() or "/"
        cookie: dict[str, Any] = {
            "name": name,
            "value": value,
            "domain": domain,
            "path": path,
            "_explicit_domain": has_domain,
        }
        if "httpOnly" in entry:
            cookie["httpOnly"] = bool(entry["httpOnly"])
        if "secure" in entry:
            cookie["secure"] = bool(entry["secure"])
        raw_ss = str(entry.get("sameSite") or "").strip().lower()
        if raw_ss in _SAMESITE_MAP:
            cookie["sameSite"] = _SAMESITE_MAP[raw_ss]
        exp = entry.get("expires", entry.get("expirationDate"))
        if exp is not None:
            try:
                exp_f = float(exp)
                if math.isfinite(exp_f) and exp_f > 0:
                    cookie["expires"] = exp_f
            except (TypeError, ValueError):
                pass
        out.append(cookie)
    return out


def _parse_netscape_cookies(
    text: str,
    *,
    default_domain: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line.strip():
            continue
        http_only = False
        if line.lower().startswith("#httponly_"):
            http_only = True
            line = line[len("#httponly_") :]
        elif line.lstrip().startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 7:
            continue
        raw_domain = parts[0].strip()
        path = parts[2].strip() or "/"
        secure = parts[3].strip().upper() == "TRUE"
        exp_raw = parts[4].strip()
        name = parts[5].strip()
        value = "\t".join(parts[6:]).strip()
        if not name:
            continue

        cookie: dict[str, Any] = {
            "name": name,
            "value": value,
            "domain": raw_domain or default_domain,
            "path": path,
            "httpOnly": http_only,
            "secure": secure,
            "_explicit_domain": bool(raw_domain),
        }
        if exp_raw:
            try:
                exp_f = float(exp_raw)
                if math.isfinite(exp_f) and exp_f > 0:
                    cookie["expires"] = exp_f
            except ValueError:
                pass
        out.append(cookie)
    return out


def _unescape_cmd_curl(text: str) -> str:
    # Join Windows CMD `^` line continuations and unescape `^"` / `^%` / `^&` / `^;` / `^^`
    joined = _CURL_CMD_CONT_RE.sub(" ", text)
    return re.sub(r"\^([\"%&;^|<>!])", r"\1", joined)


def _parse_curl_cookies(
    text: str,
    *,
    default_domain: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # 1. PowerShell `System.Net.Cookie("name", "value", "path", "domain")`
    ps_joined = _PS_CONT_RE.sub(" ", text)
    for m in _PS_COOKIE_OBJ_RE.finditer(ps_joined):
        name = m.group("name").strip()
        if not name:
            continue
        raw_domain = (m.group("domain") or "").strip()
        out.append(
            {
                "name": name,
                "value": m.group("val"),
                "domain": raw_domain or default_domain,
                "path": (m.group("path") or "/").strip() or "/",
                "_explicit_domain": bool(raw_domain),
            }
        )

    # 2. PowerShell `-Headers @{ "cookie" = "k1=v1; k2=v2" }`
    for m in _PS_COOKIE_HDR_RE.finditer(ps_joined):
        out.extend(_parse_kv_string(m.group("val"), default_domain=default_domain))

    if out:
        return out

    # 3. Standard bash / cmd cURL
    is_cmd = bool(_CURL_CMD_CONT_RE.search(text) or '^"' in text)
    normalized = _unescape_cmd_curl(text) if is_cmd else _CURL_BASH_CONT_RE.sub(" ", text)

    cookie_blobs: list[str] = []
    try:
        tokens = shlex.split(normalized, posix=True)
    except ValueError:
        tokens = []

    if tokens:
        idx = 0
        total = len(tokens)
        while idx < total:
            tok = tokens[idx]
            if tok in ("-H", "--header") and idx + 1 < total:
                hdr = tokens[idx + 1]
                if hdr.lower().lstrip().startswith("cookie:"):
                    cookie_blobs.append(hdr.split(":", 1)[1].strip())
                idx += 2
                continue
            if tok.startswith("--header="):
                hdr = tok.split("=", 1)[1]
                if hdr.lower().lstrip().startswith("cookie:"):
                    cookie_blobs.append(hdr.split(":", 1)[1].strip())
                idx += 1
                continue
            if tok in ("-b", "--cookie") and idx + 1 < total:
                val = tokens[idx + 1]
                if "=" in val:
                    cookie_blobs.append(val)
                idx += 2
                continue
            if tok.startswith("--cookie="):
                val = tok.split("=", 1)[1]
                if "=" in val:
                    cookie_blobs.append(val)
                idx += 1
                continue
            idx += 1

    if not cookie_blobs:
        for m in _CURL_HEADER_FALLBACK_RE.finditer(normalized):
            hdr = m.group("hdr")
            if hdr.lower().lstrip().startswith("cookie:"):
                cookie_blobs.append(hdr.split(":", 1)[1].strip())
        for m in _CURL_COOKIE_FLAG_FALLBACK_RE.finditer(normalized):
            val = m.group("val")
            if "=" in val:
                cookie_blobs.append(val)

    for blob in cookie_blobs:
        out.extend(_parse_kv_string(blob, default_domain=default_domain))
    return out


def parse_universal_cookies(
    raw_text: str,
    *,
    default_domain: str = ".douyin.com",
    domain_suffixes: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Auto-detect and parse cURL / Netscape / JSON / raw header cookies into Playwright dicts."""
    text = (raw_text or "").strip()
    if not text:
        return []

    fmt = detect_import_format(text)
    if fmt == "json":
        parsed = _parse_json_cookies(text, default_domain=default_domain)
    elif fmt == "curl":
        parsed = _parse_curl_cookies(text, default_domain=default_domain)
    elif fmt == "netscape":
        parsed = _parse_netscape_cookies(text, default_domain=default_domain)
    elif fmt == "header":
        parsed = _parse_kv_string(text, default_domain=default_domain)
    else:
        parsed = []

    if not parsed:
        return []

    has_explicit_domains = any(bool(item.get("_explicit_domain")) for item in parsed)
    if domain_suffixes and has_explicit_domains:
        parsed = [
            item
            for item in parsed
            if _domain_matches(str(item.get("domain") or ""), domain_suffixes)
        ]

    # Deduplicate by (name.lower(), normalized_domain, path) so cross-subdomain
    # cookies (e.g. `.douyin.com` vs `creator.douyin.com` / `sso.douyin.com`)
    # stay intact instead of overwriting each other; same-scope duplicates keep latest.
    dedup_order: list[tuple[str, str, str]] = []
    dedup_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in parsed:
        clean = {k: v for k, v in item.items() if k != "_explicit_domain"}
        name = str(clean.get("name") or "").strip()
        if not name:
            continue
        norm_dom = _normalize_domain(str(clean.get("domain") or default_domain))
        path = str(clean.get("path") or "/").strip() or "/"
        key = (name.lower(), norm_dom, path)
        if key not in dedup_map:
            dedup_order.append(key)
        dedup_map[key] = clean

    return [dedup_map[key] for key in dedup_order]


def extract_cookie_map(
    raw_text: str,
    *,
    default_domain: str = ".douyin.com",
    domain_suffixes: tuple[str, ...] = (),
) -> dict[str, str]:
    """Return `{name: value}` mapping from any supported browser credential format.

    When the same cookie name exists on both the root domain (matching `default_domain`)
    and a narrower subdomain (e.g. `creator.douyin.com`), prefer the root-domain value.
    """
    cookies = parse_universal_cookies(
        raw_text,
        default_domain=default_domain,
        domain_suffixes=domain_suffixes,
    )
    root_norm = _normalize_domain(default_domain)
    out: dict[str, str] = {}
    is_root_choice: dict[str, bool] = {}
    for c in cookies:
        name = str(c.get("name") or "").strip()
        if not name:
            continue
        val = str(c.get("value") or "")
        dom_norm = _normalize_domain(str(c.get("domain") or default_domain))
        matches_root = bool(root_norm) and (dom_norm == root_norm)
        if name not in out:
            out[name] = val
            is_root_choice[name] = matches_root
        elif matches_root or not is_root_choice.get(name, False):
            out[name] = val
            is_root_choice[name] = matches_root
    return out


def extract_refresh_token(raw_text: str) -> str:
    """Auto-detect optional Bilibili `ac_time_value` / `refresh_token` if embedded in pasted text."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    if text.startswith("{") or text.startswith("["):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, Mapping):
            for key in ("ac_time_value", "refresh_token"):
                val = decoded.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            for container_key in ("localStorage", "local_storage", "storage"):
                sub = decoded.get(container_key)
                if isinstance(sub, Mapping):
                    for key in ("ac_time_value", "refresh_token"):
                        val = sub.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
        elif isinstance(decoded, list):
            for item in decoded:
                if isinstance(item, Mapping):
                    name = str(item.get("name") or "").strip().lower()
                    if name in ("ac_time_value", "refresh_token"):
                        val = str(item.get("value") or "").strip()
                        if val:
                            return val

    m = _REFRESH_TOKEN_TEXT_RE.search(text)
    if m:
        return m.group(1).strip()
    return ""
