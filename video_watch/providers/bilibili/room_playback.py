"""One fixed play-info request. Never fetch a caller URL, a video or a subtitle."""

from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlsplit

import httpx

from ...network import build_httpx_client

_PLAY_URL = "https://api.bilibili.com/x/player/playurl"
_RULES = {
    "bvid": r"BV[A-Za-z0-9]{10}", "cid": r"[1-9][0-9]{0,19}", "qn": r"[1-9][0-9]{0,2}",
    "fnver": "0", "fnval": r"[0-9]{1,5}", "fourk": "[01]", "platform": "pc", "try_look": "[01]",
}


def _valid_request(params: dict) -> bool:
    return (
        _RULES.keys() - {"try_look", "platform"} <= params.keys() <= _RULES.keys()
        and all(type(v) is str and re.fullmatch(_RULES[k], v) for k, v in params.items())
    )


def _track(item: object, *, dash: bool) -> dict | None:
    if not isinstance(item, dict):
        return None
    url = (item.get("baseUrl") or item.get("base_url")) if dash else item.get("url")
    if type(url) is not str or len(url) > 8192 or not url.isascii() or not url.isprintable():
        return None
    try:
        parsed = urlsplit(url)
        if (parsed.scheme not in {"http", "https"} or parsed.username is not None
                or parsed.port not in {None, 443} or "\\" in url or not parsed.hostname
                or not parsed.hostname.endswith((".bilivideo.com", ".bilivideo.cn", ".bilibili.com", ".hdslb.com"))):
            return None
    except ValueError:
        return None
    clean = {"baseUrl" if dash else "url": url}
    for field in ("id", "bandwidth", "length", "size"):
        number = item.get(field)
        if type(number) is int and 0 <= number <= 2**53:
            clean[field] = number
    if dash:
        codec = item.get("codecs")
        mime = item.get("mimeType") or item.get("mime_type")
        if type(codec) is str and re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", codec):
            clean["codecs"] = codec
        if mime in ("video/mp4", "audio/mp4"):
            clean["mimeType"] = mime
    return clean


def _tracks(items: object, *, dash: bool) -> list[dict]:
    if not isinstance(items, list):
        return []
    return [track for item in items[:64] if (track := _track(item, dash=dash))]


def _selection(payload: object) -> dict | None:
    if not isinstance(payload, dict) or type(payload.get("code")) is not int or payload["code"] != 0:
        return None
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    quality = data.get("quality")
    clean = {"quality": quality if type(quality) is int and 0 < quality <= 999 else 0}
    dash = data.get("dash")
    if isinstance(dash, dict):
        tracks = {k: _tracks(dash.get(k), dash=True) for k in ("video", "audio")}
        if all(tracks.values()):
            clean["dash"] = tracks
    if "dash" not in clean:
        progressive = _tracks(data.get("durl"), dash=False)
        if not progressive:
            return None
        clean["durl"] = progressive
    return {"code": 0, "data": clean}


async def lookup_playback(auth, params: dict) -> dict | None:
    if not _valid_request(params):
        return None
    # A short-lived client avoids sharing a cookie jar with any other account or transport.
    headers = auth.get_media_headers(include_auth=True)
    if not headers.get("Cookie"):
        return None
    try:
        async with asyncio.timeout(12), build_httpx_client(
            auth.config, timeout=8, follow_redirects=False
        ) as client:
            async with client.stream("GET", _PLAY_URL, params=params, headers=headers) as response:
                if response.status_code != 200:
                    return None
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > 512 * 1024:
                        return None
                    body.extend(chunk)
        return _selection(json.loads(body))
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
        return None
