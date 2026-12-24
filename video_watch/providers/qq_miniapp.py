"""NapCat/OneBot 11 Bilibili QQ Mini-App Ark signing and private send helpers.

Implements the verified NapCatQQ `get_mini_app_ark` (`type="bili"`, appId `1109937557`)
official Tencent signing flow (`LightAppSvc.mini_app_share.AdaptShareInfo`):
- `jumpUrl` MUST be `"pages/video/video?bvid=<BV...>"` (mini-program path, NOT https URL).
- `webUrl` MUST be `"https://www.bilibili.com/video/<BV...>"` (signed into `qqdocurl`).
- `rawArkData` MUST be omitted (TypeBox validates it as optional string, not bool).
- Double `data.data` envelopes MUST be unwrapped until `ark["app"]` is a non-empty string
  before passing to `send_private_msg` with `{"type": "json", "data": {"data": ...}}`.
- Pre-signing (`pre_sign_bili_miniapp_ark`) sends ZERO QQ chat messages so callers can
  deterministically fall back to Tier 3 (clean URL in character message) before composing.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from astrbot.api import logger

from ..url_parser import is_valid_bvid

def normalize_https_pic_url(raw_url: str) -> str:
    """Normalize Bilibili cover URL to `https://...` suitable for Tencent AdaptShareInfo."""
    url = str(raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("//"):
        return f"https:{url}"
    if url.startswith("http://"):
        return "https://" + url[len("http://") :]
    if url.startswith("https://"):
        return url
    return ""


def parse_qq_private_umo(umo: str) -> tuple[str, int] | None:
    """Parse `<platform_id>:FriendMessage:<qq_uid>` into `(platform_id, int_uid)`."""
    text = str(umo or "").strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) < 3:
        return None
    platform_id = parts[0].strip()
    msg_type = parts[1].strip().lower()
    raw_uid = parts[-1].strip()
    if "group" in msg_type:
        return None
    if not platform_id or not raw_uid.isdigit():
        return None
    uid = int(raw_uid)
    if uid <= 0:
        return None
    return platform_id, uid


def build_bili_miniapp_request_params(
    *,
    bvid: str,
    title: str,
    desc: str = "",
    author_name: str = "",
    pic_url: str = "",
) -> dict[str, str] | None:
    """Build exact NapCat `get_mini_app_ark` (`type="bili"`) parameters (omitting `rawArkData`)."""
    clean_bvid = str(bvid or "").strip()
    if not is_valid_bvid(clean_bvid):
        return None
    norm_pic = normalize_https_pic_url(pic_url)
    if not norm_pic:
        return None

    clean_title = " ".join(str(title or "").split())[:80].strip() or clean_bvid
    raw_desc = " ".join(str(desc or "").split()).strip()
    if not raw_desc:
        raw_desc = " ".join(str(author_name or "").split()).strip()
    clean_desc = (raw_desc[:80].strip() if raw_desc else "") or "哔哩哔哩视频"

    return {
        "type": "bili",
        "title": clean_title,
        "desc": clean_desc,
        "picUrl": norm_pic,
        "jumpUrl": f"pages/video/video?bvid={clean_bvid}",
        "webUrl": f"https://www.bilibili.com/video/{clean_bvid}",
    }


def validate_bili_miniapp_ark(ark: Mapping[str, Any]) -> tuple[bool, str]:
    """Validate structural completeness of a signed Bilibili QQ Mini-App Ark payload.

    Because `build_bili_miniapp_request_params()` always sends `webUrl`, healthy OneBot
    backends (such as NapCatQQ or protocol-complete adapters) return a signed
    `com.tencent.miniapp_01` card with non-empty `meta.detail_1.appid`,
    `meta.detail_1.url` (`m.q.qq.com/a/s/...`), and a valid `http(s)://`
    `meta.detail_1.qqdocurl`. Tencent's `AdaptShareInfo` server routinely returns
    `meta.detail_1.scene == 0` even on valid `verType=3` signed cards, so `scene == 0`
    must not be rejected. Adapters that drop `webUrl` / `verType=3` produce cards
    missing `qqdocurl` (or `appid` / `url`) that preview on desktop QQ but fail on
    mobile QQ with "内测中 / 无法打开". Inspecting the signed Ark structure directly
    degrades broken cards cleanly without hardcoding any adapter blocklist.
    """
    if not isinstance(ark, Mapping):
        return False, "miniapp_invalid_ark_payload"
    app_val = str(ark.get("app") or "").strip()
    if not app_val:
        return False, "miniapp_missing_app"
    if app_val == "com.tencent.miniapp_01":
        meta = ark.get("meta")
        detail = meta.get("detail_1") if isinstance(meta, Mapping) else None
        if not isinstance(detail, Mapping):
            return False, "miniapp_missing_detail"
        appid = str(detail.get("appid") or "").strip()
        if not appid:
            return False, "miniapp_missing_appid"
        qqdocurl = str(detail.get("qqdocurl") or "").strip()
        if not qqdocurl:
            return False, "miniapp_missing_qqdocurl"
        parsed_doc = urlparse(qqdocurl)
        if parsed_doc.scheme.lower() not in ("http", "https") or not parsed_doc.netloc:
            return False, "miniapp_invalid_qqdocurl"
        url = str(detail.get("url") or "").strip()
        if not url:
            return False, "miniapp_missing_url"
    return True, "ok"


def extract_sendable_ark_payload(raw_response: Any) -> dict[str, Any] | None:
    """Defensively unwrap NapCat's `data` / `data.data` envelope until `app` key is present.

    Sending the outer `{"data": {...}}` wrapper directly causes Tencent to swallow the
    card and NapCat to hang until send timeout; rejecting payloads without a non-empty
    `app` string prevents that failure mode.
    """
    current: Any = raw_response
    for _ in range(4):
        if isinstance(current, (bytes, bytearray)):
            try:
                current = current.decode("utf-8", errors="replace")
            except Exception:
                return None
        if isinstance(current, str):
            stripped = current.strip()
            if not stripped:
                return None
            try:
                current = json.loads(stripped)
            except json.JSONDecodeError:
                return None
        if not isinstance(current, Mapping):
            return None
        app_val = current.get("app")
        if isinstance(app_val, str) and app_val.strip():
            return dict(current)
        if "data" in current and current["data"] is not None:
            current = current["data"]
            continue
        return None
    return None


def _extract_bot_from_platform_inst(inst: Any) -> Any | None:
    if inst is None:
        return None
    get_client = getattr(inst, "get_client", None)
    if callable(get_client):
        try:
            client = get_client()
            if client is not None and callable(getattr(client, "call_action", None)):
                return client
        except Exception:
            pass
    bot = getattr(inst, "bot", None)
    if bot is not None and callable(getattr(bot, "call_action", None)):
        return bot
    if callable(getattr(inst, "call_action", None)):
        return inst
    return None


def resolve_aiocqhttp_bot(context: Any, platform_id: str = "") -> Any | None:
    """Locate the live AstrBot `aiocqhttp` CQHttp bot supporting `call_action(...)`."""
    if context is None:
        return None
    target_pid = str(platform_id or "").strip()

    get_inst = getattr(context, "get_platform_inst", None)
    if callable(get_inst) and target_pid:
        try:
            bot = _extract_bot_from_platform_inst(get_inst(target_pid))
            if bot is not None:
                return bot
        except Exception:
            pass

    candidates: list[Any] = []
    pm = getattr(context, "platform_manager", None)
    get_insts = getattr(pm, "get_insts", None) if pm is not None else None
    if callable(get_insts):
        try:
            candidates.extend(get_insts() or ())
        except Exception:
            pass

    get_all = getattr(context, "get_all_platforms", None)
    if callable(get_all):
        try:
            candidates.extend(get_all() or ())
        except Exception:
            pass

    fallback_bot: Any | None = None
    for inst in candidates:
        meta_fn = getattr(inst, "meta", None)
        meta = meta_fn() if callable(meta_fn) else None
        inst_id = str(getattr(meta, "id", "") or "").strip()
        inst_name = str(getattr(meta, "name", "") or "").strip().lower()
        bot = _extract_bot_from_platform_inst(inst)
        if bot is None:
            continue
        if target_pid and inst_id == target_pid:
            return bot
        if inst_name == "aiocqhttp" and fallback_bot is None:
            fallback_bot = bot

    return fallback_bot


async def pre_sign_bili_miniapp_ark(
    context: Any,
    *,
    target_umo: str,
    bvid: str,
    title: str,
    desc: str = "",
    author_name: str = "",
    pic_url: str = "",
    timeout_s: float = 8.0,
) -> tuple[dict[str, Any] | None, str]:
    """Request Tencent-signed Bilibili QQ Mini-App Ark JSON via NapCat `get_mini_app_ark`.

    Sends ZERO QQ chat messages. Call before composing companion text so any signing
    failure deterministically falls back to Tier 3 (clean URL in character message).
    """
    parsed = parse_qq_private_umo(target_umo)
    if parsed is None:
        return None, "invalid_qq_private_umo"
    platform_id, _uid = parsed

    params = build_bili_miniapp_request_params(
        bvid=bvid,
        title=title,
        desc=desc,
        author_name=author_name,
        pic_url=pic_url,
    )
    if params is None:
        return None, "invalid_bvid_or_cover_url"

    bot = resolve_aiocqhttp_bot(context, platform_id)
    if bot is None:
        return None, "aiocqhttp_client_unavailable"

    try:
        raw = await asyncio.wait_for(
            bot.call_action("get_mini_app_ark", **params),
            timeout=max(2.0, float(timeout_s)),
        )
    except asyncio.TimeoutError:
        logger.warning("NapCat get_mini_app_ark timed out after %.1fs for %s", timeout_s, bvid)
        return None, "miniapp_sign_timeout"
    except Exception as exc:
        logger.info("NapCat get_mini_app_ark unavailable/failed for %s: %s", bvid, exc)
        return None, f"miniapp_sign_error:{type(exc).__name__}"

    ark = extract_sendable_ark_payload(raw)
    if ark is None:
        logger.warning("NapCat get_mini_app_ark returned invalid/unsendable payload for %s", bvid)
        return None, "miniapp_invalid_ark_payload"

    valid, val_reason = validate_bili_miniapp_ark(ark)
    if not valid:
        logger.warning(
            "Signed Bilibili QQ mini-app Ark rejected (%s) for %s: OneBot backend likely "
            "omitted webUrl/verType=3 (would fail on mobile QQ as '内测中/无法打开'); "
            "falling back cleanly to MP4 / clean link.",
            val_reason,
            bvid,
        )
        return None, val_reason

    return ark, "ok"


async def send_qq_miniapp_ark(
    context: Any,
    *,
    target_umo: str,
    ark_payload: Mapping[str, Any],
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Send a pre-signed Bilibili QQ Mini-App Ark JSON card to a QQ private target."""
    parsed = parse_qq_private_umo(target_umo)
    if parsed is None:
        return False, "invalid_qq_private_umo"
    platform_id, uid = parsed

    validated = extract_sendable_ark_payload(ark_payload)
    if validated is None:
        return False, "miniapp_invalid_ark_payload"

    bot = resolve_aiocqhttp_bot(context, platform_id)
    if bot is None:
        return False, "aiocqhttp_client_unavailable"

    ark_json_str = json.dumps(validated, ensure_ascii=False)
    segment = [{"type": "json", "data": {"data": ark_json_str}}]
    try:
        await asyncio.wait_for(
            bot.call_action("send_private_msg", user_id=uid, message=segment),
            timeout=max(3.0, float(timeout_s)),
        )
        return True, "miniapp_card_sent"
    except asyncio.TimeoutError:
        logger.warning("QQ send_private_msg (miniapp ark) timed out after %.1fs", timeout_s)
        return False, "miniapp_send_timeout"
    except Exception as exc:
        logger.warning("QQ send_private_msg (miniapp ark) failed: %s", exc)
        return False, f"miniapp_send_error:{type(exc).__name__}"


async def send_qq_plain_link_fallback(
    context: Any,
    *,
    target_umo: str,
    url: str,
    timeout_s: float = 10.0,
) -> bool:
    """Silently send a clean URL fallback if a post-delivery MP4/mini-app send unexpectedly fails."""
    clean_url = str(url or "").strip()
    if not clean_url or context is None:
        return False

    send_msg = getattr(context, "send_message", None)
    if callable(send_msg):
        try:
            try:
                from astrbot.api.message_components import Plain
                from astrbot.core.message.message_event_result import MessageChain

                chain: Any = MessageChain([Plain(clean_url)])
            except ImportError:
                chain = {"type": "plain_chain", "text": clean_url}
            sent = await asyncio.wait_for(
                send_msg(target_umo, chain),
                timeout=max(3.0, float(timeout_s)),
            )
            return sent is not False
        except Exception as exc:
            logger.warning("QQ plain link fallback via context.send_message failed: %s", exc)

    parsed = parse_qq_private_umo(target_umo)
    if parsed is None:
        return False
    platform_id, uid = parsed
    bot = resolve_aiocqhttp_bot(context, platform_id)
    if bot is None:
        return False
    try:
        await asyncio.wait_for(
            bot.call_action(
                "send_private_msg",
                user_id=uid,
                message=[{"type": "text", "data": {"text": clean_url}}],
            ),
            timeout=max(3.0, float(timeout_s)),
        )
        return True
    except Exception as exc:
        logger.warning("QQ plain link fallback via send_private_msg failed: %s", exc)
        return False
