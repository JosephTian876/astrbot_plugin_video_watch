"""Regression tests for Issue #71 (Stage 1A):
1. Multi-account Bilibili session fingerprint isolation (direct switch & logout -> different account)
   vs same-account relogin buvid preservation, plus whitelisted real `extra_cookies` handling.
2. Fail-open real `Set-Cookie: b_nut` homepage capture in `ensure_buvid()`.
3. Physically bounded watch heartbeat split (`report_watch_start`, `report_watch_finish`,
   and backward-compatible `report_watch_heartbeat` with zero 0ms synthetic double-POST).
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import pytest

from video_watch.models import VideoMedia, WatchConfig
from video_watch.providers.bilibili.auth import (
    _IMPORT_EXTRA_COOKIE_KEYS,
    BilibiliAuthManager,
)
from video_watch.providers.bilibili.http_client import BilibiliHttpClient
from video_watch.providers.bilibili.risk_hub import BilibiliRiskHub


def _parse_form(request: httpx.Request) -> dict[str, str]:
    raw = request.content.decode("utf-8", errors="replace")
    parsed = urllib.parse.parse_qs(raw, keep_blank_values=True)
    return {k: v[0] if v else "" for k, v in parsed.items()}


def _make_ready_auth(
    tmp_path: Path,
    client: httpx.AsyncClient,
    *,
    mid: int = 100001,
    sess: str = "SESS_OK",
    jct: str = "CSRF_OK",
) -> BilibiliAuthManager:
    auth = BilibiliAuthManager(tmp_path, http_client=client)
    auth.buvid3 = "B3_READY"
    auth.buvid4 = "B4_READY"
    auth.b_nut = "1745000001"
    auth.buvid_fetched_at = 9_999_999_999.0
    auth._sessdata = sess
    auth._bili_jct = jct
    auth._dede_user_id = str(mid)
    auth._mid = mid
    auth._last_account_mid = mid
    return auth


# ---------------------------------------------------------------------------
# 1. Whitelisted real `extra_cookies`: persistence, isolation, & non-leakage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_import_cookies_extra_whitelist_persistence_isolation_and_no_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_api_cookies: list[str] = []
    captured_cdn_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": "B3_A", "b_4": "B4_A"}},
                headers=[("Set-Cookie", "b_nut=1745000100; Path=/; Domain=.bilibili.com")],
            )
        if "/x/web-interface/nav" in url:
            ck = request.headers.get("cookie", "")
            captured_api_cookies.append(ck)
            if "SESSDATA=SESS_A" in ck and "bili_jct=JCT_A" in ck:
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "isLogin": True,
                            "mid": 111001,
                            "uname": "账号甲",
                            "face": "https://i0.hdslb.com/bfs/face/a.jpg",
                            "level_info": {"current_level": 5},
                        },
                    },
                )
            return httpx.Response(200, json={"code": -101, "data": {"isLogin": False}})
        if "bilivideo.com" in url:
            captured_cdn_headers.append(dict(request.headers))
            return httpx.Response(200, content=b"\x00\x00\x00\x18ftypmp42" + b"0" * 1024)
        return httpx.Response(404)

    caplog.set_level(logging.DEBUG)
    raw_cookie = (
        "Cookie: SESSDATA=SESS_A; bili_jct=JCT_A; DedeUserID=111001; "
        "bili_ticket=REAL_TICKET_A; bili_ticket_expires=1799999999; "
        "_uuid=REAL_UUID_A; b_lsid=REAL_LSID_A; buvid_fp=REAL_FP_A; rpdid=REAL_RPDID_A; "
        "non_whitelist_noise=SHOULD_DROP; evil_injected=bad\nval"
    )
    extra_secrets = (
        "REAL_TICKET_A",
        "1799999999",
        "REAL_UUID_A",
        "REAL_LSID_A",
        "REAL_FP_A",
        "REAL_RPDID_A",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        res = await auth.import_cookies(raw_cookie)
        assert res["ok"] is True

        # Whitelist exact keys saved; non-whitelisted dropped
        assert _IMPORT_EXTRA_COOKIE_KEYS == (
            "bili_ticket",
            "bili_ticket_expires",
            "_uuid",
            "b_lsid",
            "buvid_fp",
            "rpdid",
        )
        saved_json = json.loads((tmp_path / "bili_session.json").read_text(encoding="utf-8"))
        assert set(saved_json["extra_cookies"].keys()) == set(_IMPORT_EXTRA_COOKIE_KEYS)
        assert "non_whitelist_noise" not in saved_json["extra_cookies"]
        assert saved_json["last_account_mid"] == 111001

        # Authenticated cookie_header includes all 6 deduplicated; anonymous excludes ALL of them
        auth_hdr = auth.cookie_header()
        anon_hdr = auth.anonymous_cookie_header()
        assert auth_hdr == auth.get_cookie_header(include_auth=True)
        assert anon_hdr == auth.get_cookie_header(include_auth=False)

        pairs = [part.split("=", 1)[0].strip() for part in auth_hdr.split(";") if "=" in part]
        assert len(pairs) == len(set(pairs)), "Duplicate cookie keys in cookie_header()"
        for k in _IMPORT_EXTRA_COOKIE_KEYS:
            assert f"{k}=" in auth_hdr
            assert f"{k}=" not in anon_hdr
        for sec in extra_secrets:
            assert sec in auth_hdr
            assert sec not in anon_hdr

        # Never leaks to return dict, get_account_info(), logs, guest CEP preview, or CDN
        dumped_res = json.dumps(res, ensure_ascii=False)
        dumped_info = json.dumps(auth.get_account_info().to_dict(), ensure_ascii=False)
        for sec in extra_secrets:
            assert sec not in dumped_res
            assert sec not in dumped_info
            assert sec not in caplog.text

        guest = BilibiliAuthManager(None)
        assert guest.is_logged_in() is False
        assert guest.cookie_header() == ""
        assert guest.anonymous_cookie_header() == ""

        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)
        media = VideoMedia(
            platform="bilibili",
            media_id="BV1Rcmd0001A",
            lowbr_video_urls=["https://upos-sz-mirror.bilivideo.com/clean.mp4"],
        )
        dl = await bili.download_video(media, tmp_path / "clean.mp4")
        assert dl.is_file()
        assert len(captured_cdn_headers) == 1
        assert "cookie" not in {k.lower() for k in captured_cdn_headers[0]}

        # Reload preserves extra_cookies while logged in
        reloaded = BilibiliAuthManager(tmp_path, http_client=client)
        for sec in extra_secrets:
            assert sec in reloaded.cookie_header()
            assert sec not in reloaded.anonymous_cookie_header()

        # Expired import must NOT touch existing extra_cookies
        bad = await reloaded.import_cookies("SESSDATA=EXPIRED; bili_jct=BAD; _uuid=BAD_UUID")
        assert bad["ok"] is False
        assert "REAL_UUID_A" in reloaded.cookie_header()
        assert "BAD_UUID" not in reloaded.cookie_header()

        # Logout immediately wipes extra_cookies while keeping buvid + last_account_mid
        await reloaded.logout()
        assert reloaded.is_logged_in() is False
        assert reloaded.buvid3 == "B3_A"
        assert reloaded.buvid4 == "B4_A"
        assert reloaded.b_nut == "1745000100"
        for sec in extra_secrets:
            assert sec not in reloaded.cookie_header()
            assert sec not in reloaded.anonymous_cookie_header()
        persisted_out = json.loads((tmp_path / "bili_session.json").read_text(encoding="utf-8"))
        assert persisted_out["extra_cookies"] == {}
        assert persisted_out["last_account_mid"] == 111001


# ---------------------------------------------------------------------------
# 2. Multi-account fingerprint isolation vs same-account relogin
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_account_switch_direct_and_after_logout_resets_buvid_and_extra_cookies(
    tmp_path: Path,
) -> None:
    spi_calls = [0]
    nav_cookies: list[tuple[int, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            spi_calls[0] += 1
            n = spi_calls[0]
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": f"B3_GEN_{n}", "b_4": f"B4_GEN_{n}"}},
                headers=[("Set-Cookie", f"b_nut=174500020{n}; Path=/; Domain=.bilibili.com")],
            )
        if "/x/web-interface/nav" in url:
            ck = request.headers.get("cookie", "")
            if "SESSDATA=SESS_A" in ck:
                nav_cookies.append((1001, ck))
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"isLogin": True, "mid": 1001, "uname": "A"}},
                )
            if "SESSDATA=SESS_B" in ck:
                nav_cookies.append((2002, ck))
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"isLogin": True, "mid": 2002, "uname": "B"}},
                )
            if "SESSDATA=SESS_C" in ck:
                nav_cookies.append((3003, ck))
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"isLogin": True, "mid": 3003, "uname": "C"}},
                )
            return httpx.Response(200, json={"code": -101, "data": {"isLogin": False}})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        # Login A with explicit extra_cookies
        r_a = await auth.import_cookies(
            "SESSDATA=SESS_A; bili_jct=JCT_A; DedeUserID=1001; "
            "buvid3=B3_ACCT_A; buvid4=B4_ACCT_A; b_nut=BNUT_ACCT_A; "
            "_uuid=UUID_A; bili_ticket=TICKET_A"
        )
        assert r_a["ok"] is True
        assert auth.buvid3 == "B3_ACCT_A"
        assert auth.buvid4 == "B4_ACCT_A"
        assert auth.b_nut == "BNUT_ACCT_A"
        assert "UUID_A" in auth.cookie_header()

        # Case 1: Logout A -> re-login SAME account A without buvid -> preserves A's buvid!
        await auth.logout()
        reloaded_same = BilibiliAuthManager(tmp_path, http_client=client)
        r_a2 = await reloaded_same.import_cookies(
            "SESSDATA=SESS_A; bili_jct=JCT_A; DedeUserID=1001"
        )
        assert r_a2["ok"] is True
        assert reloaded_same.buvid3 == "B3_ACCT_A"
        assert reloaded_same.buvid4 == "B4_ACCT_A"
        assert reloaded_same.b_nut == "BNUT_ACCT_A"
        assert reloaded_same.buvid_fetched_at > 0.0

        # Case 2: Direct switch A -> B (no explicit buvid for B)
        # Must NOT send A's buvid or A's extra_cookies on B's /nav, and MUST clear buvid + fetched_at
        reloaded_same._extra_cookies = {"_uuid": "UUID_A_STALE"}
        r_b = await reloaded_same.import_cookies(
            "SESSDATA=SESS_B; bili_jct=JCT_B; DedeUserID=2002"
        )
        assert r_b["ok"] is True
        assert reloaded_same.self_mid == 2002
        b_nav_ck = [ck for mid, ck in nav_cookies if mid == 2002][-1]
        assert "B3_ACCT_A" not in b_nav_ck
        assert "B4_ACCT_A" not in b_nav_ck
        assert "BNUT_ACCT_A" not in b_nav_ck
        assert "UUID_A_STALE" not in b_nav_ck
        assert reloaded_same.buvid3 == ""
        assert reloaded_same.buvid4 == ""
        assert reloaded_same.b_nut == ""
        assert reloaded_same.buvid_fetched_at == 0.0
        assert "UUID_A_STALE" not in reloaded_same.cookie_header()

        # Next ensure_buvid() fetches fresh independent fingerprint for B
        b3_new, b4_new = await reloaded_same.ensure_buvid()
        assert b3_new.startswith("B3_GEN_") and b3_new != "B3_ACCT_A"
        assert b4_new.startswith("B4_GEN_") and b4_new != "B4_ACCT_A"
        assert reloaded_same.b_nut.startswith("174500020")

        # Case 3: Logout B -> reload -> login DIFFERENT account C (without explicit buvid)
        await reloaded_same.logout()
        reloaded_after_b = BilibiliAuthManager(tmp_path, http_client=client)
        assert reloaded_after_b.buvid3 == b3_new  # preserved while logged out
        r_c = await reloaded_after_b.import_cookies(
            "SESSDATA=SESS_C; bili_jct=JCT_C; DedeUserID=3003; _uuid=UUID_C"
        )
        assert r_c["ok"] is True
        assert reloaded_after_b.self_mid == 3003
        assert reloaded_after_b.buvid3 == ""
        assert reloaded_after_b.buvid4 == ""
        assert reloaded_after_b.b_nut == ""
        assert reloaded_after_b.buvid_fetched_at == 0.0
        assert "UUID_C" in reloaded_after_b.cookie_header()

        # Case 4: Switch C -> A WITH explicit A fingerprints -> adopts A's imported fingerprints
        r_a_explicit = await reloaded_after_b.import_cookies(
            "SESSDATA=SESS_A; bili_jct=JCT_A; DedeUserID=1001; "
            "buvid3=B3_IMP_A; buvid4=B4_IMP_A; b_nut=BNUT_IMP_A; buvid_fp=FP_IMP_A"
        )
        assert r_a_explicit["ok"] is True
        assert reloaded_after_b.buvid3 == "B3_IMP_A"
        assert reloaded_after_b.buvid4 == "B4_IMP_A"
        assert reloaded_after_b.b_nut == "BNUT_IMP_A"
        assert reloaded_after_b.buvid_fetched_at > 0.0
        assert "FP_IMP_A" in reloaded_after_b.cookie_header()
        assert "UUID_C" not in reloaded_after_b.cookie_header()


@pytest.mark.asyncio
async def test_qr_login_account_switch_clears_old_fingerprint_and_preserves_room_grants_semantics(
    tmp_path: Path,
) -> None:
    spi_calls = [0]
    active_qr_account = ["A"]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            spi_calls[0] += 1
            n = spi_calls[0]
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": f"QR_B3_{n}", "b_4": f"QR_B4_{n}"}},
                headers=[("Set-Cookie", f"b_nut=174500030{n}; Path=/; Domain=.bilibili.com")],
            )
        if "/qrcode/poll" in url:
            acct = active_qr_account[0]
            uid = "50001" if acct == "A" else "60002"
            return httpx.Response(
                200,
                headers=[
                    ("set-cookie", f"SESSDATA=QR_SESS_{acct}; Path=/; HttpOnly"),
                    ("set-cookie", f"bili_jct=QR_JCT_{acct}; Path=/"),
                    ("set-cookie", f"DedeUserID={uid}; Path=/"),
                ],
                json={"code": 0, "data": {"code": 0, "url": "", "refresh_token": f"RT_{acct}"}},
            )
        if "/x/web-interface/nav" in url:
            ck = request.headers.get("cookie", "")
            uid = 50001 if "QR_SESS_A" in ck else 60002
            return httpx.Response(
                200,
                json={"code": 0, "data": {"isLogin": True, "mid": uid, "uname": f"U{uid}"}},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = BilibiliAuthManager(tmp_path, http_client=client)
        await auth.ensure_buvid()
        assert auth.buvid3 == "QR_B3_1" and auth.b_nut == "1745000301"

        # First QR login as A: no previous account -> keeps QR_B3_1
        res_a = await auth.poll_qr_login("qk_a")
        assert res_a["status"] == "logged_in"
        assert auth.self_mid == 50001
        assert auth.buvid3 == "QR_B3_1"
        assert spi_calls[0] == 1

        # Create persisted room_media_grants.json & extra_cookies to confirm cleanup
        grants_path = tmp_path / "room_media_grants.json"
        grants_path.write_text('{"grants": []}', encoding="utf-8")
        auth._extra_cookies = {"_uuid": "STALE_A_UUID"}
        gen_before = auth.login_generation

        # Logout A then QR re-login SAME account A -> preserves QR_B3_1 (no extra /spi)
        await auth.logout()
        assert not grants_path.exists()
        assert auth.login_generation is not gen_before
        gen_after_logout = auth.login_generation

        res_a_again = await auth.poll_qr_login("qk_a2")
        assert res_a_again["status"] == "logged_in"
        assert auth.login_generation is not gen_after_logout
        assert auth.buvid3 == "QR_B3_1"
        assert spi_calls[0] == 1

        # Logout A then QR login DIFFERENT account B -> resets old buvid & fetches fresh QR_B3_2!
        grants_path.write_text('{"grants": []}', encoding="utf-8")
        await auth.logout()
        active_qr_account[0] = "B"
        res_b = await auth.poll_qr_login("qk_b")
        assert res_b["status"] == "logged_in"
        assert auth.self_mid == 60002
        assert not grants_path.exists()
        assert spi_calls[0] == 2
        assert auth.buvid3 == "QR_B3_2"
        assert auth.buvid4 == "QR_B4_2"
        assert auth.b_nut == "1745000302"
        assert "STALE_A_UUID" not in auth.cookie_header()


# ---------------------------------------------------------------------------
# 3. `ensure_buvid()` fail-open real homepage `b_nut` probe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ensure_buvid_probes_homepage_for_real_bnut_and_fails_open(
    tmp_path: Path,
) -> None:
    # Subcase A: /spi omits b_nut -> probes https://www.bilibili.com/ anonymously and persists Set-Cookie b_nut
    home_requests: list[httpx.Request] = []

    def handler_home_ok(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3_HOME", "b_4": "B4_HOME"}})
        if url.rstrip("/") == "https://www.bilibili.com":
            home_requests.append(request)
            return httpx.Response(
                200,
                text="<html>ok</html>",
                headers=[("Set-Cookie", "b_nut=1745998877; Path=/; Domain=.bilibili.com")],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_home_ok)) as client:
        auth = BilibiliAuthManager(tmp_path / "ok", http_client=client)
        auth._sessdata = "SECRET_NEVER_SEND_HOME"
        auth._bili_jct = "CSRF_NEVER_SEND_HOME"
        auth._extra_cookies = {"_uuid": "UUID_NEVER_SEND_HOME"}

        b3, b4 = await auth.ensure_buvid(force_refresh=True)
        assert (b3, b4) == ("B3_HOME", "B4_HOME")
        assert auth.b_nut == "1745998877"
        assert len(home_requests) == 1
        home_ck = home_requests[0].headers.get("cookie", "")
        assert "B3_HOME" in home_ck
        assert "SECRET_NEVER_SEND_HOME" not in home_ck
        assert "CSRF_NEVER_SEND_HOME" not in home_ck
        assert "UUID_NEVER_SEND_HOME" not in home_ck

        reloaded = BilibiliAuthManager(tmp_path / "ok", http_client=client)
        assert reloaded.b_nut == "1745998877"

    # Subcase B: /spi already returns b_nut -> zero homepage calls
    home_calls_b = [0]

    def handler_spi_has_bnut(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": "B3_SPI", "b_4": "B4_SPI"}},
                headers=[("Set-Cookie", "b_nut=1745112233; Path=/; Domain=.bilibili.com")],
            )
        home_calls_b[0] += 1
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_spi_has_bnut)) as client:
        auth_b = BilibiliAuthManager(tmp_path / "spi_has", http_client=client)
        await auth_b.ensure_buvid(force_refresh=True)
        assert auth_b.b_nut == "1745112233"
        assert home_calls_b[0] == 0

    # Subcase C: homepage raises network timeout -> strict fail-open, never fabricates b_nut
    def handler_home_err(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3_ERR", "b_4": "B4_ERR"}})
        raise httpx.ReadTimeout("homepage slow", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_home_err)) as client:
        auth_c = BilibiliAuthManager(tmp_path / "err", http_client=client)
        b3_c, b4_c = await auth_c.ensure_buvid(force_refresh=True)
        assert (b3_c, b4_c) == ("B3_ERR", "B4_ERR")
        assert auth_c.b_nut == ""

    # Subcase D: CancelledError during homepage probe MUST propagate
    def handler_home_cancel(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/finger/spi" in url:
            return httpx.Response(200, json={"code": 0, "data": {"b_3": "B3_C", "b_4": "B4_C"}})
        raise asyncio.CancelledError()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_home_cancel)) as client:
        auth_d = BilibiliAuthManager(tmp_path / "cancel", http_client=client)
        with pytest.raises(asyncio.CancelledError):
            await auth_d.ensure_buvid(force_refresh=True)


# ---------------------------------------------------------------------------
# 4. Physically bounded watch heartbeat split & risk/fail-open guards
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watch_heartbeat_start_finish_physical_bounds_and_no_0ms_double_post(
    tmp_path: Path,
) -> None:
    posted: list[dict[str, str]] = []
    referers: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/x/click-interface/web/heartbeat" in str(request.url):
            posted.append(_parse_form(request))
            referers.append(request.headers.get("referer", ""))
            return httpx.Response(200, json={"code": 0, "data": None})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        hub = BilibiliRiskHub()
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client, risk_hub=hub)

        # 1. report_watch_start -> single POST played_time=0, play_type=1
        assert await bili.report_watch_start(12345, 67890, bvid="BV1Rcmd0002B") is True
        assert len(posted) == 1
        assert posted[0]["aid"] == "12345"
        assert posted[0]["cid"] == "67890"
        assert posted[0]["bvid"] == "BV1Rcmd0002B"
        assert posted[0]["played_time"] == "0"
        assert posted[0]["play_type"] == "1"
        assert referers[0] == "https://www.bilibili.com/video/BV1Rcmd0002B"
        top_eps = hub.top_recent_requests()
        assert any("/x/click-interface/web/heartbeat" in str(item) for item in top_eps)

        # 2. report_watch_finish with elapsed_s <= 0 / NaN / inf -> returns False, 0 POSTs!
        for bad_elapsed in (0.0, -5.0, float("nan"), float("inf")):
            assert (
                await bili.report_watch_finish(
                    12345, 67890, duration_s=100, elapsed_s=bad_elapsed
                )
                is False
            )
        assert len(posted) == 1

        # 3. report_watch_finish caps played_time <= max(1, int(elapsed_s))
        assert (
            await bili.report_watch_finish(
                12345, 67890, duration_s=100, elapsed_s=12.8, bvid="BV1Rcmd0002B"
            )
            is True
        )
        assert len(posted) == 2
        assert posted[1]["played_time"] == "12"
        assert posted[1]["play_type"] == "0"

        # Sub-second positive elapsed_s=0.4 -> played_time=1
        assert (
            await bili.report_watch_finish(12345, 67890, duration_s=100, elapsed_s=0.4)
            is True
        )
        assert posted[2]["played_time"] == "1"

        # Generous elapsed_s=120.0 > duration_s=100 -> capped at int(100 * 0.85) = 85
        assert (
            await bili.report_watch_finish(12345, 67890, duration_s=100, elapsed_s=120.0)
            is True
        )
        assert posted[3]["played_time"] == "85"

        # Unknown duration_s=0 -> played_time = max(1, int(elapsed_s))
        assert (
            await bili.report_watch_finish(12345, 67890, duration_s=0, elapsed_s=27.9)
            is True
        )
        assert posted[4]["played_time"] == "27"

        # 4. Backward-compatible report_watch_heartbeat():
        #    - without elapsed_s -> ONLY 1 start POST (NO 0ms 0 -> 85 synthetic jump!)
        before = len(posted)
        assert (
            await bili.report_watch_heartbeat(12345, 67890, 100.0, bvid="BV1Rcmd0002B")
            is True
        )
        assert len(posted) == before + 1
        assert posted[-1]["played_time"] == "0"
        assert posted[-1]["play_type"] == "1"

        #    - with elapsed_s + legacy `duration=` kwarg -> delegates to report_watch_finish physical bound
        before = len(posted)
        assert (
            await bili.report_watch_heartbeat(
                12345, 67890, duration=100.0, elapsed_s=19.4, bvid="BV1Rcmd0002B"
            )
            is True
        )
        assert len(posted) == before + 1
        assert posted[-1]["played_time"] == "19"
        assert posted[-1]["play_type"] == "0"


@pytest.mark.asyncio
async def test_watch_heartbeat_respects_emergency_read_only_risk_gate_and_cancellation(
    tmp_path: Path,
) -> None:
    network_hits = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        network_hits[0] += 1
        return httpx.Response(200, json={"code": 0, "data": None})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        auth = _make_ready_auth(tmp_path, client)
        hub = BilibiliRiskHub()
        await hub.set_emergency_read_only(True, reason="test_guard")
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client, risk_hub=hub)

        assert await bili.report_watch_start(12345, 67890) is False
        assert await bili.report_watch_finish(12345, 67890, duration_s=60, elapsed_s=20.0) is False
        assert await bili.report_watch_heartbeat(12345, 67890, 60.0) is False
        assert network_hits[0] == 0
        assert hub.top_recent_requests() == []

        # Disable emergency_read_only, enable history cooldown -> still blocked
        await hub.set_emergency_read_only(False, reason="recovered")
        bili.risk_gate.record_risk_hit("history")
        assert await bili.report_watch_start(12345, 67890) is False
        assert await bili.report_watch_finish(12345, 67890, duration_s=60, elapsed_s=20.0) is False
        assert network_hits[0] == 0

    # CancelledError MUST propagate out of report_watch_start / report_watch_finish
    def cancel_handler(request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError()

    async with httpx.AsyncClient(transport=httpx.MockTransport(cancel_handler)) as client:
        auth = _make_ready_auth(tmp_path / "cancel_hb", client)
        bili = BilibiliHttpClient(auth, WatchConfig(), http_client=client)
        with pytest.raises(asyncio.CancelledError):
            await bili.report_watch_start(12345, 67890)
        with pytest.raises(asyncio.CancelledError):
            await bili.report_watch_finish(12345, 67890, duration_s=60, elapsed_s=10.0)


# ---------------------------------------------------------------------------
# 5. httpx client.cookies jar isolation (P1 #1, P1 #2, P2 #3 regression)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_httpx_cookie_jar_never_leaks_on_spi_anon_or_failed_import_switch(
    tmp_path: Path,
) -> None:
    """Even when `client.cookies` holds prior account Set-Cookie secrets:
    1) `import_cookies` pre_switched `/finger/spi` probe sends ZERO wire Cookie;
    2) failed `/nav` with `Set-Cookie` rolls back `client.cookies` unchanged;
    3) `ensure_buvid()` `/finger/spi` after login sends ZERO wire Cookie;
    4) `_probe_homepage_b_nut`, `start_qr_login`, and `poll_qr_login` with empty `buvid`
       NEVER leak `client.cookies` onto the wire.
    """
    spi_wire_cookies: list[str | None] = []
    home_wire_cookies: list[str | None] = []
    qr_gen_wire_cookies: list[str | None] = []
    qr_poll_wire_cookies: list[str | None] = []
    spi_fail = [False]
    spi_seq = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        wire_cookie = request.headers.get("cookie")
        if "/seed-jar" in url:
            return httpx.Response(
                200,
                headers=[
                    ("set-cookie", "SESSDATA=JAR_SESS_A; Path=/; Domain=.bilibili.com"),
                    ("set-cookie", "bili_jct=JAR_JCT_A; Path=/; Domain=.bilibili.com"),
                    ("set-cookie", "DedeUserID=1001; Path=/; Domain=.bilibili.com"),
                    ("set-cookie", "b_nut=JAR_BNUT_A; Path=/; Domain=.bilibili.com"),
                ],
                json={"ok": True},
            )
        if "/finger/spi" in url:
            spi_wire_cookies.append(wire_cookie)
            if spi_fail[0]:
                return httpx.Response(503)
            spi_seq[0] += 1
            n = spi_seq[0]
            return httpx.Response(
                200,
                json={"code": 0, "data": {"b_3": f"ISO_B3_{n}", "b_4": f"ISO_B4_{n}"}},
                headers=[("set-cookie", f"b_nut=ISO_BNUT_{n}; Path=/; Domain=.bilibili.com")],
            )
        if url.rstrip("/") == "https://www.bilibili.com":
            home_wire_cookies.append(wire_cookie)
            return httpx.Response(
                200,
                text="<html>ok</html>",
                headers=[("set-cookie", "b_nut=HOME_BNUT_99; Path=/; Domain=.bilibili.com")],
            )
        if "/qrcode/generate" in url:
            qr_gen_wire_cookies.append(wire_cookie)
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "url": "https://passport.bilibili.com/h5-app/passport/login/scan?qrcode_key=qk_iso",
                        "qrcode_key": "qk_iso",
                    },
                },
            )
        if "/qrcode/poll" in url:
            qr_poll_wire_cookies.append(wire_cookie)
            return httpx.Response(
                200,
                headers=[
                    ("set-cookie", "SESSDATA=QR_POLL_SESS_A; Path=/; Domain=.bilibili.com"),
                    ("set-cookie", "bili_jct=QR_POLL_JCT_A; Path=/; Domain=.bilibili.com"),
                    ("set-cookie", "DedeUserID=1001; Path=/; Domain=.bilibili.com"),
                ],
                json={"code": 0, "data": {"code": 0, "url": "", "refresh_token": "RT_ISO"}},
            )
        if "/x/web-interface/nav" in url:
            ck = wire_cookie or ""
            if "SESSDATA=BAD_B" in ck:
                return httpx.Response(
                    200,
                    headers=[
                        ("set-cookie", "SESSDATA=POLLUTED_B; Path=/; Domain=.bilibili.com"),
                        ("set-cookie", "b_nut=POLLUTED_BNUT; Path=/; Domain=.bilibili.com"),
                    ],
                    json={"code": -101, "data": {"isLogin": False}},
                )
            if "SESSDATA=SESS_B" in ck:
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"isLogin": True, "mid": 2002, "uname": "B"}},
                )
            return httpx.Response(
                200,
                json={"code": 0, "data": {"isLogin": True, "mid": 1001, "uname": "A"}},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # Seed Account A cookies directly into httpx client.cookies jar
        await client.get("https://api.bilibili.com/seed-jar")
        assert client.cookies.get("SESSDATA") == "JAR_SESS_A"
        assert client.cookies.get("b_nut") == "JAR_BNUT_A"

        auth = _make_ready_auth(tmp_path, client, mid=1001, sess="JAR_SESS_A", jct="JAR_JCT_A")

        # 1. Failed pre_switched import_cookies (A -> B):
        #    - isolated /finger/spi probe sends ZERO wire Cookie
        #    - failed /nav Set-Cookie does NOT mutate client.cookies jar!
        bad_res = await auth.import_cookies("SESSDATA=BAD_B; bili_jct=BAD_JCT; DedeUserID=2002")
        assert bad_res["ok"] is False
        assert bad_res["reason"] == "invalid_or_expired"
        assert spi_wire_cookies[-1] is None
        assert client.cookies.get("SESSDATA") == "JAR_SESS_A"
        assert client.cookies.get("b_nut") == "JAR_BNUT_A"
        assert auth.self_mid == 1001

        # 2. ensure_buvid(force_refresh=True) with SESSDATA in jar sends ZERO wire Cookie on /spi
        await auth.ensure_buvid(force_refresh=True)
        assert spi_wire_cookies[-1] is None
        assert client.cookies.get("SESSDATA") == "JAR_SESS_A"

        # 3. Empty buvid + SESSDATA in jar -> _probe_homepage_b_nut, start_qr_login, poll_qr_login
        #    MUST send ZERO wire Cookie (never bleed jar SESSDATA/DedeUserID!)
        auth.buvid3 = ""
        auth.buvid4 = ""
        auth.b_nut = ""
        auth.buvid_fetched_at = 0.0
        await auth._probe_homepage_b_nut(client)
        assert home_wire_cookies[-1] is None
        assert auth.b_nut == "HOME_BNUT_99"

        auth.buvid3 = ""
        auth.buvid4 = ""
        auth.b_nut = ""
        auth.buvid_fetched_at = 0.0
        spi_fail[0] = True
        qr = await auth.start_qr_login()
        assert qr["qrcode_key"] == "qk_iso"
        assert qr_gen_wire_cookies[-1] is None

        spi_fail[0] = False
        poll_res = await auth.poll_qr_login("qk_iso")
        assert poll_res["status"] == "logged_in"
        assert qr_poll_wire_cookies[-1] is None
        # refresh_account_profile -> ensure_buvid() also sent ZERO wire Cookie on /spi!
        assert all(ck is None for ck in spi_wire_cookies)

        # 4. Successful pre_switched import_cookies (A -> B) sends ZERO wire Cookie on /spi
        #    AND clears client.cookies jar so Account A's jar entries are gone
        ok_b = await auth.import_cookies("SESSDATA=SESS_B; bili_jct=JCT_B; DedeUserID=2002")
        assert ok_b["ok"] is True
        assert auth.self_mid == 2002
        assert all(ck is None for ck in spi_wire_cookies)
        assert dict(client.cookies) == {}

