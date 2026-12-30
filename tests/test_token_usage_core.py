"""Comprehensive tests for v1.5.1 Token Usage Metering, SQLite Store, Web API & Instrumentation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import sys
import types

import pytest

from video_watch.decision_client import (
    AstrBotDecisionClient,
    BooleanQuestionSpec,
    DecisionRuntimeTypes,
)
from video_watch.media.embedding import embed_text_fail_open
from video_watch.media.understand import (
    VideoUnderstandingEngine,
    refine_digest_taste_with_llm,
)
from video_watch.models import VideoDigest, WatchConfig
from video_watch.store import WatchStore
from video_watch.usage_tracker import (
    DECISION_SCENE_MAP,
    SCENE_CATALOG,
    TokenUsageRecorder,
    extract_token_usage,
    format_model_key,
    get_active_usage_recorder,
    get_scene_call_kind,
    get_scene_label,
    record_llm_call,
    sanitize_usage_meta,
    set_active_usage_recorder,
    split_model_identity,
)
from video_watch.web.api import API_PREFIX, VideoWatchWebAPI, _wrap_handler


# ---------------------------------------------------------------------------
# 1. Scene Catalog, Model Formatting & Meta Sanitization
# ---------------------------------------------------------------------------


def test_scene_catalog_complete_and_chinese_labels() -> None:
    expected_scenes = {
        "video_understand_native",
        "video_understand_long",
        "video_understand_keyframes",
        "video_understand_fallback",
        "note_understand",
        "video_rewatch",
        "taste_refine",
        "role_gate_llm",
        "proactive_rerank",
        "proactive_share",
        "comment_at_owner",
        "bili_comment_reply",
        "douyin_comment_reply",
        "interest_profile_draft",
        "topic_digest",
        "decision_role_gate",
        "decision_triage",
        "decision_taste",
        "decision_comment_gate",
        "decision_memory_recall",
        "decision_digest_refresh",
        "stt_transcribe",
        "embedding_search",
    }
    assert set(SCENE_CATALOG.keys()) == expected_scenes
    assert len(SCENE_CATALOG) == 23
    for key, info in SCENE_CATALOG.items():
        assert info["label"] and info["label"] != key
        assert info["call_kind"] in ("llm", "decision", "stt", "embedding")
        assert get_scene_label(key) == info["label"]
        assert get_scene_call_kind(key) == info["call_kind"]

    assert get_scene_label("custom_future_scene") == "custom_future_scene"
    assert get_scene_label("") == "其他调用"


def test_format_model_key_dedups_leading_prefix() -> None:
    assert format_model_key("cpa", "gemini-2.5-flash") == "cpa/gemini-2.5-flash"
    assert format_model_key("openai", "openai/gpt-4o-mini") == "openai/gpt-4o-mini"
    assert format_model_key("OpenAI", "openai/gpt-4o") == "OpenAI/gpt-4o"
    assert format_model_key("gemini", "gemini") == "gemini"
    assert format_model_key("", "anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"
    assert split_model_identity("", "anthropic/claude-sonnet-4") == (
        "anthropic/claude-sonnet-4",
        "anthropic",
        "claude-sonnet-4",
    )
    assert format_model_key("cpa", "") == "cpa"
    assert format_model_key("", "") == "默认模型"


def test_sanitize_usage_meta_strips_secrets_and_prompts() -> None:
    raw = {
        "tier": "1",
        "chunks": 2,
        "has_images": True,
        "chars": 128,
        "cookie": "SESSDATA=secret123",
        "SESSDATA": "bad",
        "bili_jct": "csrf_token",
        "api_key": "sk-123456",
        "authorization": "Bearer abc",
        "prompt_text": "very private user prompt",
        "system_prompt": "secret persona",
        "reply_text": "hello world",
        "custom_content": "should be stripped",
        "nan_val": float("nan"),
    }
    clean = sanitize_usage_meta(raw)
    assert clean == {"tier": "1", "chunks": 2, "has_images": True, "chars": 128}


# ---------------------------------------------------------------------------
# 2. 7-Path Multi-Provider Token Extraction
# ---------------------------------------------------------------------------


def test_extract_token_usage_astrbot_sdk_sentinels_and_cache_rules() -> None:
    # All-zero AstrBot SDK sentinel must be skipped -> unconfirmed
    zero_sdk = SimpleNamespace(
        usage=SimpleNamespace(input_other=0, input_cached=0, output=0)
    )
    res_zero = extract_token_usage(zero_sdk)
    assert res_zero.usage_source == "unconfirmed"
    assert res_zero.total_tokens == 0
    assert res_zero.cache_reported is False

    # SDK input_cached == 0 MUST NOT be treated as provider-reported cache=0
    sdk_no_cache = SimpleNamespace(
        usage=SimpleNamespace(input_other=600, input_cached=0, output=150)
    )
    res_nc = extract_token_usage(sdk_no_cache)
    assert res_nc.usage_source == "reported"
    assert res_nc.input_tokens == 600
    assert res_nc.cached_input_tokens == 0
    assert res_nc.output_tokens == 150
    assert res_nc.total_tokens == 750
    assert res_nc.cache_reported is False

    # SDK input_cached > 0 IS reported cache
    sdk_cached = SimpleNamespace(
        usage=SimpleNamespace(input_other=300, input_cached=200, output=100)
    )
    res_c = extract_token_usage(sdk_cached)
    assert res_c.usage_source == "reported"
    assert res_c.input_tokens == 500
    assert res_c.cached_input_tokens == 200
    assert res_c.output_tokens == 100
    assert res_c.total_tokens == 600
    assert res_c.cache_reported is True


def test_extract_token_usage_priority_raw_over_sdk() -> None:
    # raw_completion.usage has explicit cached_tokens=0 (provider DID report cache),
    # while SDK usage lacks cache detail; raw_completion.usage must win!
    resp = SimpleNamespace(
        raw_completion=SimpleNamespace(
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 250,
                "total_tokens": 1250,
                "prompt_tokens_details": {"cached_tokens": 400},
                "cache_creation_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 80},
            }
        ),
        usage=SimpleNamespace(input_other=1000, input_cached=0, output=250),
    )
    res = extract_token_usage(resp)
    assert res.usage_source == "reported"
    assert res.input_tokens == 1000
    assert res.cached_input_tokens == 400
    assert res.cache_write_tokens == 50
    assert res.output_tokens == 250
    assert res.reasoning_tokens == 80
    assert res.total_tokens == 1250
    assert res.cache_reported is True


def test_extract_token_usage_anthropic_merges_cache_into_total_input() -> None:
    resp = {
        "raw_response": {
            "usage": {
                "input_tokens": 200,
                "cache_read_input_tokens": 700,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 80,
                    "ephemeral_1h_input_tokens": 20,
                },
                "output_tokens": 150,
            }
        }
    }
    res = extract_token_usage(resp)
    assert res.usage_source == "reported"
    assert res.input_tokens == 1000  # 200 + 700 + 100
    assert res.cached_input_tokens == 700
    assert res.cache_write_tokens == 100
    assert res.output_tokens == 150
    assert res.total_tokens == 1150
    assert res.cache_reported is True


def test_extract_token_usage_gemini_folds_thoughts_into_output_and_keeps_reasoning() -> None:
    gemini_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=1200,
            cached_content_token_count=300,
            candidates_token_count=200,
            thoughts_token_count=450,
            total_token_count=1850,
        )
    )
    res = extract_token_usage(gemini_resp)
    assert res.usage_source == "reported"
    assert res.input_tokens == 1200
    assert res.cached_input_tokens == 300
    assert res.output_tokens == 650  # 200 + 450
    assert res.reasoning_tokens == 450
    assert res.total_tokens == 1850
    assert res.cache_reported is True


def test_extract_token_usage_dirty_cache_breaker_and_non_token_channels() -> None:
    # Dirty cache: cached > input -> cache discarded, cache_reported=False
    dirty = {
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 900},
        }
    }
    res_dirty = extract_token_usage(dirty)
    assert res_dirty.usage_source == "reported"
    assert res_dirty.input_tokens == 500
    assert res_dirty.output_tokens == 100
    assert res_dirty.cached_input_tokens == 0
    assert res_dirty.cache_reported is False

    # Dirty cache sum: cached + cache_write > input -> discarded
    dirty_sum = {
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "prompt_cache_hit_tokens": 300,
            "cache_creation_tokens": 250,
        }
    }
    res_ds = extract_token_usage(dirty_sum)
    assert res_ds.cache_reported is False
    assert res_ds.cached_input_tokens == 0
    assert res_ds.cache_write_tokens == 0

    # Non-token channels
    for kind in ("decision", "stt", "embedding"):
        r = extract_token_usage({"usage": {"prompt_tokens": 999, "completion_tokens": 1}}, call_kind=kind)
        assert r.usage_source == "non_token"
        assert r.total_tokens == 0

    # Missing response -> unconfirmed
    assert extract_token_usage(None).usage_source == "unconfirmed"
    assert extract_token_usage(SimpleNamespace(completion_text="hi")).usage_source == "unconfirmed"


# ---------------------------------------------------------------------------
# 3. Fail-Open Recording & CancelledError Propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_record_llm_call_fail_open_and_cancelled_propagation() -> None:
    class FailingStore:
        async def record_token_usage(self, **kwargs: Any) -> int:
            raise RuntimeError("disk full")

    # Fail-open on regular exception
    await record_llm_call(
        FailingStore(),
        scene="taste_refine",
        provider_id="p1",
        model_name="m1",
        latency_ms=12,
    )

    class CancellingStore:
        async def record_token_usage(self, **kwargs: Any) -> int:
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await record_llm_call(
            CancellingStore(),
            scene="taste_refine",
            provider_id="p1",
            model_name="m1",
        )

    # Safe no-op when no active recorder
    prev = get_active_usage_recorder()
    set_active_usage_recorder(None)
    try:
        await record_llm_call(scene="taste_refine", provider_id="p1", model_name="m1")
    finally:
        set_active_usage_recorder(prev)


# ---------------------------------------------------------------------------
# 4. SQLite Persistence, Rollup Archival & Analytics Query
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_store_token_usage_query_cache_denominator_and_filters(tmp_path: Path) -> None:
    # Fixed clock: 2026-12-23 14:30:00+08:00
    tz_cst = timezone.utc
    now_ts = datetime(2026, 12, 23, 6, 30, 0, tzinfo=tz_cst).timestamp()  # 14:30 CST
    prev_day_ts = datetime(2026, 12, 22, 2, 0, 0, tzinfo=tz_cst).timestamp()  # 10:00 CST yesterday
    # UTC-crossing midnight check: 2026-12-22 17:15 UTC == 2026-12-23 01:15 CST (TODAY in CST!)
    midnight_cst_ts = datetime(2026, 12, 22, 17, 15, 0, tzinfo=tz_cst).timestamp()

    store = WatchStore(tmp_path / "watch.sqlite3", clock=lambda: now_ts)
    await store.initialize()
    try:
        # Backward compatibility check: legacy daily_usage still works untouched
        await store.increment_usage(watches=1, tokens_est=500)
        du = await store.get_daily_usage()
        assert du["watches"] == 1 and du["tokens_est"] == 500

        # Today call 1: cache reported (500 / 1000 = 50% hit)
        await store.record_token_usage(
            scene="video_understand_native",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            status="ok",
            usage_source="reported",
            input_tokens=1000,
            cached_input_tokens=500,
            output_tokens=300,
            reasoning_tokens=100,
            total_tokens=1300,
            cache_reported=True,
            latency_ms=1200,
            platform="bilibili",
            media_key="bilibili:BV1TEST0001",
            created_at=now_ts,
        )
        # Today call 2: NO cache report (input=4000 MUST NOT dilute cache_hit_rate!)
        await store.record_token_usage(
            scene="taste_refine",
            provider_name="openai",
            model_name="gpt-4o-mini",
            status="ok",
            usage_source="reported",
            input_tokens=4000,
            cached_input_tokens=0,
            output_tokens=200,
            total_tokens=4200,
            cache_reported=False,
            latency_ms=600,
            platform="bilibili",
            media_key="bilibili:BV1TEST0001",
            created_at=midnight_cst_ts,
        )
        # Today call 3: low cache hit (50 / 1000 = 5% < 20%)
        await store.record_token_usage(
            scene="note_understand",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            status="ok",
            usage_source="reported",
            input_tokens=1000,
            cached_input_tokens=50,
            output_tokens=150,
            total_tokens=1150,
            cache_reported=True,
            latency_ms=900,
            platform="douyin",
            media_key="douyin:7123456789012345678",
            created_at=now_ts - 60,
        )
        # Today call 4: unconfirmed LLM error
        await store.record_token_usage(
            scene="proactive_share",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            status="error",
            error_type="TimeoutError",
            usage_source="unconfirmed",
            latency_ms=3000,
            created_at=now_ts - 30,
        )
        # Today call 5: non-token decision call
        await store.record_token_usage(
            scene="decision_triage",
            call_kind="decision",
            provider_name="sys1",
            model_name="jev-fast",
            status="ok",
            usage_source="non_token",
            latency_ms=120,
            meta={"chunks": 2, "questions": 20, "fast": True},
            created_at=now_ts - 10,
        )
        # Yesterday call for comparison delta
        await store.record_token_usage(
            scene="video_understand_native",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            status="ok",
            usage_source="reported",
            input_tokens=2000,
            cached_input_tokens=0,
            output_tokens=500,
            total_tokens=2500,
            cache_reported=False,
            latency_ms=1000,
            created_at=prev_day_ts,
        )

        # Query today
        res_today = await store.query_token_usage(
            period="today",
            budget={"soft_cap": 100_000, "hard_cap": -1},
        )
        assert res_today["ok"] is True
        assert res_today["selected_date"] == "2026-12-23"
        assert res_today["budget"] == {
            "today_tokens": 6650,
            "soft_cap": 100_000,
            "hard_cap": -1,
        }
        s = res_today["summary"]
        assert s["total_tokens"] == 6650  # 1300 + 4200 + 1150
        assert s["input_tokens"] == 6000
        assert s["cached_input_tokens"] == 550
        assert s["uncached_input_tokens"] == 5450
        assert s["output_tokens"] == 650
        assert s["reasoning_tokens"] == 100
        assert s["total_calls"] == 5
        assert s["reported_calls"] == 3
        assert s["unconfirmed_calls"] == 1
        assert s["non_token_calls"] == 1
        assert s["error_calls"] == 1
        # Independent denominator: ONLY call 1 (1000) + call 3 (1000) = 2000! NOT 6000!
        assert s["cache_input_tokens"] == 2000
        assert s["cache_reported_calls"] == 2
        assert s["cache_hit_rate"] == 27.5  # 550 / 2000 * 100
        assert s["confirmed_rate"] == 75.0  # 3 / (3 + 1) * 100
        # Comparison vs yesterday (2500 -> 6650: +4150, +166.0%)
        assert res_today["comparison"]["label"] == "较昨日"
        assert res_today["comparison"]["prev_total_tokens"] == 2500
        assert res_today["comparison"]["delta_tokens"] == 4150
        assert res_today["comparison"]["delta_pct"] == 166.0
        assert len(res_today["hourly"]) == 24
        assert any(h["hour_key"] == "2026-12-23 01" and h["total_tokens"] == 4200 for h in res_today["hourly"])

        # Query yesterday: cache_reported=False -> cache_hit_rate MUST be None (never 0.0!)
        res_yest = await store.query_token_usage(period="date", date="2026-12-22")
        assert res_yest["summary"]["total_tokens"] == 2500
        assert res_yest["summary"]["cache_input_tokens"] == 0
        assert res_yest["summary"]["cache_hit_rate"] is None

        # Status filters: low_cache, unconfirmed, error
        res_lc = await store.query_token_usage(period="today", status="low_cache")
        assert len(res_lc["recent"]) == 1
        assert res_lc["recent"][0]["scene"] == "note_understand"
        assert res_lc["recent"][0]["cache_hit_rate"] == 5.0

        res_unc = await store.query_token_usage(period="today", status="unconfirmed")
        assert len(res_unc["recent"]) == 1
        assert res_unc["recent"][0]["error_type"] == "TimeoutError"

        # Chinese scene label search in `q`
        res_q_cn = await store.query_token_usage(period="7d", q="视频直看")
        assert len(res_q_cn["recent"]) == 2
        assert all(r["scene"] == "video_understand_native" for r in res_q_cn["recent"])

        # Hour drill-down
        res_hr = await store.query_token_usage(period="today", hour="01")
        assert res_hr["selected_hour"] == "2026-12-23 01"
        assert res_hr["summary"]["total_tokens"] == 4200
        assert len(res_hr["recent"]) == 1

        # Companion summary dict compatibility
        comp = await store.get_token_usage_summary_dict()
        assert comp["available"] is True
        assert comp["display_name"] == "我会陪你刷视频"
        assert comp["totals"]["tokens"] == 9150
        assert comp["totals"]["calls"] == 6
        assert len(comp["by_provider"]) >= 2
        assert len(comp["by_task"]) >= 4
        assert len(comp["by_day"]) == 2
        assert len(comp["recent"]) == 6
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_store_prune_and_rollup_preserves_full_history_totals(tmp_path: Path) -> None:
    now_ts = datetime(2026, 12, 23, 8, 0, 0, tzinfo=timezone.utc).timestamp()
    old_ts = datetime(2026, 10, 10, 8, 0, 0, tzinfo=timezone.utc).timestamp()  # > 30 days old

    store = WatchStore(tmp_path / "rollup.sqlite3", clock=lambda: now_ts)
    await store.initialize()
    try:
        # 3 old events (> 30d)
        for i in range(3):
            await store.record_token_usage(
                scene="video_understand_native",
                provider_name="cpa",
                model_name="gemini-2.5-flash",
                usage_source="reported",
                input_tokens=1000,
                cached_input_tokens=400,
                output_tokens=200,
                total_tokens=1200,
                cache_reported=True,
                latency_ms=500,
                created_at=old_ts + i * 10,
            )
        # 6 recent events (exceeds max_events=4 in test)
        for i in range(6):
            await store.record_token_usage(
                scene="taste_refine",
                provider_name="openai",
                model_name="gpt-4o-mini",
                usage_source="reported",
                input_tokens=500,
                cached_input_tokens=0,
                output_tokens=100,
                total_tokens=600,
                cache_reported=False,
                latency_ms=300,
                created_at=now_ts - (600 - i * 10),
            )

        before = await store.query_token_usage(period="all")
        prune_res = await store.prune_and_rollup_token_usage(
            retain_days=30,
            max_events=4,
            keep_events=2,
        )
        assert prune_res["deleted_events"] == 7  # 3 old + 4 evicted recent
        assert prune_res["rolled_up_groups"] >= 2

        after = await store.query_token_usage(period="all")
        # Totals, cache hit rate, scene & model breakdowns are 100% preserved!
        assert after["summary"]["total_tokens"] == before["summary"]["total_tokens"] == 7200
        assert after["summary"]["total_calls"] == before["summary"]["total_calls"] == 9
        assert after["summary"]["cache_input_tokens"] == before["summary"]["cache_input_tokens"] == 3000
        assert after["summary"]["cache_hit_rate"] == before["summary"]["cache_hit_rate"] == 40.0
        assert len(after["recent"]) == 2  # Hot table cleanly bounded to keep_events=2
        assert len(after["daily"]) == 2  # Both 2026-10-10 (rollup) and 2026-12-23 (rollup+hot)
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 5. Web API Contract (`GET /token-usage`, 43 routes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_api_token_usage_route_and_contract(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "api.sqlite3")
    await store.initialize()
    try:
        recorder = TokenUsageRecorder(store)
        await recorder.record(
            scene="video_understand_native",
            provider_id="cpa",
            model_name="gemini-2.5-flash",
            response={
                "usage_metadata": {
                    "prompt_token_count": 800,
                    "cached_content_token_count": 200,
                    "candidates_token_count": 150,
                    "thoughts_token_count": 50,
                }
            },
            latency_ms=850,
            platform="bilibili",
            media_key="bilibili:BV1API000001",
        )

        plugin = SimpleNamespace(
            store=store,
            usage_recorder=recorder,
            watch_config=WatchConfig(daily_token_soft_cap=50_000, daily_token_hard_cap=120_000),
            config={},
            context=SimpleNamespace(),
        )
        req_state: dict[str, Any] = {"username": "", "query": {}}

        def _req_getter() -> Any:
            return SimpleNamespace(username=req_state["username"], query=req_state["query"])

        api = VideoWatchWebAPI(plugin, request_getter=_req_getter)
        specs = api.route_specs()
        assert len(specs) == 44
        matched = [s for s in specs if s[0] == f"{API_PREFIX}/token-usage"]
        assert len(matched) == 1
        assert matched[0][2] == ["GET"]

        wrapped = _wrap_handler(api._handle_token_usage)

        # Unauthenticated rejected
        unauth = await wrapped()
        assert unauth["status"] == "error"
        assert unauth["data"]["code"] == "unauthorized"

        # Authenticated request with query params
        req_state["username"] = "admin"
        req_state["query"] = {"period": "7d", "limit": "5"}  # limit clamped to 10
        resp = await wrapped()
        assert resp["status"] == "ok"
        data = resp["data"]
        assert data["ok"] is True
        expected_top = {
            "ok",
            "generated_at",
            "period",
            "selected_date",
            "selected_hour",
            "timezone",
            "budget",
            "summary",
            "comparison",
            "daily",
            "hourly",
            "by_scene",
            "by_model",
            "recent",
            "filters",
        }
        assert expected_top.issubset(set(data.keys()))
        assert data["budget"]["soft_cap"] == 50_000
        assert data["budget"]["hard_cap"] == 120_000
        assert data["budget"]["today_tokens"] == 1000
        assert data["summary"]["total_tokens"] == 1000
        assert data["summary"]["reasoning_tokens"] == 50
        assert data["summary"]["cache_hit_rate"] == 25.0
        assert len(data["recent"]) == 1
        assert data["recent"][0]["scene_label"] == "视频直看理解"
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 6. Main Plugin Lifecycle & `get_token_usage_summary()`
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_main_plugin_usage_recorder_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import main as main_mod

    class DummyContext:
        def __init__(self) -> None:
            self.registered_web_apis: list[Any] = []

        def register_web_api(self, route: str, handler: Any, methods: list[str], desc: str) -> None:
            self.registered_web_apis.append((route, handler, methods, desc))

        def get_all_providers(self) -> list[Any]:
            return []

    plugin = main_mod.VideoWatchPlugin(DummyContext(), config={})
    monkeypatch.setattr(plugin, "_resolve_data_dir", lambda: tmp_path / "plugin_data")

    prev = get_active_usage_recorder()
    try:
        await plugin.initialize()
        assert plugin.usage_recorder is not None
        assert get_active_usage_recorder() is plugin.usage_recorder

        await record_llm_call(
            scene="role_gate_llm",
            provider_id="cpa",
            model_name="gemini-2.5-flash",
            response={"usage": {"prompt_tokens": 200, "completion_tokens": 50}},
            latency_ms=320,
        )
        summary = plugin.get_token_usage_summary()
        assert summary["available"] is True
        assert summary["display_name"] == "我会陪你刷视频"
        assert summary["totals"]["tokens"] == 250
        assert summary["totals"]["calls"] == 1

        await plugin.terminate()
        assert plugin.usage_recorder is None
        assert get_active_usage_recorder() is None
    finally:
        set_active_usage_recorder(prev)


# ---------------------------------------------------------------------------
# 7. Instrumentation Hooks: Groups A (understand), C (decision), D (embedding)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_instrumentation_understand_vlm_taste_and_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WatchStore(tmp_path / "inst.sqlite3")
    await store.initialize()
    recorder = TokenUsageRecorder(store)
    prev = get_active_usage_recorder()
    set_active_usage_recorder(recorder)

    # Provide lightweight stub for `google.genai.types` so Gemini native video test runs offline
    fake_types = types.ModuleType("google.genai.types")
    fake_types.Part = SimpleNamespace(
        from_text=lambda *, text: ("text", text),
        from_bytes=lambda *, data, mime_type: ("bytes", mime_type, len(data)),
    )
    fake_types.UserContent = lambda *, parts: ("user", parts)
    fake_types.GenerateContentConfig = lambda **kw: SimpleNamespace(**kw)
    fake_genai = types.ModuleType("google.genai")
    fake_genai.types = fake_types
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    try:
        # 1) Gemini native video (with thoughts_token_count)
        class FakeGeminiProvider:
            def meta(self) -> Any:
                return SimpleNamespace(id="cpa_gemini", model="gemini-2.5-flash", type="googlegenai_chat_completion")

            class client:
                class models:
                    @staticmethod
                    async def generate_content(**kwargs: Any) -> Any:
                        part = SimpleNamespace(text='{"summary":"测试画面"}', thought=False)
                        cand = SimpleNamespace(
                            content=SimpleNamespace(parts=[part]),
                            finish_reason="STOP",
                        )
                        return SimpleNamespace(
                            candidates=[cand],
                            usage_metadata=SimpleNamespace(
                                prompt_token_count=1500,
                                cached_content_token_count=500,
                                candidates_token_count=100,
                                thoughts_token_count=200,
                                total_token_count=1800,
                            ),
                        )

        # 2) OpenAI-compat video
        class FakeOpenAIVideoProvider:
            modalities = ["text", "image", "video"]

            def meta(self) -> Any:
                return SimpleNamespace(id="oa_video", model="gpt-4o", type="openai_chat_completion")

            class client:
                class chat:
                    class completions:
                        @staticmethod
                        async def create(**kwargs: Any) -> Any:
                            return SimpleNamespace(
                                choices=[SimpleNamespace(message=SimpleNamespace(content='{"summary":"ok"}'))],
                                usage=SimpleNamespace(
                                    prompt_tokens=2900,
                                    completion_tokens=120,
                                    total_tokens=3020,
                                    prompt_tokens_details=SimpleNamespace(cached_tokens=300),
                                ),
                            )

        # 3) AstrBot VLM + STT + Taste context
        class FakeSTTProvider:
            def meta(self) -> Any:
                return SimpleNamespace(id="whisper_stt", model="whisper-1")

            async def get_text(self, audio_path: str) -> str:
                return "这是一段语音转写正文，不应出现在 meta 中"

        class FakeLLMContext:
            def get_provider_by_id(self, pid: str) -> Any:
                if pid == "whisper_stt":
                    return FakeSTTProvider()
                return SimpleNamespace(
                    meta=lambda: SimpleNamespace(id=pid, model="claude-sonnet-4"),
                )

            def get_using_stt_provider(self) -> Any:
                return FakeSTTProvider()

            async def llm_generate(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    completion_text='{"persona_affinity":"match","self_score":8.5,"taste_reason":"很对胃口"}',
                    raw_completion=SimpleNamespace(
                        usage={
                            "input_tokens": 100,
                            "cache_read_input_tokens": 400,
                            "output_tokens": 80,
                        }
                    ),
                )

        cfg = WatchConfig(stt_provider_id="whisper_stt")
        engine = VideoUnderstandingEngine(FakeLLMContext(), cfg)

        txt1, _ = await engine._call_gemini_native_video(
            FakeGeminiProvider(),
            b"\x00\x00\x00\x18ftypmp42",
            "看视频",
            max_output_tokens=2048,
            usage_scene="video_understand_long",
            platform="bilibili",
            media_key="bilibili:BV1LONG00001",
        )
        assert "测试画面" in txt1

        txt2, _ = await engine._call_openai_compat_video(
            FakeOpenAIVideoProvider(),
            b"\x00\x00\x00\x18ftypmp42",
            "看视频",
            max_output_tokens=2048,
            usage_scene="video_rewatch",
            platform="douyin",
            media_key="douyin:7000000000000000001",
        )
        assert "ok" in txt2

        txt3, _ = await engine._call_astrbot_vlm(
            "ant_vlm",
            prompt="看图",
            image_urls=[],
            usage_scene="note_understand",
            platform="douyin",
            media_key="douyin:7000000000000000002",
        )
        assert "match" in txt3

        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1TASTE0001",
            media_key="bilibili:BV1TASTE0001",
            summary="有趣的手工视频",
            confidence="high",
            provider_id="other_vlm",
        )
        refined = await refine_digest_taste_with_llm(
            digest,
            persona_taste_profile="喜欢手工和猫",
            provider_id="ant_taste",
            context=FakeLLMContext(),
        )
        assert refined.self_score == 8.5

        audio_file = tmp_path / "sample.mp3"
        audio_file.write_bytes(b"ID3fakeaudio")
        stt_out = await engine._try_stt_transcribe(
            audio_file,
            platform="bilibili",
            media_key="bilibili:BV1STT000001",
        )
        assert "语音转写" in stt_out

        report = await store.query_token_usage(period="today")
        scenes = {r["scene"]: r for r in report["recent"]}
        assert "video_understand_long" in scenes
        assert scenes["video_understand_long"]["total_tokens"] == 1800
        assert scenes["video_understand_long"]["reasoning_tokens"] == 200
        assert scenes["video_rewatch"]["total_tokens"] == 3020
        assert scenes["note_understand"]["total_tokens"] == 580  # Anthropic 100+400+80
        assert scenes["taste_refine"]["total_tokens"] == 580
        assert scenes["stt_transcribe"]["usage_source"] == "non_token"
        assert scenes["stt_transcribe"]["call_kind"] == "stt"
        assert "语音转写" not in str(scenes["stt_transcribe"]["meta"])

        # Verify error recording & CancelledError propagation on understand hooks
        class FailingOpenAIProvider:
            modalities = ["text", "image", "video"]

            def meta(self) -> Any:
                return SimpleNamespace(id="oa_fail", model="gpt-4o", type="openai_chat_completion")

            class client:
                class chat:
                    class completions:
                        @staticmethod
                        async def create(**kwargs: Any) -> Any:
                            raise RuntimeError("boom 502")

        with pytest.raises(RuntimeError):
            await engine._call_openai_compat_video(
                FailingOpenAIProvider(),
                b"\x00\x00\x00\x18ftypmp42",
                "看视频",
                max_output_tokens=2048,
                usage_scene="video_understand_native",
            )

        class CancellingVLMContext:
            async def llm_generate(self, **kwargs: Any) -> Any:
                raise asyncio.CancelledError()

        cancel_engine = VideoUnderstandingEngine(CancellingVLMContext(), cfg)
        with pytest.raises(asyncio.CancelledError):
            await cancel_engine._call_astrbot_vlm("cancel_vlm", prompt="hi", image_urls=[])

        err_report = await store.query_token_usage(period="today", status="error")
        assert any(
            r["scene"] == "video_understand_native" and r["error_type"] == "RuntimeError"
            for r in err_report["recent"]
        )
    finally:
        set_active_usage_recorder(prev)
        await store.close()


@pytest.mark.asyncio
async def test_instrumentation_decision_client_six_scenes_and_embedding(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "dec_emb.sqlite3")
    await store.initialize()
    recorder = TokenUsageRecorder(store)
    prev = get_active_usage_recorder()
    set_active_usage_recorder(recorder)

    class _BoolQ:
        def __init__(self, instructions: str) -> None:
            self.instructions = instructions

    class _ChoiceQ:
        def __init__(self, instructions: str, criteria: dict[str, str]) -> None:
            self.instructions = instructions
            self.criteria = criteria

    class _ScoreQ:
        def __init__(self, instructions: str, criteria: list[str]) -> None:
            self.instructions = instructions
            self.criteria = criteria

    class _DecisionErr(Exception):
        pass

    class _DecBase:
        pass

    rtypes = DecisionRuntimeTypes(
        ProviderType=SimpleNamespace(DECISION="decision"),
        DecisionProvider=_DecBase,
        DecisionBooleanQuestion=_BoolQ,
        DecisionChoiceQuestion=_ChoiceQ,
        DecisionScoreQuestion=_ScoreQ,
        DecisionError=_DecisionErr,
    )

    class FakeDecisionProvider(_DecBase):
        def __init__(self, should_fail: bool = False) -> None:
            self.should_fail = should_fail
            self.provider_config = {
                "id": "sys1_dec",
                "type": "system_one_decision",
                "model": "jev-v1",
                "provider_type": "decision",
            }

        def meta(self) -> Any:
            return SimpleNamespace(
                id="sys1_dec",
                type="system_one_decision",
                model="jev-v1",
                provider_type="decision",
            )

        async def ask(self, questions: dict[str, Any], state: Any) -> dict[str, Any]:
            if self.should_fail:
                raise RuntimeError("upstream 503")
            return {k: SimpleNamespace(probability=0.92, confidence=0.92) for k in questions}

    class FakeEmbProvider:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        def meta(self) -> Any:
            return SimpleNamespace(id="emb_local", model="bge-m3")

        async def get_embedding(self, text: str) -> list[float]:
            if self.fail:
                raise RuntimeError("emb offline")
            return [0.1, 0.2, 0.3, 0.4]

    try:
        dec_prov = FakeDecisionProvider()
        dec_ctx = SimpleNamespace(
            get_all_decision_providers=lambda: [dec_prov],
            provider_manager=SimpleNamespace(inst_map={"sys1_dec": dec_prov}),
        )
        client = AstrBotDecisionClient(
            dec_ctx,
            WatchConfig(decision_provider_id="sys1_dec"),
            runtime_types=rtypes,
        )

        # Verify all 6 decision scenes map cleanly
        for raw_scene, mapped_scene in DECISION_SCENE_MAP.items():
            res = await client.ask_batch(
                scene=raw_scene,
                state={"demo": raw_scene},
                questions={"q1": BooleanQuestionSpec("ok?")},
            )
            assert res is not None and res.bool_val("q1") is True

        # Verify decision error recording
        dec_prov.should_fail = True
        fail_res = await client.ask_batch(
            scene="role_gate",
            state={"demo": "err"},
            questions={"q1": BooleanQuestionSpec("ok?")},
        )
        assert fail_res is None

        # Embedding ok + error (fail-open)
        emb_ctx_ok = SimpleNamespace(get_all_embedding_providers=lambda: [FakeEmbProvider(fail=False)])
        vec = await embed_text_fail_open(emb_ctx_ok, "手工猫窝教程")
        assert vec == [0.1, 0.2, 0.3, 0.4]

        emb_ctx_err = SimpleNamespace(get_all_embedding_providers=lambda: [FakeEmbProvider(fail=True)])
        vec_err = await embed_text_fail_open(emb_ctx_err, "手工猫窝教程")
        assert vec_err is None

        # Verify CancelledError propagates from embedding
        class CancellingEmbProvider:
            def meta(self) -> Any:
                return SimpleNamespace(id="emb_cancel", model="bge-m3")

            async def get_embedding(self, text: str) -> list[float]:
                raise asyncio.CancelledError()

        emb_ctx_cancel = SimpleNamespace(get_all_embedding_providers=lambda: [CancellingEmbProvider()])
        with pytest.raises(asyncio.CancelledError):
            await embed_text_fail_open(emb_ctx_cancel, "cancel me")

        report = await store.query_token_usage(period="today")
        recorded_scenes = {r["scene"] for r in report["recent"]}
        for mapped_scene in DECISION_SCENE_MAP.values():
            assert mapped_scene in recorded_scenes
        assert "embedding_search" in recorded_scenes

        dec_err_rows = [
            r for r in report["recent"] if r["scene"] == "decision_role_gate" and r["status"] == "error"
        ]
        assert len(dec_err_rows) == 1
        assert dec_err_rows[0]["error_type"] == "RuntimeError"
        assert dec_err_rows[0]["meta"]["fast"] is True
        assert dec_err_rows[0]["meta"]["chunks"] == 1

        emb_rows = [r for r in report["recent"] if r["scene"] == "embedding_search"]
        assert len(emb_rows) == 2
        assert {r["status"] for r in emb_rows} == {"ok", "error"}
        assert all(r["usage_source"] == "non_token" and r["meta"]["chars"] == 6 for r in emb_rows)
    finally:
        set_active_usage_recorder(prev)
        await store.close()


# ---------------------------------------------------------------------------
# 8. P2 Edge-Case Regression Tests (Stage 2 Audit Fixes)
# ---------------------------------------------------------------------------


def test_extract_token_usage_openai_responses_output_details_reasoning() -> None:
    """OpenAI Responses API payload with `output_tokens_details` must not be misclassified as Anthropic."""
    resp = {
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 80},
        }
    }
    res = extract_token_usage(resp)
    assert res.usage_source == "reported"
    assert res.input_tokens == 1000
    assert res.output_tokens == 200
    assert res.reasoning_tokens == 80
    assert res.total_tokens == 1200
    assert res.cache_reported is False


@pytest.mark.asyncio
async def test_refine_digest_taste_postprocess_error_records_single_ok_only(tmp_path: Path) -> None:
    """If JSON parsing fails after LLM returns a response, `taste_refine` must NOT double-record ok + error."""
    store = WatchStore(tmp_path / "taste_no_dup.sqlite3")
    await store.initialize()
    recorder = TokenUsageRecorder(store)
    prev = get_active_usage_recorder()
    set_active_usage_recorder(recorder)
    try:
        class MalformedJsonContext:
            def get_provider_by_id(self, pid: str) -> Any:
                return SimpleNamespace(meta=lambda: SimpleNamespace(id=pid, model="gpt-4o-mini"))

            async def llm_generate(self, **kwargs: Any) -> Any:
                # Starts with '{' and ends with '}' -> triggers json.loads JSONDecodeError AFTER ok recording
                return SimpleNamespace(
                    completion_text="{not valid json at all}",
                    raw_completion=SimpleNamespace(
                        usage={"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}
                    ),
                )

        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1NODUP0001",
            media_key="bilibili:BV1NODUP0001",
            summary="测试不重复记账",
            confidence="high",
            provider_id="other_vlm",
        )
        out = await refine_digest_taste_with_llm(
            digest,
            persona_taste_profile="喜欢猫咪",
            provider_id="taste_p",
            context=MalformedJsonContext(),
        )
        assert out == digest  # fail-open preserves original digest

        report = await store.query_token_usage(period="today")
        taste_rows = [r for r in report["recent"] if r["scene"] == "taste_refine"]
        assert len(taste_rows) == 1
        assert taste_rows[0]["status"] == "ok"
        assert taste_rows[0]["total_tokens"] == 340
    finally:
        set_active_usage_recorder(prev)
        await store.close()


@pytest.mark.asyncio
async def test_hourly_drilldown_suppresses_distorted_comparison_and_empty_summary_dict_types(
    tmp_path: Path,
) -> None:
    """Hour drill-down clears misleading day-vs-hour comparison; empty companion fallbacks use dicts."""
    import main as main_mod

    now_ts = datetime(2026, 12, 23, 6, 30, 0, tzinfo=timezone.utc).timestamp()  # 14:30 CST
    prev_day_ts = datetime(2026, 12, 22, 2, 0, 0, tzinfo=timezone.utc).timestamp()

    store = WatchStore(tmp_path / "hour_comp.sqlite3", clock=lambda: now_ts)
    await store.initialize()
    try:
        # Uninitialized recorder & plugin fallback types must match dict schema (`{}`)
        rec = TokenUsageRecorder(store)
        cached_empty = rec.get_cached_companion_summary()
        assert isinstance(cached_empty["by_day_provider"], dict) and cached_empty["by_day_provider"] == {}
        assert isinstance(cached_empty["by_day_task"], dict) and cached_empty["by_day_task"] == {}

        dummy_plugin = main_mod.VideoWatchPlugin(SimpleNamespace(), config={})
        plugin_empty = dummy_plugin.get_token_usage_summary()
        assert isinstance(plugin_empty["by_day_provider"], dict) and plugin_empty["by_day_provider"] == {}
        assert isinstance(plugin_empty["by_day_task"], dict) and plugin_empty["by_day_task"] == {}

        # Record 10000 tokens yesterday and 500 tokens in today's 14:00 hour
        await store.record_token_usage(
            scene="video_understand_native",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            usage_source="reported",
            input_tokens=8000,
            output_tokens=2000,
            total_tokens=10000,
            created_at=prev_day_ts,
        )
        await store.record_token_usage(
            scene="video_understand_native",
            provider_name="cpa",
            model_name="gemini-2.5-flash",
            usage_source="reported",
            input_tokens=400,
            output_tokens=100,
            total_tokens=500,
            created_at=now_ts,
        )

        # Whole date keeps valid day-over-day comparison
        day_res = await store.query_token_usage(period="date", date="2026-12-23")
        assert day_res["comparison"]["label"] == "较前一日"
        assert day_res["comparison"]["prev_total_tokens"] == 10000
        assert day_res["comparison"]["delta_pct"] == -95.0

        # Drilled into single hour suppresses distorted 1h-vs-24h comparison
        hour_res = await store.query_token_usage(period="date", date="2026-12-23", hour="14")
        assert hour_res["selected_hour"] == "2026-12-23 14"
        assert hour_res["comparison"] == {
            "label": "",
            "prev_total_tokens": 0,
            "delta_tokens": 0,
            "delta_pct": None,
            "prev_total_calls": 0,
            "delta_calls": 0,
        }
    finally:
        await store.close()
