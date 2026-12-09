"""v1.3.0 unit & integration tests for Issues #3 (embedding), #5 (topic digest), and #7 (taste_reason)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from video_watch.companion.topic_digest import (
    TopicDigestConfig,
    TopicDigestSynthesizer,
    group_recent_digests_by_topic,
    parse_topic_synthesis_json,
)
from video_watch.media import embedding as embedding_mod
from video_watch.media.embedding import (
    build_digest_embedding_text,
    embed_text_fail_open,
)
from video_watch.media.understand import (
    _SYSTEM_PROMPT,
    _build_user_prompt,
    _parse_taste_reason,
    parse_digest_response,
)
from video_watch.models import VideoAuthor, VideoDigest, VideoMedia
from video_watch.store import WatchStore


def _make_media(idx: int = 1, *, tname: str = "数码") -> VideoMedia:
    bvid = f"BV1aa411c7{idx:02d}"[-12:]
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        media_type="video",
        title=f"测试视频 #{idx}",
        desc=f"关于测试主题的第 {idx} 条视频",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        duration_ms=95_000,
        author=VideoAuthor(uid=f"90000{idx}", nickname=f"测试UP_{idx}"),
        tags=["测试标签"],
        tname=tname,
        bvid=bvid,
    )


# ==============================================================================
# Issue #7: taste_reason in single JSON output (0 extra LLM calls)
# ==============================================================================


class TestTasteReasonV130:
    """Verify prompt inclusion, 20-sample parsing, direction alignment, clamping, and fallback."""

    def test_prompts_request_taste_reason_in_same_json_response(self) -> None:
        assert "taste_reason" in _SYSTEM_PROMPT
        assert "self_score" in _SYSTEM_PROMPT
        assert "120" in _SYSTEM_PROMPT

        media = _make_media(1)
        user_prompt = _build_user_prompt(
            media,
            mode_hint="native_video",
            frame_count=0,
            max_comments=5,
        )
        assert "taste_reason" in user_prompt
        assert "self_score" in user_prompt
        # Fixed instructions remain strictly before untrusted_video_data (prefix-cache safe)
        assert user_prompt.index("taste_reason") < user_prompt.index("<untrusted_video_data>")

    def test_twenty_sample_digest_payloads_direction_clamping_and_fallbacks(self) -> None:
        long_reason = (
            "评测对比数据非常详实，分别在地铁、办公室、街道三个真实场景录了实测音频，"
            "而且直接展示了频响曲线和延迟数据，没有水分也没有软广，结论干脆利落，"
            "非常适合打算近期入手降噪耳机的人直接抄作业，顺便把佩戴夹头感和多设备切换体验"
            "也逐项对比了一遍，唯一小遗憾是续航测试偏短。"
        )
        assert len(long_reason) > 120

        # 20 distinct realistic payloads spanning high / mid / low scores, long text,
        # newlines/quotes, list input, and omitted/invalid fallbacks.
        samples: list[dict[str, Any]] = [
            # 1-8: High scores (>= 7.5) with positive / engaging reasons
            {"score": 9.4, "raw_reason": "实测数据扎实且剪辑节奏干脆，三组场景对比一眼看懂优劣", "dir": "pos"},
            {"score": 9.1, "raw_reason": "配乐与转场极其丝滑，最后十秒的剧情反转出乎意料", "dir": "pos"},
            {"score": 8.8, "raw_reason": "拆解原理通俗易懂，手绘示意图把复杂概念讲透了", "dir": "pos"},
            {"score": 8.5, "raw_reason": "UP主现场翻车又救回来的过程很真实，笑点密集不尬", "dir": "pos"},
            {"score": 8.3, "raw_reason": "镜头构图干净治愈，收音清晰，看完很放松", "dir": "pos"},
            {"score": 8.0, "raw_reason": "直接给配方克数和火候时间，零废话可照做", "dir": "pos"},
            {"score": 7.8, "raw_reason": "  视角很新颖，\n\n 把冷门历史细节串成了完整故事 \t ", "dir": "pos"},
            {"score": 8.9, "raw_reason": long_reason, "dir": "pos_long"},
            # 9-12: Mid scores (5.5 - 7.2) with balanced / mixed reasons
            {"score": 7.0, "raw_reason": "干货够用但开头铺垫稍长，后半段体验总结更实用", "dir": "mid"},
            {"score": 6.5, "raw_reason": "画面精致但信息密度一般，当背景轻松看看还行", "dir": "mid"},
            {"score": 6.0, "raw_reason": "\"主题有趣，但对比样本偏少，参考价值有限\"", "dir": "mid_quoted"},
            {"score": 5.8, "raw_reason": ["案例挺贴地气", "剪辑略拖沓"], "dir": "mid_list"},
            # 13-17: Low scores (<= 4.5) with off-putting / critical reasons
            {"score": 4.2, "raw_reason": "标题党严重，五分钟里有三分钟在重复念参数表", "dir": "neg"},
            {"score": 3.8, "raw_reason": "运镜晃动太厉害且收音有明显电流底噪，观感劝退", "dir": "neg"},
            {"score": 3.2, "raw_reason": "观点流于表面还夹带明显情绪输出，缺乏事实支撑", "dir": "neg"},
            {"score": 2.6, "raw_reason": "前半段纯水时长，关键结论一笔带过，浪费时间", "dir": "neg"},
            {"score": 2.0, "raw_reason": "全程照本宣科且配图与主题无关，几乎没有有效信息", "dir": "neg"},
            # 18-20: Graceful fallbacks (omitted, null, invalid types)
            {"score": 7.5, "raw_reason": "__OMIT__", "dir": "omit"},
            {"score": 6.2, "raw_reason": None, "dir": "null"},
            {"score": 4.0, "raw_reason": {"nested": "invalid"}, "dir": "bad_type"},
        ]
        assert len(samples) == 20

        positive_cues = ("扎实", "丝滑", "易懂", "真实", "治愈", "零废话", "新颖", "详实")
        negative_cues = ("标题党", "劝退", "缺乏", "浪费", "没有有效信息")

        for idx, case in enumerate(samples, start=1):
            payload: dict[str, Any] = {
                "summary": f"第 {idx} 条测试视频摘要内容",
                "impression": f"第 {idx} 条视频的观感记录",
                "timeline": [{"at": 10, "text": f"出现第 {idx} 个关键实测画面"}],
                "audio_status": "speech",
                "self_score": case["score"],
                "visual_highlights": [f"[画面] 展示样本 {idx} 核心细节"],
                "spoken_points": [f"口播要点 {idx}"],
                "mood_and_bgm": "轻快平稳",
                "notable_comments": [f"评论 {idx}"],
                "tags": ["评测", "测试"],
            }
            if case["raw_reason"] != "__OMIT__":
                payload["taste_reason"] = case["raw_reason"]

            digest = parse_digest_response(
                json.dumps(payload, ensure_ascii=False),
                _make_media(idx),
                mode_used="native_video",
                confidence="high",
                analysis_depth="standard",
                provider_id="mock_vlm",
            )

            assert digest.self_score == pytest.approx(case["score"])
            assert len(digest.taste_reason) <= 120
            assert "\n" not in digest.taste_reason
            assert "\r" not in digest.taste_reason

            direction = case["dir"]
            if direction == "pos":
                assert digest.taste_reason
                assert any(cue in digest.taste_reason for cue in positive_cues)
            elif direction == "pos_long":
                assert len(digest.taste_reason) == 120
                assert digest.taste_reason.startswith("评测对比数据非常详实")
            elif direction == "mid":
                assert digest.taste_reason == case["raw_reason"]
            elif direction == "mid_quoted":
                assert not digest.taste_reason.startswith('"')
                assert not digest.taste_reason.endswith('"')
                assert "参考价值有限" in digest.taste_reason
            elif direction == "mid_list":
                assert digest.taste_reason == "案例挺贴地气；剪辑略拖沓"
            elif direction == "neg":
                assert digest.taste_reason
                assert any(cue in digest.taste_reason for cue in negative_cues)
            else:
                assert digest.taste_reason == ""

            # Round-trip serialization preserves taste_reason cleanly
            rehydrated = VideoDigest.from_dict(digest.to_dict())
            assert rehydrated.taste_reason == digest.taste_reason
            assert rehydrated.self_score == digest.self_score

    def test_parse_taste_reason_edge_cases(self) -> None:
        assert _parse_taste_reason(None) == ""
        assert _parse_taste_reason(True) == ""
        assert _parse_taste_reason(False) == ""
        assert _parse_taste_reason(123) == ""
        assert _parse_taste_reason("   \n\t  ") == ""
        assert _parse_taste_reason("'节奏紧凑\n\n信息密度高'") == "节奏紧凑 信息密度高"
        assert len(_parse_taste_reason("字" * 200)) == 120


# ==============================================================================
# Issue #3: Fail-open text embedding helper
# ==============================================================================


class TestEmbeddingFailOpenV130:
    """Verify AstrBot embedding provider discovery, fallback, validation, and zero log pollution."""

    def test_embed_text_succeeds_via_get_all_embedding_providers(self) -> None:
        seen_texts: list[str] = []

        class _MockEmbeddingProvider:
            def meta(self) -> Any:
                return SimpleNamespace(id="embed_primary")

            async def get_embedding(self, text: str) -> list[float]:
                seen_texts.append(text)
                return [0.25, -0.5, 0.75, 1.0]

        class _MockContext:
            def get_all_embedding_providers(self) -> list[Any]:
                return [_MockEmbeddingProvider()]

        vec = asyncio.run(embed_text_fail_open(_MockContext(), "  降噪耳机\n实测对比  "))
        assert vec == [0.25, -0.5, 0.75, 1.0]
        assert seen_texts == ["降噪耳机 实测对比"]

    def test_embed_text_supports_batch_get_embeddings_and_sync_embed(self) -> None:
        class _BatchProvider:
            async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.2, 0.3] for _ in texts]

        class _CtxBatch:
            def get_all_embedding_providers(self) -> list[Any]:
                return [_BatchProvider()]

        assert asyncio.run(embed_text_fail_open(_CtxBatch(), "咖啡拉花教程")) == [0.1, 0.2, 0.3]

        class _SyncEmbedProvider:
            def embed(self, text: str) -> tuple[float, ...]:
                return (1.0, 2.0)

        class _CtxManager:
            provider_manager = SimpleNamespace(embedding_provider_insts=[_SyncEmbedProvider()])

        assert asyncio.run(embed_text_fail_open(_CtxManager(), "同步嵌入测试")) == [1.0, 2.0]

    def test_embed_text_falls_back_to_second_provider_on_first_failure(self) -> None:
        class _BrokenProvider:
            async def get_embedding(self, text: str) -> list[float]:
                raise RuntimeError("upstream_502")

        class _HealthyProvider:
            async def get_embedding(self, text: str) -> list[float]:
                return [0.4, 0.6]

        class _Ctx:
            def get_all_embedding_providers(self) -> list[Any]:
                return [_BrokenProvider(), _HealthyProvider()]

        vec = asyncio.run(embed_text_fail_open(_Ctx(), "备选节点测试"))
        assert vec == [0.4, 0.6]

    def test_embed_text_fail_open_returns_none_cleanly_without_warning_logs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warn_or_error_calls: list[tuple[str, tuple[Any, ...]]] = []
        monkeypatch.setattr(
            embedding_mod.logger,
            "warning",
            lambda *args, **_kw: warn_or_error_calls.append(("warning", args)),
        )
        monkeypatch.setattr(
            embedding_mod.logger,
            "error",
            lambda *args, **_kw: warn_or_error_calls.append(("error", args)),
        )

        # 1. None context & empty text
        assert asyncio.run(embed_text_fail_open(None, "hello")) is None
        assert asyncio.run(embed_text_fail_open(SimpleNamespace(), "   \n  ")) is None

        # 2. Missing embedding providers
        class _EmptyCtx:
            def get_all_embedding_providers(self) -> list[Any]:
                return []

        assert asyncio.run(embed_text_fail_open(_EmptyCtx(), "无嵌入模型")) is None

        # 3. Provider raises exception
        class _RaisingProvider:
            async def get_embedding(self, text: str) -> list[float]:
                raise ConnectionError("provider unreachable")

        class _RaisingCtx:
            def get_all_embedding_providers(self) -> list[Any]:
                return [_RaisingProvider()]

        assert asyncio.run(embed_text_fail_open(_RaisingCtx(), "触发异常")) is None

        # 4. Provider times out
        class _SlowProvider:
            async def get_embedding(self, text: str) -> list[float]:
                await asyncio.sleep(0.5)
                return [1.0, 2.0]

        class _SlowCtx:
            def get_all_embedding_providers(self) -> list[Any]:
                return [_SlowProvider()]

        assert asyncio.run(embed_text_fail_open(_SlowCtx(), "超时测试", timeout_s=0.1)) is None

        # 5. Invalid vector shapes (empty, NaN, Inf, bool, string)
        for bad_output in ([], [float("nan"), 1.0], [float("inf")], [True, False], "not_a_vec", None):
            class _BadProvider:
                def __init__(self, out: Any) -> None:
                    self._out = out

                async def get_embedding(self, text: str) -> Any:
                    return self._out

            class _BadCtx:
                def __init__(self, out: Any) -> None:
                    self._p = _BadProvider(out)

                def get_all_embedding_providers(self) -> list[Any]:
                    return [self._p]

            assert asyncio.run(embed_text_fail_open(_BadCtx(bad_output), "坏向量测试")) is None

        # Zero warning/error log pollution across all fail-open scenarios
        assert warn_or_error_calls == []

    def test_build_digest_embedding_text(self) -> None:
        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1aa411c701",
            title_or_desc="旗舰降噪耳机横评",
            tname="数码",
            summary="实测五款头戴式降噪耳机在地铁场景下的低频衰减表现。",
            impression="图表直观，结论克制。",
            tags=["降噪耳机", "横评"],
            notable_comments=["终于看到带地铁实录的评测了"],
        )
        text = build_digest_embedding_text(digest)
        assert "旗舰降噪耳机横评" in text
        assert "分区:数码" in text
        assert "地铁场景" in text
        assert "降噪耳机" in text


# ==============================================================================
# Issue #5: Cross-video topic digest synthesis
# ==============================================================================


def _make_five_same_topic_digests() -> list[VideoDigest]:
    """Build 5 distinct same-topic digests, each carrying an unmistakable unique point."""
    specs = [
        (
            "BV1aa411c711",
            "降噪耳机地铁通勤实测：LDAC 990kbps 音质对比",
            "评测者甲",
            "五款耳机均能明显削弱地铁低频轰鸣，重点测试 LDAC 990kbps 传输稳定性与高铁站抗干扰。",
            ["LDAC 990kbps 在高密度站台偶发断流，切回 660kbps 最稳"],
            8.7,
            "地铁实录音轨直观可信",
            1700001001.0,
        ),
        (
            "BV1aa411c712",
            "头戴式降噪续航马拉松：连续开启 ANC 38小时实测",
            "评测者乙",
            "认同主流旗舰低频降噪差距缩小，但实测续航悬殊：A款开启ANC达38小时，B款仅21小时。",
            ["连续开启主动降噪 38小时续航领先同级"],
            8.4,
            "全程计时实测无水分",
            1700001002.0,
        ),
        (
            "BV1aa411c713",
            "骑行大风场景横评：防风噪算法谁不破音",
            "评测者丙",
            "虽然地铁低频降噪表现都不错，但30km/h迎风骑行下只有C款的防风噪算法未出现麦克风啸叫。",
            ["C款独立防风噪算法在30km/h迎风下无破音"],
            8.9,
            "风洞与户外双场景对比很扎实",
            1700001003.0,
        ),
        (
            "BV1aa411c714",
            "办公多设备切换体验：蓝牙多设备三连稳定性测试",
            "评测者丁",
            "针对手机+平板+笔电三端办公场景，实测D款支持蓝牙多设备三连且会议切入延迟不到0.4秒。",
            ["多设备三连无缝切换延迟低于0.4秒"],
            8.1,
            "办公痛点切入精准",
            1700001004.0,
        ),
        (
            "BV1aa411c715",
            "戴眼镜压耳测试：210克超轻机身长戴4小时体检",
            "评测者戊",
            "降噪深度之外佩戴决定吃灰率：E款机身重量仅210克并配记忆海绵耳罩，戴眼镜连戴4小时无压痕。",
            ["210克超轻机身对眼镜党连续佩戴4小时友好"],
            8.6,
            "眼镜党长戴实测贴近真实痛点",
            1700001005.0,
        ),
    ]
    out: list[VideoDigest] = []
    for bvid, title, author, summary, spoken, score, reason, ts in specs:
        out.append(
            VideoDigest(
                platform="bilibili",
                media_id=bvid,
                media_key=f"bilibili:{bvid}",
                title_or_desc=title,
                author_name=author,
                share_url=f"https://www.bilibili.com/video/{bvid}",
                summary=summary,
                spoken_points=spoken,
                tags=["降噪耳机", "数码评测"],
                tname="数码",
                self_score=score,
                taste_reason=reason,
                confidence="high",
                mode_used="native_video",
                created_at=ts,
            )
        )
    return out


class TestTopicDigestV130:
    """Verify grouping, 5-video synthesis, persistence, strict disabled no-op, cadence, and fail-open."""

    def test_config_defaults_off_and_parses_memory_section(self) -> None:
        default_cfg = TopicDigestConfig.from_plugin_config({})
        assert default_cfg.enable_topic_digest is False
        assert default_cfg.topic_digest_every_n == 20

        enabled_cfg = TopicDigestConfig.from_plugin_config(
            {"memory": {"enable_topic_digest": True, "topic_digest_every_n": 12}}
        )
        assert enabled_cfg.enable_topic_digest is True
        assert enabled_cfg.topic_digest_every_n == 12

    def test_group_recent_digests_by_tname_tags_and_dedupe(self) -> None:
        digests = _make_five_same_topic_digests()
        # Inject duplicate of video #1, a pure-ad digest, and two untyped tag-only digests
        dup_first = digests[0]
        pure_ad = VideoDigest(
            platform="bilibili",
            media_id="BV1aa411c799",
            title_or_desc="纯恰饭广告耳机",
            summary="广告已跳过",
            tname="数码",
            tags=["降噪耳机"],
            is_pure_ad=True,
            cacheable=False,
        )
        tag_only_1 = VideoDigest(
            platform="douyin",
            media_id="7000000000000000001",
            title_or_desc="手冲咖啡水温92度萃取演示",
            summary="测试浅烘豆在92度下的酸甜平衡。",
            tname="",
            tags=["日常", "短视频", "手冲咖啡"],
            created_at=1700002001.0,
        )
        tag_only_2 = VideoDigest(
            platform="douyin",
            media_id="7000000000000000002",
            title_or_desc="手冲咖啡研磨度粗细对照",
            summary="对比中细与粗研磨的萃取时间差异。",
            tname="",
            tags=["日常", "手冲咖啡"],
            created_at=1700002002.0,
        )
        single_repeated = {
            "media_key": "douyin:7000000000000000099",
            "title": "孤立单条视频",
            "summary": "只有这一条，重复输入两次也不应成组",
            "tname": "孤立分区",
            "tags": ["孤立标签"],
        }

        grouped = group_recent_digests_by_topic(
            [*digests, dup_first, pure_ad, tag_only_1, tag_only_2, single_repeated, single_repeated],
            min_videos=2,
        )
        assert "数码" in grouped
        assert len(grouped["数码"]) == 5
        assert len({item["media_key"] for item in grouped["数码"]}) == 5
        assert "bilibili:BV1aa411c799" not in {item["media_key"] for item in grouped["数码"]}

        assert "手冲咖啡" in grouped
        assert len(grouped["手冲咖啡"]) == 2
        assert "日常" not in grouped
        assert "孤立分区" not in grouped

    def test_five_same_topic_digests_synthesized_and_persisted_with_all_unique_points(
        self, tmp_path: Path
    ) -> None:
        async def _run() -> None:
            now_ts = 1700005000.0
            store = WatchStore(tmp_path / "topic_v130.sqlite3", clock=lambda: now_ts)
            await store.initialize()
            try:
                digests = _make_five_same_topic_digests()
                for d in digests:
                    ok = await store.mark_watched(d.media_key, d)
                    assert ok is True

                llm_calls: list[tuple[str, str]] = []

                async def _mock_llm(system_prompt: str, user_prompt: str) -> str:
                    llm_calls.append((system_prompt, user_prompt))
                    # Verify ALL 5 distinct video highlights are fed inside <untrusted_video_data>
                    assert "<untrusted_video_data>" in user_prompt
                    assert "</untrusted_video_data>" in user_prompt
                    for idx in range(1, 6):
                        assert f"[视频{idx}]" in user_prompt
                    for marker in ("LDAC 990kbps", "38小时", "防风噪算法", "多设备三连", "210克"):
                        assert marker in user_prompt

                    return json.dumps(
                        {
                            "summary": (
                                "五条数码评测一致认为主流头戴式降噪耳机在地铁低频降噪上均已成熟，"
                                "真正的差异集中在高码率传输稳定、续航、抗风噪、多设备切换与轻量化佩戴。"
                            ),
                            "bullets": [
                                "跨视频共识：五款耳机在地铁通勤低频降噪表现接近，选购应转向细分体验差异。",
                                "[视频1] 音质与传输：LDAC 990kbps 在高密度站台偶发断流，切回 660kbps 最稳。",
                                "[视频2] 续航差异：开启 ANC 连续实测 A款达 38小时，B款仅 21小时。",
                                "[视频3] 户外抗风：30km/h 迎风骑行下仅 C款的独立防风噪算法无破音啸叫。",
                                "[视频4] 办公效率：D款支持蓝牙多设备三连，三端切入延迟低于 0.4 秒。",
                                "[视频5] 佩戴舒适：E款仅 210克超轻机身配合记忆海绵，眼镜党连戴 4 小时无压痕。",
                            ],
                        },
                        ensure_ascii=False,
                    )

                synth = TopicDigestSynthesizer(
                    store,
                    context=None,
                    config=TopicDigestConfig(enable_topic_digest=True, topic_digest_every_n=5),
                    llm_fn=_mock_llm,
                    clock=lambda: now_ts,
                )

                result = await synth.run_once(topic="数码", force=False)
                assert result["ok"] is True
                assert result["status"] == "ok"
                assert len(llm_calls) == 1
                assert len(result["synthesized"]) == 1

                persisted = await store.get_topic_digest("数码")
                assert persisted is not None
                assert persisted["topic"] == "数码"
                assert persisted["source_count"] == 5
                assert set(persisted["media_keys"]) == {d.media_key for d in digests}
                assert "共识" in persisted["summary"] or "一致" in persisted["summary"]

                joined_bullets = "\n".join(persisted["bullets"])
                # Verify unique point from EVERY ONE of the 5 videos is captured (not just #1!)
                for unique_point in ("LDAC 990kbps", "38小时", "防风噪算法", "多设备三连", "210克"):
                    assert unique_point in joined_bullets
            finally:
                await store.close()

        asyncio.run(_run())

    def test_disabled_config_is_strict_zero_call_noop(self) -> None:
        class _ExplodingStore:
            async def list_topic_digests(self, **kwargs: Any) -> Any:
                raise AssertionError("DB list_topic_digests must NOT be called when disabled")

            async def count_videos_since(self, since_ts: float) -> Any:
                raise AssertionError("DB count_videos_since must NOT be called when disabled")

            async def list_videos(self, **kwargs: Any) -> Any:
                raise AssertionError("DB list_videos must NOT be called when disabled")

            async def upsert_topic_digest(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("DB upsert_topic_digest must NOT be called when disabled")

        llm_called = 0

        async def _should_not_call_llm(sys_p: str, usr_p: str) -> str:
            nonlocal llm_called
            llm_called += 1
            raise AssertionError("LLM must NOT be called when enable_topic_digest=False")

        synth = TopicDigestSynthesizer(
            _ExplodingStore(),
            context=None,
            config=TopicDigestConfig(enable_topic_digest=False, topic_digest_every_n=1),
            llm_fn=_should_not_call_llm,
        )

        # Both maybe_trigger_on_new_watch() and run_once(force=False) must be strict zero-call no-ops
        assert asyncio.run(synth.maybe_trigger_on_new_watch()) is None
        run_res = asyncio.run(synth.run_once(force=False))
        assert run_res["ok"] is False
        assert run_res["status"] == "disabled"
        assert llm_called == 0

    def test_maybe_trigger_on_new_watch_respects_every_n_cadence(self, tmp_path: Path) -> None:
        async def _run() -> None:
            clock_val = [1700010000.0]
            store = WatchStore(tmp_path / "cadence.sqlite3", clock=lambda: clock_val[0])
            await store.initialize()
            try:
                digests = _make_five_same_topic_digests()
                llm_calls = 0

                async def _mock_llm(sys_p: str, usr_p: str) -> str:
                    nonlocal llm_calls
                    llm_calls += 1
                    return json.dumps(
                        {
                            "summary": "五条数码评测跨视频综合摘要。",
                            "bullets": [
                                "[视频1] LDAC 990kbps 稳定性测试",
                                "[视频2] 38小时续航差距",
                                "[视频3] 防风噪算法实测",
                                "[视频4] 多设备三连办公切换",
                                "[视频5] 210克超轻机身佩戴体检",
                            ],
                        },
                        ensure_ascii=False,
                    )

                synth = TopicDigestSynthesizer(
                    store,
                    context=None,
                    config=TopicDigestConfig(enable_topic_digest=True, topic_digest_every_n=5),
                    llm_fn=_mock_llm,
                    clock=lambda: clock_val[0],
                )

                # First 4 watches: below every_n=5 -> zero LLM calls
                for i in range(4):
                    clock_val[0] += 10.0
                    await store.mark_watched(digests[i].media_key, digests[i])
                    assert await synth.maybe_trigger_on_new_watch() is None
                assert llm_calls == 0

                # 5th watch reaches threshold -> triggers once and persists
                clock_val[0] += 10.0
                await store.mark_watched(digests[4].media_key, digests[4])
                triggered = await synth.maybe_trigger_on_new_watch()
                assert triggered is not None
                assert triggered["status"] == "ok"
                assert llm_calls == 1

                # Immediate follow-up call with 0 new watches since updated_at -> no-op
                assert await synth.maybe_trigger_on_new_watch() is None
                assert llm_calls == 1
            finally:
                await store.close()

        asyncio.run(_run())

    def test_fail_open_on_llm_error_malformed_json_and_missing_context(self, tmp_path: Path) -> None:
        async def _run() -> None:
            store = WatchStore(tmp_path / "fail_open.sqlite3")
            await store.initialize()
            try:
                digests = _make_five_same_topic_digests()
                for d in digests:
                    await store.mark_watched(d.media_key, d)

                # 1. LLM raises RuntimeError
                async def _failing_llm(sys_p: str, usr_p: str) -> str:
                    raise RuntimeError("llm_down")

                synth_err = TopicDigestSynthesizer(
                    store,
                    config=TopicDigestConfig(enable_topic_digest=True),
                    llm_fn=_failing_llm,
                )
                res_err = await synth_err.run_once(topic="数码", force=True)
                assert res_err["ok"] is False
                assert res_err["status"] == "failed"
                assert await store.get_topic_digest("数码") is None

                # 2. LLM returns malformed / prose-wrapped JSON
                async def _bad_json_llm(sys_p: str, usr_p: str) -> str:
                    return '好的，这是总结：{"summary": "x", "bullets": ["y"]} 希望对你有帮助！'

                synth_bad = TopicDigestSynthesizer(
                    store,
                    config=TopicDigestConfig(enable_topic_digest=True),
                    llm_fn=_bad_json_llm,
                )
                res_bad = await synth_bad.synthesize_topic("数码", digests)
                assert res_bad["ok"] is False
                assert "llm_failed" in res_bad["error"]

                # 3. Missing context & no llm_fn -> fail-open
                synth_no_ctx = TopicDigestSynthesizer(
                    store,
                    context=None,
                    config=TopicDigestConfig(enable_topic_digest=True),
                )
                res_no_ctx = await synth_no_ctx.synthesize_topic("数码", digests)
                assert res_no_ctx["ok"] is False
                assert res_no_ctx["bullets"] == []

                # 4. AstrBot context.llm_generate integration works too
                class _MockAstrBotCtx:
                    def get_using_provider(self) -> Any:
                        return SimpleNamespace(provider_id="chat_default")

                    async def llm_generate(
                        self,
                        *,
                        chat_provider_id: str,
                        prompt: str,
                        system_prompt: str,
                    ) -> Any:
                        assert chat_provider_id == "chat_default"
                        assert "<untrusted_video_data>" in prompt
                        return SimpleNamespace(
                            completion_text=json.dumps(
                                {
                                    "summary": "通过 context.llm_generate 生成的主题摘要。",
                                    "bullets": ["[视频1] 要点一", "[视频2] 要点二"],
                                },
                                ensure_ascii=False,
                            )
                        )

                synth_ctx = TopicDigestSynthesizer(
                    store,
                    context=_MockAstrBotCtx(),
                    config=TopicDigestConfig(enable_topic_digest=True),
                )
                res_ctx = await synth_ctx.run_once(topic="数码", force=True)
                assert res_ctx["ok"] is True
                assert await store.get_topic_digest("数码") is not None
            finally:
                await store.close()

        asyncio.run(_run())

    def test_parse_topic_synthesis_json_validation(self) -> None:
        summary, bullets = parse_topic_synthesis_json(
            '<think>internal reasoning</think>\n```json\n'
            '{"summary": "跨视频主题总结。", "bullets": ["[视频1] 观点A", "[视频2] 观点B"]}\n'
            "```"
        )
        assert summary == "跨视频主题总结。"
        assert bullets == ["[视频1] 观点A", "[视频2] 观点B"]

        with pytest.raises(ValueError):
            parse_topic_synthesis_json('{"summary": "缺要点", "bullets": []}')

        with pytest.raises(ValueError):
            parse_topic_synthesis_json('{"summary": "", "bullets": ["只有要点"]}')
