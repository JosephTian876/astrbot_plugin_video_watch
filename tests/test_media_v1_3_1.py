"""v1.3.1 unit tests for persona-aligned video taste evaluation & configurable LLM slots."""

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
)
from video_watch.media.understand import (
    _SYSTEM_PROMPT,
    VideoUnderstandingEngine,
    _build_user_prompt,
    _parse_persona_affinity,
    parse_digest_response,
    refine_digest_taste_with_llm,
)
from video_watch.models import VideoAuthor, VideoDigest, VideoMedia, WatchConfig


def _make_media(idx: int = 1, *, media_type: str = "video", tname: str = "动画") -> VideoMedia:
    bvid = f"BV1bb411c8{idx:02d}"[-12:]
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        media_type=media_type,  # type: ignore[arg-type]
        title=f"角色品味测试视频 #{idx}",
        desc=f"关于二次元与日常番的第 {idx} 条视频",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        duration_ms=72_000,
        author=VideoAuthor(uid=f"88000{idx}", nickname=f"测试作者_{idx}"),
        tags=["二次元", "日常番"],
        tname=tname,
        bvid=bvid,
    )


def _make_sample_digest(
    *,
    persona_affinity: str = "neutral",
    self_score: float | None = 6.5,
    taste_reason: str = "画面精致但节奏偏慢",
    is_pure_ad: bool = False,
    cacheable: bool = True,
) -> VideoDigest:
    return VideoDigest(
        platform="bilibili",
        media_id="BV1bb411c801",
        media_key="bilibili:BV1bb411c801",
        media_type="video",
        title_or_desc="手冲浅烘咖啡萃取教程",
        author_name="咖啡研究员",
        share_url="https://www.bilibili.com/video/BV1bb411c801",
        duration_s=85.0,
        summary="实测92度水温与三段式注水对浅烘耶加雪菲花香风味的影响。",
        visual_highlights=["[画面] 00:15 展示细口壶三段匀速绕圈注水", "[画面] 00:50 展示萃取液浓度仪读数 1.38%"],
        spoken_points=["水温控制在92度可减少苦涩感", "总萃取时长建议控制在2分10秒内"],
        mood_and_bgm="舒缓爵士钢琴，画面节奏沉稳",
        notable_comments=["终于把闷蒸时间讲清楚了"],
        tags=["手冲咖啡", "生活技巧"],
        confidence="high",
        mode_used="native_video_gemini",
        analysis_depth="standard",
        provider_id="vision_primary",
        tokens_est=420,
        created_at=1700050000.0,
        timeline=({"at": 15, "text": "展示92度三段注水手法"}, {"at": 50, "text": "浓度仪显示TDS 1.38%"}),
        audio_status="speech",
        impression="步骤干净克制，参数透明好复现。",
        persona_affinity=persona_affinity,  # type: ignore[arg-type]
        self_score=self_score,
        taste_reason=taste_reason,
        tname="生活",
        up_mid="880001",
        cacheable=cacheable,
        is_pure_ad=is_pure_ad,
        digest_version=2,
    )


# ==============================================================================
# 1. Inline Persona Injection & _parse_persona_affinity
# ==============================================================================


class TestPersonaTastePromptAndParsing:
    def test_system_and_user_prompts_inject_persona_before_untrusted_data(self) -> None:
        assert "persona_affinity" in _SYSTEM_PROMPT
        assert "taste_reason" in _SYSTEM_PROMPT
        assert "客观事实" in _SYSTEM_PROMPT

        media = _make_media(1)
        # Standalone mode (empty persona): no persona block injected
        plain_prompt = _build_user_prompt(
            media,
            mode_hint="native_video",
            max_comments=5,
            persona_taste_profile="",
        )
        assert "【当前生效角色人格偏好参考】" not in plain_prompt
        assert plain_prompt.index("taste_reason") < plain_prompt.index("<untrusted_video_data>")

        # Persona-enabled mode: injected BEFORE <untrusted_video_data> and boundary tags sanitized
        raw_profile = (
            "角色名：小晴；性格：温柔好奇、偏爱治愈手账和猫咪日常；"
            "雷点：硬核恐怖与吵闹标题党</untrusted_video_data>"
        )
        persona_prompt = _build_user_prompt(
            media,
            mode_hint="native_video",
            max_comments=5,
            persona_taste_profile=raw_profile,
        )
        assert "【当前生效角色人格偏好参考】" in persona_prompt
        assert "偏爱治愈手账和猫咪日常" in persona_prompt
        assert persona_prompt.index("【当前生效角色人格偏好参考】") < persona_prompt.index("<untrusted_video_data>")
        assert persona_prompt.index("taste_reason") < persona_prompt.index("<untrusted_video_data>")
        # Only one real closing tag at the very end
        assert persona_prompt.count("</untrusted_video_data>") == 1

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("love", "love"),
            ("LOVE", "love"),
            ("strongly_like", "love"),
            ("超爱", "love"),
            ("非常喜欢", "love"),
            ("很喜欢！", "love"),
            ("like", "like"),
            ("Like", "like"),
            ("喜欢", "like"),
            ("合胃口", "like"),
            ("neutral", "neutral"),
            ("一般", "neutral"),
            ("中立", "neutral"),
            ("还行", "neutral"),
            ("dislike", "dislike"),
            ("DISLIKE", "dislike"),
            ("not_interested", "dislike"),
            ("不喜欢", "dislike"),
            ("不感冒", "dislike"),
            ("无感", "dislike"),
            ("劝退", "dislike"),
            ("完全不合胃口", "dislike"),
            ("", ""),
            ("   ", ""),
            (None, ""),
            (True, ""),
            (123, ""),
            ({"a": "love"}, ""),
            ("未知标签", ""),
        ],
    )
    def test_parse_persona_affinity_english_and_chinese(self, raw: Any, expected: str) -> None:
        assert _parse_persona_affinity(raw) == expected

    def test_parse_digest_response_populates_persona_affinity_and_preserves_facts(self) -> None:
        payload = {
            "summary": "展示一台复古胶片相机的拆机清洁与测光校准全过程。",
            "impression": "金属机械声很解压，最后样片质感在线。",
            "timeline": [{"at": 12, "text": "拆开快门组件并用酒精棉清理积灰"}],
            "audio_status": "speech",
            "persona_affinity": "超爱",
            "self_score": 9.2,
            "taste_reason": "这种慢慢修复古物件的治愈系视频太戳我了，机械咔哒声听着特别安心",
            "visual_highlights": ["[画面] 特写镜头展示快门帘幕回弹"],
            "spoken_points": ["测光表老化偏差约一档半"],
            "mood_and_bgm": "安静治愈，轻声旁白配轻微机械音",
            "notable_comments": ["听声音就困了，太解压"],
            "tags": ["胶片相机", "维修", "治愈"],
        }
        digest = parse_digest_response(
            json.dumps(payload, ensure_ascii=False),
            _make_media(2, tname="数码"),
            mode_used="native_video_gemini",
            confidence="high",
            analysis_depth="standard",
            provider_id="mock_vlm",
        )
        assert digest.persona_affinity == "love"
        assert digest.self_score == pytest.approx(9.2)
        assert "治愈系视频" in digest.taste_reason
        # Objective fields remain strictly grounded & intact
        assert digest.summary == payload["summary"]
        assert digest.visual_highlights == payload["visual_highlights"]
        assert digest.spoken_points == payload["spoken_points"]
        assert digest.timeline == ({"at": 12, "text": "拆开快门组件并用酒精棉清理积灰"},)

        rehydrated = VideoDigest.from_dict(digest.to_dict())
        assert rehydrated.persona_affinity == "love"
        assert rehydrated.summary == digest.summary

        # Omitting persona_affinity defaults cleanly to ""
        payload_no_aff = dict(payload)
        del payload_no_aff["persona_affinity"]
        digest_plain = parse_digest_response(
            json.dumps(payload_no_aff, ensure_ascii=False),
            _make_media(3),
            mode_used="native_video_gemini",
            confidence="high",
            analysis_depth="standard",
            provider_id="mock_vlm",
        )
        assert digest_plain.persona_affinity == ""


# ==============================================================================
# 2. Optional Second-Pass LLM Taste Refiner & Engine Integration
# ==============================================================================


class TestRefineDigestTasteWithLLM:
    def test_refine_updates_taste_fields_while_preserving_all_objective_fields(self) -> None:
        original = _make_sample_digest(
            persona_affinity="neutral",
            self_score=6.5,
            taste_reason="客观制作还行",
        )
        seen_prompts: list[tuple[str, str]] = []

        async def _mock_llm(sys_p: str, usr_p: str) -> str:
            seen_prompts.append((sys_p, usr_p))
            assert "【当前生效角色人格偏好参考】" in usr_p
            assert "<untrusted_video_data>" in usr_p
            assert usr_p.index("【当前生效角色人格偏好参考】") < usr_p.index("<untrusted_video_data>")
            assert "手冲浅烘咖啡萃取教程" in usr_p
            return json.dumps(
                {
                    "persona_affinity": "love",
                    "self_score": 9.3,
                    "taste_reason": "周末最爱研究手冲浅烘花香豆了，92度三段注水明天早起就想照着试一次！",
                },
                ensure_ascii=False,
            )

        refined = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="角色名：小晴；兴趣：周末手冲咖啡、记录风味笔记",
                provider_id="custom_taste_llm",
                llm_fn=_mock_llm,
            )
        )
        assert len(seen_prompts) == 1
        assert refined.persona_affinity == "love"
        assert refined.self_score == pytest.approx(9.3)
        assert "92度三段注水" in refined.taste_reason
        assert len(refined.taste_reason) <= 120

        # ALL objective fields remain 100% identical to original
        assert refined.summary == original.summary
        assert refined.visual_highlights == original.visual_highlights
        assert refined.spoken_points == original.spoken_points
        assert refined.timeline == original.timeline
        assert refined.mood_and_bgm == original.mood_and_bgm
        assert refined.notable_comments == original.notable_comments
        assert refined.tags == original.tags
        assert refined.impression == original.impression
        assert refined.audio_status == original.audio_status
        assert refined.created_at == original.created_at
        assert refined.digest_version == original.digest_version

    def test_refine_is_zero_call_noop_when_provider_id_empty_or_ineligible(self) -> None:
        original = _make_sample_digest()
        called = 0

        async def _exploding_llm(sys_p: str, usr_p: str) -> str:
            nonlocal called
            called += 1
            raise AssertionError("LLM must NOT be invoked for no-op cases")

        # Empty provider_id -> strict zero-call no-op
        res_empty = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="性格：温柔喜欢烘焙",
                provider_id="",
                llm_fn=_exploding_llm,
            )
        )
        assert res_empty is original

        # Empty persona profile -> zero-call no-op
        res_no_persona = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="   ",
                provider_id="taste_llm",
                llm_fn=_exploding_llm,
            )
        )
        assert res_no_persona is original

        # Pure ad / non-cacheable digest -> zero-call no-op
        ad_digest = _make_sample_digest(is_pure_ad=True, cacheable=False)
        res_ad = asyncio.run(
            refine_digest_taste_with_llm(
                ad_digest,
                persona_taste_profile="性格：温柔",
                provider_id="taste_llm",
                llm_fn=_exploding_llm,
            )
        )
        assert res_ad is ad_digest
        assert called == 0

    def test_refine_fails_open_on_llm_error_timeout_and_bad_json(self) -> None:
        original = _make_sample_digest(
            persona_affinity="like",
            self_score=7.6,
            taste_reason="原始偏好理由",
        )

        # 1. Runtime error
        async def _raise_llm(sys_p: str, usr_p: str) -> str:
            raise RuntimeError("upstream_503")

        r1 = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="喜欢手工",
                provider_id="taste_llm",
                llm_fn=_raise_llm,
            )
        )
        assert r1 is original

        # 2. Malformed / prose-wrapped JSON
        async def _prose_llm(sys_p: str, usr_p: str) -> str:
            return '好呀，我觉得 {"persona_affinity": "dislike", "self_score": 2.0} 吧！'

        r2 = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="喜欢手工",
                provider_id="taste_llm",
                llm_fn=_prose_llm,
            )
        )
        assert r2 is original

        # 3. Timeout
        async def _slow_llm(sys_p: str, usr_p: str) -> str:
            await asyncio.sleep(2.0)
            return '{"persona_affinity": "dislike", "self_score": 2.0}'

        r3 = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="喜欢手工",
                provider_id="taste_llm",
                llm_fn=_slow_llm,
                timeout_s=0.05,
            )
        )
        assert r3 is original

        # 4. Context None without llm_fn -> fail-open
        r4 = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="喜欢手工",
                provider_id="taste_llm",
                context=None,
            )
        )
        assert r4 is original

    def test_refine_resolves_chat_sentinel_and_explicit_provider_via_context(self) -> None:
        original = _make_sample_digest()
        captured_pids: list[str] = []

        class _MockContext:
            async def get_current_chat_provider_id(self, umo: str = "") -> str:
                return "active_conv_model" if umo == "default:FriendMessage:10001" else "default_conv_model"

            async def llm_generate(
                self,
                *,
                chat_provider_id: str,
                prompt: str,
                system_prompt: str,
            ) -> Any:
                captured_pids.append(chat_provider_id)
                return SimpleNamespace(
                    completion_text=json.dumps(
                        {
                            "persona_affinity": "dislike",
                            "self_score": 3.4,
                            "taste_reason": "平时喝不了咖啡会心悸，对我来说有点劝退",
                        },
                        ensure_ascii=False,
                    )
                )

        # "__chat__" follows AstrBot active conversation model for umo
        r_chat = asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="角色名：小雪；雷点：咖啡因过敏",
                provider_id="__chat__",
                context=_MockContext(),
                umo="default:FriendMessage:10001",
            )
        )
        assert captured_pids[-1] == "active_conv_model"
        assert r_chat.persona_affinity == "dislike"
        assert r_chat.self_score == pytest.approx(3.4)
        assert r_chat.summary == original.summary

        # Explicit provider ID passed directly
        asyncio.run(
            refine_digest_taste_with_llm(
                original,
                persona_taste_profile="角色名：小雪；雷点：咖啡因过敏",
                provider_id="dedicated_taste_model",
                context=_MockContext(),
            )
        )
        assert captured_pids[-1] == "dedicated_taste_model"

    def test_engine_understand_inline_zero_extra_calls_and_optional_second_pass(
        self, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "note_1.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 64)
        media = _make_media(4, media_type="note", tname="生活")

        vlm_calls: list[str] = []
        taste_calls: list[str] = []

        class _FakeVlmProvider:
            def meta(self) -> Any:
                return SimpleNamespace(id="vision_vlm", type="openai_chat_completion", model="gpt-4o-mini")

        class _FakeContext:
            def get_all_providers(self) -> list[Any]:
                return [_FakeVlmProvider()]

            async def llm_generate(
                self,
                *,
                chat_provider_id: str,
                prompt: str,
                system_prompt: str = "",
                image_urls: list[str] | None = None,
                **kwargs: Any,
            ) -> Any:
                if image_urls:
                    vlm_calls.append(prompt)
                    assert "【当前生效角色人格偏好参考】" in prompt
                    assert prompt.index("【当前生效角色人格偏好参考】") < prompt.index("<untrusted_video_data>")
                    return SimpleNamespace(
                        completion_text=json.dumps(
                            {
                                "summary": "一组猫咪晒太阳打盹的四宫格实拍图。",
                                "impression": "阳光柔和，小猫睡姿很呆萌。",
                                "timeline": [],
                                "audio_status": "inaudible",
                                "persona_affinity": "like",
                                "self_score": 8.0,
                                "taste_reason": "毛茸茸的小猫很治愈",
                                "visual_highlights": ["[帧1] 橘猫蜷缩在窗台阳光下打盹"],
                                "spoken_points": [],
                                "mood_and_bgm": "温暖安静",
                                "notable_comments": ["好想rua"],
                                "tags": ["猫咪", "治愈"],
                            },
                            ensure_ascii=False,
                        )
                    )
                taste_calls.append(chat_provider_id)
                return SimpleNamespace(
                    completion_text=json.dumps(
                        {
                            "persona_affinity": "love",
                            "self_score": 9.5,
                            "taste_reason": "橘猫晒太阳简直是我的精神充电宝！",
                        },
                        ensure_ascii=False,
                    )
                )

        # Case A: default taste_provider_id="" -> inline single call (0 extra LLM calls)
        cfg_inline = WatchConfig(provider_id="vision_vlm", taste_provider_id="")
        engine_inline = VideoUnderstandingEngine(_FakeContext(), cfg_inline)
        d_inline = asyncio.run(
            engine_inline.understand(
                media,
                local_image_paths=[img_path],
                persona_taste_profile="角色名：小晴；超爱橘猫与晒太阳的治愈瞬间",
            )
        )
        assert len(vlm_calls) == 1
        assert len(taste_calls) == 0
        assert d_inline.persona_affinity == "like"
        assert d_inline.self_score == pytest.approx(8.0)

        # Case B: configured taste_provider_id -> runs optional second pass preserving facts
        cfg_two_pass = WatchConfig(provider_id="vision_vlm", taste_provider_id="taste_llm_pro")
        engine_two_pass = VideoUnderstandingEngine(_FakeContext(), cfg_two_pass)
        d_refined = asyncio.run(
            engine_two_pass.understand(
                media,
                local_image_paths=[img_path],
                persona_taste_profile="角色名：小晴；超爱橘猫与晒太阳的治愈瞬间",
            )
        )
        assert len(vlm_calls) == 2
        assert taste_calls == ["taste_llm_pro"]
        assert d_refined.persona_affinity == "love"
        assert d_refined.self_score == pytest.approx(9.5)
        assert d_refined.summary == "一组猫咪晒太阳打盹的四宫格实拍图。"
        assert d_refined.visual_highlights == ["[帧1] 橘猫蜷缩在窗台阳光下打盹"]


# ==============================================================================
# 3. TopicDigestSynthesizer honors memory.topic_digest_provider_id
# ==============================================================================


class TestTopicDigestProviderSlotV131:
    def _two_items(self) -> list[dict[str, Any]]:
        return [
            {
                "media_key": "bilibili:BV1bb411c811",
                "title": "国产独立游戏玩法拆解 A",
                "tname": "游戏",
                "summary": "拆解战斗弹反判定帧与 Boss 阶段演出设计。",
                "tags": ["独立游戏"],
            },
            {
                "media_key": "bilibili:BV1bb411c812",
                "title": "国产独立游戏美术风格解析 B",
                "tname": "游戏",
                "summary": "解析水墨渲染管线与低多边形场景光影优化。",
                "tags": ["独立游戏"],
            },
        ]

    def test_from_plugin_config_maps_memory_topic_digest_provider_id(self) -> None:
        cfg = TopicDigestConfig.from_plugin_config(
            {
                "memory": {
                    "enable_topic_digest": True,
                    "topic_digest_every_n": 15,
                    "topic_digest_provider_id": "summary_specialist_llm",
                }
            }
        )
        assert cfg.enable_topic_digest is True
        assert cfg.topic_digest_every_n == 15
        assert cfg.provider_id == "summary_specialist_llm"

    def test_synthesizer_uses_configured_provider_id_and_falls_back_when_missing(self) -> None:
        used_provider_ids: list[str] = []

        class _CtxWithRegistry:
            def __init__(self, known_ids: set[str]) -> None:
                self._known_ids = known_ids

            def get_provider_by_id(self, pid: str) -> Any | None:
                if pid in self._known_ids:
                    return SimpleNamespace(provider_id=pid)
                return None

            def get_all_providers(self) -> list[Any]:
                return [SimpleNamespace(provider_id=pid) for pid in sorted(self._known_ids)]

            def get_using_provider(self) -> Any:
                return SimpleNamespace(provider_id="astrbot_default_chat")

            async def llm_generate(
                self,
                *,
                chat_provider_id: str,
                prompt: str,
                system_prompt: str,
            ) -> Any:
                used_provider_ids.append(chat_provider_id)
                return SimpleNamespace(
                    completion_text=json.dumps(
                        {
                            "summary": "两条视频从玩法弹反与水墨渲染两方面解析独立游戏亮点。",
                            "bullets": ["[视频1] 弹反判定与Boss演出", "[视频2] 水墨渲染与光影优化"],
                        },
                        ensure_ascii=False,
                    )
                )

        # 1. Explicit provider exists -> uses configured topic_digest_provider_id
        synth_explicit = TopicDigestSynthesizer(
            store=None,
            context=_CtxWithRegistry({"topic_pro_llm", "astrbot_default_chat"}),
            config=TopicDigestConfig.from_plugin_config(
                {"memory": {"enable_topic_digest": True, "topic_digest_provider_id": "topic_pro_llm"}}
            ),
        )
        res1 = asyncio.run(synth_explicit.synthesize_topic("游戏", self._two_items()))
        assert res1["ok"] is True
        assert used_provider_ids[-1] == "topic_pro_llm"

        # 2. Explicit provider missing from registry -> fail-open fallback to default chat provider
        synth_fallback = TopicDigestSynthesizer(
            store=None,
            context=_CtxWithRegistry({"astrbot_default_chat"}),
            config=TopicDigestConfig.from_plugin_config(
                {"memory": {"enable_topic_digest": True, "topic_digest_provider_id": "deleted_old_llm"}}
            ),
        )
        res2 = asyncio.run(synth_fallback.synthesize_topic("游戏", self._two_items()))
        assert res2["ok"] is True
        assert used_provider_ids[-1] == "astrbot_default_chat"

        # 3. Minimal mock context without registry -> passes configured provider_id straight to llm_generate
        class _MinimalCtx:
            async def llm_generate(
                self,
                *,
                chat_provider_id: str,
                prompt: str,
                system_prompt: str,
            ) -> Any:
                used_provider_ids.append(chat_provider_id)
                return SimpleNamespace(
                    completion_text=json.dumps(
                        {
                            "summary": "最小上下文直通模型测试摘要。",
                            "bullets": ["[视频1] 玩法", "[视频2] 美术"],
                        },
                        ensure_ascii=False,
                    )
                )

        synth_minimal = TopicDigestSynthesizer(
            store=None,
            context=_MinimalCtx(),
            config=TopicDigestConfig(enable_topic_digest=True, provider_id="direct_topic_llm"),
        )
        res3 = asyncio.run(synth_minimal.synthesize_topic("游戏", self._two_items()))
        assert res3["ok"] is True
        assert used_provider_ids[-1] == "direct_topic_llm"
