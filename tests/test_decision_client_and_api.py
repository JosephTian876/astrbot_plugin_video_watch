"""Tests for pure AstrBot `ProviderType.DECISION` client, WatchConfig/main wiring, and Web API."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import io
from pathlib import Path
import types
from typing import Any

from PIL import Image
import pytest

from tests.test_bugfixes_v1_2_1_core import _load_main_with_stubs
from tests.test_web_api import _FakeAstrBotContext, _FakeBiliAuthForWeb, _FakeDouyinBrowserForWeb, _FakeReq, _FakeSaveableDict
from video_watch.companion.bridge import CompanionBridge
from video_watch.decision_client import (
    AstrBotDecisionClient,
    BooleanQuestionSpec,
    ChoiceQuestionSpec,
    DecisionRuntimeTypes,
    ScoreQuestionSpec,
    inspect_decision_providers,
    score_to_1_10,
)
from video_watch.models import ALL_DECISION_SCENES, WatchConfig
from video_watch.store import WatchStore
from video_watch.web.api import VideoWatchWebAPI


# ---------------------------------------------------------------------------
# Strict Fake AstrBot >= 4.29 Decision Types (slots=True, matching core)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _HostBooleanQ:
    instructions: str


@dataclass(frozen=True, slots=True)
class _HostChoiceQ:
    instructions: str
    criteria: dict[str, str]


@dataclass(frozen=True, slots=True)
class _HostScoreQ:
    instructions: str
    criteria: list[str]


@dataclass(frozen=True, slots=True)
class _HostBooleanAns:
    probability: float


@dataclass(frozen=True, slots=True)
class _HostChoiceAns:
    choice: str
    probability: float
    probabilities: dict[str, float]
    confidence: float = 0.9


@dataclass(frozen=True, slots=True)
class _HostScoreAns:
    score: float
    legend: dict[str, str]
    probabilities: dict[str, float]
    confidence: float = 0.9


class _HostDecisionError(RuntimeError):
    pass


class _HostDecisionProviderBase:
    pass


def _fake_runtime_types() -> DecisionRuntimeTypes:
    return DecisionRuntimeTypes(
        DecisionBooleanQuestion=_HostBooleanQ,
        DecisionChoiceQuestion=_HostChoiceQ,
        DecisionScoreQuestion=_HostScoreQ,
        DecisionProvider=_HostDecisionProviderBase,
        DecisionError=_HostDecisionError,
        ProviderType=types.SimpleNamespace(DECISION="decision"),
    )


class _FakeDecisionProvider(_HostDecisionProviderBase):
    def __init__(
        self,
        pid: str,
        *,
        ptype: str = "gemini_decision",
        model: str = "gemini-decision-2",
        supports_multimodal: bool = True,
        handler: Any = None,
        accept_retries: bool = True,
    ) -> None:
        self.id = pid
        self._ptype = ptype
        self.model = model
        self.supports_multimodal = supports_multimodal
        self.supports_images = supports_multimodal
        self.provider_config = {
            "id": pid,
            "type": ptype,
            "model": model,
            "provider_type": "decision",
            "supports_multimodal": supports_multimodal,
        }
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        if not accept_retries:
            self.ask = self._ask_no_retries  # type: ignore[method-assign]

    def meta(self) -> Any:
        return types.SimpleNamespace(
            id=self.id,
            type=self._ptype,
            model=self.model,
            provider_type="decision",
        )

    async def ask(
        self,
        questions: dict[str, Any],
        state: Any = None,
        *,
        request_max_retries: int = 0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "questions": dict(questions),
                "state": state,
                "request_max_retries": request_max_retries,
            }
        )
        if callable(self._handler):
            res = self._handler(questions, state, request_max_retries)
            if asyncio.iscoroutine(res):
                return await res
            return res
        return {}

    async def _ask_no_retries(self, questions: dict[str, Any], state: Any = None) -> dict[str, Any]:
        self.calls.append({"questions": dict(questions), "state": state, "request_max_retries": None})
        if callable(self._handler):
            res = self._handler(questions, state, None)
            if asyncio.iscoroutine(res):
                return await res
            return res
        return {}


def _make_png_bytes(width: int, height: int) -> bytes:
    img = Image.new("RGB", (width, height), color=(210, 90, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_decision_client_has_zero_laya_port_and_zero_toplevel_astrbot_decision_imports() -> None:
    src_path = Path(__file__).resolve().parent.parent / "video_watch" / "decision_client.py"
    text = src_path.read_text(encoding="utf-8")
    assert "LayaDecisionPort" not in text
    assert "_companion_v2_laya_decision_port" not in text
    assert "from astrbot.api.provider import" not in text
    assert "from astrbot.core.provider" not in text


@pytest.mark.asyncio
async def test_legacy_astrbot_without_decision_types_fails_open_without_get_provider_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import video_watch.decision_client as decision_client_mod

    monkeypatch.setattr(decision_client_mod, "load_decision_runtime_types", lambda: None)

    def _forbid_sync_lookup(_pid: str) -> Any:
        raise AssertionError("NEVER call synchronous context.get_provider_by_id()!")

    legacy_ctx = types.SimpleNamespace(
        get_provider_by_id=_forbid_sync_lookup,
        provider_manager=types.SimpleNamespace(provider_insts=[]),
    )
    info = inspect_decision_providers(legacy_ctx, configured_provider_id="", runtime_types=None)
    assert info["decision_supported"] is False
    assert info["available"] is False
    assert info["decision_providers"] == []

    client = AstrBotDecisionClient(legacy_ctx, WatchConfig())
    assert client.is_available_for("role_gate") is False
    res = await client.ask_batch(
        scene="role_gate",
        state={"hour": 14},
        questions={"allow": BooleanQuestionSpec("Should browse now?")},
    )
    assert res is None


@pytest.mark.asyncio
async def test_three_state_provider_selection_and_paid_auto_filter() -> None:
    rtypes = _fake_runtime_types()
    paid_openai = _FakeDecisionProvider(
        "openai-dec-1",
        ptype="openai_decision",
        model="gpt-4o-mini",
        supports_multimodal=False,
    )
    fast_gemini = _FakeDecisionProvider(
        "gemini-decision-2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
    )
    fast_sys1 = _FakeDecisionProvider(
        "xingqiao",
        ptype="system_one_decision",
        model="jev-1",
        supports_multimodal=False,
    )

    def _forbid_sync_lookup(_pid: str) -> Any:
        raise AssertionError("NEVER call synchronous context.get_provider_by_id()!")

    pm = types.SimpleNamespace(
        decision_provider_insts=[paid_openai, fast_gemini, fast_sys1],
        curr_decision_provider_inst=paid_openai,
        curr_decision_provider_id="openai-dec-1",
        inst_map={
            "openai-dec-1": paid_openai,
            "gemini-decision-2": fast_gemini,
            "xingqiao": fast_sys1,
        },
    )
    ctx = types.SimpleNamespace(
        provider_manager=pm,
        get_provider_by_id=_forbid_sync_lookup,
    )

    # 1. Auto ("") when host default is paid `openai_decision` -> auto-prefers fast `gemini_decision`
    info_auto = inspect_decision_providers(ctx, configured_provider_id="", runtime_types=rtypes)
    assert info_auto["decision_supported"] is True
    assert info_auto["active_decision_provider_id"] == "openai-dec-1"
    assert info_auto["effective_decision_provider_id"] == "gemini-decision-2"
    assert info_auto["effective_decision_supports_multimodal"] is True
    labels = {item["id"]: item["display_label"] for item in info_auto["decision_providers"]}
    assert labels["gemini-decision-2"] == "gemini_decision/gemini-decision-2"
    assert labels["xingqiao"] == "system_one_decision/xingqiao"

    # 2. Explicit paid provider ID -> honors explicit user choice
    info_exp = inspect_decision_providers(
        ctx, configured_provider_id="openai-dec-1", runtime_types=rtypes
    )
    assert info_exp["effective_decision_provider_id"] == "openai-dec-1"
    assert info_exp["effective_decision_supports_multimodal"] is False

    # 3. Off sentinel ("__off__") -> disabled cleanly
    info_off = inspect_decision_providers(
        ctx, configured_provider_id="__off__", runtime_types=rtypes
    )
    assert info_off["available"] is False
    assert info_off["effective_decision_provider_id"] == ""

    # 4. Auto ("") when ONLY paid `openai_decision` is installed -> declines auto-burn
    pm_paid_only = types.SimpleNamespace(
        decision_provider_insts=[paid_openai],
        curr_decision_provider_inst=paid_openai,
        curr_decision_provider_id="openai-dec-1",
        inst_map={"openai-dec-1": paid_openai},
    )
    ctx_paid_only = types.SimpleNamespace(provider_manager=pm_paid_only)
    info_paid_only = inspect_decision_providers(
        ctx_paid_only, configured_provider_id="", runtime_types=rtypes
    )
    assert info_paid_only["available"] is False
    assert info_paid_only["effective_decision_provider_id"] == ""


@pytest.mark.asyncio
async def test_ask_batch_portable_questions_multimodal_scaling_and_non_multimodal_strip() -> None:
    rtypes = _fake_runtime_types()

    def _answer_handler(questions: dict[str, Any], _state: Any, _retries: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for qk, qobj in questions.items():
            if isinstance(qobj, _HostBooleanQ):
                out[qk] = _HostBooleanAns(probability=0.84)
            elif isinstance(qobj, _HostChoiceQ):
                first_opt = list(qobj.criteria.keys())[0]
                second_opt = list(qobj.criteria.keys())[1]
                out[qk] = _HostChoiceAns(
                    choice=second_opt,
                    probability=0.77,
                    probabilities={first_opt: 0.23, second_opt: 0.77},
                )
            elif isinstance(qobj, _HostScoreQ):
                assert 2 <= len(qobj.criteria) <= 10
                out[qk] = _HostScoreAns(
                    score=7.42,
                    legend={str(i): c for i, c in enumerate(qobj.criteria)},
                    probabilities={str(i): (0.1 if i < 9 else 0.1) for i in range(len(qobj.criteria))},
                )
        return out

    gemini_prov = _FakeDecisionProvider(
        "gemini-decision-2",
        ptype="gemini_decision",
        supports_multimodal=True,
        handler=_answer_handler,
        accept_retries=True,
    )
    sys1_prov = _FakeDecisionProvider(
        "xingqiao",
        ptype="system_one_decision",
        supports_multimodal=False,
        handler=_answer_handler,
        accept_retries=False,
    )

    pm = types.SimpleNamespace(
        decision_provider_insts=[gemini_prov, sys1_prov],
        curr_decision_provider_inst=gemini_prov,
        curr_decision_provider_id="gemini-decision-2",
        inst_map={"gemini-decision-2": gemini_prov, "xingqiao": sys1_prov},
    )
    ctx = types.SimpleNamespace(provider_manager=pm)

    # ScoreQuestionSpec enforces 2..10 bounds
    with pytest.raises(ValueError):
        ScoreQuestionSpec("bad", ["only_one"])
    with pytest.raises(ValueError):
        ScoreQuestionSpec("too_many", [f"lv{i}" for i in range(11)])
    assert score_to_1_10(0.0, num_levels=10) == 1.0
    assert score_to_1_10(7.42, num_levels=10) == 8.4
    assert score_to_1_10(9.0, num_levels=10) == 10.0
    assert score_to_1_10(2.0, num_levels=5) == 5.5

    client = AstrBotDecisionClient(
        ctx,
        WatchConfig(decision_provider_id="gemini-decision-2"),
        runtime_types=rtypes,
    )
    big_png = _make_png_bytes(1200, 800)  # short edge 800 > 512 -> must scale down!
    questions = {
        "allow_browse": BooleanQuestionSpec("True if free to watch videos, false if busy."),
        "中文情感题": ChoiceQuestionSpec(
            "Pick attitude",
            {"无感跳过": "skip it", "超爱想看": "really love it"},
        ),
        "fit_score": ScoreQuestionSpec("Rate fit 1..10", [f"档位{i}" for i in range(1, 11)]),
    }
    res = await client.ask_batch(
        scene="candidate_triage",
        state={"title": "猫咪日常", "duration_s": 45},
        questions=questions,
        images=[("image/png", big_png)],
    )
    assert res is not None
    assert res.provider_id == "gemini-decision-2"
    assert res.used_images is True
    assert res.bool_prob("allow_browse") == pytest.approx(0.84)
    assert res.bool_val("allow_browse", threshold=0.6) is True
    assert res.choice("中文情感题") == "超爱想看"
    assert res.choice_probs("中文情感题")["超爱想看"] == pytest.approx(0.77)
    assert res.score_1_to_10("fit_score") == 8.4

    # Verify multimodal payload + Pillow short-edge <= 512px + request_max_retries=1
    assert len(gemini_prov.calls) == 1
    sent = gemini_prov.calls[0]
    assert sent["request_max_retries"] == 1
    assert isinstance(sent["state"], list) and len(sent["state"]) == 2
    assert sent["state"][0]["type"] == "text"
    assert sent["state"][1]["type"] == "image"
    assert sent["state"][1]["resolution"] == "low"
    assert "inline_data" not in sent["state"][1]
    decoded_img_bytes = base64.b64decode(sent["state"][1]["data"])
    with Image.open(io.BytesIO(decoded_img_bytes)) as scaled:
        assert min(scaled.size) <= 512

    # Switch to non-multimodal `system_one_decision` (no `request_max_retries` param):
    # images are cleanly stripped, plain dict sent, no error!
    client.update_config(WatchConfig(decision_provider_id="xingqiao"))
    res_txt = await client.ask_batch(
        scene="candidate_triage",
        state={"title": "猫咪日常"},
        questions=questions,
        images=[big_png],
    )
    assert res_txt is not None
    assert res_txt.provider_id == "xingqiao"
    assert res_txt.used_images is False
    assert isinstance(sys1_prov.calls[0]["state"], dict)
    assert sys1_prov.calls[0]["request_max_retries"] is None

    # Disabled scene returns None without calling provider
    client.update_config(
        WatchConfig(decision_provider_id="xingqiao", decision_enabled_scenes=("role_gate",))
    )
    assert await client.ask_batch(scene="candidate_triage", state={}, questions=questions) is None
    assert len(sys1_prov.calls) == 1


@pytest.mark.asyncio
async def test_float32_softmax_decision_error_recovery_and_circuit_breaker_and_cancel() -> None:
    rtypes = _fake_runtime_types()
    now_holder = {"t": 100.0}

    # 1. Float32 softmax DecisionError recovery (zero breaker penalty!)
    def _float32_err(_q: Any, _s: Any, _r: Any) -> Any:
        embedded = (
            'Provider rejected softmax sum=1.0000002: '
            '{"answers": {"allow": {"noul": 0.91}, '
            '"pick": {"probabilities": {"bilibili": 0.7000001, "douyin": 0.3000001}}, '
            '"grade": {"probabilities": {"0": 0.1, "1": 0.9000001}}}}'
        )
        raise _HostDecisionError(embedded)

    prov_f32 = _FakeDecisionProvider("sys1-f32", ptype="system_one_decision", handler=_float32_err)
    client_f32 = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="sys1-f32"),
        runtime_types=rtypes,
        mock_providers=[prov_f32],
        clock=lambda: now_holder["t"],
    )
    rec = await client_f32.ask_batch(
        scene="role_gate",
        state={"hour": 20},
        questions={
            "allow": BooleanQuestionSpec("allow?"),
            "pick": ChoiceQuestionSpec("plat?", ["bilibili", "douyin"]),
            "grade": ScoreQuestionSpec("grade?", ["low", "high"]),
        },
    )
    assert rec is not None
    assert rec.recovered_from_float32 is True
    assert rec.bool_prob("allow") == pytest.approx(0.91)
    assert rec.choice("pick") == "bilibili"
    assert rec.score_raw("grade") == pytest.approx(0.9, abs=1e-3)
    assert client_f32.breaker_state == "closed"

    # 2. 3-state circuit breaker (3 failures -> open 60s -> half-open probe recovers -> closed)
    mode = {"behavior": "fail"}

    def _flaky(q: Any, _s: Any, _r: Any) -> Any:
        if mode["behavior"] == "fail":
            raise RuntimeError("transient 503")
        if mode["behavior"] == "cancel":
            raise asyncio.CancelledError()
        return {k: _HostBooleanAns(probability=0.8) for k in q}

    prov_flaky = _FakeDecisionProvider("flaky-dec", handler=_flaky)
    client_cb = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="flaky-dec"),
        runtime_types=rtypes,
        mock_providers=[prov_flaky],
        clock=lambda: now_holder["t"],
        failure_threshold=3,
        cooldown_s=60.0,
    )
    q_simple = {"ok": BooleanQuestionSpec("ok?")}

    # CancelledError propagates untouched and NEVER increments failure count
    mode["behavior"] = "cancel"
    with pytest.raises(asyncio.CancelledError):
        await client_cb.ask_batch(scene="role_gate", state={}, questions=q_simple)
    assert client_cb.breaker_state == "closed"
    assert client_cb.status()["breaker"]["consecutive_failures"] == 0

    # 3 transient failures trip breaker to open
    mode["behavior"] = "fail"
    for _ in range(3):
        assert await client_cb.ask_batch(scene="role_gate", state={}, questions=q_simple) is None
    assert client_cb.breaker_state == "open"
    calls_before_open = len(prov_flaky.calls)

    # During 60s cooldown, provider is NOT called at all
    now_holder["t"] += 30.0
    assert await client_cb.ask_batch(scene="role_gate", state={}, questions=q_simple) is None
    assert len(prov_flaky.calls) == calls_before_open

    # After cooldown expires, half-open probe runs and closes breaker on success
    now_holder["t"] += 35.0
    assert client_cb.breaker_state == "half_open"
    mode["behavior"] = "ok"
    ok_res = await client_cb.ask_batch(scene="role_gate", state={}, questions=q_simple)
    assert ok_res is not None
    assert ok_res.bool_val("ok") is True
    assert client_cb.breaker_state == "closed"


@pytest.mark.asyncio
async def test_watch_config_and_main_wiring_and_hot_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # WatchConfig parsing: filters invalid scenes, preserves explicit empty list, defaults to all 6
    cfg_default = WatchConfig.from_plugin_config({})
    assert cfg_default.decision_provider_id == ""
    assert cfg_default.decision_enabled_scenes == ALL_DECISION_SCENES

    cfg_partial = WatchConfig.from_plugin_config(
        {
            "decision": {
                "provider_id": "gemini-decision-2",
                "enabled_scenes": ["role_gate", "unknown_scene", "role_gate", "comment_gate"],
            }
        }
    )
    assert cfg_partial.decision_provider_id == "gemini-decision-2"
    assert cfg_partial.decision_enabled_scenes == ("role_gate", "comment_gate")

    cfg_empty = WatchConfig.from_plugin_config({"decision": {"enabled_scenes": []}})
    assert cfg_empty.decision_enabled_scenes == ()

    # main.py lifecycle attaches decision_client to all 5+ components and hot-syncs on update
    main_mod = _load_main_with_stubs(monkeypatch, tmp_path)
    raw_cfg: dict[str, Any] = {
        "decision": {
            "provider_id": "gemini-decision-2",
            "enabled_scenes": ["role_gate", "candidate_triage"],
        }
    }
    ctx = types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: [])
    plugin = main_mod.VideoWatchPlugin(ctx, raw_cfg)
    await plugin.initialize()
    try:
        dc = plugin.decision_client
        assert dc is not None
        assert dc.configured_provider_id == "gemini-decision-2"
        assert dc.enabled_scenes == ("role_gate", "candidate_triage")
        for comp in (
            plugin.role_gate,
            plugin.proactive,
            plugin.reactive,
            plugin.understand_engine,
            plugin.comment_interactor,
        ):
            assert getattr(comp, "decision_client", None) is dc

        raw_cfg["decision"]["provider_id"] = "__off__"
        raw_cfg["decision"]["enabled_scenes"] = ["comment_gate"]
        await plugin.apply_config_update()
        assert dc.configured_provider_id == "__off__"
        assert dc.enabled_scenes == ("comment_gate",)
        assert dc.is_scene_enabled("comment_gate") is False
    finally:
        await plugin.terminate()


@pytest.mark.asyncio
async def test_web_api_providers_status_and_config_validation_for_decision(tmp_path: Path) -> None:
    rtypes = _fake_runtime_types()
    gemini_prov = _FakeDecisionProvider(
        "gemini-decision-2",
        ptype="gemini_decision",
        model="gemini-decision-2",
        supports_multimodal=True,
    )
    sys1_prov = _FakeDecisionProvider(
        "xingqiao",
        ptype="system_one_decision",
        model="jev-1",
        supports_multimodal=False,
    )

    store = WatchStore(tmp_path / "web_dec.sqlite3")
    await store.initialize()
    try:
        ctx = _FakeAstrBotContext()
        ctx.provider_manager = types.SimpleNamespace(
            decision_provider_insts=[gemini_prov, sys1_prov],
            curr_decision_provider_inst=gemini_prov,
            curr_decision_provider_id="gemini-decision-2",
            inst_map={"gemini-decision-2": gemini_prov, "xingqiao": sys1_prov},
        )
        dc = AstrBotDecisionClient(ctx, WatchConfig(), runtime_types=rtypes)

        class _PluginStub:
            PLUGIN_VERSION = "1.4.0"

            def __init__(self) -> None:
                self.context = ctx
                self.config = _FakeSaveableDict()
                self.watch_config = WatchConfig()
                self.store = store
                self.bridge = CompanionBridge(ctx, {})
                self.decision_client = dc
                self.bili_auth = _FakeBiliAuthForWeb()
                self.shared_browser = _FakeDouyinBrowserForWeb()

            async def apply_config_update(self) -> None:
                return None

        plugin = _PluginStub()
        req_holder = {"req": _FakeReq(username="admin")}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        # 43 upstream routes (42 + GET /token-usage) + 1 operator-only room-access route
        assert web_api.register() == 44
        post_config = next(
            h for r, h, m, _d in ctx.registered_web_apis if r.endswith("/config") and "POST" in m
        )

        # 1. GET /providers includes all 6 decision fields
        r_prov = await web_api.api_providers()
        assert r_prov["status"] == "ok"
        pdata = r_prov["data"]
        assert pdata["decision_supported"] is True
        assert pdata["active_decision_provider_id"] == "gemini-decision-2"
        assert pdata["configured_decision_provider_id"] == ""
        assert pdata["effective_decision_provider_id"] == "gemini-decision-2"
        assert pdata["effective_decision_supports_multimodal"] is True
        assert len(pdata["decision_providers"]) == 2
        assert pdata["decision_providers"][0]["display_label"] == "gemini_decision/gemini-decision-2"
        assert pdata["decision_providers"][0]["provider_type"] == "decision"
        assert pdata["decision_providers"][0]["supports_multimodal"] is True
        assert pdata["decision_providers"][0]["is_fast"] is True
        assert pdata["decision_providers"][0]["is_active"] is True
        assert pdata["decision_providers"][1]["display_label"] == "system_one_decision/xingqiao"
        assert pdata["decision_providers"][1]["supports_multimodal"] is False

        # 2. GET /status includes all 5 decision fields under `model`
        r_stat = await web_api.api_status()
        assert r_stat["status"] == "ok"
        mdata = r_stat["data"]["model"]
        assert mdata["decision_supported"] is True
        assert mdata["decision_available"] is True
        assert mdata["decision_provider_id"] == "gemini-decision-2"
        assert mdata["decision_provider_label"] == "gemini_decision/gemini-decision-2"
        assert mdata["decision_supports_multimodal"] is True

        # 3. POST /config saves explicit provider + scenes and hot-syncs decision_client
        req_holder["req"] = _FakeReq(
            username="admin",
            body={
                "decision": {
                    "provider_id": "  xingqiao\n",
                    "enabled_scenes": ["role_gate", "comment_gate", "role_gate"],
                }
            },
        )
        r_save = await post_config()
        assert r_save["status"] == "ok"
        assert r_save["data"]["config"]["decision"]["provider_id"] == "xingqiao"
        assert r_save["data"]["config"]["decision"]["enabled_scenes"] == ["role_gate", "comment_gate"]
        assert dc.configured_provider_id == "xingqiao"
        assert dc.enabled_scenes == ("role_gate", "comment_gate")

        r_stat2 = await web_api.api_status()
        assert r_stat2["data"]["model"]["decision_provider_id"] == "xingqiao"
        assert r_stat2["data"]["model"]["decision_supports_multimodal"] is False

        # 4. POST /config "__off__" + empty enabled_scenes [] cleanly disables
        req_holder["req"] = _FakeReq(
            username="admin",
            body={"decision": {"provider_id": "__off__", "enabled_scenes": []}},
        )
        r_off = await post_config()
        assert r_off["status"] == "ok"
        assert r_off["data"]["config"]["decision"]["enabled_scenes"] == []
        r_stat3 = await web_api.api_status()
        assert r_stat3["data"]["model"]["decision_available"] is False
        assert r_stat3["data"]["model"]["decision_provider_id"] == ""

        # 5. Rejects invalid types & unknown scene names
        for bad_body in (
            {"decision": {"provider_id": True}},
            {"decision": {"provider_id": 123}},
            {"decision": {"enabled_scenes": "role_gate"}},
            {"decision": {"enabled_scenes": [True]}},
            {"decision": {"enabled_scenes": ["nonexistent_scene"]}},
        ):
            req_holder["req"] = _FakeReq(username="admin", body=bad_body)
            r_bad = await post_config()
            assert r_bad["status"] == "error", f"expected error for {bad_body!r}"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_web_api_history_refresh_candidates_and_main_digest_refresh_wiring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from video_watch.companion.reactive import ReactiveConfig, VideoWatchService
    from video_watch.models import VideoDigest

    rtypes = _fake_runtime_types()
    now_ts = 1_800_000_000.0
    old_ts = now_ts - 10 * 86_400.0

    store = WatchStore(tmp_path / "refresh_wiring.sqlite3", clock=lambda: now_ts)
    await store.initialize()
    try:
        # Seed 3 aged metadata_only records (1 fluff, 1 medium music, 1 high-value tutorial)
        for idx, (mid, title) in enumerate(
            (
                ("BV1FLUF0001", "过时营销水视频"),
                ("BV1MUSC0002", "雨夜吉他指弹"),
                ("BV1TUTR0003", "手冲咖啡完整原理教程"),
            )
        ):
            d = VideoDigest(
                platform="bilibili",
                media_id=mid,
                title_or_desc=title,
                author_name=f"UP{idx}",
                share_url=f"https://www.bilibili.com/video/{mid}",
                summary=title,
                confidence="metadata_only",
                mode_used="metadata_only",
                created_at=old_ts + idx,
            )
            await store.mark_watched(f"bilibili:{mid}", d, platform="bilibili")
            # Backdate created_at so list_refresh_candidates selects all 3
            conn = store._require_conn()
            await conn.execute(
                "UPDATE videos SET created_at = ?, updated_at = ? WHERE media_key = ?",
                (old_ts + idx, old_ts + idx, f"bilibili:{mid}"),
            )
            await conn.commit()

        def _refresh_handler(questions: dict[str, Any], state: Any, _retries: Any) -> dict[str, Any]:
            cands = state.get("candidates") or []
            out: dict[str, Any] = {}
            for item in cands:
                qkey = f"c{item['idx']}_worth_refresh"
                if qkey not in questions:
                    continue
                title = str(item.get("title") or "")
                if "营销" in title:
                    out[qkey] = _HostBooleanAns(probability=0.12)  # <= 0.25 -> dropped!
                elif "教程" in title:
                    out[qkey] = _HostBooleanAns(probability=0.94)  # highest rank!
                else:
                    out[qkey] = _HostBooleanAns(probability=0.68)
            return out

        prov = _FakeDecisionProvider("gemini-decision-2", handler=_refresh_handler)
        ctx = _FakeAstrBotContext()
        dc = AstrBotDecisionClient(
            ctx,
            WatchConfig(decision_provider_id="gemini-decision-2"),
            runtime_types=rtypes,
            mock_providers=[prov],
        )
        reactive = VideoWatchService(
            context=ctx,
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            bili_http_client=None,
            understand_engine=types.SimpleNamespace(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        reactive.decision_client = dc  # type: ignore[attr-defined]

        class _PluginStub:
            PLUGIN_VERSION = "1.4.0"

            def __init__(self) -> None:
                self.context = ctx
                self.config = _FakeSaveableDict()
                self.watch_config = WatchConfig()
                self.store = store
                self.reactive: Any = reactive
                self.decision_client = dc
                self.bridge = CompanionBridge(ctx, {})

        plugin = _PluginStub()
        req_holder = {"req": _FakeReq(username="admin", query={"min_age_days": "7", "limit": "10"})}
        web_api = VideoWatchWebAPI(plugin, request_getter=lambda: req_holder["req"])

        # 1. With `digest_refresh` enabled: drops fluff & sorts by descending `refresh_worth_score`
        res_on = await web_api.api_history_refresh_candidates()
        assert res_on["status"] == "ok"
        items_on = res_on["data"]["items"]
        assert [it["media_id"] for it in items_on] == ["BV1TUTR0003", "BV1MUSC0002"]
        assert items_on[0]["refresh_worth_score"] == pytest.approx(0.94)
        assert items_on[1]["refresh_worth_score"] == pytest.approx(0.68)
        assert len(prov.calls) == 1

        # 2. With `digest_refresh` disabled: falls back to pure SQL order (0 decision calls!)
        dc.update_config(
            WatchConfig(decision_provider_id="gemini-decision-2", decision_enabled_scenes=("role_gate",))
        )
        res_off = await web_api.api_history_refresh_candidates()
        assert res_off["status"] == "ok"
        assert [it["media_id"] for it in res_off["data"]["items"]] == [
            "BV1FLUF0001",
            "BV1MUSC0002",
            "BV1TUTR0003",
        ]
        assert len(prov.calls) == 1

        # 3. With `plugin.reactive = None` (lightweight test stub): cleanly falls back to store!
        plugin.reactive = None
        res_no_reactive = await web_api.api_history_refresh_candidates()
        assert res_no_reactive["status"] == "ok"
        assert len(res_no_reactive["data"]["items"]) == 3

        # 4. `main.py` thin facade `refresh_low_quality_digests` delegates to `reactive`
        main_mod = _load_main_with_stubs(monkeypatch, tmp_path / "main_facade")
        live_plugin = main_mod.VideoWatchPlugin(
            types.SimpleNamespace(get_all_providers=lambda: [], get_all_stars=lambda: []),
            {},
        )
        await live_plugin.initialize()
        try:
            facade_res = await live_plugin.refresh_low_quality_digests(dry_run=True, max_refresh=2)
            assert facade_res["ok"] is True
            assert facade_res["dry_run"] is True
            assert facade_res["selected_count"] == 0
        finally:
            await live_plugin.terminate()
    finally:
        await store.close()
