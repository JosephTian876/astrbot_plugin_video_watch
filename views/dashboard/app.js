"use strict";

(() => {
  /* ========================================================================
     1. Utilities & XSS-Safe Helpers
     ======================================================================== */

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  function safeHttpUrl(raw) {
    if (typeof raw !== "string") return "";
    const trimmed = raw.trim();
    if (!trimmed) return "";
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch (_err) {
      return "";
    }
    return "";
  }

  function safeQrDataUri(raw) {
    if (typeof raw !== "string") return "";
    const trimmed = raw.trim();
    if (/^data:image\/(png|jpeg|jpg|webp|svg\+xml);base64,[A-Za-z0-9+/=\s]+$/i.test(trimmed)) {
      return trimmed;
    }
    return safeHttpUrl(trimmed);
  }

  function deepClone(obj) {
    try {
      return JSON.parse(JSON.stringify(obj ?? {}));
    } catch (_err) {
      return {};
    }
  }

  function getNested(obj, path, fallback) {
    if (!obj || typeof obj !== "object") return fallback;
    const parts = String(path).split(".");
    let cur = obj;
    for (const part of parts) {
      if (cur == null || typeof cur !== "object" || !(part in cur)) {
        return fallback;
      }
      cur = cur[part];
    }
    return cur === undefined ? fallback : cur;
  }

  function setNested(obj, path, value) {
    const parts = String(path).split(".");
    let cur = obj;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const key = parts[i];
      if (!cur[key] || typeof cur[key] !== "object" || Array.isArray(cur[key])) {
        cur[key] = {};
      }
      cur = cur[key];
    }
    cur[parts[parts.length - 1]] = value;
  }

  function parseListText(text) {
    return String(text || "")
      .split(/[\n,，、]+/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function formatDuration(seconds) {
    const num = Number(seconds);
    if (!Number.isFinite(num) || num <= 0) return "";
    const total = Math.round(num);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const pad = (v) => String(v).padStart(2, "0");
    return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
  }

  function formatCountdown(seconds) {
    const s = Math.max(0, Math.ceil(Number(seconds) || 0));
    if (s >= 3600) {
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      return `${h} 小时 ${m} 分钟`;
    }
    if (s >= 60) {
      const m = Math.floor(s / 60);
      const rem = s % 60;
      return `${m} 分 ${rem} 秒`;
    }
    return `${s} 秒`;
  }

  function formatRelativeTime(value) {
    if (!value) return "";
    let ts = Number(value);
    if (Number.isFinite(ts) && ts > 0) {
      if (ts < 1e12) ts *= 1000;
    } else {
      const parsed = Date.parse(String(value));
      if (!Number.isFinite(parsed)) return String(value);
      ts = parsed;
    }
    const diffSec = Math.floor((Date.now() - ts) / 1000);
    if (diffSec < 60) return "刚刚";
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
    const d = new Date(ts);
    const pad = (v) => String(v).padStart(2, "0");
    return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function renderAvatar(el, avatarUrl, fallbackLabel) {
    if (!el) return;
    const letter = String(fallbackLabel || "?").trim().slice(0, 1).toUpperCase() || "?";
    const safeUrl = safeHttpUrl(avatarUrl);
    el.textContent = "";
    if (!safeUrl) {
      el.textContent = letter;
      return;
    }
    const img = document.createElement("img");
    img.src = safeUrl;
    img.alt = letter;
    img.referrerPolicy = "no-referrer";
    img.loading = "lazy";
    img.addEventListener("error", () => {
      el.textContent = letter;
    });
    el.appendChild(img);
  }

  /* Friendly Zero-Jargon Translation Maps */
  const SHARE_MODE_LABELS = {
    off: "不发送",
    message_only: "只发感想",
    video_only: "只发视频",
    video_and_message: "视频 + 感想",
    card_only: "只发卡片",
    card_and_message: "卡片 + 聊天",
  };

  function labelShareMode(mode) {
    return SHARE_MODE_LABELS[mode] || "未配置";
  }

  function labelPlatform(platform) {
    if (platform === "douyin") return "抖音";
    if (platform === "bilibili") return "哔哩哔哩";
    if (platform === "qq" || platform === "aiocqhttp") return "QQ";
    return "视频";
  }

  function labelWatchMode(mode) {
    const raw = String(mode || "").toLowerCase();
    if (!raw) return "智能理解";
    if (raw.includes("native_video") || raw.includes("stream")) return "原生视频直看";
    if (raw.includes("audio")) return "关键帧 + 音频";
    if (raw.includes("keyframe") || raw.includes("frame")) return "多帧画面 + 字幕";
    if (raw.includes("image") || raw.includes("note") || raw.includes("opus")) return "图文原图直看";
    if (raw.includes("meta") || raw.includes("text")) return "简介与热评理解";
    return "智能理解";
  }

  function labelConfidence(conf) {
    const raw = String(conf || "").toLowerCase();
    if (raw === "high") return "信息完整";
    if (raw === "medium") return "常规准确";
    if (raw === "metadata_only") return "仅参考简介与字幕";
    if (raw === "low") return "仅参考简介";
    if (typeof conf === "number" && Number.isFinite(conf)) {
      return `可信度 ${Math.round(conf <= 1 ? conf * 100 : conf)}%`;
    }
    return "";
  }

  function labelHistoryState(state) {
    const raw = String(state || "").toLowerCase();
    if (raw.includes("share") || raw === "sent") return { text: "已分享", cls: "pill-success" };
    if (raw.includes("watch") || raw.includes("digest") || raw.includes("done") || raw.includes("cache")) {
      return { text: "已看懂", cls: "pill-info" };
    }
    if (raw.includes("skip")) return { text: "已跳过", cls: "pill-neutral" };
    if (raw.includes("fail") || raw.includes("err")) return { text: "解析受限", cls: "pill-warning" };
    return { text: "已记录", cls: "pill-neutral" };
  }

  function labelModality(mod) {
    const raw = String(mod || "").toLowerCase();
    if (raw.includes("video")) return "看视频";
    if (raw.includes("vision") || raw.includes("image")) return "看图片";
    if (raw.includes("audio") || raw.includes("speech")) return "听声音";
    if (raw.includes("text")) return "聊文字";
    return "";
  }

  function detectUrlPlatform(text) {
    const s = String(text || "");
    if (/(b23\.tv|bili2233\.cn|bilibili\.com|\bBV[0-9A-Za-z]{10}\b|\bav\d{4,}\b)/i.test(s)) {
      return "bilibili";
    }
    if (/(douyin\.com|iesdouyin\.com|v\.douyin\.com|复制打开抖音|抖音搜索)/i.test(s)) {
      return "douyin";
    }
    return "";
  }

  /* ========================================================================
     2. AstrBot 4.29.4 Bridge SDK & Standalone Mock Fallback
     ======================================================================== */

  const PLUGIN_PREFIX = "astrbot_plugin_video_watch/";
  const ENVELOPE_KEYS = new Set(["status", "message", "data", "code", "reason", "error"]);

  function normalizeEndpoint(endpoint) {
    let ep = String(endpoint || "").trim().replace(/^\/+/, "");
    if (ep.startsWith(PLUGIN_PREFIX)) {
      ep = ep.slice(PLUGIN_PREFIX.length);
    }
    return ep;
  }

  function isResponseEnvelope(val) {
    if (!val || typeof val !== "object" || Array.isArray(val)) return false;
    if (val.status !== "ok" && val.status !== "error") return false;
    if (!Object.prototype.hasOwnProperty.call(val, "data")) return false;
    return Object.keys(val).every((k) => ENVELOPE_KEYS.has(k));
  }

  function unwrapBridgeResponse(raw) {
    if (isResponseEnvelope(raw)) {
      if (raw.status === "error") {
        throw new Error(raw.message || "操作未完成，请稍后重试");
      }
      return raw.data;
    }
    return raw;
  }

  function createStandaloneMockBridge() {
    const demoQrSvg = [
      "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 180 180'>",
      "<rect width='180' height='180' fill='#ffffff'/>",
      "<rect x='16' y='16' width='44' height='44' rx='6' fill='none' stroke='#111827' stroke-width='8'/>",
      "<rect x='28' y='28' width='20' height='20' rx='2' fill='#111827'/>",
      "<rect x='120' y='16' width='44' height='44' rx='6' fill='none' stroke='#111827' stroke-width='8'/>",
      "<rect x='132' y='28' width='20' height='20' rx='2' fill='#111827'/>",
      "<rect x='16' y='120' width='44' height='44' rx='6' fill='none' stroke='#111827' stroke-width='8'/>",
      "<rect x='28' y='132' width='20' height='20' rx='2' fill='#111827'/>",
      "<rect x='76' y='24' width='12' height='12' fill='#111827'/><rect x='94' y='40' width='12' height='12' fill='#111827'/>",
      "<rect x='76' y='76' width='28' height='28' rx='6' fill='#4f46e5'/>",
      "<rect x='24' y='76' width='14' height='14' fill='#111827'/><rect x='46' y='92' width='14' height='14' fill='#111827'/>",
      "<rect x='120' y='78' width='16' height='16' fill='#111827'/><rect x='144' y='98' width='16' height='16' fill='#111827'/>",
      "<rect x='76' y='124' width='14' height='14' fill='#111827'/><rect x='100' y='136' width='16' height='16' fill='#111827'/>",
      "<rect x='132' y='132' width='24' height='24' rx='4' fill='#fe2c55'/>",
      "</svg>",
    ].join("");
    const demoQrUri = `data:image/svg+xml;base64,${btoa(demoQrSvg)}`;

    const mockConfig = {
      reactive: {
        enable: true,
        auto_inject_on_link: true,
        inject_keyframes_to_chat: true,
        max_chat_keyframes: 3,
        request_timeout_s: 45,
        cache_ttl_hours: 24,
        ignore_groups: false,
      },
      extract: {
        prefer_lowbr: true,
        max_video_bytes_mb: 25,
        max_duration_s: 120,
        analysis_depth: "standard",
        frames_target: 0,
        frame_max_edge: 0,
        max_note_images: 6,
        fetch_comments: true,
        comments_count: 8,
        fetch_bilibili_subtitles: true,
        fetch_bilibili_danmaku: true,
      },
      understanding: {
        vision_provider_id: "gemini-flash-vision",
        fallback_provider_ids: [],
        stt_provider_id: "",
        try_native_video: true,
        try_native_audio: true,
        max_output_tokens: 4096,
        understanding_timeout_s: 45,
        stream_native_video: true,
        stream_chunk_idle_timeout_s: 15,
      },
      browser: {
        enable_browser_fallback: true,
        channel: "msedge",
        headless: false,
        idle_close_seconds: 180,
        max_runs_before_recycle: 15,
        page_timeout_s: 25,
      },
      proactive: {
        auto_browse_enabled: false,
        interval_minutes: 180,
        jitter_minutes: 25,
        browse_platforms: ["douyin", "bilibili"],
        browse_sources: ["hot_search", "feed", "popular"],
        interests: ["猫咪日常", "独立游戏"],
        max_candidates_per_run: 5,
        daily_share_limit: 2,
        daily_watch_limit: 20,
        dry_run: false,
        qq_share_mode: "message_only",
        qq_video_max_mb: 40,
        qq_message_include_url: true,
        douyin_share_mode: "off",
        douyin_card_fallback_to_link: true,
        douyin_target_friend_name: "",
        douyin_target_user_id: "",
        bilibili_share_mode: "off",
        bilibili_card_fallback_to_link: true,
        bilibili_target_uid: "",
        bilibili_target_name: "",
        cross_channel_context_hint: true,
      },
      companion: {
        prefer_private_companion: true,
        contact_purpose: "chat",
      },
      douyin_dm: {
        watched_conversations: [],
        active_poll_seconds: 4,
        idle_poll_seconds: 18,
        daily_recycle_hour: 4,
        inter_bubble_delay_min_s: 1.2,
        inter_bubble_delay_max_s: 2.8,
      },
      bilibili_dm: {
        watched_uids: [],
        active_poll_seconds: 4,
        idle_poll_seconds: 18,
        inter_bubble_delay_min_s: 1.2,
        inter_bubble_delay_max_s: 2.5,
      },
      policy: {
        min_gap_seconds: 30,
        captcha_cooldown_minutes: 120,
        login_wall_cooldown_minutes: 60,
      },
    };

    const mockState = {
      douyinLoggedIn: false,
      biliLoggedIn: true,
      dyEnabled: false,
      biliEnabled: true,
      pollCount: 0,
      breakers: [],
      history: [
        {
          media_key: "bilibili:BV1demo001",
          platform: "bilibili",
          media_id: "BV1demo001",
          title: "【示例】雨夜猫咖的橘猫偷喝拿铁全过程",
          author: "演示UP主",
          summary: "视频记录了雨夜咖啡馆里一只胖橘趁店员转身，悄悄把爪子伸进奶泡杯里舔了一口并被抓包的可爱瞬间，弹幕都在刷“它甚至还擦了擦嘴”。",
          state: "watched",
          mode_used: "native_video_stream",
          share_url: "https://www.bilibili.com/video/BV1demo001",
          updated_at: Date.now() - 18 * 60 * 1000,
        },
        {
          media_key: "douyin:739000000001",
          platform: "douyin",
          media_id: "739000000001",
          title: "【示例】三分钟学会超嫩滑蛋牛肉饭",
          author: "演示美食家",
          summary: "主打用低温滑炒和淀粉水勾薄芡保持牛肉嫩度，最后淋上蛋液余温焖 20 秒，热评第一吐槽“我做完只收获了一盘蛋炒黑炭”。",
          state: "shared",
          mode_used: "keyframes_audio",
          share_url: "https://www.douyin.com/video/739000000001",
          updated_at: Date.now() - 95 * 60 * 1000,
        },
      ],
    };

    function mergeDeep(target, patch) {
      if (!patch || typeof patch !== "object") return;
      for (const [k, v] of Object.entries(patch)) {
        if (v && typeof v === "object" && !Array.isArray(v) && target[k] && typeof target[k] === "object") {
          mergeDeep(target[k], v);
        } else {
          target[k] = v;
        }
      }
    }

    function buildStatus() {
      const accountReady = mockState.douyinLoggedIn || mockState.biliLoggedIn;
      const friendReady = Boolean(
        mockConfig.proactive.douyin_target_friend_name
        || mockConfig.proactive.bilibili_target_uid
        || mockConfig.douyin_dm.watched_conversations.length
        || mockConfig.bilibili_dm.watched_uids.length
      );
      return {
        plugin_version: "1.0.0",
        accounts: {
          douyin: {
            logged_in: mockState.douyinLoggedIn,
            nickname: mockState.douyinLoggedIn ? "演示抖音小号" : "",
            uid: mockState.douyinLoggedIn ? "demo_dy_01" : "",
            avatar: "",
            status_text: mockState.douyinLoggedIn ? "登录有效 · 随时可刷片与发卡片" : "未登录，点击扫码登录",
            captcha_tripped: false,
          },
          bilibili: {
            logged_in: mockState.biliLoggedIn,
            nickname: mockState.biliLoggedIn ? "演示B站小号" : "",
            uid: mockState.biliLoggedIn ? "88001234" : "",
            avatar: "",
            level: mockState.biliLoggedIn ? 5 : 0,
            status_text: mockState.biliLoggedIn ? "纯直连已就绪 · 字幕与私信可用" : "未登录，点击扫码登录",
            need_refresh: false,
          },
        },
        platforms: {
          douyin: { exists: mockState.dyEnabled, id: "douyin_main", enabled: mockState.dyEnabled, running: mockState.dyEnabled && mockState.douyinLoggedIn, label: "抖音私信" },
          bilibili: { exists: mockState.biliEnabled, id: "bilibili_main", enabled: mockState.biliEnabled, running: mockState.biliEnabled && mockState.biliLoggedIn, label: "B站私信" },
        },
        companion: { detected: true, version: "7.5.8", paired_count: 2, path_1a_ready: true },
        model: {
          vision_provider_id: mockConfig.understanding.vision_provider_id,
          active_provider_id: "gemini-flash-vision",
          stream_native_video: mockConfig.understanding.stream_native_video,
          stream_chunk_idle_timeout_s: mockConfig.understanding.stream_chunk_idle_timeout_s,
          understanding_timeout_s: mockConfig.understanding.understanding_timeout_s,
        },
        usage: {
          date: new Date().toISOString().slice(0, 10),
          watches: 3,
          shares: 1,
          daily_watch_limit: mockConfig.proactive.daily_watch_limit,
          daily_share_limit: mockConfig.proactive.daily_share_limit,
          tokens_est: 18400,
        },
        breakers: mockState.breakers,
        checklist: {
          account_ready: accountReady,
          model_ready: true,
          friend_ready: friendReady,
          dm_ready: mockState.dyEnabled || mockState.biliEnabled,
          share_ready: true,
        },
        config_summary: {
          qq_share_mode: mockConfig.proactive.qq_share_mode,
          douyin_share_mode: mockConfig.proactive.douyin_share_mode,
          bilibili_share_mode: mockConfig.proactive.bilibili_share_mode,
          auto_browse_enabled: mockConfig.proactive.auto_browse_enabled,
        },
      };
    }

    return {
      isStandalone: true,
      async ready() {
        return { pluginName: "astrbot_plugin_video_watch", isDark: false };
      },
      getContext() {
        return { pluginName: "astrbot_plugin_video_watch", isDark: document.documentElement.getAttribute("data-theme") === "dark" };
      },
      async apiGet(ep, params = {}) {
        const clean = normalizeEndpoint(ep);
        await new Promise((r) => setTimeout(r, 120));
        if (clean === "status") return buildStatus();
        if (clean === "providers") {
          return {
            chat_providers: [
              { id: "gemini-flash-vision", model: "gemini-2.5-flash", type: "google", modalities: ["text", "image", "video", "audio"], is_active: true, recommended: true },
              { id: "gpt-4o-mini-chat", model: "gpt-4o-mini", type: "openai", modalities: ["text", "image"], is_active: false, recommended: true },
              { id: "deepseek-chat-only", model: "deepseek-chat", type: "openai", modalities: ["text"], is_active: false, recommended: false },
            ],
            stt_providers: [],
          };
        }
        if (clean === "config") return deepClone(mockConfig);
        if (clean === "friends") {
          return {
            douyin: [
              { id: "dy_f1", nickname: "晚风不睡觉", avatar: "", subtitle: "最近一起聊过视频" },
              { id: "dy_f2", nickname: "阿喵的日常", avatar: "", subtitle: "互关好友" },
            ],
            bilibili: [
              { id: "1029384", nickname: "星河漫步者", avatar: "", subtitle: "最近私信互动" },
              { id: "5566778", nickname: "青柠汽水", avatar: "", subtitle: "互关好友" },
            ],
            companion_targets: [
              { id: "qq_main", label: "主号 QQ 私聊", platform: "aiocqhttp" },
              { id: "1029384", label: "星河漫步者", platform: "bilibili" },
            ],
          };
        }
        if (clean === "history") {
          const p = params?.platform || "all";
          const items = p === "all" ? mockState.history : mockState.history.filter((i) => i.platform === p);
          return { items };
        }
        if (clean === "auth/bilibili/qr/poll" || clean === "auth/douyin/qr/poll") {
          mockState.pollCount += 1;
          if (mockState.pollCount === 2) {
            return { status: "scanned", message: "预览演示：已扫码，请在手机上确认…" };
          }
          if (mockState.pollCount >= 3) {
            if (clean.includes("bilibili")) mockState.biliLoggedIn = true;
            else mockState.douyinLoggedIn = true;
            return {
              status: "logged_in",
              message: "登录成功（预览演示）",
              account: { uid: "demo_1", nickname: clean.includes("bilibili") ? "演示B站小号" : "演示抖音小号", avatar: "", level: 5 },
            };
          }
          return { status: "waiting", message: "预览演示：等待手机扫码…" };
        }
        return {};
      },
      async apiPost(ep, body = {}) {
        const clean = normalizeEndpoint(ep);
        await new Promise((r) => setTimeout(r, 180));
        if (clean === "config") {
          mergeDeep(mockConfig, body);
          return { saved: true, config: deepClone(mockConfig) };
        }
        if (clean === "preset") {
          const map = {
            qq_watch_only: { qq: "message_only", dy: "off", bili: "off", auto: false, summary: "已切换为「QQ 轻体验」：聊天发链接即看懂，分享只发 QQ。" },
            dual_dm_companion: { qq: "off", dy: "card_and_message", bili: "card_and_message", auto: false, summary: "已切换为「双平台私信陪伴」：抖音和 B 站均可发卡片并聊感想。" },
            card_dm_chat_qq: { qq: "message_only", dy: "card_only", bili: "card_only", auto: false, summary: "已切换为「跨端默契」：站内发视频卡片，回 QQ 跟你自然聊观后感。" },
            full_auto: { qq: "message_only", dy: "card_and_message", bili: "card_and_message", auto: true, summary: "已切换为「全自动日常陪伴」：已开启定时刷片与三通道分享。" },
          };
          const chosen = map[body.preset] || map.qq_watch_only;
          mockConfig.proactive.qq_share_mode = chosen.qq;
          mockConfig.proactive.douyin_share_mode = chosen.dy;
          mockConfig.proactive.bilibili_share_mode = chosen.bili;
          mockConfig.proactive.auto_browse_enabled = chosen.auto;
          return { preset: body.preset, summary: chosen.summary, config: deepClone(mockConfig) };
        }
        if (clean === "auth/bilibili/qr/start" || clean === "auth/douyin/qr/start") {
          mockState.pollCount = 0;
          return { session_id: "demo-session-" + Date.now(), qr_data_uri: demoQrUri, expires_in_s: 180, status: "waiting", message: "请使用手机扫码" };
        }
        if (clean === "auth/bilibili/logout") {
          mockState.biliLoggedIn = false;
          return { logged_out: true };
        }
        if (clean === "auth/douyin/logout") {
          mockState.douyinLoggedIn = false;
          return { logged_out: true };
        }
        if (clean === "auth/douyin/cookie") {
          if (!String(body.raw_cookie || "").trim()) throw new Error("请先粘贴登录凭证");
          mockState.douyinLoggedIn = true;
          return { ok: true, message: "应急导入成功（预览演示）", account: { uid: "demo_dy", nickname: "演示抖音小号", avatar: "" } };
        }
        if (clean === "platform/toggle") {
          if (body.platform === "douyin") {
            mockState.dyEnabled = Boolean(body.enable);
            if (body.watched_friend) {
              mockConfig.douyin_dm.watched_conversations = [body.watched_friend];
              mockConfig.proactive.douyin_target_friend_name = body.watched_friend;
            }
          } else {
            mockState.biliEnabled = Boolean(body.enable);
            if (body.watched_uid) {
              mockConfig.bilibili_dm.watched_uids = [String(body.watched_uid)];
              mockConfig.proactive.bilibili_target_uid = String(body.watched_uid);
            }
          }
          return { platform: body.platform, id: `${body.platform}_main`, enabled: Boolean(body.enable), running: Boolean(body.enable), message: body.enable ? "私信通道已开启" : "私信通道已暂停" };
        }
        if (clean === "test/watch") {
          const detected = detectUrlPlatform(body.url) || "bilibili";
          return {
            ok: true,
            platform: detected,
            media_id: detected === "bilibili" ? "BV1preview99" : "739999888777",
            title: detected === "bilibili" ? "【预览演示】十分钟看懂手冲咖啡的萃取秘密" : "【预览演示】晚霞下的海边公路自驾随拍",
            author: detected === "bilibili" ? "演示咖啡研究所" : "演示旅行日志",
            duration_s: 96,
            summary: "这是一条预览模式返回的示例看片报告：清晰拆解了画面节奏、口播要点、配乐情绪与热评梗点。在 AstrBot 内打开本页面后会实时解析你粘贴的真实链接。",
            visual_highlights: ["开场特写呈现温暖色调与稳定运镜", "中段穿插对比字幕清晰标出关键步骤", "结尾收束在氛围感空镜，节奏利落"],
            spoken_points: ["核心原则是控制水温与节奏，不必盲目追求昂贵器材", "作者特意提醒新手最容易踩的两个小误区"],
            mood_and_bgm: "轻快放松的 Lo-Fi 吉他伴奏，整体氛围治愈柔和",
            notable_comments: ["热评 1：眼睛学会了，明天就让手试试", "热评 2：这个配乐一响直接想出门吹风了"],
            mode_used: "native_video_stream",
            confidence: "high",
            elapsed_s: 4.2,
            share_url: safeHttpUrl(body.url) || "https://www.bilibili.com/",
          };
        }
        if (clean === "test/selftest") {
          return {
            summary_text: "预览演示：5 / 5 项检查全部通过",
            checks: [
              { name: "抖音快读接口", ok: true, detail: "连接正常", latency_ms: 82 },
              { name: "哔哩哔哩直连通道", ok: true, detail: "视频/字幕/弹幕接口畅通", latency_ms: 54 },
              { name: "视频理解大脑", ok: true, detail: "gemini-2.5-flash 可用（流式已开启）", latency_ms: 190 },
              { name: "陪伴插件联动", ok: true, detail: "已检测到 private_companion v7.5.8", latency_ms: 4 },
              { name: "本地缓存与记录库", ok: true, detail: "读写正常", latency_ms: 6 },
            ],
          };
        }
        if (clean === "breaker/reset") {
          mockState.breakers = [];
          return { cleared: true };
        }
        return {};
      },
    };
  }

  /* ========================================================================
     3. Application State
     ======================================================================== */

  const state = {
    bridge: null,
    isStandalone: false,
    activeTab: "overview",
    wizardStep: 1,
    status: null,
    providers: { chat_providers: [], stt_providers: [] },
    config: null,
    configSnapshot: null,
    settingsDirty: false,
    friends: { douyin: [], bilibili: [], companion_targets: [] },
    friendsLoaded: false,
    history: [],
    historyPlatform: "all",
    historyQuery: "",
    sandboxDepth: "standard",
    selectedPreset: "",
    selectedDyFriend: "",
    selectedBiliUid: "",
    selectedBiliName: "",
    breakerTickTimer: null,
    qr: {
      open: false,
      platform: "douyin",
      sessionId: "",
      expiresAt: 0,
      totalSeconds: 180,
      pollTimer: null,
      countdownTimer: null,
      autoRefreshCount: 0,
      runToken: 0,
    },
    confirmResolver: null,
  };

  /* ========================================================================
     4. Bridge Wrapper & Theme Synchronization
     ======================================================================== */

  function applyThemeFromHost() {
    const html = document.documentElement;
    const attr = html.getAttribute("data-theme");
    if (attr === "dark" || attr === "light") {
      html.style.colorScheme = attr;
      return;
    }
    const ctx = state.bridge && typeof state.bridge.getContext === "function"
      ? state.bridge.getContext()
      : null;
    if (ctx && typeof ctx.isDark === "boolean") {
      const next = ctx.isDark ? "dark" : "light";
      html.setAttribute("data-theme", next);
      html.style.colorScheme = next;
      return;
    }
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const fallbackTheme = prefersDark ? "dark" : "light";
    html.setAttribute("data-theme", fallbackTheme);
    html.style.colorScheme = fallbackTheme;
  }

  function startThemeObserver() {
    applyThemeFromHost();
    const observer = new MutationObserver((mutations) => {
      for (const m of mutations) {
        if (m.attributeName === "data-theme" || m.attributeName === "class") {
          const html = document.documentElement;
          const attr = html.getAttribute("data-theme");
          if (attr === "dark" || attr === "light") {
            html.style.colorScheme = attr;
          } else if (html.classList.contains("dark") || html.classList.contains("v-theme--dark")) {
            html.setAttribute("data-theme", "dark");
            html.style.colorScheme = "dark";
          }
        }
      }
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });

    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onMqChange = (ev) => {
        if (state.isStandalone) {
          document.documentElement.setAttribute("data-theme", ev.matches ? "dark" : "light");
        }
      };
      if (typeof mq.addEventListener === "function") mq.addEventListener("change", onMqChange);
    }
  }

  async function initBridge() {
    let rawBridge = window.AstrBotPluginView || window.AstrBotPluginPage;
    if (!rawBridge) {
      for (let i = 0; i < 8; i += 1) {
        await new Promise((r) => setTimeout(r, 40));
        rawBridge = window.AstrBotPluginView || window.AstrBotPluginPage;
        if (rawBridge) break;
      }
    }

    if (rawBridge && typeof rawBridge.ready === "function") {
      try {
        await rawBridge.ready();
        state.bridge = rawBridge;
        state.isStandalone = false;
        applyThemeFromHost();
        return;
      } catch (err) {
        console.warn("[VideoWatchDashboard] Bridge ready failed, falling back to preview mode:", err);
      }
    }

    state.bridge = createStandaloneMockBridge();
    state.isStandalone = true;
    $("standalone-banner").hidden = false;
    applyThemeFromHost();
  }

  async function withTimeout(promise, timeoutMs, label) {
    let timer = null;
    try {
      return await Promise.race([
        promise,
        new Promise((_, reject) => {
          timer = window.setTimeout(() => {
            reject(new Error(`${label || "请求"}等待超时，请稍后再试`));
          }, timeoutMs);
        }),
      ]);
    } finally {
      if (timer) window.clearTimeout(timer);
    }
  }

  async function apiGet(endpoint, params = undefined, timeoutMs = 20000) {
    const ep = normalizeEndpoint(endpoint);
    const req = params !== undefined
      ? state.bridge.apiGet(ep, params)
      : state.bridge.apiGet(ep);
    const res = await withTimeout(req, timeoutMs, "读取数据");
    return unwrapBridgeResponse(res);
  }

  async function apiPost(endpoint, body = {}, timeoutMs = 25000) {
    const ep = normalizeEndpoint(endpoint);
    const res = await withTimeout(state.bridge.apiPost(ep, body), timeoutMs, "执行操作");
    return unwrapBridgeResponse(res);
  }

  /* ========================================================================
     5. Toast & Lightweight In-Page Confirm Modal
     ======================================================================== */

  function showToast(message, type = "info", durationMs = 3400) {
    const container = $("toast-container");
    if (!container) return;
    const item = document.createElement("div");
    item.className = `toast toast-${type}`;
    item.textContent = String(message || "");
    container.appendChild(item);
    window.setTimeout(() => {
      item.style.opacity = "0";
      item.style.transform = "translateY(6px)";
      item.style.transition = "opacity 0.2s, transform 0.2s";
      window.setTimeout(() => item.remove(), 220);
    }, durationMs);
  }

  function askConfirm(title, message, okText = "确认") {
    return new Promise((resolve) => {
      state.confirmResolver = resolve;
      $("confirm-modal-title").textContent = title;
      $("confirm-modal-message").textContent = message;
      $("btn-confirm-ok").textContent = okText;
      $("confirm-modal").hidden = false;
    });
  }

  function closeConfirm(result) {
    $("confirm-modal").hidden = true;
    const resolver = state.confirmResolver;
    state.confirmResolver = null;
    if (resolver) resolver(Boolean(result));
  }

  /* ========================================================================
     6. Tab & Wizard Navigation
     ======================================================================== */

  function switchTab(tabName) {
    if (!["overview", "wizard", "sandbox", "settings"].includes(tabName)) return;
    state.activeTab = tabName;

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });

    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const active = panel.id === `panel-${tabName}`;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });

    if (tabName === "wizard") {
      if (state.wizardStep === 2 && !state.friendsLoaded) {
        loadFriends();
      }
      renderWizard();
    } else if (tabName === "sandbox") {
      loadHistory();
    } else if (tabName === "settings" && state.config && !state.settingsDirty) {
      populateSettingsForm(state.config);
    }
  }

  function switchWizardStep(stepNum) {
    const num = Number(stepNum);
    if (![1, 2, 3].includes(num)) return;
    state.wizardStep = num;

    [1, 2, 3].forEach((n) => {
      const pill = $(`step-pill-${n}`);
      const pane = $(`wizard-step-${n}`);
      if (pill) pill.classList.toggle("is-active", n === num);
      if (pane) {
        pane.classList.toggle("is-active", n === num);
        pane.hidden = n !== num;
      }
    });

    if (num === 2) {
      renderProviderCards();
      if (!state.friendsLoaded) loadFriends();
      else renderFriendPanels();
    } else if (num === 3) {
      syncWizardStep3FromConfig();
    }
  }

  /* ========================================================================
     7. Data Loading
     ======================================================================== */

  async function refreshAll(silent = false) {
    const refreshIcon = document.querySelector("#btn-refresh-all .ico-refresh");
    if (refreshIcon) refreshIcon.classList.add("is-spinning");
    try {
      const [statusData, providersData, configData] = await Promise.all([
        apiGet("status"),
        apiGet("providers").catch(() => ({ chat_providers: [], stt_providers: [] })),
        apiGet("config").catch(() => null),
      ]);

      if (statusData) state.status = statusData;
      if (providersData) {
        state.providers = {
          chat_providers: Array.isArray(providersData.chat_providers) ? providersData.chat_providers : [],
          stt_providers: Array.isArray(providersData.stt_providers) ? providersData.stt_providers : [],
        };
      }
      if (configData) {
        state.config = normalizeConfigShape(configData);
        if (!state.settingsDirty) {
          state.configSnapshot = deepClone(state.config);
          populateSettingsForm(state.config);
        }
        syncSelectedFriendsFromConfig();
      }

      renderOverview();
      renderWizard();
      if (state.activeTab === "sandbox") {
        loadHistory(true);
      }
      if (!silent) showToast("状态已刷新", "success", 2000);
    } catch (err) {
      showToast(err.message || "读取状态失败，请稍后重试", "error");
    } finally {
      if (refreshIcon) refreshIcon.classList.remove("is-spinning");
    }
  }

  function normalizeConfigShape(raw) {
    const cfg = deepClone(raw || {});
    if (!cfg.douyin_dm && cfg.dm) {
      cfg.douyin_dm = deepClone(cfg.dm);
    }
    return cfg;
  }

  function syncSelectedFriendsFromConfig() {
    if (!state.config) return;
    const dyTarget = getNested(state.config, "proactive.douyin_target_friend_name", "")
      || (getNested(state.config, "douyin_dm.watched_conversations", [])[0] || "");
    const biliUid = getNested(state.config, "proactive.bilibili_target_uid", "")
      || (getNested(state.config, "bilibili_dm.watched_uids", [])[0] || "");
    const biliName = getNested(state.config, "proactive.bilibili_target_name", "");

    state.selectedDyFriend = String(dyTarget || "").trim();
    state.selectedBiliUid = String(biliUid || "").trim();
    state.selectedBiliName = String(biliName || "").trim();
  }

  async function loadFriends(showFeedback = false) {
    const dyWrap = $("friends-list-douyin");
    const biliWrap = $("friends-list-bilibili");
    if (dyWrap) dyWrap.innerHTML = `<div class="muted-text text-xs">正在读取最近聊过的抖音好友…</div>`;
    if (biliWrap) biliWrap.innerHTML = `<div class="muted-text text-xs">正在读取最近聊过的 B 站好友…</div>`;
    try {
      const data = await apiGet("friends", { platform: "all" }, 25000);
      state.friends = {
        douyin: Array.isArray(data?.douyin) ? data.douyin : [],
        bilibili: Array.isArray(data?.bilibili) ? data.bilibili : [],
        companion_targets: Array.isArray(data?.companion_targets) ? data.companion_targets : [],
      };
      state.friendsLoaded = true;
      renderFriendPanels();
      if (showFeedback) showToast("好友列表已更新", "success", 2000);
    } catch (err) {
      renderFriendPanels();
      if (showFeedback) showToast(err.message || "暂时无法读取好友列表，可直接手动输入", "warning");
    }
  }

  async function loadHistory(silent = false) {
    const container = $("history-list");
    if (!silent && container) {
      container.innerHTML = `<div class="empty-state">正在读取历史记录…</div>`;
    }
    try {
      const data = await apiGet("history", { platform: state.historyPlatform, limit: 30 });
      state.history = Array.isArray(data?.items) ? data.items : [];
      renderHistory();
    } catch (err) {
      if (container) {
        container.innerHTML = `<div class="empty-state">${escapeHtml(err.message || "暂时无法读取记录")}</div>`;
      }
    }
  }

  /* ========================================================================
     8. Render: Overview Tab
     ======================================================================== */

  function resolveProviderDisplayName(id) {
    if (!id) return "跟随当前聊天默认大脑";
    const found = state.providers.chat_providers.find((p) => p.id === id);
    if (found) {
      return found.model || found.id;
    }
    return String(id);
  }

  function renderOverview() {
    const st = state.status;
    if (!st) return;

    $("plugin-version").textContent = `v${st.plugin_version || "1.0.0"}`;

    // 1. Readiness Hero Banner
    const cl = st.checklist || {};
    const checkItems = [
      { key: "account_ready", label: "账号已连接", done: Boolean(cl.account_ready) },
      { key: "model_ready", label: "视频大脑就绪", done: Boolean(cl.model_ready) },
      { key: "friend_ready", label: "聊天好友已选", done: Boolean(cl.friend_ready) },
      { key: "dm_ready", label: "私信通道已开", done: Boolean(cl.dm_ready) },
      { key: "share_ready", label: "分享方案就绪", done: Boolean(cl.share_ready) },
    ];
    const missingCount = checkItems.filter((i) => !i.done).length;
    const coreMissing = [!cl.account_ready, !cl.model_ready].filter(Boolean).length;

    const banner = $("readiness-banner");
    const icon = $("readiness-icon");
    const title = $("readiness-title");
    const desc = $("readiness-desc");
    const cta = $("btn-banner-cta");
    const wizDot = $("wizard-dot");

    banner.classList.remove("is-loading", "is-ready", "is-pending");
    if (missingCount === 0) {
      banner.classList.add("is-ready");
      icon.textContent = "✓";
      title.textContent = "已就绪 · 全链路正常运行";
      desc.textContent = "双平台连接、视频大脑与分享通道均已就位，随时可以发链接看片或私信互动。";
      cta.textContent = "去试看台测一条";
      cta.dataset.action = "sandbox";
      wizDot.hidden = true;
    } else {
      banner.classList.add("is-pending");
      icon.textContent = String(missingCount);
      title.textContent = `还差 ${missingCount} 步即可完整开箱使用`;
      desc.textContent = coreMissing > 0
        ? "跟着三步开箱引导扫码连上账号并挑好视频大脑，两分钟就能开始一起刷视频。"
        : "基础看片已可用，继续补充好友或私信通道即可解锁完整陪伴体验。";
      cta.textContent = "去引导配置 →";
      cta.dataset.action = "wizard";
      wizDot.hidden = false;
    }

    $("readiness-pills").innerHTML = checkItems
      .map((item) => `<span class="check-pill ${item.done ? "is-done" : "is-todo"}">${item.done ? "✓" : "○"} ${escapeHtml(item.label)}</span>`)
      .join("");

    // 2. Breakers Banner
    renderBreakers();

    // 3. Douyin Card
    const dy = st.accounts?.douyin || {};
    const dyPlat = st.platforms?.douyin || {};
    const dyPill = $("dy-account-pill");
    if (dy.captcha_tripped) {
      dyPill.className = "status-pill pill-warning";
      dyPill.textContent = "安全冷却中";
    } else if (dy.logged_in) {
      dyPill.className = "status-pill pill-success";
      dyPill.textContent = "已连接";
    } else {
      dyPill.className = "status-pill pill-neutral";
      dyPill.textContent = "未登录";
    }
    renderAvatar($("dy-avatar"), dy.avatar, dy.nickname || "抖");
    $("dy-nickname").textContent = dy.logged_in ? (dy.nickname || "抖音已登录账号") : "尚未登录抖音账号";
    $("dy-status-text").textContent = dy.status_text || (dy.logged_in ? "登录状态正常，可用于看片与私信" : "建议使用专用小号扫码并与自己互关");
    $("btn-dy-login").textContent = dy.logged_in ? "切换扫码" : "扫码登录";
    $("btn-dy-logout").hidden = !dy.logged_in;

    const dyDmBadge = $("dy-dm-badge");
    const dyToggle = $("toggle-overview-dy-dm");
    dyToggle.checked = Boolean(dyPlat.enabled);
    if (dyPlat.running && dyPlat.client_healthy === false) {
      dyDmBadge.className = "mini-badge is-warn";
      dyDmBadge.textContent = dyPlat.poll_state === "waiting_login" ? "等待登录" : "暂不可用";
    } else if (dyPlat.running) {
      dyDmBadge.className = "mini-badge is-running";
      dyDmBadge.textContent = "运行中";
    } else if (dyPlat.enabled) {
      dyDmBadge.className = "mini-badge is-warn";
      dyDmBadge.textContent = "已开启 · 等待登录";
    } else {
      dyDmBadge.className = "mini-badge";
      dyDmBadge.textContent = "未开启";
    }

    // 4. Bilibili Card
    const bili = st.accounts?.bilibili || {};
    const biliPlat = st.platforms?.bilibili || {};
    const biliPill = $("bili-account-pill");
    if (bili.logged_in && bili.need_refresh) {
      biliPill.className = "status-pill pill-warning";
      biliPill.textContent = "建议重扫";
    } else if (bili.logged_in) {
      biliPill.className = "status-pill pill-success";
      biliPill.textContent = "已连接";
    } else {
      biliPill.className = "status-pill pill-neutral";
      biliPill.textContent = "未登录";
    }
    renderAvatar($("bili-avatar"), bili.avatar, bili.nickname || "B");
    $("bili-nickname").textContent = bili.logged_in ? (bili.nickname || "B站已登录账号") : "尚未登录 B 站账号";
    const biliLvl = $("bili-level");
    if (bili.logged_in && Number(bili.level) > 0) {
      biliLvl.textContent = `LV${Number(bili.level)}`;
      biliLvl.hidden = false;
    } else {
      biliLvl.hidden = true;
    }
    $("bili-status-text").textContent = bili.status_text || (bili.logged_in ? "免浏览器直连畅通，可发原生视频卡片" : "扫码登录可解锁完整 AI 字幕与 B 站私信");
    $("btn-bili-login").textContent = bili.logged_in ? "切换扫码" : "扫码登录";
    $("btn-bili-logout").hidden = !bili.logged_in;

    const biliDmBadge = $("bili-dm-badge");
    const biliToggle = $("toggle-overview-bili-dm");
    biliToggle.checked = Boolean(biliPlat.enabled);
    if (biliPlat.running && biliPlat.client_healthy === false) {
      biliDmBadge.className = "mini-badge is-warn";
      biliDmBadge.textContent = biliPlat.rate_limited ? "限流冷却中" : "等待登录恢复";
    } else if (biliPlat.running) {
      biliDmBadge.className = "mini-badge is-running";
      biliDmBadge.textContent = "运行中";
    } else if (biliPlat.enabled) {
      biliDmBadge.className = "mini-badge is-warn";
      biliDmBadge.textContent = "已开启 · 等待登录";
    } else {
      biliDmBadge.className = "mini-badge";
      biliDmBadge.textContent = "未开启";
    }

    // 5. Companion Card
    const comp = st.companion || {};
    const compPill = $("companion-pill");
    if (comp.detected) {
      compPill.className = "status-pill pill-success";
      compPill.textContent = "已联动";
    } else {
      compPill.className = "status-pill pill-neutral";
      compPill.textContent = "独立模式";
    }
    $("companion-version").textContent = comp.detected
      ? `陪伴插件 ${comp.version ? `v${comp.version}` : "已就绪"}`
      : "未检测到陪伴插件";
    $("companion-paired").textContent = comp.detected
      ? `${Number(comp.paired_count || 0)} 位好友`
      : "使用基础会话推送";
    $("companion-path").textContent = comp.path_1a_ready ? "主动分享通路已就绪" : "按配置常规投递";

    // 6. Model Card
    const mdl = st.model || {};
    const mdlPill = $("model-pill");
    if (cl.model_ready !== false) {
      mdlPill.className = "status-pill pill-success";
      mdlPill.textContent = "已就绪";
    } else {
      mdlPill.className = "status-pill pill-warning";
      mdlPill.textContent = "待选择";
    }
    $("model-vision-name").textContent = resolveProviderDisplayName(mdl.vision_provider_id);
    $("model-active-name").textContent = resolveProviderDisplayName(mdl.active_provider_id);
    $("model-stream-info").textContent = mdl.stream_native_video !== false
      ? `流式加速 · ${mdl.understanding_timeout_s || 60}s 保护`
      : `常规模式 · ${mdl.understanding_timeout_s || 60}s 保护`;

    // 7. Usage & Share Summary Card
    const usage = st.usage || {};
    const watches = Number(usage.watches || 0);
    const watchLimit = Math.max(1, Number(usage.daily_watch_limit || 20));
    const shares = Number(usage.shares || 0);
    const shareLimit = Number(usage.daily_share_limit ?? 2);

    $("usage-date").textContent = usage.date ? `${usage.date} 统计` : "今日统计";
    $("usage-watches-text").textContent = `${watches} / ${watchLimit}`;
    $("usage-watches-bar").style.width = `${Math.min(100, Math.round((watches / watchLimit) * 100))}%`;

    $("usage-shares-text").textContent = shareLimit > 0 ? `${shares} / ${shareLimit}` : `${shares}（已关主动）`;
    $("usage-shares-bar").style.width = shareLimit > 0
      ? `${Math.min(100, Math.round((shares / shareLimit) * 100))}%`
      : "0%";

    const summary = st.config_summary || {};
    const chips = [
      `QQ：${labelShareMode(summary.qq_share_mode)}`,
      `抖音：${labelShareMode(summary.douyin_share_mode)}`,
      `B站：${labelShareMode(summary.bilibili_share_mode)}`,
      summary.auto_browse_enabled ? "定时刷片：开启" : "定时刷片：关闭",
    ];
    $("share-mode-summary").innerHTML = chips.map((c) => `<span class="chip">${escapeHtml(c)}</span>`).join("");
  }

  function renderBreakers() {
    const list = Array.isArray(state.status?.breakers) ? state.status.breakers : [];
    const banner = $("breakers-banner");
    const ul = $("breakers-list");

    if (state.breakerTickTimer) {
      window.clearInterval(state.breakerTickTimer);
      state.breakerTickTimer = null;
    }

    if (list.length === 0) {
      banner.hidden = true;
      ul.innerHTML = "";
      return;
    }

    const paint = () => {
      ul.innerHTML = list.map((b) => {
        const keyLower = String(b.key || "").toLowerCase();
        const keyLabel = keyLower.includes("bili")
          ? "哔哩哔哩"
          : ((keyLower.includes("douyin") || keyLower.includes("browser")) ? "抖音" : "视频通道");
        const reason = b.reason || "触发临时频控保护";
        const rem = formatCountdown(b.remaining_s);
        return `<li><strong>${escapeHtml(keyLabel)}</strong>：${escapeHtml(reason)}（约 ${escapeHtml(rem)} 后自动恢复）</li>`;
      }).join("");
    };

    banner.hidden = false;
    paint();
    state.breakerTickTimer = window.setInterval(() => {
      let anyLeft = false;
      for (const b of list) {
        if (Number(b.remaining_s) > 0) {
          b.remaining_s = Math.max(0, Number(b.remaining_s) - 1);
          if (b.remaining_s > 0) anyLeft = true;
        }
      }
      paint();
      if (!anyLeft) {
        window.clearInterval(state.breakerTickTimer);
        state.breakerTickTimer = null;
      }
    }, 1000);
  }

  /* ========================================================================
     9. Render: Guided 3-Step Wizard
     ======================================================================== */

  function renderWizard() {
    const st = state.status || {};
    const cl = st.checklist || {};
    const dy = st.accounts?.douyin || {};
    const bili = st.accounts?.bilibili || {};
    const dyPlat = st.platforms?.douyin || {};
    const biliPlat = st.platforms?.bilibili || {};

    // Stepper completed flags
    $("step-pill-1").classList.toggle("is-completed", Boolean(cl.account_ready));
    $("step-pill-2").classList.toggle("is-completed", Boolean(cl.model_ready && cl.friend_ready));
    $("step-pill-3").classList.toggle("is-completed", Boolean(cl.share_ready));

    // Step 1 Douyin card
    const dyState = $("wiz-dy-state");
    dyState.className = `status-pill ${dy.logged_in ? "pill-success" : "pill-neutral"}`;
    dyState.textContent = dy.logged_in ? "已连接" : "未连接";
    renderAvatar($("wiz-dy-avatar"), dy.avatar, dy.nickname || "抖");
    $("wiz-dy-name").textContent = dy.logged_in ? (dy.nickname || "抖音已登录账号") : "暂未登录抖音";
    $("wiz-dy-desc").textContent = dy.logged_in
      ? (dy.status_text || "账号在线，可以刷抖音、看视频和收发私信")
      : "请用专用小号扫码并与自己互关，保护主号且私信更稳定";
    $("btn-wiz-dy-qr").textContent = dy.logged_in ? "重新扫码" : "用抖音扫码登录";
    $("btn-wiz-dy-logout").hidden = !dy.logged_in;

    // Step 1 Bilibili card
    const biliState = $("wiz-bili-state");
    biliState.className = `status-pill ${bili.logged_in ? "pill-success" : "pill-neutral"}`;
    biliState.textContent = bili.logged_in ? "已连接" : "未连接";
    renderAvatar($("wiz-bili-avatar"), bili.avatar, bili.nickname || "B");
    $("wiz-bili-name").textContent = bili.logged_in ? (bili.nickname || "B站已登录账号") : "暂未登录 B 站";
    const wizLvl = $("wiz-bili-level");
    if (bili.logged_in && Number(bili.level) > 0) {
      wizLvl.textContent = `LV${Number(bili.level)}`;
      wizLvl.hidden = false;
    } else {
      wizLvl.hidden = true;
    }
    $("wiz-bili-desc").textContent = bili.logged_in
      ? (bili.status_text || "免浏览器直连已就绪，字幕、弹幕和私信全部可用")
      : "纯直连免浏览器，扫码后即可读取完整字幕并开启 B 站私信";
    $("btn-wiz-bili-qr").textContent = bili.logged_in ? "重新扫码" : "用哔哩哔哩扫码登录";
    $("btn-wiz-bili-logout").hidden = !bili.logged_in;

    // Step 2 DM Toggles
    $("toggle-wiz-dy-dm").checked = Boolean(dyPlat.enabled);
    $("toggle-wiz-bili-dm").checked = Boolean(biliPlat.enabled);

    renderProviderCards();
    renderFriendPanels();
    syncWizardStep3FromConfig();
  }

  function renderProviderCards() {
    const grid = $("provider-cards-grid");
    if (!grid) return;

    const currentVisionId = String(
      getNested(state.config, "understanding.vision_provider_id", state.status?.model?.vision_provider_id || "")
    );
    const activeId = String(state.status?.model?.active_provider_id || "");
    const providers = state.providers.chat_providers || [];

    const cards = [];

    // Auto-follow card
    const isAutoSelected = !currentVisionId;
    cards.push(`
      <button type="button" class="provider-card ${isAutoSelected ? "is-selected" : ""}" data-provider-id="">
        <div class="provider-card-head">
          <span class="provider-title">自动跟随当前聊天大脑</span>
          ${isAutoSelected ? `<span class="provider-check">✓</span>` : ""}
        </div>
        <div class="provider-badges">
          <span class="badge-active">省心默认</span>
        </div>
        <span class="muted-text text-xs">当前自动使用：${escapeHtml(resolveProviderDisplayName(activeId) || "系统默认模型")}</span>
      </button>
    `);

    for (const p of providers) {
      const selected = currentVisionId === p.id;
      const mods = (Array.isArray(p.modalities) ? p.modalities : [])
        .map(labelModality)
        .filter(Boolean);
      const uniqueMods = [...new Set(mods)];
      const title = p.model || p.id || "未命名模型";
      const subLabel = p.type ? `${p.type} 线路` : "可用对话模型";

      cards.push(`
        <button type="button" class="provider-card ${selected ? "is-selected" : ""}" data-provider-id="${escapeHtml(p.id)}">
          <div class="provider-card-head">
            <span class="provider-title">${escapeHtml(title)}</span>
            ${selected ? `<span class="provider-check">✓</span>` : ""}
          </div>
          <div class="provider-badges">
            ${p.recommended ? `<span class="badge-rec">推荐看视频</span>` : ""}
            ${p.is_active ? `<span class="badge-active">当前对话中</span>` : ""}
            ${uniqueMods.map((m) => `<span class="badge-mod">${escapeHtml(m)}</span>`).join("")}
          </div>
          <span class="muted-text text-xs">${escapeHtml(subLabel)}</span>
        </button>
      `);
    }

    grid.innerHTML = cards.join("");
  }

  function renderFriendPanels() {
    // Companion targets strip
    const targetsBar = $("companion-targets-bar");
    const targets = state.friends.companion_targets || [];
    if (targets.length > 0) {
      targetsBar.hidden = false;
      targetsBar.innerHTML = `<strong>已配对的陪伴对象：</strong>` + targets
        .map((t) => {
          const rawLabel = String(t.label || t.id || "").trim();
          const hasPrefix = /^(QQ|抖音|B站|哔哩哔哩)\s*[·•\-:：]/.test(rawLabel);
          const chipText = hasPrefix ? rawLabel : `${labelPlatform(t.platform)} · ${rawLabel}`;
          return `<span class="chip">${escapeHtml(chipText)}</span>`;
        })
        .join("");
    } else {
      targetsBar.hidden = true;
    }

    // Douyin friends
    $("wiz-dy-selected-hint").textContent = state.selectedDyFriend
      ? `已选：${state.selectedDyFriend}`
      : "尚未指定";
    const dyList = $("friends-list-douyin");
    const dyFriends = state.friends.douyin || [];
    if (dyFriends.length === 0) {
      dyList.innerHTML = `<div class="muted-text text-xs">暂无最近私信好友（先扫码登录，或直接在下方输入互关好友抖音昵称）</div>`;
    } else {
      dyList.innerHTML = dyFriends.map((f) => {
        const name = f.nickname || f.id || "好友";
        const selected = state.selectedDyFriend && state.selectedDyFriend === name;
        return `
          <button type="button" class="friend-card ${selected ? "is-selected" : ""}" data-pick-platform="douyin" data-friend-id="${escapeHtml(f.id || name)}" data-friend-name="${escapeHtml(name)}">
            <span class="avatar avatar-sm avatar-douyin" data-avatar-url="${escapeHtml(safeHttpUrl(f.avatar))}" data-avatar-letter="${escapeHtml(name.slice(0, 1))}">${escapeHtml(name.slice(0, 1))}</span>
            <span class="friend-info">
              <span class="friend-name">${escapeHtml(name)}</span>
              ${f.subtitle ? `<span class="friend-sub">${escapeHtml(f.subtitle)}</span>` : ""}
            </span>
            ${selected ? `<span class="provider-check">✓</span>` : ""}
          </button>
        `;
      }).join("");
      hydrateListAvatars(dyList);
    }

    // Bilibili friends
    $("wiz-bili-selected-hint").textContent = state.selectedBiliUid
      ? `已选：${state.selectedBiliName || state.selectedBiliUid}`
      : "尚未指定";
    const biliList = $("friends-list-bilibili");
    const biliFriends = state.friends.bilibili || [];
    if (biliFriends.length === 0) {
      biliList.innerHTML = `<div class="muted-text text-xs">暂无最近私信好友（先扫码登录 B 站，或在下方输入对方空间数字编号）</div>`;
    } else {
      biliList.innerHTML = biliFriends.map((f) => {
        const fid = String(f.id || "");
        const name = f.nickname || fid || "B站好友";
        const selected = state.selectedBiliUid && state.selectedBiliUid === fid;
        return `
          <button type="button" class="friend-card ${selected ? "is-selected" : ""}" data-pick-platform="bilibili" data-friend-id="${escapeHtml(fid)}" data-friend-name="${escapeHtml(name)}">
            <span class="avatar avatar-sm avatar-bilibili" data-avatar-url="${escapeHtml(safeHttpUrl(f.avatar))}" data-avatar-letter="${escapeHtml(name.slice(0, 1))}">${escapeHtml(name.slice(0, 1))}</span>
            <span class="friend-info">
              <span class="friend-name">${escapeHtml(name)}</span>
              ${f.subtitle ? `<span class="friend-sub">${escapeHtml(f.subtitle)}</span>` : ""}
            </span>
            ${selected ? `<span class="provider-check">✓</span>` : ""}
          </button>
        `;
      }).join("");
      hydrateListAvatars(biliList);
    }
  }

  function hydrateListAvatars(rootEl) {
    rootEl.querySelectorAll("[data-avatar-url]").forEach((el) => {
      const url = el.getAttribute("data-avatar-url");
      const letter = el.getAttribute("data-avatar-letter") || "?";
      if (url) renderAvatar(el, url, letter);
    });
  }

  function syncWizardStep3FromConfig() {
    const qqMode = getNested(state.config, "proactive.qq_share_mode", state.status?.config_summary?.qq_share_mode || "message_only");
    const dyMode = getNested(state.config, "proactive.douyin_share_mode", state.status?.config_summary?.douyin_share_mode || "off");
    const biliMode = getNested(state.config, "proactive.bilibili_share_mode", state.status?.config_summary?.bilibili_share_mode || "off");
    const autoBrowse = Boolean(getNested(state.config, "proactive.auto_browse_enabled", state.status?.config_summary?.auto_browse_enabled || false));

    $("wiz-mode-qq").value = qqMode;
    $("wiz-mode-douyin").value = dyMode;
    $("wiz-mode-bilibili").value = biliMode;

    // Infer matching preset highlight if user hasn't clicked a custom one
    let matched = state.selectedPreset;
    if (autoBrowse) matched = "full_auto";
    else if (dyMode === "off" && biliMode === "off" && qqMode === "message_only") matched = "qq_watch_only";
    else if (dyMode === "card_only" && biliMode === "card_only" && qqMode === "message_only") matched = "card_dm_chat_qq";
    else if (dyMode === "card_and_message" && biliMode === "card_and_message" && qqMode === "off") matched = "dual_dm_companion";

    document.querySelectorAll(".preset-card").forEach((card) => {
      card.classList.toggle("is-selected", card.dataset.preset === matched);
    });
  }

  /* ========================================================================
     10. Render: Watch Result Card & History Wall
     ======================================================================== */

  function renderWatchResultHtml(data) {
    const plat = data.platform === "douyin" ? "douyin" : "bilibili";
    const tagCls = plat === "douyin" ? "tag-douyin" : "tag-bilibili";
    const dur = formatDuration(data.duration_s);
    const modeLabel = labelWatchMode(data.mode_used);
    const confLabel = labelConfidence(data.confidence);
    const elapsed = Number(data.elapsed_s) > 0 ? `${Number(data.elapsed_s).toFixed(1)}s` : "";
    const shareHref = safeHttpUrl(data.share_url);

    const visualList = Array.isArray(data.visual_highlights) ? data.visual_highlights.filter(Boolean) : [];
    const spokenList = Array.isArray(data.spoken_points) ? data.spoken_points.filter(Boolean) : [];
    const comments = Array.isArray(data.notable_comments) ? data.notable_comments.filter(Boolean) : [];
    const moodText = typeof data.mood_and_bgm === "string"
      ? data.mood_and_bgm.trim()
      : (Array.isArray(data.mood_and_bgm) ? data.mood_and_bgm.filter(Boolean).join(" · ") : "");

    return `
      <div class="result-card">
        <div class="result-header">
          <div>
            <span class="platform-tag ${tagCls}">${escapeHtml(labelPlatform(plat))}</span>
            <h4 class="result-title">${escapeHtml(data.title || "已解析的视频作品")}</h4>
            <div class="result-meta">
              ${data.author ? `<span>作者：${escapeHtml(data.author)}</span>` : ""}
              ${dur ? `<span>时长：${escapeHtml(dur)}</span>` : ""}
              <span>方式：${escapeHtml(modeLabel)}</span>
              ${confLabel ? `<span>${escapeHtml(confLabel)}</span>` : ""}
              ${elapsed ? `<span class="tabular">耗时 ${escapeHtml(elapsed)}</span>` : ""}
            </div>
          </div>
          ${shareHref ? `<a class="btn btn-secondary btn-xs" href="${escapeHtml(shareHref)}" target="_blank" rel="noopener noreferrer">打开原视频 ↗</a>` : ""}
        </div>

        <div class="result-summary-box">
          <strong>看懂总结：</strong>${escapeHtml(data.summary || "已完成画面与内容解析。")}
        </div>

        <div class="result-sections">
          ${visualList.length > 0 ? `
            <div class="result-block">
              <h5>画面亮点</h5>
              <ul class="result-list">
                ${visualList.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}
              </ul>
            </div>
          ` : ""}

          ${spokenList.length > 0 ? `
            <div class="result-block">
              <h5>口播 / 字幕重点</h5>
              <ul class="result-list">
                ${spokenList.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}
              </ul>
            </div>
          ` : ""}

          ${moodText ? `
            <div class="result-block">
              <h5>氛围与配乐</h5>
              <p class="text-sm">${escapeHtml(moodText)}</p>
            </div>
          ` : ""}

          ${comments.length > 0 ? `
            <div class="result-block">
              <h5>热评精选</h5>
              <div class="comment-bubbles">
                ${comments.map((c) => `<div class="comment-bubble">${escapeHtml(c)}</div>`).join("")}
              </div>
            </div>
          ` : ""}
        </div>
      </div>
    `;
  }

  function renderHistory() {
    const container = $("history-list");
    if (!container) return;

    const q = state.historyQuery.trim().toLowerCase();
    const filtered = state.history.filter((item) => {
      if (!q) return true;
      const hay = `${item.title || ""} ${item.author || ""} ${item.summary || ""}`.toLowerCase();
      return hay.includes(q);
    });

    if (filtered.length === 0) {
      container.innerHTML = `<div class="empty-state">${q ? "没有找到匹配的视频记录，换个关键词试试吧" : "暂时还没有观看记录，在上方粘贴一条抖音或 B 站链接试试看吧"}</div>`;
      return;
    }

    container.innerHTML = filtered.map((item) => {
      const plat = item.platform === "douyin" ? "douyin" : "bilibili";
      const tagCls = plat === "douyin" ? "tag-douyin" : "tag-bilibili";
      const stBadge = labelHistoryState(item.state);
      const href = safeHttpUrl(item.share_url);
      const timeText = formatRelativeTime(item.updated_at);

      return `
        <article class="history-item">
          <div class="history-item-top">
            <span class="platform-tag ${tagCls}">${escapeHtml(labelPlatform(plat))}</span>
            <span class="status-pill ${stBadge.cls}">${escapeHtml(stBadge.text)}</span>
          </div>
          <div class="history-item-title">${escapeHtml(item.title || "未命名作品")}</div>
          <div class="muted-text text-xs">
            ${item.author ? `作者：${escapeHtml(item.author)} · ` : ""}${escapeHtml(labelWatchMode(item.mode_used))}
          </div>
          <p class="history-item-summary">${escapeHtml(item.summary || "暂无摘要")}</p>
          <div class="history-item-foot">
            <span>${escapeHtml(timeText)}</span>
            <span class="history-item-actions">
              ${href ? `<button type="button" class="btn btn-ghost btn-xs" data-rewatch-url="${escapeHtml(href)}">再次试看</button>` : ""}
              ${href ? `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">原链接 ↗</a>` : ""}
            </span>
          </div>
        </article>
      `;
    }).join("");
  }

  /* ========================================================================
     11. Render & Save: Settings Form
     ======================================================================== */

  function setSettingsDirty(dirty) {
    state.settingsDirty = Boolean(dirty);
    $("settings-dirty-dot").hidden = !dirty;
    $("settings-dirty-text").textContent = dirty ? "有尚未保存的改动" : "所有设置已与插件同步";
    $("btn-settings-reset").disabled = !dirty;
  }

  function populateSettingsForm(cfg) {
    if (!cfg) return;
    const form = $("settings-form");
    if (!form) return;

    form.querySelectorAll("[data-cfg]").forEach((el) => {
      const path = el.dataset.cfg;
      const val = getNested(cfg, path, undefined);
      if (el.type === "checkbox") {
        el.checked = Boolean(val);
      } else if (el.dataset.type === "list") {
        el.value = Array.isArray(val) ? val.join(", ") : String(val || "");
      } else if (val !== undefined && val !== null) {
        el.value = String(val);
      } else {
        el.value = "";
      }
    });

    const browsePlatforms = getNested(cfg, "proactive.browse_platforms", ["douyin", "bilibili"]);
    const platSet = new Set(Array.isArray(browsePlatforms) ? browsePlatforms : []);
    $("cfg-browse-douyin").checked = platSet.has("douyin");
    $("cfg-browse-bilibili").checked = platSet.has("bilibili");

    setSettingsDirty(false);
  }

  function collectSettingsPayload() {
    const form = $("settings-form");
    const payload = {};

    form.querySelectorAll("[data-cfg]").forEach((el) => {
      const path = el.dataset.cfg;
      let value;
      if (el.type === "checkbox") {
        value = el.checked;
      } else if (el.dataset.type === "int") {
        const parsed = parseInt(el.value, 10);
        if (!Number.isFinite(parsed)) return;
        value = parsed;
      } else if (el.dataset.type === "float") {
        const parsed = parseFloat(el.value);
        if (!Number.isFinite(parsed)) return;
        value = parsed;
      } else if (el.dataset.type === "list") {
        value = parseListText(el.value);
      } else {
        value = el.value.trim();
      }
      setNested(payload, path, value);
    });

    const browsePlatforms = [];
    if ($("cfg-browse-douyin").checked) browsePlatforms.push("douyin");
    if ($("cfg-browse-bilibili").checked) browsePlatforms.push("bilibili");
    setNested(payload, "proactive.browse_platforms", browsePlatforms.length > 0 ? browsePlatforms : ["douyin", "bilibili"]);

    return payload;
  }

  /* ========================================================================
     12. QR Login Modal (Douyin + Bilibili Unified Lifecycle)
     ======================================================================== */

  function clearQrTimers() {
    if (state.qr.pollTimer) {
      window.clearTimeout(state.qr.pollTimer);
      state.qr.pollTimer = null;
    }
    if (state.qr.countdownTimer) {
      window.clearInterval(state.qr.countdownTimer);
      state.qr.countdownTimer = null;
    }
  }

  function setQrStatus(text, dotState = "waiting") {
    $("qr-status-text").textContent = text;
    const dot = $("qr-status-dot");
    dot.className = "pulse-dot";
    if (dotState === "success") dot.classList.add("is-success");
    else if (dotState === "warning") dot.classList.add("is-warning");
    else if (dotState === "danger") dot.classList.add("is-danger");
  }

  function openQrModal(platform) {
    const isDy = platform === "douyin";
    clearQrTimers();
    state.qr.open = true;
    state.qr.platform = isDy ? "douyin" : "bilibili";
    state.qr.autoRefreshCount = 0;
    state.qr.runToken += 1;

    const tag = $("qr-platform-tag");
    tag.className = `platform-tag ${isDy ? "tag-douyin" : "tag-bilibili"}`;
    tag.textContent = isDy ? "抖音" : "哔哩哔哩";
    $("qr-modal-title").textContent = isDy ? "抖音扫码登录" : "哔哩哔哩扫码登录";
    $("qr-guide-text").textContent = isDy
      ? "打开手机抖音 App（建议使用专用小号）→ 扫一扫下方二维码并在手机上确认登录"
      : "打开手机哔哩哔哩 App → 点击右上角扫一扫 → 扫描下方二维码并确认登录";

    // Emergency import accordion ONLY shown for Douyin, always collapsed by default
    const emDetails = $("qr-emergency-details");
    emDetails.hidden = !isDy;
    emDetails.open = false;
    $("qr-emergency-input").value = "";

    $("qr-modal").hidden = false;
    startQrSession(false);
  }

  function closeQrModal() {
    state.qr.open = false;
    state.qr.runToken += 1;
    clearQrTimers();
    $("qr-modal").hidden = true;
  }

  async function startQrSession(isAutoRefresh) {
    clearQrTimers();
    const token = ++state.qr.runToken;
    const platform = state.qr.platform;

    $("qr-loading").hidden = false;
    $("qr-image-frame").hidden = true;
    $("qr-overlay").hidden = true;
    $("qr-countdown-wrap").hidden = true;
    setQrStatus(isAutoRefresh ? "二维码已过期，正在自动刷新…" : "正在生成二维码…", "waiting");

    const startEp = platform === "douyin" ? "auth/douyin/qr/start" : "auth/bilibili/qr/start";
    const startTimeout = platform === "douyin" ? 45000 : 20000;

    try {
      const res = await apiPost(startEp, {}, startTimeout);
      if (!state.qr.open || state.qr.runToken !== token) return;

      if (res?.status === "logged_in") {
        $("qr-loading").hidden = true;
        setQrStatus("检测到账号已登录，正在同步信息…", "success");
        showToast(`${labelPlatform(platform)}账号已处于登录状态`, "success");
        await refreshAll(true);
        if (state.activeTab === "wizard") loadFriends();
        window.setTimeout(() => {
          if (state.qr.runToken === token) closeQrModal();
        }, 900);
        return;
      }

      if (res?.status === "captcha") {
        $("qr-loading").hidden = true;
        setQrStatus(res.message || "触发了安全验证，建议稍后重试或展开下方应急导入", "warning");
        return;
      }

      const qrSrc = safeQrDataUri(res?.qr_data_uri);
      if (!qrSrc) {
        throw new Error(res?.message || "未获取到有效的二维码图片，请稍后重试");
      }

      state.qr.sessionId = String(res.session_id || "");
      state.qr.totalSeconds = Math.max(30, Number(res.expires_in_s || 180));
      state.qr.expiresAt = Date.now() + state.qr.totalSeconds * 1000;

      $("qr-image").src = qrSrc;
      $("qr-loading").hidden = true;
      $("qr-image-frame").hidden = false;
      $("qr-overlay").hidden = true;
      $("qr-countdown-wrap").hidden = false;

      setQrStatus(res.message || "等待手机扫码…", "waiting");
      startQrCountdown(token);
      scheduleQrPoll(token);
    } catch (err) {
      if (!state.qr.open || state.qr.runToken !== token) return;
      $("qr-loading").hidden = true;
      setQrStatus(err.message || "生成二维码失败，请点击下方重试", "danger");
    }
  }

  function startQrCountdown(token) {
    const update = () => {
      if (!state.qr.open || state.qr.runToken !== token) return;
      const remainSec = Math.max(0, Math.ceil((state.qr.expiresAt - Date.now()) / 1000));
      const pct = Math.max(0, Math.min(100, (remainSec / state.qr.totalSeconds) * 100));
      $("qr-countdown-bar").style.width = `${pct}%`;
      $("qr-countdown-text").textContent = remainSec > 0 ? `剩余 ${remainSec} 秒` : "二维码已过期";
      if (remainSec <= 0) {
        handleQrExpired(token);
      }
    };
    update();
    state.qr.countdownTimer = window.setInterval(update, 1000);
  }

  function handleQrExpired(token) {
    if (!state.qr.open || state.qr.runToken !== token) return;
    clearQrTimers();
    if (state.qr.autoRefreshCount < 2) {
      state.qr.autoRefreshCount += 1;
      startQrSession(true);
    } else {
      $("qr-overlay-text").textContent = "二维码已过期";
      $("qr-overlay").hidden = false;
      setQrStatus("二维码已过期，点击刷新重新获取", "warning");
    }
  }

  function scheduleQrPoll(token) {
    state.qr.pollTimer = window.setTimeout(() => pollQrOnce(token), 2000);
  }

  async function pollQrOnce(token) {
    if (!state.qr.open || state.qr.runToken !== token) return;
    const platform = state.qr.platform;
    const pollEp = platform === "douyin" ? "auth/douyin/qr/poll" : "auth/bilibili/qr/poll";

    try {
      const res = await apiGet(pollEp, { session_id: state.qr.sessionId }, 15000);
      if (!state.qr.open || state.qr.runToken !== token) return;

      const st = String(res?.status || "waiting");
      if (st === "logged_in") {
        clearQrTimers();
        const nick = res?.account?.nickname ? `（${res.account.nickname}）` : "";
        setQrStatus(`登录成功${nick}！正在同步账号信息…`, "success");
        showToast(`${labelPlatform(platform)}登录成功${nick}`, "success");
        await refreshAll(true);
        loadFriends();
        window.setTimeout(() => {
          if (state.qr.runToken === token) closeQrModal();
        }, 1000);
        return;
      }

      if (st === "scanned") {
        setQrStatus(res?.message || "已扫码！请在手机上点击确认登录", "warning");
        scheduleQrPoll(token);
        return;
      }

      if (st === "expired") {
        handleQrExpired(token);
        return;
      }

      if (st === "captcha") {
        clearQrTimers();
        $("qr-overlay-text").textContent = "触发安全验证";
        $("qr-overlay").hidden = false;
        setQrStatus(res?.message || "触发了平台安全验证，请稍后再试或使用下方应急导入", "warning");
        return;
      }

      if (st === "error") {
        clearQrTimers();
        setQrStatus(res?.message || "扫码状态检查遇到错误，请刷新重试", "danger");
        return;
      }

      // still waiting
      if (res?.message) setQrStatus(res.message, "waiting");
      scheduleQrPoll(token);
    } catch (_err) {
      if (!state.qr.open || state.qr.runToken !== token) return;
      // Soft retry on transient poll hiccup while QR is still valid
      if (Date.now() < state.qr.expiresAt) {
        scheduleQrPoll(token);
      } else {
        handleQrExpired(token);
      }
    }
  }

  /* ========================================================================
     13. Interactive Actions (Logout, Toggle DM, Select Model/Friend, Presets, Watch)
     ======================================================================== */

  async function handleLogout(platform) {
    const label = labelPlatform(platform);
    const ok = await askConfirm(
      `退出${label}账号`,
      `确定要退出当前的${label}登录状态吗？退出后私信将暂停，随时可以重新扫码登录。`,
      "确认退出"
    );
    if (!ok) return;

    try {
      await apiPost(platform === "douyin" ? "auth/douyin/logout" : "auth/bilibili/logout", {});
      showToast(`已退出${label}账号`, "info");
      await refreshAll(true);
      if (state.friendsLoaded) loadFriends();
    } catch (err) {
      showToast(err.message || "退出失败，请重试", "error");
    }
  }

  async function handleEmergencyImport(textareaEl, btnEl) {
    const raw = String(textareaEl.value || "").trim();
    if (!raw) {
      showToast("请先粘贴浏览器登录凭证", "warning");
      return;
    }
    btnEl.disabled = true;
    const orig = btnEl.textContent;
    btnEl.textContent = "正在验证…";
    try {
      const res = await apiPost("auth/douyin/cookie", { raw_cookie: raw }, 30000);
      if (!res || res.ok === false) {
        showToast(res?.message || "未能核验有效登录状态，请确认粘贴内容完整", "warning");
        return;
      }
      textareaEl.value = "";
      showToast(res.message || "抖音账号导入成功", "success");
      if (state.qr.open) closeQrModal();
      await refreshAll(true);
      loadFriends();
    } catch (err) {
      showToast(err.message || "导入未通过，请核对粘贴内容是否完整", "error");
    } finally {
      btnEl.disabled = false;
      btnEl.textContent = orig;
    }
  }

  async function handleToggleDm(platform, enable, checkboxEl) {
    const payload = { platform, enable: Boolean(enable) };
    if (platform === "douyin" && state.selectedDyFriend) {
      payload.watched_friend = state.selectedDyFriend;
    }
    if (platform === "bilibili" && state.selectedBiliUid) {
      payload.watched_uid = state.selectedBiliUid;
    }

    if (checkboxEl) checkboxEl.disabled = true;
    try {
      const res = await apiPost("platform/toggle", payload, 30000);
      showToast(res?.message || `${labelPlatform(platform)}私信已${enable ? "开启" : "关闭"}`, "success");
      await refreshAll(true);
    } catch (err) {
      if (checkboxEl) checkboxEl.checked = !enable;
      showToast(err.message || `切换${labelPlatform(platform)}私信失败`, "error");
    } finally {
      if (checkboxEl) checkboxEl.disabled = false;
    }
  }

  async function handleSelectProvider(providerId) {
    try {
      const res = await apiPost("config", {
        understanding: { vision_provider_id: providerId },
      });
      if (res?.config) {
        state.config = normalizeConfigShape(res.config);
        if (!state.settingsDirty) {
          state.configSnapshot = deepClone(state.config);
          populateSettingsForm(state.config);
        }
      } else {
        setNested(state.config, "understanding.vision_provider_id", providerId);
      }
      renderProviderCards();
      await refreshAll(true);
      showToast(`已切换视频大脑为：${resolveProviderDisplayName(providerId)}`, "success");
    } catch (err) {
      showToast(err.message || "切换视频大脑失败", "error");
    }
  }

  async function handleSelectFriend(platform, friendId, friendName) {
    try {
      let patch;
      if (platform === "douyin") {
        const name = String(friendName || friendId || "").trim();
        if (!name) return;
        state.selectedDyFriend = name;
        const existing = getNested(state.config, "douyin_dm.watched_conversations", []);
        const nextList = [name, ...(Array.isArray(existing) ? existing.filter((x) => x !== name) : [])];
        patch = {
          proactive: { douyin_target_friend_name: name },
          douyin_dm: { watched_conversations: nextList },
        };
      } else {
        const uid = String(friendId || "").trim();
        const name = String(friendName || "").trim();
        if (!uid) return;
        state.selectedBiliUid = uid;
        if (name) state.selectedBiliName = name;
        const existing = getNested(state.config, "bilibili_dm.watched_uids", []);
        const nextList = [uid, ...(Array.isArray(existing) ? existing.filter((x) => String(x) !== uid) : [])];
        patch = {
          proactive: {
            bilibili_target_uid: uid,
            ...(name ? { bilibili_target_name: name } : {}),
          },
          bilibili_dm: { watched_uids: nextList },
        };
      }

      const res = await apiPost("config", patch);
      if (res?.config) {
        state.config = normalizeConfigShape(res.config);
        if (!state.settingsDirty) {
          state.configSnapshot = deepClone(state.config);
          populateSettingsForm(state.config);
        }
      }
      renderFriendPanels();
      await refreshAll(true);
      showToast(`已将「${friendName || friendId}」设为${labelPlatform(platform)}聊天好友`, "success");
    } catch (err) {
      showToast(err.message || "保存好友设置失败", "error");
    }
  }

  async function handleApplyPreset(presetId) {
    try {
      const res = await apiPost("preset", { preset: presetId });
      state.selectedPreset = presetId;
      if (res?.config) {
        state.config = normalizeConfigShape(res.config);
        if (!state.settingsDirty) {
          state.configSnapshot = deepClone(state.config);
          populateSettingsForm(state.config);
        }
      }
      syncWizardStep3FromConfig();
      const fb = $("preset-feedback");
      fb.textContent = res?.summary || "已套用该分享场景并自动保存。";
      fb.hidden = false;
      await refreshAll(true);
      showToast("分享场景已生效", "success");
    } catch (err) {
      showToast(err.message || "应用预设失败", "error");
    }
  }

  async function handleSaveWizardChannels() {
    const patch = {
      proactive: {
        qq_share_mode: $("wiz-mode-qq").value,
        douyin_share_mode: $("wiz-mode-douyin").value,
        bilibili_share_mode: $("wiz-mode-bilibili").value,
      },
    };
    try {
      const res = await apiPost("config", patch);
      state.selectedPreset = "";
      if (res?.config) {
        state.config = normalizeConfigShape(res.config);
        if (!state.settingsDirty) {
          state.configSnapshot = deepClone(state.config);
          populateSettingsForm(state.config);
        }
      }
      syncWizardStep3FromConfig();
      await refreshAll(true);
      showToast("三通道分享组合已保存", "success");
    } catch (err) {
      showToast(err.message || "保存分享组合失败", "error");
    }
  }

  async function runWatchRequest({ url, depth, mountEl, loadingEl, triggerBtn }) {
    const trimmed = String(url || "").trim();
    if (!trimmed) {
      showToast("请先粘贴一条抖音或哔哩哔哩视频链接", "warning");
      return;
    }

    if (triggerBtn) triggerBtn.disabled = true;
    if (loadingEl) loadingEl.hidden = false;
    if (mountEl) {
      mountEl.hidden = false;
      if (!loadingEl) {
        mountEl.innerHTML = `<div class="loading-box"><span class="spinner" aria-hidden="true"></span><div><strong>正在观看并分析视频…</strong><p class="muted-text text-sm">请稍候 5～25 秒</p></div></div>`;
      } else {
        mountEl.innerHTML = "";
      }
    }

    try {
      const data = await apiPost("test/watch", { url: trimmed, depth: depth || "standard" }, 150000);
      if (loadingEl) loadingEl.hidden = true;
      if (mountEl) {
        mountEl.hidden = false;
        mountEl.innerHTML = renderWatchResultHtml(data || {});
      }
      showToast("已看懂这条视频！", "success");
      refreshAll(true);
      if (state.activeTab === "sandbox") loadHistory(true);
    } catch (err) {
      if (loadingEl) loadingEl.hidden = true;
      if (mountEl) {
        mountEl.hidden = false;
        mountEl.innerHTML = `<div class="alert-card alert-warning"><div class="alert-card-body"><strong>暂时未能看懂这条视频</strong><p class="text-sm" style="margin-top:4px">${escapeHtml(err.message || "请检查链接是否有效或稍后再试")}</p></div></div>`;
      }
      showToast(err.message || "试看失败", "error");
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  async function handleSelfTest() {
    const btn = $("btn-run-selftest");
    const panel = $("selftest-panel");
    const checksWrap = $("selftest-checks");
    const summaryEl = $("selftest-summary");

    btn.disabled = true;
    const orig = btn.textContent;
    btn.textContent = "自检进行中…";
    panel.hidden = false;
    summaryEl.textContent = "正在逐项检查双平台与视频大脑…";
    checksWrap.innerHTML = `<div class="muted-text text-sm">请稍候几秒…</div>`;

    try {
      const res = await apiPost("test/selftest", {}, 60000);
      summaryEl.textContent = res?.summary_text || "全链路自检完成";
      const checks = Array.isArray(res?.checks) ? res.checks : [];
      if (checks.length === 0) {
        checksWrap.innerHTML = `<div class="muted-text text-sm">暂无详细检查项</div>`;
      } else {
        checksWrap.innerHTML = checks.map((c) => {
          const ok = Boolean(c.ok);
          const lat = Number.isFinite(Number(c.latency_ms)) ? `${Math.round(Number(c.latency_ms))}ms` : "";
          return `
            <div class="selftest-item">
              <div class="selftest-item-left">
                <span class="check-mark ${ok ? "ok" : "fail"}">${ok ? "✓" : "!"}</span>
                <div>
                  <div class="selftest-name">${escapeHtml(c.name || "检查项")}</div>
                  <div class="selftest-detail">${escapeHtml(c.detail || (ok ? "正常" : "异常"))}</div>
                </div>
              </div>
              ${lat ? `<span class="latency-pill tabular">${escapeHtml(lat)}</span>` : ""}
            </div>
          `;
        }).join("");
      }
      showToast("自检完成", "success");
    } catch (err) {
      summaryEl.textContent = "自检未完成";
      checksWrap.innerHTML = `<div class="muted-text text-sm">${escapeHtml(err.message || "请稍后重试")}</div>`;
      showToast(err.message || "自检失败", "error");
    } finally {
      btn.disabled = false;
      btn.textContent = orig;
    }
  }

  async function handleResetBreakers() {
    try {
      await apiPost("breaker/reset", {});
      showToast("已解除冷却保护状态", "success");
      await refreshAll(true);
    } catch (err) {
      showToast(err.message || "解除冷却失败", "error");
    }
  }

  async function handleSaveSettings(ev) {
    ev.preventDefault();
    const saveBtn = $("btn-settings-save");
    saveBtn.disabled = true;
    const orig = saveBtn.textContent;
    saveBtn.textContent = "正在保存…";
    try {
      const payload = collectSettingsPayload();
      const res = await apiPost("config", payload);
      if (res?.config) {
        state.config = normalizeConfigShape(res.config);
      } else {
        state.config = normalizeConfigShape(Object.assign({}, state.config || {}, payload));
      }
      state.configSnapshot = deepClone(state.config);
      populateSettingsForm(state.config);
      syncSelectedFriendsFromConfig();
      await refreshAll(true);
      showToast("设置已保存并立即生效", "success");
    } catch (err) {
      showToast(err.message || "保存设置失败，请重试", "error");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = orig;
    }
  }

  /* ========================================================================
     14. Event Binding & Boot
     ======================================================================== */

  function bindEvents() {
    // Preview theme toggle (only visible in standalone mode)
    $("btn-preview-theme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      document.documentElement.style.colorScheme = next;
    });

    // Top tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Top refresh
    $("btn-refresh-all").addEventListener("click", () => refreshAll(false));

    // Overview hero CTA & quick actions
    $("btn-banner-cta").addEventListener("click", (ev) => {
      const action = ev.currentTarget.dataset.action || "wizard";
      switchTab(action);
    });
    $("btn-dy-login").addEventListener("click", () => openQrModal("douyin"));
    $("btn-bili-login").addEventListener("click", () => openQrModal("bilibili"));
    $("btn-dy-logout").addEventListener("click", () => handleLogout("douyin"));
    $("btn-bili-logout").addEventListener("click", () => handleLogout("bilibili"));

    $("toggle-overview-dy-dm").addEventListener("change", (ev) => {
      handleToggleDm("douyin", ev.target.checked, ev.target);
    });
    $("toggle-overview-bili-dm").addEventListener("change", (ev) => {
      handleToggleDm("bilibili", ev.target.checked, ev.target);
    });

    $("btn-goto-model").addEventListener("click", () => {
      switchTab("wizard");
      switchWizardStep(2);
    });
    $("btn-run-selftest").addEventListener("click", handleSelfTest);
    $("btn-close-selftest").addEventListener("click", () => {
      $("selftest-panel").hidden = true;
    });
    $("btn-reset-all-breakers").addEventListener("click", handleResetBreakers);
    $("btn-clear-breakers-quick").addEventListener("click", handleResetBreakers);
    $("btn-open-sandbox-quick").addEventListener("click", () => switchTab("sandbox"));

    // Wizard stepper & nav buttons
    document.querySelectorAll(".step-pill").forEach((pill) => {
      pill.addEventListener("click", () => switchWizardStep(pill.dataset.step));
    });
    document.querySelectorAll("[data-goto-step]").forEach((btn) => {
      btn.addEventListener("click", () => switchWizardStep(btn.dataset.gotoStep));
    });
    $("btn-wizard-finish").addEventListener("click", () => {
      switchTab("overview");
      refreshAll(true);
    });

    // Wizard Step 1 QR & emergency import
    $("btn-wiz-dy-qr").addEventListener("click", () => openQrModal("douyin"));
    $("btn-wiz-bili-qr").addEventListener("click", () => openQrModal("bilibili"));
    $("btn-wiz-dy-logout").addEventListener("click", () => handleLogout("douyin"));
    $("btn-wiz-bili-logout").addEventListener("click", () => handleLogout("bilibili"));
    $("btn-wiz-dy-emergency").addEventListener("click", () => {
      handleEmergencyImport($("wiz-dy-emergency-input"), $("btn-wiz-dy-emergency"));
    });

    // Wizard Step 2 providers & friends (event delegation)
    $("btn-reload-providers").addEventListener("click", async () => {
      try {
        const data = await apiGet("providers");
        state.providers.chat_providers = Array.isArray(data?.chat_providers) ? data.chat_providers : [];
        renderProviderCards();
        showToast("模型列表已刷新", "success", 1800);
      } catch (err) {
        showToast(err.message || "刷新模型列表失败", "error");
      }
    });
    $("provider-cards-grid").addEventListener("click", (ev) => {
      const card = ev.target.closest(".provider-card");
      if (!card) return;
      handleSelectProvider(card.dataset.providerId || "");
    });

    $("btn-reload-friends").addEventListener("click", () => loadFriends(true));
    $("panel-wizard").addEventListener("click", (ev) => {
      const fcard = ev.target.closest(".friend-card");
      if (!fcard) return;
      handleSelectFriend(fcard.dataset.pickPlatform, fcard.dataset.friendId, fcard.dataset.friendName);
    });

    $("btn-set-manual-dy").addEventListener("click", () => {
      const name = $("manual-dy-friend").value.trim();
      if (!name) {
        showToast("请先输入好友抖音昵称", "warning");
        return;
      }
      handleSelectFriend("douyin", name, name);
      $("manual-dy-friend").value = "";
    });

    $("btn-set-manual-bili").addEventListener("click", () => {
      const uid = $("manual-bili-uid").value.trim();
      const name = $("manual-bili-name").value.trim();
      if (!uid || !/^\d+$/.test(uid)) {
        showToast("请输入对方 B 站空间纯数字编号", "warning");
        return;
      }
      handleSelectFriend("bilibili", uid, name || uid);
      $("manual-bili-uid").value = "";
      $("manual-bili-name").value = "";
    });

    $("toggle-wiz-dy-dm").addEventListener("change", (ev) => {
      handleToggleDm("douyin", ev.target.checked, ev.target);
    });
    $("toggle-wiz-bili-dm").addEventListener("change", (ev) => {
      handleToggleDm("bilibili", ev.target.checked, ev.target);
    });

    // Wizard Step 3 presets, channels & quick watch
    $("preset-cards-grid").addEventListener("click", (ev) => {
      const card = ev.target.closest(".preset-card");
      if (!card) return;
      handleApplyPreset(card.dataset.preset);
    });
    $("btn-save-wiz-channels").addEventListener("click", handleSaveWizardChannels);
    $("btn-wiz-try-watch").addEventListener("click", () => {
      runWatchRequest({
        url: $("wiz-try-url").value,
        depth: "standard",
        mountEl: $("wiz-try-result"),
        loadingEl: null,
        triggerBtn: $("btn-wiz-try-watch"),
      });
    });

    // Sandbox tab
    $("sandbox-url-input").addEventListener("input", (ev) => {
      const plat = detectUrlPlatform(ev.target.value);
      const badge = $("sandbox-detected-platform");
      if (!plat) {
        badge.hidden = true;
      } else {
        badge.hidden = false;
        badge.className = `platform-tag ${plat === "douyin" ? "tag-douyin" : "tag-bilibili"}`;
        badge.textContent = `已识别：${labelPlatform(plat)}链接`;
      }
    });

    document.querySelectorAll(".depth-picker .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sandboxDepth = btn.dataset.depth || "standard";
        document.querySelectorAll(".depth-picker .seg-btn").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
      });
    });

    $("btn-sandbox-clear").addEventListener("click", () => {
      $("sandbox-url-input").value = "";
      $("sandbox-detected-platform").hidden = true;
      $("sandbox-result").hidden = true;
      $("sandbox-result").innerHTML = "";
    });

    $("btn-sandbox-watch").addEventListener("click", () => {
      runWatchRequest({
        url: $("sandbox-url-input").value,
        depth: state.sandboxDepth,
        mountEl: $("sandbox-result"),
        loadingEl: $("sandbox-loading"),
        triggerBtn: $("btn-sandbox-watch"),
      });
    });

    // History filters & search
    document.querySelectorAll("[data-history-platform]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.historyPlatform = btn.dataset.historyPlatform || "all";
        document.querySelectorAll("[data-history-platform]").forEach((b) => {
          b.classList.toggle("is-active", b === btn);
        });
        loadHistory();
      });
    });
    $("history-search").addEventListener("input", (ev) => {
      state.historyQuery = ev.target.value || "";
      renderHistory();
    });
    $("btn-refresh-history").addEventListener("click", () => loadHistory());
    $("history-list").addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-rewatch-url]");
      if (!btn) return;
      const url = btn.dataset.rewatchUrl;
      $("sandbox-url-input").value = url;
      $("sandbox-url-input").dispatchEvent(new Event("input"));
      window.scrollTo({ top: 0, behavior: "smooth" });
      runWatchRequest({
        url,
        depth: state.sandboxDepth,
        mountEl: $("sandbox-result"),
        loadingEl: $("sandbox-loading"),
        triggerBtn: $("btn-sandbox-watch"),
      });
    });

    // Settings form
    const settingsForm = $("settings-form");
    settingsForm.addEventListener("input", () => setSettingsDirty(true));
    settingsForm.addEventListener("change", () => setSettingsDirty(true));
    settingsForm.addEventListener("submit", handleSaveSettings);
    $("btn-settings-reset").addEventListener("click", () => {
      if (state.configSnapshot) {
        populateSettingsForm(state.configSnapshot);
        showToast("已还原未保存的修改", "info", 1800);
      }
    });

    // QR Modal controls
    $("btn-close-qr-modal").addEventListener("click", closeQrModal);
    $("btn-qr-refresh").addEventListener("click", () => {
      state.qr.autoRefreshCount = 0;
      startQrSession(false);
    });
    $("btn-qr-refresh-overlay").addEventListener("click", () => {
      state.qr.autoRefreshCount = 0;
      startQrSession(false);
    });
    $("btn-qr-emergency-submit").addEventListener("click", () => {
      handleEmergencyImport($("qr-emergency-input"), $("btn-qr-emergency-submit"));
    });
    $("qr-modal").addEventListener("click", (ev) => {
      if (ev.target === $("qr-modal")) closeQrModal();
    });

    // Confirm modal controls
    $("btn-close-confirm-modal").addEventListener("click", () => closeConfirm(false));
    $("btn-confirm-cancel").addEventListener("click", () => closeConfirm(false));
    $("btn-confirm-ok").addEventListener("click", () => closeConfirm(true));
    $("confirm-modal").addEventListener("click", (ev) => {
      if (ev.target === $("confirm-modal")) closeConfirm(false);
    });

    // Escape closes active modal
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (!$("confirm-modal").hidden) closeConfirm(false);
        else if (state.qr.open) closeQrModal();
      }
    });
  }

  async function boot() {
    bindEvents();
    startThemeObserver();
    await initBridge();
    await refreshAll(true);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot, { once: true });
  } else {
    boot();
  }
})();
