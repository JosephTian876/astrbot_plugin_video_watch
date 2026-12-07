# astrbot_plugin_video_watch（视频陪伴 · 刷视频助手）

> 面向 AstrBot 的 **抖音 + 哔哩哔哩（B站）双平台** 多模态视频理解、内置可视化「视频观看中心」引导面板、原生私信平台适配器与 QQ × 抖音 × B 站三端陪伴分享插件。

[![AstrBot](https://img.shields.io/badge/AstrBot-%3E%3D4.27.2-blue)](https://github.com/AstrBotDevs/AstrBot)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

---

## 核心特性

1. **内置「视频观看中心」可视化面板（零术语、三步开箱）**
   - 直接在 AstrBot 后台侧边栏打开 **视频观看中心** 页面，全程图形化点选操作，**无需手找或手填任何 Cookie、密钥或数字 UID**。
   - **三步引导向导**：
     1. 页内直接用手机扫码登录抖音 / B 站（实时状态轮询 + 过期一键刷新）；
     2. 卡片点选视频理解模型与私信白名单好友，一键开关「抖音私信」「B站私信」平台实例；
     3. 一键套用场景预设（QQ 轻体验 / 双平台私信陪伴 / 跨端默契发卡片 + QQ 聊感想）并当场粘贴一条链接试看验收。

2. **抖音 + B 站双平台极速看片与流式双层超时防护**
   - 自动识别 QQ、抖音私信、B 站私信中的抖音短链/长链/分享口令/QQ 卡片/转发卡片，以及 B 站 `BV` / `av` / `b23.tv` / `bili2233.cn` / `/opus/` / QQ 小程序卡片 / B 站站内转发视频卡片。
   - **纯 HTTP 极速提取**：抖音免 Cookie 拉取无水印流与热评；B 站自动初始化设备指纹并拉取低码率单 MP4、官方 **AI / CC 字幕**、精选 **弹幕氛围**与高赞热评，内置统一 SQLite WAL 缓存。
   - **四级自适应多模态理解 + 流式双层防护**：
     1. 流式原生 MP4 直传（默认开启 `stream_native_video`，配备 **15 秒块间空闲断流** + **45 秒总超时**双层防护）
     2. 关键帧 + 音频联合理解 / STT 语音转写
     3. 纯关键帧 JPEG + AI 字幕 / 弹幕 / 元信息 / 热评
     4. 字幕 / 弹幕 / 元信息 + 热评兜底

3. **双原生私信平台适配器（`douyin` + `bilibili`）**
   - **`@register_platform_adapter("bilibili")`（B 站私信 — 免浏览器纯 HTTP）**：零浏览器内存负担，基于 Web IM 接口自适应轮询收发文本、图片与 **原生可点击 B 站视频卡片（`msg_type=7`）**，收到好友转发的视频卡片自动交给看片管线。
   - **`@register_platform_adapter("douyin")`（抖音私信 — 共享单进程隐身 Edge）**：全插件共享唯一 `Patchright` + 系统 Edge 进程，页内 `imapi` Protobuf 自适应轮询、解密加密图片、自动解析转发视频卡片与视频页悬停分享原生卡片。

4. **QQ × 抖音 × B 站三端自由分享矩阵**
   - `qq_share_mode`、`douyin_share_mode`、`bilibili_share_mode` 三个通道完全独立配置，共用同一份 `VideoDigest` 缓存，零重复下载与模型调用。
   - 开启 `cross_channel_context_hint` 后，跨端分享语境自然衔接（例如在抖音或 B 站发完视频卡片后，QQ 聊天能自然承接「刚在那边把这条视频转给你了」）。

5. **零侵入联动 `astrbot_plugin_private_companion`（「我会永远陪着你」）**
   - 运行时自动发现陪伴插件 V2 管线，通过 `ProactiveContacts` 按平台精准分流（`aiocqhttp` / `douyin` / `bilibili`），自动遵守免打扰时段、每日预算、记忆与人格审查；未安装陪伴插件时自动支持独立兜底推送模式。
   - 配合陪伴插件的 `douyin`（已合入）与 `bilibili` 平台支持，可在 QQ、抖音私信、B 站私信间通过 `PrivateAccountLinks` 共享记忆与关系档案。

6. **从旧版 `astrbot_plugin_douyin_watch` 无缝自动迁移**
   - 首次启动时自动检测历史 `astrbot_plugin_douyin_watch` 数据目录，安全迁移已登录的抖音浏览器配置目录、私信好友映射表与 SQLite 观看缓存记录，不丢失现有登录态。

---

## 环境要求与安装

- **AstrBot**：`>= 4.27.2`（推荐 `4.29+` 以使用内置「视频观看中心」页面与原生模型卡片选择器）
- **Python**：`>= 3.10`
- **FFmpeg / ffprobe**：建议安装并加入 `PATH`，用于关键帧与音频抽取（缺失时自动降级到字幕/元信息路径）
- **可选抖音浏览器后端**（仅抖音私信/推荐流/悬停卡片需要；**B 站全部功能纯 HTTP 无需浏览器**）：
  - `patchright>=1.50.0` + 系统已安装的 Microsoft Edge（默认 `msedge`）或 Chrome，无需 `patchright install chromium`

### 安装方式

1. **AstrBot 后台从 Git 安装（推荐）**
   - 打开 AstrBot WebUI → **插件管理** → **安装插件** → **从 Git 安装**：
     ```text
     https://github.com/mofei-114/astrbot_plugin_video_watch
     ```
2. **手动安装**
   ```bash
   cd <AstrBot根目录>/data/plugins
   git clone https://github.com/mofei-114/astrbot_plugin_video_watch.git
   pip install -r astrbot_plugin_video_watch/requirements.txt
   ```
3. 重载 AstrBot 后，直接点击左侧菜单的 **插件页面 → 视频观看中心**，按三步引导扫码与点选即可完成全部配置！

---

## 指令与对话工具

虽然绝大多数操作都可以在「视频观看中心」可视化完成，插件同时保留完整聊天指令（`/video` 主指令组，并保留 `/douyin` 与 `/bili` 快捷别名）：

| 指令 | 权限 | 说明 |
| --- | --- | --- |
| `/video watch <链接、BV号或作品ID>` | 所有用户 | 手动观看并输出抖音/B站多模态解读摘要 |
| `/video hot [all\|douyin\|bilibili] [条数]` | 所有用户 | 纯 HTTP 拉取抖音热搜与 B 站热门榜 |
| `/video browse [关键词]` | 所有用户 | 手动执行一次跨平台自主刷片发现 |
| `/video share <链接或关键词> [all\|qq\|douyin\|bilibili]` | 管理员 | 按三端分享矩阵测试推送（可限定通道） |
| `/video douyin_login` / `/douyin dm_login` | 管理员 | 截取抖音登录二维码发到聊天扫码登录 |
| `/video bili_login` / `/bili login` | 管理员 | 生成 B 站登录二维码发到聊天扫码登录 |
| `/video dm_status` | 所有用户 | 查看抖音与 B 站私信登录态、白名单与三端矩阵状态 |
| `/video selftest` | 所有用户 | 运行双平台全链路非破坏性自检 |
| `/video status` | 所有用户 | 查看今日观看/分享计数、熔断器与陪伴联动状态 |
| `/video reset_breaker` | 管理员 | 人工核验后手动解除验证码/频控熔断冷却 |

### 对话工具（LLM Tools）

- `video_watch(url, depth="standard")`：观看并解读抖音或 B 站链接、分享文案、BV 号或作品 ID
- `video_hot(platform="all", limit=10)`：获取抖音实时热搜与/或 B 站热门视频榜
- `video_browse(keyword="", platform="all", limit=5)`：浏览推荐流、热门榜或按关键词跨平台搜索视频候选
- `video_selftest()`：运行双平台全链路非破坏性自检

---

## 安全边界与免责声明

- **默认只读、安全优先**：不提供也不执行自动点赞、自动评论、自动投币、自动关注等互动脚本；后台自主刷片默认关闭（`auto_browse_enabled: false`）。
- **绝不绕过验证码与反爬挑战**：一旦检测到验证码、滑块、登录失效或私信频控，立即中止并触发熔断冷却，绝不自动重试发信防止重复刷屏。
- **专号隔离**：开启抖音或 B 站私信陪伴时，强烈建议使用**专用小号**与本人互关，并在白名单中仅勾选本人账号。
- **免责声明**：本项目仅供个人学习研究与个人陪伴辅助使用，请严格遵守各平台服务条款与相关法律法规。

---

## 开发测试

```bash
pip install httpx aiosqlite Pillow cryptography qrcode pytest pytest-asyncio
node --check views/dashboard/app.js
pytest -p no:cacheprovider -v tests/
```

基于 [MIT License](./LICENSE) 开源。
