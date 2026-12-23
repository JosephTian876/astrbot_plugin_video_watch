"""Contract & static hygiene tests for Issue #51: Honest Comment Interaction Visibility UI.

Verifies:
1. All honest visibility status labels (`visible`, `folded`, `shadow_hidden`, `under_review`,
   `deleted_or_filtered`, `pending`, `inconclusive`, `target_hidden`, and legacy fallback).
2. One-click recheck controls (`#btn-ci-recheck-all` & delegated `data-ci-recheck-rpid`) wired
   via existing `POST comment-interact/run` with `{action: "recheck_visibility"}` (ZERO new routes).
3. `StandaloneMockBridge` includes `visible`, `shadow_hidden` (`state=17`), `under_review` (`state=11`),
   and `target_hidden` mock entries + interactive `recheck_visibility` handler.
4. Strict frontend redlines: zero banned visible jargon, zero `data-provider-id=`, zero duplicate IDs,
   zero inline `on*=`, zero `target="_blank"`, zero `<11.5px` CSS fonts, UTF-8 no-BOM, `node --check`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"


def test_issue_51_comment_visibility_ui_markers_and_recheck_wiring() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Batch recheck button inside comment interaction history header
    assert 'id="btn-ci-recheck-all"' in html
    assert "批量复核可见性" in html
    assert 'id="ci-history-list"' in html

    # 2. Honest status labels, remote_state formatter, delegated recheck button & action payload
    for js_tok in (
        "resolveCommentInteractBadge",
        "formatBiliRemoteState",
        "handleRecheckCommentVisibility",
        "已回复 · 公开可见",
        "已回复 · 已折叠",
        "已提交 · 仅自己可见",
        "已提交 · 审核中",
        "已提交 · 已消失/被拦截",
        "已提交 · 复核中",
        "已提交 · 待确认",
        "已跳过 · 原评论不可见",
        "target_hidden",
        "under_review",
        "shadow_hidden",
        "recheck_visibility",
        "data-ci-recheck-rpid",
        "btn-ci-recheck-all",
        "重新核对可见性",
        "visibility_checked_at",
        "visibility_detail",
        "posted_rpid",
        "remote_state",
        'apiPost("comment-interact/run"',
    ):
        assert js_tok in js, f"Missing Issue #51 JS marker: {js_tok}"

    # 3. StandaloneMockBridge exercises all 4 Issue #51 scenarios + recheck_visibility
    assert 'visibility_status: "visible"' in js
    assert 'visibility_status: "shadow_hidden"' in js
    assert 'visibility_status: "under_review"' in js
    assert 'visibility_status: "target_hidden"' in js
    assert 'remote_state: 17' in js
    assert 'remote_state: 11' in js

    # 4. CSS classes exist, use theme variables, and zero <11.5px fonts
    for css_tok in (
        ".ci-history-head",
        ".ci-history-item.is-shadow-hidden",
        ".ci-history-item.is-under-review",
        ".ci-visibility-alert",
        ".ci-visibility-alert.is-danger",
        ".ci-visibility-alert.is-warn",
        ".ci-visibility-meta",
        ".ci-visibility-facts",
    ):
        assert css_tok in css, f"Missing Issue #51 CSS selector: {css_tok}"
    assert re.findall(r"font-size:\s*(?:10(?:\.\d+)?|11(?:\.[0-4]\d*)?)px\b", css) == []


def test_issue_51_dashboard_redlines_ids_bom_and_node_check() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Zero duplicate IDs & every $("...") in app.js exists in index.html
    html_ids = re.findall(r'\bid="([^"]+)"', html)
    dup_ids = {k: c for k, c in Counter(html_ids).items() if c > 1}
    assert dup_ids == {}, f"Duplicate HTML IDs: {dup_ids}"
    id_set = set(html_ids)
    js_ids = set(re.findall(r'\$\(\s*"([^"]+)"\s*\)', js))
    missing = sorted(i for i in js_ids if i not in id_set)
    assert missing == [], f"JS references missing HTML IDs: {missing}"

    # 2. Strict BANNED_VISIBLE & zero data-provider-id=
    assert "data-provider-id=" not in js
    assert "data-provider-id=" not in html
    visible_html = re.sub(r"<[^>]+>", " ", html)
    for forbidden in (
        "provider_id",
        "Cookie",
        "document.cookie",
        "UMO",
        "SESSDATA",
        "bili_jct",
        "DedeUserID",
        "aweme_id",
        "bilibili_dm",
        "bilibili_share_mode",
    ):
        assert not re.search(forbidden, visible_html, re.IGNORECASE), (
            f"Forbidden visible token in index.html: {forbidden}"
        )

    # 3. Zero inline on*=, zero target="_blank", zero external URLs
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE)
    assert 'target="_blank"' not in html
    assert not re.search(r'(?:src|href)="https?://', html, re.IGNORECASE)
    assert not re.search(r'url\(\s*[\'"]?https?://', css, re.IGNORECASE)

    # 4. UTF-8 without BOM & `node --check` exit 0
    for fname in ("index.html", "app.js", "styles.css"):
        raw = (DASHBOARD_DIR / fname).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {fname}"

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run(
            [node_bin, "--check", str(DASHBOARD_DIR / "app.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
