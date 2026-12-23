"""Contract & static hygiene tests for Dashboard TAB 06: Token Usage Analytics (`06 用量统计`).

Verifies:
1. Top nav tab `06 用量统计` (`#tab-btn-usage`, `data-tab="usage"`) & `#panel-usage` strictly placed after `#panel-settings`.
2. Literal `"token-usage"` endpoint wiring in `app.js` + `StandaloneMockBridge` offline demo support + CSV export (`\uFEFF`).
3. All required controls, charts (pure inline SVG + CSS conic-gradient, zero external CDN), 4 detail tabs, drilldown attrs.
4. Strict redlines:
   - ZERO `data-provider-id=` in `app.js` or `index.html`.
   - ZERO banned visible tokens (`provider_id`, `Cookie`, `document.cookie`, `UMO`, `SESSDATA`, `bili_jct`, `DedeUserID`, `aweme_id`, `bilibili_dm`, `bilibili_share_mode`) in visible HTML.
   - ZERO duplicate HTML IDs, ZERO inline `on*=`, ZERO `target="_blank"`, ZERO external `http(s)://` URLs.
   - ZERO CSS `font-size < 11.5px`, 6-theme `var(--...)` variable alignment.
   - All 3 dashboard files UTF-8 without BOM & `node --check views/dashboard/app.js` exit 0.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"


def test_token_usage_tab_dom_placement_and_controls() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")

    # 1. Top nav button `06 用量统计` after `05 分享与详细设置`
    assert 'id="tab-btn-usage"' in html
    assert 'data-tab="usage"' in html
    assert html.index('id="tab-btn-settings"') < html.index('id="tab-btn-usage"')

    # 2. Panel `#panel-usage` strictly placed AFTER `#panel-settings` (protects overview..wizard slice tests)
    assert 'id="panel-usage"' in html
    assert 'data-panel="usage"' in html
    assert html.index('id="panel-settings"') < html.index('id="panel-usage"')
    assert html.index('id="panel-usage"') < html.index('id="qr-modal"')

    # 3. Slice `#panel-usage` and check all required interactive & chart IDs
    m_usage = re.search(r'<section id="panel-usage"[\s\S]*?</section>', html)
    assert m_usage is not None
    usage_html = m_usage.group(0)

    for expected_id in (
        "usage-period-badge",
        "usage-tz-pill",
        "btn-usage-export-csv",
        "btn-usage-refresh",
        "usage-period-tabs",
        "usage-date-wrap",
        "usage-date-picker",
        "usage-updated-hint",
        "usage-methodology-details",
        "usage-drill-bar",
        "usage-drill-chips",
        "btn-usage-clear-drill",
        "usage-loading-box",
        "usage-hero-card",
        "usage-hero-total",
        "usage-hero-delta",
        "usage-hero-pills",
        "usage-split-ribbon",
        "usage-budget-wrap",
        "usage-budget-text",
        "usage-budget-bar",
        "usage-kpi-input",
        "usage-kpi-cache",
        "usage-kpi-output",
        "usage-kpi-reasoning",
        "usage-kpi-success",
        "usage-kpi-confirmed",
        "usage-kpi-avg-tokens",
        "usage-kpi-latency",
        "usage-more-metrics",
        "usage-more-grid",
        "usage-trend-card",
        "usage-trend-mode-tabs",
        "usage-trend-chart",
        "usage-comp-card",
        "usage-comp-mode-tabs",
        "usage-comp-chart",
        "usage-detail-tabs",
        "usage-detail-count",
        "usage-recent-filters",
        "usage-search-input",
        "usage-filter-scene",
        "usage-filter-model",
        "usage-filter-status",
        "usage-detail-recent",
        "usage-detail-scene",
        "usage-detail-model",
        "usage-detail-daily",
    ):
        assert f'id="{expected_id}"' in usage_html, f"Missing #{expected_id} inside #panel-usage"

    for period in ("today", "7d", "30d", "all", "date"):
        assert f'data-usage-period="{period}"' in usage_html
    for detail in ("recent", "scene", "model", "daily"):
        assert f'data-usage-detail="{detail}"' in usage_html
    for status_opt in ("all", "ok", "error", "unconfirmed", "low_cache"):
        assert f'value="{status_opt}"' in usage_html


def test_token_usage_js_wiring_redlines_and_node_check() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Exact literal endpoint `"token-usage"` wired for both live bridge & StandaloneMockBridge
    assert 'apiGet("token-usage"' in js
    assert 'if (clean === "token-usage")' in js
    assert '"usage"' in js

    # 2. Required rendering, chart, drilldown, and UTF-8 BOM CSV export helpers present
    for js_tok in (
        "loadTokenUsage",
        "renderTokenUsage",
        "renderUsageHeroAndKpis",
        "renderUsageTrend",
        "renderUsageComposition",
        "renderUsageDetails",
        "exportTokenUsageCsv",
        "clearUsageDrilldown",
        "data-usage-day",
        "data-usage-hour",
        "data-usage-scene",
        "data-usage-model",
        "conic-gradient",
        "\\uFEFF",
        "暂无回执",
        "未设上限",
        "formatUsageRate",
    ):
        assert js_tok in js, f"Missing token-usage JS symbol/marker: {js_tok}"

    # 3. Critical redline: NEVER use `data-provider-id=` in JS or HTML!
    assert "data-provider-id=" not in js
    assert "data-provider-id=" not in html

    # 4. Zero duplicate HTML IDs across full index.html
    all_ids = re.findall(r'\bid="([^"]+)"', html)
    dup_ids = {k: c for k, c in Counter(all_ids).items() if c > 1}
    assert dup_ids == {}, f"Duplicate HTML IDs: {dup_ids}"

    # 5. Zero banned visible tokens in index.html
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

    # 6. Zero inline on*= handlers, zero target="_blank", zero external CDNs
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE)
    assert 'target="_blank"' not in html
    assert not re.search(r'(?:src|href)="https?://', html, re.IGNORECASE)
    assert not re.search(r'url\(\s*[\'"]?https?://', css, re.IGNORECASE)

    # 7. Zero <11.5px CSS fonts & 6-theme CSS variable tokens present
    assert re.findall(r"font-size:\s*(?:10(?:\.\d+)?|11(?:\.[0-4]\d*)?)px\b", css) == []
    for theme_name in ("courtyard", "dawn", "dusk", "night", "walnut", "contrast"):
        assert f'[data-theme="{theme_name}"]' in css
    for css_tok in (
        "#panel-usage",
        "--usage-c1: var(--info)",
        "--usage-c2: var(--bili-primary)",
        "--usage-c3: var(--ok)",
        "--usage-c4: var(--warn)",
        ".usage-hero-grid",
        ".usage-split-ribbon",
        ".usage-budget-track",
        ".usage-trend-svg",
        ".usage-donut",
        ".usage-rank-row",
        ".usage-call-row",
        ".usage-table",
        ".usage-empty-box",
    ):
        assert css_tok in css, f"Missing usage CSS token: {css_tok}"

    # 8. Every dashboard asset is UTF-8 without BOM
    for fname in ("index.html", "app.js", "styles.css"):
        raw = (DASHBOARD_DIR / fname).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {fname}"

    # 9. `node --check views/dashboard/app.js` exit 0
    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run(
            [node_bin, "--check", str(DASHBOARD_DIR / "app.js")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
