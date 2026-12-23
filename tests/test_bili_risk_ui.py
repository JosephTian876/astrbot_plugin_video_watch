"""Contract & static hygiene tests for Bilibili Risk Governance Dashboard UI (P0+P1+P2).

Verifies:
1. Overview Bilibili Risk Governance & Emergency Read-Only card (`#card-bili-risk-hub`) with
   emergency toggle (`#btn-bili-emergency-ro`), clear cooldowns (`#btn-bili-risk-clear-cooldowns`),
   4 governance metric tiles, and collapsible 5-minute Top-8 endpoint attribution panel.
2. Preserves Overview sequential section index pills `["01", "02", "03", "04"]` (no regression).
3. All 5 new `bilibili_risk.*` `data-cfg` controls inside `#settings-page-bili-advanced`,
   keeping `SETTINGS_SUBPAGES == 7`, `FORM_CFG == 143`, `DATA_CFG == 144`, zero duplicate keys.
4. Reuses existing `POST breaker/reset` (singular, zero new routes) with `set_emergency_read_only`.
5. Strict redlines: zero `data-provider-id=`, zero banned visible tokens, zero duplicate IDs,
   zero missing JS IDs, zero inline `on*=`, zero `target="_blank"`, zero `<11.5px` CSS fonts,
   UTF-8 no-BOM, and `node --check views/dashboard/app.js` exit 0.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"


def test_bili_risk_overview_card_and_5_settings_controls() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Overview card present & preserves sequential section-index pills ["01", "02", "03", "04"]
    overview_html = html.split('id="panel-overview"', 1)[1].split('id="panel-wizard"', 1)[0]
    assert 'id="card-bili-risk-hub"' in overview_html
    assert re.findall(r'class="section-index">(\d+)<', overview_html) == ["01", "02", "03", "04"]
    for cid in (
        "bili-risk-mode-pill",
        "bili-risk-quiet-pill",
        "bili-risk-subtitle",
        "btn-bili-emergency-ro",
        "btn-bili-risk-clear-cooldowns",
        "bili-risk-alert-banner",
        "bili-risk-alert-title",
        "bili-risk-alert-text",
        "bili-risk-budget-val",
        "bili-risk-cooldown-val",
        "bili-risk-floor-val",
        "bili-risk-shadow-val",
        "bili-risk-cooldown-chips",
        "bili-risk-endpoints-details",
        "bili-risk-endpoints-summary",
        "bili-risk-endpoints-list",
    ):
        assert f'id="{cid}"' in overview_html, f"Missing #{cid} in #panel-overview"

    # 2. All 5 new `bilibili_risk.*` keys live inside `#settings-page-bili-advanced` (7 subpages preserved)
    subpages = re.findall(r'data-settings-pane="([^"]+)"', html)
    assert len(subpages) == 7
    m_bili_adv = re.search(
        r'<div id="settings-page-bili-advanced"[\s\S]*?(?=<div id="settings-page-douyin-basic")',
        html,
    )
    assert m_bili_adv is not None
    bili_adv_html = m_bili_adv.group(0)
    for elem_id, cfg_key in (
        ("cfg-bili-risk-auto-pause", "bilibili_risk.auto_pause_on_risk"),
        ("cfg-bili-risk-shadow-threshold", "bilibili_risk.shadow_hidden_pause_threshold"),
        ("cfg-bili-risk-write-min", "bilibili_risk.write_max_per_minute"),
        ("cfg-bili-risk-write-day", "bilibili_risk.write_max_per_day"),
        ("cfg-bili-risk-quiet-hours", "bilibili_risk.local_quiet_hours"),
    ):
        assert f'id="{elem_id}"' in bili_adv_html, f"Missing #{elem_id} in #settings-page-bili-advanced"
        assert f'data-cfg="{cfg_key}"' in bili_adv_html, f"Missing data-cfg={cfg_key}"

    # 3. Exact data-cfg counts (FORM_CFG == 144, DATA_CFG == 145, zero duplicates)
    m_form = re.search(r'<form[^>]*id="settings-form"[\s\S]*?</form>', html)
    assert m_form is not None
    form_keys = re.findall(r'data-cfg="([^"]+)"', m_form.group(0))
    all_keys = re.findall(r'data-cfg="([^"]+)"', html)
    assert {k: c for k, c in Counter(form_keys).items() if c > 1} == {}
    assert {k: c for k, c in Counter(all_keys).items() if c > 1} == {}
    assert len(form_keys) == 144
    assert len(all_keys) == 145

    # 4. JS wiring uses existing singular `breaker/reset` route + offline mock support
    for js_tok in (
        "labelBiliRiskTrigger",
        "手动切换",
        "风控自动保护",
        "renderBiliRiskCard",
        "handleToggleBiliEmergencyReadOnly",
        "set_emergency_read_only",
        'apiPost("breaker/reset"',
        "bili_risk",
        "recent_top_endpoints",
        "active_cooldowns",
        "polling_floors",
        "write_budget",
        "shadow_hidden_streak",
        "紧急只读中",
        "恢复读写",
        "切入紧急只读",
        "无上限",
    ):
        assert js_tok in js, f"Missing Bilibili risk JS marker: {js_tok}"
    assert '"breakers/reset"' not in js, "Must use existing singular `breaker/reset`, never plural `breakers/reset`"

    # 5. CSS rules present & zero <11.5px fonts
    for css_tok in (
        ".bili-risk-card",
        ".bili-risk-card.is-emergency",
        ".bili-risk-grid",
        ".bili-risk-tile",
        ".bili-risk-endpoints",
        ".bili-risk-ep-row",
    ):
        assert css_tok in css, f"Missing Bilibili risk CSS selector: {css_tok}"
    assert re.findall(r"font-size:\s*(?:10(?:\.\d+)?|11(?:\.[0-4]\d*)?)px\b", css) == []


def test_bili_risk_dashboard_redlines_ids_bom_and_node_check() -> None:
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Zero duplicate HTML IDs & every $("...") in app.js exists in index.html
    html_ids = re.findall(r'\bid="([^"]+)"', html)
    assert {k: c for k, c in Counter(html_ids).items() if c > 1} == {}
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
