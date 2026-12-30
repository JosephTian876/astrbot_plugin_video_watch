"""Regression guards for dashboard mobile layout, WCAG AA contrast, touch targets,
toast clearance, select copy ergonomics, concentric radii, and header load CLS.
"""

from __future__ import annotations

import re
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"


def _hex_contrast(fg_hex: str, bg_hex: str) -> float:
    def _lum(h: str) -> float:
        h = h.lstrip("#")
        r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

        def _lin(c: float) -> float:
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)

    l1, l2 = _lum(fg_hex), _lum(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_dashboard_mobile_overflow_clipping_and_modal_symmetry() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. .hint-line wraps inline <code> without horizontal overflow
    hint_line = re.search(r"\.hint-line\s*\{([^}]+)\}", css)
    assert hint_line is not None
    assert "display: block;" in hint_line.group(1)
    assert "overflow-wrap: anywhere;" in hint_line.group(1)
    assert re.search(r"\.hint-line code\s*\{[^}]*overflow-wrap:\s*anywhere", css)

    # 2. .role-gate-actions wraps cleanly inside card bounds
    rg_actions = re.search(r"\.role-gate-actions\s*\{([^}]+)\}", css)
    assert rg_actions is not None
    assert "flex-wrap: wrap;" in rg_actions.group(1)
    assert "max-width: 100%;" in rg_actions.group(1)

    # 3. .detail-modal-dialog respects modal-backdrop padding symmetrically
    detail_dialog = re.search(r"\.detail-modal-dialog\s*\{([^}]+)\}", css)
    assert detail_dialog is not None
    assert "width: 100%;" in detail_dialog.group(1)
    assert "max-width: 680px;" in detail_dialog.group(1)
    assert "calc(100vw - 24px)" not in detail_dialog.group(1)

    mobile_760 = css[css.rfind("@media (max-width: 760px)") :]
    assert ".modal-backdrop { padding: 12px; }" in mobile_760


def test_dashboard_step_completed_and_on_ok_wcag_aa_all_themes() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # .step-pill.is-completed .step-num uses high-contrast --ok-ink on --ok-soft (>= 5.6:1 in all themes)
    completed_rule = re.search(r"\.step-pill\.is-completed \.step-num\s*\{([^}]+)\}", css)
    assert completed_rule is not None
    assert "var(--ok-soft)" in completed_rule.group(1)
    assert "var(--ok-ink)" in completed_rule.group(1)
    assert "#ffffff" not in completed_rule.group(1)

    # Active step sublabel uses --accent-ink for >= 4.5:1 even in dusk theme
    assert re.search(r"\.step-pill\.is-active \.step-label small\s*\{[^}]*color:\s*var\(--accent-ink\)", css)

    theme_blocks = {
        "courtyard": re.search(r':root,\s*:root\[data-theme="courtyard"\][^{]*\{([^}]+)\}', css),
        "night": re.search(r':root\[data-theme="dark"\],[^{]*\{([^}]+)\}', css),
        "walnut": re.search(r':root\[data-theme="walnut"\][^{]*\{([^}]+)\}', css),
        "contrast": re.search(r':root\[data-theme="contrast"\][^{]*\{([^}]+)\}', css),
    }
    for name, match in theme_blocks.items():
        assert match is not None, f"Missing theme block for {name}"
        vars_map = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\b", match.group(1)))
        assert "--on-ok" in vars_map, f"{name} missing --on-ok"
        assert _hex_contrast(vars_map["--on-ok"], vars_map["--ok"]) >= 4.5
        assert _hex_contrast(vars_map["--ok-ink"], vars_map["--ok-soft"]) >= 5.6


def test_dashboard_touch_targets_toast_clearance_and_mem_toolbar() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")

    # 5. Coarse/mobile touch target block enforces >= 44px without bloating desktop
    coarse_idx = css.rfind("@media (pointer: coarse), (max-width: 760px)")
    assert coarse_idx != -1
    coarse_block = css[coarse_idx:]
    for token in (
        "min-height: 44px;",
        "min-width: 44px;",
        ".icon-close-btn",
        ".wiz-bind-pill-x",
        ".fallback-pill-x",
        "label.switch",
        ".check-chip",
        ".interest-draft-item",
        '.check-chip input[type="checkbox"]',
        '.interest-draft-item input[type="checkbox"]',
        ".zone-chip",
        ".usage-bar-col",
        ".settings-search-input-wrap .settings-search-input",
        ".llm-slot-threshold-wrap .input",
    ):
        assert token in coarse_block, f"Missing mobile touch target rule for {token}"

    # 6. Toast container stays low on non-settings tabs and elevates above sticky-save-bar on settings tab
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    assert "document.body.dataset.activeTab = tabName;" in js
    assert 'document.body.dataset.activeTab = state.activeTab || "overview";' in js
    assert 'item.addEventListener("click", dismiss);' in js

    toast_rule = re.search(r"^\.toast-container\s*\{([^}]+)\}", css, flags=re.MULTILINE)
    assert toast_rule is not None
    assert "bottom: 20px;" in toast_rule.group(1)
    assert re.search(r'body\[data-active-tab="settings"\]\s+\.toast-container\s*\{[^}]*bottom:\s*92px', css)

    mobile_760 = css[css.rfind("@media (max-width: 760px)") :]
    assert re.search(r"\.toast-container\s*\{[^}]*bottom:\s*calc\(14px \+ env\(safe-area-inset-bottom, 0px\)\)", mobile_760)
    assert re.search(
        r'body\[data-active-tab="settings"\]\s+\.toast-container\s*\{[^}]*bottom:\s*calc\(124px \+ env\(safe-area-inset-bottom, 0px\)\)',
        mobile_760,
    )

    # 7. .mem-toolbar-note replaces inline style="flex:1"
    assert 'class="muted-text text-sm mem-toolbar-note"' in html
    assert 'style="flex:1"' not in html
    assert re.search(r"\.mem-toolbar-note\s*\{[^}]*flex:\s*1 1 240px", css)


def test_dashboard_select_ergonomics_concentric_radii_and_header_cls() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")

    # 8. proactive.bilibili_qq_share_mode sits on its own full-width row above .grid-3
    bili_sec = html[html.index('id="settings-sec-share"') : html.index('id="settings-sec-share"') + 2500]
    assert 'class="settings-fields-row"' in bili_sec
    assert 'class="grid-3 settings-fields-row"' in bili_sec
    assert "智能三级：视频 → 小程序 → 链接（推荐）" in html
    assert "function formatDecisionOptionLabel(" in js
    assert "function formatEmbeddingOptionLabel(" in js

    # 9. Concentric inset container radii use var(--r-sm) inside .card/.wizard-shell
    for selector in (
        r"\.account-box",
        r"\.bili-risk-tile",
        r"\.wiz-identity-card",
        r"\.scan-card",
        r"\.consequence-box",
        r"\.wiz-ci-card",
        r"\.wiz-theme-box",
        r"\.media-cap-guide",
        r"\.rg-panel",
    ):
        m = re.search(selector + r"\s*\{([^}]+)\}", css)
        assert m is not None and "border-radius: var(--r-sm);" in m.group(1), f"{selector} must use var(--r-sm)"

    # Mobile #connection-pill load CLS prevention
    pill_rule = re.search(r"\.connection-pill\s*\{([^}]+)\}", css)
    assert pill_rule is not None
    assert "min-width: 112px;" in pill_rule.group(1)
    assert "justify-content: center;" in pill_rule.group(1)
    assert "@media (max-width: 480px)" in css
    assert 'id="btn-refresh-all"' in html and 'aria-label="刷新全部状态"' in html


def test_dashboard_v9_mobile_polish_sibling_badges_search_fouc_and_topbar() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    # P1-1 Siblings: short-label badges never crush vertically; long-copy #bili-qq-mode-badge preserves wrapping
    for cls in (
        "standalone-badge",
        "eyebrow",
        "connection-pill",
        "tab-count",
        "platform-tag",
        "mini-badge",
        "chip",
        "level-badge",
        "wiz-readiness-chip",
        "wiz-identity-chip",
        "guide-state-badge",
        "provider-count-pill",
        "badge-active",
        "score-pill",
        "subtab-dirty-badge",
        "toggle-state-pill",
        "qr-mode-rec",
        "pin-badge",
        "version-badge",
        "affinity-pill",
        "cover-card-duration",
        "usage-delta-badge",
        "bili-risk-ep-method",
    ):
        m = re.search(rf"^\.{re.escape(cls)}\s*\{{([^}}]+)\}}", css, flags=re.MULTILINE)
        assert m is not None, f"Missing CSS rule for .{cls}"
        assert "white-space: nowrap;" in m.group(1), f".{cls} missing white-space: nowrap"
        assert "flex-shrink: 0;" in m.group(1), f".{cls} missing flex-shrink: 0"
    assert "#bili-qq-mode-badge { white-space: normal; flex-shrink: 1; max-width: 100%; }" in css

    for head_cls in ("dm-strip", "rg-panel-head", "scan-card-top", "watchlist-item-head"):
        m = re.search(rf"^\.{re.escape(head_cls)}\s*\{{([^}}]+)\}}", css, flags=re.MULTILINE)
        assert m is not None and "flex-wrap: wrap;" in m.group(1), f".{head_cls} missing flex-wrap: wrap"

    # P1-2: Settings & history search wrap cleanly on mobile without crushing inputs
    srow = re.search(r"^\.settings-search-row\s*\{([^}]+)\}", css, flags=re.MULTILINE)
    swrap = re.search(r"^\.settings-search-input-wrap\s*\{([^}]+)\}", css, flags=re.MULTILINE)
    assert srow is not None and "flex-wrap: wrap;" in srow.group(1)
    assert swrap is not None and "flex: 1 1 220px;" in swrap.group(1)
    mobile_760 = css[css.rfind("@media (max-width: 760px)") :]
    assert ".settings-search-input-wrap { flex: 1 1 100%; }" in mobile_760
    assert ".history-search-group { flex-wrap: wrap; max-width: none; width: 100%; }" in mobile_760
    assert ".history-search { flex: 1 1 100%; width: 100%; }" in mobile_760

    # P2-2: CSP-clean dark system fallback prevents pre-JS dark-mode FOUC
    fouc_match = re.search(
        r"@media\s*\(prefers-color-scheme:\s*dark\)\s*\{\s*:root:not\(\[data-theme\]\)\s*\{([^}]+)\}",
        css,
    )
    assert fouc_match is not None
    assert "color-scheme: dark;" in fouc_match.group(1)
    assert "--page: #15171f;" in fouc_match.group(1)
    assert "--surface: #22252f;" in fouc_match.group(1)

    # P2-3: Compact mobile sticky .topbar reclaims vertical viewport space
    assert ".topbar-inner { padding: 8px 0 7px; gap: 7px; }" in mobile_760
    assert ".brand-logo { width: 32px; height: 32px; }" in mobile_760
    assert ".brand-subtitle { display: none; }" in mobile_760


def test_dashboard_modal_scroll_lock_and_backdrop_containment() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")
    html = (DASHBOARD_DIR / "index.html").read_text(encoding="utf-8")
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")

    # All 3 dashboard modals share .modal-backdrop and toggle visibility via hidden
    for modal_id in ("qr-modal", "confirm-modal", "history-detail-modal"):
        assert f'id="{modal_id}" class="modal-backdrop" hidden' in html
    assert '$("qr-modal").hidden = false;' in js
    assert '$("confirm-modal").hidden = false;' in js
    assert "modal.hidden = false;" in js

    # Open modals lock html/body scroll and isolate backdrop gestures
    assert re.search(
        r"html:has\(\.modal-backdrop:not\(\[hidden\]\)\),\s*body:has\(\.modal-backdrop:not\(\[hidden\]\)\)\s*\{[^}]*overflow:\s*hidden;[^}]*overscroll-behavior:\s*none;",
        css,
        flags=re.S,
    )
    assert re.search(
        r"\.modal-backdrop\s*\{[^}]*touch-action:\s*none;[^}]*overscroll-behavior:\s*none;",
        css,
        flags=re.S,
    )

    # Scrollable modal bodies contain overscroll locally
    assert re.search(
        r"\.modal-dialog\.qr-dialog \.modal-body\.qr-body\s*\{[^}]*overscroll-behavior:\s*contain;",
        css,
        flags=re.S,
    )
    assert re.search(
        r"\.detail-modal-dialog \.modal-body\s*\{[^}]*overscroll-behavior:\s*contain;",
        css,
        flags=re.S,
    )
