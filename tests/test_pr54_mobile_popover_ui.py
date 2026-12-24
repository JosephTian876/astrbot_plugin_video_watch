"""Frontend follow-up tests for PR #54 mobile theme popover hardening,
Tab 05 `proactive.bili_zone_names` control sync, and post-#52..#58 Dashboard redlines.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = PLUGIN_ROOT / "views" / "dashboard"


def _extract_media_block(css: str, header: str) -> str:
    idx = css.rfind(header)
    assert idx >= 0, f"Missing media query header: {header}"
    brace_start = css.find("{", idx)
    assert brace_start >= 0
    depth = 0
    for pos in range(brace_start, len(css)):
        ch = css[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[brace_start + 1 : pos]
    raise AssertionError(f"Unclosed media query block: {header}")


def _extract_js_function(js: str, name: str) -> str:
    m = re.search(rf"function\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", js)
    assert m is not None, f"Missing JS function: {name}"
    start = m.start()
    brace_start = js.find("{", m.start())
    depth = 0
    in_str: str | None = None
    escaped = False
    for pos in range(brace_start, len(js)):
        ch = js[pos]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return js[start : pos + 1]
    raise AssertionError(f"Unclosed JS function: {name}")


def test_mobile_and_tablet_theme_popover_css_has_safe_fallbacks_no_calc_100pct() -> None:
    css = (DASHBOARD_DIR / "styles.css").read_text(encoding="utf-8")

    tablet_block = _extract_media_block(css, "@media (max-width: 960px)")
    mobile_block = _extract_media_block(css, "@media (max-width: 760px)")

    for label, block in (("<=960px", tablet_block), ("<=760px", mobile_block)):
        m = re.search(r"\.theme-popover\s*\{([^}]+)\}", block)
        assert m is not None, f"Missing .theme-popover rule in {label}"
        body = m.group(1)
        assert "position: fixed;" in body, f"{label} .theme-popover must be position: fixed"
        assert "top: calc(100% + 6px)" not in body, (
            f"{label} .theme-popover must not rely on backdrop-filter containing block via calc(100% + 6px)"
        )
        assert re.search(r"top:\s*var\(--theme-popover-top,\s*\d+px\);", body), (
            f"{label} .theme-popover must bind --theme-popover-top with numeric px fallback"
        )
        assert re.search(
            r"max-height:\s*var\(--theme-popover-max-height,\s*calc\(100dvh\s*-\s*\d+px\)\);",
            body,
        ), f"{label} .theme-popover must bind --theme-popover-max-height with viewport fallback"

    assert "left: 12px;" in mobile_block
    assert "right: 12px;" in mobile_block


def test_js_theme_popover_positioning_and_bili_zone_sync_wiring() -> None:
    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")

    assert "function getFixedContainingBlockTop(" in js
    assert "function positionThemePopover(" in js
    assert "function applyBiliZoneNamesToForm(" in js
    assert "positionThemePopover();" in js
    assert 'window.addEventListener("resize"' in js
    assert 'window.addEventListener("scroll"' in js
    assert 'path === "proactive.bili_zone_names"' in js
    assert "applyBiliZoneNamesToForm(value);" in js

    # Confirm setThemePopoverOpen recalculates coordinates on open
    open_fn = _extract_js_function(js, "setThemePopoverOpen")
    assert "positionThemePopover()" in open_fn


def test_js_position_theme_popover_and_zone_sync_runtime_behavior() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node binary not installed in this environment")

    js = (DASHBOARD_DIR / "app.js").read_text(encoding="utf-8")
    parse_list_fn = _extract_js_function(js, "parseListText")
    cb_fn = _extract_js_function(js, "getFixedContainingBlockTop")
    pos_fn = _extract_js_function(js, "positionThemePopover")
    zone_fn = _extract_js_function(js, "applyBiliZoneNamesToForm")
    sync_fn = _extract_js_function(js, "syncTab05ControlFromConfig")

    harness = f"""
const assert = require("assert");

// --- Minimal DOM harness ---
let viewportH = 844;
let topbarRect = {{ top: 40, bottom: 140 }};
let topbarStyle = {{ backdropFilter: "blur(12px)", webkitBackdropFilter: "blur(12px)", transform: "none", filter: "none", perspective: "none", contain: "none", willChange: "auto" }};
let popoverPos = "fixed";

const styleProps = new Map();
const pop = {{
  hidden: false,
  parentElement: null,
  style: {{
    setProperty(k, v) {{ styleProps.set(k, v); }},
    removeProperty(k) {{ styleProps.delete(k); }},
  }},
}};
const topbar = {{
  parentElement: null,
  getBoundingClientRect() {{ return topbarRect; }},
}};
const switcher = {{ parentElement: topbar }};
pop.parentElement = switcher;

const presetCheckboxes = [
  {{ value: "生活", checked: false }},
  {{ value: "动物圈", checked: true }},
  {{ value: "科技", checked: false }},
  {{ value: "美食", checked: true }},
];
const customZonesInput = {{ value: "旧自定区" }};
const zoneChipsWrap = {{
  querySelectorAll(sel) {{
    if (sel === 'input[type="checkbox"]') return presetCheckboxes;
    return [];
  }},
}};
const settingsForm = {{
  querySelector() {{ return null; }},
}};
const elements = {{
  "theme-popover": pop,
  "btn-theme-menu": {{ getBoundingClientRect() {{ return {{ top: 48, bottom: 80 }}; }} }},
  "bili-zone-chips": zoneChipsWrap,
  "cfg-bili-zones-custom": customZonesInput,
  "settings-form": settingsForm,
}};
function $(id) {{ return elements[id] || null; }}

global.document = {{
  documentElement: {{ clientHeight: 844 }},
  body: {{}},
  querySelector(sel) {{ return sel === ".topbar" ? topbar : null; }},
}};
global.window = {{
  get innerHeight() {{ return viewportH; }},
  getComputedStyle(node) {{
    if (node === pop) return {{ position: popoverPos }};
    if (node === topbar) return topbarStyle;
    return {{ backdropFilter: "none", webkitBackdropFilter: "none", transform: "none", filter: "none", perspective: "none", contain: "none", willChange: "auto" }};
  }},
}};

let toggleSyncCount = 0;
function syncSettingsToggleRows() {{ toggleSyncCount += 1; }}
function updateDecisionAvailabilityAndCrossSlotHints() {{}}
function renderFallbackProvidersPicker() {{}}
function renderCompanionTargetsPicker() {{}}
function renderDecisionScenesPicker() {{}}
function normalizeCompanionTargetIdList(x) {{ return x; }}
function normalizeDecisionScenes(x) {{ return x; }}
const state = {{}};

{parse_list_fn}
{cb_fn}
{pos_fn}
{zone_fn}
{sync_fn}

// Case 1: backdrop-filter active + standalone banner pushes topbar to top=40, bottom=140
// Desired viewport top = 146; containing block top = 40 -> cssTop = 106px -> visual top = 40+106 = 146px
positionThemePopover();
assert.strictEqual(styleProps.get("--theme-popover-top"), "106px");
assert.strictEqual(styleProps.get("--theme-popover-max-height"), "686px");

// Case 2: backdrop-filter disabled (none) + topbar at top=40, bottom=140
// Desired viewport top = 146; containing block top = 0 -> cssTop = 146px -> visual top = 0+146 = 146px
topbarStyle = {{ backdropFilter: "none", webkitBackdropFilter: "none", transform: "none", filter: "none", perspective: "none", contain: "none", willChange: "auto" }};
positionThemePopover();
assert.strictEqual(styleProps.get("--theme-popover-top"), "146px");
assert.strictEqual(styleProps.get("--theme-popover-max-height"), "686px");

// Case 3: very tall wrapped topbar on short landscape viewport (viewportH=320, bottom=280)
// Must clamp so popover never falls below viewport!
viewportH = 320;
topbarRect = {{ top: 0, bottom: 280 }};
positionThemePopover();
const clampedTop = parseInt(styleProps.get("--theme-popover-top"), 10);
const clampedMaxH = parseInt(styleProps.get("--theme-popover-max-height"), 10);
assert(clampedTop >= 8 && clampedTop + clampedMaxH <= viewportH - 10, `Clamped overflow: top=${{clampedTop}} maxH=${{clampedMaxH}}`);
assert(clampedMaxH >= 120, `Too small maxHeight: ${{clampedMaxH}}`);

// Case 4: Desktop (>960px, position: absolute) clears inline CSS vars
popoverPos = "absolute";
positionThemePopover();
assert.strictEqual(styleProps.has("--theme-popover-top"), false);
assert.strictEqual(styleProps.has("--theme-popover-max-height"), false);

// Case 5: syncTab05ControlFromConfig("proactive.bili_zone_names", ...) updates checkboxes & custom input
syncTab05ControlFromConfig("proactive.bili_zone_names", ["生活", "科技", "自定小众区", "科技"]);
assert.strictEqual(presetCheckboxes[0].checked, true);   // 生活
assert.strictEqual(presetCheckboxes[1].checked, false);  // 动物圈 unchecked
assert.strictEqual(presetCheckboxes[2].checked, true);   // 科技
assert.strictEqual(presetCheckboxes[3].checked, false);  // 美食 unchecked
assert.strictEqual(customZonesInput.value, "自定小众区");
assert.strictEqual(toggleSyncCount, 1);

console.log("NODE_HARNESS_OK");
"""
    proc = subprocess.run(
        [node, "-e", harness],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "NODE_HARNESS_OK" in proc.stdout


def test_merged_dashboard_redlines_and_contract_counts() -> None:
    html_path = DASHBOARD_DIR / "index.html"
    css_path = DASHBOARD_DIR / "styles.css"
    js_path = DASHBOARD_DIR / "app.js"

    for path in (html_path, css_path, js_path):
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM forbidden in {path.name}"

    html = html_path.read_text(encoding="utf-8")
    css = css_path.read_text(encoding="utf-8")
    js = js_path.read_text(encoding="utf-8")
    schema = json.loads((PLUGIN_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))

    def _count_leaves(obj: dict) -> int:
        total = 0
        for val in obj.values():
            if isinstance(val, dict) and val.get("type") == "object" and isinstance(val.get("items"), dict):
                total += _count_leaves(val["items"])
            elif isinstance(val, dict) and "type" in val:
                total += 1
        return total

    assert _count_leaves(schema) == 172

    data_cfg_all = re.findall(r'data-cfg="([^"]+)"', html)
    form_match = re.search(r'<form[^>]*id="settings-form"[^>]*>([\s\S]*?)</form>', html)
    assert form_match is not None
    form_cfg = re.findall(r'data-cfg="([^"]+)"', form_match.group(1))
    subpages = re.findall(r'data-settings-pane="([^"]+)"', html)

    assert len(form_cfg) == 144
    assert len(data_cfg_all) == 145
    assert len(subpages) == 7

    ids = re.findall(r'\bid="([^"]+)"', html)
    dup_ids = sorted({i for i in ids if ids.count(i) > 1})
    assert dup_ids == []

    id_set = set(ids)
    js_ids = sorted(set(re.findall(r'\$\("([a-zA-Z0-9_-]+)"\)', js)))
    missing_js_ids = [i for i in js_ids if i not in id_set]
    assert missing_js_ids == []

    visible_text = re.sub(r"<[^>]+>", " ", re.sub(r"<!--[\s\S]*?-->", "", html))
    for banned in ("SESSDATA", "bili_jct", "DedeUserID", "provider_id", "aweme_id", "UMO"):
        assert re.search(rf"\b{re.escape(banned)}\b", visible_text) is None, f"Banned visible term: {banned}"

    assert "data-provider-id=" not in html
    assert "data-provider-id=" not in js
    assert "data-provider-id=" not in css
    assert re.findall(r"\bon[a-z]+\s*=", html, re.I) == []
    assert 'target="_blank"' not in html
    assert 'target="_blank"' not in js
    small_fonts = [float(x) for x in re.findall(r"font-size\s*:\s*([0-9.]+)px", css) if float(x) < 11.5]
    assert small_fonts == []
