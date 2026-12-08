"""Unit tests for WatchStore lock safety, deterministic cursor closing, and atomic watchlist dequeue."""

from __future__ import annotations

import ast
import asyncio
import sqlite3
from pathlib import Path

import pytest

from video_watch.models import VideoDigest
from video_watch.store import WatchStore


def _is_self_lock_with(node: ast.AST) -> bool:
    if not isinstance(node, ast.AsyncWith):
        return False
    for item in node.items:
        expr = item.context_expr
        if (
            isinstance(expr, ast.Attribute)
            and expr.attr == "_lock"
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "self"
        ):
            return True
    return False


def _is_conn_execute_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("execute", "executemany", "executescript")
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "conn"
    )


def _is_require_conn_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_require_conn"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def test_every_store_db_method_holds_lock_and_closes_cursors_strict_ast() -> None:
    """Strict AST invariant: 0 unlocked DB access in public methods, 0 bare await conn.execute."""
    store_path = Path(__file__).resolve().parent.parent / "video_watch" / "store.py"
    src = store_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    store_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "WatchStore"
    )

    private_db_helpers: set[str] = set()
    public_db_methods: list[str] = []

    for node in store_cls.body:
        if not isinstance(node, ast.AsyncFunctionDef):
            continue
        # Check every node with an explicit parent-lock stack
        has_db_touch = False
        wrapped_exec_ids: set[int] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.AsyncWith):
                for item in sub.items:
                    wrapped_exec_ids.add(id(item.context_expr))

        def _walk(cur_node: ast.AST, in_lock: bool) -> None:
            nonlocal has_db_touch
            now_in_lock = in_lock or _is_self_lock_with(cur_node)
            if _is_conn_execute_call(cur_node):
                has_db_touch = True
                if not node.name.startswith("_"):
                    assert now_in_lock, (
                        f"WatchStore.{node.name} L{cur_node.lineno} executes SQL outside self._lock"
                    )
            if _is_require_conn_call(cur_node):
                has_db_touch = True
                if not node.name.startswith("_"):
                    assert now_in_lock, (
                        f"WatchStore.{node.name} L{cur_node.lineno} calls _require_conn() outside self._lock"
                    )
            if isinstance(cur_node, ast.Await) and _is_conn_execute_call(cur_node.value):
                assert id(cur_node.value) in wrapped_exec_ids, (
                    f"WatchStore.{node.name} L{cur_node.lineno} has bare `await conn.execute(...)`"
                )
            for child in ast.iter_child_nodes(cur_node):
                _walk(child, now_in_lock)

        _walk(node, False)
        if has_db_touch:
            if node.name.startswith("_"):
                private_db_helpers.add(node.name)
            else:
                public_db_methods.append(node.name)

    # Every call to any private DB helper from a public method must happen inside self._lock
    for node in store_cls.body:
        if not isinstance(node, ast.AsyncFunctionDef) or node.name.startswith("_"):
            continue

        def _check_helper_calls(cur_node: ast.AST, in_lock: bool) -> None:
            now_in_lock = in_lock or _is_self_lock_with(cur_node)
            if (
                isinstance(cur_node, ast.Call)
                and isinstance(cur_node.func, ast.Attribute)
                and isinstance(cur_node.func.value, ast.Name)
                and cur_node.func.value.id == "self"
                and cur_node.func.attr in private_db_helpers
            ):
                assert now_in_lock, (
                    f"WatchStore.{node.name} L{cur_node.lineno} calls {cur_node.func.attr} outside self._lock"
                )
            for child in ast.iter_child_nodes(cur_node):
                _check_helper_calls(child, now_in_lock)

        _check_helper_calls(node, False)

    # Verify full coverage of v1.3.3 WatchStore public DB methods (55+ methods)
    assert len(public_db_methods) >= 55
    for expected in (
        "get_video",
        "list_videos",
        "is_duplicate",
        "find_content_hash_collisions",
        "list_watchlist",
        "list_expiring_watchlist_candidates",
        "pop_next_watchlist_item",
        "get_recent_taste_summary",
        "get_skipped_ups",
        "record_comment_interaction",
        "list_comment_interactions",
        "list_gate_audit",
        "list_rejected_videos",
        "search_watched",
        "list_refresh_candidates",
        "get_topic_digest",
        "list_topic_digests",
        "count_videos_since",
        "list_archived_videos",
        "get_ui_pref",
    ):
        assert expected in public_db_methods


@pytest.mark.asyncio
async def test_store_concurrent_reads_writes_and_close_never_raise_programming_error(
    tmp_path: Path,
) -> None:
    """Concurrent v1.3.0 readers/writers racing with close() must never hit sqlite3.ProgrammingError."""
    now = [1_750_000_000.0]
    store = WatchStore(
        tmp_path / "race_v130.sqlite3", clock=lambda: now[0], date_fn=lambda: "2026-12-09"
    )
    await store.initialize()

    digest = VideoDigest(
        platform="bilibili",
        media_id="BV1race00001",
        title_or_desc="并发锁测试钢琴演奏视频",
        author_name="测试UP",
        up_mid="10086",
        summary="很细腻的古典钢琴现场演奏",
        tags=["钢琴", "演奏"],
    )
    await store.mark_watched(digest.media_key, digest, source_channel="rcmd")
    await store.open_circuit("douyin_http", "test", cooldown_seconds=300)
    await store.record_watch_taste(
        digest.media_key,
        tname="音乐",
        up_mid="10086",
        up_name="测试UP",
        title="并发锁测试钢琴演奏视频",
        self_score=8.5,
        source_tag="rcmd",
        taste_reason="演奏细节扎实",
    )
    await store.record_comment_interaction(99001, bvid="BV1race00001", decision="reply")
    await store.set_ui_pref("theme", "dusk")
    await store.upsert_topic_digest(
        "钢琴",
        media_keys=[digest.media_key],
        summary="古典钢琴演奏精选",
        bullets=["音色通透"],
    )

    programming_errors: list[Exception] = []

    async def _reader(idx: int) -> None:
        try:
            for _ in range(4):
                await store.get_video(digest.media_key)
                await store.list_videos(limit=10)
                await store.list_retryable_videos(limit=5)
                await store.is_duplicate(digest.media_key)
                await store.find_content_hash_collisions()
                await store.get_cached_digest(digest.media_key)
                await store.get_daily_usage()
                await store.is_circuit_open("douyin_http")
                await store.list_open_circuits()
                await store.list_watchlist("pending")
                await store.list_expiring_watchlist_candidates()
                await store.get_recent_taste_summary(days=7)
                await store.get_skipped_ups()
                await store.get_recent_up_counts(hours=24)
                await store.query_relevant_watches("钢琴演奏")
                await store.is_comment_handled(99001)
                await store.count_comment_replies_today()
                await store.list_comment_interactions(limit=5)
                await store.list_gate_audit(limit=5)
                await store.list_rejected_videos(limit=5)
                await store.search_watched("钢琴", top_k=3)
                await store.list_refresh_candidates(limit=5)
                await store.get_topic_digest("钢琴")
                await store.list_topic_digests(limit=5)
                await store.count_videos_since(0.0)
                await store.list_archived_videos(limit=5)
                await store.get_ui_pref("theme")
                if idx % 2 == 0:
                    await store.increment_usage(watches=1)
        except sqlite3.ProgrammingError as exc:
            programming_errors.append(exc)
        except RuntimeError:
            pass

    async def _closer() -> None:
        await asyncio.sleep(0.01)
        await store.close()

    await asyncio.gather(*(_reader(i) for i in range(6)), _closer())
    assert programming_errors == []


@pytest.mark.asyncio
async def test_search_watched_releases_lock_during_embed_fn(tmp_path: Path) -> None:
    """search_watched must NOT hold self._lock while awaiting an external async embed_fn."""
    async with WatchStore(tmp_path / "embed_lock.sqlite3", clock=lambda: 1000.0) as store:
        digest = VideoDigest(
            platform="bilibili",
            media_id="BV1emb000001",
            title_or_desc="肖邦夜曲演奏",
            author_name="演奏家",
            summary="现场录音",
        )
        await store.mark_watched(digest.media_key, digest)
        await store.save_video_embedding(digest.media_key, [1.0, 0.0, 0.0])
        await store.set_ui_pref("theme", "mist")

        embed_entered = asyncio.Event()
        release_embed = asyncio.Event()

        async def _slow_embed(text: str) -> list[float]:
            embed_entered.set()
            await release_embed.wait()
            return [1.0, 0.0, 0.0]

        search_task = asyncio.create_task(
            store.search_watched("完全不匹配的词", use_embedding=True, embed_fn=_slow_embed)
        )
        await embed_entered.wait()

        # Concurrent DB read must succeed immediately without waiting for _slow_embed
        theme = await asyncio.wait_for(store.get_ui_pref("theme"), timeout=0.5)
        assert theme == "mist"

        release_embed.set()
        hits = await search_task
        assert len(hits) == 1
        assert hits[0]["media_key"] == digest.media_key


@pytest.mark.asyncio
async def test_pop_next_watchlist_item_is_atomic_recovers_lease_and_supports_soft_demote(
    tmp_path: Path,
) -> None:
    now = [1_750_000_000.0]
    async with WatchStore(tmp_path / "wl_atomic.sqlite3", clock=lambda: now[0]) as store:
        # 1. Single item with 5 concurrent pops -> exactly 1 succeeds, 4 receive None
        await store.add_watchlist_item("https://www.bilibili.com/video/BV1sng000001")
        pops = await asyncio.gather(*(store.pop_next_watchlist_item() for _ in range(5)))
        got = [p for p in pops if p is not None]
        assert len(got) == 1
        assert got[0].media_key == "bilibili:BV1sng000001"

        # While still within lease, another pop returns None
        assert await store.pop_next_watchlist_item() is None

        # After lease expiry (300s), abandoned item becomes poppable again
        now[0] += 305.0
        reclaimed = await store.pop_next_watchlist_item()
        assert reclaimed is not None
        assert reclaimed.id == got[0].id
        assert await store.mark_watchlist_state(reclaimed.id, "done") is True

        # 2. Three items with 5 concurrent pops -> 3 distinct items popped in FIFO order, 2 None
        for idx in range(1, 4):
            now[0] += 10.0
            await store.add_watchlist_item(f"https://www.bilibili.com/video/BV1fifo0000{idx}")

        batch = await asyncio.gather(*(store.pop_next_watchlist_item() for _ in range(5)))
        claimed = [p for p in batch if p is not None]
        assert len(claimed) == 3
        assert [c.media_key for c in claimed] == [
            "bilibili:BV1fifo00001",
            "bilibili:BV1fifo00002",
            "bilibili:BV1fifo00003",
        ]
        for c in claimed:
            await store.mark_watchlist_state(c.id, "done")

        # 3. Soft-demoted expired items: active pending always pops first, expired pops atomically only when enabled
        await store.add_watchlist_item(
            "https://www.bilibili.com/video/BV1exp000001", ttl_seconds=60
        )
        now[0] += 120.0
        await store.add_watchlist_item(
            "https://www.bilibili.com/video/BV1act000001", ttl_seconds=3600
        )
        first = await store.pop_next_watchlist_item(include_demoted_expired=True)
        assert first is not None and first.media_key == "bilibili:BV1act000001"
        # Default mode ignores expired
        assert await store.pop_next_watchlist_item(include_demoted_expired=False) is None
        # Soft-demote mode atomically claims the expired item once
        exp_pops = await asyncio.gather(
            *(store.pop_next_watchlist_item(include_demoted_expired=True) for _ in range(3))
        )
        exp_got = [p for p in exp_pops if p is not None]
        assert len(exp_got) == 1
        assert exp_got[0].media_key == "bilibili:BV1exp000001"


@pytest.mark.asyncio
async def test_legacy_watchlist_table_migrates_claimed_until_column(tmp_path: Path) -> None:
    """Existing v1.2.1/v1.3.0 databases lacking watchlist.claimed_until migrate cleanly on initialize()."""
    db_path = tmp_path / "legacy_wl.sqlite3"
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL DEFAULT 'bilibili',
                media_key TEXT NOT NULL DEFAULT '',
                target_ref TEXT NOT NULL,
                title_hint TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                recommender TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','done','skipped','expired')),
                reason TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            INSERT INTO watchlist (platform, media_key, target_ref, state, created_at, expires_at, updated_at)
            VALUES ('bilibili', 'bilibili:BV1legacy0001', 'https://www.bilibili.com/video/BV1legacy0001', 'pending', 100.0, 9999999999.0, 100.0);
            """
        )
        raw.commit()
    finally:
        raw.close()

    async with WatchStore(db_path, clock=lambda: 200.0) as store:
        item1, item2 = await asyncio.gather(
            store.pop_next_watchlist_item(),
            store.pop_next_watchlist_item(),
        )
        assert (item1 is not None) ^ (item2 is not None)
        winner = item1 or item2
        assert winner is not None and winner.media_key == "bilibili:BV1legacy0001"
