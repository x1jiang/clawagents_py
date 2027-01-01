import asyncio
import sqlite3
import pytest
from concurrent.futures import ThreadPoolExecutor

from clawagents.graph.run_runtime import session_get_items
from clawagents.providers.llm import LLMMessage
from clawagents.session.backends import InMemorySession, JsonlFileSession, SQLiteSession


def msg(text):
    return LLMMessage(role="user", content=text)


def test_limits_and_undo(tmp_path):
    db = SQLiteSession("id", tmp_path / "db")
    for store in [db, InMemorySession(), JsonlFileSession("id", dir_path=tmp_path)]:
        asyncio.run(store.add_items([msg("a"), msg("b")]))
        for count in (0, -1):
            assert asyncio.run(db.undo_last(count)) == []
        for limit, expected in [(0, []), (-1, ["a", "b"]), (1, ["b"]), (None, ["a", "b"])]:
            assert [m.content for m in asyncio.run(store.get_items(limit))] == expected
            assert [m.content for m in asyncio.run(session_get_items(store, limit))] == expected


def test_jsonl_tail_matches_valid_history(tmp_path):
    session = JsonlFileSession("id", dir_path=tmp_path)
    texts = ["first", "界" * 90000, "tail", "last"]
    asyncio.run(session.add_items(list(map(msg, texts))))
    path = session.file_path
    data = path.read_bytes().rstrip()
    for ending in [b"", b"\n", b"\r\n"]:
        path.write_bytes(data.replace(b"\n", b"\r\n{invalid}\r\n\xff\r\n") + ending)
        for n in range(1, 6):
            assert [m.content for m in asyncio.run(session.get_items(n))] == texts[-n:]


def test_sqlite_repair_preserves_payload_and_id(tmp_path):
    path = tmp_path / "store"
    db = SQLiteSession("id", path)
    for i in range(3):
        asyncio.run(db.add_items([msg(f"marker {i}")]))
    with sqlite3.connect(path) as cx:
        assert cx.execute("SELECT ord FROM messages ORDER BY id").fetchall() == [(0,), (1,), (2,)]
        original = cx.execute("SELECT id,payload FROM messages ORDER BY id").fetchall()
        cx.execute("UPDATE messages SET ord=0")
    db = SQLiteSession("id", path)
    with sqlite3.connect(path) as cx:
        assert cx.execute("SELECT id,payload FROM messages ORDER BY ord").fetchall() == original
    assert sorted(h["ord"] for h in asyncio.run(db.search("marker"))) == [0, 1, 2]
    assert asyncio.run(db.pop_item()).content == "marker 2"


def test_concurrent_sqlite_positions(tmp_path):
    path = tmp_path / "store"
    writers = [SQLiteSession("id", path) for _ in range(4)]

    def append(i):
        asyncio.run(writers[i % 4].add_items([msg(str(i)), msg(str(i))]))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(append, range(20)))
    with sqlite3.connect(path) as cx:
        rows = cx.execute("SELECT ord FROM messages ORDER BY ord").fetchall()
    assert rows == [(i,) for i in range(40)]


async def test_jsonl_pop_preserves_prefix_and_handles_partial_tail(tmp_path, monkeypatch):
    session = JsonlFileSession("id", dir_path=tmp_path)
    path = session.file_path
    assert await session.pop_item() is None
    prefix = b'{"role":"user", "content":"first","extra":1}\r\n'
    await session.add_items([msg("界" * 90000)])
    tail = path.read_bytes().rstrip()
    monkeypatch.setattr(session, "_read_all", lambda: pytest.fail("unexpected full history read"))
    for ending in [b"", b"\n", b"\r\n\xff\n{broken"]:
        path.write_bytes(prefix + tail + ending)
        assert (await session.pop_item()).content == "界" * 90000
        assert path.read_bytes() == prefix
        assert (await session.pop_item()).content == "first"
        assert path.read_bytes() == b""
    path.write_bytes(b"{broken")
    assert await session.pop_item() is None
    assert path.read_bytes() == b"{broken"
