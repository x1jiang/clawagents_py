"""Regression tests for long contexts without wall-clock assertions."""
import json

from clawagents import tokenizer
from clawagents.memory.compact_tool_results import compact_tool_results
from clawagents.providers.base import LLMMessage


def test_scan_beyond_old_limit_reuses_counts_and_bounds_storage(monkeypatch):
    calls = 0

    def encode(text, model=None):
        nonlocal calls
        calls += 1
        return len(text)

    monkeypatch.setattr(tokenizer, "count_tokens", encode)
    tokenizer.clear_token_cache()
    try:
        messages = [LLMMessage("tool", f"result {i}") for i in range(4097)]
        expected = tokenizer.count_messages_tokens(messages)
        assert tokenizer.count_messages_tokens(messages) == expected
        assert calls == len(messages)
        messages[3].content += "!"
        assert tokenizer.count_messages_tokens(messages) == expected + 1
        assert calls == len(messages) + 1
        for i in range(12000):
            tokenizer.count_tokens_content(f"other {i}")
        assert sum(map(len, tokenizer._CONTENT_TOKEN_CACHE)) <= tokenizer._CONTENT_TOKEN_CACHE_MAX
        assert tokenizer.count_messages_tokens(messages) == expected + 1
    finally:
        tokenizer.clear_token_cache()


def test_content_kind_model_multiplier_and_mutations_do_not_alias(monkeypatch):
    monkeypatch.setattr(tokenizer, "count_tokens", lambda text, model=None: len(text) + int(bool(model)))
    tokenizer.clear_token_cache()
    try:
        parts = [{"text": "abc"}]
        raw = json.dumps(parts, sort_keys=True)
        assert tokenizer.count_tokens_content(raw) == len(raw)
        assert tokenizer.count_tokens_content(parts) == 3
        assert tokenizer.count_tokens_content(parts, multiplier=1.0000001) == 4
        assert tokenizer.count_tokens_content(parts, model="alternate") == 4
        parts[0]["text"] += "ed"
        assert tokenizer.count_tokens_content(parts) == 5
    finally:
        tokenizer.clear_token_cache()


def test_tool_budget_preserves_order_and_accounts_for_non_tools():
    messages = [
        LLMMessage("system", "a" * 50000),
        LLMMessage("tool", "b" * 3000, tool_call_id="first"),
        LLMMessage("user", "c"),
        LLMMessage("tool", "d" * 3000, tool_call_id="second"),
    ]
    result, changed = compact_tool_results(messages, max_input_tokens=12000)
    assert changed
    assert result[0] is messages[0] and result[2] is messages[2]
    for i in (1, 3):
        assert result[i].tool_call_id == messages[i].tool_call_id
        assert result[i].content == messages[i].content[:2000] + "\n...(result truncated before compaction)"
