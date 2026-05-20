"""Parser tests for the Who&When all_at_once and binary_search baselines.

These tests exercise the response parsers without making any LLM calls.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


# --- all_at_once parser ---------------------------------------------------

def test_all_at_once_parse_basic():
    from baseline_who_all_at_once import parse_all_at_once_response
    resp = (
        "Agent Name: Coder\n"
        "Step Number: 3\n"
        "Reason for Mistake: Off-by-one in the loop."
    )
    step, agent = parse_all_at_once_response(resp)
    assert step == 3
    assert agent == "Coder"


def test_all_at_once_parse_step_prefix():
    from baseline_who_all_at_once import parse_all_at_once_response
    resp = "Agent Name: Reviewer\nStep Number: Step 7\nReason for Mistake: x"
    step, agent = parse_all_at_once_response(resp)
    assert step == 7
    assert agent == "Reviewer"


def test_all_at_once_parse_markdown_bold():
    from baseline_who_all_at_once import parse_all_at_once_response
    resp = "**Agent Name:** Tester\n**Step Number:** 12\n**Reason for Mistake:** y"
    step, agent = parse_all_at_once_response(resp)
    assert step == 12
    assert agent == "Tester"


def test_all_at_once_parse_missing_step_returns_minus_one():
    from baseline_who_all_at_once import parse_all_at_once_response
    resp = "Agent Name: Coder\nReason: not sure"
    step, agent = parse_all_at_once_response(resp)
    assert step == -1
    assert agent == "Coder"


def test_all_at_once_parse_empty_returns_minus_one():
    from baseline_who_all_at_once import parse_all_at_once_response
    step, agent = parse_all_at_once_response("")
    assert step == -1
    assert agent == ""


def test_all_at_once_parse_negative_step_kept_as_miss():
    """If the model literally returns -1, treat as miss (consistent with our `-1` sentinel)."""
    from baseline_who_all_at_once import parse_all_at_once_response
    resp = "Agent Name: A\nStep Number: -1\nReason: none"
    step, _ = parse_all_at_once_response(resp)
    assert step == -1


# --- binary_search response classifier -----------------------------------

def test_binary_classify_upper():
    from baseline_who_binary_search import classify_half
    assert classify_half("upper half") == "upper"
    assert classify_half("My answer: upper half.") == "upper"


def test_binary_classify_lower():
    from baseline_who_binary_search import classify_half
    assert classify_half("lower half") == "lower"
    assert classify_half("I think it's the lower half here.") == "lower"


def test_binary_classify_ambiguous_returns_none():
    from baseline_who_binary_search import classify_half
    assert classify_half("Hmm, unsure.") is None
    assert classify_half("") is None


def test_binary_classify_case_insensitive():
    from baseline_who_binary_search import classify_half
    assert classify_half("UPPER HALF") == "upper"
    assert classify_half("Lower Half") == "lower"


# --- binary_search recursion driver --------------------------------------

class _ScriptedChat:
    """ChatModel stub that replays a scripted sequence of (prompt -> reply) calls."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []
        self.id = "scripted/test"

    def chat(self, prompt, max_tokens=1024):
        self.calls.append(prompt)
        return self._replies.pop(0)


def test_binary_search_recursion_finds_step():
    from baseline_who_binary_search import find_error_step_recursive

    # Trace of 8 steps [0..7]. Ground-truth error at step 5.
    # Expected recursion: [0..7] mid=3 -> "lower half" -> [4..7]
    #                     [4..7] mid=5 -> "upper half" -> [4..5]
    #                     [4..5] mid=4 -> "lower half" -> [5..5] -> stop
    chat = _ScriptedChat(["lower half", "upper half", "lower half"])
    raw = []
    step = find_error_step_recursive(
        chat=chat,
        chat_history=[{"role": "A", "content": f"step {i}"} for i in range(8)],
        problem="P", answer="A",
        start=0, end=7,
        is_handcrafted=True,
        max_tokens=64,
        trace_id=999,
        raw_log=raw,
    )
    assert step == 5
    assert len(raw) == 3
    assert raw[0]["start"] == 0 and raw[0]["end"] == 7
    assert raw[1]["start"] == 4 and raw[1]["end"] == 7
    assert raw[2]["start"] == 4 and raw[2]["end"] == 5


def test_binary_search_recursion_handles_ambiguous_deterministically():
    """Ambiguous replies should fall through to a seeded tiebreak so the same
    inputs always produce the same step."""
    from baseline_who_binary_search import find_error_step_recursive

    # 4-step trace; reply "I dunno" every time. With trace_id=42, the seeded
    # RNG must return the same step on two identical runs.
    history = [{"role": "A", "content": f"step {i}"} for i in range(4)]

    def run():
        chat = _ScriptedChat(["I dunno", "I dunno"])
        raw = []
        return find_error_step_recursive(
            chat=chat, chat_history=history, problem="P", answer="A",
            start=0, end=3, is_handcrafted=True,
            max_tokens=64, trace_id=42, raw_log=raw,
        )

    assert run() == run()
    assert 0 <= run() <= 3


def test_binary_search_recursion_single_step_trace():
    from baseline_who_binary_search import find_error_step_recursive
    chat = _ScriptedChat([])  # no calls expected
    raw = []
    step = find_error_step_recursive(
        chat=chat, chat_history=[{"role": "A", "content": "only"}],
        problem="P", answer="A",
        start=0, end=0, is_handcrafted=True,
        max_tokens=64, trace_id=1, raw_log=raw,
    )
    assert step == 0
    assert raw == []
