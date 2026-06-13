"""Unit tests for the upstream-out-of-range `mistake_step` override.

Pure logic — no HuggingFace download, no .npz files. The Who&When Hand-Crafted
subset ships 3 traces whose `mistake_step` overflows the `history` it provides
(`mistake_step >= len(history)`); `load_who_and_when` would otherwise drop them.
`corrected_mistake_step` patches the known cases (keyed by question_ID) so they
remap to a valid action step instead of being silently excluded.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --- corrected_mistake_step: the override table (subset-scoped) ---------

def test_override_returns_recovered_step_for_known_hc_qids():
    from vda_datasets.who_and_when import corrected_mistake_step
    # HC trace 25 (Assistant, Freon-12 density approx): 51 -> 24
    assert corrected_mistake_step("Hand-Crafted", "72c06643-a2fa-4186-aa5c-9ec33ae9b445", 51) == 24
    # HC trace 39 (WebSurfer, unrelated search result): 8 -> 4
    assert corrected_mistake_step("Hand-Crafted", "56137764-b4e0-45b8-9c52-1866420c3df5", 8) == 4
    # HC trace 50 (WebSurfer, current roster not July 2023): 24 -> 15
    assert corrected_mistake_step("Hand-Crafted", "a0c07678-e491-4bbc-8f0b-07405144218f", 24) == 15


def test_override_passes_through_unknown_qid():
    from vda_datasets.who_and_when import corrected_mistake_step
    assert corrected_mistake_step("Hand-Crafted", "not-a-known-id", 7) == 7


def test_override_does_not_leak_into_other_subset():
    """Some question_IDs appear in BOTH Hand-Crafted and Algorithm-Generated
    (e.g. HC trace 39 and AG trace 44 share '56137764...'). The HC-only
    correction must NOT apply when loading AG."""
    from vda_datasets.who_and_when import corrected_mistake_step
    shared_qid = "56137764-b4e0-45b8-9c52-1866420c3df5"  # HC39 + AG44
    # HC: override applies (8 -> 4)
    assert corrected_mistake_step("Hand-Crafted", shared_qid, 8) == 4
    # AG: same qid, raw step (3) must pass through unchanged
    assert corrected_mistake_step("Algorithm-Generated", shared_qid, 3) == 3


# --- reproduce the bug and verify the override fixes it ------------------

def test_out_of_range_mistake_step_is_dropped():
    """Reproduces the upstream defect: a mistake_step past the end of history
    leaves mistake_step_action = None (the trace would be dropped)."""
    from vda_datasets.who_and_when import WhoAndWhenTrace
    hist = [{"role": "WebSurfer", "content": "only step"}]  # T = 1
    tr = WhoAndWhenTrace(
        trace_id=0, question="q", ground_truth="g", history=hist,
        mistake_agent="WebSurfer", mistake_step=8, mistake_reason="",
    )
    assert tr.mistake_step_action is None


def test_override_makes_out_of_range_trace_scoreable():
    """What load_who_and_when does end-to-end: apply the override, then the
    trace remaps to a valid action step instead of being dropped.

    History mirrors HC trace 39 (5 steps, WebSurfer action at full-history idx 4).
    """
    from vda_datasets.who_and_when import WhoAndWhenTrace, corrected_mistake_step
    hist = [
        {"role": "human", "content": "q"},
        {"role": "Orchestrator (thought)", "content": "t1"},
        {"role": "Orchestrator (thought)", "content": "t2"},
        {"role": "Orchestrator (-> WebSurfer)", "content": "go search"},
        {"role": "WebSurfer", "content": "search result"},
    ]
    qid = "56137764-b4e0-45b8-9c52-1866420c3df5"
    raw = 8  # upstream out-of-range value

    dropped = WhoAndWhenTrace(0, "q", "g", hist, "WebSurfer", raw, "")
    assert dropped.mistake_step_action is None  # without override -> dropped

    fixed_step = corrected_mistake_step("Hand-Crafted", qid, raw)  # -> 4
    fixed = WhoAndWhenTrace(0, "q", "g", hist, "WebSurfer", fixed_step, "")
    assert fixed.mistake_step_action == 0  # WebSurfer is the only action step
