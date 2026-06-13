"""DoVer-style LLM trial segmenter for Who&When traces.

Identifies planning / re-planning message indices, builds trial spans, and
caches results. Each trial = [planning_idx, next_planning_idx).
"""

import json
from pathlib import Path
from typing import List, Tuple, Optional

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "trial_cache"

SEGMENTER_PROMPT = """\
You are analysing a multi-agent task-execution trace. The orchestrator periodically
issues PLANNING steps: an *initial plan* at the start, then *re-plans* whenever
prior progress is reviewed and the strategy is updated.

A "trial" is the contiguous span of messages bracketed by two consecutive planning
events (or by the final message). Your job is to output the indices of every
planning event (initial + every re-plan).

Rules:
- The first planning event is usually within the first 2-3 messages.
- A re-plan is a *new* plan (revised goal/sub-goal/team assignment), not a routine
  instruction or hand-off to a worker agent.
- A simple instruction like "search for X", "click button Y" is NOT a re-plan.
- Output the indices in increasing order.
- Output ONLY a JSON list of integers. No prose, no explanation.

Trace ({n_steps} steps):
{trace_lines}

JSON list of planning indices:"""


def build_trace_lines(history: list, classified: list) -> str:
    by_idx = {c["original_index"]: c for c in classified}
    lines = []
    for i, h in enumerate(history):
        cls = by_idx.get(i, {})
        agent = h.get("role", "unknown")
        atype = cls.get("action_type", "?")
        state = (cls.get("state", "") or h.get("content", ""))[:80].replace("\n", " ")
        lines.append(f"{i:3d} | {agent:32s} | {atype:14s} | {state}")
    return "\n".join(lines)


def merge_consecutive(planning_idxs: List[int], gap: int = 2) -> List[int]:
    """Collapse consecutive planning indices within `gap` messages of each other.

    Magentic-One emits outer+inner ledger steps back-to-back; both are tagged as
    'plan' but together represent one planning event. Keep only the first.
    """
    if not planning_idxs:
        return []
    merged = [planning_idxs[0]]
    for p in planning_idxs[1:]:
        if p - merged[-1] > gap:
            merged.append(p)
    return merged


def trials_from_planning(planning_idxs: List[int], n_steps: int) -> List[Tuple[int, int]]:
    """Convert planning indices into trial spans [start, end)."""
    if not planning_idxs or planning_idxs[0] != 0:
        planning_idxs = [0] + [p for p in planning_idxs if p != 0]
    spans = []
    for i, p in enumerate(planning_idxs):
        end = planning_idxs[i + 1] if i + 1 < len(planning_idxs) else n_steps
        spans.append((p, end))
    return spans


def find_trial(spans: List[Tuple[int, int]], idx: int) -> Optional[int]:
    for ti, (s, e) in enumerate(spans):
        if s <= idx < e:
            return ti
    return None


def segment_trace(
    history: list,
    classified: list,
    trace_id,
    subset: str = "",
    cache_dir: Optional[Path] = None,
    client=None,
    model: str = "gpt-4o-mini",
    merge_gap: int = 2,
) -> dict:
    """Segment a trace into trials. Returns
        {"planning_idxs": [...], "trial_spans": [(s,e), ...], "merged_idxs": [...]}.
    Cached to <cache_dir>/<subset>_<trace_id>.json.
    """
    cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{subset}_{trace_id}.json"

    if cache_file.exists():
        with open(cache_file) as f:
            cached = json.load(f)
        if cached.get("n_steps") == len(history):
            return cached

    if client is None:
        from openai import OpenAI
        client = OpenAI()

    trace_lines = build_trace_lines(history, classified)
    prompt = SEGMENTER_PROMPT.format(n_steps=len(history), trace_lines=trace_lines)

    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        if raw.startswith("json"):
            raw = raw[4:].strip()

    try:
        planning_raw = json.loads(raw)
    except json.JSONDecodeError:
        planning_raw = []

    planning_idxs = sorted(set(int(x) for x in planning_raw if 0 <= int(x) < len(history)))
    merged = merge_consecutive(planning_idxs, gap=merge_gap)
    spans = trials_from_planning(merged, len(history))

    result = {
        "trace_id": trace_id,
        "subset": subset,
        "n_steps": len(history),
        "planning_idxs": planning_idxs,
        "merged_idxs": merged,
        "trial_spans": spans,
    }
    with open(cache_file, "w") as f:
        json.dump(result, f, indent=2)
    return result
