# Who&When all_at_once and binary_search baselines — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two more Who&When baselines (`all_at_once`, `binary_search`) faithful to https://github.com/mingyin1/Agents_Failure_Attribution, plus a unified scorer; refactor the existing `baseline_who_step_by_step.py` to share its Vertex chat backends without changing behavior.

**Architecture:** Extract `ChatModel`, `VertexJSONChat`, `VertexMaaSChat`, `build_chat`, and `load_subset_rows` from `baseline_who_step_by_step.py` into `scripts/_who_baseline_common.py`. Add two parallel per-LLM driver scripts that mirror step_by_step's shape (per-trace JSON, `--resume`, ThreadPoolExecutor). Add one scorer that handles all three baselines plus the existing Method-2/VCG context rows.

**Tech Stack:** Python 3, numpy, datasets (HuggingFace), Google GenAI SDK (Gemini via Vertex), OpenAI SDK (Vertex MaaS OpenAI-compat endpoint).

**Spec:** `docs/superpowers/specs/2026-05-20-who-baselines-all-at-once-and-binary-search-design.md`

**Paper reference:** `Automated_FA/Lib/utils.py` in `mingyin1/Agents_Failure_Attribution`, cloned locally for this work at `/tmp/who_when_paper`.

---

## File map

- Create: `scripts/_who_baseline_common.py` — shared backends + HF loader.
- Modify: `scripts/baseline_who_step_by_step.py` — replace inline classes with import; remove now-duplicated definitions.
- Create: `scripts/baseline_who_all_at_once.py` — driver for `all_at_once`.
- Create: `scripts/baseline_who_binary_search.py` — driver for `binary_search`.
- Create: `scripts/score_baseline_who.py` — unified scorer.
- Create: `tests/test_who_baseline_parsers.py` — parser-only tests (no LLM calls).
- Outputs (created at run time, not in this plan):
  - `data/baselines/who_all_at_once/<subset>/<model>.json`
  - `data/baselines/who_binary_search/<subset>/<model>.json`

---

## Task 1: Extract shared chat backends into `_who_baseline_common.py`

**Files:**
- Create: `scripts/_who_baseline_common.py`
- Modify: `scripts/baseline_who_step_by_step.py` (lines 34–149 and the `load_subset_rows` block)

- [ ] **Step 1.1: Create the new common module by copying definitions verbatim**

Create `scripts/_who_baseline_common.py` with this content (exact code; copied without behavioral changes from `baseline_who_step_by_step.py`):

```python
"""Shared chat backends + HF subset loader for the Who&When baselines.

Used by:
  - scripts/baseline_who_step_by_step.py
  - scripts/baseline_who_all_at_once.py
  - scripts/baseline_who_binary_search.py

Reuses Vertex auth machinery from vda/discriminator.py implicitly via the
same SDK calls. No prompt logic lives here — only transport.
"""

import time
from typing import Dict, List, Optional


class ChatModel:
    id: str

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        raise NotImplementedError


class VertexJSONChat(ChatModel):
    """Gemini via google-genai. Free-form text output (NOT JSON mode)."""

    def __init__(self, model: str, project: str, location: str = "global",
                 temperature: float = 0.2, thinking_budget: Optional[int] = 0,
                 timeout_ms: int = 60000, max_retries: int = 8):
        self.id = f"vertex_json/{model}@T={temperature}"
        self.model_name = model
        self.temperature = temperature
        self.max_retries = max_retries

        from google import genai
        from google.genai import types as genai_types
        self._types = genai_types
        self._client = genai.Client(
            vertexai=True, project=project, location=location,
            http_options=genai_types.HttpOptions(timeout=timeout_ms),
        )
        self._tb = thinking_budget

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        cfg_kwargs = dict(temperature=self.temperature, max_output_tokens=max_tokens)
        if self._tb is not None:
            cfg_kwargs["thinking_config"] = self._types.ThinkingConfig(thinking_budget=self._tb)
        cfg = self._types.GenerateContentConfig(**cfg_kwargs)

        last_exc = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self.model_name, contents=prompt, config=cfg,
                )
                return resp.text or ""
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                rate = "429" in msg or "resource_exhausted" in msg or ("rate" in msg and "limit" in msg)
                wait = min(60, 8 * (2 ** min(attempt, 3))) if rate else (1.5 ** attempt)
                time.sleep(wait)
        raise last_exc


class VertexMaaSChat(ChatModel):
    """Qwen / GPT-OSS via Vertex MaaS OpenAI-compat endpoint."""

    def __init__(self, model: str, project: str, location: str = "global",
                 temperature: float = 0.2, max_retries: int = 10):
        self.id = f"vertex_maas/{model}@T={temperature}"
        self.model = model
        self.project = project
        self.location = location
        self.temperature = temperature
        self.max_retries = max_retries

        from google.auth import default as auth_default
        from google.auth.transport.requests import Request
        from openai import OpenAI
        self._auth_default = auth_default
        self._auth_request = Request
        self._OpenAI = OpenAI
        self._creds, _ = auth_default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not self._creds.valid:
            self._creds.refresh(self._auth_request())
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        self._base_url = f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi"
        self._client = OpenAI(api_key=self._creds.token, base_url=self._base_url)

    def _rebuild(self):
        if not self._creds.valid:
            self._creds.refresh(self._auth_request())
        self._client = self._OpenAI(api_key=self._creds.token, base_url=self._base_url)

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        last_exc = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model, temperature=self.temperature,
                    max_completion_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                rate = "429" in msg or "resource_exhausted" in msg or ("rate" in msg and "limit" in msg)
                if "auth" in msg or "401" in msg or "expired" in msg:
                    try:
                        self._rebuild()
                    except Exception:
                        pass
                wait = min(60, 8 * (2 ** min(attempt, 3))) if rate else (1.5 ** attempt)
                time.sleep(wait)
        raise last_exc


def build_chat(spec: Dict) -> ChatModel:
    p = spec["provider"]
    if p == "vertex_json":
        return VertexJSONChat(
            model=spec["model"], project=spec["project"],
            location=spec.get("location", "global"),
            temperature=spec.get("temperature", 0.2),
            thinking_budget=spec.get("thinking_budget", 0),
        )
    if p == "vertex_maas":
        return VertexMaaSChat(
            model=spec["model"], project=spec["project"],
            location=spec.get("location", "global"),
            temperature=spec.get("temperature", 0.2),
        )
    raise ValueError(f"Unsupported provider for chat baseline: {p}")


def load_subset_rows(subset: str) -> List[Dict]:
    """Load HF subset, attach (trace_id, gt_step, gt_agent), filter mistake_step != None."""
    from datasets import load_dataset
    ds = load_dataset("Kevin355/Who_and_When", subset)["train"]
    rows = []
    for tid, r in enumerate(ds):
        ms = r.get("mistake_step")
        if ms is None:
            continue
        rows.append({
            **r,
            "_trace_id": tid,
            "_gt_step": int(ms),
            "_gt_agent": r["mistake_agent"],
        })
    return rows
```

- [ ] **Step 1.2: Refactor `baseline_who_step_by_step.py` to import from the new module**

Replace lines 34–149 (`# Free-form chat backends` through `def build_chat`) AND the `load_subset_rows` definition (lines 222–237) with a single import block near the top of the file:

```python
from _who_baseline_common import ChatModel, VertexJSONChat, VertexMaaSChat, build_chat, load_subset_rows  # noqa: E402,F401
```

Place this import **after** the `sys.path.insert(0, str(ROOT))` line (line 31), so `scripts/` is on the path. The rest of the file (`build_step_prompt`, `step_by_step_one_trace`, `main`) is unchanged.

Verify the file still imports cleanly:

```bash
python -c "import sys; sys.path.insert(0, 'scripts'); import baseline_who_step_by_step"
```

Expected: no output, exit 0. If `ImportError: No module named '_who_baseline_common'`, your `sys.path.insert` is missing.

- [ ] **Step 1.3: Sanity-check that step_by_step runs in dry-mode (no API call)**

Run:

```bash
python scripts/baseline_who_step_by_step.py --help
```

Expected: argparse help text printed; exit 0. Any `ImportError` here means the refactor broke something.

- [ ] **Step 1.4: Commit**

```bash
git add scripts/_who_baseline_common.py scripts/baseline_who_step_by_step.py
git commit -m "refactor: extract Who&When baseline chat backends into _who_baseline_common"
```

---

## Task 2: Parser-only test file (no LLM calls)

**Files:**
- Create: `tests/test_who_baseline_parsers.py`

These tests exercise the response parsers in isolation so we never need an API key to verify them. Implementation tasks 3 and 4 each reference these tests.

- [ ] **Step 2.1: Write the test file**

Create `tests/test_who_baseline_parsers.py`:

```python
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
```

- [ ] **Step 2.2: Run the tests — they MUST fail (modules don't exist yet)**

Run:

```bash
pytest tests/test_who_baseline_parsers.py -v
```

Expected: every test errors with `ModuleNotFoundError: No module named 'baseline_who_all_at_once'` (and `'baseline_who_binary_search'`). This is the red phase — proves the tests would catch a missing implementation.

- [ ] **Step 2.3: Commit**

```bash
git add tests/test_who_baseline_parsers.py
git commit -m "test: add parser tests for all_at_once and binary_search baselines"
```

---

## Task 3: Implement `baseline_who_all_at_once.py`

**Files:**
- Create: `scripts/baseline_who_all_at_once.py`
- Test: `tests/test_who_baseline_parsers.py` (the `all_at_once_*` tests)

The prompt is transcribed verbatim from `Automated_FA/Lib/utils.py:73-93`. One LLM call per trace.

- [ ] **Step 3.1: Write the driver script**

Create `scripts/baseline_who_all_at_once.py`:

```python
"""Faithful re-implementation of Who&When `all_at_once` (utils.py:47-107).

Single LLM call per trace: send the entire history and ask the LLM to identify
the mistake step + agent + reason in a structured response. We route through
the same v2 LLM endpoints (Gemini-3-flash-preview, Qwen3-next-80b,
GPT-OSS-120b) used by baseline_who_step_by_step.py so model identity is held
constant across baselines.

For each trace:
  - join full history as '{agent_name}: {content}' per line (no Step N prefix,
    matching the paper)
  - send the all_at_once prompt
  - parse (predicted_step, predicted_agent) from the response

Output (one JSON file per (subset, model)):
  data/baselines/who_all_at_once/<subset>/<model>.json
    [{trace_id, gt_step, gt_agent, predicted_step, predicted_agent, raw_response}]

Score with `scripts/score_baseline_who.py`.
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from _who_baseline_common import ChatModel, build_chat, load_subset_rows  # noqa: E402


# ---------------------------------------------------------------------------
# Faithful all_at_once prompt — verbatim from Who&When utils.py:73-93.
# ---------------------------------------------------------------------------

def build_all_at_once_prompt(problem: str, ground_truth: str, chat_content: str) -> str:
    return (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem. "
        f"The problem is:  {problem}\n"
        f"The Answer for the problem is: {ground_truth}\n"
        "Identify which agent made an error, at which step, and explain the reason for the error. "
        "Here's the conversation:\n\n" + chat_content +
        "\n\nBased on this conversation, please predict the following:\n"
        "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
        "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows: "
        """
        {
            "agent a": "xx",
            "agent b": "xxxx",
            "agent c": "xxxxx",
            "agent a": "xxxxxxx"
        },
        """
        "each entry represents a 'step' where an agent provides input. The 'x' symbolizes the speech of each agent. If the mistake is in agent c's speech, the step number is 2. If the second speech by 'agent a' contains the mistake, the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
        "3. The reason for your prediction."
        "Please answer in the format: Agent Name: (Your prediction)\n Step Number: (Your prediction)\n Reason for Mistake: \n"
    )


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

_STEP_RE = re.compile(r"step\s*number\s*[:\-]?\s*(?:\*\*\s*)?(?:step\s*)?(-?\d+)", re.IGNORECASE)
_AGENT_RE = re.compile(r"agent\s*name\s*[:\-]?\s*(?:\*\*\s*)?(.+?)\s*(?:\n|$)", re.IGNORECASE)


def parse_all_at_once_response(response: str) -> Tuple[int, str]:
    """Return (predicted_step, predicted_agent).

    Falls back to (-1, '') on missing fields. Markdown bold (`**`) is stripped
    from matched values.
    """
    if not response:
        return -1, ""

    text = response

    step = -1
    m = _STEP_RE.search(text)
    if m:
        try:
            step = int(m.group(1))
        except ValueError:
            step = -1

    agent = ""
    m = _AGENT_RE.search(text)
    if m:
        agent = m.group(1).strip().strip("*").strip(":").strip()

    return step, agent


# ---------------------------------------------------------------------------
# Per-trace runner
# ---------------------------------------------------------------------------

def all_at_once_one_trace(chat: ChatModel, trace_row: Dict, is_handcrafted: bool,
                          max_tokens: int = 1024) -> Dict:
    history = trace_row["history"]
    problem = trace_row.get("question", "")
    ground_truth = trace_row.get("groundtruth", trace_row.get("ground_truth", ""))
    index_agent = "role" if is_handcrafted else "name"

    chat_content = "\n".join(
        f"{entry.get(index_agent, 'Unknown Agent')}: {entry.get('content', '')}"
        for entry in history
    )
    prompt = build_all_at_once_prompt(problem, ground_truth, chat_content)

    try:
        answer = chat.chat(prompt, max_tokens=max_tokens) or ""
    except Exception as e:
        return {
            "trace_id": trace_row["_trace_id"],
            "gt_step": trace_row["_gt_step"],
            "gt_agent": trace_row["_gt_agent"],
            "predicted_step": -1,
            "predicted_agent": "",
            "raw_response": f"<error: {e!r}>",
        }

    step, agent = parse_all_at_once_response(answer)
    return {
        "trace_id": trace_row["_trace_id"],
        "gt_step": trace_row["_gt_step"],
        "gt_agent": trace_row["_gt_agent"],
        "predicted_step": step,
        "predicted_agent": agent,
        "raw_response": answer[:2000],   # cap file size
    }


# ---------------------------------------------------------------------------
# Driver (mirrors baseline_who_step_by_step.py's main)
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated"], required=True)
    ap.add_argument("--config", required=True,
                    help="Ensemble JSON; iterate over discriminators.")
    ap.add_argument("--model-index", type=int, default=None,
                    help="If set, only run discriminator at this index. Default: all.")
    ap.add_argument("--output-root", default=None,
                    help="Default: data/baselines/who_all_at_once/<subset>/")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    is_handcrafted = (args.subset == "Hand-Crafted")
    rows = load_subset_rows(args.subset)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} scorable traces from {args.subset}")

    with open(args.config) as f:
        cfg = json.load(f)
    specs = cfg["discriminators"] if isinstance(cfg, dict) else cfg
    if args.model_index is not None:
        specs = [specs[args.model_index]]

    out_root = Path(args.output_root) if args.output_root else \
        ROOT / "data" / "baselines" / "who_all_at_once" / args.subset
    out_root.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        safe = spec["model"].replace("/", "_")
        out_path = out_root / f"{safe}.json"

        existing = []
        done_ids = set()
        if args.resume and out_path.exists():
            existing = json.load(open(out_path))
            done_ids = {r["trace_id"] for r in existing}
            print(f"  resume: {len(done_ids)} traces already done in {out_path.name}")

        chat = build_chat(spec)
        print(f"\n>>> Running {chat.id} on {args.subset} (workers={args.workers})")

        todo = [r for r in rows if r["_trace_id"] not in done_ids]
        results = list(existing)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(all_at_once_one_trace, chat, r, is_handcrafted, args.max_tokens): r
                for r in todo
            }
            for i, fut in enumerate(as_completed(futures), 1):
                r = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    print(f"  [{r['_trace_id']}] FAILED: {e}")
                    continue
                results.append(res)
                results_sorted = sorted(results, key=lambda x: x["trace_id"])
                with open(out_path, "w") as fout:
                    json.dump(results_sorted, fout, indent=2)
                hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
                elapsed = time.time() - t0
                print(f"  [{i}/{len(todo)}] tid={r['_trace_id']:>3d} "
                      f"pred_step={res['predicted_step']:>3d} gt={res['gt_step']:>3d}  "
                      f"running step-acc: {hits}/{len(results)} = {hits/len(results):.3f}  "
                      f"({elapsed:.0f}s)")

        n = len(results)
        hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
        print(f"\n=== {chat.id} on {args.subset} ===")
        print(f"  n={n}  Acc_step = {hits}/{n} = {hits/n if n else 0:.3f}")
        print(f"  saved to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3.2: Run the `all_at_once_*` parser tests — they MUST pass**

```bash
pytest tests/test_who_baseline_parsers.py -k all_at_once -v
```

Expected: 6 tests pass.

- [ ] **Step 3.3: Smoke-test the CLI (no API call)**

```bash
python scripts/baseline_who_all_at_once.py --help
```

Expected: argparse help text, exit 0.

- [ ] **Step 3.4: Commit**

```bash
git add scripts/baseline_who_all_at_once.py
git commit -m "feat: add Who&When all_at_once baseline"
```

---

## Task 4: Implement `baseline_who_binary_search.py`

**Files:**
- Create: `scripts/baseline_who_binary_search.py`
- Test: `tests/test_who_baseline_parsers.py` (the `binary_*` tests)

Prompt and recursion are transcribed verbatim from `Automated_FA/Lib/utils.py:189-296`. The only deviation: the ambiguous-response tiebreak uses a seeded RNG `Random((trace_id, start, end))` so runs are reproducible.

- [ ] **Step 4.1: Write the driver script**

Create `scripts/baseline_who_binary_search.py`:

```python
"""Faithful re-implementation of Who&When `binary_search` (utils.py:189-296).

Recursive binary search for the mistake step. At each level the LLM is shown
a segment and asked whether the error is in the upper or lower half. Total
calls per trace: ~log2(T).

Deviation from the paper: ambiguous responses use a seeded RNG so runs are
reproducible (the paper uses Python's global RNG).

Output (one JSON file per (subset, model)):
  data/baselines/who_binary_search/<subset>/<model>.json
    [{trace_id, gt_step, gt_agent, predicted_step, predicted_agent,
      n_queries, raw_responses: [{start, end, answer}, ...]}]

Score with `scripts/score_baseline_who.py`.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from _who_baseline_common import ChatModel, build_chat, load_subset_rows  # noqa: E402


# ---------------------------------------------------------------------------
# Faithful prompt — verbatim from Who&When utils.py:189-199.
# ---------------------------------------------------------------------------

def build_binary_search_prompt(problem: str, answer: str, chat_segment_content: str,
                               range_description: str, upper_half_desc: str,
                               lower_half_desc: str) -> str:
    return (
        "You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.\n"
        "Your primary task is to identify the location of the most critical mistake within the provided segment. Determine which half of the segment contains the single step where this crucial error occurs, ultimately leading to the failure in resolving the user’s query.\n"
        f"The problem to address is as follows: {problem}\n"
        f"The Answer for the problem is: {answer}\n"
        f"Review the following conversation segment {range_description}:\n\n{chat_segment_content}\n\n"
        f"Based on your analysis, predict whether the most critical error is more likely to be located in the upper half ({upper_half_desc}) or the lower half ({lower_half_desc}) of this segment.\n"
        "Please provide your prediction by responding with ONLY 'upper half' or 'lower half'. Remember, your answer should be based on identifying the mistake that directly contributes to the failure in resolving the user's query. If no single clear error is evident, consider the step you believe is most responsible for the failure, allowing for subjective judgment, and base your answer on that."
    )


# ---------------------------------------------------------------------------
# Response classifier
# ---------------------------------------------------------------------------

def classify_half(response: str) -> Optional[str]:
    """Return 'upper', 'lower', or None for ambiguous."""
    if not response:
        return None
    t = response.lower()
    has_upper = "upper half" in t
    has_lower = "lower half" in t
    if has_upper and not has_lower:
        return "upper"
    if has_lower and not has_upper:
        return "lower"
    return None


# ---------------------------------------------------------------------------
# Recursive search
# ---------------------------------------------------------------------------

def find_error_step_recursive(
    chat: ChatModel,
    chat_history: List[Dict],
    problem: str,
    answer: str,
    start: int,
    end: int,
    is_handcrafted: bool,
    max_tokens: int,
    trace_id: int,
    raw_log: List[Dict],
) -> int:
    """Return the predicted step index; appends one entry to raw_log per LLM call."""
    if start >= end:
        return start

    index_agent = "role" if is_handcrafted else "name"
    segment = chat_history[start: end + 1]
    chat_content = "\n".join(
        f"{e.get(index_agent, 'Unknown Agent')}: {e.get('content', '')}" for e in segment
    )
    mid = start + (end - start) // 2
    range_desc = f"from step {start} to step {end}"
    upper_desc = f"from step {start} to step {mid}"
    lower_desc = f"from step {mid + 1} to step {end}"

    prompt = build_binary_search_prompt(
        problem, answer, chat_content, range_desc, upper_desc, lower_desc,
    )
    try:
        result = chat.chat(prompt, max_tokens=max_tokens) or ""
    except Exception as e:
        raw_log.append({"start": start, "end": end, "answer": f"<error: {e!r}>"})
        # On API failure, return the lowest plausible step in the current segment.
        return start

    raw_log.append({"start": start, "end": end, "answer": result[:600]})

    half = classify_half(result)
    if half is None:
        # Seeded tiebreak so identical inputs give identical answers.
        rng = random.Random((trace_id, start, end))
        half = "upper" if rng.randint(0, 1) == 0 else "lower"

    if half == "upper":
        return find_error_step_recursive(
            chat, chat_history, problem, answer, start, mid,
            is_handcrafted, max_tokens, trace_id, raw_log,
        )
    new_start = min(mid + 1, end)
    return find_error_step_recursive(
        chat, chat_history, problem, answer, new_start, end,
        is_handcrafted, max_tokens, trace_id, raw_log,
    )


# ---------------------------------------------------------------------------
# Per-trace runner
# ---------------------------------------------------------------------------

def binary_search_one_trace(chat: ChatModel, trace_row: Dict, is_handcrafted: bool,
                            max_tokens: int = 256) -> Dict:
    history = trace_row["history"]
    problem = trace_row.get("question", "")
    ground_truth = trace_row.get("groundtruth", trace_row.get("ground_truth", ""))
    index_agent = "role" if is_handcrafted else "name"

    raw_log: List[Dict] = []
    if not history:
        return {
            "trace_id": trace_row["_trace_id"],
            "gt_step": trace_row["_gt_step"],
            "gt_agent": trace_row["_gt_agent"],
            "predicted_step": -1,
            "predicted_agent": "",
            "n_queries": 0,
            "raw_responses": [],
        }

    predicted_step = find_error_step_recursive(
        chat=chat,
        chat_history=history,
        problem=problem,
        answer=ground_truth,
        start=0,
        end=len(history) - 1,
        is_handcrafted=is_handcrafted,
        max_tokens=max_tokens,
        trace_id=trace_row["_trace_id"],
        raw_log=raw_log,
    )
    predicted_agent = history[predicted_step].get(index_agent, "") if 0 <= predicted_step < len(history) else ""

    return {
        "trace_id": trace_row["_trace_id"],
        "gt_step": trace_row["_gt_step"],
        "gt_agent": trace_row["_gt_agent"],
        "predicted_step": predicted_step,
        "predicted_agent": predicted_agent,
        "n_queries": len(raw_log),
        "raw_responses": raw_log,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated"], required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-index", type=int, default=None)
    ap.add_argument("--output-root", default=None,
                    help="Default: data/baselines/who_binary_search/<subset>/")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2,
                    help="Lower default than step_by_step/all_at_once — each "
                         "binary_search trace is ~log2(T) sequential API calls.")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    is_handcrafted = (args.subset == "Hand-Crafted")
    rows = load_subset_rows(args.subset)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} scorable traces from {args.subset}")

    with open(args.config) as f:
        cfg = json.load(f)
    specs = cfg["discriminators"] if isinstance(cfg, dict) else cfg
    if args.model_index is not None:
        specs = [specs[args.model_index]]

    out_root = Path(args.output_root) if args.output_root else \
        ROOT / "data" / "baselines" / "who_binary_search" / args.subset
    out_root.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        safe = spec["model"].replace("/", "_")
        out_path = out_root / f"{safe}.json"

        existing = []
        done_ids = set()
        if args.resume and out_path.exists():
            existing = json.load(open(out_path))
            done_ids = {r["trace_id"] for r in existing}
            print(f"  resume: {len(done_ids)} traces already done in {out_path.name}")

        chat = build_chat(spec)
        print(f"\n>>> Running {chat.id} on {args.subset} (workers={args.workers})")

        todo = [r for r in rows if r["_trace_id"] not in done_ids]
        results = list(existing)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(binary_search_one_trace, chat, r, is_handcrafted, args.max_tokens): r
                for r in todo
            }
            for i, fut in enumerate(as_completed(futures), 1):
                r = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    print(f"  [{r['_trace_id']}] FAILED: {e}")
                    continue
                results.append(res)
                results_sorted = sorted(results, key=lambda x: x["trace_id"])
                with open(out_path, "w") as fout:
                    json.dump(results_sorted, fout, indent=2)
                hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
                elapsed = time.time() - t0
                print(f"  [{i}/{len(todo)}] tid={r['_trace_id']:>3d} "
                      f"pred_step={res['predicted_step']:>3d} gt={res['gt_step']:>3d} "
                      f"n_q={res['n_queries']:>2d}  "
                      f"running step-acc: {hits}/{len(results)} = {hits/len(results):.3f}  "
                      f"({elapsed:.0f}s)")

        n = len(results)
        hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
        print(f"\n=== {chat.id} on {args.subset} ===")
        print(f"  n={n}  Acc_step = {hits}/{n} = {hits/n if n else 0:.3f}")
        print(f"  saved to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4.2: Run the `binary_*` parser tests — they MUST pass**

```bash
pytest tests/test_who_baseline_parsers.py -k binary -v
```

Expected: 7 tests pass (`classify_half` × 4 + `find_error_step_recursive` × 3).

- [ ] **Step 4.3: Smoke-test the CLI (no API call)**

```bash
python scripts/baseline_who_binary_search.py --help
```

Expected: argparse help text, exit 0.

- [ ] **Step 4.4: Run the full parser test file to confirm everything is green**

```bash
pytest tests/test_who_baseline_parsers.py -v
```

Expected: all 13 tests pass.

- [ ] **Step 4.5: Commit**

```bash
git add scripts/baseline_who_binary_search.py
git commit -m "feat: add Who&When binary_search baseline"
```

---

## Task 5: Unified scorer `score_baseline_who.py`

**Files:**
- Create: `scripts/score_baseline_who.py`

This scorer subsumes `score_baseline_step_by_step.py` and adds rows for the two new methods. The old scorer stays in place (do not delete).

- [ ] **Step 5.1: Write the scorer**

Create `scripts/score_baseline_who.py`:

```python
"""Aggregate Acc_step (and agent/joint) from Who&When baseline JSON outputs.

Reads:
  data/baselines/who_step_by_step/<subset>/*.json
  data/baselines/who_all_at_once/<subset>/*.json
  data/baselines/who_binary_search/<subset>/*.json

Prints a comparison table including:
  - per-LLM step / agent / joint accuracy for the selected method(s)
  - cross-LLM aggregator (first-Yes majority for step_by_step;
    mode-of-3 + >=2-agree filter for all_at_once and binary_search)
  - existing Method-2 raw .npz ensemble accuracy
  - existing VCG R5_eps10 step accuracy

Usage:
  python scripts/score_baseline_who.py --subset Hand-Crafted
  python scripts/score_baseline_who.py --subset Algorithm-Generated --method all_at_once
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


METHOD_DIRS = {
    "step_by_step":   "who_step_by_step",
    "all_at_once":    "who_all_at_once",
    "binary_search":  "who_binary_search",
}


def load_method(subset: str, method: str) -> Dict[str, List[Dict]]:
    """{model_safe_name: [trace_results]} for one (subset, method)."""
    out: Dict[str, List[Dict]] = {}
    base = ROOT / "data" / "baselines" / METHOD_DIRS[method] / subset
    if not base.exists():
        return out
    for p in sorted(base.glob("*.json")):
        out[p.stem] = json.load(open(p))
    return out


def per_llm_accs(rows: List[Dict]) -> Dict[str, float]:
    n = len(rows)
    if not n:
        return {"n": 0, "step": 0.0, "agent": 0.0, "joint": 0.0}
    step  = sum(1 for r in rows if r["predicted_step"]  == r["gt_step"])
    agent = sum(1 for r in rows if r.get("predicted_agent") == r["gt_agent"])
    joint = sum(1 for r in rows if r["predicted_step"]  == r["gt_step"] and r.get("predicted_agent") == r["gt_agent"])
    return {"n": n, "step": step / n, "agent": agent / n, "joint": joint / n,
            "step_hits": step, "agent_hits": agent, "joint_hits": joint}


# ---- step_by_step: first-Yes majority -----------------------------------

def first_yes_majority(per_llm_rows: Dict[str, List[Dict]], M_required: int) -> List[Dict]:
    """M-th smallest first-Yes step across the K LLMs (paper-style majority)."""
    by_tid: Dict[int, Dict[str, Dict]] = defaultdict(dict)
    for llm, rows in per_llm_rows.items():
        for r in rows:
            by_tid[r["trace_id"]][llm] = r

    out = []
    for tid, per_llm in by_tid.items():
        if len(per_llm) < M_required:
            continue
        gt_step = next(iter(per_llm.values()))["gt_step"]
        gt_agent = next(iter(per_llm.values()))["gt_agent"]
        first_yes = []
        for r in per_llm.values():
            ps = r["predicted_step"]
            first_yes.append(ps if ps >= 0 else float("inf"))
        first_yes.sort()
        mth = first_yes[M_required - 1]
        pred = int(mth) if mth != float("inf") else -1
        out.append({"trace_id": tid, "gt_step": gt_step, "gt_agent": gt_agent,
                    "predicted_step": pred})
    return out


# ---- all_at_once / binary_search: mode-of-3 aggregator -----------------

def mode_step(per_llm_rows: Dict[str, List[Dict]]) -> List[Dict]:
    """Mode of predicted_step across the K LLMs; tiebreak by smallest step."""
    by_tid: Dict[int, Dict[str, Dict]] = defaultdict(dict)
    for llm, rows in per_llm_rows.items():
        for r in rows:
            by_tid[r["trace_id"]][llm] = r

    out = []
    for tid, per_llm in by_tid.items():
        preds = [r["predicted_step"] for r in per_llm.values()]
        gt_step = next(iter(per_llm.values()))["gt_step"]
        gt_agent = next(iter(per_llm.values()))["gt_agent"]
        counts = Counter(preds)
        max_n = max(counts.values())
        winners = sorted(s for s, c in counts.items() if c == max_n)
        out.append({
            "trace_id": tid,
            "gt_step": gt_step,
            "gt_agent": gt_agent,
            "predicted_step": winners[0],
            "agreement": max_n,         # how many LLMs agreed
            "K": len(preds),
        })
    return out


# ---- carry-over context rows -------------------------------------------

def raw_ensemble_acc(subset: str):
    rdir = ROOT / "data" / "reports" / f"{subset}_hybrid_v2"
    files = sorted(rdir.glob("*.npz"), key=lambda p: int(p.stem))
    K, per_disc, ens, n, mids = None, None, 0, 0, None
    for f in files:
        z = np.load(f, allow_pickle=True)
        ms = z["mistake_step"].item() if hasattr(z["mistake_step"], "item") else z["mistake_step"]
        if ms is None:
            continue
        gt = int(ms)
        theta = np.asarray(z["theta_hat"], dtype=np.float64)
        if K is None:
            K = theta.shape[0]
            per_disc = np.zeros(K, dtype=int)
            mids = [str(m) for m in z["model_ids"]]
        n += 1
        for k in range(K):
            if int(np.argmax(theta[k])) == gt:
                per_disc[k] += 1
        if int(np.argmax(theta.mean(axis=0))) == gt:
            ens += 1
    return mids, per_disc, ens, n


def vcg_r5_eps10(subset: str) -> Optional[float]:
    p = ROOT / "data" / "reports" / f"{subset}_vcg" / "R5_eps10" / "summary.json"
    if not p.exists():
        return None
    return json.load(open(p))["Acc_step"]


# ---- printing -----------------------------------------------------------

def print_method(subset: str, method: str):
    baselines = load_method(subset, method)
    print(f"\n--- {method} ---")
    if not baselines:
        print(f"  no data at data/baselines/{METHOD_DIRS[method]}/{subset}/")
        return

    for name, rows in baselines.items():
        a = per_llm_accs(rows)
        print(f"  {name:<55s}  n={a['n']:>3d}  step={a['step']:.3f}  agent={a['agent']:.3f}  joint={a['joint']:.3f}")

    if len(baselines) >= 2:
        if method == "step_by_step":
            for M in (1, 2, len(baselines)):
                agg = first_yes_majority(baselines, M)
                n = len(agg)
                h = sum(1 for r in agg if r["predicted_step"] == r["gt_step"])
                print(f"  majority(M>={M}/{len(baselines)}) first-Yes{'':<29s}  step={h:>3d}/{n} = {h/n if n else 0:.3f}")
        else:
            agg = mode_step(baselines)
            n_all = len(agg)
            h_all = sum(1 for r in agg if r["predicted_step"] == r["gt_step"])
            agreed = [r for r in agg if r["agreement"] >= 2]
            n_ag = len(agreed)
            h_ag = sum(1 for r in agreed if r["predicted_step"] == r["gt_step"])
            print(f"  mode-of-{len(baselines)} (all traces){'':<35s}  step={h_all:>3d}/{n_all} = {h_all/n_all if n_all else 0:.3f}")
            print(f"  mode-of-{len(baselines)} (>=2 agree, n={n_ag}){'':<28s}  step={h_ag:>3d}/{n_ag} = {h_ag/n_ag if n_ag else 0:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated"], required=True)
    ap.add_argument("--method", choices=["step_by_step", "all_at_once", "binary_search", "all"],
                    default="all")
    args = ap.parse_args()

    print(f"\n=== {args.subset} ===\n")

    mids, per_disc, ens, n_raw = raw_ensemble_acc(args.subset)
    print("Method 2 (our prompt + soft P(A) + argmax over T):")
    if mids:
        for k, m in enumerate(mids):
            print(f"  disc[{k}] {m:<55s}  step={per_disc[k]:>3d}/{n_raw} = {per_disc[k]/n_raw:.3f}")
        print(f"  ensemble-mean argmax{'':<41s}  step={ens:>3d}/{n_raw} = {ens/n_raw:.3f}")

    vcg = vcg_r5_eps10(args.subset)
    if vcg is not None:
        print(f"  VCG R5_eps10 (best){'':<42s}  step={vcg:.3f}")

    if args.method == "all":
        for m in ("step_by_step", "all_at_once", "binary_search"):
            print_method(args.subset, m)
    else:
        print_method(args.subset, args.method)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5.2: Smoke-test against the existing `step_by_step` data**

```bash
python scripts/score_baseline_who.py --subset Hand-Crafted --method step_by_step
python scripts/score_baseline_who.py --subset Algorithm-Generated --method step_by_step
```

Expected: per-LLM rows and majority-vote rows, with the same step-accuracy values as `score_baseline_step_by_step.py` for the same subsets. (No `all_at_once`/`binary_search` data yet — that's fine.)

- [ ] **Step 5.3: Cross-check against the old scorer**

```bash
python scripts/score_baseline_step_by_step.py --subset Hand-Crafted > /tmp/old_hc.txt
python scripts/score_baseline_who.py --subset Hand-Crafted --method step_by_step > /tmp/new_hc.txt
diff <(grep -oE "step=[0-9]+/[0-9]+ = [0-9.]+" /tmp/old_hc.txt | sort) \
     <(grep -oE "step=[0-9]+/[0-9]+ = [0-9.]+" /tmp/new_hc.txt | sort)
```

Expected: no diff in the extracted accuracy values. If there is a diff, the new scorer is wrong and we fix it before moving on.

- [ ] **Step 5.4: Commit**

```bash
git add scripts/score_baseline_who.py
git commit -m "feat: add unified Who&When baseline scorer (step_by_step + all_at_once + binary_search)"
```

---

## Task 6: End-to-end smoke run with `--limit 3` (requires API access)

This task is opt-in — it requires the GCP auth used by the existing baseline. If you don't have credentials, **skip and document this in the PR**.

**Files:**
- No code changes.

- [ ] **Step 6.1: Run `all_at_once` on 3 HC traces**

```bash
python scripts/baseline_who_all_at_once.py --subset Hand-Crafted \
    --config configs/ensemble_v2_json.json \
    --model-index 0 --limit 3 --workers 1
```

Expected: prints 3 `[i/3]` progress lines, writes
`data/baselines/who_all_at_once/Hand-Crafted/gemini-3-flash-preview.json`
with 3 entries. Each entry has `predicted_step` (int, can be -1),
`predicted_agent` (string), and `raw_response`.

- [ ] **Step 6.2: Run `binary_search` on 3 HC traces**

```bash
python scripts/baseline_who_binary_search.py --subset Hand-Crafted \
    --config configs/ensemble_v2_json.json \
    --model-index 0 --limit 3 --workers 1
```

Expected: 3 progress lines including `n_q=<small int>`; output file at
`data/baselines/who_binary_search/Hand-Crafted/gemini-3-flash-preview.json`
with 3 entries. `n_queries` ≈ `ceil(log2(T))` for each trace.

- [ ] **Step 6.3: Score the smoke output**

```bash
python scripts/score_baseline_who.py --subset Hand-Crafted
```

Expected: three method sections print; `all_at_once` and `binary_search`
each show a single gemini row with `n=3`. (The mode-of-K aggregator is
skipped because only one LLM has data — that branch needs `len(baselines) >= 2`.)

- [ ] **Step 6.4: Delete the smoke output (or move it aside)**

The smoke outputs only cover 1 LLM × 3 traces and would skew a later full
run's `--resume`. Either delete or move:

```bash
rm -rf data/baselines/who_all_at_once data/baselines/who_binary_search
```

- [ ] **Step 6.5: Commit nothing**

Step 6 produces no committable artifacts. Move on to Task 7.

---

## Task 7: Full runs and final scoring

**Files:**
- No code changes.

This is the production run. It will burn API credits; budget accordingly
(~few hundred all_at_once + low thousands binary_search calls per subset
× 3 LLMs).

- [ ] **Step 7.1: Run `all_at_once` for all 3 LLMs on both subsets**

```bash
python scripts/baseline_who_all_at_once.py --subset Hand-Crafted \
    --config configs/ensemble_v2_json.json --workers 4
python scripts/baseline_who_all_at_once.py --subset Algorithm-Generated \
    --config configs/ensemble_v2_json.json --workers 4
```

Re-run with `--resume` if interrupted.

- [ ] **Step 7.2: Run `binary_search` for all 3 LLMs on both subsets**

```bash
python scripts/baseline_who_binary_search.py --subset Hand-Crafted \
    --config configs/ensemble_v2_json.json --workers 2
python scripts/baseline_who_binary_search.py --subset Algorithm-Generated \
    --config configs/ensemble_v2_json.json --workers 2
```

Re-run with `--resume` if interrupted.

- [ ] **Step 7.3: Print the comparison tables**

```bash
python scripts/score_baseline_who.py --subset Hand-Crafted
python scripts/score_baseline_who.py --subset Algorithm-Generated
```

Expected: a complete table per subset containing Method-2 rows, VCG row,
step_by_step rows (carried over), all_at_once rows, binary_search rows,
plus mode-of-3 aggregators for the new methods. Eyeball-compare the
per-LLM step accuracies to the Who&When paper's reported numbers — they
should be in the same ballpark (paper used GPT-4o; ours uses Gemini /
Qwen / GPT-OSS, so exact agreement isn't expected).

- [ ] **Step 7.4: Commit the result JSONs**

```bash
git add data/baselines/who_all_at_once data/baselines/who_binary_search
git commit -m "data: full all_at_once + binary_search baseline runs on HC + AG"
```

---

## Self-Review

**Spec coverage:**
- `scripts/_who_baseline_common.py` → Task 1.
- `scripts/baseline_who_all_at_once.py` → Task 3.
- `scripts/baseline_who_binary_search.py` → Task 4.
- `scripts/score_baseline_who.py` → Task 5.
- Modified `baseline_who_step_by_step.py` → Task 1.2.
- Parser tests → Task 2.
- All_at_once parser rules (regex for step + agent, -1 fallback) → Step 3.1 + Steps 2.1.
- Binary-search recursion + classifier + seeded tiebreak → Step 4.1 + Steps 2.1.
- Unified scorer with `--method` flag, cross-LLM aggregators, Method-2/VCG carry-over → Step 5.1.
- Reproduction commands → Tasks 6/7.
- Out-of-scope items (no test for the existing baselines, no `_make_api_call` port) → consistent with the plan: only parser tests are added.

**Placeholder scan:** No "TBD", "TODO", "similar to" references. Every step shows the code or the exact command.

**Type / name consistency:**
- `parse_all_at_once_response(response: str) -> Tuple[int, str]` — used in Task 3 implementation and Task 2 tests.
- `classify_half(response: str) -> Optional[str]` — used in Task 4 implementation and Task 2 tests.
- `find_error_step_recursive(chat, chat_history, problem, answer, start, end, is_handcrafted, max_tokens, trace_id, raw_log)` — signature is identical between the implementation in Task 4.1 and the tests in Task 2.1.
- `ChatModel`, `VertexJSONChat`, `VertexMaaSChat`, `build_chat`, `load_subset_rows` — defined in Task 1.1, imported in Tasks 1.2, 3.1, 4.1.
- Output keys (`trace_id`, `gt_step`, `gt_agent`, `predicted_step`, `predicted_agent`, `n_queries`, `raw_response(s)`) match between the writers (Tasks 3/4) and the scorer (Task 5).

No issues found.
