"""DoVer-style trial segmenter feasibility test.

For 5 Hand-Crafted traces, ask gpt-4o-mini to identify planning/re-planning
message indices. Build trial spans (each trial = [planning_idx, next_planning_idx)),
then check whether the ground-truth mistake_step falls inside exactly one trial.

Usage:
  python scripts/test_dover_segmenter.py --trace-ids 0,2,5,10,20
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip(); v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(Path.home() / ".openai.env")
_load_dotenv(ROOT / ".env")

from vda_datasets.who_and_when import load_who_and_when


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


def build_trace_lines(history, classified):
    """One short line per step: 'idx | agent | action_type | state[:80]'."""
    by_idx = {c["original_index"]: c for c in classified}
    lines = []
    for i, h in enumerate(history):
        cls = by_idx.get(i, {})
        agent = h.get("role", "unknown")
        atype = cls.get("action_type", "?")
        state = (cls.get("state", "") or h.get("content", ""))[:80].replace("\n", " ")
        lines.append(f"{i:3d} | {agent:32s} | {atype:14s} | {state}")
    return "\n".join(lines)


def call_segmenter(trace_lines: str, n_steps: int, model: str = "gpt-4o-mini"):
    from openai import OpenAI
    client = OpenAI()
    prompt = SEGMENTER_PROMPT.format(n_steps=n_steps, trace_lines=trace_lines)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = resp.choices[0].message.content.strip()
    # Strip code fences if present
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        if raw.startswith("json"):
            raw = raw[4:].strip()
    return json.loads(raw), raw


def trials_from_planning(planning_idxs, n_steps):
    """Convert sorted planning indices into a list of trial spans [start, end)."""
    if not planning_idxs or planning_idxs[0] != 0:
        # Ensure trial 1 starts at 0
        planning_idxs = [0] + [p for p in planning_idxs if p != 0]
    spans = []
    for i, p in enumerate(planning_idxs):
        end = planning_idxs[i + 1] if i + 1 < len(planning_idxs) else n_steps
        spans.append((p, end))
    return spans


def find_trial(spans, gt):
    for ti, (s, e) in enumerate(spans):
        if s <= gt < e:
            return ti
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-ids", default="0,2,5,10,20")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "step_cache"))
    args = ap.parse_args()

    target_ids = sorted(int(x) for x in args.trace_ids.split(","))

    print(f"Loading Hand-Crafted dataset ...")
    traces = load_who_and_when(subset="Hand-Crafted", action_only=False)
    by_id = {t.trace_id: t for t in traces}

    cache_dir = Path(args.cache_dir)
    results = []

    for tid in target_ids:
        if tid not in by_id:
            print(f"\n=== Trace {tid}: NOT FOUND ===")
            continue
        tr = by_id[tid]
        print(f"\n=== Trace {tid} (T={tr.T}, gt={tr.mistake_step}, agent={tr.mistake_agent}) ===")

        cache_file = cache_dir / f"Hand-Crafted_{tid}.json"
        if not cache_file.exists():
            print(f"  no classification cache — skipping")
            continue
        with open(cache_file) as f:
            classified = json.load(f)

        trace_lines = build_trace_lines(tr.history, classified)
        try:
            planning_idxs, raw = call_segmenter(trace_lines, tr.T, model=args.model)
        except Exception as e:
            print(f"  segmenter failed: {e}")
            continue

        spans = trials_from_planning(sorted(set(planning_idxs)), tr.T)
        gt_trial = find_trial(spans, tr.mistake_step)

        print(f"  planning_idxs = {planning_idxs}")
        print(f"  trials ({len(spans)}):")
        for ti, (s, e) in enumerate(spans):
            mark = " <-- gt here" if ti == gt_trial else ""
            print(f"    trial {ti}: [{s}, {e})  ({e - s} msgs){mark}")
        if gt_trial is None:
            print(f"  WARN: gt step {tr.mistake_step} not in any trial")

        results.append({
            "trace_id": tid,
            "T": tr.T,
            "gt": tr.mistake_step,
            "n_trials": len(spans),
            "trial_spans": spans,
            "gt_trial": gt_trial,
            "gt_on_boundary": tr.mistake_step in [s for s, _ in spans[1:]],
        })

    print("\n\n========== SUMMARY ==========")
    print(f"{'tid':<5} {'T':<4} {'gt':<5} {'n_trials':<10} {'gt_trial':<10} {'trial_size':<10} {'note'}")
    for r in results:
        if r["gt_trial"] is not None:
            s, e = r["trial_spans"][r["gt_trial"]]
            tsize = e - s
            note = "BOUNDARY" if r["gt_on_boundary"] else "ok"
        else:
            tsize = -1
            note = "GT MISSING"
        print(f"{r['trace_id']:<5} {r['T']:<4} {r['gt']:<5} {r['n_trials']:<10} "
              f"{str(r['gt_trial']):<10} {tsize:<10} {note}")

    n_ok = sum(1 for r in results if r["gt_trial"] is not None and not r["gt_on_boundary"])
    print(f"\n{n_ok}/{len(results)} traces have gt cleanly inside one trial.")


if __name__ == "__main__":
    main()
