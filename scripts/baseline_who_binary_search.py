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
        "Your primary task is to identify the location of the most critical mistake within the provided segment. Determine which half of the segment contains the single step where this crucial error occurs, ultimately leading to the failure in resolving the user's query.\n"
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
        rng = random.Random(f"{trace_id},{start},{end}")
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
            with open(out_path) as f:
                existing = json.load(f)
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
