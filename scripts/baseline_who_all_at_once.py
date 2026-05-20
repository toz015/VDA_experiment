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
    ap.add_argument("--limit", type=int, default=0,
                    help="evaluate only first N traces")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--resume", action="store_true",
                    help="skip traces already present in output JSON")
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
