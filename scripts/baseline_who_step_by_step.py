"""Faithful re-implementation of Who&When `step_by_step` (utils.py:111-184).

Reproduces the paper's per-step iteration with a single LLM and first-Yes-wins
selection rule, but routes through our v2 LLM endpoints (Gemini-3-flash-preview,
Qwen3-next-80b, GPT-OSS-120b) so the ablation against our own Method 2 controls
for LLM identity.

For each trace:
  - iterate `history` in order (NO action-only filtering — matches the paper)
  - send the per-step prompt asking 'is this most recent step an error? (Yes/No)'
  - first response that starts with '1. yes' wins; record (predicted_step, predicted_agent)
  - if no Yes by end of trace: predicted_step = -1

Output (one JSON file per (subset, model)):
  data/baselines/who_step_by_step/<subset>/<model>.json
    [{trace_id, gt_step, gt_agent, predicted_step, predicted_agent,
      n_queries, raw_responses}]

Score with `scripts/score_baseline_step_by_step.py` (separate file).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from _who_baseline_common import ChatModel, VertexJSONChat, VertexMaaSChat, build_chat, load_subset_rows  # noqa: E402,F401


# ---------------------------------------------------------------------------
# Faithful step_by_step prompt — verbatim from Who&When utils.py:141-150.
# ---------------------------------------------------------------------------

def build_step_prompt(problem: str, ground_truth: str,
                      conversation_history: str, idx: int, agent_name: str) -> str:
    return (
        "You are an AI assistant tasked with evaluating the correctness of each step "
        "in an ongoing multi-agent conversation aimed at solving a real-world problem. "
        f"The problem being addressed is: {problem}. "
        f"The Answer for the problem is: {ground_truth}\n"
        f"Here is the conversation history up to the current step:\n{conversation_history}\n"
        f"The most recent step ({idx}) was by '{agent_name}'.\n"
        "Your task is to determine whether this most recent agent's action (Step "
        f"{idx}) contains an error that could hinder the problem-solving process or "
        "lead to an incorrect solution. "
        "Please respond with 'Yes' or 'No' and provide a clear explanation for your "
        "judgment. "
        "Note: Please avoid being overly critical in your evaluation. Focus on errors "
        "that clearly derail the process."
        "Respond ONLY in the format: 1. Yes/No.\n2. Reason: [Your explanation here]"
    )


def step_by_step_one_trace(chat: ChatModel, trace_row: Dict, is_handcrafted: bool,
                            max_tokens: int = 512) -> Dict:
    """Run faithful step_by_step on one trace. Returns dict with prediction + log."""
    history = trace_row["history"]
    problem = trace_row.get("question", "")
    ground_truth = trace_row.get("groundtruth", trace_row.get("ground_truth", ""))
    index_agent = "role" if is_handcrafted else "name"

    convo = ""
    raw_responses: List[Dict] = []
    predicted_step = -1
    predicted_agent = ""

    for idx, entry in enumerate(history):
        agent_name = entry.get(index_agent, "Unknown Agent")
        content = entry.get("content", "") or ""
        convo += f"Step {idx} - {agent_name}: {content}\n"
        prompt = build_step_prompt(problem, ground_truth, convo, idx, agent_name)
        try:
            answer = chat.chat(prompt, max_tokens=max_tokens) or ""
        except Exception as e:
            raw_responses.append({"step": idx, "error": str(e)})
            break
        raw_responses.append({"step": idx, "agent": agent_name,
                              "answer": answer[:600]})  # truncate to keep file size sane
        norm = answer.lower().strip()
        if norm.startswith("1. yes") or norm.startswith("1.yes") or norm.startswith("1: yes"):
            predicted_step = idx
            predicted_agent = agent_name
            break

    return {
        "trace_id": trace_row["_trace_id"],
        "gt_step": trace_row["_gt_step"],
        "gt_agent": trace_row["_gt_agent"],
        "predicted_step": predicted_step,
        "predicted_agent": predicted_agent,
        "n_queries": len(raw_responses),
        "raw_responses": raw_responses,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated"], required=True)
    ap.add_argument("--config", required=True,
                    help="Path to ensemble JSON (we'll iterate over discriminators).")
    ap.add_argument("--model-index", type=int, default=None,
                    help="If set, only run discriminator at this index (0/1/2). "
                         "Default: run all discriminators sequentially.")
    ap.add_argument("--output-root", default=None,
                    help="Default: data/baselines/who_step_by_step/<subset>/")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only first N traces")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel traces per LLM (each trace is sequential within itself)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--resume", action="store_true",
                    help="skip traces already present in output JSON")
    args = ap.parse_args()

    is_handcrafted = (args.subset == "Hand-Crafted")
    rows = load_subset_rows(args.subset)
    if args.limit > 0:
        rows = rows[:args.limit]
    print(f"Loaded {len(rows)} scorable traces from {args.subset}")

    with open(args.config) as f:
        cfg = json.load(f)
    specs = cfg["discriminators"] if isinstance(cfg, dict) else cfg
    if args.model_index is not None:
        specs = [specs[args.model_index]]

    out_root = Path(args.output_root) if args.output_root else \
        ROOT / "data" / "baselines" / "who_step_by_step" / args.subset
    out_root.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        # Use a clean filesystem-safe name based on the model.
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
                pool.submit(step_by_step_one_trace, chat, r, is_handcrafted, args.max_tokens): r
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
                # Sort + persist after each completion.
                results_sorted = sorted(results, key=lambda x: x["trace_id"])
                with open(out_path, "w") as fout:
                    json.dump(results_sorted, fout, indent=2)
                hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
                elapsed = time.time() - t0
                print(f"  [{i}/{len(todo)}] tid={r['_trace_id']:>3d} "
                      f"pred_step={res['predicted_step']:>3d} gt={res['gt_step']:>3d} "
                      f"n_q={res['n_queries']:>3d}  "
                      f"running step-acc: {hits}/{len(results)} = {hits/len(results):.3f}  "
                      f"({elapsed:.0f}s)")

        n = len(results)
        hits = sum(1 for x in results if x["predicted_step"] == x["gt_step"])
        print(f"\n=== {chat.id} on {args.subset} ===")
        print(f"  n={n}  Acc_step = {hits}/{n} = {hits/n:.3f}")
        print(f"  saved to {out_path}")


if __name__ == "__main__":
    main()
