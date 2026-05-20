# Who&When baselines: `all_at_once` and `binary_search`

**Date:** 2026-05-20
**Status:** Design approved (option a for backend extraction)

## Goal

Add two more baselines from the Who&When paper to sit alongside the existing
`step_by_step` baseline:

1. **all_at_once** — single LLM call per trace; the LLM identifies the mistake
   step and agent directly from the full conversation.
2. **binary_search** — recursive ~log₂(T) LLM calls per trace; each call asks
   which half of the current segment contains the mistake.

Both are transcribed verbatim from
`Automated_FA/Lib/utils.py` in https://github.com/mingyin1/Agents_Failure_Attribution
(lines 47–107 for `all_at_once`, 189–296 for `binary_search`), with the same
`index_agent = "role" if is_handcrafted else "name"` switch and the same
`ground_truth` field left in the prompt (as the paper does).

The LLM identity is the existing v2 ensemble: Gemini-3-flash-preview,
Qwen3-next-80b, GPT-OSS-120b, via the same Vertex Gemini / Vertex MaaS
clients used by `baseline_who_step_by_step.py`.

## Files

### New

- `scripts/_who_baseline_common.py`
  Shared `ChatModel`, `VertexJSONChat`, `VertexMaaSChat`, `build_chat`, plus
  `load_subset_rows` (the HF loader). Extracted from `baseline_who_step_by_step.py`
  with no behavioral changes.

- `scripts/baseline_who_all_at_once.py`
  Single-call-per-trace baseline. Output JSON per trace:
  ```
  {trace_id, gt_step, gt_agent, predicted_step, predicted_agent, raw_response}
  ```
  Saved to `data/baselines/who_all_at_once/<subset>/<model>.json`.

- `scripts/baseline_who_binary_search.py`
  Recursive search baseline. Output JSON per trace:
  ```
  {trace_id, gt_step, gt_agent, predicted_step, predicted_agent,
   n_queries, raw_responses: [{start, end, answer}, ...]}
  ```
  Saved to `data/baselines/who_binary_search/<subset>/<model>.json`.

- `scripts/score_baseline_who.py`
  Generalized scorer with `--method {step_by_step, all_at_once, binary_search, all}`.
  Default `all` prints one comparison table per subset including Method-2 raw
  ensemble argmax + VCG R5_eps10 rows.

### Modified

- `scripts/baseline_who_step_by_step.py`
  Replace inline `ChatModel`/`VertexJSONChat`/`VertexMaaSChat`/`build_chat`/
  `load_subset_rows` definitions with imports from `_who_baseline_common.py`.
  No prompt, parsing, output-path, or `--resume` semantics change. Existing
  JSON outputs remain valid.

### Unchanged

- `scripts/score_baseline_step_by_step.py` — keeps working until you decide
  to delete it. The new `score_baseline_who.py` is a superset; we will not
  delete the old scorer in this change.

## `all_at_once` details

Prompt verbatim from `utils.py:73-93`. Full chat history joined as
`"{agent_name}: {content}"` lines (no `Step N -` prefix, matching the paper).

Response parser (in order):

1. Step number: regex `Step Number:\s*(?:Step\s*)?(-?\d+)` (case-insensitive)
   on the response text. If miss, fall back to first standalone integer after
   the substring `step number`. If still miss, `predicted_step = -1`.
2. Agent name: regex `Agent Name:\s*(.+?)\s*(?:\n|$)`. Trimmed; if miss, `""`.

`-1` is recorded as a hard miss (will not match any real step).

One API call per trace per LLM. Concurrency: `ThreadPoolExecutor(max_workers=args.workers)`,
default 4 (matches step_by_step).

## `binary_search` details

Direct port of `_find_error_in_segment_recursive` and `_construct_binary_search_prompt`
from `utils.py:189-272`. Initial range is `[0, len(history) - 1]`. Segment text
joined as `"{agent_name}: {content}"`.

Classification of each LLM response:
- substring `"upper half"` → recurse on `[start, mid]`
- substring `"lower half"` → recurse on `[mid+1, end]`
- ambiguous → deterministic tiebreak: `random.Random((trace_id, start, end)).randint(0, 1)`.
  This deviates from the paper's `random.randint(0, 1)` only by being reproducible.

Termination: `start == end` → that step is the prediction.

Worst case ~log₂(T) calls per trace. Concurrency at the trace level (each trace
is sequential internally), `--workers` default 2 to be gentle on rate limits.

`predicted_agent` is read from `history[predicted_step]` using the same
`role|name` switch.

## `score_baseline_who.py` details

CLI: `--subset {Hand-Crafted, Algorithm-Generated} [--method M]`.

Per-LLM rows for the selected method(s):
- step accuracy
- agent accuracy
- joint accuracy

Cross-LLM aggregators:
- `step_by_step`: existing first-Yes majority M=1/2/3 (carry-over from
  `score_baseline_step_by_step.py`).
- `all_at_once` and `binary_search`: **mode of predicted_step across the 3 LLMs**,
  with tiebreak by smallest step. Also report "≥2-of-3 agree" filtered accuracy
  (denominator = traces where ≥2 LLMs agree; numerator = correct among those).

Carry-over context rows (kept identical to the current scorer):
- Method-2 per-discriminator and ensemble-mean argmax accuracy.
- VCG R5_eps10 step accuracy from `data/reports/<subset>_vcg/R5_eps10/summary.json`.

## Out of scope

- No new tests (matches the existing baseline; verification is "run it and
  compare numbers to the Who&When paper").
- No refactor of `_make_api_call` from the paper — we use the existing Vertex
  clients.
- No deletion of `score_baseline_step_by_step.py` in this change.
- No changes to Method-2 or VCG code.

## Reproducibility / cost

- Ensemble config: `configs/ensemble_v2_json.json` (same one step_by_step uses).
- Subsets: `Hand-Crafted` (n=55 scorable), `Algorithm-Generated` (n=126).
- API calls per LLM per subset:
  - all_at_once: ~n per LLM × 3 LLMs ≈ a few hundred. Fast.
  - binary_search: ~n · log₂(T̄) per LLM × 3 LLMs ≈ low thousands. Moderate.
- Resume support via `--resume` on both new scripts (matches step_by_step).

## Reproduction commands

```bash
# all_at_once
python scripts/baseline_who_all_at_once.py --subset Hand-Crafted \
  --config configs/ensemble_v2_json.json --workers 4
python scripts/baseline_who_all_at_once.py --subset Algorithm-Generated \
  --config configs/ensemble_v2_json.json --workers 4

# binary_search
python scripts/baseline_who_binary_search.py --subset Hand-Crafted \
  --config configs/ensemble_v2_json.json --workers 2
python scripts/baseline_who_binary_search.py --subset Algorithm-Generated \
  --config configs/ensemble_v2_json.json --workers 2

# score everything
python scripts/score_baseline_who.py --subset Hand-Crafted
python scripts/score_baseline_who.py --subset Algorithm-Generated
```
