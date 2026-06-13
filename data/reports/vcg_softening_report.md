# Method 2 vs. Who&When baselines — step-attribution comparison

**Date:** 2026-05-28
**Subsets:** Hand-Crafted (N=58, all scored), Algorithm-Generated (N=126)
**Source scripts:** `scripts/score_baseline_who.py`, `scripts/run_vcg.py`
**Inputs:** our θ̂ in `data/reports/<subset>_hybrid_v2/` (K=3 LLMs);
Who&When predictions in `data/baselines/who_{step_by_step,all_at_once,binary_search}/<subset>/`.

> **Updated 2026-05-28 (n=55 → n=58 on HC).** 3 HC traces (`trace_id` 25/39/50)
> had an upstream `mistake_step` past the end of `history`. We recovered the
> in-range step from `mistake_reason` (`MISTAKE_STEP_OVERRIDES` in
> `vda_datasets/who_and_when.py`) and patched the affected `.npz` + baseline
> JSON `gt_step`. HC is now scored at the full N=58. AG (N=126) is unchanged.

---

## 1. What we compare

Two ways of using the same 3 LLMs (gemini-3-flash-preview,
qwen3-next-80b-a3b-instruct-maas, gpt-oss-120b-maas, all at T=0.2) on the
Who&When task:

| | **Method 2 (ours)** | **Who&When baselines** |
|---|---|---|
| Prompt | Compact one-line prior context + full current step + binary A/B question | Verbatim Who&When prompts (step_by_step / all_at_once / binary_search) |
| Output | `P("A") ∈ [0,1]` from logprobs/JSON, per step | Free-form text parsed for Yes/No or step index |
| Aggregation across T | `argmax_t P(A)` over all T steps | `step_by_step`: first step with "1. Yes"; `all_at_once`: directly extracted index; `binary_search`: bisection over halves |
| K=3 ensemble | mean-prob argmax, or VCG (run_vcg R=5, ε_report=0.10) | `step_by_step`: M-th smallest first-Yes; `all_at_once` / `binary_search`: mode-of-3 |

Step accuracy only (`predicted_step == mistake_step`).

---

## 2. Hand-Crafted (N = 58)

### 2.1 Per-LLM (single discriminator)

| LLM | Method 2 (argmax) | Who&When step_by_step | Who&When all_at_once | Who&When binary_search |
|---|---|---|---|---|
| gemini-3-flash-preview | 17.2% (10/58) | **22.4%** (13/58) | 5.2% (3/58) | **22.4%** (13/58) |
| qwen3-next-80b         | 10.3% (6/58)  | 12.1% (7/58)      | 10.3% (6/58)  | 15.5% (9/58)  |
| gpt-oss-120b           | 15.5% (9/58)  | 19.0% (11/58)     | 3.4% (2/58)   | 5.2% (3/58)   |

### 2.2 Ensemble aggregators

| Aggregator | Step accuracy |
|---|---|
| Method 2 — ensemble-mean argmax | 13.8% (8/58) |
| Method 2 — VCG R5 ε=0.10 (orig.) | 10.3% (6/58) |
| Method 2 — L1-Huber / Power-VCG (p=1, c=0.05) | 22.4% (13/58) |
| Who&When step_by_step — first-Yes majority M=1 | 15.5% (9/58) |
| Who&When step_by_step — first-Yes majority M=2 | 15.5% (9/58) |
| Who&When step_by_step — first-Yes majority **M=3** | **22.4% (13/58)** |
| Who&When all_at_once — mode-of-3 (all)            | 3.4% (2/58)  |
| Who&When all_at_once — mode-of-3 (≥2 agree, n=9)  | 11.1% (1/9)  |
| Who&When binary_search — mode-of-3 (all)          | 17.2% (10/58) |
| Who&When binary_search — mode-of-3 (≥2 agree, n=23) | 34.8% (8/23) |

**HC takeaway.** On the all-traces aggregator, Power-VCG (L1-Huber, 22.4%)
**ties** Who&When step_by_step majority-M=3 (22.4%) for the HC top spot. The
original squared-kernel VCG (10.3%) trails. Method-2 ensemble-mean argmax
(13.8%) sits between them. The `binary_search` ≥2-agree filter scores 34.8%
but only on the 23/58 traces where ≥2 LLMs agree — not an all-traces aggregator.

---

## 3. Algorithm-Generated (N = 126)

### 3.1 Per-LLM (single discriminator)

| LLM | Method 2 (argmax) | Who&When step_by_step | Who&When all_at_once | Who&When binary_search |
|---|---|---|---|---|
| gemini-3-flash-preview | **38.1%** (48/126) | 34.9% (44/126) | 34.9% (44/126) | **38.1%** (48/126) |
| qwen3-next-80b         | 27.0% (34/126)     | 31.7% (40/126) | 19.8% (25/126) | 12.7% (16/126) |
| gpt-oss-120b           | 19.0% (24/126)     | 15.1% (19/126) | 19.8% (25/126) | 26.2% (33/126) |

### 3.2 Ensemble aggregators

| Aggregator | Step accuracy |
|---|---|
| Method 2 — ensemble-mean argmax | 33.3% (42/126) |
| Method 2 — VCG R5 ε=0.10 (orig.) | 34.9% (44/126) |
| Method 2 — Power-VCG short-anchor (p=1.75, c=1.0, ε=0.10) | 36.5% (46/126) |
| Who&When step_by_step — first-Yes majority M=1 | 26.2% (33/126) |
| Who&When step_by_step — first-Yes majority **M=2** | **31.7%** (40/126) |
| Who&When step_by_step — first-Yes majority M=3 | 23.8% (30/126) |
| Who&When all_at_once — mode-of-3 (all)            | 24.6% (31/126) |
| Who&When all_at_once — mode-of-3 (≥2 agree, n=78) | 28.2% (22/78) |
| Who&When binary_search — mode-of-3 (all)          | **36.5%** (46/126) |
| Who&When binary_search — mode-of-3 (≥2 agree, n=62) | 35.5% (22/62) |

**AG takeaway.** Method 2 ensemble-mean argmax (33.3%) is matched by
`binary_search` mode-of-3 (36.5%) and Power-VCG short-anchor (36.5%). The
original VCG (34.9%) is competitive but trails the short-anchor power kernel.
At the single-LLM level, Gemini under Method 2's prompt (38.1%) matches
binary_search's best (38.1%) and beats step_by_step's best (34.9%).

---

## 4. Prompt-controlled decoding-rule progression on our θ̂

A separate question: how much of Power-VCG's advantage over the Who&When
baselines is the *prompt* vs. the *aggregation rule*? Sections 2–3 swap both.
Here we hold the prompt fixed at Method 2 / Power-VCG and vary only the
per-trace aggregation rule on the same `theta_hat`:

| Subset | first-Yes | binary-search | argmax mean θ̂ | Power-VCG |
|---|---|---|---|---|
| HC (n=58)  | 5.2% (3/58)    | 13.8% (8/58)  | 13.8% (8/58)  | **22.4%** (13/58) |
| AG (n=126) | 27.8% (35/126) | 30.2% (38/126) | 33.3% (42/126) | **36.5%** (46/126) |

K=3 ensembling is identical across columns: average `theta_hat` over the 3
discriminators first, then apply the per-trace rule. (See
`scripts/score_binary_search_ours.py` for the fair-ensembling argument; an
alternative "per-LLM then mode-of-3" mirrors the Who&When binary_search
aggregator but bundles two changes, so it sits in Sections 2.2 / 3.2 not
here.) Each column commits a little less prematurely:

- **first-Yes** — stops at the first `theta_hat_t > 0.5` crossing.
- **binary-search** — halve-and-recurse on the heavier-mass half (a log₂T-stage hard vote on the mean).
- **argmax mean θ̂** — keeps the global peak; K discriminators weighted symmetrically.
- **Power-VCG** — reputation-weighted cross-step aggregation, then argmax.

The monotone progression (HC 5.2 → 13.8 → 13.8 → 22.4; AG 27.8 → 30.2 →
33.3 → 36.5) identifies *cross-step weighted aggregation*, not the prompt,
as the source of Power-VCG's gain. The HC tie between binary-search and
argmax (both 8/58) is because HC mean-θ̂ peaks are sharp and well-separated
— the heavier-half rule lands on the global peak. On AG, diffuser reports
cost binary-search 3.1pp over argmax. Equivalently: swapping Power-VCG's
prompt into the first-Yes pipeline does not close the baseline's gap to
Power-VCG, so the Section 2 / 3 comparison is not prompt-confounded at the
aggregator that decides each method's headline number.

Source: `scripts/score_first_yes_ours.py`,
`scripts/score_binary_search_ours.py`, `scripts/run_l1huber.py`,
`scripts/run_power.py`.

---

## 5. Pooled (HC + AG, N = 184)

Per-subset-optimum convention (best aggregator per subset, hits combined):

| Mechanism | HC | AG | Pooled |
|---|---|---|---|
| Method 2 ensemble-mean argmax | 13.8% (8/58) | 33.3% (42/126) | 27.2% (50/184) |
| Orig. VCG (R=5, ε=0.10) | 10.3% (6/58) | 34.9% (44/126) | 27.2% (50/184) |
| Power-VCG (HC long-anchor + AG short-anchor) | 22.4% (13/58) | 36.5% (46/126) | 32.1% (59/184) |
| Best Who&When baseline per subset | 22.4% (sxs M=3) | 36.5% (bsearch mode-3) | 32.1% (59/184) |

Power-VCG and the best-Who&When-baseline pool to the **same 32.1%** (different
mechanisms hit the same traces — see [research_note_v3 §3](../../research_note_v3_2026-05-19.tex)).
Power-VCG's argument over the baselines is operational, not raw accuracy: one
$T$-adaptive kernel selector covers both subsets without per-subset $M^\star$
or aggregator tuning.

---

## 6. Caveats

- **Adaptive selector vs. per-subset optima.** Tables above report Power-VCG at
  its per-subset *optimum* (HC long anchor (1, 0.05, 1e-6); AG short anchor
  (1.75, 1.0, 0.10)). The actual smooth selector at (μ=log 10, τ=0.1) routes
  AG's T=10 traces to w=σ(0)=0.5 (a blend), giving HC 22.4% / **AG 29.4% /
  pooled 27.2%**. The 36.5% / 32.1% headline assumes hard / oracle routing
  to the subset's optimum. See the `% TODO(n=58 propagation)` block in
  `research_note_v3_2026-05-19.tex` (after Table 4) for reconciliation.
- **`run_power.py` vs. `scan_pc.py` on AG.** Same (p=1.75, c=1.0, ε=0.10),
  different code paths: `run_power` (blame-based predicted step) yields AG
  34.9%; `scan_pc` (argmax of the allocation) yields 36.5%. The 36.5% comes
  from the argmax path used by the scan and the adaptive scripts.

---

## 7. How to reproduce

```bash
# Method 2 + Who&When comparison (prints to stdout)
python scripts/score_baseline_who.py --subset Hand-Crafted
python scripts/score_baseline_who.py --subset Algorithm-Generated

# Orig VCG and Power-VCG/L1-Huber
python scripts/run_vcg.py     --subset Hand-Crafted --tag R5_eps10 --R 5 --report-eps 0.10
python scripts/run_l1huber.py --subset Hand-Crafted --tag R0       --R 0
python scripts/run_power.py   --subset Algorithm-Generated --tag s_anchor --p 1.75 --c 1.0 --report-eps 0.10 --R 0
```
