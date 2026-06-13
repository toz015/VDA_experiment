"""Who&When 'binary-search' decoding applied to OUR theta_hat.

Prompt-controlled comparison: take our own discriminator probabilities
(theta_hat, P('A') per step) and decode them with a binary-search rule
(halve-and-recurse on the heavier-mass half). The prompt is held fixed at
Power-VCG's; any gap to Power-VCG / argmax then reflects only the per-trace
aggregation rule, not the prompt.

K=3 ensemble: we average theta_hat across the K discriminators first and run
binary search on the mean vector, matching how Table 3 of the research note
ensembles K for the first-Yes and argmax columns. The Who&When binary_search
baseline (Table 2) instead runs the rule per LLM and votes mode-of-3; we
also compute that as a sanity check but it bundles two changes (decoding
rule + vote aggregator) so it's not the apples-to-apples column.

Usage:
  python scripts/score_binary_search_ours.py --subset Hand-Crafted
  python scripts/score_binary_search_ours.py --subset Algorithm-Generated --report-set hybrid_v2
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# --- decoding (pure, unit-tested) ---------------------------------------

def binary_search_decode(prob_vec) -> int:
    """Halve-and-recurse on the heavier half; tiebreak keeps the left half.

    Returns the step index the recursion converges to.
    """
    lo, hi = 0, len(prob_vec) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        left_sum  = float(np.asarray(prob_vec[lo:mid + 1]).sum())
        right_sum = float(np.asarray(prob_vec[mid + 1:hi + 1]).sum())
        if left_sum >= right_sum:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def _mode_smallest(xs: List[int]) -> int:
    """Mode with smallest-index tiebreak (matches Who&When binary_search)."""
    counts = Counter(xs)
    max_n = max(counts.values())
    return sorted(s for s, n in counts.items() if n == max_n)[0]


# --- scoring ------------------------------------------------------------

def score_subset(subset: str, report_set: str = "hybrid_v2"):
    rdir = ROOT / "data" / "reports" / f"{subset}_{report_set}"
    files = sorted(rdir.glob("*.npz"), key=lambda p: int(p.stem))
    n = 0
    hits_mean = 0
    hits_mode = 0
    hits_argmax_mean = 0
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            ms = z["mistake_step"]
            ms = ms.item() if hasattr(ms, "item") else ms
            if ms is None:
                continue
            gt = int(ms)
            theta = np.asarray(z["theta_hat"], dtype=np.float64)
        n += 1
        mean_theta = theta.mean(axis=0)
        # Option A: mean -> binary search (the in-table-consistent choice)
        if binary_search_decode(mean_theta) == gt:
            hits_mean += 1
        # Option B: per-LLM binary search -> mode-of-3 (mirrors Who&When)
        per_llm = [binary_search_decode(theta[k]) for k in range(theta.shape[0])]
        if _mode_smallest(per_llm) == gt:
            hits_mode += 1
        # Reference (already in Table 3): argmax of mean theta_hat
        if int(np.argmax(mean_theta)) == gt:
            hits_argmax_mean += 1
    return {
        "n": n,
        "option_a_mean_then_bsearch": (hits_mean, n),
        "option_b_per_llm_mode3":     (hits_mode, n),
        "ref_argmax_mean":            (hits_argmax_mean, n),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated", "both"],
                    default="both")
    ap.add_argument("--report-set", default="hybrid_v2")
    args = ap.parse_args()

    subsets = ["Hand-Crafted", "Algorithm-Generated"] if args.subset == "both" else [args.subset]
    for s in subsets:
        r = score_subset(s, args.report_set)
        n = r["n"]
        print(f"\n=== {s} / {args.report_set}  (n={n}) ===")
        for k, label in [
            ("option_a_mean_then_bsearch", "Option A: mean theta_hat -> binary_search"),
            ("option_b_per_llm_mode3",     "Option B: per-LLM binary_search -> mode-of-3"),
            ("ref_argmax_mean",            "(ref)    argmax of mean theta_hat"),
        ]:
            h, n_ = r[k]
            print(f"  {label:<54s}  step={h:>3d}/{n_} = {h/n_ if n_ else 0:.3f}")


if __name__ == "__main__":
    main()
