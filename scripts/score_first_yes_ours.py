"""Who&When 'first-Yes' decoding applied to OUR theta_hat.

Fair, prompt-controlled comparison: instead of re-querying the models with
Who&When's prompts, we take our own discriminator probabilities (theta_hat,
P('A') per action-step) and decode them with the Who&When step-by-step rule:
walk t = 0, 1, 2, ... and take the FIRST step whose P('A') strictly exceeds the
threshold as the predicted root-cause step. Any gap vs. our argmax decoding
(Method 2) then reflects the decoding/aggregation rule, not the prompt.

Reports per-model and ensemble Acc_step under two no-crossing fallbacks
(miss = -1, and argmax) and two ensembles (mean-prob first-cross, and M-of-K
majority first-Yes). Prints a table and writes a markdown summary.

Usage:
  python scripts/score_first_yes_ours.py --subset Hand-Crafted
  python scripts/score_first_yes_ours.py --subset Algorithm-Generated --report-set method4_v2
"""

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REPORT_SETS = ["hybrid_v2", "method4_v2"]


# --- decoding (pure, unit-tested) ---------------------------------------

def _first_cross(prob_vec, threshold: float) -> Optional[int]:
    """Index of the first step whose probability strictly exceeds threshold,
    or None if none cross."""
    for t, p in enumerate(prob_vec):
        if p > threshold:
            return t
    return None


def first_yes(prob_vec, threshold: float = 0.5, fallback: str = "miss") -> int:
    """First step with P('A') > threshold. If none cross:
       fallback="miss"   -> -1 (no 'Yes' ever emitted; scored as a miss)
       fallback="argmax" -> argmax(prob_vec) (always emit a prediction)
    """
    t = _first_cross(prob_vec, threshold)
    if t is not None:
        return t
    return int(np.argmax(prob_vec)) if fallback == "argmax" else -1


def majority_first_yes(theta, threshold: float = 0.5, fallback: str = "miss",
                       M: int = 2) -> int:
    """M-of-K majority over the K models' first-Yes steps: the M-th smallest
    per-model first-Yes index. A model that never crosses contributes +inf
    (miss) or its argmax step (argmax). If the M-th smallest is +inf, predict -1.
    """
    theta = np.asarray(theta, dtype=float)
    vals: List[float] = []
    for k in range(theta.shape[0]):
        t = _first_cross(theta[k], threshold)
        if t is not None:
            vals.append(float(t))
        elif fallback == "argmax":
            vals.append(float(np.argmax(theta[k])))
        else:
            vals.append(math.inf)
    vals.sort()
    mth = vals[min(M, len(vals)) - 1]
    return int(mth) if mth != math.inf else -1


# --- data loading -------------------------------------------------------

def load_reports(subset: str, report_set: str) -> List[Tuple[np.ndarray, int]]:
    """[(theta_hat[K,T], gt_step)] for traces with a non-null mistake_step."""
    rdir = ROOT / "data" / "reports" / f"{subset}_{report_set}"
    files = sorted(rdir.glob("*.npz"), key=lambda p: int(p.stem))
    out = []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            ms = z["mistake_step"]
            ms = ms.item() if hasattr(ms, "item") else ms
            if ms is None:
                continue
            theta = np.asarray(z["theta_hat"], dtype=np.float64)
            out.append((theta, int(ms)))
    return out


def model_labels(subset: str, report_set: str) -> List[str]:
    rdir = ROOT / "data" / "reports" / f"{subset}_{report_set}"
    files = sorted(rdir.glob("*.npz"), key=lambda p: int(p.stem))
    if not files:
        return []
    with np.load(files[0], allow_pickle=True) as z:
        ids = [str(m) for m in z["model_ids"]]
    short = []
    for mid in ids:
        if "gemini" in mid:
            short.append("gemini-3-flash")
        elif "qwen" in mid:
            short.append("qwen3-next-80b")
        elif "gpt-oss" in mid:
            short.append("gpt-oss-120b")
        else:
            short.append(mid.split("/")[-1].split("@")[0])
    return short


# --- scoring ------------------------------------------------------------

def _acc(preds: List[int], gts: List[int]) -> Tuple[int, int]:
    hits = sum(1 for p, g in zip(preds, gts) if p == g)
    return hits, len(gts)


def score_set(data: List[Tuple[np.ndarray, int]], threshold: float, M: int = 2):
    """Returns a dict of {row_label: {col: (hits, n)}} for one (subset, set).

    Rows: ('first-Yes', 'miss'), ('first-Yes', 'argmax'), ('argmax (Method 2)', '--').
    Cols: per-model labels + 'ens-mean' + 'ens-maj(M=K?)'.
    """
    K = data[0][0].shape[0]
    gts = [g for _, g in data]

    result = {}
    for fallback in ("miss", "argmax"):
        cols = {}
        # per model
        for k in range(K):
            preds = [first_yes(th[k], threshold, fallback) for th, _ in data]
            cols[f"model{k}"] = _acc(preds, gts)
        # ensemble: mean-prob first-cross
        preds = [first_yes(th.mean(axis=0), threshold, fallback) for th, _ in data]
        cols["ens-mean"] = _acc(preds, gts)
        # ensemble: majority first-Yes
        preds = [majority_first_yes(th, threshold, fallback, M) for th, _ in data]
        cols["ens-maj"] = _acc(preds, gts)
        result[("first-Yes", fallback)] = cols

    # Method-2 argmax (context; always predicts, no fallback / no majority)
    cols = {}
    for k in range(K):
        preds = [int(np.argmax(th[k])) for th, _ in data]
        cols[f"model{k}"] = _acc(preds, gts)
    preds = [int(np.argmax(th.mean(axis=0))) for th, _ in data]
    cols["ens-mean"] = _acc(preds, gts)
    cols["ens-maj"] = None
    result[("argmax (Method 2)", "--")] = cols

    return result, K


# --- rendering ----------------------------------------------------------

def _cell(hn) -> str:
    if hn is None:
        return "n/a"
    h, n = hn
    return f"{(h/n if n else 0):.3f} ({h}/{n})"


def render_table(subset: str, report_set: str, result, labels, K, threshold,
                 n_traces) -> List[str]:
    cols = [f"model{k}" for k in range(K)] + ["ens-mean", "ens-maj"]
    headers = labels + ["ens-mean", "ens-maj(M=2)"]
    lines = []
    lines.append(f"### {subset} / {report_set}  (n={n_traces}, threshold={threshold})")
    lines.append("")
    head = f"| {'decode rule':<20s} | {'fallback':<8s} | " + " | ".join(f"{h:^15s}" for h in headers) + " |"
    sep = "|" + "-" * 22 + "|" + "-" * 10 + "|" + ("|".join(["-" * 17] * len(headers))) + "|"
    lines.append(head)
    lines.append(sep)
    for (rule, fallback) in (("first-Yes", "miss"), ("first-Yes", "argmax"),
                             ("argmax (Method 2)", "--")):
        cells = result[(rule, fallback)]
        row = f"| {rule:<20s} | {fallback:<8s} | " + " | ".join(
            f"{_cell(cells[c]):^15s}" for c in cols) + " |"
        lines.append(row)
    lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=["Hand-Crafted", "Algorithm-Generated"],
                    required=True, help="dataset subset")
    ap.add_argument("--report-set", choices=REPORT_SETS + ["both"], default="both",
                    help="which generated report set(s) to decode (default: both)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="P('A') threshold for a 'Yes' (strict >, default 0.5)")
    args = ap.parse_args()

    sets = REPORT_SETS if args.report_set == "both" else [args.report_set]

    all_lines = [f"# First-Yes decoding of our theta_hat — {args.subset}", ""]
    for rs in sets:
        data = load_reports(args.subset, rs)
        if not data:
            block = [f"### {args.subset} / {rs}", "", "_no usable reports found_", ""]
        else:
            result, K = score_set(data, args.threshold)
            labels = model_labels(args.subset, rs)
            block = render_table(args.subset, rs, result, labels, K,
                                 args.threshold, len(data))
        all_lines.extend(block)
        print("\n".join(block))

    out_path = ROOT / "data" / "reports" / "first_yes_ours_report.md"
    existing = out_path.read_text() if out_path.exists() else ""
    # Replace this subset's section if present, else append.
    marker = f"# First-Yes decoding of our theta_hat — {args.subset}"
    if marker in existing:
        before = existing.split(marker)[0]
        rest = existing.split(marker, 1)[1]
        # drop up to the next top-level header
        tail = ""
        if "\n# " in rest:
            tail = "\n# " + rest.split("\n# ", 1)[1]
        new = before.rstrip() + "\n\n" + "\n".join(all_lines).rstrip() + "\n" + tail
    else:
        new = (existing.rstrip() + "\n\n" if existing else "") + "\n".join(all_lines).rstrip() + "\n"
    out_path.write_text(new)
    print(f"\n[wrote {out_path.relative_to(ROOT)}]")


if __name__ == "__main__":
    main()
