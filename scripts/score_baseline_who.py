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
        with open(p) as f:
            out[p.stem] = json.load(f)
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
        with np.load(f, allow_pickle=True) as z:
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
    with open(p) as f:
        return json.load(f)["Acc_step"]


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
            for M in sorted({1, 2, len(baselines)}):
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
