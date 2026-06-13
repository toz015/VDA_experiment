"""Stage-B within-trial argmax test.

For each of the 5 sampled traces, slice the existing hybrid theta_hat to the
trial-1 span (from the DoVer-style segmenter run) and compute per-discriminator
and ensemble-mean argmax / top-K. Compare to the full-trace flat argmax.

Stage-A here is trivial: gt always sits in trial 1, so we assume Stage-A picks
trial 1 correctly. The real question is whether within-trial argmax recovers gt.
"""

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (trace_id, trial_1_start, trial_1_end, gt) — from test_dover_segmenter.py output
TRIAL_1 = [
    (0,  1, 34, 3),
    (2,  1, 37, 8),
    (5,  1,  8, 5),
    (10, 1, 24, 4),
    (20, 1, 47, 5),
]

REPORT_DIR = ROOT / "data" / "reports" / "Hand-Crafted_hybrid"


def topk_hit(scores: np.ndarray, gt: int, k: int) -> bool:
    if gt < 0 or gt >= len(scores):
        return False
    return gt in np.argsort(-scores)[:k].tolist()


def per_disc_summary(theta: np.ndarray, gt: int, model_ids, label: str):
    """Return list of (model_id, top1, top3, top5, argmax) for each discriminator."""
    rows = []
    K = theta.shape[0]
    for k in range(K):
        scores = theta[k]
        am = int(np.argmax(scores))
        rows.append({
            "model": model_ids[k],
            "argmax": am,
            "top1": topk_hit(scores, gt, 1),
            "top3": topk_hit(scores, gt, 3),
            "top5": topk_hit(scores, gt, 5),
            "score_at_gt": float(scores[gt]) if 0 <= gt < len(scores) else None,
            "score_at_argmax": float(scores[am]),
        })
    # Ensemble mean
    ens = theta.mean(axis=0)
    am = int(np.argmax(ens))
    rows.append({
        "model": "ensemble_mean",
        "argmax": am,
        "top1": topk_hit(ens, gt, 1),
        "top3": topk_hit(ens, gt, 3),
        "top5": topk_hit(ens, gt, 5),
        "score_at_gt": float(ens[gt]) if 0 <= gt < len(ens) else None,
        "score_at_argmax": float(ens[am]),
    })
    return rows


def print_table(rows, label):
    print(f"\n  --- {label} ---")
    print(f"  {'model':<48} {'argmax':<8} {'top1':<6} {'top3':<6} {'top5':<6} {'θ@gt':<8} {'θ@argmax':<8}")
    for r in rows:
        gt_s = f"{r['score_at_gt']:.3f}" if r['score_at_gt'] is not None else "  -"
        am_s = f"{r['score_at_argmax']:.3f}"
        print(f"  {r['model']:<48} {r['argmax']:<8} "
              f"{'✓' if r['top1'] else '·':<6} {'✓' if r['top3'] else '·':<6} {'✓' if r['top5'] else '·':<6} "
              f"{gt_s:<8} {am_s:<8}")


def main():
    overall = {"flat": [], "trial": []}
    for tid, ts, te, gt in TRIAL_1:
        z = np.load(REPORT_DIR / f"{tid}.npz", allow_pickle=True)
        theta = z["theta_hat"]
        model_ids = [str(m) for m in z["model_ids"]]
        T = theta.shape[1]
        assert int(z["mistake_step"]) == gt

        print(f"\n========= Trace {tid}  (T={T}, gt={gt}, trial1=[{ts},{te}), size={te-ts}) =========")

        # Flat full-trace
        flat_rows = per_disc_summary(theta, gt, model_ids, "flat")
        print_table(flat_rows, f"FLAT full trace (T={T})")

        # Within-trial-1 (gt is mapped to relative index gt-ts)
        theta_t = theta[:, ts:te]
        gt_rel = gt - ts
        trial_rows = per_disc_summary(theta_t, gt_rel, model_ids, "trial")
        print_table(trial_rows, f"WITHIN trial-1 (T={te-ts}, gt_rel={gt_rel})")

        overall["flat"].append(flat_rows)
        overall["trial"].append(trial_rows)

    # Aggregate top-k accuracy across the 5 traces
    print("\n\n========= AGGREGATE (5 traces) =========")
    print(f"{'mode':<8} {'model':<48} {'top1':<10} {'top3':<10} {'top5':<10}")
    for mode in ("flat", "trial"):
        all_rows = overall[mode]
        n = len(all_rows)
        models = [r["model"] for r in all_rows[0]]
        for mi, m in enumerate(models):
            t1 = sum(all_rows[ti][mi]["top1"] for ti in range(n))
            t3 = sum(all_rows[ti][mi]["top3"] for ti in range(n))
            t5 = sum(all_rows[ti][mi]["top5"] for ti in range(n))
            print(f"{mode:<8} {m:<48} {t1}/{n} ({t1/n:.0%})   {t3}/{n} ({t3/n:.0%})   {t5}/{n} ({t5/n:.0%})")


if __name__ == "__main__":
    main()
