"""Stack theta_hat rows from multiple discriminator runs into a single
combined report set.

Use case: you already have K=3 reports in data/reports/<subset>_hybrid_v2/,
and want to extend to K=5 / K=7 *without re-running* the K=3 discriminators.
Run the delta config (D4-D5 or D6-D7) into its own output dir, then call this
script to vstack the new theta_hat rows onto the existing ones.

  K=3:  data/reports/<subset>_hybrid_v2/             (existing, K=3)
  K=2:  data/reports/<subset>_hybrid_v2_d4d5/        (new delta, K=2)
  K=5:  data/reports/<subset>_hybrid_v2_k5/          (this script's output, K=5)

Then again:
  K=5:  data/reports/<subset>_hybrid_v2_k5/          (from previous merge)
  K=2:  data/reports/<subset>_hybrid_v2_d6d7/        (new delta, K=2)
  K=7:  data/reports/<subset>_hybrid_v2_k7/          (this script's output, K=7)

For each trace_id present in *every* source dir, the merged .npz contains:
  - theta_hat:        np.vstack of the per-source theta_hat blocks (K_total, T)
  - model_ids:        concatenation, in source order
  - fallback_counts:  concatenation, in source order
  - mistake_step / mistake_agent: taken from the first source (asserted equal
    across sources to catch any GT drift)

Usage:
    python scripts/merge_theta_hat.py \
        --source data/reports/Hand-Crafted_hybrid_v2 \
        --source data/reports/Hand-Crafted_hybrid_v2_d4d5 \
        --output data/reports/Hand-Crafted_hybrid_v2_k5
"""

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _gt_equal(a, b) -> bool:
    """Compare mistake_step / mistake_agent across sources; None tolerated."""
    if a is None and b is None:
        return True
    return a == b


def merge_one_trace(per_source: List[dict]) -> dict:
    """Stack theta_hat rows + concat metadata across sources for one trace."""
    thetas = [np.asarray(s["theta_hat"], dtype=np.float64) for s in per_source]
    T = thetas[0].shape[1]
    for k, th in enumerate(thetas[1:], 1):
        if th.shape[1] != T:
            raise ValueError(
                f"source {k} has T={th.shape[1]} but expected T={T}"
            )
    merged_theta = np.vstack(thetas)

    merged_ids = np.concatenate(
        [np.asarray(s["model_ids"]).ravel() for s in per_source]
    )

    if any("fallback_counts" in s for s in per_source):
        merged_fb = np.concatenate(
            [np.asarray(s.get("fallback_counts",
                              np.zeros(np.asarray(s["model_ids"]).size,
                                       dtype=np.int64))).ravel()
             for s in per_source]
        )
    else:
        merged_fb = np.zeros(merged_ids.size, dtype=np.int64)

    # Ground truth — must be consistent across sources.
    ms0 = per_source[0]["mistake_step"]
    ms0 = ms0.item() if hasattr(ms0, "item") else ms0
    ma0 = per_source[0]["mistake_agent"]
    ma0 = ma0.item() if hasattr(ma0, "item") else ma0
    for k, s in enumerate(per_source[1:], 1):
        ms = s["mistake_step"]
        ms = ms.item() if hasattr(ms, "item") else ms
        ma = s["mistake_agent"]
        ma = ma.item() if hasattr(ma, "item") else ma
        if not _gt_equal(ms0, ms):
            raise ValueError(f"source {k} mistake_step={ms!r} != {ms0!r}")
        if not _gt_equal(ma0, ma):
            raise ValueError(f"source {k} mistake_agent={ma!r} != {ma0!r}")

    return {
        "theta_hat": merged_theta,
        "model_ids": merged_ids,
        "fallback_counts": merged_fb,
        "mistake_step": np.array(ms0),
        "mistake_agent": np.array(ma0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True,
                    help="Source report dir (repeat for each). Order is preserved "
                         "in the merged model_ids / theta_hat rows.")
    ap.add_argument("--output", required=True, help="Output dir for merged npz")
    ap.add_argument("--strict", action="store_true",
                    help="Fail if any source is missing a trace_id that another has")
    args = ap.parse_args()

    sources = [Path(s) for s in args.source]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Common trace ids: intersection by default; with --strict, error on mismatch.
    tid_sets = []
    for s in sources:
        tids = {int(p.stem) for p in s.glob("*.npz")}
        tid_sets.append(tids)
    common = set.intersection(*tid_sets)
    union = set.union(*tid_sets)
    if args.strict and common != union:
        missing = union - common
        raise SystemExit(
            f"--strict: trace ids missing from at least one source: {sorted(missing)}"
        )
    skipped = sorted(union - common)
    if skipped:
        print(f"  skipping {len(skipped)} trace ids missing from at least one source: "
              f"{skipped[:8]}{'...' if len(skipped) > 8 else ''}")

    n_written = 0
    K_per_source = None
    for tid in sorted(common):
        per_source = [_load_npz(s / f"{tid}.npz") for s in sources]
        if K_per_source is None:
            K_per_source = [np.asarray(s["theta_hat"]).shape[0] for s in per_source]
        merged = merge_one_trace(per_source)
        np.savez(output / f"{tid}.npz", **merged)
        n_written += 1

    K_total = sum(K_per_source) if K_per_source else 0
    print(f"\nMerged {n_written} traces into {output}")
    print(f"K per source: {K_per_source}  ->  K_total = {K_total}")

    # Write a tiny merge manifest for traceability.
    manifest = {
        "sources": [str(s) for s in sources],
        "K_per_source": K_per_source,
        "K_total": K_total,
        "n_traces": n_written,
        "skipped_trace_ids": skipped,
    }
    with open(output / "merge_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {output / 'merge_manifest.json'}")


if __name__ == "__main__":
    main()
