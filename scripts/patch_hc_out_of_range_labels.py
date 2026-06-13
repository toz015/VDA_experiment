"""Patch existing Method-2 (hybrid_v2) reports for the 3 Hand-Crafted traces
whose upstream `mistake_step` was out of range (see
vda_datasets.who_and_when.MISTAKE_STEP_OVERRIDES and memory
hc-three-out-of-range-traces).

These traces had `mistake_step = None` saved in their .npz / manifest, so they
were dropped from scoring (n=55 instead of 58). The discriminator theta_hat is
already correct for all 58 traces; only the ground-truth label was missing. This
script writes the recovered in-range step into the .npz `mistake_step` and the
matching manifest entry. Idempotent and safe to re-run.

For the classification-based hybrid_v2 view, ALL steps are kept (T_action == T),
so the action-step index equals the full-history index — i.e. the override value
is used directly.

Usage:
  python scripts/patch_hc_out_of_range_labels.py            # dry run
  python scripts/patch_hc_out_of_range_labels.py --apply
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vda_datasets.who_and_when import MISTAKE_STEP_OVERRIDES  # noqa: E402

SUBSET = "Hand-Crafted"
REPORT_SET = "hybrid_v2"  # Method 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="write changes (default: dry run)")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("Kevin355/Who_and_When", SUBSET)["train"]
    # question_ID -> trace_id (row index, the .npz file stem)
    tid_by_qid = {ds[i].get("question_ID", ""): i for i in range(len(ds))}

    rdir = ROOT / "data" / "reports" / f"{SUBSET}_{REPORT_SET}"
    manifest_path = rdir / "manifest.json"
    manifest = json.load(open(manifest_path)) if manifest_path.exists() else None

    overrides_for_subset = MISTAKE_STEP_OVERRIDES.get(SUBSET, {})
    n = 0
    for qid, corrected in overrides_for_subset.items():
        tid = tid_by_qid.get(qid)
        if tid is None:
            print(f"  qid {qid}: not in {SUBSET}, skipping")
            continue
        f = rdir / f"{tid}.npz"
        if not f.exists():
            print(f"  trace {tid}: no .npz in {rdir.name}, skipping")
            continue
        with np.load(f, allow_pickle=True) as z:
            data = {k: z[k] for k in z.files}
        T = np.asarray(data["theta_hat"]).shape[1]
        if not (0 <= corrected < T):
            print(f"  trace {tid}: corrected step {corrected} out of range [0,{T}) — ABORT")
            sys.exit(1)
        old = data["mistake_step"]
        old_v = old.item() if hasattr(old, "item") else old
        print(f"  trace {tid}: mistake_step {old_v!r} -> {corrected}  (T={T})")
        if args.apply:
            data["mistake_step"] = np.array(corrected)
            np.savez(f, **data)
            if isinstance(manifest, list):
                for m in manifest:
                    if m.get("trace_id") == tid:
                        m["mistake_step"] = corrected
        n += 1

    if args.apply and isinstance(manifest, list):
        json.dump(manifest, open(manifest_path, "w"), indent=2)
        print(f"  updated {manifest_path.name}")

    print(f"\n{'APPLIED' if args.apply else 'DRY RUN'}: {n} trace(s) "
          f"in {rdir.relative_to(ROOT)}")
    if not args.apply:
        print("Re-run with --apply to write changes.")


if __name__ == "__main__":
    main()
