"""Smoke-test every discriminator in an ensemble config before a full run.

For each spec in a config JSON, instantiates the discriminator via
`build_ensemble`, sends one realistically shaped binary-classification prompt,
and reports whether `parse_answer_confidence` extracted a finite P('A') without
falling back. Exits non-zero if any discriminator fails so you can wire it
into a Makefile / CI step before spending on a full sweep.

Usage:
    python scripts/smoke_test_ensemble.py --config configs/ensemble_v2_json_k5.json
    python scripts/smoke_test_ensemble.py --config configs/ensemble_v2_json_k7.json --verbose

Verifies (per discriminator):
  - auth + endpoint reachable
  - model accepts response_format=json_object (or its native JSON mode)
  - response is parseable into {"answer", "confidence"} by
    parse_answer_confidence
  - returned theta is finite and in [0, 1]

Does NOT verify accuracy on real Who&When traces — that's what the full
generate_reports.py run is for. This is a pre-flight check.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import VDAConfig  # noqa: E402
from vda.discriminator import build_ensemble  # noqa: E402


# A realistic-shape prompt mirroring vda/prompt.py's binary classification.
# Kept self-contained so the smoke test doesn't depend on a loaded trace.
SMOKE_PROMPT = """You are evaluating whether one specific step in a multi-agent conversation
is the single root-cause mistake that led to the wrong final answer.

Task: Calculate the volume of 1 mole of liquid Freon-12 at 4 deg C, 1100 atm.

Prior steps (truncated):
  Step 0 (Orchestrator): Ask Assistant to compute the volume.
  Step 1 (Assistant):    Need density of Freon-12 at the stated conditions.

Current step under evaluation:
  Step 2 (Assistant): Approximate density of liquid Freon-12 at 4 deg C as
                      the standard reference value at room temperature.

Question: Is Step 2 the single root-cause mistake that derailed the task?
Respond ONLY as a JSON object: {"answer": "A" or "B", "confidence": <0..1>}
where A = Yes (this step is the root cause), B = No.
"""


def smoke_test_one(disc, verbose: bool = False):
    """Return (ok, theta, fallback, raw_excerpt, error_str)."""
    try:
        t0 = time.time()
        theta = disc.query(SMOKE_PROMPT)
        latency = time.time() - t0
    except Exception as e:
        if verbose:
            traceback.print_exc()
        return False, None, None, "", f"{type(e).__name__}: {e}"

    fallback = bool(getattr(disc, "fallback_count", 0))
    ok = (theta is not None and 0.0 <= float(theta) <= 1.0 and not fallback)
    return ok, float(theta), fallback, f"(no raw exposed)", f"latency={latency:.2f}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True,
                    help="Path to ensemble JSON (e.g. configs/ensemble_v2_json_k5.json)")
    ap.add_argument("--verbose", action="store_true",
                    help="Print full traceback on failures")
    args = ap.parse_args()

    config_path = Path(args.config)
    with open(config_path) as f:
        raw = json.load(f)
    specs = raw["discriminators"]

    # Stuff specs into a VDAConfig so build_ensemble can dispatch.
    cfg = VDAConfig(discriminators=specs)
    discs = build_ensemble(cfg)

    print(f"\nSmoke-testing {len(discs)} discriminator(s) from {config_path.name}")
    print(f"Prompt: {len(SMOKE_PROMPT)} chars; response_format=json_object\n")

    n_ok = 0
    n_fallback = 0
    n_fail = 0
    for k, (spec, disc) in enumerate(zip(specs, discs)):
        provider = spec["provider"]
        model = spec["model"]
        label = f"D{k} [{provider}] {model}"
        print(f"  {label:<70s}", end="", flush=True)
        ok, theta, fallback, _, note = smoke_test_one(disc, verbose=args.verbose)
        if ok:
            print(f"  OK   theta={theta:.3f}  {note}")
            n_ok += 1
        elif fallback:
            print(f"  WARN parsed-as-fallback (theta={theta})  {note}")
            n_fallback += 1
        else:
            print(f"  FAIL {note}")
            n_fail += 1

    print(f"\nResults: {n_ok} ok / {n_fallback} fallback / {n_fail} failed "
          f"(of {len(discs)})")
    if n_fail or n_fallback:
        print("\nFAIL: at least one discriminator did not return a clean parseable JSON. "
              "Don't start a full run until every D is OK. Common fixes:")
        print("  - wrong/expired MaaS model identifier (check Vertex Model Garden)")
        print("  - missing auth scope (re-run `gcloud auth application-default login`)")
        print("  - the model lacks response_format=json_object — try a different MaaS variant")
        sys.exit(1)
    print("\nAll discriminators ready. Safe to run scripts/generate_reports.py.")


if __name__ == "__main__":
    main()
