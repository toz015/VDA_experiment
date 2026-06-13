"""Smoke test the new K=3 JSON-mode ensemble on 5 steps of trace 0.

Verifies that each model:
  - Authenticates correctly
  - Returns valid JSON
  - Produces a sensible θ (not all 0.5 fallback)

This is a STOP-AND-CHECK gate before running the full pipeline.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip(); v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(Path.home() / ".openai.env")
_load_dotenv(ROOT / ".env")

from vda.discriminator import build_ensemble
from vda.prompt import build_json_discriminator_prompt
from vda_datasets.who_and_when import load_who_and_when, trace_to_steps
from config import VDAConfig


def main():
    cfg = VDAConfig()
    with open(ROOT / "configs" / "ensemble_v2_json.json") as f:
        cfg.discriminators = json.load(f)["discriminators"]

    print("Building ensemble...")
    discs = build_ensemble(cfg)
    for d in discs:
        print(f"  ✓ {d.id}")

    print("\nLoading trace 0 from Hand-Crafted...")
    traces = load_who_and_when(subset="Hand-Crafted", action_only=False)
    tr = next(t for t in traces if t.trace_id == 0)
    tr.classify_steps(subset="Hand-Crafted")
    steps = trace_to_steps(tr)
    print(f"  trace 0: T={tr.T}, T_action={tr.T_action}, gt={tr.mistake_step} (action_idx={tr.mistake_step_action})")

    n_smoke = 5
    print(f"\nRunning {n_smoke} steps × {len(discs)} discriminators = {n_smoke * len(discs)} calls...")
    print(f"{'step':<5} | " + " | ".join(f"{d.id[:38]:<38}" for d in discs))
    print("-" * (8 + 41 * len(discs)))

    for t in range(min(n_smoke, len(steps))):
        prompt = build_json_discriminator_prompt(steps[t])
        row = [f"{t:<5}"]
        for d in discs:
            t0 = time.time()
            try:
                theta = d.query(prompt)
                dt = time.time() - t0
                row.append(f"θ={theta:.3f} ({dt:.1f}s) fb={d.fallback_count:<3}".ljust(38))
            except Exception as e:
                err = str(e).replace("\n", " ")[:60]
                row.append(f"ERR: {err}".ljust(38))
        print(" | ".join(row))

    print(f"\nFallback counts (out of {n_smoke}):")
    for d in discs:
        flag = "⚠ HIGH" if d.fallback_count >= n_smoke // 2 else ""
        print(f"  {d.id:<60} {d.fallback_count}/{n_smoke}  {flag}")


if __name__ == "__main__":
    main()
