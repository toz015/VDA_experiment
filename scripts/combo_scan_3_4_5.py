"""Scan all K=3 / K=4 / K=5 combinations from the K=6 discriminator pool.

Computes, per combination per subset:
  - FY  : first-Yes (M=K consensus)  on the K-sliced theta_hat
  - BS  : binary-search              on the mean of the K-sliced theta_hat
  - AM  : argmax                     on the mean of the K-sliced theta_hat
  - PV  : Power-VCG with per-subset headline anchors (HC: L1-Huber p=1, c=0.05,
          eps=1e-6; AG: Power p=1.75, c=1.0, eps=0.10). R = 0 throughout.

Total combinations:
  C(6,3) + C(6,4) + C(6,5) = 20 + 15 + 6 = 41 per subset.

Output:
  scripts/combo_scan_3_4_5_results.json — full {subset, K, combo, FY, BS, AM, PV, n}
  plus a printed summary table sorted by pooled PV.

Usage:
  python scripts/combo_scan_3_4_5.py
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_first_yes_ours import majority_first_yes  # noqa: E402
from score_binary_search_ours import binary_search_decode  # noqa: E402
from vcg.pipeline_l1huber import run_pipeline_l1huber  # noqa: E402
from vcg.pipeline_power import run_pipeline_power  # noqa: E402
from run_power import load_step_agents  # noqa: E402


SUBSET_CONFIG = {
    "Hand-Crafted": {
        "k6_dir": ROOT / "data" / "reports" / "Hand-Crafted_hybrid_v2_k6",
        "mechanism": "l1huber",
        "mech_kwargs": dict(c=0.05, R=0, c_t=0.5, eta_0=0.3, eta_p=0.7,
                            delta=1e-4, L=100, tau=1e-10, eps=1e-6,
                            report_eps=None, omd_direction="ascent"),
    },
    "Algorithm-Generated": {
        "k6_dir": ROOT / "data" / "reports" / "Algorithm-Generated_hybrid_v2_k6",
        "mechanism": "power",
        "mech_kwargs": dict(c=1.0, p=1.75, R=0, c_t=0.5, eta_0=0.3, eta_p=0.7,
                            delta=1e-4, L=100, tau=1e-10, eps=1e-6,
                            report_eps=0.10, omd_direction="ascent"),
    },
}

D_LABELS = {0: "gem3F", 1: "qwen", 2: "gptOSS",
            3: "DSv3.2", 4: "gem2.5F", 5: "qwen235B"}


def load_traces(subset, k6_dir):
    """Returns list of (trace_id, theta_hat[6,T], gt_step, step_agents)."""
    files = sorted(k6_dir.glob("*.npz"), key=lambda p: int(p.stem))
    out = []
    for f in files:
        tid = int(f.stem)
        with np.load(f, allow_pickle=True) as z:
            ms = z["mistake_step"]
            ms = ms.item() if hasattr(ms, "item") else ms
            if ms is None:
                continue
            theta = np.asarray(z["theta_hat"], dtype=np.float64)
        try:
            sa = load_step_agents(subset, tid)
        except FileNotFoundError:
            continue
        if len(sa) != theta.shape[1]:
            continue
        out.append((tid, theta, int(ms), sa))
    return out


def score_combo(subset_cfg, traces, keep):
    """For one (subset, combo), return (FY, BS, AM, PV) hits and n."""
    K = len(keep)
    mech = subset_cfg["mechanism"]
    mech_kwargs = subset_cfg["mech_kwargs"]
    n = fy = bs = am = pv = 0
    for _, theta, gt, sa in traces:
        th_sub = theta[keep, :]
        mean_th = th_sub.mean(axis=0)
        n += 1
        if majority_first_yes(th_sub, threshold=0.5, fallback="argmax", M=K) == gt:
            fy += 1
        if binary_search_decode(mean_th) == gt:
            bs += 1
        if int(np.argmax(mean_th)) == gt:
            am += 1
        if mech == "l1huber":
            res = run_pipeline_l1huber(th_sub, step_agents=sa, **mech_kwargs)
        else:
            res = run_pipeline_power(th_sub, step_agents=sa, **mech_kwargs)
        if res.blame.predicted_step == gt:
            pv += 1
    return {"n": n, "FY": fy, "BS": bs, "AM": am, "PV": pv}


def main():
    print("Loading K=6 traces (HC + AG)...")
    cache = {}
    for subset, cfg in SUBSET_CONFIG.items():
        cache[subset] = load_traces(subset, cfg["k6_dir"])
        print(f"  {subset}: {len(cache[subset])} traces")

    all_results = []
    total = sum(len(list(combinations(range(6), k))) for k in (3, 4, 5))
    print(f"\nScanning {total} combos × 2 subsets...")
    i = 0
    for k in (3, 4, 5):
        for combo in combinations(range(6), k):
            i += 1
            for subset in SUBSET_CONFIG:
                r = score_combo(SUBSET_CONFIG[subset], cache[subset], list(combo))
                r["subset"] = subset
                r["K"] = k
                r["combo"] = combo
                all_results.append(r)
            print(f"  [{i:>2d}/{total}] K={k} combo={''.join(str(c) for c in combo)}",
                  flush=True)

    out_path = ROOT / "scripts" / "combo_scan_3_4_5_results.json"
    with open(out_path, "w") as f:
        json.dump([{**r, "combo": list(r["combo"])} for r in all_results], f, indent=2)
    print(f"\nWrote {out_path}")

    # Build pooled-PV table sorted desc per K
    by_combo = {}
    for r in all_results:
        key = (r["K"], r["combo"])
        by_combo.setdefault(key, {})[r["subset"]] = r
    rows = []
    for (K, combo), per_subset in by_combo.items():
        hc = per_subset["Hand-Crafted"]
        ag = per_subset["Algorithm-Generated"]
        pooled_pv = (hc["PV"] + ag["PV"]) / (hc["n"] + ag["n"])
        rows.append({
            "K": K, "combo": combo,
            "label": "+".join(D_LABELS[c] for c in combo),
            "HC_n": hc["n"], "HC_FY": hc["FY"], "HC_BS": hc["BS"],
            "HC_AM": hc["AM"], "HC_PV": hc["PV"],
            "AG_n": ag["n"], "AG_FY": ag["FY"], "AG_BS": ag["BS"],
            "AG_AM": ag["AM"], "AG_PV": ag["PV"],
            "pooled_PV": pooled_pv,
        })

    for K in (3, 4, 5):
        print(f"\n=== K = {K}  (sorted by pooled Power-VCG, desc) ===")
        ksub = sorted([r for r in rows if r["K"] == K],
                      key=lambda r: -r["pooled_PV"])
        print(f"  {'combo':<8s} {'HC FY':>6s} {'HC BS':>6s} {'HC AM':>6s} {'HC PV':>6s}  "
              f"{'AG FY':>6s} {'AG BS':>6s} {'AG AM':>6s} {'AG PV':>6s}  {'pool PV':>7s}")
        for r in ksub:
            tag = "".join(str(c) for c in r["combo"])
            def pct(h, n): return f"{h/n*100:>5.1f}"
            print(f"  {tag:<8s} "
                  f"{pct(r['HC_FY'], r['HC_n']):>6s} {pct(r['HC_BS'], r['HC_n']):>6s} "
                  f"{pct(r['HC_AM'], r['HC_n']):>6s} {pct(r['HC_PV'], r['HC_n']):>6s}  "
                  f"{pct(r['AG_FY'], r['AG_n']):>6s} {pct(r['AG_BS'], r['AG_n']):>6s} "
                  f"{pct(r['AG_AM'], r['AG_n']):>6s} {pct(r['AG_PV'], r['AG_n']):>6s}  "
                  f"{r['pooled_PV']*100:>6.1f}")


if __name__ == "__main__":
    main()
