"""Unit tests for the Who&When 'first-Yes' decoding of our theta_hat.

Pure logic — no .npz files, no LLM calls. Exercises the first-Yes rule
(first step whose P('A') strictly exceeds the threshold), both no-crossing
fallbacks, and the M-of-K majority aggregator.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


# --- first_yes: single discriminator ------------------------------------

def test_first_yes_returns_first_crossing_not_argmax():
    from score_first_yes_ours import first_yes
    # step 1 crosses (0.6) before the higher peak at step 3 (0.9)
    prob = np.array([0.1, 0.6, 0.2, 0.9])
    assert first_yes(prob, threshold=0.5) == 1


def test_first_yes_no_crossing_miss_returns_minus_one():
    from score_first_yes_ours import first_yes
    prob = np.array([0.1, 0.2, 0.3])
    assert first_yes(prob, threshold=0.5, fallback="miss") == -1


def test_first_yes_no_crossing_argmax_returns_peak():
    from score_first_yes_ours import first_yes
    prob = np.array([0.1, 0.4, 0.3])
    assert first_yes(prob, threshold=0.5, fallback="argmax") == 1


def test_first_yes_threshold_is_strict():
    from score_first_yes_ours import first_yes
    # exactly 0.5 does NOT cross; first strict crossing is step 2 (0.7)
    prob = np.array([0.5, 0.5, 0.7])
    assert first_yes(prob, threshold=0.5) == 2


# --- majority_first_yes: M-of-K aggregator -------------------------------

def test_majority_first_yes_picks_second_smallest():
    from score_first_yes_ours import majority_first_yes
    theta = np.array([
        [0.1, 0.9, 0.1],   # first-Yes = 1
        [0.8, 0.1, 0.1],   # first-Yes = 0
        [0.1, 0.2, 0.7],   # first-Yes = 2
    ])
    # per-model first-Yes = [1, 0, 2] -> sorted [0,1,2] -> M=2 -> 1
    assert majority_first_yes(theta, threshold=0.5, M=2) == 1


def test_majority_first_yes_all_miss_returns_minus_one():
    from score_first_yes_ours import majority_first_yes
    theta = np.array([
        [0.1, 0.2, 0.3],
        [0.2, 0.1, 0.3],
        [0.3, 0.2, 0.1],
    ])
    assert majority_first_yes(theta, threshold=0.5, fallback="miss", M=2) == -1


def test_majority_first_yes_mixed_miss_variant():
    from score_first_yes_ours import majority_first_yes
    theta = np.array([
        [0.1, 0.1, 0.6, 0.0, 0.0],   # first-Yes = 2
        [0.1, 0.1, 0.1, 0.1, 0.9],   # first-Yes = 4
        [0.1, 0.1, 0.1, 0.1, 0.1],   # miss -> +inf under "miss"
    ])
    # sorted [2, 4, inf] -> M=2 -> 4
    assert majority_first_yes(theta, threshold=0.5, fallback="miss", M=2) == 4


def test_majority_first_yes_mixed_argmax_variant():
    from score_first_yes_ours import majority_first_yes
    theta = np.array([
        [0.1, 0.1, 0.6, 0.0, 0.0],   # first-Yes = 2
        [0.1, 0.1, 0.1, 0.1, 0.9],   # first-Yes = 4
        [0.1, 0.1, 0.1, 0.1, 0.1],   # miss -> argmax = 0 (first max)
    ])
    # sorted [0, 2, 4] -> M=2 -> 2
    assert majority_first_yes(theta, threshold=0.5, fallback="argmax", M=2) == 2
