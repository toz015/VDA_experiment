"""Unit tests for binary-search decoding of our theta_hat.

Pure logic — no .npz files. Halve-and-recurse on the heavier half; tiebreak
keeps the left half (smaller indices), matching Who&When's convention.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_binary_search_returns_global_peak_when_isolated():
    from score_binary_search_ours import binary_search_decode
    # mass concentrated at step 5; halving lands there
    prob = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0])
    assert binary_search_decode(prob) == 5


def test_binary_search_picks_first_half_when_heavier():
    from score_binary_search_ours import binary_search_decode
    # first half dominates -> result is in first half
    prob = np.array([0.5, 0.4, 0.0, 0.0])
    assert binary_search_decode(prob) in (0, 1)


def test_binary_search_picks_last_half_when_heavier():
    from score_binary_search_ours import binary_search_decode
    prob = np.array([0.0, 0.0, 0.4, 0.5])
    assert binary_search_decode(prob) in (2, 3)


def test_binary_search_tiebreak_keeps_left():
    from score_binary_search_ours import binary_search_decode
    # equal halves -> left wins
    prob = np.array([0.5, 0.5])
    assert binary_search_decode(prob) == 0


def test_binary_search_single_step():
    from score_binary_search_ours import binary_search_decode
    assert binary_search_decode(np.array([0.7])) == 0
