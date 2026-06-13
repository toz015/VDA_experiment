"""Tests for vcg.payment — anchored on the worked example.

The note's §5.2 formula Pi_k = S_{-k}(d*_{-k}) - S_{-k}(d*) is a standard
VCG externality: it measures how much OTHERS can improve when k is removed.
Outliers therefore receive the HIGHEST Pi (they distort the consensus away
from where others would otherwise place it). The note's narrative paragraph
calls Pi the "informational contribution" with the opposite ordering — that
text contradicts its own formula. We anchor tests on the formula.
"""

import numpy as np
import pytest

from vcg.allocation import solve_allocation
from vcg.payment import compute_vcg_payments


WORKED_EXAMPLE_THETA = np.array(
    [
        [0.20, 0.85, 0.10, 0.75],
        [0.30, 0.60, 0.80, 0.70],
        [0.25, 0.90, 0.15, 0.80],
    ]
)


def test_payments_nonneg_and_outlier_highest():
    """All payments >= 0; D_2 (the outlier) has the HIGHEST externality."""
    res = solve_allocation(WORKED_EXAMPLE_THETA, L=200, tau=1e-12)
    pay = compute_vcg_payments(WORKED_EXAMPLE_THETA, res)
    assert (pay.payments >= 0.0).all()
    # D_2 = index 1 is the outlier — it imposes the largest externality.
    assert np.argmax(pay.payments) == 1


def test_externality_externality_strictly_positive_for_outlier():
    """The outlier's payment should be strictly larger than either consistent
    discriminator's payment — both numerically and by a clear margin."""
    res = solve_allocation(WORKED_EXAMPLE_THETA, L=200, tau=1e-12)
    pay = compute_vcg_payments(WORKED_EXAMPLE_THETA, res)
    assert pay.payments[1] > pay.payments[0] + 1e-3
    assert pay.payments[1] > pay.payments[2] + 1e-3


def test_identical_discriminators_zero_payments():
    """If all K discriminators report identically, removing any one
    leaves the allocation unchanged, so Pi_k = 0 for all k."""
    base = np.array([0.1, 0.4, 0.7, 0.9])
    theta = np.stack([base, base, base], axis=0)
    res = solve_allocation(theta, L=200, tau=1e-12)
    pay = compute_vcg_payments(theta, res)
    np.testing.assert_allclose(pay.payments, [0.0, 0.0, 0.0], atol=1e-8)


def test_loo_results_length():
    res = solve_allocation(WORKED_EXAMPLE_THETA, L=200, tau=1e-12)
    pay = compute_vcg_payments(WORKED_EXAMPLE_THETA, res)
    assert len(pay.leave_one_out) == WORKED_EXAMPLE_THETA.shape[0]
    for r in pay.leave_one_out:
        assert r.d.shape == (WORKED_EXAMPLE_THETA.shape[1],)
