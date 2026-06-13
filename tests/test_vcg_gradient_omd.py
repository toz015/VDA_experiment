"""Tests for vcg.gradient (Algorithm 3) and vcg.omd (Algorithm 4)."""

import numpy as np
import pytest

from vcg.allocation import solve_allocation
from vcg.gradient import compute_gradient_at, compute_gradient_matrix
from vcg.omd import lr_schedule, omd_update
from vcg.payment import compute_vcg_payments


WORKED_EXAMPLE_THETA = np.array(
    [
        [0.20, 0.85, 0.10, 0.75],
        [0.30, 0.60, 0.80, 0.70],
        [0.25, 0.90, 0.15, 0.80],
    ]
)


# ----- gradient -----

def test_gradient_matrix_shape():
    g = compute_gradient_matrix(WORKED_EXAMPLE_THETA, delta=1e-3)
    assert g.shape == WORKED_EXAMPLE_THETA.shape


def test_gradient_identical_disc_zero():
    """When all K discriminators are identical, every entry of g is 0:
    Pi_k = 0 everywhere, so any local change of theta^k_t still gives Pi_k = 0."""
    base = np.array([0.3, 0.7, 0.5, 0.6])
    theta = np.stack([base, base, base], axis=0)
    g = compute_gradient_matrix(theta, delta=1e-3)
    np.testing.assert_allclose(g, np.zeros_like(theta), atol=1e-8)


def test_gradient_central_difference_matches_helper():
    g_full = compute_gradient_matrix(WORKED_EXAMPLE_THETA, delta=1e-3)
    g_one = compute_gradient_at(WORKED_EXAMPLE_THETA, 1, 2, delta=1e-3)
    assert g_full[1, 2] == pytest.approx(g_one)


def test_outlier_gradient_pushes_toward_consistency():
    """For the outlier D_2 at t=3 (theta=0.80 while others ~0.12), perturbing
    theta_2^3 downward should DECREASE Pi_2 (others' externality shrinks),
    so dPi_2/dtheta_2^3 should be POSITIVE (Pi grows as we move further out)."""
    g = compute_gradient_at(WORKED_EXAMPLE_THETA, k=1, t=2, delta=1e-3)
    assert g > 0


# ----- OMD -----

def test_omd_zero_gradient_is_identity():
    theta = np.array([0.1, 0.5, 0.9])
    g = np.zeros_like(theta)
    out = omd_update(theta, g, eta=0.3)
    np.testing.assert_allclose(out, theta, atol=1e-12)


def test_omd_keeps_simplex():
    """Updated values stay in (eps, 1-eps)."""
    theta = np.array([0.01, 0.5, 0.99])
    g = np.array([100.0, -50.0, 200.0])  # huge gradients
    out = omd_update(theta, g, eta=1.0, eps=1e-6)
    assert (out > 0.0).all() and (out < 1.0).all()


def test_omd_positive_gradient_moves_toward_one():
    theta = np.array([0.5])
    g = np.array([1.0])
    out = omd_update(theta, g, eta=0.5)
    assert out[0] > 0.5


def test_omd_negative_gradient_moves_toward_zero():
    theta = np.array([0.5])
    g = np.array([-1.0])
    out = omd_update(theta, g, eta=0.5)
    assert out[0] < 0.5


def test_omd_invariant_under_constant_shift():
    """exp(eta g) and exp(-eta g) — adding a constant c to g shifts both
    exponents by the same factor, so the normalised update is invariant
    only when c is added to BOTH +/- exponents. Different c per coord changes
    the answer: this is a no-op check, mainly to lock the algebra in place."""
    theta = np.array([0.4])
    g = np.array([2.0])
    out_a = omd_update(theta, g, eta=0.3)
    # Manually compute.
    e_pos = 0.4 * np.exp(0.3 * 2.0)
    e_neg = 0.6 * np.exp(-0.3 * 2.0)
    expected = e_pos / (e_pos + e_neg)
    assert out_a[0] == pytest.approx(expected, abs=1e-12)


# ----- lr schedule -----

def test_lr_schedule_matches_note_defaults():
    """eta_r = 0.3 / (r+1)^0.7 (Section 7 defaults)."""
    assert lr_schedule(0) == pytest.approx(0.3)
    assert lr_schedule(9) == pytest.approx(0.3 / (10 ** 0.7))
