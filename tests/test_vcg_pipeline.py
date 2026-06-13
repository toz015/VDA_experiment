"""Tests for vcg.blame (Phase 4) and vcg.pipeline (Algorithms 5/6)."""

import numpy as np
import pytest

from vcg.blame import attribute_blame
from vcg.pipeline import run_pipeline


WORKED_EXAMPLE_THETA = np.array(
    [
        [0.20, 0.85, 0.10, 0.75],
        [0.30, 0.60, 0.80, 0.70],
        [0.25, 0.90, 0.15, 0.80],
    ]
)
WORKED_EXAMPLE_AGENTS = ["A1", "A2", "A1", "A2"]   # T_1 = {0, 2}, T_2 = {1, 3}


def test_blame_worked_example():
    """Note: with d_bar = (0.248, 0.797, 0.345, 0.755) and c_t = 0.5,
    S* = {1, 3}, agent A2 (= note's "Agent 2") gets ~1.55."""
    theta_bar = np.array([0.248, 0.797, 0.345, 0.755])
    res = attribute_blame(theta_bar, WORKED_EXAMPLE_AGENTS, c_t=0.5)
    assert res.blame_set == [1, 3]
    assert res.predicted_agent == "A2"
    assert res.agent_blame["A2"] == pytest.approx(0.797 + 0.755, abs=1e-9)
    assert res.predicted_step == 1   # argmax theta_bar is t=1


def test_blame_empty_set_when_all_below_threshold():
    theta_bar = np.array([0.1, 0.2, 0.3])
    res = attribute_blame(theta_bar, ["X", "Y", "Z"], c_t=0.5)
    assert res.blame_set == []
    assert res.predicted_agent is None
    assert res.predicted_step == 2  # still argmax even when below threshold


def test_blame_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        attribute_blame(np.array([0.1, 0.2]), ["A"], c_t=0.5)


def test_pipeline_R0_skips_omd():
    """R=0: theta_hat_final == theta_hat_raw and OMD history has only the init."""
    res = run_pipeline(WORKED_EXAMPLE_THETA, step_agents=WORKED_EXAMPLE_AGENTS, R=0)
    np.testing.assert_allclose(res.theta_hat_final, res.theta_hat_raw)
    assert len(res.omd_history) == 1
    assert res.payment_history == []
    assert res.payments_total is None


def test_pipeline_blame_consistent_with_phase4():
    res = run_pipeline(WORKED_EXAMPLE_THETA, step_agents=WORKED_EXAMPLE_AGENTS, R=0)
    assert res.blame is not None
    # Worked example: predicted agent is A2, predicted step is argmax(theta_bar).
    assert res.blame.predicted_agent == "A2"
    assert res.blame.predicted_step == int(np.argmax(res.theta_bar))


def test_pipeline_R_positive_runs_and_payments_recorded():
    res = run_pipeline(WORKED_EXAMPLE_THETA, step_agents=WORKED_EXAMPLE_AGENTS, R=3)
    assert len(res.payment_history) <= 3
    assert res.payments_total is not None
    assert res.payments_total.shape == (3,)


def test_pipeline_descent_direction_doesnt_crash():
    """Sanity: 'descent' direction is a valid configuration."""
    res = run_pipeline(
        WORKED_EXAMPLE_THETA, step_agents=WORKED_EXAMPLE_AGENTS,
        R=2, omd_direction="descent",
    )
    assert res.theta_bar.shape == (4,)


def test_pipeline_invalid_direction_raises():
    with pytest.raises(ValueError):
        run_pipeline(WORKED_EXAMPLE_THETA, R=1, omd_direction="bogus")
