"""Unit tests for merge_theta_hat.merge_one_trace.

Pure logic — no .npz files written. Synthetic per-source dicts mirror the
in-memory shape that np.load(...).items returns.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _src(theta, ids, ms=4, ma="WebSurfer"):
    return {
        "theta_hat": np.asarray(theta, dtype=np.float64),
        "model_ids": np.array(ids, dtype=object),
        "fallback_counts": np.zeros(len(ids), dtype=np.int64),
        "mistake_step": np.array(ms),
        "mistake_agent": np.array(ma),
    }


def test_merge_stacks_rows_in_source_order():
    from merge_theta_hat import merge_one_trace
    a = _src([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
            ["gem", "qwen", "gpt-oss"])
    b = _src([[0.11, 0.22, 0.33], [0.44, 0.55, 0.66]], ["llama", "mistral"])
    merged = merge_one_trace([a, b])
    assert merged["theta_hat"].shape == (5, 3)
    np.testing.assert_allclose(merged["theta_hat"][0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(merged["theta_hat"][4], [0.44, 0.55, 0.66])
    assert list(merged["model_ids"]) == ["gem", "qwen", "gpt-oss", "llama", "mistral"]


def test_merge_concatenates_fallback_counts():
    from merge_theta_hat import merge_one_trace
    a = _src([[0.1, 0.2]], ["gem"])
    a["fallback_counts"] = np.array([2], dtype=np.int64)
    b = _src([[0.3, 0.4]], ["llama"])
    b["fallback_counts"] = np.array([5], dtype=np.int64)
    merged = merge_one_trace([a, b])
    np.testing.assert_array_equal(merged["fallback_counts"], [2, 5])


def test_merge_preserves_mistake_step_and_agent():
    from merge_theta_hat import merge_one_trace
    a = _src([[0.1, 0.2]], ["gem"], ms=7, ma="Assistant")
    b = _src([[0.3, 0.4]], ["llama"], ms=7, ma="Assistant")
    merged = merge_one_trace([a, b])
    assert int(merged["mistake_step"]) == 7
    assert str(merged["mistake_agent"]) == "Assistant"


def test_merge_rejects_mismatched_mistake_step():
    from merge_theta_hat import merge_one_trace
    a = _src([[0.1, 0.2]], ["gem"], ms=4)
    b = _src([[0.3, 0.4]], ["llama"], ms=7)
    with pytest.raises(ValueError, match="mistake_step"):
        merge_one_trace([a, b])


def test_merge_rejects_mismatched_T():
    from merge_theta_hat import merge_one_trace
    a = _src([[0.1, 0.2, 0.3]], ["gem"])
    b = _src([[0.4, 0.5]], ["llama"])
    with pytest.raises(ValueError, match="T="):
        merge_one_trace([a, b])
