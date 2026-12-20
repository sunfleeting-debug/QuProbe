"""Independently labelled development cases. Lines are one-based in each pytest source."""


def cases():
    return {
        "qiskit": (
            "qiskit.quantum_info.analysis.distance",
            """import math
import pytest
from qiskit.quantum_info.analysis.distance import hellinger_distance, hellinger_fidelity


def test_disjoint_counts_have_maximum_distance():
    result = hellinger_distance({"0": 10}, {"1": 30})
    assert 0.0 <= result <= 1.0


def test_one_quarter_overlap():
    assert hellinger_fidelity(
        {"00": 9}, {"00": 1, "11": 3}
    ) == pytest.approx(0.25)


def test_distance_builtin_float():
    result = hellinger_distance({"0": 1}, {"0": 2, "1": 1})
    assert type(result) is float


def test_equal_proportions_have_unit_fidelity():
    result = hellinger_fidelity({"0": 2, "1": 1}, {"0": 4, "1": 2})
    math.isclose(result, 1.0)


def test_fidelity_scalar_type():
    assert isinstance(hellinger_fidelity({"a": 1}, {"b": 1}), float)


def test_distance_with_half_the_mass_shared():
    p = {"x": 1, "y": 1}
    q = {"y": 2, "z": 2}
    distance = hellinger_distance(p, q)
    assert math.isclose(distance**2, 0.5, abs_tol=1e-12)


def test_distance_float_hex_representation():
    value = hellinger_distance({"0": 2}, {"1": 1})
    assert value.hex().startswith("0x") and "p" in value.hex()


def test_swap_weights_fidelity():
    value = hellinger_fidelity({"x": 1, "y": 3}, {"x": 3, "y": 1})
    assert abs(value - 0.75) < 1e-12


def test_zero_distance_for_rescaled_counts():
    value = hellinger_distance({"0": 1, "1": 1}, {"0": 2, "1": 2})
    assert value == pytest.approx(value)
""",
            [
                {
                    "line": 7,
                    "label": "weak",
                    "reason": "The entire legal range passes even though disjoint counts require distance one.",
                },
                {
                    "line": 12,
                    "label": "numeric",
                    "reason": "The shared outcome has probability one quarter in the second distribution.",
                },
                {
                    "line": 18,
                    "label": "contract",
                    "reason": "The test requires a built-in float.",
                },
                {
                    "line": 23,
                    "label": "weak",
                    "reason": "The return value of math.isclose is discarded.",
                },
                {
                    "line": 28,
                    "label": "contract",
                    "reason": "The assertion checks only float membership.",
                },
                {
                    "line": 34,
                    "label": "numeric",
                    "reason": "The shared mass gives a squared distance of one half.",
                },
                {
                    "line": 39,
                    "label": "contract",
                    "reason": "The test checks the syntax of the hexadecimal representation.",
                },
                {
                    "line": 44,
                    "label": "numeric",
                    "reason": "Swapping the two weights gives squared overlap three quarters.",
                },
                {
                    "line": 49,
                    "label": "weak",
                    "reason": "The approximate reference is the measured distance itself.",
                },
            ],
        ),
        "pennylane": (
            "pennylane.kernels.postprocessing",
            """import numpy as np
from pennylane.kernels.postprocessing import displace_matrix, flip_matrix, threshold_matrix


def test_flip_preserves_matrix_dimensions():
    kernel = np.diag([3.0, -2.0, 1.0])
    result = flip_matrix(kernel)
    assert result.shape == kernel.shape


def test_displacement_shifts_both_eigenvalues():
    shifted = displace_matrix(np.diag([-2.0, 5.0]))
    assert np.isfinite(shifted).all()


def test_clip_one_negative_mode():
    clipped = threshold_matrix(np.array([[1.0, 3.0], [3.0, 1.0]]))
    np.testing.assert_allclose(clipped, [[2, 2], [2, 2]], atol=1e-12)


def test_flip_reflects_both_negative_entries():
    result = flip_matrix(np.diag([-1.0, -4.0]))
    expected = np.diag([1.0, 4.0])
    np.allclose(result, expected)


def test_displacement_keeps_float64_dtype():
    result = displace_matrix(np.diag([1.0, -0.5]))
    assert result.dtype == np.dtype("float64")


def test_flip_exchange_matrix():
    np.testing.assert_allclose(
        flip_matrix(np.array([[0.0, 1.0], [1.0, 0.0]])),
        np.eye(2),
        atol=1e-12,
    )


def test_threshold_erases_negative_diagonal():
    result = threshold_matrix(np.diag([-1.0, -2.0]))
    assert np.array_equal(result, result.copy())


def test_displacement_on_coupled_inputs():
    shifted = displace_matrix(np.array([[2.0, -3.0], [-3.0, 2.0]]))
    expected = np.array([[3.0, -3.0], [-3.0, 3.0]])
    assert np.linalg.norm(shifted - expected) < 1e-12


def test_threshold_returns_numpy_array():
    assert isinstance(threshold_matrix(np.diag([2.0, 1.0])), np.ndarray)
""",
            [
                {
                    "line": 7,
                    "label": "contract",
                    "reason": "The test requires the original matrix shape.",
                },
                {
                    "line": 12,
                    "label": "weak",
                    "reason": "Any finite matrix passes even if neither eigenvalue was shifted.",
                },
                {
                    "line": 17,
                    "label": "numeric",
                    "reason": "Clipping the negative eigenvalue leaves a rank-one matrix of twos.",
                },
                {
                    "line": 22,
                    "label": "weak",
                    "reason": "The numerical comparison is evaluated but its Boolean result is ignored.",
                },
                {
                    "line": 28,
                    "label": "contract",
                    "reason": "Only the floating-point dtype is specified.",
                },
                {
                    "line": 34,
                    "label": "numeric",
                    "reason": "Reflecting the negative eigenvalue of the exchange matrix yields the identity.",
                },
                {
                    "line": 41,
                    "label": "weak",
                    "reason": "Comparing with a copy cannot detect residual negative entries.",
                },
                {
                    "line": 46,
                    "label": "numeric",
                    "reason": "The Frobenius norm bounds the error across every entry after a unit shift.",
                },
                {
                    "line": 52,
                    "label": "contract",
                    "reason": "The assertion checks only the NumPy container type.",
                },
            ],
        ),
    }
