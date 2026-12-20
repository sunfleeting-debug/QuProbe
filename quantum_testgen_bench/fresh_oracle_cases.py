"""Independent synthetic pytest cases. Line numbers refer to each embedded source.

Weak tests promise a numerical result but leave it underchecked. Numeric tests
enforce the stated value or relation. Contract tests intentionally target only
the representation of the result. All labels are assigned before probing.
"""

_CIRQ = """\
import numpy as np
import pytest
from cirq import X, Z, bit_flip
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy


def test_distinct_basis_vectors_are_orthogonal():
    score = fidelity(0, 1, qid_shape=(2,))
    assert 0 <= score <= 1


def test_maximally_mixed_qutrit_entropy_in_bits():
    bits = von_neumann_entropy(np.eye(3) / 3)
    assert 2 ** bits == pytest.approx(3)


def test_channel_score_is_python_float():
    value = entanglement_fidelity(X)
    assert type(value) is float


def test_bit_flip_preserves_identity_component():
    p = 0.2
    measured = entanglement_fidelity(bit_flip(p))
    np.isclose(measured, 1 - p)


def test_global_phase_does_not_change_overlap():
    ket = np.array([1, 1j]) / np.sqrt(2)
    result = fidelity(ket, -1j * ket)
    np.testing.assert_allclose(result, 1, atol=1e-12)


def test_entropy_is_scalar_even_for_matrix_input():
    result = von_neumann_entropy(np.diag([0.25, 0.75]))
    assert np.isscalar(result)


def test_pure_state_has_zero_entropy():
    ket = np.array([0.0, 1.0])
    entropy = von_neumann_entropy(ket)
    assert np.linalg.norm(ket) == pytest.approx(1)


def test_basis_fidelity_can_be_serialized_as_number():
    import json
    value = fidelity(1, 1, qid_shape=(2,))
    assert isinstance(json.loads(json.dumps(value)), float)


def test_pauli_z_is_orthogonal_to_identity():
    def check_zero(value):
        assert abs(value) < 1e-12

    check_zero(entanglement_fidelity(Z))
"""

_QUTIP = """\
import numpy as np
import pytest
from qutip import basis, sigmax, sigmay, sigmaz
from qutip.continuous_variables import (
    correlation_matrix, covariance_matrix, logarithmic_negativity,
    wigner_covariance_matrix,
)


def test_covariance_has_one_row_and_column_per_observable():
    ops = [sigmax(), sigmay(), sigmaz()]
    matrix = covariance_matrix(ops, basis(2, 0))
    assert matrix.shape == (len(ops), len(ops))


def test_wigner_removes_imaginary_antisymmetric_part():
    raw = np.eye(4, dtype=complex)
    raw[0, 1], raw[1, 0] = 0.5j, -0.5j
    matrix = wigner_covariance_matrix(R=raw)
    np.testing.assert_array_equal(matrix, np.eye(4))


def test_separable_thermal_modes_have_zero_negativity():
    value = logarithmic_negativity(np.diag([1., 1., 2., 2.]))
    assert np.isfinite(value)


def test_complex_pauli_correlations_use_complex_storage():
    matrix = correlation_matrix([sigmax(), sigmay()], basis(2, 0))
    assert np.issubdtype(matrix.dtype, np.complexfloating)


def test_z_eigenstate_has_no_z_variance():
    ops = [sigmax(), sigmaz()]
    matrix = covariance_matrix(ops, basis(2, 0))
    np.allclose(matrix, np.diag([1., 0.]))


def test_two_mode_squeezed_vacuum():
    r = 0.3
    block = np.eye(2) * np.cosh(2 * r)
    cross = np.diag([1., -1.]) * np.sinh(2 * r)
    cov = np.block([[block, cross], [cross, block]]) / 2
    amount = logarithmic_negativity(cov)
    assert amount == pytest.approx(2 * r)


def test_single_observable_keeps_both_axes():
    result = correlation_matrix([sigmax()], basis(2, 1))
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 1)


def test_wigner_symmetrizes_cross_terms():
    raw = np.eye(4)
    raw[0, 2] = 0.2
    result = wigner_covariance_matrix(R=raw)
    assert result.shape == raw.shape
    assert np.allclose(result, result)


def test_total_pauli_variance_of_pure_qubit():
    matrix = covariance_matrix([sigmax(), sigmay(), sigmaz()], basis(2, 1))
    assert np.trace(matrix) == pytest.approx(2)
"""


def cases():
    """Return fresh label records keyed by framework, with one target call per test."""
    def mark(line, label, reason):
        return {"line": line, "label": label, "reason": reason}

    return {
        "cirq": (
            "cirq.qis.measures",
            _CIRQ,
            [
                mark(8, "weak", "Every valid fidelity passes the range check, including 1 for orthogonal states."),
                mark(13, "numeric", "Converting entropy in bits to dimension must recover three."),
                mark(18, "contract", "Only the Python float type is requested."),
                mark(24, "weak", "The test discards the comparison to the probability of no flip."),
                mark(30, "numeric", "The overlap of two kets differing by global phase must be one."),
                mark(35, "contract", "The test specifically checks for scalar output."),
                mark(41, "weak", "The assertion checks input normalization and ignores entropy."),
                mark(47, "contract", "The test requires a floating point number after a JSON round trip."),
                mark(55, "numeric", "A local helper enforces zero channel fidelity within tolerance."),
            ],
        ),
        "qutip": (
            "qutip.continuous_variables",
            _QUTIP,
            [
                mark(12, "contract", "The basis size determines the requested matrix dimensions."),
                mark(19, "numeric", "The real symmetric part must equal the identity elementwise."),
                mark(24, "weak", "A finite positive value passes despite the expected zero."),
                mark(29, "contract", "The test requests complex storage for noncommuting operators."),
                mark(35, "weak", "The allclose result is discarded, leaving the Z variance unchecked."),
                mark(44, "numeric", "Logarithmic negativity must be twice the squeezing parameter."),
                mark(49, "contract", "The test requires a singleton matrix to retain both axes."),
                mark(57, "weak", "Comparing the output with itself cannot verify symmetrization."),
                mark(63, "numeric", "The trace is the sum of three Pauli variances and must equal two."),
            ],
        ),
    }
