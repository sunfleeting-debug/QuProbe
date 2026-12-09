"""Deterministic pytest suite for qiskit.quantum_info.states.densitymatrix.

All symbols under test are imported from the real installed package
(``qiskit.quantum_info.states.densitymatrix``), never from the readonly source
snapshot that lives alongside this file.
"""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.barrier import Barrier
from qiskit.circuit.library import CXGate, HGate, Reset, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Kraus,
    Operator,
    Pauli,
    ScalarOp,
    SparsePauliOp,
    Statevector,
    SuperOp,
)
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

KET0 = np.array([1.0, 0.0], dtype=complex)
KET1 = np.array([0.0, 1.0], dtype=complex)
KETP = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
KETM = np.array([1.0, -1.0], dtype=complex) / np.sqrt(2)


def bell_circuit() -> QuantumCircuit:
    """Return a deterministic Bell-pair preparation circuit (H then CX)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


@pytest.fixture
def rho0():
    return DensityMatrix(KET0)


@pytest.fixture
def rho1():
    return DensityMatrix(KET1)


@pytest.fixture
def bell():
    return DensityMatrix.from_instruction(bell_circuit())


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestInitialization:
    def test_from_ndarray_square(self):
        mat = np.array([[0.75, 0.25], [0.25, 0.25]], dtype=complex)
        rho = DensityMatrix(mat)
        assert isinstance(rho.data, np.ndarray)
        np.testing.assert_allclose(rho.data, mat)
        assert rho.dims() == (2,)

    def test_from_list(self):
        rho = DensityMatrix([[1, 0], [0, 0]])
        np.testing.assert_allclose(rho.data, np.array([[1, 0], [0, 0]], dtype=complex))

    def test_from_vector_becomes_projector(self):
        rho = DensityMatrix(KETP)
        np.testing.assert_allclose(rho.data, np.outer(KETP, KETP.conj()))
        assert rho.trace() == pytest.approx(1.0)

    def test_from_column_vector(self):
        rho = DensityMatrix(np.array([[1.0], [0.0]], dtype=complex))
        assert rho.data.shape == (2,)

    def test_from_statevector(self):
        rho = DensityMatrix(Statevector(KETP))
        np.testing.assert_allclose(rho.data, np.outer(KETP, KETP.conj()))

    def test_from_operator_uses_to_operator(self):
        op = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
        rho = DensityMatrix(op)
        np.testing.assert_allclose(rho.data, op.data)

    def test_from_instruction_h_gate(self):
        rho = DensityMatrix(HGate())
        expected = DensityMatrix(KETP).data
        np.testing.assert_allclose(rho.data, expected)

    def test_from_quantum_circuit(self):
        rho = DensityMatrix(bell_circuit())
        expected = np.zeros((4, 4), dtype=complex)
        expected[0, 0] = expected[0, 3] = expected[3, 0] = expected[3, 3] = 0.5
        np.testing.assert_allclose(rho.data, expected, atol=1e-12)

    def test_dims_int_single_qubit(self):
        rho = DensityMatrix(np.eye(2, dtype=complex) / 2, dims=2)
        assert rho.dims() == (2,)

    def test_dims_int_power_of_two_becomes_qubits(self):
        rho = DensityMatrix(np.eye(4, dtype=complex) / 4, dims=4)
        assert rho.dims() == (2, 2)

    def test_dims_tuple(self):
        rho = DensityMatrix(np.eye(6, dtype=complex) / 6, dims=(2, 3))
        assert rho.dims() == (2, 3)

    def test_dims_list(self):
        rho = DensityMatrix(np.eye(6, dtype=complex) / 6, dims=[3, 2])
        assert rho.dims() == (3, 2)

    def test_invalid_data_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix(object())

    def test_non_square_matrix_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix(np.zeros((2, 3), dtype=complex))

    def test_3d_array_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix(np.zeros((2, 2, 2), dtype=complex))


# ---------------------------------------------------------------------------
# Basic properties and protocol methods
# ---------------------------------------------------------------------------


class TestBasics:
    def test_array_protocol(self, rho0):
        arr = np.array(rho0)
        np.testing.assert_allclose(arr, rho0.data)
        assert arr.dtype == complex

    def test_array_protocol_dtype(self, rho0):
        with pytest.warns(np.exceptions.ComplexWarning):
            arr = np.array(rho0, dtype=float)
        assert arr.dtype == float

    def test_equality(self, rho0):
        assert rho0 == DensityMatrix(KET0)

    def test_inequality(self, rho0, rho1):
        assert rho0 != rho1

    def test_equality_other_type(self, rho0):
        assert rho0 != "not a density matrix"

    def test_repr_contains_dims(self, rho0):
        text = repr(rho0)
        assert text.startswith("DensityMatrix(")
        assert "dims=(2,)" in text

    def test_settings_round_trip(self, bell):
        settings = bell.settings
        assert set(settings) == {"data", "dims"}
        rebuilt = DensityMatrix(settings["data"], dims=settings["dims"])
        assert rebuilt == bell

    def test_data_is_ndarray(self, rho0):
        assert isinstance(rho0.data, np.ndarray)


# ---------------------------------------------------------------------------
# Validity, trace, purity, conjugation
# ---------------------------------------------------------------------------


class TestValidityAndInvariants:
    def test_is_valid_true(self, bell):
        assert bell.is_valid()

    def test_is_valid_false_trace(self):
        assert not DensityMatrix(np.diag([0.5, 0.4])).is_valid()

    def test_is_valid_false_non_hermitian(self):
        assert not DensityMatrix(np.array([[0.5, 1.0], [0.0, 0.5]])).is_valid()

    def test_is_valid_false_negative_eigenvalue(self):
        assert not DensityMatrix(np.diag([1.5, -0.5])).is_valid()

    def test_is_valid_with_tolerances(self):
        rho = DensityMatrix(np.diag([1.0, 1e-9]))
        assert not rho.is_valid(atol=1e-12, rtol=0)
        assert rho.is_valid(atol=1e-6, rtol=0)

    def test_trace(self, rho0):
        assert rho0.trace() == pytest.approx(1.0)

    def test_trace_non_normalized(self):
        rho = DensityMatrix(np.diag([2.0, 0.0]))
        assert rho.trace() == pytest.approx(2.0)

    def test_purity_pure_state(self, rho0):
        assert rho0.purity() == pytest.approx(1.0)

    def test_purity_mixed_state(self):
        rho = DensityMatrix(np.diag([0.5, 0.5]))
        assert rho.purity() == pytest.approx(0.5)

    def test_purity_unnormalized_vector(self):
        rho = DensityMatrix(np.array([1.0, 0.0]) * 2)
        assert rho.purity() == pytest.approx(16.0)

    def test_conjugate(self):
        mat = np.array([[0.5, 1j], [-1j, 0.5]], dtype=complex)
        rho = DensityMatrix(mat)
        conj = rho.conjugate()
        np.testing.assert_allclose(conj.data, np.conj(mat))
        assert conj.dims() == rho.dims()

    def test_to_operator(self, bell):
        op = bell.to_operator()
        assert isinstance(op, Operator)
        np.testing.assert_allclose(op.data, bell.data)
        assert op.input_dims() == bell.dims()
        assert op.output_dims() == bell.dims()


# ---------------------------------------------------------------------------
# Tensor / expand / arithmetic
# ---------------------------------------------------------------------------


class TestTensorAndArithmetic:
    def test_tensor(self, rho0, rho1):
        prod = rho0.tensor(rho1)
        np.testing.assert_allclose(prod.data, np.kron(rho0.data, rho1.data))
        assert prod.dims() == (2, 2)

    def test_tensor_accepts_raw_data(self, rho0):
        prod = rho0.tensor(KET1)
        np.testing.assert_allclose(prod.data, np.kron(rho0.data, DensityMatrix(KET1).data))

    def test_expand(self, rho0, rho1):
        prod = rho0.expand(rho1)
        np.testing.assert_allclose(prod.data, np.kron(rho1.data, rho0.data))
        assert prod.dims() == (2, 2)

    def test_tensor_and_expand_differ(self, rho0, rho1):
        assert rho0.tensor(rho1) != rho0.expand(rho1)

    def test_add(self, rho0):
        doubled = rho0 + rho0
        np.testing.assert_allclose(doubled.data, 2 * rho0.data)

    def test_add_incompatible_dims_raises(self):
        a = DensityMatrix(np.eye(4, dtype=complex) / 4, dims=(2, 2))
        b = DensityMatrix(np.eye(2, dtype=complex) / 2, dims=(2,))
        with pytest.raises(QiskitError):
            a + b

    def test_multiply_scalar(self, rho0):
        scaled = rho0 * 3
        np.testing.assert_allclose(scaled.data, 3 * rho0.data)
        scaled2 = 3 * rho0
        np.testing.assert_allclose(scaled2.data, 3 * rho0.data)

    def test_multiply_complex(self, rho0):
        scaled = rho0 * 1j
        np.testing.assert_allclose(scaled.data, 1j * rho0.data)

    def test_multiply_non_number_raises(self, rho0):
        with pytest.raises(QiskitError):
            rho0._multiply("bad")

    def test_subtract(self, rho0):
        diff = rho0 - rho0
        np.testing.assert_allclose(diff.data, np.zeros_like(rho0.data))


# ---------------------------------------------------------------------------
# Evolution
# ---------------------------------------------------------------------------


class TestEvolve:
    def test_evolve_operator_x(self, rho0):
        result = rho0.evolve(Operator(XGate()))
        np.testing.assert_allclose(result.data, DensityMatrix(KET1).data)

    def test_evolve_operator_conjugation(self, rho0):
        op = Operator(HGate())
        result = rho0.evolve(op)
        np.testing.assert_allclose(result.data, op.data @ rho0.data @ op.data.conj().T)

    def test_evolve_raw_operator(self, rho0):
        result = rho0.evolve(XGate())
        np.testing.assert_allclose(result.data, DensityMatrix(KET1).data)

    def test_evolve_with_qargs(self, bell):
        # Flip qubit 0 of a Bell state phi+ -> psi+ (off-diagonal block).
        result = bell.evolve(Operator(XGate()), qargs=[0])
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = expected[1, 2] = expected[2, 1] = expected[2, 2] = 0.5
        np.testing.assert_allclose(result.data, expected, atol=1e-12)

    def test_evolve_circuit(self, rho0):
        qc = QuantumCircuit(1)
        qc.x(0)
        result = rho0.evolve(qc)
        np.testing.assert_allclose(result.data, DensityMatrix(KET1).data)

    def test_evolve_instruction(self, rho0):
        result = rho0.evolve(XGate())
        np.testing.assert_allclose(result.data, DensityMatrix(KET1).data)

    def test_evolve_with_quantum_channel(self, rho1):
        # Amplitude-damping channel with p=0.3 acting on |1>.
        from qiskit.quantum_info import Kraus

        p = 0.3
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - p)]])
        k1 = np.array([[0.0, np.sqrt(p)], [0.0, 0.0]])
        result = rho1.evolve(Kraus([k0, k1]))
        expected = np.diag([p, 1 - p]).astype(complex)
        np.testing.assert_allclose(result.data, expected, atol=1e-12)
        assert result.trace().real == pytest.approx(1.0)

    def test_evolve_quantum_channel_matches_kraus_sum(self):
        from qiskit.quantum_info import Kraus

        rho = DensityMatrix.from_label("+")
        p = 0.4
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - p)]])
        k1 = np.array([[0.0, np.sqrt(p)], [0.0, 0.0]])
        channel = Kraus([k0, k1])
        result = rho.evolve(channel)
        direct = sum(k @ rho.data @ k.conj().T for k in channel.data)
        np.testing.assert_allclose(result.data, direct, atol=1e-12)

    def test_evolve_does_not_mutate_input(self, rho0):
        before = rho0.data.copy()
        rho0.evolve(Operator(XGate()))
        np.testing.assert_allclose(rho0.data, before)

    def test_reverse_qargs(self):
        rho = DensityMatrix.from_label("+0")
        reversed_rho = rho.reverse_qargs()
        expected = DensityMatrix.from_label("0+")
        assert reversed_rho == expected

    def test_reverse_qargs_involution(self, bell):
        assert bell.reverse_qargs().reverse_qargs() == bell


# ---------------------------------------------------------------------------
# Expectation values
# ---------------------------------------------------------------------------


class TestExpectationValue:
    def test_pauli_z_on_zero(self, rho0):
        assert rho0.expectation_value(Pauli("Z")) == pytest.approx(1.0)

    def test_pauli_x_on_plus(self):
        rho = DensityMatrix.from_label("+")
        assert rho.expectation_value(Pauli("X")) == pytest.approx(1.0)

    def test_pauli_y_on_r(self):
        rho = DensityMatrix.from_label("r")
        assert rho.expectation_value(Pauli("Y")) == pytest.approx(1.0)

    def test_identity_pauli_is_trace(self):
        rho = DensityMatrix(np.diag([0.3, 0.7]))
        assert rho.expectation_value(Pauli("I")) == pytest.approx(1.0)

    def test_pauli_with_phase(self):
        rho = DensityMatrix.from_label("1")
        assert rho.expectation_value(Pauli("Z")).real == pytest.approx(-1.0)

    def test_expectation_value_with_qargs(self):
        rho = DensityMatrix.from_label("01")
        assert rho.expectation_value(Pauli("Z"), qargs=[0]).real == pytest.approx(-1.0)
        assert rho.expectation_value(Pauli("Z"), qargs=[1]).real == pytest.approx(1.0)

    def test_sparse_pauli_op(self):
        rho = DensityMatrix.from_label("0")
        op = SparsePauliOp(["Z", "X"], coeffs=[2.0, 3.0])
        assert rho.expectation_value(op) == pytest.approx(2.0)

    def test_operator_expectation_value(self, rho0):
        assert rho0.expectation_value(Operator(Pauli("Z"))).real == pytest.approx(1.0)

    def test_raw_matrix_expectation_value(self, rho0):
        assert rho0.expectation_value(np.array([[1, 0], [0, -1]], dtype=complex)).real == pytest.approx(
            1.0
        )

    def test_bell_correlations(self, bell):
        assert bell.expectation_value(Pauli("ZZ")).real == pytest.approx(1.0)
        assert bell.expectation_value(Pauli("XX")).real == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Probabilities / reset / to_dict
# ---------------------------------------------------------------------------


class TestProbabilitiesResetDict:
    def test_probabilities_full(self):
        rho = DensityMatrix.from_label("+0")
        np.testing.assert_allclose(rho.probabilities(), [0.5, 0.0, 0.5, 0.0], atol=1e-12)

    def test_probabilities_single_qubit(self):
        rho = DensityMatrix.from_label("+0")
        np.testing.assert_allclose(rho.probabilities([0]), [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(rho.probabilities([1]), [0.5, 0.5], atol=1e-12)

    def test_probabilities_permuted_qargs(self):
        rho = DensityMatrix.from_label("+0")
        np.testing.assert_allclose(rho.probabilities([1, 0]), [0.5, 0.5, 0.0, 0.0], atol=1e-12)

    def test_probabilities_decimals(self):
        rho = DensityMatrix.from_label("+")
        probs = rho.probabilities(decimals=1)
        np.testing.assert_allclose(probs, [0.5, 0.5])

    def test_probabilities_sum_to_one(self, bell):
        assert bell.probabilities().sum() == pytest.approx(1.0)

    def test_probabilities_clipped(self):
        rho = DensityMatrix(np.diag([1.0 + 1e-12, -1e-12]))
        probs = rho.probabilities()
        assert np.all(probs >= 0)
        assert np.all(probs <= 1)

    def test_reset_all(self, bell):
        reset = bell.reset()
        expected = DensityMatrix.from_label("00")
        assert reset == expected

    def test_reset_subsystem(self):
        rho = DensityMatrix.from_label("11")
        reset = rho.reset([0])
        assert reset == DensityMatrix.from_label("10")

    def test_reset_does_not_mutate(self, bell):
        before = bell.data.copy()
        bell.reset()
        np.testing.assert_allclose(bell.data, before)

    def test_to_dict_bell(self, bell):
        d = bell.to_dict()
        assert d["00|00"] == pytest.approx(0.5)
        assert d["11|00"] == pytest.approx(0.5)
        assert d["00|11"] == pytest.approx(0.5)
        assert d["11|11"] == pytest.approx(0.5)

    def test_to_dict_decimals(self):
        rho = DensityMatrix.from_label("+")
        d = rho.to_dict(decimals=1)
        assert set(d) == {"0|0", "1|0", "0|1", "1|1"}
        assert all(val == pytest.approx(0.5) for val in d.values())

    def test_to_dict_qutrit(self):
        mat = np.zeros((9, 9), dtype=complex)
        for i in (0, 3, 6, 8):
            mat[i, i] = 0.25
        rho = DensityMatrix(mat, dims=(3, 3))
        d = rho.to_dict()
        assert set(d) == {"00|00", "10|10", "20|20", "22|22"}
        assert all(val == pytest.approx(0.25) for val in d.values())

    def test_to_dict_large_dims_delimiters(self):
        mat = np.zeros((20, 20), dtype=complex)
        mat[0, 0] = 0.5
        mat[19, 19] = 0.5
        rho = DensityMatrix(mat, dims=(2, 10))
        d = rho.to_dict()
        assert set(d) == {"00|00", "91|91"}


# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------


class TestConstructors:
    @pytest.mark.parametrize(
        "label,expected",
        [
            ("0", np.diag([1, 0])),
            ("1", np.diag([0, 1])),
            ("+", np.array([[1, 1], [1, 1]]) / 2),
            ("-", np.array([[1, -1], [-1, 1]]) / 2),
            ("r", np.array([[1, -1j], [1j, 1]]) / 2),
            ("l", np.array([[1, 1j], [-1j, 1]]) / 2),
        ],
    )
    def test_from_label_single_qubit(self, label, expected):
        rho = DensityMatrix.from_label(label)
        np.testing.assert_allclose(rho.data, expected, atol=1e-12)

    def test_from_label_multi_qubit(self):
        rho = DensityMatrix.from_label("+0")
        assert rho.dims() == (2, 2)
        np.testing.assert_allclose(rho.probabilities(), [0.5, 0, 0.5, 0], atol=1e-12)

    def test_from_label_invalid_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix.from_label("q")

    def test_from_int_default_dims(self):
        rho = DensityMatrix.from_int(2, (2, 2))
        assert rho.dims() == (2, 2)
        np.testing.assert_allclose(rho.data[2, 2], 1.0)
        assert np.count_nonzero(rho.data) == 1

    def test_from_int_qutrit(self):
        rho = DensityMatrix.from_int(1, 3)
        assert rho.dims() == (3,)
        np.testing.assert_allclose(rho.data[1, 1], 1.0)

    def test_from_instruction_qiskit_circuit(self):
        rho = DensityMatrix.from_instruction(bell_circuit())
        assert rho.dims() == (2, 2)
        assert rho.is_valid()

    def test_from_instruction_instruction(self):
        rho = DensityMatrix.from_instruction(HGate())
        np.testing.assert_allclose(rho.data, DensityMatrix(KETP).data)

    def test_from_instruction_reset(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        qc.reset(0)
        rho = DensityMatrix.from_instruction(qc)
        np.testing.assert_allclose(rho.data, DensityMatrix(KET0).data)

    def test_from_instruction_barrier(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        qc.barrier(0)
        rho = DensityMatrix.from_instruction(qc)
        np.testing.assert_allclose(rho.data, DensityMatrix(KET1).data)


# ---------------------------------------------------------------------------
# to_statevector / partial_transpose
# ---------------------------------------------------------------------------


class TestPureStateAndTranspose:
    def test_to_statevector_pure(self, rho0):
        psi = rho0.to_statevector()
        assert isinstance(psi, Statevector)
        np.testing.assert_allclose(np.abs(psi.data), np.abs(KET0), atol=1e-12)

    def test_to_statevector_bell_phase_insensitive(self, bell):
        psi = bell.to_statevector()
        probs = np.abs(psi.data) ** 2
        np.testing.assert_allclose(probs, [0.5, 0, 0, 0.5], atol=1e-12)

    def test_to_statevector_mixed_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix(np.diag([0.5, 0.5])).to_statevector()

    def test_to_statevector_non_hermitian_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrix(np.array([[0.5, 1.0], [0.0, 0.5]])).to_statevector()

    def test_partial_transpose_bell(self, bell):
        pt = bell.partial_transpose([0])
        expected = np.zeros((4, 4), dtype=complex)
        expected[0, 0] = expected[3, 3] = 0.5
        expected[1, 2] = expected[2, 1] = 0.5
        np.testing.assert_allclose(pt.data, expected, atol=1e-12)
        assert pt.dims() == (2, 2)

    def test_partial_transpose_swaps_eigenvalues(self, bell):
        # Partial transpose of a Bell state has a negative eigenvalue (-0.5),
        # which is the entanglement witness used by the PPT criterion.
        pt = bell.partial_transpose([0])
        evals = np.linalg.eigvalsh(pt.data)
        assert evals.min() == pytest.approx(-0.5, abs=1e-12)

    def test_partial_transpose_no_qargs(self, bell):
        pt = bell.partial_transpose([])
        np.testing.assert_allclose(pt.data, bell.data)

    def test_partial_transpose_product_state(self):
        rho = DensityMatrix.from_label("0+")
        pt = rho.partial_transpose([1])
        assert pt == rho


# ---------------------------------------------------------------------------
# Drawing (lightweight, no display)
# ---------------------------------------------------------------------------


class TestDraw:
    def test_draw_text(self, rho0):
        out = rho0.draw("text")
        # ``text`` returns a TextMatrix (an ndarray subclass), not a str.
        assert out is not None
        assert "1." in str(out)

    def test_draw_latex_source(self, rho0):
        pytest.importorskip("sympy")
        out = rho0.draw("latex_source")
        assert isinstance(out, str)
        assert "begin" in out or "matrix" in out

    def test_draw_repr(self, rho0):
        out = rho0.draw("repr")
        assert isinstance(out, str)

    def test_draw_invalid_raises(self, rho0):
        with pytest.raises(ValueError):
            rho0.draw("not-a-real-drawer")


# ---------------------------------------------------------------------------
# Additional edge cases (refinement pass)
# ---------------------------------------------------------------------------


class TestEqualityTolerance:
    def test_close_matrices_are_equal(self):
        a = DensityMatrix(np.diag([1.0, 0.0]))
        b = DensityMatrix(np.diag([1.0 + 1e-9, 0.0]))
        assert a == b

    def test_far_matrices_are_not_equal(self):
        a = DensityMatrix(np.diag([1.0, 0.0]))
        b = DensityMatrix(np.diag([1.0 + 1e-3, 0.0]))
        assert a != b

    def test_different_dims_not_equal(self):
        a = DensityMatrix(np.eye(4, dtype=complex) / 4, dims=(2, 2))
        b = DensityMatrix(np.eye(4, dtype=complex) / 4, dims=(4,))
        assert a != b


class TestMultiplyErrors:
    def test_multiply_string_raises_via_operator(self, rho0):
        with pytest.raises(QiskitError):
            rho0 * "bad"

    def test_multiply_list_raises_via_operator(self, rho0):
        with pytest.raises(QiskitError):
            rho0 * [1, 2]


class TestInstructionEdgeCases:
    def test_instruction_without_definition_raises(self):
        inst = Instruction("my_gate", 1, 0, [])
        with pytest.raises(QiskitError):
            DensityMatrix.from_instruction(inst)

    def test_instruction_with_classical_bits_raises(self):
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        minst = qc.to_instruction()
        with pytest.raises(QiskitError):
            DensityMatrix.from_instruction(minst)

    def test_gate_with_definition_is_decomposed(self):
        sub = QuantumCircuit(1)
        sub.x(0)
        gate = sub.to_gate()
        rho = DensityMatrix.from_instruction(gate)
        np.testing.assert_allclose(rho.data, DensityMatrix(KET1).data)

    def test_evolve_gate_with_definition(self, rho0):
        sub = QuantumCircuit(1)
        sub.x(0)
        gate = sub.to_gate()
        np.testing.assert_allclose(rho0.evolve(gate).data, DensityMatrix(KET1).data)

    def test_evolve_multiqubit_gate_on_subset(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        ghz = DensityMatrix.from_instruction(qc)
        evolved = ghz.evolve(CXGate(), qargs=[0, 1])
        assert evolved.dims() == (2, 2, 2)
        assert evolved.is_valid()
        assert evolved.trace().real == pytest.approx(1.0)


class TestChannelProtocolEdgeCases:
    def test_evolve_object_with_to_quantumchannel(self, rho1):
        p = 0.3
        k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - p)]])
        k1 = np.array([[0.0, np.sqrt(p)], [0.0, 0.0]])
        channel = Kraus([k0, k1])

        class _Wrapper:
            """Mimics Qiskit Aer's QuantumError, which exposes to_quantumchannel."""

            def to_quantumchannel(self):
                return channel

        result = rho1.evolve(_Wrapper())
        np.testing.assert_allclose(result.data, np.diag([p, 1 - p]), atol=1e-12)


class TestToleranceSensitivePureState:
    def test_near_pure_with_default_tolerance_is_pure(self):
        rho = DensityMatrix(np.diag([1.0, 1e-9]))
        psi = rho.to_statevector()
        np.testing.assert_allclose(np.abs(psi.data), [1.0, 0.0], atol=1e-12)

    def test_near_pure_with_tight_tolerance_raises(self):
        rho = DensityMatrix(np.diag([1.0, 1e-9]))
        with pytest.raises(QiskitError):
            rho.to_statevector(atol=1e-12, rtol=0)


class TestNonQubitSubsystems:
    def test_reverse_qargs_non_qubit_dims(self):
        rho = DensityMatrix.from_int(1, (3,)).tensor(DensityMatrix.from_int(0, (2,)))
        reversed_rho = rho.reverse_qargs()
        assert reversed_rho.dims() == rho.dims()[::-1]
        assert reversed_rho.reverse_qargs() == rho

    def test_probabilities_qutrit(self):
        rho = DensityMatrix.from_int(1, 3)
        np.testing.assert_allclose(rho.probabilities(), [0.0, 1.0, 0.0])

    def test_probabilities_qutrit_subsystem(self):
        mat = np.zeros((6, 6), dtype=complex)
        mat[0, 0] = 0.5
        mat[5, 5] = 0.5
        rho = DensityMatrix(mat, dims=(2, 3))
        probs = rho.probabilities([1])
        np.testing.assert_allclose(probs, [0.5, 0.0, 0.5])

    def test_to_operator_round_trip_non_qubit(self):
        rho = DensityMatrix(np.eye(6, dtype=complex) / 6, dims=(2, 3))
        op = rho.to_operator()
        assert op.input_dims() == (2, 3)
        assert op.output_dims() == (2, 3)

    def test_from_label_three_qubits(self):
        rho = DensityMatrix.from_label("+-r")
        assert rho.dims() == (2, 2, 2)
        probs = rho.probabilities()
        assert probs.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(rho.probabilities([0]), [0.5, 0.5], atol=1e-12)


class TestResetSubsystems:
    def test_reset_one_of_three_qubits(self):
        rho = DensityMatrix.from_label("111")
        reset = rho.reset([1])
        assert reset == DensityMatrix.from_label("101")

    def test_reset_two_qubits(self):
        rho = DensityMatrix.from_label("111")
        reset = rho.reset([0, 2])
        assert reset == DensityMatrix.from_label("010")

    def test_reset_preserves_dims(self):
        rho = DensityMatrix(np.eye(6, dtype=complex) / 6, dims=(2, 3))
        assert rho.reset([0]).dims() == (2, 3)


class TestExpectationValueExtra:
    def test_pauli_x_with_qargs(self):
        rho = DensityMatrix.from_label("+0")
        assert rho.expectation_value(Pauli("X"), qargs=[1]).real == pytest.approx(1.0)
        assert rho.expectation_value(Pauli("X"), qargs=[0]).real == pytest.approx(0.0)

    def test_sparse_pauli_op_matches_manual_sum(self):
        rho = DensityMatrix.from_label("+")
        op = SparsePauliOp(["I", "X", "Z"], coeffs=[0.5, -2.0, 3.0])
        expected = (
            0.5 * rho.expectation_value(Pauli("I"))
            - 2.0 * rho.expectation_value(Pauli("X"))
            + 3.0 * rho.expectation_value(Pauli("Z"))
        )
        assert rho.expectation_value(op) == pytest.approx(expected)

    def test_y_pauli_uses_y_phase(self):
        rho = DensityMatrix.from_label("l")
        assert rho.expectation_value(Pauli("Y")).real == pytest.approx(-1.0)

    def test_operator_with_qargs(self):
        rho = DensityMatrix.from_label("10")
        # Pauli-X on subsystem 1 swaps |1> to |0>, so the overlap is 0.
        assert rho.expectation_value(Operator(XGate()), qargs=[1]).real == pytest.approx(0.0)
        assert rho.expectation_value(Operator(XGate()), qargs=[0]).real == pytest.approx(0.0)


class TestInitializationExtra:
    def test_to_matrix_only_object(self):
        class ToMatrix:
            def to_matrix(self):
                return np.diag([1.0, 0.0])

        rho = DensityMatrix(ToMatrix())
        np.testing.assert_allclose(rho.data, np.diag([1.0, 0.0]))
        assert rho.dims() == (2,)

    def test_to_operator_dims_override(self):
        op = Operator(np.eye(4, dtype=complex))
        rho = DensityMatrix(op, dims=(4,))
        assert rho.dims() == (4,)
        assert DensityMatrix(op).dims() == (2, 2)

    def test_int_dims_non_power_of_two(self):
        rho = DensityMatrix(np.eye(3, dtype=complex) / 3, dims=3)
        assert rho.dims() == (3,)
        assert rho.trace().real == pytest.approx(1.0)

    def test_to_operator_has_higher_precedence_than_to_matrix(self):
        class Both:
            def to_operator(self):
                return Operator(XGate())

            def to_matrix(self):  # pragma: no cover - must not be used
                raise AssertionError("to_matrix should not be called")

        rho = DensityMatrix(Both())
        np.testing.assert_allclose(rho.data, Operator(XGate()).data)


class TestMultiplyExtra:
    def test_numpy_scalar_multiply(self, rho0):
        result = rho0 * np.float64(2.0)
        np.testing.assert_allclose(result.data, 2.0 * rho0.data)

    def test_numpy_complex_multiply(self, rho0):
        result = rho0 * np.complex128(1j)
        np.testing.assert_allclose(result.data, 1j * rho0.data)


class TestPartialTransposeExtra:
    def test_partial_transpose_is_involution(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        ghz = DensityMatrix.from_instruction(qc)
        twice = ghz.partial_transpose([0, 2]).partial_transpose([0, 2])
        assert twice == ghz

    def test_partial_transpose_preserves_dims_three_qubits(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        ghz = DensityMatrix.from_instruction(qc)
        assert ghz.partial_transpose([1]).dims() == (2, 2, 2)


class TestDisplayProtocol:
    def test_ipython_display_prints_string(self, monkeypatch, capsys, rho0):
        monkeypatch.setattr(DensityMatrix, "draw", lambda self, output=None, **kw: "hello")
        rho0._ipython_display_()
        assert "hello" in capsys.readouterr().out
