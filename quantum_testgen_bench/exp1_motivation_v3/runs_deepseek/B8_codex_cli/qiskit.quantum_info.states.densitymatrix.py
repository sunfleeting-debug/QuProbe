"""Auto-generated pytest suite for qiskit.quantum_info.states.densitymatrix.DensityMatrix."""

import copy

import numpy as np
import pytest

from qiskit.circuit import Barrier, Instruction, QuantumCircuit, Reset
from qiskit.circuit.library import CXGate, HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli, ScalarOp, SparsePauliOp, Statevector, SuperOp
# Import the class under test from the REAL installed package (never the local snapshot).
from qiskit.quantum_info.states.densitymatrix import DensityMatrix as DensityMatrixFromModule
from qiskit.quantum_info.states.statevector import Statevector as StatevectorClass
import qiskit.quantum_info as qi


# A small, fast set of shared fixtures / helpers ------------------------------------------

ZERO = np.array([[1, 0], [0, 0]], dtype=complex)
ONE = np.array([[0, 0], [0, 1]], dtype=complex)
PLUS = np.array([[1, 1], [1, 1]], dtype=complex) / 2
MINUS = np.array([[1, -1], [-1, 1]], dtype=complex) / 2
BELL = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]], dtype=complex) / 2


def assert_allclose(a, b, **kw):
    assert np.allclose(a, b, **kw), f"arrays differ:\n{a}\n{b}"


# ------------------------------------------------------------------ module identity ------

class TestModuleIdentity:
    def test_imported_from_real_package(self):
        assert DensityMatrixFromModule is qi.DensityMatrix

    def test_module_path_is_qiskit(self):
        assert DensityMatrixFromModule.__module__ == "qiskit.quantum_info.states.densitymatrix"
        assert "target_source_readonly" not in DensityMatrixFromModule.__module__


# ------------------------------------------------------------------------ construction ---

class TestInitialization:
    def test_from_list(self):
        dm = DensityMatrixFromModule([[1, 0], [0, 0]])
        assert dm.data.dtype == complex
        assert_allclose(dm.data, ZERO)

    def test_from_numpy_array(self):
        dm = DensityMatrixFromModule(ZERO)
        assert_allclose(dm.data, ZERO)
        assert dm.dims() == (2,)

    def test_dtype_coerced_to_complex(self):
        dm = DensityMatrixFromModule([[1, 0], [0, 1]])
        assert np.issubdtype(dm.data.dtype, np.complexfloating)

    def test_from_1d_vector_becomes_projector(self):
        vec = np.array([1, 1], dtype=complex) / np.sqrt(2)
        dm = DensityMatrixFromModule(vec)
        assert dm.data.shape == (2, 2)
        assert_allclose(dm.data, PLUS)

    def test_from_non_normalized_vector(self):
        dm = DensityMatrixFromModule(np.array([2, 0], dtype=complex))
        assert_allclose(dm.data, np.array([[4, 0], [0, 0]], dtype=complex))
        assert_allclose(dm.purity(), 16.0)

    def test_from_column_vector_keeps_flat_data(self):
        # The module reshapes a (n, 1) input to a 1-D array (no outer product).
        dm = DensityMatrixFromModule(np.array([[1], [0]], dtype=complex))
        assert dm.data.shape == (2,)
        assert_allclose(dm.data, np.array([1, 0], dtype=complex))

    def test_from_statevector(self):
        dm = DensityMatrixFromModule(Statevector.from_label("+"))
        assert dm.dims() == (2,)
        assert_allclose(dm.data, PLUS)

    def test_from_statevector_multi_qubit(self):
        dm = DensityMatrixFromModule(Statevector.from_label("01"))
        assert dm.dims() == (2, 2)
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(dm.data, expected)

    def test_from_operator_uses_to_operator(self):
        dm = DensityMatrixFromModule(Operator(XGate()))
        assert_allclose(dm.data, np.array([[0, 1], [1, 0]], dtype=complex))

    def test_from_object_with_to_matrix(self):
        # Pauli has a to_matrix method; construction goes through it.
        dm = DensityMatrixFromModule(Pauli("Y"))
        assert_allclose(dm.data, Pauli("Y").to_matrix())

    def test_from_instruction_like_circuit(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        dm = DensityMatrixFromModule(qc)
        assert_allclose(dm.data, ONE)

    def test_explicit_dims_int(self):
        dm = DensityMatrixFromModule(np.eye(3) / 3, dims=3)
        assert dm.dims() == (3,)

    def test_explicit_dims_list(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4, dims=[2, 2])
        assert dm.dims() == (2, 2)

    def test_explicit_dims_tuple(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4, dims=(2, 2))
        assert dm.dims() == (2, 2)

    def test_default_dims_power_of_two(self):
        assert DensityMatrixFromModule(np.eye(4) / 4).dims() == (2, 2)

    def test_default_dims_non_power_of_two(self):
        assert DensityMatrixFromModule(np.eye(3) / 3).dims() == (3,)

    def test_invalid_scalar_raises(self):
        with pytest.raises(QiskitError, match="Invalid input data format"):
            DensityMatrixFromModule(5)

    def test_invalid_none_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule(None)

    def test_non_square_matrix_raises(self):
        with pytest.raises(QiskitError, match="not a square matrix"):
            DensityMatrixFromModule(np.zeros((2, 3)))

    def test_three_dimensional_input_raises(self):
        with pytest.raises(QiskitError, match="not a square matrix"):
            DensityMatrixFromModule(np.zeros((2, 2, 2)))

    def test_dims_mismatch_with_matrix_shape_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule(np.eye(4) / 4, dims=2)


# ------------------------------------------------------------------ dunder / properties --

class TestDundersAndProperties:
    def test_array_roundtrip(self):
        dm = DensityMatrixFromModule(PLUS)
        assert_allclose(np.asarray(dm), PLUS)
        assert np.asarray(dm).dtype == complex

    def test_array_with_dtype(self):
        dm = DensityMatrixFromModule(PLUS)
        arr = np.array(dm, dtype=complex)
        assert arr.dtype == complex
        assert_allclose(arr, PLUS)

    def test_eq_same(self):
        assert DensityMatrixFromModule(PLUS) == DensityMatrixFromModule(PLUS)

    def test_eq_close_values(self):
        dm1 = DensityMatrixFromModule(PLUS)
        dm2 = DensityMatrixFromModule(PLUS + 1e-12)
        assert dm1 == dm2

    def test_eq_different(self):
        assert not (DensityMatrixFromModule(ZERO) == DensityMatrixFromModule(ONE))
        assert DensityMatrixFromModule(ZERO) != DensityMatrixFromModule(ONE)

    def test_eq_with_raw_array_is_false(self):
        assert not (DensityMatrixFromModule(ZERO) == ZERO)
        assert not (DensityMatrixFromModule(ZERO) == [[1, 0], [0, 0]])

    def test_eq_with_statevector_is_false(self):
        assert not (DensityMatrixFromModule(ZERO) == Statevector.from_label("0"))

    def test_repr_contains_class_and_dims(self):
        text = repr(DensityMatrixFromModule(ZERO))
        assert text.startswith("DensityMatrix(")
        assert "dims=(2,)" in text

    def test_settings(self):
        dm = DensityMatrixFromModule(PLUS)
        settings = dm.settings
        assert set(settings) == {"data", "dims"}
        assert_allclose(settings["data"], PLUS)
        assert settings["dims"] == (2,)

    def test_data_property_returns_matrix(self):
        dm = DensityMatrixFromModule(ZERO)
        assert dm.data is dm.data
        assert_allclose(dm.data, ZERO)

    def test_deepcopy_independence(self):
        dm = DensityMatrixFromModule(ZERO)
        clone = copy.deepcopy(dm)
        assert clone == dm
        assert clone.data is not dm.data

    def test_num_qubits_and_dims(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4)
        assert dm.num_qubits == 2
        assert dm.dims() == (2, 2)

    def test_dims_with_qargs(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4, dims=(2, 2))
        assert dm.dims(qargs=[0]) == (2,)


# --------------------------------------------------------------------------------- draw --

def _has_matplotlib():
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def _has_seaborn():
    try:
        import seaborn  # noqa: F401
        return True
    except Exception:
        return False


class TestDraw:
    def test_repr_output(self):
        out = DensityMatrixFromModule(ZERO).draw("repr")
        assert isinstance(out, str)

    def test_text_output(self):
        out = DensityMatrixFromModule(ZERO).draw("text")
        assert "TextMatrix" in type(out).__name__

    def test_default_output_is_string(self):
        out = DensityMatrixFromModule(ZERO).draw()
        assert isinstance(out, str)

    def test_invalid_output_raises_value_error(self):
        with pytest.raises(ValueError):
            DensityMatrixFromModule(ZERO).draw("not-an-output")

    @pytest.mark.skipif(
        not (_has_matplotlib() and _has_seaborn()),
        reason="matplotlib/seaborn not installed",
    )
    def test_qsphere_output(self):
        out = DensityMatrixFromModule(ZERO).draw("qsphere")
        assert out is not None


# ------------------------------------------------------------------- simple observables --

class TestObservables:
    def test_is_valid_true_for_pure(self):
        assert DensityMatrixFromModule(ZERO).is_valid()

    def test_is_valid_true_for_mixed(self):
        assert DensityMatrixFromModule(np.eye(2) / 2).is_valid()

    def test_is_valid_false_bad_trace(self):
        assert not DensityMatrixFromModule([[2, 0], [0, 0]]).is_valid()

    def test_is_valid_false_not_psd(self):
        assert not DensityMatrixFromModule([[1.5, 0], [0, -0.5]]).is_valid()

    def test_is_valid_false_non_hermitian(self):
        assert not DensityMatrixFromModule([[1, 1], [0, 0]]).is_valid()

    def test_is_valid_respects_explicit_tolerances(self):
        dm = DensityMatrixFromModule([[1.0 + 1e-5, 0], [0, 0]])
        assert dm.is_valid(atol=1e-2, rtol=0)
        assert not dm.is_valid(atol=1e-9, rtol=0)

    def test_trace_of_basis_state(self):
        assert DensityMatrixFromModule(ZERO).trace() == pytest.approx(1.0)

    def test_trace_of_mixed_state(self):
        assert np.trace(np.eye(4) / 4).real == pytest.approx(1.0)

    def test_purity_pure_state_is_one(self):
        assert DensityMatrixFromModule.from_label("0").purity().real == pytest.approx(1.0)

    def test_purity_maximally_mixed(self):
        dm = DensityMatrixFromModule(np.eye(2) / 2)
        assert dm.purity().real == pytest.approx(0.5)

    def test_conjugate(self):
        dm = DensityMatrixFromModule(np.array([[1, 1j], [-1j, 0]], dtype=complex))
        assert_allclose(dm.conjugate().data, np.conj(dm.data))
        assert dm.conjugate().dims() == dm.dims()

    def test_to_operator(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4, dims=(2, 2))
        op = dm.to_operator()
        assert isinstance(op, Operator)
        assert_allclose(op.data, dm.data)
        assert op.input_dims() == (2, 2)
        assert op.output_dims() == (2, 2)


# --------------------------------------------------------------------- linear algebra ----

class TestTensorAndExpand:
    def test_tensor_basis_states(self):
        a = DensityMatrixFromModule.from_label("0")
        b = DensityMatrixFromModule.from_label("1")
        out = a.tensor(b)
        assert out.dims() == (2, 2)
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(out.data, expected)

    def test_expand_is_reversed_tensor(self):
        a = DensityMatrixFromModule.from_label("0")
        b = DensityMatrixFromModule.from_label("1")
        out = a.expand(b)
        expected = np.zeros((4, 4), dtype=complex)
        expected[2, 2] = 1
        assert_allclose(out.data, expected)

    def test_tensor_matches_kron(self):
        a = DensityMatrixFromModule(PLUS)
        b = DensityMatrixFromModule(ONE)
        assert_allclose(a.tensor(b).data, np.kron(PLUS, ONE))

    def test_tensor_accepts_non_densitymatrix(self):
        a = DensityMatrixFromModule.from_label("0")
        out = a.tensor(ONE)
        assert out.dims() == (2, 2)

    def test_tensor_invalid_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("0").tensor("not-a-state")

    def test_expand_invalid_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("0").expand(3.5)


class TestAddMultiply:
    def test_add_two_states(self):
        out = DensityMatrixFromModule(ZERO) + DensityMatrixFromModule(ONE)
        assert_allclose(out.data, ZERO + ONE)

    def test_add_with_array(self):
        out = DensityMatrixFromModule(ZERO) + ONE
        assert_allclose(out.data, ZERO + ONE)

    def test_add_mismatched_dims_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("0") + DensityMatrixFromModule.from_label("00")

    def test_scalar_multiply(self):
        out = DensityMatrixFromModule(PLUS) * 2
        assert_allclose(out.data, 2 * PLUS)

    def test_reflected_multiply(self):
        out = 2 * DensityMatrixFromModule(PLUS)
        assert_allclose(out.data, 2 * PLUS)

    def test_complex_scalar_multiply(self):
        out = DensityMatrixFromModule(PLUS) * (1j)
        assert_allclose(out.data, 1j * PLUS)

    def test_multiply_non_number_raises(self):
        with pytest.raises(QiskitError, match="not a number"):
            DensityMatrixFromModule(PLUS) * "x"

    def test_multiply_returns_densitymatrix(self):
        assert isinstance(DensityMatrixFromModule(PLUS) * 3, DensityMatrixFromModule)


# ------------------------------------------------------------------------------ evolve --

class _QargsOperator(Operator):
    """Operator subclass exposing a readable ``qargs`` attribute."""

    def __init__(self, data, qargs=None):
        super().__init__(data)
        self._qargs = qargs

    @property
    def qargs(self):
        return self._qargs


class _FakeQuantumError:
    """Stand-in exposing to_quantumchannel to exercise that evolve branch."""

    def __init__(self, channel):
        self._channel = channel

    def to_quantumchannel(self):
        return self._channel


class TestEvolve:
    def test_evolve_operator(self):
        out = DensityMatrixFromModule.from_label("0").evolve(Operator(XGate()))
        assert_allclose(out.data, ONE)

    def test_evolve_circuit(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        out = DensityMatrixFromModule.from_label("0").evolve(qc)
        assert_allclose(out.data, ONE)

    def test_evolve_instruction(self):
        sub = QuantumCircuit(1)
        sub.x(0)
        out = DensityMatrixFromModule.from_label("0").evolve(sub.to_instruction())
        assert_allclose(out.data, ONE)

    def test_evolve_superop(self):
        out = DensityMatrixFromModule.from_label("0").evolve(SuperOp(XGate()))
        assert_allclose(out.data, ONE)

    def test_evolve_raw_matrix(self):
        out = DensityMatrixFromModule.from_label("0").evolve(np.array([[0, 1], [1, 0]]))
        assert_allclose(out.data, ONE)

    def test_evolve_with_qargs(self):
        out = DensityMatrixFromModule.from_label("00").evolve(XGate(), qargs=[1])
        expected = np.zeros((4, 4), dtype=complex)
        expected[2, 2] = 1
        assert_allclose(out.data, expected)

    def test_evolve_with_qargs_first_qubit(self):
        out = DensityMatrixFromModule.from_label("00").evolve(XGate(), qargs=[0])
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(out.data, expected)

    def test_evolve_preserves_dims(self):
        out = DensityMatrixFromModule.from_label("00").evolve(CXGate())
        assert out.dims() == (2, 2)

    def test_evolve_uses_object_qargs_attribute(self):
        op = _QargsOperator(XGate(), qargs=[1])
        out = DensityMatrixFromModule.from_label("00").evolve(op)
        expected = np.zeros((4, 4), dtype=complex)
        expected[2, 2] = 1
        assert_allclose(out.data, expected)

    def test_evolve_quantumchannel_object(self):
        fake = _FakeQuantumError(SuperOp(XGate()))
        out = DensityMatrixFromModule.from_label("0").evolve(fake)
        assert_allclose(out.data, ONE)

    def test_evolve_dimension_mismatch_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("00").evolve(Operator(XGate()))

    def test_evolve_unknown_instruction_raises(self):
        instr = Instruction("mystery", 1, 0, [])
        with pytest.raises(QiskitError, match="Cannot apply Instruction"):
            DensityMatrixFromModule.from_label("0").evolve(instr)

    def test_evolve_barrier_is_noop(self):
        out = DensityMatrixFromModule.from_label("00").evolve(Barrier(2))
        assert_allclose(out.data, DensityMatrixFromModule.from_label("00").data)

    def test_evolve_reset_instruction(self):
        out = DensityMatrixFromModule.from_label("1").evolve(Reset())
        assert_allclose(out.data, ZERO)

    def test_evolve_hadamard(self):
        out = DensityMatrixFromModule.from_label("0").evolve(Operator(HGate()))
        assert_allclose(out.data, PLUS)


# ------------------------------------------------------------------ expectation_value ---

class TestExpectationValue:
    def test_pauli_z_on_zero(self):
        assert DensityMatrixFromModule.from_label("0").expectation_value(Pauli("Z")) == pytest.approx(1.0)

    def test_pauli_z_on_one(self):
        assert DensityMatrixFromModule.from_label("1").expectation_value(Pauli("Z")) == pytest.approx(-1.0)

    def test_pauli_x_on_plus(self):
        assert DensityMatrixFromModule.from_label("+").expectation_value(Pauli("X")) == pytest.approx(1.0)

    def test_pauli_y_on_plus_is_zero(self):
        assert DensityMatrixFromModule.from_label("+").expectation_value(Pauli("Y")) == pytest.approx(0.0)

    def test_pauli_y_on_r(self):
        # |r> is the +1 eigenstate of Y.
        assert DensityMatrixFromModule.from_label("r").expectation_value(Pauli("Y")) == pytest.approx(1.0)

    def test_pauli_identity_is_trace(self):
        dm = DensityMatrixFromModule(PLUS)
        assert complex(dm.expectation_value(Pauli("I"))) == pytest.approx(complex(dm.trace()))

    def test_pauli_identity_multiqubit(self):
        dm = DensityMatrixFromModule(np.eye(4) / 4)
        assert complex(dm.expectation_value(Pauli("II"))) == pytest.approx(1.0)

    def test_pauli_with_qargs(self):
        dm = DensityMatrixFromModule.from_label("01")
        assert dm.expectation_value(Pauli("Z"), qargs=[0]) == pytest.approx(-1.0)
        assert dm.expectation_value(Pauli("Z"), qargs=[1]) == pytest.approx(1.0)

    def test_sparse_pauli_op(self):
        dm = DensityMatrixFromModule.from_label("0")
        spo = SparsePauliOp(["I", "Z"], coeffs=[0.5, 0.5])
        assert complex(dm.expectation_value(spo)) == pytest.approx(1.0)

    def test_sparse_pauli_op_with_negative_coeff(self):
        dm = DensityMatrixFromModule.from_label("1")
        spo = SparsePauliOp(["Z"], coeffs=[2.0])
        assert complex(dm.expectation_value(spo)) == pytest.approx(-2.0)

    def test_operator_argument(self):
        dm = DensityMatrixFromModule.from_label("0")
        assert complex(dm.expectation_value(Operator(Pauli("Z")))) == pytest.approx(1.0)

    def test_raw_matrix_argument(self):
        dm = DensityMatrixFromModule.from_label("0")
        assert complex(dm.expectation_value(np.array([[1, 0], [0, -1]]))) == pytest.approx(1.0)

    def test_raw_matrix_with_qargs(self):
        dm = DensityMatrixFromModule.from_label("00")
        val = dm.expectation_value(np.array([[1, 0], [0, -1]]), qargs=[1])
        assert complex(val) == pytest.approx(1.0)

    def test_operator_dimension_mismatch_raises(self):
        dm = DensityMatrixFromModule.from_label("00")
        with pytest.raises(QiskitError):
            dm.expectation_value(Operator(Pauli("X")))


# ------------------------------------------------------------------------ probabilities --

class TestProbabilities:
    def test_full_probabilities(self):
        probs = DensityMatrixFromModule.from_label("+0").probabilities()
        assert_allclose(probs, [0.5, 0.0, 0.5, 0.0])

    def test_probabilities_sums_to_one(self):
        probs = DensityMatrixFromModule.from_label("+-").probabilities()
        assert probs.sum() == pytest.approx(1.0)

    def test_subsystem_probabilities(self):
        dm = DensityMatrixFromModule.from_label("+0")
        assert_allclose(dm.probabilities([0]), [1.0, 0.0])
        assert_allclose(dm.probabilities([1]), [0.5, 0.5])

    def test_qubit_order_permutation(self):
        dm = DensityMatrixFromModule.from_label("+0")
        assert_allclose(dm.probabilities([1, 0]), [0.5, 0.5, 0.0, 0.0])

    def test_decimals_rounding(self):
        dm = DensityMatrixFromModule(np.diag([0.123456, 1 - 0.123456]))
        probs = dm.probabilities(decimals=3)
        assert_allclose(probs, [0.123, 0.877])

    def test_probabilities_clipped_to_unit_interval(self):
        probs = DensityMatrixFromModule.from_label("+").probabilities()
        assert np.all(probs >= 0) and np.all(probs <= 1)

    def test_qutrit_probabilities(self):
        mat = np.zeros((9, 9), dtype=complex)
        mat[0, 0] = 0.25
        mat[3, 3] = 0.25
        mat[6, 6] = 0.25
        mat[8, 8] = 0.25
        dm = DensityMatrixFromModule(mat, dims=(3, 3))
        assert_allclose(dm.probabilities([0]), [0.75, 0.0, 0.25])

    def test_probabilities_return_type(self):
        probs = DensityMatrixFromModule.from_label("0").probabilities()
        assert isinstance(probs, np.ndarray)


# ------------------------------------------------------------------------------- reset --

class TestReset:
    def test_reset_all(self):
        out = DensityMatrixFromModule.from_label("+1").reset()
        assert_allclose(out.data, np.array([[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex))

    def test_reset_preserves_dims(self):
        assert DensityMatrixFromModule.from_label("+1").reset().dims() == (2, 2)

    def test_reset_subsystem_one(self):
        out = DensityMatrixFromModule.from_label("+1").reset([1])
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(out.data, expected)

    def test_reset_subsystem_zero(self):
        out = DensityMatrixFromModule.from_label("+1").reset([0])
        expected = np.zeros((4, 4), dtype=complex)
        expected[0, 0] = 0.5
        expected[2, 2] = 0.5
        expected[0, 2] = 0.5
        expected[2, 0] = 0.5
        assert_allclose(out.data, expected)

    def test_reset_result_is_valid(self):
        assert DensityMatrixFromModule.from_label("r-").reset().is_valid()


# --------------------------------------------------------------------------- from_label --

@pytest.mark.parametrize(
    "label,expected",
    [
        ("0", ZERO),
        ("1", ONE),
        ("+", PLUS),
        ("-", MINUS),
        ("r", np.array([[1, -1j], [1j, 1]], dtype=complex) / 2),
        ("l", np.array([[1, 1j], [-1j, 1]], dtype=complex) / 2),
    ],
)
def test_from_label_single_qubit(label, expected):
    dm = DensityMatrixFromModule.from_label(label)
    assert dm.dims() == (2,)
    assert_allclose(dm.data, expected)


class TestFromLabel:
    def test_multi_qubit_label(self):
        dm = DensityMatrixFromModule.from_label("01")
        assert dm.dims() == (2, 2)
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(dm.data, expected)

    def test_label_is_valid_state(self):
        assert DensityMatrixFromModule.from_label("+-").is_valid()

    def test_invalid_label_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("bad")

    def test_digit_two_label_raises(self):
        with pytest.raises(QiskitError):
            DensityMatrixFromModule.from_label("2")

    def test_empty_label_raises(self):
        with pytest.raises(QiskitError, match="invalid characters"):
            DensityMatrixFromModule.from_label("")


# ----------------------------------------------------------------------------- from_int --

class TestFromInt:
    def test_basis_state_two_qubits(self):
        dm = DensityMatrixFromModule.from_int(2, (2, 2))
        expected = np.zeros((4, 4), dtype=complex)
        expected[2, 2] = 1
        assert_allclose(dm.data, expected)
        assert dm.dims() == (2, 2)

    def test_from_int_single_dim(self):
        dm = DensityMatrixFromModule.from_int(1, 4)
        expected = np.zeros((4, 4), dtype=complex)
        expected[1, 1] = 1
        assert_allclose(dm.data, expected)

    def test_out_of_range_raises(self):
        with pytest.raises(IndexError):
            DensityMatrixFromModule.from_int(5, (2, 2))

    def test_result_is_valid(self):
        assert DensityMatrixFromModule.from_int(0, (2, 2)).is_valid()


# -------------------------------------------------------------------- from_instruction --

class TestFromInstruction:
    def test_bell_state(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        dm = DensityMatrixFromModule.from_instruction(qc)
        assert_allclose(dm.data, BELL)

    def test_accepts_instruction(self):
        sub = QuantumCircuit(1)
        sub.x(0)
        dm = DensityMatrixFromModule.from_instruction(sub.to_instruction())
        assert_allclose(dm.data, ONE)

    def test_measurement_raises(self):
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        with pytest.raises(QiskitError, match="classical bits"):
            DensityMatrixFromModule.from_instruction(qc)

    def test_output_is_valid_state(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        assert DensityMatrixFromModule.from_instruction(qc).is_valid()


# ----------------------------------------------------------------------------- to_dict ---

class TestToDict:
    def test_bell_like_dict_keys(self):
        d = DensityMatrixFromModule.from_label("-0").to_dict()
        assert set(d) == {"00|00", "10|00", "00|10", "10|10"}

    def test_dict_values_allclose(self):
        d = DensityMatrixFromModule.from_label("-0").to_dict()
        assert d["00|00"] == pytest.approx(0.5)
        assert d["10|10"] == pytest.approx(0.5)
        assert d["10|00"] == pytest.approx(-0.5)

    def test_decimals_rounding(self):
        d = DensityMatrixFromModule.from_label("-0").to_dict(decimals=2)
        assert d["00|00"] == pytest.approx(0.5)
        assert d["10|00"] == pytest.approx(-0.5)

    def test_qudit_dict(self):
        mat = np.zeros((9, 9), dtype=complex)
        for idx in (0, 3, 6, 8):
            mat[idx, idx] = 0.25
        d = DensityMatrixFromModule(mat, dims=(3, 3)).to_dict()
        assert set(d) == {"00|00", "10|10", "20|20", "22|22"}
        for value in d.values():
            assert value == pytest.approx(0.25)

    def test_large_dimension_uses_delimiter(self):
        mat = np.zeros((20, 20), dtype=complex)
        mat[0, 0] = 0.5
        mat[-1, -1] = 0.5
        d = DensityMatrixFromModule(mat, dims=(2, 10)).to_dict()
        assert set(d) == {"00|00", "91|91"}

    def test_identity_state_dict(self):
        d = DensityMatrixFromModule.from_int(0, 2).to_dict()
        assert d == {"0|0": pytest.approx(1.0)}


# ----------------------------------------------------------------------- to_statevector --

class TestToStatevector:
    def test_pure_state_roundtrip(self):
        sv = DensityMatrixFromModule.from_label("0").to_statevector()
        assert isinstance(sv, StatevectorClass)
        assert_allclose(sv.data, [1, 0])

    def test_plus_state(self):
        sv = DensityMatrixFromModule.from_label("+").to_statevector()
        assert np.abs(sv.data[0]) == pytest.approx(1 / np.sqrt(2))

    def test_mixed_state_raises(self):
        with pytest.raises(QiskitError, match="not a pure state"):
            DensityMatrixFromModule(np.eye(2) / 2).to_statevector()

    def test_non_hermitian_raises(self):
        with pytest.raises(QiskitError, match="non-hermitian"):
            DensityMatrixFromModule([[0, 1], [0, 0]]).to_statevector()

    def test_hermitian_non_pure_raises(self):
        with pytest.raises(QiskitError, match="not a pure state"):
            DensityMatrixFromModule([[0, 1], [1, 0]]).to_statevector()

    def test_accepts_tolerance_kwargs(self):
        sv = DensityMatrixFromModule.from_label("1").to_statevector(atol=1e-8, rtol=1e-8)
        assert_allclose(sv.data, [0, 1])


# -------------------------------------------------------------------- partial_transpose --

class TestPartialTranspose:
    def test_single_qubit_matches_transpose(self):
        dm = DensityMatrixFromModule([[0, 1], [2, 3]], dims=2)
        out = dm.partial_transpose([0])
        assert_allclose(out.data, np.transpose(dm.data))

    def test_preserves_dims(self):
        assert DensityMatrixFromModule(BELL).partial_transpose([0]).dims() == (2, 2)

    def test_double_transpose_is_identity(self):
        dm = DensityMatrixFromModule(BELL)
        out = dm.partial_transpose([0]).partial_transpose([0])
        assert_allclose(out.data, dm.data)

    def test_bell_state_partial_transpose_has_negative_eigenvalue(self):
        out = DensityMatrixFromModule(BELL).partial_transpose([0])
        assert np.min(np.linalg.eigvalsh((out.data + out.data.conj().T) / 2).real) < 0

    def test_returns_densitymatrix(self):
        out = DensityMatrixFromModule(BELL).partial_transpose([0])
        assert isinstance(out, DensityMatrixFromModule)


# --------------------------------------------------------------------- reverse_qargs ----

class TestReverseQargs:
    def test_swap_product_state(self):
        dm = DensityMatrixFromModule.from_label("01")
        assert dm.reverse_qargs() == DensityMatrixFromModule.from_label("10")

    def test_involution(self):
        dm = DensityMatrixFromModule(BELL)
        assert dm.reverse_qargs().reverse_qargs() == dm

    def test_single_qubit_unchanged(self):
        dm = DensityMatrixFromModule(PLUS)
        assert dm.reverse_qargs() == dm

    def test_dims_unchanged(self):
        assert DensityMatrixFromModule(BELL).reverse_qargs().dims() == (2, 2)

    def test_preserves_validity(self):
        assert DensityMatrixFromModule.from_label("+-").reverse_qargs().is_valid()


# ===================================================================== REFINEMENT PASS 1

class _BothMethods:
    """Exposes both to_operator and to_matrix; to_operator must win."""

    def to_operator(self):
        return Operator(Pauli("X"))

    def to_matrix(self):
        return np.eye(2)


class _OnlyMatrix:
    def to_matrix(self):
        return np.array([[0, 0], [0, 1]])


class TestInitializationPreferences:
    def test_to_operator_preferred_over_to_matrix(self):
        dm = DensityMatrixFromModule(_BothMethods())
        assert_allclose(dm.data, np.array([[0, 1], [1, 0]], dtype=complex))

    def test_only_to_matrix_used(self):
        dm = DensityMatrixFromModule(_OnlyMatrix())
        assert_allclose(dm.data, ONE)

    def test_statevector_uses_to_operator(self):
        dm = DensityMatrixFromModule(Statevector.from_label("r"))
        assert_allclose(dm.data, DensityMatrixFromModule.from_label("r").data)

    def test_column_vector_dims(self):
        dm = DensityMatrixFromModule(np.array([[1], [0]], dtype=complex))
        assert dm.dims() == (2,)


class TestPauliPhase:
    def test_phase_applied_to_expectation_value(self):
        # 1j * X is a Pauli with a non-zero phase; on |+> it evaluates to 1j.
        val = DensityMatrixFromModule.from_label("+").expectation_value(1j * Pauli("X"))
        assert complex(val).real == pytest.approx(0.0, abs=1e-8)
        assert complex(val).imag == pytest.approx(1.0, abs=1e-8)

    def test_phase_on_eigenstate_is_zero(self):
        assert complex(
            DensityMatrixFromModule.from_label("0").expectation_value(1j * Pauli("X"))
        ) == pytest.approx(0.0)

    def test_negative_phase(self):
        val = DensityMatrixFromModule.from_label("+").expectation_value(-1 * Pauli("X"))
        assert complex(val) == pytest.approx(-1.0)


class TestArrayCopySemantics:
    def test_array_copy_false_reuses_data(self):
        dm = DensityMatrixFromModule(np.eye(2) / 2)
        arr = np.array(dm, copy=False)
        assert_allclose(arr, dm.data)

    def test_array_independent_after_copy(self):
        dm = DensityMatrixFromModule(ZERO)
        arr = np.array(dm, copy=True)
        arr[0, 0] = 9
        assert dm.data[0, 0] == pytest.approx(1.0)


class TestScalarMultiplyExtras:
    def test_multiply_numpy_scalar(self):
        out = DensityMatrixFromModule(np.eye(2) / 2) * np.float64(2)
        assert complex(out.trace()) == pytest.approx(2.0)

    def test_multiply_zero(self):
        out = DensityMatrixFromModule(PLUS) * 0
        assert_allclose(out.data, np.zeros((2, 2), dtype=complex))

    def test_add_identical_states(self):
        out = DensityMatrixFromModule(PLUS) + DensityMatrixFromModule(PLUS)
        assert_allclose(out.data, 2 * PLUS)


class TestPartialTransposeExtras:
    def test_second_qubit_transpose(self):
        out = DensityMatrixFromModule(BELL).partial_transpose([1])
        assert_allclose(out.data, BELL)  # BELL is symmetric under per-qubit transpose

    def test_qutrit_full_transpose(self):
        mat = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=complex)
        one_qutrit = DensityMatrixFromModule(mat, dims=(3,))
        out = one_qutrit.partial_transpose([0])
        assert_allclose(out.data, np.transpose(one_qutrit.data))

    def test_negative_eigenvalue_value(self):
        out = DensityMatrixFromModule(BELL).partial_transpose([0])
        evals = np.linalg.eigvalsh((out.data + out.data.conj().T) / 2).real
        assert pytest.approx(min(evals), abs=1e-8) == -0.5


class TestReverseQargsExtras:
    def test_qutrit_reverse_keeps_basis_index(self):
        out = DensityMatrixFromModule.from_int(1, 3).reverse_qargs()
        assert out.dims() == (3,)
        assert_allclose(out.data, DensityMatrixFromModule.from_int(1, 3).data)

    def test_reverse_swaps_three_qubits(self):
        dm = DensityMatrixFromModule.from_label("001")
        assert dm.reverse_qargs() == DensityMatrixFromModule.from_label("100")


class TestObservablesExtras:
    def test_trace_is_complex(self):
        assert isinstance(DensityMatrixFromModule(np.eye(2) / 2).trace(), np.complexfloating)

    def test_is_valid_default_arguments(self):
        assert DensityMatrixFromModule(np.eye(2) / 2).is_valid()
        assert not DensityMatrixFromModule([[1.5, 0], [0, -0.5]]).is_valid()

    def test_purity_of_partially_mixed_qubit(self):
        dm = DensityMatrixFromModule(np.diag([0.75, 0.25]))
        assert dm.purity().real == pytest.approx(0.75**2 + 0.25**2)


class TestToDictExtras:
    def test_no_rounding_by_default(self):
        dm = DensityMatrixFromModule(np.diag([1 / 3, 2 / 3]))
        d = dm.to_dict()
        assert d["0|0"] == pytest.approx(1 / 3)

    def test_all_values_are_complex(self):
        d = DensityMatrixFromModule.from_int(0, 2).to_dict()
        assert all(isinstance(v, np.complexfloating) for v in d.values())


class TestDeterminism:
    def test_seeded_random_state_is_valid_and_normalized(self):
        rng = np.random.default_rng(1234)
        for _ in range(5):
            vec = rng.normal(size=4) + 1j * rng.normal(size=4)
            vec = vec / np.linalg.norm(vec)
            dm = DensityMatrixFromModule(vec)
            assert dm.is_valid()
            assert dm.purity().real == pytest.approx(1.0)

    def test_seeded_mixed_state_probabilities_sum(self):
        rng = np.random.default_rng(7)
        mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        rho = mat @ mat.conj().T
        rho = rho / np.trace(rho)
        dm = DensityMatrixFromModule(rho)
        assert dm.is_valid()
        assert dm.probabilities().sum() == pytest.approx(1.0)
        assert dm.trace().real == pytest.approx(1.0)
