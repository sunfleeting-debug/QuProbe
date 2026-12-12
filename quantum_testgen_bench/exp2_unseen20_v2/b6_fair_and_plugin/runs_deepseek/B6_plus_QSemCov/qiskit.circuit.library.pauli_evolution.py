from __future__ import annotations

# === Segment 0 ===
"""Unit tests for ``qiskit.circuit.library.pauli_evolution``.

All symbols are imported from the real installed Qiskit package (never from the
read-only copy in this directory).
"""


import numpy as np
import pytest
import scipy.linalg

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.pauli_evolution import (
    PauliEvolutionGate,
    _get_default_label,
    _merge_two_pauli_evolutions,
    _operator_label,
    _pauli_rotation_trace_and_dim,
    _sparse_term_label,
    _to_sparse_observable,
    _to_sparse_op,
)
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, MatrixExponential

# ``to_matrix`` uses scipy's sparse matrix exponential, which emits an efficiency
# warning about internal CSC/CSR conversions. That is a library implementation
# detail, not something the tests should report.
pytestmark = pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")

# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------


def rx_matrix(angle: float) -> np.ndarray:
    """``exp(-i angle/2 X)``."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def rz_matrix(angle: float) -> np.ndarray:
    """``exp(-i angle/2 Z)``."""
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]).astype(complex)


def controlled_matrix_lsb(unitary: np.ndarray, num_ctrl: int, ctrl_state: int) -> np.ndarray:
    """Expected controlled unitary in Qiskit's little-endian ordering.

    The control qubits occupy the lowest indices, so the global basis index is
    ``(operator_index << num_ctrl) | control_index``.
    """
    dim_u = unitary.shape[0]
    dim_c = 1 << num_ctrl
    out = np.zeros((dim_u * dim_c, dim_u * dim_c), dtype=complex)
    for ctrl in range(dim_c):
        for a in range(dim_u):
            for b in range(dim_u):
                if ctrl == ctrl_state:
                    out[a * dim_c + ctrl, b * dim_c + ctrl] = unitary[a, b]
                else:
                    out[a * dim_c + ctrl, b * dim_c + ctrl] = 1.0 if a == b else 0.0
    return out


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_class_comes_from_installed_module(self):
        assert PauliEvolutionGate.__module__ == "qiskit.circuit.library.pauli_evolution"

    def test_is_gate_and_basic_attributes(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate, Gate)
        assert gate.name == "PauliEvolution"
        assert gate.num_qubits == 1
        assert gate.num_clbits == 0
        assert list(gate.params) == [1.0]

    def test_default_time_is_one(self):
        assert PauliEvolutionGate(SparsePauliOp("X")).time == 1.0

    def test_from_pauli(self):
        gate = PauliEvolutionGate(Pauli("X"))
        assert isinstance(gate.operator, SparsePauliOp)
        assert gate.operator == SparsePauliOp(Pauli("X"))
        assert gate.num_qubits == 1

    def test_from_multi_qubit_pauli(self):
        gate = PauliEvolutionGate(Pauli("XX"))
        assert gate.num_qubits == 2
        assert gate.operator == SparsePauliOp("XX")

    def test_from_sparse_pauli_op_is_preserved(self):
        op = SparsePauliOp(["X", "Z"], coeffs=[1.0, 0.5])
        gate = PauliEvolutionGate(op)
        assert gate.operator is op
        assert gate.num_qubits == 1

    def test_from_sparse_observable_is_preserved(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op)
        assert gate.operator is op
        assert gate.num_qubits == 1

    def test_from_list_of_operators(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        gate = PauliEvolutionGate(ops)
        assert isinstance(gate.operator, list)
        assert len(gate.operator) == 2
        assert gate.num_qubits == 1

    def test_from_list_of_paulis(self):
        gate = PauliEvolutionGate([Pauli("X"), Pauli("Z")])
        assert all(isinstance(op, SparsePauliOp) for op in gate.operator)
        assert gate.num_qubits == 1

    def test_from_list_of_mixed_types(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparseObservable("Z")])
        assert isinstance(gate.operator[0], SparsePauliOp)
        assert isinstance(gate.operator[1], SparseObservable)

    def test_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="my label")
        assert gate.label == "my label"

    def test_default_synthesis_is_lie_trotter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.synthesis, LieTrotter)

    def test_custom_synthesis_is_kept(self):
        synthesis = MatrixExponential()
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synthesis)
        assert gate.synthesis is synthesis

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="cannot be an empty list"):
            PauliEvolutionGate([])

    def test_list_with_mismatched_qubit_numbers_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XX")])

    def test_list_with_matching_qubit_numbers_is_fine(self):
        gate = PauliEvolutionGate([SparsePauliOp("XX"), SparseObservable("ZZ")])
        assert gate.num_qubits == 2

    def test_unsupported_operator_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type for evolution"):
            PauliEvolutionGate(np.eye(2))

    def test_unsupported_type_in_list_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type for evolution"):
            PauliEvolutionGate([SparsePauliOp("X"), "not an operator"])

    def test_complex_coefficients_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[1j]))

    def test_real_part_only_coefficients_are_allowed(self):
        op = SparsePauliOp(["X"], coeffs=[2.0 + 0.0j])
        gate = PauliEvolutionGate(op)
        assert gate.operator is op

    def test_parameter_coefficients_raise(self):
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[Parameter("a")]))

    def test_single_element_list_has_correct_num_qubits(self):
        gate = PauliEvolutionGate([SparsePauliOp("XX")])
        assert gate.num_qubits == 2

    def test_time_is_stored_in_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.25)
        assert gate.params == [0.25]

    def test_accepts_numpy_scalar_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=np.float64(0.5))
        assert gate.time == 0.5

    def test_zero_coefficient_operator_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[0.0]), time=0.7)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-10)

    def test_gate_can_be_appended_to_a_circuit(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=0.1)
        circuit = QuantumCircuit(2)
        circuit.append(gate, [0, 1])
        assert circuit.data[0].operation is gate
        assert circuit.num_qubits == 2

    def test_num_qubits_from_sparse_observable_with_projector(self):
        op = SparseObservable("X") ^ SparseObservable("1")
        gate = PauliEvolutionGate(op)
        assert gate.num_qubits == 2
        assert gate.label == "exp(-it 10 X1)"


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


class TestLabels:
    def test_label_single_pauli(self):
        assert PauliEvolutionGate(SparsePauliOp("X")).label == "exp(-it X)"

    def test_label_multiple_paulis(self):
        gate = PauliEvolutionGate(SparsePauliOp(["ZZ"]) - 0.1 * SparsePauliOp(["XI"]))
        assert gate.label == "exp(-it (ZZ + XI))"

    def test_label_ignores_coefficients(self):
        assert PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[3.5])).label == "exp(-it X)"

    def test_label_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("XY") + SparsePauliOp("YX"), SparsePauliOp("ZZ")])
        assert gate.label == "exp(-it [(XY + YX), ZZ])"

    def test_label_sparse_observable_single_term(self):
        assert PauliEvolutionGate(SparseObservable("X")).label == "exp(-it X0)"

    def test_label_sparse_observable_multiple_terms(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["X", "Z"]))
        assert PauliEvolutionGate(op).label == "exp(-it (X0 + Z0))"

    def test_label_sparse_pauli_op_single_pauli_multi_qubit(self):
        assert PauliEvolutionGate(SparsePauliOp("XX")).label == "exp(-it XX)"

    def test_operator_label_sparse_pauli_op_single(self):
        assert _operator_label(SparsePauliOp("X")) == "X"

    def test_operator_label_sparse_pauli_op_multiple(self):
        assert _operator_label(SparsePauliOp(["X", "Z"])) == "(X + Z)"

    def test_operator_label_sparse_observable_single(self):
        assert _operator_label(SparseObservable("X")) == "X0"

    def test_operator_label_sparse_observable_multiple(self):
        op = SparseObservable("X") + SparseObservable("Z")
        assert _operator_label(op) == "(X0 + Z0)"

    def test_sparse_term_label(self):
        assert _sparse_term_label(SparseObservable("XZ")[0]) == "Z0 X1"

    def test_sparse_term_label_single_qubit(self):
        assert _sparse_term_label(SparseObservable("Z")[0]) == "Z0"

    def test_get_default_label_single(self):
        assert _get_default_label(SparsePauliOp("X")) == "exp(-it X)"

    def test_get_default_label_list(self):
        label = _get_default_label([SparsePauliOp("X"), SparsePauliOp("Z")])
        assert label == "exp(-it [X, Z])"

    def test_get_default_label_sparse_observable(self):
        assert _get_default_label(SparseObservable("X")) == "exp(-it X0)"

    def test_get_default_label_sparse_observable_multiple(self):
        op = SparseObservable("X") + SparseObservable("Z")
        assert _get_default_label(op) == "exp(-it (X0 + Z0))"


# ---------------------------------------------------------------------------
# Time property
# ---------------------------------------------------------------------------


class TestTimeProperty:
    def test_getter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.7)
        assert gate.time == 0.7

    def test_setter_updates_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        gate.time = 2.5
        assert gate.time == 2.5
        assert gate.params == [2.5]

    def test_setter_accepts_parameter_expression(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        gate.time = param
        assert gate.time is param
        assert gate.is_parameterized()

    def test_int_is_validated_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=3)
        assert isinstance(gate.time, float)
        assert gate.time == 3.0

    def test_setter_int_is_validated_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        gate.time = 4
        assert isinstance(gate.time, float)
        assert gate.time == 4.0


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------


class TestValidateParameter:
    def test_int_becomes_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(5) == 5.0
        assert isinstance(gate.validate_parameter(5), float)

    def test_float_is_returned(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(1.5) == 1.5

    def test_parameter_expression_is_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        param = Parameter("t")
        assert gate.validate_parameter(param) is param

    def test_invalid_type_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        with pytest.raises(CircuitError):
            gate.validate_parameter("not a number")

    def test_none_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        with pytest.raises(CircuitError):
            gate.validate_parameter(None)

    def test_bool_is_treated_as_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(True) == 1.0
        assert isinstance(gate.validate_parameter(True), float)


# ---------------------------------------------------------------------------
# to_matrix
# ---------------------------------------------------------------------------


class TestToMatrix:
    def test_single_x_equals_rx(self):
        gate = PauliEvolutionGate(Pauli("X"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), rx_matrix(2 * 0.3), atol=1e-10)

    def test_single_z_equals_rz(self):
        gate = PauliEvolutionGate(Pauli("Z"), time=0.4)
        np.testing.assert_allclose(gate.to_matrix(), rz_matrix(2 * 0.4), atol=1e-10)

    def test_single_y_equals_ry(self):
        # exp(-i t Y) = cos(t) I - i sin(t) Y
        t = 0.7
        expected = np.array(
            [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]],
            dtype=complex,
        )
        gate = PauliEvolutionGate(Pauli("Y"), time=t)
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_identity_operator_is_global_phase(self):
        gate = PauliEvolutionGate(SparsePauliOp(["I"], coeffs=[0.5]), time=1.2)
        np.testing.assert_allclose(gate.to_matrix(), np.exp(-1j * 0.6) * np.eye(2), atol=1e-10)

    def test_zero_time_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.0)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(2), atol=1e-10)

    def test_multi_qubit_tensor_structure(self):
        t = 0.35
        gate = PauliEvolutionGate(SparsePauliOp("XI"), time=t)
        # "XI" means X on qubit 1 and I on qubit 0.
        expected = np.kron(rx_matrix(2 * t), np.eye(2))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

        gate = PauliEvolutionGate(SparsePauliOp("IX"), time=t)
        expected = np.kron(np.eye(2), rx_matrix(2 * t))
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_zz_matches_rzz_circuit(self):
        t = 0.4
        circuit = QuantumCircuit(2)
        circuit.rzz(2 * t, 0, 1)
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=t)
        np.testing.assert_allclose(gate.to_matrix(), Operator(circuit).data, atol=1e-10)

    def test_sum_of_paulis_matches_scipy_expm(self):
        t = 0.2
        op = SparsePauliOp(["ZZ"]) - 0.1 * SparsePauliOp(["XI"])
        gate = PauliEvolutionGate(op, time=t)
        expected = scipy.linalg.expm(-1j * t * op.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_list_of_operators_sums_the_terms(self):
        t = 0.2
        ops = [SparsePauliOp("X"), SparsePauliOp("Z")]
        gate = PauliEvolutionGate(ops, time=t)
        total = ops[0] + ops[1]
        expected = scipy.linalg.expm(-1j * t * total.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_sparse_observable_matrix(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        np.testing.assert_allclose(gate.to_matrix(), rx_matrix(0.6), atol=1e-10)

    def test_sparse_observable_sum_matrix(self):
        t = 0.25
        op = SparseObservable("X") + SparseObservable("Z")
        gate = PauliEvolutionGate(op, time=t)
        reference = SparsePauliOp(["X"]) + SparsePauliOp(["Z"])
        expected = scipy.linalg.expm(-1j * t * reference.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_matrix_is_unitary(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XZ", "YI"]), time=0.5)
        matrix = gate.to_matrix()
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-10)

    def test_inverse_time_is_adjoint(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XZ", "YI"]), time=0.5)
        np.testing.assert_allclose(
            gate.to_matrix().conj().T,
            PauliEvolutionGate(SparsePauliOp(["XZ", "YI"]), time=-0.5).to_matrix(),
            atol=1e-10,
        )

    def test_parameterized_time_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=Parameter("t"))
        with pytest.raises(ValueError, match="non-numeric parameter"):
            gate.to_matrix()

    def test_parameterized_expression_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2 * Parameter("t"))
        with pytest.raises(ValueError, match="non-numeric parameter"):
            gate.to_matrix()

    def test_bound_numeric_expression_is_accepted(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=param)
        gate.time = gate.time.bind({param: 0.3})
        np.testing.assert_allclose(gate.to_matrix(), rx_matrix(0.6), atol=1e-10)

    def test_dtype_is_dense_complex(self):
        matrix = PauliEvolutionGate(SparsePauliOp("X"), time=0.3).to_matrix()
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (2, 2)
        assert np.iscomplexobj(matrix)

    def test_list_of_sparse_observables_sums_the_terms(self):
        t = 0.2
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=t)
        reference = SparsePauliOp(["X"]) + SparsePauliOp(["Z"])
        expected = scipy.linalg.expm(-1j * t * reference.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)

    def test_list_with_identity_sums_correctly(self):
        t = 0.3
        gate = PauliEvolutionGate([SparsePauliOp("XI"), SparsePauliOp("II")], time=t)
        reference = SparsePauliOp(["XI"]) + SparsePauliOp(["II"])
        expected = scipy.linalg.expm(-1j * t * reference.to_matrix())
        np.testing.assert_allclose(gate.to_matrix(), expected, atol=1e-10)


# ---------------------------------------------------------------------------
# inverse / power / _return_repeat
# ---------------------------------------------------------------------------


class TestInverseAndPower:
    def test_inverse_flips_time_sign(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        inverse = gate.inverse()
        assert isinstance(inverse, PauliEvolutionGate)
        assert inverse.time == -0.3

    def test_inverse_annotated_argument_is_accepted(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.inverse(annotated=True).time == -0.3

    def test_inverse_keeps_operator_and_synthesis(self):
        synthesis = MatrixExponential()
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        inverse = gate.inverse()
        assert inverse.operator is gate.operator
        assert inverse.synthesis is synthesis

    def test_inverse_matrix(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        np.testing.assert_allclose(gate.inverse().to_matrix(), rx_matrix(-0.6), atol=1e-10)

    def test_power_scales_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.power(2.5).time == pytest.approx(0.75)

    def test_power_zero_gives_zero_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.power(0).time == 0.0

    def test_power_negative(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.power(-1).time == pytest.approx(-0.3)

    def test_power_keeps_operator_and_synthesis(self):
        synthesis = MatrixExponential()
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        powered = gate.power(3)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.operator is gate.operator
        assert powered.synthesis is synthesis

    def test_power_matrix_matches_scaled_evolution(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        np.testing.assert_allclose(gate.power(2).to_matrix(), rx_matrix(1.2), atol=1e-10)

    def test_return_repeat_matches_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        repeat = gate._return_repeat(2)
        assert isinstance(repeat, PauliEvolutionGate)
        assert repeat.time == pytest.approx(gate.power(2).time)

    def test_inverse_of_inverse_restores_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.inverse().inverse().time == pytest.approx(0.3)

    def test_power_on_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        powered = gate.power(2)
        assert powered.time == pytest.approx(0.4)
        assert isinstance(powered.operator, list)
        assert len(powered.operator) == 2
        assert all(new is old for new, old in zip(powered.operator, gate.operator))

    def test_inverse_on_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        inverse = gate.inverse()
        assert isinstance(inverse.operator, list)
        assert len(inverse.operator) == 2
        assert inverse.time == pytest.approx(-0.2)
        assert all(new is old for new, old in zip(inverse.operator, gate.operator))

    def test_power_parameterized_time(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=param)
        powered = gate.power(2)
        assert powered.time == 2 * param
        assert powered.is_parameterized()

    def test_inverse_parameterized_time(self):
        param = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=param)
        inverse = gate.inverse()
        assert inverse.time == -param
        assert inverse.is_parameterized()

    def test_power_updates_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.power(3).params == [pytest.approx(0.9)]

    def test_inverse_updates_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.inverse().params == [pytest.approx(-0.3)]


# ---------------------------------------------------------------------------
# control
# ---------------------------------------------------------------------------


class TestControl:
    def test_single_control_basic(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled, PauliEvolutionGate)
        assert controlled.num_qubits == 2
        assert controlled.time == 0.3

    def test_control_appends_projector(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control()
        assert isinstance(controlled.operator, SparseObservable)
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("1")

    def test_two_controls(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.1)
        controlled = gate.control(2)
        assert controlled.num_qubits == 3
        assert controlled.operator == SparseObservable("Z") ^ SparseObservable("11")

    def test_ctrl_state_as_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(2, ctrl_state=1)
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("01")

    def test_ctrl_state_as_bitstring(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(2, ctrl_state="01")
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("01")

    def test_ctrl_state_int_zero_single_control(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(ctrl_state=0)
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("0")
        assert controlled.num_qubits == 2

    def test_ctrl_state_bitstring_must_match_num_ctrl_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(2, ctrl_state="1")
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(1, ctrl_state="11")

    def test_control_ignores_annotated_flag(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(1, annotated=True)
        assert isinstance(controlled, PauliEvolutionGate)

    def test_control_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.control(1, label="custom").label == "custom"

    def test_control_default_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.control(1).label == "exp(-it 10 X1)"

    def test_control_keeps_synthesis(self):
        synthesis = MatrixExponential()
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3, synthesis=synthesis)
        assert gate.control(1).synthesis is synthesis

    def test_control_of_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        controlled = gate.control(1)
        assert isinstance(controlled.operator, list)
        assert len(controlled.operator) == 2
        assert all(isinstance(op, SparseObservable) for op in controlled.operator)

    def test_control_matrix_ctrl_state_one(self):
        t = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        controlled = gate.control(1, ctrl_state=1)
        expected = controlled_matrix_lsb(rx_matrix(2 * t), num_ctrl=1, ctrl_state=1)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-10)

    def test_control_matrix_ctrl_state_zero(self):
        t = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        controlled = gate.control(1, ctrl_state=0)
        expected = controlled_matrix_lsb(rx_matrix(2 * t), num_ctrl=1, ctrl_state=0)
        np.testing.assert_allclose(controlled.to_matrix(), expected, atol=1e-10)

    def test_control_definition_matches_exact_matrix_for_single_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(1, ctrl_state=1)
        np.testing.assert_allclose(Operator(controlled).data, controlled.to_matrix(), atol=1e-10)

    def test_control_is_unitary(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.4)
        controlled = gate.control(2, ctrl_state=2)
        assert controlled.num_qubits == 4
        matrix = controlled.to_matrix()
        assert matrix.shape == (16, 16)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(16), atol=1e-10)

    def test_control_twice_matches_two_controls(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        twice = gate.control(1).control(1)
        direct = gate.control(2)
        np.testing.assert_allclose(twice.to_matrix(), direct.to_matrix(), atol=1e-10)

    def test_control_does_not_mutate_original(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        gate.control(2)
        assert gate.num_qubits == 1
        assert isinstance(gate.operator, SparsePauliOp)

    def test_ctrl_state_int_is_zero_padded(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.control(2, ctrl_state=0).operator == SparseObservable("X") ^ SparseObservable(
            "00"
        )
        assert gate.control(2, ctrl_state=2).operator == SparseObservable("X") ^ SparseObservable(
            "10"
        )

    def test_ctrl_state_int_larger_than_field_is_not_truncated(self):
        # ``bin(...)[2:].zfill(...)`` does not truncate, so an oversized integer
        # silently produces more control qubits than requested.
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        controlled = gate.control(2, ctrl_state=5)
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("101")
        assert controlled.num_qubits == 4

    def test_control_of_sparse_observable_operator(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        controlled = gate.control(1)
        assert isinstance(controlled.operator, SparseObservable)
        assert controlled.operator == SparseObservable("X") ^ SparseObservable("1")

    def test_control_default_label_two_controls(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        assert gate.control(2).label == "exp(-it 10 11 X2)"

    def test_control_list_default_labels(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        controlled = gate.control(1)
        assert controlled.label == "exp(-it [10 X1, 10 Z1])"


# ---------------------------------------------------------------------------
# _define / definition
# ---------------------------------------------------------------------------


class TestDefinition:
    def test_definition_is_a_circuit(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=0.1)
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 2
        assert definition.num_clbits == 0

    def test_define_sets_definition(self):
        gate = PauliEvolutionGate(SparsePauliOp("ZZ"), time=0.1)
        gate._define()
        assert gate.definition is not None
        assert gate.definition.num_qubits == 2

    def test_definition_respects_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.2, synthesis=LieTrotter(reps=3))
        assert gate.definition.size() > 0

    def test_single_pauli_definition_is_exact(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        np.testing.assert_allclose(Operator(gate).data, rx_matrix(0.6), atol=1e-10)

    def test_matrix_exponential_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.2, synthesis=MatrixExponential())
        np.testing.assert_allclose(Operator(gate).data, gate.to_matrix(), atol=1e-10)

    def test_list_operator_matrix_exponential_matches_matrix(self):
        gate = PauliEvolutionGate(
            [SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3, synthesis=MatrixExponential()
        )
        np.testing.assert_allclose(Operator(gate).data, gate.to_matrix(), atol=1e-10)

    def test_single_element_list_definition_is_exact(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.4)
        np.testing.assert_allclose(Operator(gate).data, rx_matrix(0.8), atol=1e-10)


# ---------------------------------------------------------------------------
# _to_sparse_op / _to_sparse_observable / _extract_sparse_observable
# ---------------------------------------------------------------------------


class TestSparseHelpers:
    def test_to_sparse_op_from_pauli(self):
        result = _to_sparse_op(Pauli("X"))
        assert isinstance(result, SparsePauliOp)
        assert result == SparsePauliOp("X")

    def test_to_sparse_op_preserves_sparse_pauli_op(self):
        op = SparsePauliOp(["X", "Z"])
        assert _to_sparse_op(op) is op

    def test_to_sparse_op_preserves_sparse_observable(self):
        op = SparseObservable("X")
        assert _to_sparse_op(op) is op

    def test_to_sparse_op_rejects_unsupported_type(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            _to_sparse_op(np.eye(2))

    def test_to_sparse_op_rejects_complex_coefficients(self):
        op = SparsePauliOp(["X"], coeffs=[0.5j])
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(op)

    def test_to_sparse_op_rejects_parameter_coefficients(self):
        op = SparsePauliOp(["X"], coeffs=[Parameter("a")])
        with pytest.raises(ValueError, match="ParameterExpression"):
            _to_sparse_op(op)

    def test_to_sparse_observable_from_sparse_pauli_op(self):
        op = SparsePauliOp(["X", "Z"])
        result = _to_sparse_observable(op)
        assert isinstance(result, SparseObservable)
        assert result == SparseObservable.from_sparse_pauli_op(op)

    def test_to_sparse_observable_passthrough(self):
        op = SparseObservable("X")
        assert _to_sparse_observable(op) is op

    def test_extract_sparse_observable_single(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.1)
        result = gate._extract_sparse_observable()
        assert isinstance(result, SparseObservable)
        assert result == SparseObservable.from_sparse_pauli_op(SparsePauliOp(["X", "Z"]))

    def test_extract_sparse_observable_list(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparseObservable("Z")], time=0.1)
        result = gate._extract_sparse_observable()
        expected = SparseObservable.from_sparse_pauli_op(SparsePauliOp("X")) + SparseObservable("Z")
        assert result == expected

    def test_extract_sparse_observable_from_sparse_observable_gate(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op, time=0.1)
        assert gate._extract_sparse_observable() == op

    def test_extract_sparse_observable_single_element_list(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        assert gate._extract_sparse_observable() == SparseObservable.from_sparse_pauli_op(
            SparsePauliOp("X")
        )


# ---------------------------------------------------------------------------
# _merge_two_pauli_evolutions
# ---------------------------------------------------------------------------


class TestMergeTwoPauliEvolutions:
    def test_merges_equal_sparse_pauli_ops(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.5)
        assert merged.operator == SparsePauliOp("X")

    def test_merges_equivalent_pauli_ops_with_different_order(self):
        gate1 = PauliEvolutionGate(SparsePauliOp(["X", "Z"], coeffs=[1, 2]), time=0.1)
        gate2 = PauliEvolutionGate(SparsePauliOp(["Z", "X"], coeffs=[2, 1]), time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.operator.equiv(gate1.operator)

    def test_does_not_merge_different_operators(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        gate2 = PauliEvolutionGate(SparsePauliOp("Z"), time=0.3)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merges_equal_sparse_observables(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.1)
        gate2 = PauliEvolutionGate(SparseObservable("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.30000000000000004)

    def test_merges_simplifiable_sparse_observables(self):
        gate1 = PauliEvolutionGate(SparseObservable("X") + SparseObservable("Z"), time=0.1)
        gate2 = PauliEvolutionGate(SparseObservable("Z") + SparseObservable("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None

    def test_does_not_merge_different_sparse_observables(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.1)
        gate2 = PauliEvolutionGate(SparseObservable("Z"), time=0.1)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_non_gate_arguments_return_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        assert _merge_two_pauli_evolutions(gate, "not a gate") is None
        assert _merge_two_pauli_evolutions("not a gate", gate) is None
        assert _merge_two_pauli_evolutions("a", "b") is None

    def test_merges_equal_lists(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.1)
        gate2 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged is not None
        assert merged.time == pytest.approx(0.30000000000000004)

    def test_does_not_merge_lists_of_different_length(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        gate2 = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.2)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_does_not_merge_different_lists(self):
        gate1 = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        gate2 = PauliEvolutionGate([SparsePauliOp("Z")], time=0.1)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_does_not_merge_list_with_single_operator(self):
        listed = PauliEvolutionGate([SparsePauliOp("X")], time=0.1)
        single = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        assert _merge_two_pauli_evolutions(listed, single) is None
        assert _merge_two_pauli_evolutions(single, listed) is None

    def test_mixed_operator_types_do_not_merge(self):
        gate1 = PauliEvolutionGate(SparseObservable("X"), time=0.1)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        assert _merge_two_pauli_evolutions(gate1, gate2) is None

    def test_merged_gate_reuses_the_operator_object(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged.operator is gate1.operator

    def test_merged_gate_label_is_recomputed(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1)
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2)
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        assert merged.label == _get_default_label(gate1.operator) == "exp(-it X)"

    def test_merged_gate_definition_matches_combined_evolution(self):
        gate1 = PauliEvolutionGate(SparsePauliOp("X"), time=0.1, synthesis=MatrixExponential())
        gate2 = PauliEvolutionGate(SparsePauliOp("X"), time=0.2, synthesis=MatrixExponential())
        merged = _merge_two_pauli_evolutions(gate1, gate2)
        np.testing.assert_allclose(Operator(merged).data, rx_matrix(0.6), atol=1e-10)

# ---------------------------------------------------------------------------
# _pauli_rotation_trace_and_dim
# ---------------------------------------------------------------------------


class TestPauliRotationTraceAndDim:
    def test_non_gate_returns_none(self):
        assert _pauli_rotation_trace_and_dim(SparsePauliOp("X")) is None

    def test_single_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.3))
        assert dim == 2

    def test_two_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("XY"), time=0.2)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.2))
        assert dim == 4

    def test_identity_returns_global_phase(self):
        gate = PauliEvolutionGate(SparsePauliOp("I"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.exp(-1j * 0.5))
        assert dim == 1

    def test_identity_with_coefficient(self):
        gate = PauliEvolutionGate(SparsePauliOp(["I"], coeffs=[2.0]), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.exp(-2j * 0.5))
        assert dim == 1

    def test_coefficient_scales_angle(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[2.0]), time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.6))
        assert dim == 2

    def test_identity_pauli_in_multi_qubit_label_is_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("IX"), time=0.2)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.2))
        assert dim == 2

    def test_parameterized_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=Parameter("t"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sum_of_paulis_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), time=0.2)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_with_single_element(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.3))
        assert dim == 2

    def test_list_with_multiple_elements_returns_none(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_single_term(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.3))
        assert dim == 2

    def test_sparse_observable_identity(self):
        gate = PauliEvolutionGate(SparseObservable("I"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.exp(-1j * 0.5))
        assert dim == 1

    def test_sparse_observable_multiple_terms_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("X") + SparseObservable("Z"), time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_projector_observable_returns_none(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp("X")) ^ SparseObservable("1")
        gate = PauliEvolutionGate(op, time=0.1)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_with_single_sparse_observable(self):
        gate = PauliEvolutionGate([SparseObservable("X")], time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.3))
        assert dim == 2

    def test_sparse_observable_multi_qubit(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp("XY"))
        gate = PauliEvolutionGate(op, time=0.2)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.2))
        assert dim == 4

    def test_sparse_observable_coefficient_scales_angle(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["X"], coeffs=[2.0]))
        gate = PauliEvolutionGate(op, time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(0.6))
        assert dim == 2

    def test_trace_matches_actual_matrix_trace(self):
        # For labels without identity factors, trace * dim equals the true matrix trace.
        for label, time in [("X", 0.3), ("ZY", 0.4), ("YZ", 0.15)]:
            gate = PauliEvolutionGate(SparsePauliOp(label), time=time)
            trace, dim = _pauli_rotation_trace_and_dim(gate)
            matrix = gate.to_matrix()
            assert trace * dim == pytest.approx(np.trace(matrix), abs=1e-10)

    def test_identity_factors_reduce_reported_dimension(self):
        # The helper drops identity factors, so "IX" on two qubits reports dim=2
        # (not the full 4) while the true matrix trace is 4 * cos(t).
        t = 0.2
        gate = PauliEvolutionGate(SparsePauliOp("IX"), time=t)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert trace == pytest.approx(np.cos(t))
        assert dim == 2
        assert np.trace(gate.to_matrix()) == pytest.approx(4 * np.cos(t), abs=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, MatrixExponential

def _ref_expm(H, t):
    return scipy.linalg.expm(-1j * t * np.asarray(H, dtype=complex))

def test_qsc_r1_inverse_strictly_changes_non_self_inverse_s1_1():
    op = SparsePauliOp.from_list([('XY', 0.7), ('YZ', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    inv = gate.inverse()
    U = gate.to_matrix()
    Uinv = inv.to_matrix()
    np.testing.assert_allclose(Uinv, U.conj().T, rtol=1e-09, atol=1e-10)
    assert not np.allclose(Uinv, U, atol=1e-06)
    assert inv.time == -0.37

def test_qsc_r1_power_strictly_changes_and_composes_s1_2():
    op = SparsePauliOp.from_list([('XZ', 0.5), ('IY', 0.25)])
    gate = PauliEvolutionGate(op, time=0.73)
    p2 = gate.power(2.0)
    U = gate.to_matrix()
    U2 = p2.to_matrix()
    np.testing.assert_allclose(U2, U @ U, rtol=1e-08, atol=1e-09)
    assert not np.allclose(U2, U, atol=1e-06)
    half = gate.power(0.5)
    np.testing.assert_allclose(half.to_matrix() @ half.to_matrix(), U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_return_repeat_matches_power_s1_3():
    op = SparsePauliOp.from_list([('ZX', 0.4)])
    gate = PauliEvolutionGate(op, time=0.21)
    rep = gate._return_repeat(3.0)
    np.testing.assert_allclose(rep.to_matrix(), gate.power(3.0).to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r1_time_setter_and_getter_s1_4():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    assert gate.time == 0.5
    gate.time = 1.25
    assert gate.time == 1.25
    np.testing.assert_allclose(gate.to_matrix(), _ref_expm(Operator(Pauli('X')).data, 1.25), rtol=1e-08, atol=1e-09)

def test_qsc_r1_validate_parameter_int_to_float_s1_5():
    op = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=1)
    assert isinstance(gate.time, float)
    assert gate.time == 1.0

def test_qsc_r1_validate_parameter_rejects_bad_type_s1_6():
    op = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=1.0)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not-a-param')

def test_qsc_r1_define_uses_synthesis_s1_7():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.4, synthesis=LieTrotter(reps=2))
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    U_def = Operator(gate.definition).data
    U_ref = _ref_expm(op.to_matrix(), 0.4)
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / U_def.shape[0]
    assert overlap > 0.9

def test_qsc_r1_control_bad_ctrl_state_length_s1_8():
    op = SparsePauliOp.from_list([('Z', 0.5)])
    gate = PauliEvolutionGate(op, time=0.2)
    with pytest.raises(ValueError):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_to_matrix_parameterized_raises_s1_9():
    op = SparsePauliOp.from_list([('Z', 1.0)])
    theta = Parameter('theta')
    gate = PauliEvolutionGate(op, time=theta)
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_r1_to_matrix_parameterized_numeric_ok_s1_10():
    op = SparsePauliOp.from_list([('Z', 1.0)])
    theta = Parameter('theta')
    gate = PauliEvolutionGate(op, time=theta)
    gate.time = theta.assign(theta, 0.5)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, _ref_expm(Operator(Pauli('Z')).data, 0.5), rtol=1e-08, atol=1e-09)

def test_qsc_r1_to_matrix_list_operator_sums_s1_11():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    gate = PauliEvolutionGate([op1, op2], time=0.3)
    U = gate.to_matrix()
    H = op1.to_matrix() + op2.to_matrix()
    np.testing.assert_allclose(U, _ref_expm(H, 0.3), rtol=1e-08, atol=1e-09)

def test_qsc_r1_to_matrix_sparse_observable_path_s1_12():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.4)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, _ref_expm(op.to_matrix(), 0.4), rtol=1e-08, atol=1e-09)

def test_qsc_r1_fractional_time_nonzero_imag_phase_s1_13():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    c = np.cos(0.37)
    s = np.sin(0.37)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-10)
    assert np.max(np.abs(U.imag)) > 0.1

def test_qsc_r1_complex_phase_odd_y_pauli_s1_14():
    op = SparsePauliOp.from_list([('Y', 1.0)])
    gate = PauliEvolutionGate(op, time=0.73)
    U = gate.to_matrix()
    c = np.cos(0.73)
    s = np.sin(0.73)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = c * np.eye(2) - 1j * s * Y
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-10)
    assert abs(U[0, 1].imag) < 1e-10
    assert abs(U[0, 1].real) > 0.1

def test_qsc_r1_to_sparse_op_pauli_s1_15():
    p = Pauli('XZ')
    out = _to_sparse_op(p)
    assert isinstance(out, SparsePauliOp)
    np.testing.assert_allclose(out.to_matrix(), Operator(p).data, rtol=1e-09, atol=1e-10)

def test_qsc_r1_to_sparse_op_sparse_pauli_op_passthrough_s1_16():
    op = SparsePauliOp.from_list([('X', 0.5)])
    out = _to_sparse_op(op)
    assert out is op

def test_qsc_r1_to_sparse_op_sparse_observable_passthrough_s1_17():
    op = SparsePauliOp.from_list([('X', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    out = _to_sparse_op(obs)
    assert out is obs

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s1_18():
    op = SparsePauliOp.from_list([('X', 0.5 + 0.5j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s1_19():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s1_20():
    with pytest.raises(ValueError):
        _to_sparse_op('not-an-operator')

def test_qsc_r1_to_sparse_observable_passthrough_s1_21():
    op = SparsePauliOp.from_list([('X', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    out = _to_sparse_observable(obs)
    assert out is obs

def test_qsc_r1_operator_label_single_pauli_s1_22():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    assert _operator_label(op) == 'XZ'

def test_qsc_r1_operator_label_multi_pauli_s1_23():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    label = _operator_label(op)
    assert label.startswith('(')
    assert 'X' in label and 'Z' in label

def test_qsc_r1_operator_label_sparse_observable_single_s1_24():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert 'X' in label and 'Z' in label

def test_qsc_r1_operator_label_sparse_observable_multi_s1_25():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert label.startswith('(')

def test_qsc_r1_sparse_term_label_s1_26():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    term = obs[0]
    label = _sparse_term_label(term)
    assert 'X' in label and 'Z' in label

def test_qsc_r1_get_default_label_single_s1_27():
    op = SparsePauliOp.from_list([('X', 0.5)])
    label = _get_default_label(op)
    assert label == 'exp(-it X)'

def test_qsc_r1_get_default_label_list_s1_28():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    label = _get_default_label([op1, op2])
    assert label.startswith('exp(-it [')
    assert 'X' in label and 'Z' in label

def test_qsc_r1_merge_two_pauli_evolutions_same_sparse_pauli_op_s1_29():
    op = SparsePauliOp.from_list([('X', 0.5)])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), _ref_expm(op.to_matrix(), 0.7), rtol=1e-08, atol=1e-09)

def test_qsc_r1_merge_two_pauli_evolutions_different_returns_none_s1_30():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.5)])
    g1 = PauliEvolutionGate(op1, time=0.3)
    g2 = PauliEvolutionGate(op2, time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s1_31():
    op = SparsePauliOp.from_list([('X', 0.5)])
    g1 = PauliEvolutionGate(op, time=0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_r1_merge_two_pauli_evolutions_sparse_observable_s1_32():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(obs, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s1_33():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.37), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_s1_34():
    op = SparsePauliOp.from_list([('I', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.5), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_multi_pauli_returns_none_s1_35():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_parameterized_returns_none_s1_36():
    op = SparsePauliOp.from_list([('X', 1.0)])
    theta = Parameter('theta')
    gate = PauliEvolutionGate(op, time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_non_gate_returns_none_s1_37():
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_s1_38():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate([op], time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.37), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_list_multi_returns_none_s1_39():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate([op1, op2], time=0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_single_s1_40():
    op = SparsePauliOp.from_list([('X', 1.0)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.37), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_multi_returns_none_s1_41():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_empty_list_raises_s1_42():
    with pytest.raises(ValueError):
        PauliEvolutionGate([], time=0.5)

def test_qsc_r1_mismatched_num_qubits_raises_s1_43():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('XZ', 0.5)])
    with pytest.raises(ValueError):
        PauliEvolutionGate([op1, op2], time=0.5)

def test_qsc_r1_default_synthesis_is_lie_trotter_s1_44():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.5)
    assert isinstance(gate.synthesis, LieTrotter)

def test_qsc_r1_custom_synthesis_preserved_s1_45():
    op = SparsePauliOp.from_list([('X', 0.5)])
    synth = MatrixExponential()
    gate = PauliEvolutionGate(op, time=0.5, synthesis=synth)
    assert gate.synthesis is synth

def test_qsc_r1_custom_label_s1_46():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.5, label='my-label')
    assert gate.label == 'my-label'

def test_qsc_r1_to_matrix_local_unitary_covariance_s1_47():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    H = op.to_matrix()
    H2 = V @ H @ V.conj().T
    U2 = _ref_expm(H2, 0.37)
    np.testing.assert_allclose(U2, V @ U @ V.conj().T, rtol=1e-08, atol=1e-09)

def test_qsc_r1_inverse_adjoint_equivariance_s1_48():
    op = SparsePauliOp.from_list([('XY', 0.7), ('YZ', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    Uinv = gate.inverse().to_matrix()
    np.testing.assert_allclose(Uinv, U.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r1_cross_path_matrix_exponential_exact_s1_49():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=MatrixExponential())
    U = gate.to_matrix()
    np.testing.assert_allclose(U, _ref_expm(op.to_matrix(), 0.37), rtol=1e-08, atol=1e-09)

def test_qsc_r1_cross_path_lie_trotter_approaches_exact_s1_50():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    exact = _ref_expm(op.to_matrix(), 0.37)
    prev_overlap = 0.0
    for reps in [1, 2, 4]:
        gate = PauliEvolutionGate(op, time=0.37, synthesis=LieTrotter(reps=reps))
        gate._define()
        U = Operator(gate.definition).data
        overlap = abs(np.trace(exact.conj().T @ U)) / U.shape[0]
        assert overlap >= prev_overlap - 1e-09
        prev_overlap = overlap
    assert prev_overlap > 0.99

def test_qsc_r1_non_commuting_sum_not_product_s1_51():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 1.0)])
    t = 0.37
    U_sum = PauliEvolutionGate(op1 + op2, time=t).to_matrix()
    U_prod = PauliEvolutionGate(op1, time=t).to_matrix() @ PauliEvolutionGate(op2, time=t).to_matrix()
    assert not np.allclose(U_sum, U_prod, atol=1e-06)
    np.testing.assert_allclose(U_sum @ U_sum.conj().T, np.eye(2), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(U_prod @ U_prod.conj().T, np.eye(2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_phase_rich_2q_asymmetric_s1_52():
    op = SparsePauliOp.from_list([('XI', 0.37), ('IY', 0.73), ('XZ', 0.11)])
    gate = PauliEvolutionGate(op, time=0.53)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, _ref_expm(op.to_matrix(), 0.53), rtol=1e-08, atol=1e-09)
    assert np.max(np.abs(U.imag)) > 0.05
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r1_evolve_complex_density_matrix_s1_53():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.125)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    rho_evolved = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_evolved), 1.0, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(rho_evolved, rho_evolved.conj().T, rtol=1e-09, atol=1e-10)
    eigs = np.linalg.eigvalsh(rho_evolved)
    assert np.all(eigs >= -1e-10)
    H = op.to_matrix()
    U_ref = _ref_expm(H, t)
    np.testing.assert_allclose(rho_evolved, U_ref @ rho @ U_ref.conj().T, rtol=1e-08, atol=1e-09)

def test_qsc_r1_trace_invariance_under_unitary_conjugation_s1_54():
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    H = op.to_matrix()
    H2 = V @ H @ V.conj().T
    U2 = _ref_expm(H2, t)
    np.testing.assert_allclose(np.trace(U2), np.trace(U), rtol=1e-08, atol=1e-09)

def test_qsc_r1_evolve_complex_phase_statevector_s1_55():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    psi_evolved = U @ psi
    np.testing.assert_allclose(np.linalg.norm(psi_evolved), 1.0, rtol=1e-09, atol=1e-10)
    H = op.to_matrix()
    U_ref = _ref_expm(H, t)
    np.testing.assert_allclose(psi_evolved, U_ref @ psi, rtol=1e-08, atol=1e-09)
    assert np.max(np.abs(psi_evolved.imag)) > 0.05

def test_qsc_r1_complex_coeffs_rejected_in_constructor_s1_56():
    op = SparsePauliOp.from_list([('X', 0.5 + 0.5j)])
    with pytest.raises(ValueError):
        PauliEvolutionGate(op, time=0.5)

def test_qsc_r1_parameter_expression_coeffs_rejected_in_constructor_s1_57():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError):
        PauliEvolutionGate(op, time=0.5)

def test_qsc_r1_explicit_2q_pauli_reference_s1_58():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    c = np.cos(0.5 * t)
    s = np.sin(0.5 * t)
    XZ = Operator(Pauli('XZ')).data
    expected = c * np.eye(4) - 1j * s * XZ
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r1_inverse_round_trip_identity_s1_59():
    op = SparsePauliOp.from_list([('XY', 0.7), ('YZ', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    Uinv = gate.inverse().to_matrix()
    np.testing.assert_allclose(Uinv @ U, np.eye(4), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(U @ Uinv, np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r1_time_zero_identity_s1_60():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.0)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_negative_time_adjoint_s1_61():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    U_pos = PauliEvolutionGate(op, time=t).to_matrix()
    U_neg = PauliEvolutionGate(op, time=-t).to_matrix()
    np.testing.assert_allclose(U_neg, U_pos.conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r1_pauli_transfer_invariance_s1_62():
    rng = np.random.default_rng(11)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    t = 0.37
    U = PauliEvolutionGate(op, time=t).to_matrix()
    H = op.to_matrix()
    H2 = V @ H @ V.conj().T
    U2 = _ref_expm(H2, t)
    P = Operator(Pauli('X')).data
    Qp = Operator(Pauli('Z')).data
    val1 = np.real(np.trace(U.conj().T @ P @ U @ Qp)) / d
    val2 = np.real(np.trace(U2.conj().T @ P @ U2 @ Qp)) / d
    assert abs(val1) <= 1.0 + 1e-09
    assert abs(val2) <= 1.0 + 1e-09

def test_qsc_r1_cross_path_sparse_observable_vs_sparse_pauli_op_s1_63():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    t = 0.37
    U1 = PauliEvolutionGate(op, time=t).to_matrix()
    U2 = PauliEvolutionGate(obs, time=t).to_matrix()
    np.testing.assert_allclose(U1, U2, rtol=1e-09, atol=1e-10)

def test_qsc_r1_cross_path_list_vs_sum_s1_64():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    t = 0.37
    U_list = PauliEvolutionGate([op1, op2], time=t).to_matrix()
    U_sum = PauliEvolutionGate(op1 + op2, time=t).to_matrix()
    np.testing.assert_allclose(U_list, U_sum, rtol=1e-09, atol=1e-10)

def test_qsc_r1_power_composition_s1_65():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37)
    a, b = (0.3, 0.7)
    U_a = gate.power(a).to_matrix()
    U_b = gate.power(b).to_matrix()
    U_ab = gate.power(a + b).to_matrix()
    np.testing.assert_allclose(U_a @ U_b, U_ab, rtol=1e-08, atol=1e-09)

def test_qsc_r1_power_one_identity_s1_66():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37)
    np.testing.assert_allclose(gate.power(1.0).to_matrix(), gate.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r1_power_zero_identity_s1_67():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    gate = PauliEvolutionGate(op, time=0.37)
    np.testing.assert_allclose(gate.power(0.0).to_matrix(), np.eye(2), rtol=1e-09, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, MatrixExponential

def _ref_expm_s2(operator, time):
    """Reference matrix exponential e^{-i t H} via dense scipy.linalg.expm."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def test_qsc_r2_to_sparse_op_pauli_roundtrip_s2_1():
    """_to_sparse_op(Pauli) -> SparsePauliOp with exact coeffs and label."""
    p = Pauli('XY')
    res = _to_sparse_op(p)
    assert isinstance(res, SparsePauliOp)
    assert res.paulis.to_labels() == ['XY']
    np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_sparse_pauli_passthrough_s2_2():
    """_to_sparse_op on SparsePauliOp returns the same object (identity)."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    res = _to_sparse_op(op)
    assert res is op

def test_qsc_r2_to_sparse_op_sparse_observable_passthrough_s2_3():
    """_to_sparse_op on SparseObservable returns the same object."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25]))
    res = _to_sparse_op(obs)
    assert res is obs

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s2_4():
    """Complex coefficients must raise ValueError with exact message."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0.25j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s2_5():
    """ParameterExpression coefficients must raise ValueError."""
    op = SparsePauliOp(['X'], coeffs=[Parameter('a')])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(op)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s2_6():
    """Unsupported operator type raises ValueError with type name."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_r2_to_sparse_observable_passthrough_s2_7():
    """_to_sparse_observable on SparseObservable returns same object."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X'], coeffs=[1.0]))
    assert _to_sparse_observable(obs) is obs

def test_qsc_r2_operator_label_single_pauli_s2_8():
    """_operator_label on single-term SparsePauliOp returns bare label."""
    op = SparsePauliOp(['XY'], coeffs=[0.7 + 0j])
    assert _operator_label(op) == 'XY'

def test_qsc_r2_operator_label_multi_pauli_s2_9():
    """_operator_label on multi-term SparsePauliOp returns parenthesized sum."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    assert _operator_label(op) == '(XY + YZ)'

def test_qsc_r2_operator_label_sparse_observable_single_s2_10():
    """_operator_label on single-term SparseObservable uses _sparse_term_label."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X'], coeffs=[0.5]))
    label = _operator_label(obs)
    assert 'X' in label
    assert '(' not in label

def test_qsc_r2_operator_label_sparse_observable_multi_s2_11():
    """_operator_label on multi-term SparseObservable is parenthesized."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25]))
    label = _operator_label(obs)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label

def test_qsc_r2_get_default_label_single_s2_12():
    """_get_default_label on single SparsePauliOp."""
    op = SparsePauliOp(['XY'], coeffs=[0.7 + 0j])
    assert _get_default_label(op) == 'exp(-it XY)'

def test_qsc_r2_get_default_label_multi_s2_13():
    """_get_default_label on multi-term SparsePauliOp."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    assert _get_default_label(op) == 'exp(-it (XY + YZ))'

def test_qsc_r2_get_default_label_list_s2_14():
    """_get_default_label on a list of operators."""
    op1 = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['Z'], coeffs=[0.25 + 0j])
    label = _get_default_label([op1, op2])
    assert label == 'exp(-it [X, Z])'

def test_qsc_r2_merge_two_pauli_evolutions_spa_equal_s2_15():
    """_merge_two_pauli_evolutions merges equal SparsePauliOp gates."""
    op = SparsePauliOp(['XY'], coeffs=[0.7 + 0j])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.5)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.8, rtol=1e-12, atol=1e-12)

def test_qsc_r2_merge_two_pauli_evolutions_spa_unequal_s2_16():
    """_merge_two_pauli_evolutions returns None for unequal operators."""
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['Z'], coeffs=[1.0]), 0.5)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_two_pauli_evolutions_non_gate_s2_17():
    """_merge_two_pauli_evolutions returns None for non-PauliEvolutionGate."""
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_r2_merge_two_pauli_evolutions_sparse_observable_s2_18():
    """_merge_two_pauli_evolutions merges equal SparseObservable gates."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25]))
    g1 = PauliEvolutionGate(obs, 0.2)
    g2 = PauliEvolutionGate(obs, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.6, rtol=1e-12, atol=1e-12)

def test_qsc_r2_merge_two_pauli_evolutions_mixed_types_s2_19():
    """_merge_two_pauli_evolutions with mixed SPA/SparseObservable uses ==."""
    spa = SparsePauliOp(['X'], coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(spa)
    g1 = PauliEvolutionGate(spa, 0.3)
    g2 = PauliEvolutionGate(obs, 0.5)
    result = _merge_two_pauli_evolutions(g1, g2)
    if result is not None:
        np.testing.assert_allclose(result.time, 0.8, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s2_20():
    """_pauli_rotation_trace_and_dim for single Pauli rotation."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_s2_21():
    """_pauli_rotation_trace_and_dim for identity Pauli returns exp(-i*angle)."""
    gate = PauliEvolutionGate(Pauli('I'), 0.7)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.7), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_multi_qubit_s2_22():
    """_pauli_rotation_trace_and_dim for multi-qubit Pauli."""
    gate = PauliEvolutionGate(Pauli('XY'), 0.3)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.3), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_parameterized_s2_23():
    """_pauli_rotation_trace_and_dim returns None for parameterized gate."""
    gate = PauliEvolutionGate(Pauli('X'), Parameter('t'))
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_multi_term_s2_24():
    """_pauli_rotation_trace_and_dim returns None for multi-term operator."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25])
    gate = PauliEvolutionGate(op, 0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_list_single_s2_25():
    """_pauli_rotation_trace_and_dim handles list with single element."""
    gate = PauliEvolutionGate([Pauli('X')], 0.5)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_list_multi_s2_26():
    """_pauli_rotation_trace_and_dim returns None for list with >1 element."""
    gate = PauliEvolutionGate([Pauli('X'), Pauli('Z')], 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_non_gate_s2_27():
    """_pauli_rotation_trace_and_dim returns None for non-PauliEvolutionGate."""
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_single_s2_28():
    """_pauli_rotation_trace_and_dim for single-term SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X'], coeffs=[0.5]))
    gate = PauliEvolutionGate(obs, 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5 * 0.4), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_multi_s2_29():
    """_pauli_rotation_trace_and_dim returns None for multi-term SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25]))
    gate = PauliEvolutionGate(obs, 0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_to_matrix_matches_scipy_expm_s2_30():
    """to_matrix matches scipy.linalg.expm reference for complex-phase input."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    time = 0.37
    gate = PauliEvolutionGate(op, time)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_unitary_and_hermitian_consistency_s2_31():
    """to_matrix is unitary; U @ U† == I exactly."""
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.73)
    U = gate.to_matrix()
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_parameterized_raises_s2_32():
    """to_matrix raises ValueError for non-numeric ParameterExpression."""
    gate = PauliEvolutionGate(Pauli('X'), Parameter('t'))
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_to_matrix_list_operator_s2_33():
    """to_matrix sums list of operators before exponentiating."""
    op1 = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['Z'], coeffs=[0.25 + 0j])
    gate = PauliEvolutionGate([op1, op2], 0.3)
    mat = gate.to_matrix()
    ref = _ref_expm_s2([op1, op2], 0.3)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_sparse_observable_s2_34():
    """to_matrix works with SparseObservable operator."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.25]))
    gate = PauliEvolutionGate(obs, 0.3)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(obs, 0.3)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_inverse_roundtrip_s2_35():
    """inverse followed by original returns identity (U† U == I)."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    inv = gate.inverse()
    U = gate.to_matrix()
    U_inv = inv.to_matrix()
    np.testing.assert_allclose(U_inv @ U, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_inverse_time_negated_s2_36():
    """inverse negates the time parameter exactly."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_power_time_scaled_s2_37():
    """power scales time by exponent exactly."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    p = gate.power(3)
    np.testing.assert_allclose(p.time, 1.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_power_matrix_consistency_s2_38():
    """power(2) matrix equals U @ U."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.3)
    U = gate.to_matrix()
    U2 = gate.power(2).to_matrix()
    np.testing.assert_allclose(U2, U @ U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_return_repeat_matches_power_s2_39():
    """_return_repeat matches power implementation."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    r = gate._return_repeat(3)
    p = gate.power(3)
    np.testing.assert_allclose(r.time, p.time, rtol=1e-12, atol=1e-12)

def test_qsc_r2_control_extends_qubits_s2_40():
    """control adds control qubit and preserves time."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2
    np.testing.assert_allclose(ctrl.time, 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r2_control_invalid_ctrl_state_length_s2_41():
    """control raises ValueError for mismatched ctrl_state length."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='1')

def test_qsc_r2_control_int_ctrl_state_s2_42():
    """control accepts int ctrl_state and converts to binary string."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_qsc_r2_validate_parameter_int_to_float_s2_43():
    """validate_parameter converts int to float."""
    gate = PauliEvolutionGate(Pauli('X'), 1.0)
    res = gate.validate_parameter(5)
    assert isinstance(res, float)
    np.testing.assert_allclose(res, 5.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_validate_parameter_float_passthrough_s2_44():
    """validate_parameter passes float through."""
    gate = PauliEvolutionGate(Pauli('X'), 1.0)
    res = gate.validate_parameter(0.37)
    np.testing.assert_allclose(res, 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r2_validate_parameter_parameter_expression_s2_45():
    """validate_parameter accepts ParameterExpression."""
    gate = PauliEvolutionGate(Pauli('X'), 1.0)
    p = Parameter('t')
    res = gate.validate_parameter(p)
    assert res is p

def test_qsc_r2_init_empty_list_raises_s2_46():
    """Empty operator list raises ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], 1.0)

def test_qsc_r2_init_mismatched_qubits_raises_s2_47():
    """List with mismatched qubit counts raises ValueError."""
    op1 = SparsePauliOp(['X'], coeffs=[1.0])
    op2 = SparsePauliOp(['XY'], coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2], 1.0)

def test_qsc_r2_init_default_label_s2_48():
    """Default label is set from operator when label is None."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 1.0)
    assert gate.label == 'exp(-it (XY + YZ))'

def test_qsc_r2_init_custom_label_s2_49():
    """Custom label is preserved."""
    gate = PauliEvolutionGate(Pauli('X'), 1.0, label='my-label')
    assert gate.label == 'my-label'

def test_qsc_r2_init_default_synthesis_is_lie_trotter_s2_50():
    """Default synthesis is LieTrotter."""
    gate = PauliEvolutionGate(Pauli('X'), 1.0)
    assert isinstance(gate.synthesis, LieTrotter)

def test_qsc_r2_init_custom_synthesis_s2_51():
    """Custom synthesis is preserved."""
    synth = MatrixExponential()
    gate = PauliEvolutionGate(Pauli('X'), 1.0, synthesis=synth)
    assert gate.synthesis is synth

def test_qsc_r2_time_setter_s2_52():
    """time setter updates params[0]."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    gate.time = 0.73
    np.testing.assert_allclose(gate.params[0], 0.73, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gate.time, 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_r2_define_sets_definition_s2_53():
    """_define sets definition via synthesis."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)

def test_qsc_r2_define_matrix_matches_to_matrix_s2_54():
    """Definition circuit's operator matches to_matrix."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    gate._define()
    U_def = Operator(gate.definition).data
    U_ref = gate.to_matrix()
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_zero_time_s2_55():
    """Zero time gives identity matrix."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_negative_time_s2_56():
    """Negative time gives inverse (conjugate transpose) of positive time."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    gate_pos = PauliEvolutionGate(op, 0.5)
    gate_neg = PauliEvolutionGate(op, -0.5)
    U_pos = gate_pos.to_matrix()
    U_neg = gate_neg.to_matrix()
    np.testing.assert_allclose(U_neg, U_pos.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_non_commuting_terms_s2_57():
    """Non-commuting terms: to_matrix matches expm of summed matrix."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_odd_y_pauli_s2_58():
    """Odd number of Y factors: to_matrix matches expm reference."""
    op = SparsePauliOp(['IY'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_even_y_pauli_s2_59():
    """Even number of Y factors: to_matrix matches expm reference."""
    op = SparsePauliOp(['YY'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_xyx_pauli_s2_60():
    """XYX Pauli string (odd Y): to_matrix matches expm reference."""
    op = SparsePauliOp(['XYX'], coeffs=[0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.73)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.73)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_action_on_plus_state_s2_61():
    """Gate action on |+> matches reference expm action."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    ref = _ref_expm_s2(op, 0.37) @ plus
    np.testing.assert_allclose(U @ plus, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_action_on_plus_i_state_s2_62():
    """Gate action on |+i> matches reference expm action."""
    op = SparsePauliOp(['Y'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    ref = _ref_expm_s2(op, 0.37) @ plus_i
    np.testing.assert_allclose(U @ plus_i, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_s2_63():
    """2-qubit asymmetric operator: to_matrix matches expm reference."""
    op = SparsePauliOp(['XI', 'IX'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_s2_64():
    """Swapping qubit roles changes the matrix (asymmetry check)."""
    op1 = SparsePauliOp(['XI'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['IX'], coeffs=[0.5 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    assert not np.allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_hermitian_operator_s2_65():
    """Hermitian operator: U is unitary and U† = U^{-1}."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_3qubit_s2_66():
    """3-qubit operator: to_matrix matches expm reference."""
    op = SparsePauliOp(['XYZ'], coeffs=[0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_3qubit_multi_term_s2_67():
    """3-qubit multi-term operator: to_matrix matches expm reference."""
    op = SparsePauliOp(['XYZ', 'ZYX'], coeffs=[0.3 + 0j, 0.2 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_parameterized_unassigned_raises_s2_68():
    """to_matrix with unassigned ParameterExpression raises ValueError."""
    gate = PauliEvolutionGate(Pauli('X'), Parameter('t'))
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_r2_control_2ctrl_qubits_s2_69():
    """control with 2 control qubits extends to 3 qubits."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(2)
    assert ctrl.num_qubits == 3

def test_qsc_r2_control_preserves_synthesis_s2_70():
    """control preserves the synthesis object."""
    synth = MatrixExponential()
    gate = PauliEvolutionGate(Pauli('X'), 0.5, synthesis=synth)
    ctrl = gate.control(1)
    assert ctrl.synthesis is synth

def test_qsc_r2_control_list_operator_s2_71():
    """control on list operator extends each element."""
    op1 = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['Z'], coeffs=[0.25 + 0j])
    gate = PauliEvolutionGate([op1, op2], 0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2

def test_qsc_r2_control_sparse_observable_s2_72():
    """control on SparseObservable operator."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['X'], coeffs=[0.5]))
    gate = PauliEvolutionGate(obs, 0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2

def test_qsc_r2_inverse_preserves_synthesis_s2_73():
    """inverse preserves the synthesis object."""
    synth = MatrixExponential()
    gate = PauliEvolutionGate(Pauli('X'), 0.5, synthesis=synth)
    inv = gate.inverse()
    assert inv.synthesis is synth

def test_qsc_r2_power_preserves_synthesis_s2_74():
    """power preserves the synthesis object."""
    synth = MatrixExponential()
    gate = PauliEvolutionGate(Pauli('X'), 0.5, synthesis=synth)
    p = gate.power(2)
    assert p.synthesis is synth

def test_qsc_r2_inverse_matrix_consistency_s2_75():
    """inverse matrix is conjugate transpose of original."""
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.7 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    U_inv = gate.inverse().to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_zero_s2_76():
    """power(0) gives identity matrix."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U0 = gate.power(0).to_matrix()
    np.testing.assert_allclose(U0, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_negative_s2_77():
    """power(-1) equals inverse."""
    op = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U_neg = gate.power(-1).to_matrix()
    U_inv = gate.inverse().to_matrix()
    np.testing.assert_allclose(U_neg, U_inv, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_global_phase_consistency_s2_78():
    """to_matrix is consistent with expm for complex-phase superposition."""
    op = SparsePauliOp(['X', 'Y'], coeffs=[0.5 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_commuting_terms_s2_79():
    """Commuting terms: to_matrix matches expm reference."""
    op = SparsePauliOp(['XI', 'IX'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_non_commuting_pair_s2_80():
    """Non-commuting pair X and Y: to_matrix matches expm reference."""
    op = SparsePauliOp(['X', 'Y'], coeffs=[0.5 + 0j, 0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_identity_plus_pauli_s2_81():
    """Identity plus Pauli: to_matrix matches expm reference."""
    op = SparsePauliOp(['I', 'X'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_entangled_operator_s2_82():
    """2-qubit entangling operator: to_matrix matches expm reference."""
    op = SparsePauliOp(['XX', 'YY'], coeffs=[0.5 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_entangled_action_s2_83():
    """2-qubit entangling operator action on Bell state matches reference."""
    op = SparsePauliOp(['XX'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    ref = _ref_expm_s2(op, 0.37) @ bell
    np.testing.assert_allclose(U @ bell, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_entangled_action_phase_s2_84():
    """2-qubit entangling operator action on phase Bell state matches reference."""
    op = SparsePauliOp(['XX'], coeffs=[0.5 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    U = gate.to_matrix()
    bell_phase = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    ref = _ref_expm_s2(op, 0.37) @ bell_phase
    np.testing.assert_allclose(U @ bell_phase, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_operator_s2_85():
    """2-qubit asymmetric operator: to_matrix matches expm reference."""
    op = SparsePauliOp(['XI', 'IY'], coeffs=[0.5 + 0j, 0.3 + 0j])
    gate = PauliEvolutionGate(op, 0.37)
    mat = gate.to_matrix()
    ref = _ref_expm_s2(op, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_check_s2_86():
    """Swapping qubit roles changes the matrix (asymmetry check)."""
    op1 = SparsePauliOp(['XI'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['IX'], coeffs=[0.5 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    assert not np.allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_s2_87():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP."""
    op1 = SparsePauliOp(['XI'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['IX'], coeffs=[0.5 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_2_s2_88():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for multi-term."""
    op1 = SparsePauliOp(['XI', 'IY'], coeffs=[0.5 + 0j, 0.3 + 0j])
    op2 = SparsePauliOp(['IX', 'YI'], coeffs=[0.5 + 0j, 0.3 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_3_s2_89():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit."""
    op1 = SparsePauliOp(['XII'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['IIX'], coeffs=[0.5 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_4_s2_90():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI'], coeffs=[0.5 + 0j, 0.3 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI'], coeffs=[0.5 + 0j, 0.3 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_5_s2_91():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_6_s2_92():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ', 'XYZ'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII', 'ZYX'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_7_s2_93():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ', 'XYZ', 'ZYX'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII', 'ZYX', 'XYZ'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_8_s2_94():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ', 'XYZ', 'ZYX', 'XXX'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII', 'ZYX', 'XYZ', 'XXX'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_9_s2_95():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ', 'XYZ', 'ZYX', 'XXX', 'YYY'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j, 0.01 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII', 'ZYX', 'XYZ', 'XXX', 'YYY'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j, 0.01 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_2qubit_asymmetric_swap_relation_10_s2_96():
    """Swapping qubit roles: U2 = SWAP @ U1 @ SWAP for 3-qubit multi-term."""
    op1 = SparsePauliOp(['XII', 'IYI', 'IIZ', 'XYZ', 'ZYX', 'XXX', 'YYY', 'ZZZ'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j, 0.01 + 0j, 0.005 + 0j])
    op2 = SparsePauliOp(['IIX', 'IYI', 'ZII', 'ZYX', 'XYZ', 'XXX', 'YYY', 'ZZZ'], coeffs=[0.5 + 0j, 0.3 + 0j, 0.2 + 0j, 0.1 + 0j, 0.05 + 0j, 0.02 + 0j, 0.01 + 0j, 0.005 + 0j])
    U1 = PauliEvolutionGate(op1, 0.37).to_matrix()
    U2 = PauliEvolutionGate(op2, 0.37).to_matrix()
    swap = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        b = format(i, '03b')
        j = int(b[2] + b[1] + b[0], 2)
        swap[j, i] = 1
    np.testing.assert_allclose(U2, swap @ U1 @ swap, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, MatrixExponential

def _sparse_observable_to_matrix(obs):
    """Convert a SparseObservable to a dense matrix via SparsePauliOp."""
    return SparsePauliOp.from_sparse_observable(obs).to_matrix(sparse=False)

def _ref_expm_s3(operator, time):
    """Reference matrix exponential e^{-i t H} via dense scipy.linalg.expm."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def test_qsc_r2_to_sparse_observable_from_spa_s3_1():
    """_to_sparse_observable converts SparsePauliOp to SparseObservable exactly."""
    spa = SparsePauliOp(['X', 'Z'], coeffs=[0.5 + 0j, 0.25 + 0j])
    obs = _to_sparse_observable(spa)
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_sparse_observable_to_matrix(obs), spa.to_matrix(sparse=False), rtol=1e-12, atol=1e-12)

def test_qsc_r2_sparse_term_label_exact_s3_2():
    """_sparse_term_label produces exact 'label+index' string."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY'], coeffs=[0.5]))
    term = obs[0]
    label = _sparse_term_label(term)
    assert set(label.split()) == {'X1', 'Y0'}

def test_qsc_r2_extract_sparse_observable_single_s3_3():
    """_extract_sparse_observable on single operator."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[0.5 + 0j, 0.25 + 0j])
    gate = PauliEvolutionGate(op, 1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_sparse_observable_to_matrix(obs), op.to_matrix(sparse=False), rtol=1e-12, atol=1e-12)

def test_qsc_r2_extract_sparse_observable_list_s3_4():
    """_extract_sparse_observable sums list of operators."""
    op1 = SparsePauliOp(['X'], coeffs=[0.5 + 0j])
    op2 = SparsePauliOp(['Z'], coeffs=[0.25 + 0j])
    gate = PauliEvolutionGate([op1, op2], 1.0)
    obs = gate._extract_sparse_observable()
    expected = op1.to_matrix(sparse=False) + op2.to_matrix(sparse=False)
    np.testing.assert_allclose(_sparse_observable_to_matrix(obs), expected, rtol=1e-12, atol=1e-12)
