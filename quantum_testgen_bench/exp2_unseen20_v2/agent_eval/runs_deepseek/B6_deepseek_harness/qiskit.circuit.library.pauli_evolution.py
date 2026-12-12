"""Unit tests for ``qiskit.circuit.library.pauli_evolution``.

All symbols are imported from the real installed Qiskit package (never from the
read-only copy in this directory).
"""

from __future__ import annotations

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