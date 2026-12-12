"""Deterministic pytest suite for qiskit.circuit.library.pauli_evolution.

All symbols are imported from the *installed* package
``qiskit.circuit.library.pauli_evolution`` (never from ``target_source_readonly``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse

from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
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
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

# scipy's sparse expm emits efficiency warnings that are irrelevant to correctness.
pytestmark = pytest.mark.filterwarnings("ignore::scipy.sparse.SparseEfficiencyWarning")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def matrix(gate):
    """Return ``gate.to_matrix()`` while ignoring scipy sparse efficiency noise."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.sparse.SparseEfficiencyWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return gate.to_matrix()


def control_block(mat, ctrl_value, ctrl_qubit=0):
    """Extract the block of ``mat`` where the (LSB-indexed) control qubit is ``ctrl_value``."""
    idx = [i for i in range(mat.shape[0]) if ((i >> ctrl_qubit) & 1) == ctrl_value]
    return mat[np.ix_(idx, idx)]


X = SparsePauliOp("X")
Z = SparsePauliOp("Z")
I = SparsePauliOp("I")


# ---------------------------------------------------------------------------
# Construction / basic attributes
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_defaults(self):
        gate = PauliEvolutionGate(X)
        assert gate.name == "PauliEvolution"
        assert gate.num_qubits == 1
        assert gate.time == 1.0
        assert gate.params == [1.0]
        assert gate.label == "exp(-it X)"
        assert isinstance(gate.synthesis, LieTrotter)
        # operator is normalised to a sparse representation
        assert isinstance(gate.operator, SparsePauliOp)

    def test_time_positional_and_keyword(self):
        assert PauliEvolutionGate(X, 0.25).time == 0.25
        assert PauliEvolutionGate(X, time=0.25).time == 0.25

    def test_custom_label(self):
        gate = PauliEvolutionGate(X, time=0.5, label="custom")
        assert gate.label == "custom"

    def test_synthesis_argument_is_stored(self):
        synth = SuzukiTrotter(order=4, reps=2)
        gate = PauliEvolutionGate(X, synthesis=synth)
        assert gate.synthesis is synth

    def test_pauli_input(self):
        gate = PauliEvolutionGate(Pauli("Z"), time=0.3)
        assert isinstance(gate.operator, SparsePauliOp)
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it Z)"

    def test_sparse_observable_input(self):
        so = SparseObservable("XZ")
        gate = PauliEvolutionGate(so, time=0.1)
        assert isinstance(gate.operator, SparseObservable)
        assert gate.operator is so
        assert gate.num_qubits == 2
        assert gate.label == "exp(-it Z0 X1)"

    def test_int_time_is_coerced_to_float(self):
        gate = PauliEvolutionGate(X, time=3)
        assert gate.params == [3.0]
        assert isinstance(gate.params[0], float)

    def test_multi_qubit_num_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.1)
        assert gate.num_qubits == 2

    def test_is_gate_subclass(self):
        from qiskit.circuit import Gate

        assert issubclass(PauliEvolutionGate, Gate)


# ---------------------------------------------------------------------------
# List-of-operators handling
# ---------------------------------------------------------------------------
class TestListOperator:
    def test_list_construction(self):
        gate = PauliEvolutionGate([X, Z], time=0.3)
        assert isinstance(gate.operator, list)
        assert all(isinstance(op, SparsePauliOp) for op in gate.operator)
        assert gate.num_qubits == 1
        assert gate.label == "exp(-it [X, Z])"

    def test_list_mixed_types(self):
        gate = PauliEvolutionGate([Pauli("X"), SparseObservable("Z")], time=0.3)
        assert isinstance(gate.operator[0], SparsePauliOp)
        assert isinstance(gate.operator[1], SparseObservable)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="cannot be an empty list"):
            PauliEvolutionGate([])

    def test_qubit_mismatch_raises(self):
        with pytest.raises(ValueError, match="same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XZ")])

    def test_single_element_list(self):
        gate = PauliEvolutionGate([X], time=0.5)
        assert isinstance(gate.operator, list)
        assert gate.num_qubits == 1
        np.testing.assert_allclose(matrix(gate), matrix(PauliEvolutionGate(X, 0.5)))


# ---------------------------------------------------------------------------
# Error conditions in _to_sparse_op
# ---------------------------------------------------------------------------
class TestToSparseOpErrors:
    def test_unsupported_type(self):
        with pytest.raises(ValueError, match="Unsupported operator type for evolution"):
            _to_sparse_op("X")

    def test_unsupported_type_via_init(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate("not an operator")

    def test_complex_coefficients_raise(self):
        op = SparsePauliOp("X", coeffs=[1j])
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(op)

    def test_complex_coefficients_sparse_observable(self):
        op = SparseObservable.from_list([("X", 1j)])
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(op)

    def test_parameter_expression_coefficients_raise(self):
        op = SparsePauliOp("X", coeffs=[Parameter("a")])
        with pytest.raises(ValueError, match="ParameterExpression"):
            _to_sparse_op(op)

    def test_real_coefficients_ok(self):
        op = SparsePauliOp("X", coeffs=[2.0])
        assert _to_sparse_op(op) is op

    def test_pauli_returned_as_sparse(self):
        out = _to_sparse_op(Pauli("Y"))
        assert isinstance(out, SparsePauliOp)


# ---------------------------------------------------------------------------
# time property
# ---------------------------------------------------------------------------
class TestTimeProperty:
    def test_setter_updates_params(self):
        gate = PauliEvolutionGate(X, time=0.5)
        gate.time = 2.0
        assert gate.time == 2.0
        assert gate.params == [2.0]

    def test_setter_affects_matrix(self):
        gate = PauliEvolutionGate(X, time=0.0)
        np.testing.assert_allclose(matrix(gate), np.eye(2))
        gate.time = 0.5
        np.testing.assert_allclose(matrix(gate), RXGate(1.0).to_matrix())


# ---------------------------------------------------------------------------
# to_matrix
# ---------------------------------------------------------------------------
class TestToMatrix:
    def test_pauli_x_equals_rx(self):
        # U(t) = exp(-itX) = RX(2t)
        gate = PauliEvolutionGate(X, time=0.5)
        np.testing.assert_allclose(matrix(gate), RXGate(1.0).to_matrix())

    def test_pauli_z_equals_rz(self):
        gate = PauliEvolutionGate(Z, time=0.3)
        np.testing.assert_allclose(matrix(gate), RZGate(0.6).to_matrix())

    def test_identity_operator_is_global_phase(self):
        # U(t) = exp(-it * I) = exp(-it) * eye
        gate = PauliEvolutionGate(I, time=0.7)
        np.testing.assert_allclose(matrix(gate), np.exp(-0.7j) * np.eye(2), atol=1e-12)

    def test_zero_time_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.0)
        np.testing.assert_allclose(matrix(gate), np.eye(4))

    def test_unitary_property(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XZ", "ZI", "IX"], [1.0, 0.5, -0.3]), time=0.4)
        mat = matrix(gate)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

    def test_list_sums_commuting_terms(self):
        combined = PauliEvolutionGate(SparsePauliOp(["X", "I"], [1.0, 1.0]), time=0.5)
        listed = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("I")], time=0.5)
        np.testing.assert_allclose(matrix(listed), matrix(combined))

    def test_hermitian_real_exponential(self):
        # exp(-itH) for Hermitian H equals its own inverse's inverse
        gate = PauliEvolutionGate(SparsePauliOp("Y"), time=0.42)
        np.testing.assert_allclose(
            matrix(gate) @ matrix(gate.inverse()), np.eye(2), atol=1e-12
        )

    def test_numeric_parameter_expression(self):
        p = Parameter("t")
        bound = (2.0 * p).assign(p, 0.5)  # numeric ParameterExpression -> time 1.0
        gate = PauliEvolutionGate(X, time=bound)
        np.testing.assert_allclose(matrix(gate), RXGate(2.0).to_matrix())

    def test_non_numeric_parameter_raises(self):
        gate = PauliEvolutionGate(X, time=Parameter("t"))
        with pytest.raises(ValueError, match="non-numeric parameter"):
            matrix(gate)

    def test_sparse_observable_matrix(self):
        gate = PauliEvolutionGate(SparseObservable("Z"), time=0.25)
        np.testing.assert_allclose(matrix(gate), RZGate(0.5).to_matrix())

    def test_matrix_matches_operator_expm_reference(self):
        # Direct reference: expm(-i * t * H) computed with a dense solver.
        import scipy.linalg

        op = SparsePauliOp(["XZ", "ZI"], [1.0, -0.4])
        t = 0.37
        gate = PauliEvolutionGate(op, time=t)
        reference = scipy.linalg.expm(-1j * t * op.to_matrix())
        np.testing.assert_allclose(matrix(gate), reference, atol=1e-10)


# ---------------------------------------------------------------------------
# inverse / power / _return_repeat
# ---------------------------------------------------------------------------
class TestInversePower:
    def test_inverse_flips_time(self):
        gate = PauliEvolutionGate(X, time=0.5)
        inv = gate.inverse()
        assert isinstance(inv, PauliEvolutionGate)
        assert inv.time == -0.5
        assert inv.synthesis is gate.synthesis

    def test_inverse_preserves_operator(self):
        op = SparsePauliOp("XZ")
        gate = PauliEvolutionGate(op, time=0.5)
        assert gate.inverse().operator is op

    def test_inverse_is_true_inverse(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XZ", "ZI"], [1.0, 0.2]), time=0.6)
        np.testing.assert_allclose(
            matrix(gate) @ matrix(gate.inverse()), np.eye(4), atol=1e-12
        )

    def test_inverse_annotated_argument_ignored(self):
        gate = PauliEvolutionGate(X, time=0.5)
        assert gate.inverse(annotated=True).time == -0.5

    def test_power_scales_time(self):
        gate = PauliEvolutionGate(X, time=0.5)
        powered = gate.power(3)
        assert isinstance(powered, PauliEvolutionGate)
        assert powered.time == pytest.approx(1.5)
        assert powered.synthesis is gate.synthesis

    def test_power_zero(self):
        gate = PauliEvolutionGate(X, time=0.5)
        np.testing.assert_allclose(matrix(gate.power(0)), np.eye(2), atol=1e-12)

    def test_power_matches_repeated_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.31)
        np.testing.assert_allclose(
            matrix(gate.power(2.0)), matrix(PauliEvolutionGate(SparsePauliOp("X"), 0.62)),
            atol=1e-12,
        )

    def test_return_repeat_matches_power(self):
        gate = PauliEvolutionGate(X, time=0.5)
        assert gate._return_repeat(2).time == pytest.approx(gate.power(2).time)


# ---------------------------------------------------------------------------
# control
# ---------------------------------------------------------------------------
class TestControl:
    def test_default_single_control(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control()
        assert ctrl.num_qubits == 2
        assert isinstance(ctrl.operator, SparseObservable)
        assert ctrl.time == 0.5
        # control qubit (index 0) is |1>, target qubit (index 1) is X
        term = ctrl.operator[0]
        assert term.bit_labels() == "1X"
        assert list(term.indices) == [0, 1]

    def test_control_state_default_all_ones(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(2)
        assert ctrl.num_qubits == 3
        term = ctrl.operator[0]
        assert term.bit_labels() == "11X"
        assert list(term.indices) == [0, 1, 2]

    def test_control_state_int(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(1, ctrl_state=0)
        assert ctrl.operator[0].bit_labels() == "0X"

    def test_control_state_string(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(2, ctrl_state="10")
        assert ctrl.num_qubits == 3
        # "10": control index 0 is "0", control index 1 is "1"
        assert ctrl.operator[0].bit_labels() == "01X"

    def test_control_state_length_mismatch(self):
        gate = PauliEvolutionGate(X, time=0.5)
        with pytest.raises(ValueError, match="must match"):
            gate.control(2, ctrl_state="1")

    def test_control_custom_label(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(1, label="mylabel")
        assert ctrl.label == "mylabel"

    def test_control_list_operator(self):
        gate = PauliEvolutionGate([X, Z], time=0.5)
        ctrl = gate.control(1)
        assert isinstance(ctrl.operator, list)
        assert all(isinstance(op, SparseObservable) for op in ctrl.operator)
        assert ctrl.num_qubits == 2

    def test_control_preserves_synthesis(self):
        synth = SuzukiTrotter(order=4)
        gate = PauliEvolutionGate(X, time=0.5, synthesis=synth)
        assert gate.control(1).synthesis is synth

    def test_control_default_applies_on_ones(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(1)  # ctrl_state defaults to "1"
        mat = matrix(ctrl)
        np.testing.assert_allclose(control_block(mat, 1), matrix(gate), atol=1e-12)
        np.testing.assert_allclose(control_block(mat, 0), np.eye(2), atol=1e-12)

    def test_control_open_state_applies_on_zeros(self):
        gate = PauliEvolutionGate(X, time=0.5)
        ctrl = gate.control(1, ctrl_state=0)
        mat = matrix(ctrl)
        np.testing.assert_allclose(control_block(mat, 0), matrix(gate), atol=1e-12)
        np.testing.assert_allclose(control_block(mat, 1), np.eye(2), atol=1e-12)

    def test_control_is_unitary(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        ctrl = gate.control(1)
        assert ctrl.num_qubits == 3
        mat = matrix(ctrl)
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), atol=1e-12)


# ---------------------------------------------------------------------------
# validate_parameter / _define / _extract_sparse_observable
# ---------------------------------------------------------------------------
class TestMisc:
    def test_validate_parameter_int_to_float(self):
        gate = PauliEvolutionGate(X, time=0.5)
        out = gate.validate_parameter(5)
        assert out == 5.0
        assert isinstance(out, float)

    def test_validate_parameter_forwards_float(self):
        gate = PauliEvolutionGate(X, time=0.5)
        assert gate.validate_parameter(1.5) == 1.5

    def test_validate_parameter_accepts_parameter_expression(self):
        gate = PauliEvolutionGate(X, time=0.5)
        p = Parameter("t")
        assert gate.validate_parameter(p) is p

    def test_validate_parameter_rejects_bad_type(self):
        gate = PauliEvolutionGate(X, time=0.5)
        with pytest.raises(Exception):
            gate.validate_parameter("bad")

    def test_define_builds_definition(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        assert gate.definition is not None
        assert isinstance(gate.definition, QuantumCircuit)

    def test_define_matches_to_matrix(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.3)
        np.testing.assert_allclose(
            Operator(gate.definition).data, matrix(gate), atol=1e-6
        )

    def test_extract_sparse_observable_single(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        out = gate._extract_sparse_observable()
        assert isinstance(out, SparseObservable)

    def test_extract_sparse_observable_list_sums(self):
        gate = PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("Z")], time=0.5)
        out = gate._extract_sparse_observable()
        assert isinstance(out, SparseObservable)

    def test_extract_sparse_observable_already_observable(self):
        so = SparseObservable("X")
        gate = PauliEvolutionGate(so, time=0.5)
        assert gate._extract_sparse_observable() == so


# ---------------------------------------------------------------------------
# Module level helpers
# ---------------------------------------------------------------------------
class TestModuleHelpers:
    def test_to_sparse_observable_from_sparse_pauli_op(self):
        out = _to_sparse_observable(SparsePauliOp("X"))
        assert isinstance(out, SparseObservable)

    def test_to_sparse_observable_passthrough(self):
        so = SparseObservable("X")
        assert _to_sparse_observable(so) is so

    def test_operator_label_sparse_pauli_single(self):
        assert _operator_label(SparsePauliOp("X")) == "X"

    def test_operator_label_sparse_pauli_sum(self):
        assert _operator_label(SparsePauliOp(["XZ", "ZI"])) == "(XZ + ZI)"

    def test_operator_label_sparse_observable_single(self):
        assert _operator_label(SparseObservable("XZ")) == "Z0 X1"

    def test_operator_label_sparse_observable_sum(self):
        so = SparseObservable.from_list([("XZ", 1.0), ("ZI", 1.0)])
        assert _operator_label(so) == "(Z0 X1 + Z1)"

    def test_sparse_term_label(self):
        so = SparseObservable("XZ")
        assert _sparse_term_label(so[0]) == "Z0 X1"

    def test_get_default_label_single(self):
        assert _get_default_label(SparsePauliOp("X")) == "exp(-it X)"

    def test_get_default_label_sum(self):
        assert _get_default_label(SparsePauliOp(["XZ", "ZI"])) == "exp(-it (XZ + ZI))"

    def test_get_default_label_list(self):
        assert (
            _get_default_label([SparsePauliOp("X"), SparsePauliOp("Z")])
            == "exp(-it [X, Z])"
        )

    def test_get_default_label_sparse_observable(self):
        assert _get_default_label(SparseObservable("XZ")) == "exp(-it Z0 X1)"


class TestMergePauliEvolutions:
    def test_merges_equal_sparse_pauli_ops(self):
        g1 = PauliEvolutionGate(X, time=0.2)
        g2 = PauliEvolutionGate(X, time=0.3)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == pytest.approx(0.5)

    def test_merges_equal_sparse_observables(self):
        g1 = PauliEvolutionGate(SparseObservable("X"), time=0.2)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.5)

    def test_merge_uses_canonical_representative(self):
        # Same operator expressed with different term ordering should still merge.
        g1 = PauliEvolutionGate(SparseObservable.from_list([("XZ", 1.0), ("ZI", 1.0)]), 0.1)
        g2 = PauliEvolutionGate(SparseObservable.from_list([("ZI", 1.0), ("XZ", 1.0)]), 0.2)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == pytest.approx(0.3)

    def test_different_operators_not_merged(self):
        g1 = PauliEvolutionGate(X, time=0.2)
        g2 = PauliEvolutionGate(Z, time=0.3)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_non_gate_returns_none(self):
        assert _merge_two_pauli_evolutions(1, 2) is None
        assert _merge_two_pauli_evolutions(PauliEvolutionGate(X), "x") is None

    def test_mixed_types_not_merged(self):
        g1 = PauliEvolutionGate(X, time=0.2)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        assert _merge_two_pauli_evolutions(g1, g2) is None


class TestPauliRotationTraceAndDim:
    def test_non_gate_returns_none(self):
        assert _pauli_rotation_trace_and_dim("not a gate") is None

    def test_parameterized_returns_none(self):
        gate = PauliEvolutionGate(X, time=Parameter("t"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_single_pauli_rotation(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        trace_over_dim, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        assert trace_over_dim == pytest.approx(np.cos(0.5))

    def test_multiqubit_pauli_rotation_dim(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        trace_over_dim, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        assert trace_over_dim == pytest.approx(np.cos(0.5))

    def test_matches_average_of_diagonal(self):
        # (Tr(gate)/dim) should equal the mean of a Pauli rotation's diagonal.
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        mat = matrix(gate)
        trace_over_dim, dim = _pauli_rotation_trace_and_dim(gate)
        expected = np.trace(mat) / mat.shape[0]
        assert trace_over_dim == pytest.approx(expected)

    def test_identity_returns_exp(self):
        gate = PauliEvolutionGate(SparsePauliOp("I"), time=0.5)
        trace_over_dim, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 1
        assert trace_over_dim == pytest.approx(np.exp(-0.5j))

    def test_list_single_element(self):
        gate = PauliEvolutionGate([SparseObservable("XZ")], time=0.5)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        assert result[1] == 4

    def test_list_multiple_elements_returns_none(self):
        gate = PauliEvolutionGate([SparseObservable("X"), SparseObservable("Z")], time=0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_multiple_terms_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable.from_list([("X", 1.0), ("Z", 1.0)]), 0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_pauli_op_multiple_terms_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"]), 0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_projector_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable.from_list([("-+", 1.0)]), 0.5)
        assert _pauli_rotation_trace_and_dim(gate) is None


# ---------------------------------------------------------------------------
# Additional edge cases / refinement pass
# ---------------------------------------------------------------------------
class TestEdgeCases:
    def test_coefficient_scaling(self):
        # U = exp(-i t c X) = RX(2 t c)
        gate = PauliEvolutionGate(SparsePauliOp("X", coeffs=[2.0]), time=0.5)
        np.testing.assert_allclose(matrix(gate), RXGate(2.0).to_matrix(), atol=1e-12)

    def test_control_matrices_match_kron_reference(self):
        import scipy.linalg

        t = 0.5
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.5)
        ctrl = gate.control(1)
        # control qubit is the LSB; target is the higher qubit.
        P1 = np.array([[0, 0], [0, 1]], dtype=complex)
        h_ctrl = np.kron(SparsePauliOp("X").to_matrix(), P1)
        np.testing.assert_allclose(
            matrix(ctrl), scipy.linalg.expm(-1j * t * h_ctrl), atol=1e-10
        )

    def test_control_annotated_argument_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.5)
        assert isinstance(gate.control(1, annotated=True), PauliEvolutionGate)
        assert isinstance(gate.control(1, annotated=False), PauliEvolutionGate)

    def test_control_positional_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), 0.5)
        ctrl = gate.control(1, "ctrllabel")
        assert ctrl.label == "ctrllabel"

    def test_default_synthesis_is_single_rep_lie_trotter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.synthesis, LieTrotter)
        assert gate.synthesis.reps == 1

    def test_power_negative(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        assert gate.power(-2).time == pytest.approx(-1.0)

    def test_power_fractional(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        assert gate.power(0.5).time == pytest.approx(0.25)

    def test_time_setter_accepts_parameter_expression(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        gate.time = Parameter("t")
        assert gate.is_parameterized()
        with pytest.raises(ValueError, match="non-numeric parameter"):
            matrix(gate)

    def test_list_of_three_operators(self):
        ops = [SparsePauliOp("X"), SparsePauliOp("Z"), SparsePauliOp("Y")]
        gate = PauliEvolutionGate(ops, time=0.3)
        import scipy.linalg

        total = sum(op.to_matrix() for op in ops)
        np.testing.assert_allclose(
            matrix(gate), scipy.linalg.expm(-1j * 0.3 * total), atol=1e-10
        )

    def test_pauli_list_input(self):
        gate = PauliEvolutionGate([Pauli("X"), Pauli("Z")], time=0.3)
        assert all(isinstance(op, SparsePauliOp) for op in gate.operator)
        assert gate.num_qubits == 1

    def test_to_sparse_op_passthrough_observable(self):
        so = SparseObservable("X")
        assert _to_sparse_op(so) is so

    def test_validate_parameter_numpy_integer(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        assert gate.validate_parameter(np.int64(3)) == 3

    def test_definition_width(self):
        gate = PauliEvolutionGate(SparsePauliOp("XZ"), time=0.5)
        assert gate.definition.num_qubits == gate.num_qubits

    def test_sparse_observable_multiterm_num_qubits(self):
        so = SparseObservable.from_list([("XZ", 1.0), ("ZI", 1.0)])
        gate = PauliEvolutionGate(so, time=0.5)
        assert gate.num_qubits == 2

    def test_operator_label_many_qubit_observable(self):
        so = SparseObservable("XZY")
        assert _operator_label(so) == "Y0 Z1 X2"

    def test_gate_in_circuit_roundtrip(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        np.testing.assert_allclose(
            Operator(circuit).data, RXGate(1.0).to_matrix(), atol=1e-10
        )
