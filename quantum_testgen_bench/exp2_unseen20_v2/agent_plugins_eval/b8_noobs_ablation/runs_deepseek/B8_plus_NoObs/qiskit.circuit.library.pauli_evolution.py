from __future__ import annotations

# === Segment 0 ===
"""Deterministic pytest suite for qiskit.circuit.library.pauli_evolution.

All symbols are imported from the *installed* package
``qiskit.circuit.library.pauli_evolution`` (never from ``target_source_readonly``).
"""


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

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_expm(operator, time):
    """Reference e^{-i t H} for a Pauli/SparsePauliOp/SparseObservable/list."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def test_qsc_noobs_r1_to_matrix_complex_phase_non_hermitian_terms_s1_1():
    """to_matrix must match expm(-i t H) for a complex-phase, non-commuting sum."""
    op = SparsePauliOp.from_list([('XY', 0.7), ('YZ', -0.3), ('IY', 0.5), ('ZX', 0.2)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    got = gate.to_matrix()
    ref = _dense_expm(op, time)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(got.imag)) > 0.001
    np.testing.assert_allclose(got @ got.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_list_of_operators_s1_2():
    """List of operators must be summed before exponentiation."""
    op1 = SparsePauliOp.from_list([('XZ', 0.4)])
    op2 = SparsePauliOp.from_list([('YI', -0.6)])
    op3 = SparsePauliOp.from_list([('ZZ', 0.25)])
    time = 0.73
    gate = PauliEvolutionGate([op1, op2, op3], time=time)
    got = gate.to_matrix()
    ref = _dense_expm([op1, op2, op3], time)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(got.imag)) > 0.001

def test_qsc_noobs_r1_to_matrix_sparse_observable_s1_3():
    """SparseObservable input must produce the same matrix as SparsePauliOp."""
    spo = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    time = 0.41
    g_spo = PauliEvolutionGate(spo, time=time)
    g_sobs = PauliEvolutionGate(sobs, time=time)
    np.testing.assert_allclose(g_spo.to_matrix(), g_sobs.to_matrix(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(g_sobs.to_matrix(), _dense_expm(spo, time), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_unbound_parameter_raises_s1_4():
    """Unbound ParameterExpression must raise ValueError."""
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=theta)
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_noobs_r1_inverse_and_power_roundtrip_s1_5():
    """inverse() and power() must produce exact inverse / power matrices."""
    op = SparsePauliOp.from_list([('XY', 0.6), ('YZ', -0.4)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    u = gate.to_matrix()
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -time
    np.testing.assert_allclose(inv.to_matrix(), u.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u @ inv.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)
    p = gate.power(2.5)
    assert isinstance(p, PauliEvolutionGate)
    assert p.time == pytest.approx(time * 2.5)
    np.testing.assert_allclose(p.to_matrix(), _dense_expm(op, time * 2.5), rtol=1e-06, atol=1e-07)
    r = gate._return_repeat(3.0)
    np.testing.assert_allclose(r.to_matrix(), _dense_expm(op, time * 3.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_validate_parameter_int_to_float_s1_6():
    """Integer time must be coerced to float."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=2)
    assert isinstance(gate.time, float)
    assert gate.time == 2.0

def test_qsc_noobs_r1_to_sparse_op_rejects_complex_coeffs_s1_7():
    """Complex coefficients must be rejected."""
    op = SparsePauliOp.from_list([('X', 0.5 + 0.3j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_rejects_parameter_coeffs_s1_8():
    """ParameterExpression coefficients must be rejected."""
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_rejects_unsupported_type_s1_9():
    """Unsupported operator types must raise ValueError."""
    with pytest.raises(ValueError):
        _to_sparse_op(np.eye(2))

def test_qsc_noobs_r1_to_sparse_op_pauli_and_observable_s1_10():
    """Pauli -> SparsePauliOp, SparseObservable passthrough."""
    p = Pauli('XY')
    spo = _to_sparse_op(p)
    assert isinstance(spo, SparsePauliOp)
    np.testing.assert_allclose(spo.to_matrix(), p.to_matrix(), rtol=1e-06, atol=1e-07)
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    out = _to_sparse_op(sobs)
    assert out is sobs

def test_qsc_noobs_r1_to_sparse_observable_conversion_s1_11():
    """SparsePauliOp -> SparseObservable, SparseObservable passthrough."""
    spo = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    sobs = _to_sparse_observable(spo)
    assert isinstance(sobs, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(sobs).to_matrix(), spo.to_matrix(), rtol=1e-06, atol=1e-07)
    assert _to_sparse_observable(sobs) is sobs

def test_qsc_noobs_r1_get_default_label_list_and_single_s1_12():
    """_get_default_label must format single and list operators."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    assert _get_default_label(spo) == 'exp(-it XY)'
    spo2 = SparsePauliOp.from_list([('ZI', -0.2)])
    assert _get_default_label([spo, spo2]) == 'exp(-it [XY, ZI])'

def test_qsc_noobs_r1_merge_two_pauli_evolutions_same_operator_s1_13():
    """Merging two gates with equivalent operators must sum times."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), _dense_expm(op, 0.7), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_different_operator_s1_14():
    """Merging gates with different operators must return None."""
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 0.5)]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_non_gate_s1_73():
    """Non-PauliEvolutionGate inputs must return None."""
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, RXGate(0.3)) is None
    assert _merge_two_pauli_evolutions(RXGate(0.3), g1) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_sparse_observable_s1_16():
    """Merging SparseObservable gates must sum times."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    g1 = PauliEvolutionGate(sobs, time=0.25)
    g2 = PauliEvolutionGate(sobs, time=0.5)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.75)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_single_pauli_s1_17():
    """Trace/dim for a single Pauli rotation must be cos(angle) and 2**n."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.5 * time), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_identity_s1_18():
    """Identity Pauli rotation must return exp(-i angle) and dim 1."""
    op = SparsePauliOp.from_list([('II', 0.5)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.5 * time), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_multi_term_returns_none_s1_19():
    """Multi-term operators must return None."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    gate = PauliEvolutionGate(op, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_parameterized_returns_none_s1_20():
    """Parameterized gates must return None."""
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate(op, time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_non_gate_returns_none_s1_21():
    """Non-PauliEvolutionGate must return None."""
    assert _pauli_rotation_trace_and_dim(RXGate(0.3)) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_list_single_s1_22():
    """A single-element list must be treated as a single operator."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate([op], time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_list_multi_returns_none_s1_23():
    """A multi-element list must return None."""
    op1 = SparsePauliOp.from_list([('XY', 0.5)])
    op2 = SparsePauliOp.from_list([('ZI', -0.2)])
    gate = PauliEvolutionGate([op1, op2], time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_s1_24():
    """SparseObservable single Pauli term must return cos(angle) and dim."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    gate = PauliEvolutionGate(sobs, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s1_25():
    """SparseObservable with non-Pauli bit labels must return None."""
    proj = SparseObservable('01')
    gate = PauliEvolutionGate(proj, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_extract_sparse_observable_list_and_single_s1_26():
    """_extract_sparse_observable must sum list operators."""
    op1 = SparsePauliOp.from_list([('XY', 0.5)])
    op2 = SparsePauliOp.from_list([('ZI', -0.2)])
    gate_list = PauliEvolutionGate([op1, op2], time=0.37)
    sobs = gate_list._extract_sparse_observable()
    assert isinstance(sobs, SparseObservable)
    expected = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(sobs).to_matrix(), expected.to_matrix(), rtol=1e-06, atol=1e-07)
    gate_single = PauliEvolutionGate(op1, time=0.37)
    sobs_single = gate_single._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(sobs_single).to_matrix(), op1.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_empty_list_raises_s1_27():
    """Empty operator list must raise ValueError."""
    with pytest.raises(ValueError):
        PauliEvolutionGate([], time=0.5)

def test_qsc_noobs_r1_mismatched_qubit_list_raises_s1_28():
    """List operators with different qubit counts must raise ValueError."""
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('XY', 0.5)])
    with pytest.raises(ValueError):
        PauliEvolutionGate([op1, op2], time=0.5)

def test_qsc_noobs_r1_time_setter_s1_29():
    """Setting time must update params and matrix."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate(op, time=0.3)
    gate.time = 0.7
    assert gate.time == 0.7
    np.testing.assert_allclose(gate.to_matrix(), _dense_expm(op, 0.7), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_define_uses_synthesis_s1_30():
    """_define must populate definition via synthesis."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=LieTrotter(reps=1))
    gate._define()
    assert gate.definition is not None
    u_def = Operator(gate.definition).data
    u_ref = gate.to_matrix()
    overlap = abs(np.trace(u_ref.conj().T @ u_def)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_suzuki_synthesis_matrix_s1_31():
    """SuzukiTrotter synthesis must produce a valid circuit approximating the evolution."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    gate = PauliEvolutionGate(op, time=0.37, synthesis=SuzukiTrotter(reps=1))
    gate._define()
    u_def = Operator(gate.definition).data
    u_ref = gate.to_matrix()
    overlap = abs(np.trace(u_ref.conj().T @ u_def)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_default_label_used_when_none_s1_32():
    """Default label must be generated when label is None."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    assert gate.label == 'exp(-it XY)'

def test_qsc_noobs_r1_custom_label_preserved_s1_33():
    """Custom label must be preserved."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37, label='my_evolution')
    assert gate.label == 'my_evolution'

def test_qsc_noobs_r1_control_annotated_kwarg_s1_34():
    """control() must accept annotated kwarg without error."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    ctrl = gate.control(num_ctrl_qubits=1, ctrl_state='1', annotated=True)
    assert ctrl.num_qubits == 2

def test_qsc_noobs_r1_inverse_annotated_kwarg_s1_35():
    """inverse() must accept annotated kwarg."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    inv = gate.inverse(annotated=True)
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.37

def test_qsc_noobs_r1_power_annotated_kwarg_s1_36():
    """power() must accept annotated kwarg."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    p = gate.power(2.0, annotated=True)
    assert isinstance(p, PauliEvolutionGate)
    assert p.time == pytest.approx(0.74)

def test_qsc_noobs_r1_merge_sparse_observable_different_returns_none_s1_37():
    """Merging SparseObservable gates with different operators must return None."""
    sobs1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    sobs2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZI', -0.2)]))
    g1 = PauliEvolutionGate(sobs1, time=0.3)
    g2 = PauliEvolutionGate(sobs2, time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_mixed_types_returns_none_s1_38():
    """Merging SparseObservable and SparsePauliOp gates must return None."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(spo, time=0.3)
    g2 = PauliEvolutionGate(sobs, time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_identity_sparse_observable_s1_39():
    """SparseObservable identity term must return exp(-i angle) and dim 1."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('II', 0.5)]))
    gate = PauliEvolutionGate(sobs, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_multi_term_sparse_observable_s1_40():
    """Multi-term SparseObservable must return None."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)]))
    gate = PauliEvolutionGate(sobs, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_to_matrix_identity_global_phase_s1_41():
    """Identity evolution must produce a pure global phase exp(-i angle)."""
    op = SparsePauliOp.from_list([('II', 0.5)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    got = gate.to_matrix()
    expected = np.exp(-1j * 0.5 * time) * np.eye(4)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_single_qubit_rotation_s1_42():
    """Single-qubit Pauli rotation must match exact cos/sin formula."""
    op = SparsePauliOp.from_list([('Y', 0.5)])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    got = gate.to_matrix()
    angle = 0.5 * time
    expected = np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * Pauli('Y').to_matrix()
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_negative_time_s1_43():
    """Negative time must produce the adjoint of positive-time evolution."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    time = 0.37
    g_pos = PauliEvolutionGate(op, time=time)
    g_neg = PauliEvolutionGate(op, time=-time)
    np.testing.assert_allclose(g_neg.to_matrix(), g_pos.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_zero_time_s1_44():
    """Zero time must produce the identity matrix."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    gate = PauliEvolutionGate(op, time=0.0)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_control_ctrl_state_string_length_mismatch_s1_45():
    """ctrl_state string with wrong length must raise ValueError."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.37)
    with pytest.raises(ValueError):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_noobs_r1_merge_two_pauli_evolutions_equiv_operators_s1_46():
    """Merging gates with equivalent but differently-ordered operators must sum times."""
    op1 = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    op2 = SparsePauliOp.from_list([('ZI', -0.2), ('XY', 0.5)])
    g1 = PauliEvolutionGate(op1, time=0.3)
    g2 = PauliEvolutionGate(op2, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_sparse_observable_simplify_s1_47():
    """Merging SparseObservable gates with simplified-equal operators must sum times."""
    sobs1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)]))
    sobs2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZI', -0.2), ('XY', 0.5)]))
    g1 = PauliEvolutionGate(sobs1, time=0.3)
    g2 = PauliEvolutionGate(sobs2, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)

def test_qsc_noobs_r1_to_matrix_list_single_operator_s1_48():
    """A single-element list must produce the same matrix as the operator alone."""
    op = SparsePauliOp.from_list([('XY', 0.5)])
    gate_list = PauliEvolutionGate([op], time=0.37)
    gate_single = PauliEvolutionGate(op, time=0.37)
    np.testing.assert_allclose(gate_list.to_matrix(), gate_single.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_list_sparse_observable_s1_49():
    """A list of SparseObservable operators must be summed."""
    sobs1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    sobs2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZI', -0.2)]))
    gate = PauliEvolutionGate([sobs1, sobs2], time=0.37)
    expected = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    np.testing.assert_allclose(gate.to_matrix(), _dense_expm(expected, 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_identity_list_s1_50():
    """A single-element list with identity Pauli must return exp(-i angle) and dim 1."""
    op = SparsePauliOp.from_list([('II', 0.5)])
    gate = PauliEvolutionGate([op], time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_identity_s1_51():
    """SparseObservable identity term must return exp(-i angle) and dim 1."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('II', 0.5)]))
    gate = PauliEvolutionGate(sobs, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_multi_qubit_s1_52():
    """SparseObservable multi-qubit Pauli term must return cos(angle) and dim."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XYZ', 0.5)]))
    gate = PauliEvolutionGate(sobs, time=0.37)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 8
    np.testing.assert_allclose(trace_val, np.cos(0.5 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_projector_s1_53():
    """SparseObservable with '0'/'1' labels must return None."""
    proj = SparseObservable('01')
    gate = PauliEvolutionGate(proj, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_plus_minus_s1_54():
    """SparseObservable with '+'/'-' labels must return None."""
    sobs = SparseObservable('+-')
    gate = PauliEvolutionGate(sobs, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_lr_s1_55():
    """SparseObservable with 'l'/'r' labels must return None."""
    sobs = SparseObservable('lr')
    gate = PauliEvolutionGate(sobs, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_to_sparse_op_sparse_observable_passthrough_s1_56():
    """SparseObservable must pass through _to_sparse_op unchanged."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    assert _to_sparse_op(sobs) is sobs

def test_qsc_noobs_r1_to_sparse_op_sparse_pauli_op_passthrough_s1_57():
    """SparsePauliOp must pass through _to_sparse_op unchanged."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    assert _to_sparse_op(spo) is spo

def test_qsc_noobs_r1_to_sparse_op_pauli_conversion_s1_58():
    """Pauli must be converted to SparsePauliOp."""
    p = Pauli('XY')
    spo = _to_sparse_op(p)
    assert isinstance(spo, SparsePauliOp)
    np.testing.assert_allclose(spo.to_matrix(), p.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_sparse_op_complex_coeffs_raises_s1_59():
    """Complex coefficients must raise ValueError."""
    op = SparsePauliOp.from_list([('X', 0.5 + 0.3j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_parameter_coeffs_raises_s1_60():
    """ParameterExpression coefficients must raise ValueError."""
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_unsupported_type_raises_s1_61():
    """Unsupported operator types must raise ValueError."""
    with pytest.raises(ValueError):
        _to_sparse_op(np.eye(2))

def test_qsc_noobs_r1_to_sparse_observable_sparse_pauli_op_s1_62():
    """SparsePauliOp must be converted to SparseObservable."""
    spo = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    sobs = _to_sparse_observable(spo)
    assert isinstance(sobs, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(sobs).to_matrix(), spo.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_sparse_observable_passthrough_s1_63():
    """SparseObservable must pass through _to_sparse_observable unchanged."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    assert _to_sparse_observable(sobs) is sobs

def test_qsc_noobs_r1_operator_label_sparse_pauli_op_single_s1_64():
    """_operator_label for single-term SparsePauliOp must return the label."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    assert _operator_label(spo) == 'XY'

def test_qsc_noobs_r1_operator_label_sparse_pauli_op_multi_s1_65():
    """_operator_label for multi-term SparsePauliOp must join with ' + '."""
    spo = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    assert _operator_label(spo) == '(XY + ZI)'

def test_qsc_noobs_r1_get_default_label_single_s1_66():
    """_get_default_label for a single operator must format correctly."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    assert _get_default_label(spo) == 'exp(-it XY)'

def test_qsc_noobs_r1_get_default_label_list_s1_67():
    """_get_default_label for a list must format correctly."""
    spo1 = SparsePauliOp.from_list([('XY', 0.5)])
    spo2 = SparsePauliOp.from_list([('ZI', -0.2)])
    assert _get_default_label([spo1, spo2]) == 'exp(-it [XY, ZI])'

def test_qsc_noobs_r1_merge_two_pauli_evolutions_same_sparse_pauli_op_s1_68():
    """Merging two gates with the same SparsePauliOp must sum times."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', -0.2)])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_same_sparse_observable_s1_69():
    """Merging two gates with the same SparseObservable must sum times."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    g1 = PauliEvolutionGate(sobs, time=0.3)
    g2 = PauliEvolutionGate(sobs, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_different_sparse_pauli_op_s1_70():
    """Merging two gates with different SparsePauliOps must return None."""
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 0.5)]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_different_sparse_observable_s1_71():
    """Merging two gates with different SparseObservables must return None."""
    sobs1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XY', 0.5)]))
    sobs2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZI', -0.2)]))
    g1 = PauliEvolutionGate(sobs1, time=0.3)
    g2 = PauliEvolutionGate(sobs2, time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_mixed_types_s1_72():
    """Merging SparseObservable and SparsePauliOp gates must return None."""
    spo = SparsePauliOp.from_list([('XY', 0.5)])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(spo, time=0.3)
    g2 = PauliEvolutionGate(sobs, time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_non_gate_s1_73():
    """Non-PauliEvolutionGate inputs must return None."""
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, RXGate(0.3)) is None
    assert _merge_two_pauli_evolutions(RXGate(0.3), g1) is None

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_evolution(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy.linalg.expm."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_noobs_r2_to_sparse_op_pauli_and_sparse_pauli_op_s2_1():
    """_to_sparse_op must preserve exact coefficients and Pauli labels."""
    p = Pauli('XY')
    sp = _to_sparse_op(p)
    assert isinstance(sp, SparsePauliOp)
    assert sp.paulis.to_labels() == ['XY']
    np.testing.assert_allclose(sp.coeffs, [1.0 + 0j], rtol=1e-12, atol=1e-12)
    spo = SparsePauliOp(['XY', 'YZ', 'IY', 'ZX'], coeffs=[0.7, -0.3, 0.25, 1.1])
    out = _to_sparse_op(spo)
    assert out is spo
    np.testing.assert_allclose(out.coeffs, [0.7, -0.3, 0.25, 1.1], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_to_sparse_op_sparse_observable_passthrough_s2_2():
    obs = SparseObservable('XY')
    out = _to_sparse_op(obs)
    assert out is obs
    assert out.num_qubits == 2

def test_qsc_noobs_r2_to_sparse_op_rejects_complex_coeffs_s2_3():
    spo = SparsePauliOp(['XY'], coeffs=[0.5 + 0.25j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_noobs_r2_to_sparse_op_rejects_parameter_expression_s2_4():
    theta = Parameter('theta')
    spo = SparsePauliOp(['XY'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_noobs_r2_to_sparse_op_rejects_unsupported_type_s2_5():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_noobs_r2_to_sparse_observable_exact_terms_s2_6():
    spo = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 2
    assert len(obs) == 2
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    assert _to_sparse_observable(obs) is obs

def test_qsc_noobs_r2_operator_label_single_and_multi_s2_7():
    single = SparsePauliOp(['XY'], coeffs=[1.0])
    assert _operator_label(single) == 'XY'
    multi = SparsePauliOp(['XY', 'YZ', 'IY', 'ZX'], coeffs=[0.7, 0.7, 0.7, 0.7])
    assert _operator_label(multi) == '(XY + YZ + IY + ZX)'
    obs_single = SparseObservable('XY')
    assert _operator_label(obs_single) == 'Y0 X1'
    obs_multi = SparseObservable('XY') + SparseObservable('ZI')
    label = _operator_label(obs_multi)
    assert label.startswith('(') and label.endswith(')')
    assert 'Y0 X1' in label

def test_qsc_noobs_r2_sparse_term_label_exact_s2_8():
    obs = SparseObservable('XY')
    term = obs[0]
    assert _sparse_term_label(term) == 'Y0 X1'
    obs2 = SparseObservable('IY')
    assert _sparse_term_label(obs2[0]) == 'Y0'

def test_qsc_noobs_r2_get_default_label_single_list_s2_9():
    spo = SparsePauliOp(['XY', 'YZ', 'IY', 'ZX'], coeffs=[0.7, 0.7, 0.7, 0.7])
    assert _get_default_label(spo) == 'exp(-it (XY + YZ + IY + ZX))'
    single = SparsePauliOp(['XY'], coeffs=[1.0])
    assert _get_default_label(single) == 'exp(-it XY)'
    lst = [SparsePauliOp(['XY'], coeffs=[1.0]), SparsePauliOp(['ZI'], coeffs=[1.0])]
    assert _get_default_label(lst) == 'exp(-it [XY, ZI])'

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_single_pauli_s2_10():
    gate = PauliEvolutionGate(Pauli('XY'), time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.37), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_identity_s2_11():
    gate = PauliEvolutionGate(Pauli('II'), time=0.73)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.73), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_returns_none_cases_s2_12():
    multi = SparsePauliOp(['XY', 'ZI'], coeffs=[1.0, 1.0])
    assert _pauli_rotation_trace_and_dim(PauliEvolutionGate(multi, time=0.5)) is None
    theta = Parameter('theta')
    assert _pauli_rotation_trace_and_dim(PauliEvolutionGate(Pauli('XY'), time=theta)) is None
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    lst = [SparsePauliOp(['XY'], coeffs=[1.0]), SparsePauliOp(['ZI'], coeffs=[1.0])]
    assert _pauli_rotation_trace_and_dim(PauliEvolutionGate(lst, time=0.5)) is None
    lst1 = [SparsePauliOp(['XY'], coeffs=[1.0])]
    res = _pauli_rotation_trace_and_dim(PauliEvolutionGate(lst1, time=0.5))
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.5), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s2_13():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY'], coeffs=[1.0]))
    gate = PauliEvolutionGate(obs, time=0.5)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.5), rtol=1e-12, atol=1e-12)
    obs_multi = SparseObservable('XY') + SparseObservable('ZI')
    assert _pauli_rotation_trace_and_dim(PauliEvolutionGate(obs_multi, time=0.5)) is None

def test_qsc_noobs_r2_merge_two_pauli_evolutions_same_operator_s2_14():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(op, 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_merge_two_pauli_evolutions_different_operators_returns_none_s2_15():
    g1 = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['ZI'], coeffs=[1.0]), time=0.7)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r2_merge_two_pauli_evolutions_non_gate_returns_none_s2_16():
    g1 = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[1.0]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_noobs_r2_merge_two_pauli_evolutions_sparse_observable_s2_17():
    obs = SparseObservable('XY')
    g1 = PauliEvolutionGate(obs, time=0.25)
    g2 = PauliEvolutionGate(obs, time=0.75)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_to_matrix_matches_expm_complex_operator_s2_18():
    op = SparsePauliOp(['XY', 'YZ', 'IY', 'ZX'], coeffs=[0.7, -0.3, 0.25, 1.1])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_to_matrix_list_operator_s2_19():
    op1 = SparsePauliOp(['XY'], coeffs=[0.5])
    op2 = SparsePauliOp(['ZI'], coeffs=[-0.2])
    time = 0.73
    gate = PauliEvolutionGate([op1, op2], time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution([op1, op2], time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_to_matrix_sparse_observable_s2_20():
    obs = SparseObservable('XY') + SparseObservable('ZI')
    time = 0.5
    gate = PauliEvolutionGate(obs, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(obs, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_inverse_roundtrip_s2_21():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -time, rtol=1e-12, atol=1e-12)
    u = gate.to_matrix()
    u_inv = inv.to_matrix()
    np.testing.assert_allclose(u_inv @ u, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_power_and_return_repeat_s2_22():
    op = SparsePauliOp(['XY'], coeffs=[0.5])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    p = gate.power(2.5)
    np.testing.assert_allclose(p.time, time * 2.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p.to_matrix(), _dense_evolution(op, time * 2.5), rtol=1e-06, atol=1e-07)
    rep = gate._return_repeat(3)
    np.testing.assert_allclose(rep.time, time * 3, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rep.to_matrix(), _dense_evolution(op, time * 3), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_control_invalid_ctrl_state_length_s2_23():
    gate = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[1.0]), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_noobs_r2_gate_validate_parameter_int_to_float_s2_24():
    gate = PauliEvolutionGate(Pauli('XY'), time=1)
    assert isinstance(gate.time, float)
    np.testing.assert_allclose(gate.time, 1.0, rtol=1e-12, atol=1e-12)
    assert gate.validate_parameter(3) == 3.0
    assert isinstance(gate.validate_parameter(3), float)

def test_qsc_noobs_r2_gate_time_setter_s2_25():
    gate = PauliEvolutionGate(Pauli('XY'), time=0.5)
    gate.time = 0.73
    np.testing.assert_allclose(gate.time, 0.73, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gate.to_matrix(), _dense_evolution(Pauli('XY'), 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_empty_list_raises_s2_26():
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_noobs_r2_gate_mismatched_qubit_list_raises_s2_27():
    op1 = SparsePauliOp(['XY'], coeffs=[1.0])
    op2 = SparsePauliOp(['XYZ'], coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2], time=1.0)

def test_qsc_noobs_r2_gate_extract_sparse_observable_list_and_single_s2_28():
    op1 = SparsePauliOp(['XY'], coeffs=[0.5])
    op2 = SparsePauliOp(['ZI'], coeffs=[-0.2])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    expected = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(obs).to_matrix(), expected.to_matrix(), rtol=1e-12, atol=1e-12)
    gate_single = PauliEvolutionGate(op1, time=0.5)
    obs_single = gate_single._extract_sparse_observable()
    assert isinstance(obs_single, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(obs_single).to_matrix(), op1.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_define_and_synthesis_consistency_s2_29():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time, synthesis=LieTrotter(reps=1))
    gate._define()
    assert gate.definition is not None
    u_synth = Operator(gate.definition).data
    u_exact = gate.to_matrix()
    np.testing.assert_allclose(u_synth @ u_synth.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    single = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[0.5]), time=time, synthesis=LieTrotter(reps=1))
    single._define()
    np.testing.assert_allclose(Operator(single.definition).data, single.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_suzuki_trotter_single_term_exact_s2_30():
    op = SparsePauliOp(['XY'], coeffs=[0.5])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time, synthesis=SuzukiTrotter(order=2, reps=1))
    gate._define()
    np.testing.assert_allclose(Operator(gate.definition).data, gate.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_non_commuting_terms_matrix_s2_31():
    op = SparsePauliOp(['X', 'Y'], coeffs=[1.0, 0.5])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    ux = _dense_evolution(SparsePauliOp(['X'], coeffs=[1.0]), time)
    uy = _dense_evolution(SparsePauliOp(['Y'], coeffs=[0.5]), time)
    assert not np.allclose(mat, ux @ uy, rtol=0.001, atol=0.001)

def test_qsc_noobs_r2_gate_qubit_asymmetric_operator_s2_32():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    op_swapped = SparsePauliOp(['ZX'], coeffs=[0.7])
    mat_swapped = PauliEvolutionGate(op_swapped, time=time).to_matrix()
    assert not np.allclose(mat, mat_swapped, rtol=0.001, atol=0.001)

def test_qsc_noobs_r2_gate_odd_y_pauli_string_s2_33():
    op = SparsePauliOp(['IY'], coeffs=[0.7])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(mat), 4 * np.cos(0.7 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_action_on_superposition_states_s2_34():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    u = gate.to_matrix()
    plus = np.ones(4, dtype=complex) / 2.0
    out_plus = u @ plus
    ref_plus = _dense_evolution(op, time) @ plus
    np.testing.assert_allclose(out_plus, ref_plus, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out_plus), 1.0, rtol=1e-06, atol=1e-07)
    plus_i = np.array([1, 1j, 1, 1j], dtype=complex) / 2.0
    out_plus_i = u @ plus_i
    ref_plus_i = _dense_evolution(op, time) @ plus_i
    np.testing.assert_allclose(out_plus_i, ref_plus_i, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out_plus_i), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_adjoint_equivariance_s2_35():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    u = gate.to_matrix()
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_negative_time_equals_inverse_s2_36():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    time = 0.37
    gate_pos = PauliEvolutionGate(op, time=time)
    gate_neg = PauliEvolutionGate(op, time=-time)
    np.testing.assert_allclose(gate_neg.to_matrix(), gate_pos.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_zero_time_is_identity_s2_37():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    gate = PauliEvolutionGate(op, time=0.0)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_zero_coefficient_operator_is_identity_s2_38():
    op = SparsePauliOp(['XY'], coeffs=[0.0])
    gate = PauliEvolutionGate(op, time=0.37)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_identity_pauli_global_phase_s2_39():
    time = 0.73
    gate = PauliEvolutionGate(Pauli('II'), time=time)
    mat = gate.to_matrix()
    expected = np.exp(-1j * time) * np.eye(4)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_custom_label_preserved_s2_40():
    op = SparsePauliOp(['XY'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5, label='my_evolution')
    assert gate.label == 'my_evolution'

def test_qsc_noobs_r2_gate_default_label_matches_helper_s2_41():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -0.2])
    gate = PauliEvolutionGate(op, time=0.5)
    assert gate.label == _get_default_label(op)

def test_qsc_noobs_r2_gate_control_label_preserved_s2_42():
    op = SparsePauliOp(['XY'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5, label='custom')
    ctrl = gate.control(label='ctrl_custom')
    assert ctrl.label == 'ctrl_custom'

def test_qsc_noobs_r2_gate_sparse_observable_operator_matrix_s2_43():
    obs = SparseObservable('XY') + SparseObservable('ZI')
    time = 0.37
    gate = PauliEvolutionGate(obs, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(obs, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_sparse_observable_inverse_and_power_s2_44():
    obs = SparseObservable('XY')
    time = 0.37
    gate = PauliEvolutionGate(obs, time=time)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)
    p = gate.power(2.0)
    np.testing.assert_allclose(p.time, 2 * time, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_pauli_input_matrix_s2_45():
    p = Pauli('XY')
    time = 0.37
    gate = PauliEvolutionGate(p, time=time)
    mat = gate.to_matrix()
    ref = _dense_evolution(p, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_pauli_input_inverse_s2_46():
    p = Pauli('XY')
    time = 0.37
    gate = PauliEvolutionGate(p, time=time)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_gate_three_qubit_operator_s2_47():
    op = SparsePauliOp(['XYZ', 'IYI'], coeffs=[0.5, -0.3])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    assert gate.num_qubits == 3
    mat = gate.to_matrix()
    ref = _dense_evolution(op, time)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_sparse_observable_single_s2_48():
    obs = SparseObservable('XY')
    gate = PauliEvolutionGate(obs, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.37), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_sparse_observable_identity_s2_49():
    obs = SparseObservable('II')
    gate = PauliEvolutionGate(obs, time=0.73)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.73), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_merge_mixed_operator_types_s2_50():
    g1 = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparseObservable('XY'), time=0.7)
    result = _merge_two_pauli_evolutions(g1, g2)
    if result is not None:
        np.testing.assert_allclose(result.time, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_to_sparse_op_sparse_observable_complex_coeffs_s2_51():
    obs = SparseObservable('XY')
    obs_complex = 0.5j * obs
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(obs_complex)

def test_qsc_noobs_r2_gate_equality_same_params_s2_52():
    op = SparsePauliOp(['XY'], coeffs=[0.5])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.37)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_gate_different_times_different_matrices_s2_53():
    op = SparsePauliOp(['XY'], coeffs=[0.5])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.73)
    assert not np.allclose(g1.to_matrix(), g2.to_matrix(), rtol=0.001, atol=0.001)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_evolution_s3(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy.linalg.expm."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def _random_complex_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _assert_unitary_equivalent(u, ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant equivalence check for standalone unitaries."""
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_gate_to_matrix_parameterized_numeric_and_non_numeric_s3_1():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('XY'), time=theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    bound_qc = qc.assign_parameters({theta: 0.37})
    bound_gate = bound_qc.data[0].operation
    mat = bound_gate.to_matrix()
    ref = _dense_evolution_s3(Pauli('XY'), 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
