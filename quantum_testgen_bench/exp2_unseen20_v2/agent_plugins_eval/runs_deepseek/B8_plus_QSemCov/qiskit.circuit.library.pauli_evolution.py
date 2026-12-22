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
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _operator_label, _pauli_rotation_trace_and_dim, _sparse_term_label, _to_sparse_observable, _to_sparse_op
from qiskit.quantum_info import Operator, Pauli, SparseObservable, SparsePauliOp
from qiskit.synthesis.evolution import LieTrotter, SuzukiTrotter

def _dense_expm(H: np.ndarray, t: float) -> np.ndarray:
    return scipy.linalg.expm(-1j * t * H)

def _random_density_matrix(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _controlled_reference(U: np.ndarray, num_ctrl: int, ctrl_state: str) -> np.ndarray:
    """Build reference controlled-U matrix for Qiskit little-endian ordering.

    Control qubits are the first ``num_ctrl`` qubits (q0..q_{num_ctrl-1}),
    target qubits follow. ``ctrl_state`` is a string of length ``num_ctrl``
    where the leftmost character corresponds to the highest-index control
    qubit (matching Qiskit's ``ctrl_state`` convention).
    """
    n_ctrl = num_ctrl
    n_tgt = int(np.log2(U.shape[0]))
    total = n_ctrl + n_tgt
    dim = 1 << total
    ref = np.zeros((dim, dim), dtype=complex)
    ctrl_bits = [int(c) for c in ctrl_state[::-1]]
    for idx in range(dim):
        ctrl_vals = [idx >> i & 1 for i in range(n_ctrl)]
        tgt_idx = idx >> n_ctrl
        if ctrl_vals == ctrl_bits:
            for tgt2 in range(1 << n_tgt):
                src = tgt_idx << n_ctrl | sum((ctrl_vals[i] << i for i in range(n_ctrl)))
                dst = tgt2 << n_ctrl | sum((ctrl_vals[i] << i for i in range(n_ctrl)))
                ref[dst, src] = U[tgt2, tgt_idx]
        else:
            ref[idx, idx] = 1.0
    return ref

def test_qsc_r1_to_sparse_op_pauli_and_sparse_pauli_op_s1_1():
    p = Pauli('XZ')
    sp = _to_sparse_op(p)
    assert isinstance(sp, SparsePauliOp)
    np.testing.assert_allclose(sp.to_matrix(), p.to_matrix(), rtol=1e-12, atol=1e-12)
    spo = SparsePauliOp.from_list([('XY', 0.5), ('ZZ', -1.25)])
    out = _to_sparse_op(spo)
    assert out is spo
    so = SparseObservable.from_sparse_pauli_op(spo)
    out2 = _to_sparse_op(so)
    assert out2 is so

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s1_2():
    spo = SparsePauliOp.from_list([('X', 1.0 + 2j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('Z', 0.5 - 0.25j)]))
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(so)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s1_3():
    theta = Parameter('theta')
    spo = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s1_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r1_get_default_label_list_and_single_s1_5():
    spo = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _get_default_label(spo) == 'exp(-it XZ)'
    spo2 = SparsePauliOp.from_list([('XZ', 1.0), ('IY', 0.5)])
    assert _get_default_label(spo2) == 'exp(-it (XZ + IY))'
    lst = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    assert _get_default_label(lst) == 'exp(-it [X, Z])'

def test_qsc_r1_pauli_evolution_to_matrix_matches_expm_s1_6():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3), ('ZZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    ref = _dense_expm(H.to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_to_matrix_list_operator_s1_7():
    H1 = SparsePauliOp.from_list([('X', 0.5)])
    H2 = SparsePauliOp.from_list([('Z', 0.25)])
    t = 0.73
    gate = PauliEvolutionGate([H1, H2], time=t)
    mat = gate.to_matrix()
    ref = _dense_expm((H1 + H2).to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_inverse_flips_time_and_matrix_s1_8():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_power_scales_time_s1_9():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    p = gate.power(2.5)
    assert isinstance(p, PauliEvolutionGate)
    assert p.time == pytest.approx(t * 2.5)
    np.testing.assert_allclose(p.to_matrix(), _dense_expm(H.to_matrix(), t * 2.5), rtol=1e-10, atol=1e-10)
    rep = gate._return_repeat(3.0)
    assert rep.time == pytest.approx(t * 3.0)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_and_error_s1_10():
    H = SparsePauliOp.from_list([('Z', 0.5)])
    gate = PauliEvolutionGate(H, time=0.4)
    ctrl = gate.control(2, ctrl_state='01')
    assert ctrl.num_qubits == 3
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.4)
    ref = _controlled_reference(U, 2, '01')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='1')

def test_qsc_r1_pauli_evolution_validate_parameter_int_to_float_s1_11():
    H = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(H, time=2)
    assert isinstance(gate.time, float)
    assert gate.time == 2.0

def test_qsc_r1_pauli_evolution_empty_list_raises_s1_12():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r1_pauli_evolution_mismatched_qubits_raises_s1_13():
    H1 = SparsePauliOp.from_list([('X', 1.0)])
    H2 = SparsePauliOp.from_list([('XZ', 1.0)])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([H1, H2])

def test_qsc_r1_pauli_evolution_define_uses_synthesis_s1_14():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    gate = PauliEvolutionGate(H, time=0.37, synthesis=LieTrotter(reps=2))
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    assert gate.definition is not None
    U = Operator(qc).data
    ref = _dense_expm(H.to_matrix(), 0.37)
    overlap = abs(np.trace(ref.conj().T @ U)) / U.shape[0]
    assert overlap > 0.9

def test_qsc_r1_pauli_evolution_suzuki_synthesis_s1_15():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    gate = PauliEvolutionGate(H, time=0.37, synthesis=SuzukiTrotter(order=2, reps=2))
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    U = Operator(qc).data
    ref = _dense_expm(H.to_matrix(), 0.37)
    overlap = abs(np.trace(ref.conj().T @ U)) / U.shape[0]
    assert overlap > 0.95

def test_qsc_r1_merge_two_pauli_evolutions_sparse_pauli_op_s1_16():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    g1 = PauliEvolutionGate(H, time=0.2)
    g2 = PauliEvolutionGate(H, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.5)
    np.testing.assert_allclose(merged.to_matrix(), _dense_expm(H.to_matrix(), 0.5), rtol=1e-10, atol=1e-10)

def test_qsc_r1_merge_two_pauli_evolutions_sparse_observable_s1_17():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)]))
    g1 = PauliEvolutionGate(so, time=0.2)
    g2 = PauliEvolutionGate(so, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.5)

def test_qsc_r1_merge_two_pauli_evolutions_non_matching_returns_none_s1_18():
    H1 = SparsePauliOp.from_list([('X', 0.7)])
    H2 = SparsePauliOp.from_list([('Z', 0.7)])
    g1 = PauliEvolutionGate(H1, time=0.2)
    g2 = PauliEvolutionGate(H2, time=0.3)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s1_19():
    H = SparsePauliOp.from_list([('X', 0.7)])
    g1 = PauliEvolutionGate(H, time=0.2)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r1_merge_two_pauli_evolutions_mixed_types_s1_20():
    H = SparsePauliOp.from_list([('X', 0.7)])
    so = SparseObservable.from_sparse_pauli_op(H)
    g1 = PauliEvolutionGate(H, time=0.2)
    g2 = PauliEvolutionGate(so, time=0.3)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s1_21():
    H = SparsePauliOp.from_list([('XZ', 0.7)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    assert trace_val == pytest.approx(np.cos(0.7 * t), rel=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_pauli_s1_22():
    H = SparsePauliOp.from_list([('II', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    assert trace_val == pytest.approx(np.exp(-1j * 0.5 * t), rel=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s1_23():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.7)]))
    t = 0.37
    gate = PauliEvolutionGate(so, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    assert trace_val == pytest.approx(np.cos(0.7 * t), rel=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_identity_s1_24():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('II', 0.5)]))
    t = 0.37
    gate = PauliEvolutionGate(so, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    assert trace_val == pytest.approx(np.exp(-1j * 0.5 * t), rel=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s1_25():
    so = SparseObservable('0')
    gate = PauliEvolutionGate(so, time=0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_multi_term_returns_none_s1_26():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    gate = PauliEvolutionGate(H, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_parameterized_returns_none_s1_27():
    theta = Parameter('theta')
    H = SparsePauliOp.from_list([('X', 0.7)])
    gate = PauliEvolutionGate(H, time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_s1_28():
    H = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate([H], time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    assert trace_val == pytest.approx(np.cos(0.7 * 0.37), rel=1e-10)

def test_qsc_r1_pauli_rotation_trace_and_dim_list_multi_returns_none_s1_29():
    H1 = SparsePauliOp.from_list([('X', 0.7)])
    H2 = SparsePauliOp.from_list([('Z', 0.3)])
    gate = PauliEvolutionGate([H1, H2], time=0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_non_gate_returns_none_s1_30():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r1_pauli_evolution_complex_phase_statevector_evolution_s1_31():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    H = SparsePauliOp.from_list([('X', 0.7), ('Z', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    U = gate.to_matrix()
    evolved = U @ psi
    ref = _dense_expm(H.to_matrix(), t) @ psi
    np.testing.assert_allclose(evolved, ref, rtol=1e-10, atol=1e-10)
    assert np.linalg.norm(evolved) == pytest.approx(1.0, rel=1e-10)

def test_qsc_r1_pauli_evolution_density_matrix_covariance_s1_32():
    rho = _random_density_matrix(4, seed=42)
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3), ('ZZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    U = gate.to_matrix()
    evolved = U @ rho @ U.conj().T
    ref = _dense_expm(H.to_matrix(), t) @ rho @ _dense_expm(H.to_matrix(), t).conj().T
    np.testing.assert_allclose(evolved, ref, rtol=1e-10, atol=1e-10)
    assert np.trace(evolved) == pytest.approx(1.0, rel=1e-10)

def test_qsc_r1_pauli_evolution_adjoint_equivariance_s1_33():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_roundtrip_inverse_s1_34():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    inv = gate.inverse()
    prod = inv.to_matrix() @ gate.to_matrix()
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_odd_y_pauli_string_s1_35():
    H = SparsePauliOp.from_list([('IY', 0.7), ('XYX', 0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    ref = _dense_expm(H.to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_non_commuting_terms_s1_36():
    H = SparsePauliOp.from_list([('X', 0.7), ('Y', 0.5), ('Z', 0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    ref = _dense_expm(H.to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_time_setter_s1_37():
    H = SparsePauliOp.from_list([('X', 0.7)])
    gate = PauliEvolutionGate(H, time=0.2)
    gate.time = 0.5
    assert gate.time == 0.5
    np.testing.assert_allclose(gate.to_matrix(), _dense_expm(H.to_matrix(), 0.5), rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_default_label_s1_38():
    H = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(H, time=0.37)
    assert gate.label == 'exp(-it XZ)'
    gate2 = PauliEvolutionGate(H, time=0.37, label='custom')
    assert gate2.label == 'custom'

def test_qsc_r1_pauli_evolution_operator_attribute_preserved_s1_39():
    H = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(H, time=0.37)
    assert gate.operator is H
    so = SparseObservable.from_sparse_pauli_op(H)
    gate2 = PauliEvolutionGate(so, time=0.37)
    assert gate2.operator is so

def test_qsc_r1_pauli_evolution_synthesis_attribute_s1_40():
    H = SparsePauliOp.from_list([('XZ', 0.7)])
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(H, time=0.37, synthesis=synth)
    assert gate.synthesis is synth
    gate2 = PauliEvolutionGate(H, time=0.37)
    assert isinstance(gate2.synthesis, LieTrotter)

def test_qsc_r1_pauli_evolution_control_preserves_synthesis_s1_41():
    H = SparsePauliOp.from_list([('X', 0.7)])
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(H, time=0.37, synthesis=synth)
    ctrl = gate.control(1)
    assert ctrl.synthesis is synth

def test_qsc_r1_pauli_evolution_inverse_preserves_synthesis_s1_42():
    H = SparsePauliOp.from_list([('X', 0.7)])
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(H, time=0.37, synthesis=synth)
    inv = gate.inverse()
    assert inv.synthesis is synth

def test_qsc_r1_pauli_evolution_power_preserves_synthesis_s1_43():
    H = SparsePauliOp.from_list([('X', 0.7)])
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(H, time=0.37, synthesis=synth)
    p = gate.power(2.0)
    assert p.synthesis is synth

def test_qsc_r1_pauli_evolution_control_ctrl_state_int_s1_44():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(2, ctrl_state=1)
    assert ctrl.num_qubits == 3
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 2, '01')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_annotated_arg_s1_45():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(1, annotated=True)
    assert isinstance(ctrl, PauliEvolutionGate)

def test_qsc_r1_pauli_evolution_inverse_annotated_arg_s1_46():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    inv = gate.inverse(annotated=True)
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.37

def test_qsc_r1_pauli_evolution_power_annotated_arg_s1_47():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    p = gate.power(2.0, annotated=True)
    assert isinstance(p, PauliEvolutionGate)
    assert p.time == pytest.approx(0.74)

def test_qsc_r1_pauli_evolution_three_qubit_odd_y_s1_48():
    H = SparsePauliOp.from_list([('XYX', 0.7), ('IYI', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    ref = _dense_expm(H.to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_negative_time_s1_49():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    t = -0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    ref = _dense_expm(H.to_matrix(), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_zero_time_s1_50():
    H = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    gate = PauliEvolutionGate(H, time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(4), rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_complex_phase_observable_s1_51():
    H = SparsePauliOp.from_list([('Z', 1.0)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    expected = np.diag([np.exp(-1j * t), np.exp(1j * t)])
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-10)
    assert abs(mat[0, 0].imag) > 0.1
    assert abs(mat[1, 1].imag) > 0.1

def test_qsc_r1_pauli_evolution_identity_phase_s1_52():
    H = SparsePauliOp.from_list([('II', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(H, time=t)
    mat = gate.to_matrix()
    expected = np.exp(-1j * 0.5 * t) * np.eye(4)
    np.testing.assert_allclose(mat, expected, rtol=1e-10, atol=1e-10)
    assert abs(mat[0, 0].imag) > 0.05

def test_qsc_r1_pauli_evolution_operator_equivalence_merge_s1_53():
    H1 = SparsePauliOp.from_list([('XZ', 0.7), ('IY', -0.3)])
    H2 = SparsePauliOp.from_list([('IY', -0.3), ('XZ', 0.7)])
    g1 = PauliEvolutionGate(H1, time=0.2)
    g2 = PauliEvolutionGate(H2, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.5)

def test_qsc_r1_pauli_evolution_sparse_observable_simplify_merge_s1_54():
    so1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 0.5), ('X', 0.5)]))
    so2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    g1 = PauliEvolutionGate(so1, time=0.2)
    g2 = PauliEvolutionGate(so2, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.5)

def test_qsc_r1_pauli_evolution_control_ctrl_state_two_qubit_string_s1_55():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(2, ctrl_state='10')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 2, '10')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_length_error_s1_56():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(3, ctrl_state='10')

def test_qsc_r1_pauli_evolution_control_ctrl_state_int_zero_s1_57():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(2, ctrl_state=0)
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 2, '00')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_int_max_s1_58():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(2, ctrl_state=3)
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 2, '11')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_int_leading_zeros_s1_59():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state=1)
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '001')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_leading_zeros_s1_60():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='001')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '001')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_100_s1_61():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='100')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '100')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_010_s1_62():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='010')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '010')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_011_s1_63():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='011')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '011')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_101_s1_64():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='101')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '101')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_110_s1_65():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='110')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '110')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_111_s1_66():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='111')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '111')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_evolution_control_ctrl_state_string_000_s1_67():
    H = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(H, time=0.37)
    ctrl = gate.control(3, ctrl_state='000')
    mat = ctrl.to_matrix()
    U = _dense_expm(H.to_matrix(), 0.37)
    ref = _controlled_reference(U, 3, '000')
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-10)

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

def _dense_expm_s2(operator, time):
    """Reference dense matrix exponential exp(-i t H) for a Pauli-based operator."""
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

def test_qsc_r2_to_sparse_op_pauli_and_sparse_pauli_op_s2_1():
    p = Pauli('XZ')
    res = _to_sparse_op(p)
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.to_matrix(), p.to_matrix(), rtol=1e-09, atol=1e-12)
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    res2 = _to_sparse_op(spo)
    assert res2 is spo
    np.testing.assert_allclose(res2.to_matrix(), spo.to_matrix(), rtol=1e-09, atol=1e-12)

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s2_2():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)
    obs = SparseObservable('XZ') * (1.0 + 0.5j)
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(obs)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s2_3():
    theta = Parameter('theta')
    spo = SparsePauliOp(['XZ'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s2_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_observable_passthrough_s2_5():
    obs = SparseObservable('XZ')
    assert _to_sparse_observable(obs) is obs

def test_qsc_r2_operator_label_single_and_multi_sparse_pauli_op_s2_6():
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    assert _operator_label(multi) == '(XZ + IY)'

def test_qsc_r2_operator_label_sparse_observable_single_and_multi_s2_7():
    single = SparseObservable('XZ')
    assert _operator_label(single) == 'Z0 X1'
    multi = SparseObservable('XZ') + 0.5 * SparseObservable('IY')
    label = _operator_label(multi)
    assert label.startswith('(') and label.endswith(')')
    assert 'Z0 X1' in label
    assert 'Y0' in label

def test_qsc_r2_sparse_term_label_exact_s2_8():
    obs = SparseObservable('XZ')
    term = obs[0]
    assert _sparse_term_label(term) == 'Z0 X1'

def test_qsc_r2_get_default_label_single_and_list_s2_9():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(spo) == 'exp(-it XZ)'
    multi = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    assert _get_default_label(multi) == 'exp(-it (XZ + IY))'
    lst = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[1.0])]
    assert _get_default_label(lst) == 'exp(-it [XZ, IY])'

def test_qsc_r2_gate_init_defaults_and_time_property_s2_10():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    assert gate.num_qubits == 2
    assert gate.time == 0.37
    assert gate.label == 'exp(-it XZ)'
    assert isinstance(gate.synthesis, LieTrotter)
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r2_gate_init_empty_list_raises_s2_11():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r2_gate_init_mismatched_qubit_counts_raises_s2_12():
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('X'), Pauli('XZ')])

def test_qsc_r2_gate_init_list_operator_and_label_s2_13():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert gate.num_qubits == 2
    assert gate.label == 'exp(-it [XZ, IY])'
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_qsc_r2_validate_parameter_int_to_float_and_expression_s2_14():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    assert gate.validate_parameter(3) == 3.0
    assert isinstance(gate.validate_parameter(3), float)
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta

def test_qsc_r2_to_matrix_matches_dense_expm_single_pauli_s2_15():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(Pauli('XZ'), 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_matches_dense_expm_sparse_pauli_op_s2_16():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    gate = PauliEvolutionGate(spo, time=0.73)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(spo, 0.73)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_matches_dense_expm_sparse_observable_s2_17():
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('IY')
    gate = PauliEvolutionGate(obs, time=0.37)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(obs, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_list_operator_sums_terms_s2_18():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.37)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(ops, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_unbound_parameter_raises_s2_19():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('X'), time=theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_negates_time_and_matrix_is_adjoint_s2_20():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    inv = gate.inverse()
    assert inv.time == -0.37
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_scales_time_and_matrix_s2_21():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    p = gate.power(2.5)
    assert p.time == pytest.approx(0.37 * 2.5)
    np.testing.assert_allclose(p.to_matrix(), _dense_expm_s2(Pauli('XZ'), 0.37 * 2.5), rtol=1e-06, atol=1e-07)

def test_qsc_r2_return_repeat_matches_power_s2_22():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    rep = gate._return_repeat(3)
    assert rep.time == pytest.approx(0.37 * 3)
    np.testing.assert_allclose(rep.to_matrix(), gate.power(3).to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_control_invalid_ctrl_state_length_raises_s2_23():
    gate = PauliEvolutionGate(Pauli('X'), time=0.37)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='1')

def test_qsc_r2_merge_two_pauli_evolutions_sparse_pauli_op_s2_24():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.37)
    g2 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.37 + 0.73)
    np.testing.assert_allclose(merged.to_matrix(), _dense_expm_s2(SparsePauliOp(['XZ'], coeffs=[1.0]), 1.1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_two_pauli_evolutions_sparse_observable_s2_25():
    obs = SparseObservable('XZ')
    g1 = PauliEvolutionGate(obs, time=0.37)
    g2 = PauliEvolutionGate(obs, time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.1)

def test_qsc_r2_merge_two_pauli_evolutions_non_matching_returns_none_s2_26():
    g1 = PauliEvolutionGate(Pauli('X'), time=0.37)
    g2 = PauliEvolutionGate(Pauli('Z'), time=0.73)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_two_pauli_evolutions_non_gate_returns_none_s2_27():
    g1 = PauliEvolutionGate(Pauli('X'), time=0.37)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r2_merge_two_pauli_evolutions_mixed_types_equality_s2_28():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.37)
    g2 = PauliEvolutionGate(SparseObservable('XZ'), time=0.73)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s2_29():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_operator_s2_30():
    gate = PauliEvolutionGate(Pauli('II'), time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.37), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_s2_31():
    obs = SparseObservable('XZ')
    gate = PauliEvolutionGate(obs, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_returns_none_cases_s2_32():
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    theta = Parameter('theta')
    gate_param = PauliEvolutionGate(Pauli('X'), time=theta)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    multi = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    gate_multi = PauliEvolutionGate(multi, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    ops = [SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['Z'], coeffs=[1.0])]
    gate_list = PauliEvolutionGate(ops, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_list) is None
    obs_proj = SparseObservable('0')
    gate_proj = PauliEvolutionGate(obs_proj, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_proj) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_list_single_operator_s2_33():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.37), rtol=1e-09, atol=1e-12)

def test_qsc_r2_differential_sparse_pauli_op_vs_sparse_observable_matrix_s2_34():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    obs = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(spo, time=0.37)
    g2 = PauliEvolutionGate(obs, time=0.37)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_list_vs_summed_operator_s2_35():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[0.5])]
    summed = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 0.5])
    g_list = PauliEvolutionGate(ops, time=0.37)
    g_sum = PauliEvolutionGate(summed, time=0.37)
    np.testing.assert_allclose(g_list.to_matrix(), g_sum.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_equals_sequential_evolution_s2_36():
    g1 = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    g2 = PauliEvolutionGate(Pauli('XZ'), time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    seq = g2.to_matrix() @ g1.to_matrix()
    np.testing.assert_allclose(merged.to_matrix(), seq, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_non_commuting_terms_s2_37():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 0.5])
    gate = PauliEvolutionGate(spo, time=0.37)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(spo, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_qubit_asymmetry_s2_38():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.37)
    mat = gate.to_matrix()
    ref = _dense_expm_s2(spo, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    swapped = swap @ mat @ swap
    assert not np.allclose(mat, swapped, rtol=0.001, atol=0.001)

def test_qsc_r2_differential_gate_action_on_superposition_s2_39():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.37)
    u = gate.to_matrix()
    plus = np.ones(4, dtype=complex) / 2.0
    out = u @ plus
    ref = _dense_expm_s2(Pauli('XZ'), 0.37) @ plus
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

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

def _dense_expm_s3(operator, time):
    """Reference dense matrix exponential exp(-i t H) for a Pauli-based operator."""
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
    else:
        op = operator
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    mat = op.to_matrix(sparse=False)
    return scipy.linalg.expm(-1j * time * mat)

def _sparse_observable_to_dense(obs):
    """Dense matrix for a SparseObservable via its SparsePauliOp conversion."""
    return SparsePauliOp.from_sparse_observable(obs).to_matrix(sparse=False)

def _assert_controlled_matrix(mat, u, ctrl_state=1):
    """Assert `mat` is the controlled-U matrix with the given ctrl_state.

    The control qubit is the most-significant qubit, so the matrix is
    block-diagonal with blocks (I, U) for ctrl_state=1 and (U, I) for 0.
    """
    d = u.shape[0]
    eye = np.eye(d, dtype=complex)
    zeros = np.zeros((d, d), dtype=complex)
    if ctrl_state == 1:
        expected = np.block([[eye, zeros], [zeros, u]])
    else:
        expected = np.block([[u, zeros], [zeros, eye]])
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_sparse_op_sparse_observable_passthrough_s3_1():
    obs = SparseObservable('XZ') + 0.5 * SparseObservable('IY')
    res = _to_sparse_op(obs)
    assert res is obs
    np.testing.assert_allclose(_sparse_observable_to_dense(res), _sparse_observable_to_dense(obs), rtol=1e-09, atol=1e-12)

def test_qsc_r2_to_sparse_observable_from_sparse_pauli_op_s3_2():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.5])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_sparse_observable_to_dense(obs), spo.to_matrix(sparse=False), rtol=1e-09, atol=1e-12)

def test_qsc_r2_to_matrix_parameterized_numeric_expression_s3_3():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('X'), time=theta)
    numeric = PauliEvolutionGate(Pauli('X'), time=0.37)
    mat = numeric.to_matrix()
    ref = _dense_expm_s3(Pauli('X'), 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert theta in gate.time.parameters
