"""Deterministic pytest suite for qiskit.circuit.library.pauli_evolution.

All symbols are imported from the real installed package
``qiskit.circuit.library.pauli_evolution`` (never from ``target_source_readonly``).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy as sc

from qiskit.circuit import Parameter, QuantumCircuit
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
from qiskit.quantum_info import Pauli, SparseObservable, SparsePauliOp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _rx_matrix(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def _rz_matrix(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=complex
    )


# ===========================================================================
# _to_sparse_op
# ===========================================================================
class TestToSparseOp:
    def test_pauli_becomes_sparse_pauli_op(self):
        out = _to_sparse_op(Pauli("X"))
        assert isinstance(out, SparsePauliOp)
        assert out == SparsePauliOp("X")

    def test_sparse_pauli_op_passthrough(self):
        op = SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 2.0])
        assert _to_sparse_op(op) is op

    def test_sparse_observable_passthrough(self):
        op = SparseObservable("X")
        assert _to_sparse_op(op) is op

    @pytest.mark.parametrize(
        "bad",
        ["X", 1, None, [SparsePauliOp("X")], np.eye(2)],
    )
    def test_unsupported_types_raise(self, bad):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            _to_sparse_op(bad)

    def test_complex_coefficients_raise(self):
        op = SparsePauliOp(["X"], coeffs=[1.0 + 1j])
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(op)

    def test_complex_coefficients_sparse_observable_raise(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["X"], coeffs=[1j]))
        with pytest.raises(ValueError, match="complex coefficients"):
            _to_sparse_op(op)

    def test_parameter_expression_coefficients_raise(self):
        param = Parameter("a")
        op = SparsePauliOp(["X"], coeffs=[param])
        with pytest.raises(ValueError, match="ParameterExpression"):
            _to_sparse_op(op)

    def test_real_negative_coefficients_allowed(self):
        op = SparsePauliOp(["X"], coeffs=[-2.5])
        assert _to_sparse_op(op) is op

    def test_zero_coefficients_allowed(self):
        op = SparsePauliOp(["X"], coeffs=[0.0])
        assert _to_sparse_op(op) is op


# ===========================================================================
# _to_sparse_observable
# ===========================================================================
class TestToSparseObservable:
    def test_sparse_pauli_op_converted(self):
        out = _to_sparse_observable(SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0]))
        assert isinstance(out, SparseObservable)

    def test_sparse_observable_passthrough(self):
        op = SparseObservable("Z")
        assert _to_sparse_observable(op) is op


# ===========================================================================
# _sparse_term_label / _operator_label / _get_default_label
# ===========================================================================
class TestLabels:
    def test_sparse_term_label_single(self):
        term = SparseObservable("X")[0]
        assert _sparse_term_label(term) == "X0"

    def test_sparse_term_label_multi(self):
        term = SparseObservable("XZ")[0]
        # bit labels are listed with qubit index 0 last
        assert _sparse_term_label(term) == "Z0 X1"

    def test_operator_label_single_spo(self):
        assert _operator_label(SparsePauliOp("Z")) == "Z"

    def test_operator_label_multi_spo(self):
        op = SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0])
        assert _operator_label(op) == "(XI + ZZ)"

    def test_operator_label_single_so(self):
        assert _operator_label(SparseObservable("X")) == "X0"

    def test_operator_label_multi_so(self):
        op = SparseObservable.from_sparse_pauli_op(
            SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0])
        )
        assert _operator_label(op) == "(X1 + Z0 Z1)"

    def test_default_label_single_operator(self):
        assert _get_default_label(SparsePauliOp("Z")) == "exp(-it Z)"

    def test_default_label_multi_operator(self):
        op = SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0])
        assert _get_default_label(op) == "exp(-it (XI + ZZ))"

    def test_default_label_list(self):
        ops = [SparsePauliOp("XY"), SparsePauliOp("ZZ") + SparsePauliOp("XI")]
        assert _get_default_label(ops) == "exp(-it [XY, (ZZ + XI)])"


# ===========================================================================
# PauliEvolutionGate construction
# ===========================================================================
class TestConstruction:
    def test_from_pauli(self):
        gate = PauliEvolutionGate(Pauli("Z"))
        assert isinstance(gate, Gate)
        assert gate.num_qubits == 1
        assert gate.name == "PauliEvolution"
        assert isinstance(gate.operator, SparsePauliOp)

    def test_from_sparse_pauli_op(self):
        op = SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 2.0])
        gate = PauliEvolutionGate(op)
        assert gate.num_qubits == 2
        assert gate.operator is op

    def test_from_sparse_observable(self):
        op = SparseObservable("XZ")
        gate = PauliEvolutionGate(op)
        assert gate.num_qubits == 2
        assert gate.operator is op

    def test_from_list(self):
        ops = [SparsePauliOp("XY"), SparsePauliOp("ZZ")]
        gate = PauliEvolutionGate(ops)
        assert isinstance(gate.operator, list)
        assert len(gate.operator) == 2
        assert gate.num_qubits == 2

    def test_default_time(self):
        assert PauliEvolutionGate(SparsePauliOp("X")).time == 1.0

    def test_time_float(self):
        assert PauliEvolutionGate(SparsePauliOp("X"), time=2.5).time == 2.5

    def test_time_int_coerced_to_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=3)
        assert gate.time == 3.0
        assert isinstance(gate.time, float)

    def test_time_parameter_expression(self):
        t = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        assert gate.time is t
        assert gate.is_parameterized()

    def test_custom_label(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), label="my-label")
        assert gate.label == "my-label"

    def test_default_label(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0]))
        assert gate.label == "exp(-it (XI + ZZ))"

    def test_default_synthesis_is_lie_trotter(self):
        from qiskit.synthesis.evolution import LieTrotter

        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert isinstance(gate.synthesis, LieTrotter)
        assert gate.synthesis.reps == 1

    def test_custom_synthesis(self):
        from qiskit.synthesis.evolution import LieTrotter

        synth = LieTrotter(reps=3)
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=synth)
        assert gate.synthesis is synth

    def test_operator_contains_coeffs_not_in_label(self):
        # Coefficients do not appear in the default label.
        gate = PauliEvolutionGate(SparsePauliOp(["ZZ"], coeffs=[-0.1]))
        assert gate.label == "exp(-it ZZ)"

    def test_list_requires_same_num_qubits(self):
        with pytest.raises(ValueError, match="must have the same number of qubits"):
            PauliEvolutionGate([SparsePauliOp("X"), SparsePauliOp("XX")])

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="cannot be an empty list"):
            PauliEvolutionGate([])

    def test_unsupported_type_raises(self):
        with pytest.raises(ValueError, match="Unsupported operator type"):
            PauliEvolutionGate("X")

    def test_complex_coeffs_raise(self):
        with pytest.raises(ValueError, match="complex coefficients"):
            PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[1j]))

    def test_parameter_expression_coeffs_raise(self):
        with pytest.raises(ValueError, match="ParameterExpression"):
            PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[Parameter("a")]))


# ===========================================================================
# time property and setter
# ===========================================================================
class TestTimeProperty:
    def test_getter_reads_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=1.25)
        assert gate.time == gate.params[0]

    def test_setter_updates_params(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        gate.time = 4.0
        assert gate.time == 4.0
        assert gate.params == [4.0]

    def test_setter_with_parameter(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        t = Parameter("t")
        gate.time = t
        assert gate.time is t


# ===========================================================================
# validate_parameter
# ===========================================================================
class TestValidateParameter:
    def test_int_becomes_float(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        out = gate.validate_parameter(2)
        assert out == 2.0
        assert isinstance(out, float)

    def test_float_preserved(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.validate_parameter(1.5) == 1.5

    def test_parameter_expression_allowed(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        t = Parameter("t")
        assert gate.validate_parameter(t) is t

    def test_invalid_type_raises(self):
        from qiskit.exceptions import QiskitError

        gate = PauliEvolutionGate(SparsePauliOp("X"))
        with pytest.raises(QiskitError):
            gate.validate_parameter("not-a-number")


# ===========================================================================
# to_matrix
# ===========================================================================
class TestToMatrix:
    def test_single_pauli_x(self):
        # e^{-i t X} = R_X(2t)
        t = 0.7
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        np.testing.assert_allclose(gate.to_matrix(), _rx_matrix(2 * t), atol=1e-10)

    def test_single_pauli_z(self):
        t = 0.3
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=t)
        np.testing.assert_allclose(gate.to_matrix(), _rz_matrix(2 * t), atol=1e-10)

    def test_identity(self):
        t = 0.9
        gate = PauliEvolutionGate(SparsePauliOp("I"), time=t)
        np.testing.assert_allclose(
            gate.to_matrix(), np.exp(-1j * t) * np.eye(2), atol=1e-10
        )

    def test_scaled_pauli(self):
        t = 0.5
        gate = PauliEvolutionGate(SparsePauliOp(["Z"], coeffs=[2.0]), time=t)
        np.testing.assert_allclose(gate.to_matrix(), _rz_matrix(2 * 2.0 * t), atol=1e-10)

    def test_matches_sparse_expm_reference(self):
        op = SparsePauliOp(["XI", "ZZ"], coeffs=[0.5, 1.2])
        t = 0.4
        gate = PauliEvolutionGate(op, time=t)
        ref = sc.sparse.linalg.expm(-1j * t * op.to_matrix(sparse=True)).toarray()
        np.testing.assert_allclose(gate.to_matrix(), ref, atol=1e-10)

    def test_is_unitary(self):
        op = SparsePauliOp(["XI", "IZ", "ZZ"], coeffs=[0.3, -0.7, 1.1])
        gate = PauliEvolutionGate(op, time=0.8)
        mat = gate.to_matrix()
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

    def test_sparse_pauli_op_and_observable_agree(self):
        spo = SparsePauliOp(["XI", "ZZ"], coeffs=[0.5, 1.0])
        so = SparseObservable.from_sparse_pauli_op(spo)
        t = 0.6
        m1 = PauliEvolutionGate(spo, time=t).to_matrix()
        m2 = PauliEvolutionGate(so, time=t).to_matrix()
        np.testing.assert_allclose(m1, m2, atol=1e-10)

    def test_list_operator_sums_terms(self):
        ops = [SparsePauliOp(["XI"], coeffs=[0.5]), SparsePauliOp(["ZZ"], coeffs=[1.0])]
        t = 0.4
        gate = PauliEvolutionGate(ops, time=t)
        combined = SparsePauliOp(["XI", "ZZ"], coeffs=[0.5, 1.0])
        ref = sc.sparse.linalg.expm(-1j * t * combined.to_matrix(sparse=True)).toarray()
        np.testing.assert_allclose(gate.to_matrix(), ref, atol=1e-10)

    def test_parameterized_time_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=Parameter("t"))
        with pytest.raises(ValueError, match="non-numeric parameter"):
            gate.to_matrix()

    def test_bound_parameter_time_works(self):
        p = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=p)
        qc = QuantumCircuit(1)
        qc.append(gate, [0])
        bound = qc.assign_parameters({p: 0.7})
        mat = bound.data[0].operation.to_matrix()
        np.testing.assert_allclose(mat, _rx_matrix(2 * 0.7), atol=1e-10)

    def test_shape_multi_qubit(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0]))
        assert gate.to_matrix().shape == (4, 4)

    def test_zero_time_is_identity(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0]), time=0.0)
        np.testing.assert_allclose(gate.to_matrix(), np.eye(4), atol=1e-10)


# ===========================================================================
# inverse
# ===========================================================================
class TestInverse:
    def test_flips_sign(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        inv = gate.inverse()
        assert isinstance(inv, PauliEvolutionGate)
        assert inv.time == -0.5

    def test_inverse_is_unitary_inverse(self):
        gate = PauliEvolutionGate(SparsePauliOp(["XI", "ZZ"], coeffs=[0.5, 1.0]), time=0.6)
        prod = gate.to_matrix() @ gate.inverse().to_matrix()
        np.testing.assert_allclose(prod, np.eye(4), atol=1e-10)

    def test_inverse_preserves_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), synthesis=None)
        inv = gate.inverse()
        assert inv.synthesis is gate.synthesis

    def test_inverse_annotated_flag_is_ignored(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        inv = gate.inverse(annotated=True)
        assert isinstance(inv, PauliEvolutionGate)
        assert inv.time == -0.5

    def test_double_inverse_returns_original_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        assert gate.inverse().inverse().time == 0.5


# ===========================================================================
# power / _return_repeat
# ===========================================================================
class TestPower:
    def test_power_scales_time(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        pw = gate.power(3.0)
        assert isinstance(pw, PauliEvolutionGate)
        assert pw.time == 1.5

    def test_power_negative(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=2.0)
        assert gate.power(-0.5).time == -1.0

    def test_power_matrix_correspondence(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.4)
        np.testing.assert_allclose(
            gate.power(2.0).to_matrix(),
            _rx_matrix(2 * 2 * 0.4),
            atol=1e-10,
        )

    def test_power_preserves_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        assert gate.power(2.0).synthesis is gate.synthesis

    def test_return_repeat_matches_power(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.5)
        assert isinstance(gate._return_repeat(4.0), PauliEvolutionGate)
        assert gate._return_repeat(4.0).time == gate.power(4.0).time


# ===========================================================================
# control
# ===========================================================================
class TestControl:
    def test_default_single_control(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        ctrl = gate.control()
        assert isinstance(ctrl, PauliEvolutionGate)
        assert ctrl.num_qubits == 2
        assert isinstance(ctrl.operator, SparseObservable)

    def test_control_two_qubits(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"))
        ctrl = gate.control(2)
        assert ctrl.num_qubits == 3

    def test_control_state_string(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"))
        ctrl = gate.control(2, ctrl_state="01")
        assert ctrl.num_qubits == 3

    def test_control_state_int(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"))
        ctrl_int = gate.control(2, ctrl_state=1)
        ctrl_str = gate.control(2, ctrl_state="01")
        assert ctrl_int.operator == ctrl_str.operator

    def test_control_state_wrong_length_raises(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"))
        with pytest.raises(ValueError, match="Length of ctrl_state"):
            gate.control(2, ctrl_state="1")

    def test_control_label_passthrough(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"))
        ctrl = gate.control(1, label="controlled")
        assert ctrl.label == "controlled"

    def test_control_preserves_time_and_synthesis(self):
        gate = PauliEvolutionGate(SparsePauliOp("Z"), time=0.7)
        ctrl = gate.control(1)
        assert ctrl.time == 0.7
        assert ctrl.synthesis is gate.synthesis

    def test_control_from_list_operator(self):
        gate = PauliEvolutionGate([SparsePauliOp("XI"), SparsePauliOp("ZZ")], time=0.5)
        ctrl = gate.control(1)
        assert isinstance(ctrl.operator, list)
        assert all(isinstance(op, SparseObservable) for op in ctrl.operator)

    def test_controlled_unitary_is_block_diagonal(self):
        # Controlled evolution: identity when the control is |0>, gate when |1>.
        t = 0.5
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        ctrl = gate.control(1)
        mat = ctrl.to_matrix()
        p0 = np.array([[1.0, 0.0], [0.0, 0.0]])
        p1 = np.array([[0.0, 0.0], [0.0, 1.0]])
        expected = np.kron(np.eye(2), p0) + np.kron(_rx_matrix(2 * t), p1)
        np.testing.assert_allclose(mat, expected, atol=1e-10)


# ===========================================================================
# _define / definition
# ===========================================================================
class TestDefine:
    def test_define_populates_definition(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        # Accessing ``definition`` triggers ``_define`` and returns a circuit.
        definition = gate.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == 1

    def test_definition_is_a_rotation(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        defn = gate.definition
        names = defn.count_ops()
        assert sum(names.values()) == 1


# ===========================================================================
# _extract_sparse_observable
# ===========================================================================
class TestExtractSparseObservable:
    def test_single_operator(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"))
        out = gate._extract_sparse_observable()
        assert isinstance(out, SparseObservable)

    def test_list_sums_operators(self):
        gate = PauliEvolutionGate([SparsePauliOp("XI"), SparsePauliOp("ZZ")], time=0.5)
        out = gate._extract_sparse_observable()
        assert isinstance(out, SparseObservable)
        expected = SparseObservable.from_sparse_pauli_op(
            SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0])
        )
        assert out == expected

    def test_sparse_observable_passthrough(self):
        op = SparseObservable("X")
        gate = PauliEvolutionGate(op)
        assert gate._extract_sparse_observable() == op


# ===========================================================================
# _merge_two_pauli_evolutions
# ===========================================================================
class TestMergeTwoPauliEvolutions:
    def test_merge_same_sparse_pauli_op(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        g2 = PauliEvolutionGate(SparsePauliOp("X"), time=2.0)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert isinstance(merged, PauliEvolutionGate)
        assert merged.time == 3.0

    def test_merge_equivalent_but_different_representation(self):
        g1 = PauliEvolutionGate(SparsePauliOp(["X", "Z"], coeffs=[1.0, 0.0]))
        g2 = PauliEvolutionGate(SparsePauliOp(["X"], coeffs=[1.0]))
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == 2.0

    def test_merge_different_operators_returns_none(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        g2 = PauliEvolutionGate(SparsePauliOp("Z"), time=1.0)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_same_sparse_observable(self):
        g1 = PauliEvolutionGate(SparseObservable("X"), time=1.0)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=2.0)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == 3.0

    def test_merge_different_sparse_observable_returns_none(self):
        g1 = PauliEvolutionGate(SparseObservable("X"), time=1.0)
        g2 = PauliEvolutionGate(SparseObservable("Z"), time=1.0)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_mixed_types_compare_by_equality(self):
        # Different operator representations fall back to ``==`` comparison,
        # which is False across types, hence no merge.
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        g2 = PauliEvolutionGate(SparseObservable("X"), time=2.0)
        assert _merge_two_pauli_evolutions(g1, g2) is None

    def test_merge_non_gate_returns_none(self):
        g1 = PauliEvolutionGate(SparsePauliOp("X"), time=1.0)
        assert _merge_two_pauli_evolutions(g1, "not a gate") is None
        assert _merge_two_pauli_evolutions("not a gate", g1) is None

    def test_merge_list_operators(self):
        g1 = PauliEvolutionGate([SparsePauliOp("XI"), SparsePauliOp("ZZ")], time=1.0)
        g2 = PauliEvolutionGate([SparsePauliOp("XI"), SparsePauliOp("ZZ")], time=2.0)
        merged = _merge_two_pauli_evolutions(g1, g2)
        assert merged is not None
        assert merged.time == 3.0


# ===========================================================================
# _pauli_rotation_trace_and_dim
# ===========================================================================
class TestPauliRotationTraceAndDim:
    def test_single_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        np.testing.assert_allclose(trace, np.cos(0.3))

    def test_multi_qubit_pauli(self):
        gate = PauliEvolutionGate(SparsePauliOp("XX"), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 4
        np.testing.assert_allclose(trace, np.cos(0.5))

    def test_identity_uses_exponential(self):
        gate = PauliEvolutionGate(SparsePauliOp("I"), time=0.4)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 1
        np.testing.assert_allclose(trace, np.exp(-1j * 0.4))

    def test_scaled_coefficient(self):
        gate = PauliEvolutionGate(SparsePauliOp(["Z"], coeffs=[2.0]), time=0.5)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        np.testing.assert_allclose(trace, np.cos(2.0 * 0.5))

    def test_non_gate_returns_none(self):
        assert _pauli_rotation_trace_and_dim("not a gate") is None

    def test_parameterized_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=Parameter("t"))
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sum_of_paulis_returns_none(self):
        gate = PauliEvolutionGate(SparsePauliOp(["X", "Z"], coeffs=[1.0, 1.0]), time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_multiple_elements_returns_none(self):
        gate = PauliEvolutionGate([SparsePauliOp("XY"), SparsePauliOp("XX")], time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_list_single_element(self):
        gate = PauliEvolutionGate([SparsePauliOp("X")], time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        np.testing.assert_allclose(trace, np.cos(0.3))

    def test_sparse_observable_single_term(self):
        gate = PauliEvolutionGate(SparseObservable("X"), time=0.3)
        trace, dim = _pauli_rotation_trace_and_dim(gate)
        assert dim == 2
        np.testing.assert_allclose(trace, np.cos(0.3))

    def test_sparse_observable_projector_returns_none(self):
        gate = PauliEvolutionGate(SparseObservable("01"), time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_sparse_observable_multi_term_returns_none(self):
        op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(["X", "Z"], coeffs=[1.0, 1.0]))
        gate = PauliEvolutionGate(op, time=0.3)
        assert _pauli_rotation_trace_and_dim(gate) is None

    def test_identity_sparse_observable(self):
        gate = PauliEvolutionGate(SparseObservable("I"), time=0.4)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace, dim = result
        assert dim == 1


# ===========================================================================
# Circuit integration
# ===========================================================================
class TestCircuitIntegration:
    def test_append_to_circuit(self):
        qc = QuantumCircuit(2)
        qc.append(PauliEvolutionGate(SparsePauliOp(["XI", "ZZ"], coeffs=[1.0, 1.0])), [0, 1])
        assert qc.size() == 1
        assert qc.data[0].operation.name == "PauliEvolution"

    def test_operator_repr_in_draw(self):
        qc = QuantumCircuit(2)
        gate = PauliEvolutionGate(SparsePauliOp(["ZZ", "XI"], coeffs=[1.0, -0.1]), time=0.2)
        qc.append(gate, [0, 1])
        text = qc.draw(output="text").__str__()
        assert "exp(-it (ZZ + XI))(0.2)" in text

    def test_parameterized_gate_in_circuit(self):
        t = Parameter("t")
        gate = PauliEvolutionGate(SparsePauliOp("X"), time=t)
        qc = QuantumCircuit(1)
        qc.append(gate, [0])
        assert qc.parameters == {t}
