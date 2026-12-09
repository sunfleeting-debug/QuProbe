"""Comprehensive deterministic pytest suite for qiskit.circuit.library.data_preparation.state_preparation.

The module under test is imported from the *installed* qiskit package, never from
``target_source_readonly``.
"""

import math

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector

from qiskit.circuit.library.data_preparation.state_preparation import (
    StatePreparation,
    UniformSuperpositionGate,
)
from qiskit.circuit.library.data_preparation import state_preparation as sp_module


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _definition_statevector(gate):
    """Return the Statevector produced by ``gate.definition`` acting on |0...0>."""
    return Statevector(gate.definition)


def _nonzero(gate, atol=1e-9):
    data = _definition_statevector(gate).data
    return np.nonzero(np.abs(data) > atol)[0]


# ===========================================================================
# StatePreparation - construction
# ===========================================================================

class TestStatePreparationConstruction:
    def test_from_label_basic(self):
        gate = StatePreparation("01")
        assert isinstance(gate, StatePreparation)
        assert gate.num_qubits == 2
        assert list(gate.params) == ["0", "1"]
        assert gate.name == "state_preparation"
        assert gate.label == "State Preparation"

    def test_from_label_length_sets_num_qubits(self):
        assert StatePreparation("0").num_qubits == 1
        assert StatePreparation("010").num_qubits == 3
        assert StatePreparation("+-lr").num_qubits == 4

    def test_from_label_inverse_name_and_label(self):
        gate = StatePreparation("0", inverse=True)
        assert gate.name == "state_preparation_dg"
        assert gate.label == "State Preparation Dg"

    def test_from_int_default_num_qubits(self):
        # int( log2(5) ) + 1 == 3
        gate = StatePreparation(5)
        assert gate.num_qubits == 3
        # single qubit
        assert StatePreparation(1).num_qubits == 1

    def test_from_int_zero_raises(self):
        # log2(0) is undefined, so a zero bitmap cannot infer a qubit count
        with pytest.raises(ValueError):
            StatePreparation(0)

    def test_from_int_explicit_num_qubits(self):
        gate = StatePreparation(3, num_qubits=3)
        assert gate.num_qubits == 3
        # params are stored as a single-element list of complexes
        assert list(gate.params) == [complex(3)]

    def test_from_int_pads_with_leading_zeros(self):
        gate = StatePreparation(1, num_qubits=4)
        assert gate.num_qubits == 4

    def test_from_list(self):
        gate = StatePreparation([1, 0, 0, 0])
        assert gate.num_qubits == 2
        assert list(gate.params) == [complex(1), 0j, 0j, 0j]

    def test_from_numpy_array(self):
        amps = np.array([0.5, 0.5, 0.5, 0.5])
        gate = StatePreparation(amps)
        assert gate.num_qubits == 2
        assert gate.params == pytest.approx(list(amps))

    def test_from_statevector(self):
        sv = Statevector([0, 1, 0, 0])
        gate = StatePreparation(sv)
        assert gate.num_qubits == 2
        assert list(gate.params) == [0j, 1 + 0j, 0j, 0j]

    def test_from_complex_list(self):
        gate = StatePreparation([1j, 0])
        assert gate.num_qubits == 1
        assert list(gate.params) == pytest.approx([1j, 0j])

    def test_unnormalized_raises(self):
        with pytest.raises(QiskitError, match="not 1"):
            StatePreparation([1.0, 1.0])

    def test_normalize_true_normalizes(self):
        gate = StatePreparation([1.0, 1.0], normalize=True)
        assert np.linalg.norm(gate.params) == pytest.approx(1.0)
        assert list(gate.params) == pytest.approx([1 / math.sqrt(2)] * 2)

    def test_normalize_true_noop_when_already_unit(self):
        gate = StatePreparation([1.0, 0.0], normalize=True)
        assert list(gate.params) == pytest.approx([1.0, 0.0])

    def test_num_qubits_with_non_int_params_raises(self):
        with pytest.raises(QiskitError, match="num_qubits parameter"):
            StatePreparation("01", num_qubits=2)
        with pytest.raises(QiskitError, match="num_qubits parameter"):
            StatePreparation([1, 0], num_qubits=1)

    def test_custom_label(self):
        gate = StatePreparation("+", label="mylab")
        assert gate.label == "mylab"
        assert gate.name == "state_preparation"

    def test_custom_label_inverse(self):
        gate = StatePreparation("+", label="mylab", inverse=True)
        assert gate.label == "mylab Dg"
        assert gate.name == "state_preparation_dg"

    def test_invalid_label_string_raises_circuit_error(self):
        with pytest.raises(CircuitError, match="invalid param label"):
            StatePreparation("z")


# ===========================================================================
# StatePreparation._get_num_qubits
# ===========================================================================

class TestGetNumQubits:
    def test_string(self):
        gate = StatePreparation("01")
        assert gate._get_num_qubits(None, "010") == 3

    def test_int_given(self):
        gate = StatePreparation(3, num_qubits=3)
        assert gate._get_num_qubits(7, 3) == 7

    def test_int_default(self):
        gate = StatePreparation(1)
        assert gate._get_num_qubits(None, 1) == 1
        assert gate._get_num_qubits(None, 8) == 4

    def test_list_power_of_two(self):
        gate = StatePreparation([1, 0, 0, 0])
        assert gate._get_num_qubits(None, [0] * 8) == 3

    def test_list_not_power_of_two_raises(self):
        gate = StatePreparation([1, 0, 0, 0])
        with pytest.raises(QiskitError, match="power of 2"):
            gate._get_num_qubits(None, [0, 0, 0])

    def test_list_length_one_raises(self):
        gate = StatePreparation([1, 0, 0, 0])
        with pytest.raises(QiskitError, match="power of 2"):
            gate._get_num_qubits(None, [1])


# ===========================================================================
# StatePreparation - label definitions produce the correct states
# ===========================================================================

class TestLabelDefinitions:
    @pytest.mark.parametrize(
        "label,expected",
        [
            ("0", [1, 0]),
            ("1", [0, 1]),
            ("+", [1 / math.sqrt(2), 1 / math.sqrt(2)]),
            ("-", [1 / math.sqrt(2), -1 / math.sqrt(2)]),
            ("l", [1 / math.sqrt(2), -1j / math.sqrt(2)]),
            ("r", [1 / math.sqrt(2), 1j / math.sqrt(2)]),
        ],
    )
    def test_single_qubit_labels(self, label, expected):
        gate = StatePreparation(label)
        assert _definition_statevector(gate).data == pytest.approx(np.array(expected))

    def test_two_qubit_label_reversed_order(self):
        # '01' -> qubit 0 is |1>, qubit 1 is |0>  -> state |01> index 1
        gate = StatePreparation("01")
        sv = _definition_statevector(gate).data
        assert sv == pytest.approx([0, 1, 0, 0])

    def test_two_qubit_label_plus_one(self):
        gate = StatePreparation("1+")
        sv = _definition_statevector(gate).data
        expected = np.zeros(4, dtype=complex)
        expected[2] = 1 / math.sqrt(2)
        expected[3] = 1 / math.sqrt(2)
        assert sv == pytest.approx(expected)

    def test_label_circuit_is_unitary(self):
        from qiskit.quantum_info import Operator

        gate = StatePreparation("+l-r")
        op = Operator(gate.definition)
        assert op.is_unitary()

    def test_inverse_label_definition(self):
        gate = StatePreparation("1", inverse=True)
        # inverse of X is X, still maps |00> to |01>
        sv = _definition_statevector(gate).data
        assert sv == pytest.approx([0, 1])

    def test_inverse_plus_is_self_inverse(self):
        gate = StatePreparation("+", inverse=True)
        sv = _definition_statevector(gate).data
        assert sv == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2)])


# ===========================================================================
# StatePreparation - int definitions
# ===========================================================================

class TestIntDefinitions:
    @pytest.mark.parametrize(
        "value,num_qubits,expected_index",
        [
            (0, 1, 0),
            (1, 1, 1),
            (1, 3, 1),
            (2, 3, 2),
            (5, 3, 5),
            (3, 2, 3),
        ],
    )
    def test_int_bitmap(self, value, num_qubits, expected_index):
        gate = StatePreparation(value, num_qubits=num_qubits)
        sv = _definition_statevector(gate).data
        expected = np.zeros(2**num_qubits, dtype=complex)
        expected[expected_index] = 1.0
        assert sv == pytest.approx(expected)

    def test_int_qubit_assignment(self):
        # value 5 => qubits 0 and 2 set to |1>
        gate = StatePreparation(5, num_qubits=3)
        qc = gate.definition
        ops = {(inst.operation.name, qc.find_bit(q).index) for inst in qc.data for q in inst.qubits}
        assert ("x", 0) in ops and ("x", 2) in ops
        assert ("x", 1) not in ops

    def test_int_too_large_raises(self):
        gate = StatePreparation(7, num_qubits=2)
        with pytest.raises(QiskitError, match="exceeds"):
            gate.definition

    def test_int_inverse_same_x_circuit(self):
        gate = StatePreparation(3, num_qubits=3, inverse=True)
        sv = _definition_statevector(gate).data
        expected = np.zeros(8, dtype=complex)
        expected[3] = 1.0
        assert sv == pytest.approx(expected)


# ===========================================================================
# StatePreparation - isometry synthesis
# ===========================================================================

class TestIsometrySynthesis:
    @pytest.mark.parametrize(
        "amps",
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [1 / math.sqrt(2), 0, 1j / math.sqrt(2), 0],
        ],
    )
    def test_statevector_matches_amplitudes(self, amps):
        gate = StatePreparation(amps)
        sv = _definition_statevector(gate).data
        assert sv == pytest.approx(np.array(amps, dtype=complex))

    def test_three_qubit_state(self):
        amps = np.zeros(8, dtype=complex)
        amps[0] = 1 / math.sqrt(2)
        amps[7] = 1j / math.sqrt(2)
        gate = StatePreparation(amps)
        assert _definition_statevector(gate).data == pytest.approx(amps)

    def test_inverse_synthesis(self):
        from qiskit.quantum_info import Operator

        amps = [0.5, 0.5, 0.5, 0.5]
        fwd = StatePreparation(amps)
        inv = StatePreparation(amps, inverse=True)
        # the inverse definition must be the adjoint of the forward definition
        assert Operator(inv.definition).equiv(Operator(fwd.definition).adjoint())

    def test_inverse_synthesis_roundtrip(self):
        amps = [1 / math.sqrt(2), 0, 1j / math.sqrt(2), 0]
        qc = QuantumCircuit(2)
        qc.append(StatePreparation(amps), [0, 1])
        qc.append(StatePreparation(amps, inverse=True), [0, 1])
        assert Statevector(qc).data == pytest.approx([1, 0, 0, 0])

    def test_synthesis_is_unitary(self):
        from qiskit.quantum_info import Operator

        gate = StatePreparation([0.5, 0.5, 0.5, 0.5])
        assert Operator(gate.definition).is_unitary()


# ===========================================================================
# StatePreparation - inverse()
# ===========================================================================

class TestInverseMethod:
    def test_inverse_toggles_name(self):
        gate = StatePreparation("0")
        inv = gate.inverse()
        assert inv.name == "state_preparation_dg"
        assert gate.inverse().inverse().name == "state_preparation"

    def test_inverse_preserves_num_qubits_for_int(self):
        gate = StatePreparation(3, num_qubits=4)
        inv = gate.inverse()
        assert inv.num_qubits == 4
        assert inv._from_int is True

    def test_inverse_default_label_dropped(self):
        gate = StatePreparation("0")
        inv = gate.inverse()
        assert inv.label == "State Preparation Dg"

    def test_inverse_custom_label_preserved(self):
        gate = StatePreparation("0", label="custom")
        inv = gate.inverse()
        assert inv.label == "custom Dg"


# ===========================================================================
# StatePreparation - broadcast / parameter validation / repeat
# ===========================================================================

class TestBroadcastAndValidation:
    def test_broadcast_arguments_ok(self):
        gate = StatePreparation(3, num_qubits=3)
        qc = QuantumCircuit(3)
        qargs = [qc.qubits]
        result = list(gate.broadcast_arguments(qargs, []))
        assert len(result) == 1
        flat, cargs = result[0]
        assert flat == list(qc.qubits)
        assert cargs == []

    def test_broadcast_arguments_wrong_count_raises(self):
        gate = StatePreparation(3, num_qubits=3)
        qc = QuantumCircuit(2)
        with pytest.raises(QiskitError, match="were provided"):
            list(gate.broadcast_arguments([qc.qubits], []))

    @pytest.mark.parametrize("param", ["0", "1", "+", "-", "l", "r"])
    def test_validate_parameter_valid_strings(self, param):
        gate = StatePreparation(1)
        assert gate.validate_parameter(param) == param

    def test_validate_parameter_invalid_string(self):
        gate = StatePreparation(1)
        with pytest.raises(CircuitError, match="invalid param label"):
            gate.validate_parameter("x")

    @pytest.mark.parametrize("value", [3, 1.5, 1 + 2j, np.float64(2.5), np.int64(4), np.complex64(1j)])
    def test_validate_parameter_numbers(self, value):
        gate = StatePreparation(1)
        out = gate.validate_parameter(value)
        assert isinstance(out, complex)
        assert out == pytest.approx(complex(value))

    @pytest.mark.parametrize("value", [[1], {1: 2}, (1, 2), None])
    def test_validate_parameter_invalid_type(self, value):
        gate = StatePreparation(1)
        with pytest.raises(CircuitError, match="invalid param type"):
            gate.validate_parameter(value)

    def test_return_repeat(self):
        gate = StatePreparation(3, num_qubits=3)
        rep = gate._return_repeat(2)
        assert rep.name == "state_preparation*2"
        assert rep.num_qubits == 3
        assert list(rep.params) == []


# ===========================================================================
# StatePreparation - integration in circuits
# ===========================================================================

class TestCircuitIntegration:
    def test_append_and_simulate_label(self):
        qc = QuantumCircuit(2)
        qc.append(StatePreparation("01"), [0, 1])
        assert Statevector(qc).data == pytest.approx([0, 1, 0, 0])

    def test_append_and_simulate_int(self):
        qc = QuantumCircuit(3)
        qc.append(StatePreparation(3, num_qubits=3), [0, 1, 2])
        expected = np.zeros(8, dtype=complex)
        expected[3] = 1.0
        assert Statevector(qc).data == pytest.approx(expected)

    def test_append_and_simulate_isometry(self):
        qc = QuantumCircuit(2)
        qc.append(StatePreparation([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)]), [0, 1])
        expected = np.array([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], dtype=complex)
        assert Statevector(qc).data == pytest.approx(expected)

    def test_partial_registers(self):
        qc = QuantumCircuit(3)
        qc.append(StatePreparation("1"), [2])
        expected = np.zeros(8, dtype=complex)
        expected[4] = 1.0  # qubit 2 set to |1>
        assert Statevector(qc).data == pytest.approx(expected)


# ===========================================================================
# UniformSuperpositionGate
# ===========================================================================

class TestUniformSuperpositionGateInit:
    def test_default(self):
        gate = UniformSuperpositionGate()
        assert gate.name == "USup"
        assert gate.num_qubits == 1
        assert list(gate.params) == [2]

    def test_num_qubits_default_is_ceil_log2(self):
        assert UniformSuperpositionGate(3).num_qubits == 2
        assert UniformSuperpositionGate(4).num_qubits == 2
        assert UniformSuperpositionGate(5).num_qubits == 3
        assert UniformSuperpositionGate(8).num_qubits == 3
        assert UniformSuperpositionGate(9).num_qubits == 4

    def test_explicit_num_qubits(self):
        gate = UniformSuperpositionGate(3, num_qubits=4)
        assert gate.num_qubits == 4
        assert list(gate.params) == [3]

    @pytest.mark.parametrize("m", [1, 0, -1, -5])
    def test_invalid_num_superpos_states(self, m):
        with pytest.raises(ValueError, match="positive integer greater than 1"):
            UniformSuperpositionGate(m)

    def test_num_qubits_too_small_raises(self):
        with pytest.raises(ValueError, match="greater than or equal to log2"):
            UniformSuperpositionGate(5, num_qubits=1)

    def test_num_qubits_non_int_raises(self):
        with pytest.raises(ValueError, match="greater than or equal to log2"):
            UniformSuperpositionGate(4, num_qubits=2.5)

    def test_num_qubits_equal_boundary_ok(self):
        gate = UniformSuperpositionGate(4, num_qubits=2)
        assert gate.num_qubits == 2


class TestUniformSuperpositionGateDefinition:
    @pytest.mark.parametrize("m", [2, 4, 8])
    def test_power_of_two_uses_hadamard_layer(self, m):
        gate = UniformSuperpositionGate(m)
        n = int(math.log2(m))
        sv = _definition_statevector(gate).data
        expected = np.ones(2**n, dtype=complex) / math.sqrt(m)
        assert sv == pytest.approx(expected)

    @pytest.mark.parametrize("m", [3, 5, 6, 7, 9, 11, 13])
    def test_non_power_of_two_amplitudes(self, m):
        gate = UniformSuperpositionGate(m)
        sv = _definition_statevector(gate).data
        nz = np.nonzero(np.abs(sv) > 1e-9)[0]
        assert list(nz) == list(range(m))
        assert sv[nz] == pytest.approx(np.full(m, 1 / math.sqrt(m)), abs=1e-9)

    def test_statevector_is_normalized(self):
        for m in range(2, 20):
            gate = UniformSuperpositionGate(m)
            sv = _definition_statevector(gate).data
            assert np.linalg.norm(sv) == pytest.approx(1.0, abs=1e-9)

    def test_definition_num_qubits_matches(self):
        for m in [3, 5, 13]:
            gate = UniformSuperpositionGate(m)
            assert gate.definition.num_qubits == gate.num_qubits

    def test_power_of_two_larger_num_qubits(self):
        # extra qubits stay in |0>; only the first log2(M) qubits are used
        gate = UniformSuperpositionGate(4, num_qubits=3)
        sv = _definition_statevector(gate).data
        expected = np.zeros(8, dtype=complex)
        expected[:4] = 0.5
        assert sv == pytest.approx(expected)

    def test_non_power_of_two_larger_num_qubits(self):
        gate = UniformSuperpositionGate(3, num_qubits=3)
        sv = _definition_statevector(gate).data
        expected = np.zeros(8, dtype=complex)
        expected[:3] = 1 / math.sqrt(3)
        assert sv == pytest.approx(expected)

    def test_boundary_m_equals_2_pow_n(self):
        gate = UniformSuperpositionGate(4, num_qubits=3)
        assert gate.num_qubits == 3

    def test_circuit_integration(self):
        qc = QuantumCircuit(3)
        qc.append(UniformSuperpositionGate(5, num_qubits=3), [0, 1, 2])
        sv = Statevector(qc).data
        expected = np.zeros(8, dtype=complex)
        expected[:5] = 1 / math.sqrt(5)
        assert sv == pytest.approx(expected)


# ===========================================================================
# module level
# ===========================================================================

class TestModuleLevel:
    def test_eps_constant(self):
        assert sp_module._EPS == 1e-10

    def test_public_symbols(self):
        assert hasattr(sp_module, "StatePreparation")
        assert hasattr(sp_module, "UniformSuperpositionGate")

    def test_statepreparation_is_gate(self):
        from qiskit.circuit.gate import Gate

        assert issubclass(StatePreparation, Gate)
        assert issubclass(UniformSuperpositionGate, Gate)


# ===========================================================================
# Refinement pass: extra edge cases and strong invariants
# ===========================================================================

class TestStatePreparationFlagsAndOperators:
    def test_internal_flags(self):
        assert StatePreparation("01")._from_label is True
        assert StatePreparation("01")._from_int is False
        assert StatePreparation(3, num_qubits=2)._from_int is True
        assert StatePreparation(3, num_qubits=2)._from_label is False
        assert StatePreparation([1, 0])._from_int is False
        assert StatePreparation([1, 0])._from_label is False

    def test_label_zero_is_identity(self):
        from qiskit.quantum_info import Operator

        gate = StatePreparation("0")
        assert list(gate.params) == ["0"]
        assert Operator(gate.definition).equiv(Operator(np.eye(2)))

    def test_minus_label_operator(self):
        from qiskit.quantum_info import Operator

        expected = np.array([[1, 1], [-1, 1]]) / math.sqrt(2)
        assert Operator(StatePreparation("-").definition).data == pytest.approx(expected)

    def test_plus_and_minus_are_orthogonal(self):
        from qiskit.quantum_info import Statevector as SV

        plus = SV(StatePreparation("+").definition).data
        minus = SV(StatePreparation("-").definition).data
        assert np.vdot(plus, minus) == pytest.approx(0.0)

    def test_l_and_r_are_conjugate_pair(self):
        from qiskit.quantum_info import Statevector as SV

        left = SV(StatePreparation("l").definition).data
        right = SV(StatePreparation("r").definition).data
        assert left == pytest.approx(np.conj(right))

    def test_all_label_definitions_are_unitary(self):
        from qiskit.quantum_info import Operator

        for label in ["01", "+-", "lr", "1+", "-l", "0r"]:
            assert Operator(StatePreparation(label).definition).is_unitary()

    def test_repeat_matches_power_semantics(self):
        gate = StatePreparation(3, num_qubits=2)
        rep = gate._return_repeat(3)
        assert rep.name == "state_preparation*3"
        assert rep.num_qubits == gate.num_qubits


class TestStatePreparationStatevectorInputs:
    def test_statevector_unnormalized_normalize_true(self):
        sv = Statevector([2, 0])
        gate = StatePreparation(sv, normalize=True)
        assert list(gate.params) == pytest.approx([1.0, 0.0])

    def test_statevector_with_num_qubits_raises(self):
        with pytest.raises(QiskitError, match="num_qubits parameter"):
            StatePreparation(Statevector([0, 1]), num_qubits=1)

    def test_statevector_plus_equivalent_to_list(self):
        sv = Statevector([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)])
        gate_sv = StatePreparation(sv)
        gate_list = StatePreparation([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)])
        assert list(gate_sv.params) == pytest.approx(list(gate_list.params))

    def test_unnormalized_statevector_raises(self):
        with pytest.raises(QiskitError, match="not 1"):
            StatePreparation(Statevector([2, 0]))


class TestInverseLabelEdgeCases:
    def test_explicit_default_label_reset_on_inverse(self):
        # an explicitly-set default label is treated like no label
        gate = StatePreparation("0", label="State Preparation Dg")
        assert gate.inverse().label == "State Preparation Dg"

    def test_explicit_default_forward_label_reset(self):
        gate = StatePreparation("0", label="State Preparation")
        assert gate.inverse().label == "State Preparation Dg"

    def test_inverse_of_int_keeps_bitmap(self):
        gate = StatePreparation(3, num_qubits=4)
        inv = gate.inverse()
        assert list(inv.params) == [complex(3)]

    def test_double_inverse_restores_name(self):
        gate = StatePreparation("+", label="tag")
        # names round-trip through two inversions
        assert gate.inverse().inverse().name == gate.name == "state_preparation"
        # the custom label gains the "Dg" suffix on inversion (documented behaviour)
        assert gate.inverse().label == "tag Dg"
        assert gate.inverse().inverse().label == "tag Dg"


class TestUniformSuperpositionExtra:
    @pytest.mark.parametrize("m", [17, 19, 31, 33])
    def test_larger_non_power_of_two(self, m):
        gate = UniformSuperpositionGate(m)
        sv = _definition_statevector(gate).data
        nz = np.nonzero(np.abs(sv) > 1e-9)[0]
        assert list(nz) == list(range(m))
        assert sv[nz] == pytest.approx(np.full(m, 1 / math.sqrt(m)), abs=1e-9)

    def test_m_two_one_qubit_plus_state(self):
        gate = UniformSuperpositionGate(2)
        sv = _definition_statevector(gate).data
        assert sv == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2)])

    def test_m_four_uses_two_hadamards(self):
        gate = UniformSuperpositionGate(4)
        qc = gate.definition
        names = [inst.operation.name for inst in qc.data]
        assert names.count("h") == 2

    def test_power_of_two_branch_has_no_ry(self):
        gate = UniformSuperpositionGate(8)
        names = {inst.operation.name for inst in gate.definition.data}
        assert "ry" not in names

    def test_non_power_of_two_branch_uses_ry(self):
        gate = UniformSuperpositionGate(6)
        names = {inst.operation.name for inst in gate.definition.data}
        assert "ry" in names

    def test_amplitude_magnitude_uniform_for_range(self):
        for m in range(2, 25):
            gate = UniformSuperpositionGate(m)
            absdata = np.abs(_definition_statevector(gate).data)
            assert absdata[:m] == pytest.approx(np.full(m, 1 / math.sqrt(m)), abs=1e-9)
            assert absdata[m:] == pytest.approx(np.zeros(len(absdata) - m), abs=1e-9)


class TestFinalInvariants:
    def test_broadcast_error_reports_element_count(self):
        gate = StatePreparation(3, num_qubits=2)
        with pytest.raises(QiskitError) as exc:
            list(gate.broadcast_arguments([], []))
        msg = str(exc.value)
        assert "4 elements" in msg
        assert "expects 2 qubits" in msg

    @pytest.mark.parametrize("m", [3, 5, 6, 7, 9, 13])
    def test_uniform_superposition_definition_is_unitary(self, m):
        from qiskit.quantum_info import Operator

        assert Operator(UniformSuperpositionGate(m).definition).is_unitary()

    @pytest.mark.parametrize("m", [2, 4, 8])
    def test_power_of_two_uniform_is_unitary(self, m):
        from qiskit.quantum_info import Operator

        assert Operator(UniformSuperpositionGate(m).definition).is_unitary()

    def test_uniform_operator_first_column_is_uniform_state(self):
        # the uniform-superposition circuit maps |0> to the uniform state over M states
        gate = UniformSuperpositionGate(5, num_qubits=3)
        from qiskit.quantum_info import Operator

        first_col = Operator(gate.definition).data[:, 0]
        expected = np.zeros(8, dtype=complex)
        expected[:5] = 1 / math.sqrt(5)
        assert first_col == pytest.approx(expected, abs=1e-9)
