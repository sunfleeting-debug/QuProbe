"""Deterministic unit tests for qiskit.circuit.library.data_preparation.state_preparation."""

import math

import numpy as np
import pytest

from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import (
    StatePreparation,
    UniformSuperpositionGate,
    _EPS,
)
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector


# ---------------------------------------------------------------------------
# StatePreparation: construction
# ---------------------------------------------------------------------------
class TestStatePreparationConstruction:
    def test_from_list_basic(self):
        sp = StatePreparation([1, 0, 0, 0])
        assert sp.name == "state_preparation"
        assert sp.label == "State Preparation"
        assert sp.num_qubits == 2
        assert len(sp.params) == 4

    def test_from_list_normalized_complex(self):
        vec = np.array([1, 1j, -1, -1j], dtype=complex) / 2
        sp = StatePreparation(vec)
        assert sp.num_qubits == 2
        np.testing.assert_allclose(sp.params, vec)

    def test_from_statevector(self):
        sv = Statevector([1, 0, 0, 0])
        sp = StatePreparation(sv)
        assert sp.num_qubits == 2
        np.testing.assert_allclose(sp.params, sv.data)

    def test_from_label(self):
        sp = StatePreparation("01")
        assert sp.num_qubits == 2
        assert sp.params == ["0", "1"]

    def test_from_label_single(self):
        sp = StatePreparation("1")
        assert sp.num_qubits == 1
        assert sp.params == ["1"]

    def test_from_int(self):
        sp = StatePreparation(5, num_qubits=3)
        assert sp.num_qubits == 3
        assert sp.params == [(5 + 0j)]

    def test_from_int_no_num_qubits(self):
        sp = StatePreparation(5)
        # log2(5) -> 2.32 -> int() -> 2, +1 = 3
        assert sp.num_qubits == 3

    def test_from_int_power_of_two(self):
        sp = StatePreparation(4)
        assert sp.num_qubits == 3

    def test_custom_label(self):
        sp = StatePreparation([1, 0], label="mylabel")
        assert sp.label == "mylabel"

    def test_inverse_label_default(self):
        sp = StatePreparation([1, 0], inverse=True)
        assert sp.name == "state_preparation_dg"
        assert sp.label == "State Preparation Dg"

    def test_inverse_label_custom(self):
        sp = StatePreparation([1, 0], inverse=True, label="foo")
        assert sp.label == "foo Dg"

    def test_num_qubits_with_non_int_raises(self):
        with pytest.raises(QiskitError):
            StatePreparation([1, 0], num_qubits=1)

    def test_num_qubits_with_label_raises(self):
        with pytest.raises(QiskitError):
            StatePreparation("01", num_qubits=2)

    def test_unnormalized_raises(self):
        with pytest.raises(QiskitError):
            StatePreparation([1, 1])

    def test_normalize_flag(self):
        sp = StatePreparation([1, 1], normalize=True)
        np.testing.assert_allclose(sp.params, [1 / math.sqrt(2), 1 / math.sqrt(2)])

    def test_normalize_flag_complex(self):
        sp = StatePreparation([2, 2j], normalize=True)
        np.testing.assert_allclose(sp.params, [1 / math.sqrt(2), 1j / math.sqrt(2)])

    def test_non_power_of_two_length_raises(self):
        with pytest.raises(QiskitError):
            StatePreparation([1, 0, 0])

    def test_length_one_raises(self):
        with pytest.raises(QiskitError):
            StatePreparation([1])

    def test_eps_tolerance(self):
        # norm slightly off but within _EPS should be accepted
        vec = np.array([1.0, 0.0])
        vec = vec * (1 + _EPS / 2)
        sp = StatePreparation(vec)
        assert sp.num_qubits == 1


# ---------------------------------------------------------------------------
# StatePreparation: definitions
# ---------------------------------------------------------------------------
class TestStatePreparationDefinitions:
    def test_definition_from_list(self):
        sp = StatePreparation([1, 0, 0, 0])
        assert isinstance(sp.definition, QuantumCircuit)
        assert sp.definition.num_qubits == 2

    def test_definition_from_label(self):
        sp = StatePreparation("01")
        assert isinstance(sp.definition, QuantumCircuit)
        assert sp.definition.num_qubits == 2

    def test_definition_from_int(self):
        sp = StatePreparation(5, num_qubits=3)
        assert isinstance(sp.definition, QuantumCircuit)
        assert sp.definition.num_qubits == 3

    def test_int_too_many_bits_raises(self):
        sp = StatePreparation(7, num_qubits=2)
        with pytest.raises(QiskitError):
            _ = sp.definition

    def test_label_definition_ops(self):
        sp = StatePreparation("1")
        ops = sp.definition.data
        assert len(ops) == 1
        assert ops[0].operation.name == "x"

    def test_label_plus(self):
        sp = StatePreparation("+")
        ops = sp.definition.data
        assert len(ops) == 1
        assert ops[0].operation.name == "h"

    def test_label_minus(self):
        sp = StatePreparation("-")
        ops = sp.definition.data
        names = [o.operation.name for o in ops]
        assert names == ["x", "h"]

    def test_label_r(self):
        sp = StatePreparation("r")
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["h", "s"]

    def test_label_l(self):
        sp = StatePreparation("l")
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["h", "sdg"]

    def test_label_zero_no_ops(self):
        sp = StatePreparation("0")
        assert len(sp.definition.data) == 0

    def test_label_inverse(self):
        sp = StatePreparation("1", inverse=True)
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["x"]

    def test_int_inverse_same(self):
        sp = StatePreparation(5, num_qubits=3, inverse=True)
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["x", "x"]


# ---------------------------------------------------------------------------
# StatePreparation: statevector correctness
# ---------------------------------------------------------------------------
class TestStatePreparationStatevector:
    @pytest.mark.parametrize(
        "vec",
        [
            [1, 0],
            [0, 1],
            [1 / math.sqrt(2), 1 / math.sqrt(2)],
            [1 / math.sqrt(2), -1 / math.sqrt(2)],
            [1 / math.sqrt(2), 1j / math.sqrt(2)],
            [1 / math.sqrt(2), -1j / math.sqrt(2)],
        ],
    )
    def test_single_qubit_states(self, vec):
        sp = StatePreparation(vec)
        sv = Statevector(sp.definition)
        np.testing.assert_allclose(sv.data, vec, atol=1e-8)

    def test_two_qubit_state(self):
        vec = np.array([0, 1, 0, 0], dtype=complex)
        sp = StatePreparation(vec)
        sv = Statevector(sp.definition)
        np.testing.assert_allclose(sv.data, vec, atol=1e-8)

    def test_bell_state(self):
        vec = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
        sp = StatePreparation(vec)
        sv = Statevector(sp.definition)
        np.testing.assert_allclose(sv.data, vec, atol=1e-8)

    def test_inverse_undoes(self):
        vec = np.array([1, 1j, -1, -1j], dtype=complex) / 2
        sp = StatePreparation(vec)
        sp_inv = sp.inverse()
        circ = QuantumCircuit(2)
        circ.append(sp, [0, 1])
        circ.append(sp_inv, [0, 1])
        sv = Statevector(circ)
        np.testing.assert_allclose(sv.data, [1, 0, 0, 0], atol=1e-8)

    def test_label_statevector(self):
        sp = StatePreparation("01")
        sv = Statevector(sp.definition)
        # label '01' -> qubit0=|1>, qubit1=|0> -> index 1
        np.testing.assert_allclose(sv.data, [0, 1, 0, 0], atol=1e-8)

    def test_int_statevector(self):
        sp = StatePreparation(5, num_qubits=3)
        sv = Statevector(sp.definition)
        expected = np.zeros(8, dtype=complex)
        expected[5] = 1
        np.testing.assert_allclose(sv.data, expected, atol=1e-8)


# ---------------------------------------------------------------------------
# StatePreparation: inverse
# ---------------------------------------------------------------------------
class TestStatePreparationInverse:
    def test_inverse_toggles(self):
        sp = StatePreparation([1, 0])
        inv = sp.inverse()
        assert inv.name == "state_preparation_dg"
        assert inv.inverse().name == "state_preparation"

    def test_inverse_label_reset(self):
        sp = StatePreparation([1, 0])
        inv = sp.inverse()
        assert inv.label == "State Preparation Dg"

    def test_inverse_custom_label(self):
        sp = StatePreparation([1, 0], label="foo")
        inv = sp.inverse()
        assert inv.label == "foo Dg"

    def test_inverse_from_int_keeps_num_qubits(self):
        sp = StatePreparation(5, num_qubits=3)
        inv = sp.inverse()
        assert inv.num_qubits == 3

    def test_inverse_annotated_arg(self):
        sp = StatePreparation([1, 0])
        inv = sp.inverse(annotated=True)
        assert inv.name == "state_preparation_dg"


# ---------------------------------------------------------------------------
# StatePreparation: broadcast_arguments
# ---------------------------------------------------------------------------
class TestBroadcastArguments:
    def test_correct_number(self):
        sp = StatePreparation([1, 0, 0, 0])
        q = QuantumRegister(2)
        result = list(sp.broadcast_arguments([q[:]], []))
        assert len(result) == 1
        qargs, cargs = result[0]
        assert len(qargs) == 2
        assert cargs == []

    def test_wrong_number_raises(self):
        sp = StatePreparation([1, 0, 0, 0])
        q = QuantumRegister(3)
        with pytest.raises(QiskitError):
            list(sp.broadcast_arguments([q[:]], []))


# ---------------------------------------------------------------------------
# StatePreparation: validate_parameter
# ---------------------------------------------------------------------------
class TestValidateParameter:
    @pytest.mark.parametrize("label", ["0", "1", "+", "-", "l", "r"])
    def test_valid_labels(self, label):
        sp = StatePreparation([1, 0])
        assert sp.validate_parameter(label) == label

    def test_invalid_label_raises(self):
        sp = StatePreparation([1, 0])
        with pytest.raises(CircuitError):
            sp.validate_parameter("x")

    def test_int_param(self):
        sp = StatePreparation([1, 0])
        assert sp.validate_parameter(3) == complex(3)

    def test_float_param(self):
        sp = StatePreparation([1, 0])
        assert sp.validate_parameter(1.5) == complex(1.5)

    def test_complex_param(self):
        sp = StatePreparation([1, 0])
        assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)

    def test_numpy_number_param(self):
        sp = StatePreparation([1, 0])
        assert sp.validate_parameter(np.float64(2.5)) == complex(2.5)

    def test_invalid_type_raises(self):
        sp = StatePreparation([1, 0])
        with pytest.raises(CircuitError):
            sp.validate_parameter([1, 2])


# ---------------------------------------------------------------------------
# StatePreparation: _return_repeat
# ---------------------------------------------------------------------------
class TestReturnRepeat:
    def test_return_repeat(self):
        sp = StatePreparation([1, 0])
        rep = sp._return_repeat(2)
        assert rep.name == "state_preparation*2"
        assert rep.num_qubits == 1
        assert rep.params == []


# ---------------------------------------------------------------------------
# UniformSuperpositionGate
# ---------------------------------------------------------------------------
class TestUniformSuperpositionGate:
    def test_default(self):
        g = UniformSuperpositionGate()
        assert g.name == "USup"
        assert g.num_qubits == 1
        assert g.params == [2]

    def test_num_qubits_auto(self):
        for m, expected in [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4)]:
            g = UniformSuperpositionGate(m)
            assert g.num_qubits == expected

    def test_explicit_num_qubits(self):
        g = UniformSuperpositionGate(3, num_qubits=3)
        assert g.num_qubits == 3

    def test_invalid_num_superpos_states(self):
        with pytest.raises(ValueError):
            UniformSuperpositionGate(1)
        with pytest.raises(ValueError):
            UniformSuperpositionGate(0)
        with pytest.raises(ValueError):
            UniformSuperpositionGate(-3)

    def test_invalid_num_qubits(self):
        with pytest.raises(ValueError):
            UniformSuperpositionGate(5, num_qubits=1)

    def test_invalid_num_qubits_non_int(self):
        with pytest.raises(ValueError):
            UniformSuperpositionGate(5, num_qubits=2.5)

    @pytest.mark.parametrize("m", [2, 3, 4, 5, 6, 7, 8, 9, 12, 16])
    def test_uniform_superposition_statevector(self, m):
        g = UniformSuperpositionGate(m)
        sv = Statevector(g.definition)
        expected = np.zeros(2 ** g.num_qubits, dtype=complex)
        expected[:m] = 1 / math.sqrt(m)
        np.testing.assert_allclose(sv.data, expected, atol=1e-8)

    def test_power_of_two_uses_hadamards(self):
        g = UniformSuperpositionGate(4)
        names = [o.operation.name for o in g.definition.data]
        assert names == ["h", "h"]

    def test_definition_is_circuit(self):
        g = UniformSuperpositionGate(5)
        assert isinstance(g.definition, QuantumCircuit)
        assert g.definition.num_qubits == 3


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------
class TestStatePreparationExtra:
    def test_int_zero_no_ops(self):
        sp = StatePreparation(0, num_qubits=3)
        assert len(sp.definition.data) == 0

    def test_int_larger_num_qubits(self):
        sp = StatePreparation(3, num_qubits=5)
        assert sp.num_qubits == 5
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["x", "x"]

    def test_label_all_chars(self):
        sp = StatePreparation("+-rl")
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["h", "sdg", "h", "s", "x", "h", "h"]

    def test_label_all_chars_inverse(self):
        sp = StatePreparation("+-rl", inverse=True)
        names = [o.operation.name for o in sp.definition.data]
        assert names == ["h", "h", "x", "sdg", "h", "s", "h"]

    @pytest.mark.parametrize(
        "label,expected",
        [
            ("+", [1 / math.sqrt(2), 1 / math.sqrt(2)]),
            ("-", [1 / math.sqrt(2), -1 / math.sqrt(2)]),
            ("r", [1 / math.sqrt(2), 1j / math.sqrt(2)]),
            ("l", [1 / math.sqrt(2), -1j / math.sqrt(2)]),
        ],
    )
    def test_label_pauli_eigenstates(self, label, expected):
        sp = StatePreparation(label)
        sv = Statevector(sp.definition)
        np.testing.assert_allclose(sv.data, expected, atol=1e-8)

    def test_get_num_qubits_str(self):
        sp = StatePreparation([1, 0])
        assert sp._get_num_qubits(None, "010") == 3

    def test_get_num_qubits_int_none(self):
        sp = StatePreparation([1, 0])
        assert sp._get_num_qubits(None, 8) == 4

    def test_get_num_qubits_int_given(self):
        sp = StatePreparation([1, 0])
        assert sp._get_num_qubits(7, 3) == 7

    def test_get_num_qubits_list(self):
        sp = StatePreparation([1, 0])
        assert sp._get_num_qubits(None, [1, 0, 0, 0]) == 2

    def test_get_num_qubits_bad_length(self):
        sp = StatePreparation([1, 0])
        with pytest.raises(QiskitError):
            sp._get_num_qubits(None, [1, 0, 0])

    def test_params_arg_stored(self):
        vec = [1, 0]
        sp = StatePreparation(vec)
        assert sp._params_arg is vec

    def test_from_label_flag(self):
        assert StatePreparation("01")._from_label is True
        assert StatePreparation("01")._from_int is False

    def test_from_int_flag(self):
        sp = StatePreparation(3, num_qubits=2)
        assert sp._from_int is True
        assert sp._from_label is False

    def test_from_vector_flags(self):
        sp = StatePreparation([1, 0])
        assert sp._from_int is False
        assert sp._from_label is False

    def test_inverse_flag_stored(self):
        assert StatePreparation([1, 0])._inverse is False
        assert StatePreparation([1, 0], inverse=True)._inverse is True

    def test_definition_cached(self):
        sp = StatePreparation([1, 0, 0, 0])
        d1 = sp.definition
        d2 = sp.definition
        assert d1 is d2

    def test_three_qubit_ghz(self):
        vec = np.zeros(8, dtype=complex)
        vec[0] = vec[7] = 1 / math.sqrt(2)
        sp = StatePreparation(vec)
        sv = Statevector(sp.definition)
        np.testing.assert_allclose(sv.data, vec, atol=1e-8)

    def test_normalize_preserves_relative_phase(self):
        sp = StatePreparation([1, 1j], normalize=True)
        np.testing.assert_allclose(sp.params, [1 / math.sqrt(2), 1j / math.sqrt(2)])

    def test_unnormalized_message(self):
        with pytest.raises(QiskitError, match="not 1"):
            StatePreparation([1, 1])

    def test_num_qubits_error_message(self):
        with pytest.raises(QiskitError, match="num_qubits"):
            StatePreparation([1, 0], num_qubits=1)

    def test_broadcast_error_message(self):
        sp = StatePreparation([1, 0, 0, 0])
        q = QuantumRegister(3)
        with pytest.raises(QiskitError, match="expects 2"):
            list(sp.broadcast_arguments([q[:]], []))

    def test_validate_parameter_error_message(self):
        sp = StatePreparation([1, 0])
        with pytest.raises(CircuitError, match="invalid param label"):
            sp.validate_parameter("z")

    def test_validate_parameter_type_error_message(self):
        sp = StatePreparation([1, 0])
        with pytest.raises(CircuitError, match="invalid param type"):
            sp.validate_parameter(object())

    def test_int_too_many_bits_message(self):
        sp = StatePreparation(7, num_qubits=2)
        with pytest.raises(QiskitError, match="exceeds"):
            _ = sp.definition

    def test_inverse_of_inverse_roundtrip(self):
        # custom labels accumulate the " Dg" suffix on each inversion
        sp = StatePreparation([1, 0, 0, 0], label="foo")
        assert sp.inverse().label == "foo Dg"
        assert sp.inverse().inverse().label == "foo Dg"
        assert sp.inverse().inverse().name == "state_preparation"

    def test_inverse_from_int_roundtrip(self):
        sp = StatePreparation(5, num_qubits=3)
        inv = sp.inverse()
        assert inv._from_int is True
        assert inv.num_qubits == 3


class TestUniformSuperpositionExtra:
    def test_num_qubits_equal_log2(self):
        g = UniformSuperpositionGate(4, num_qubits=2)
        assert g.num_qubits == 2

    def test_num_qubits_larger(self):
        g = UniformSuperpositionGate(3, num_qubits=4)
        assert g.num_qubits == 4
        sv = Statevector(g.definition)
        expected = np.zeros(16, dtype=complex)
        expected[:3] = 1 / math.sqrt(3)
        np.testing.assert_allclose(sv.data, expected, atol=1e-8)

    def test_even_non_power_of_two_ops(self):
        g = UniformSuperpositionGate(6)
        names = [o.operation.name for o in g.definition.data]
        assert names == ["x", "h", "ry", "ch_o0"]

    def test_odd_non_power_of_two_ops(self):
        g = UniformSuperpositionGate(5)
        names = [o.operation.name for o in g.definition.data]
        assert names == ["x", "ry", "ch_o0", "ch_o0"]

    def test_params_stored(self):
        g = UniformSuperpositionGate(7)
        assert g.params == [7]

    def test_definition_cached(self):
        g = UniformSuperpositionGate(5)
        assert g.definition is g.definition

    def test_num_superpos_states_error_message(self):
        with pytest.raises(ValueError, match="greater than 1"):
            UniformSuperpositionGate(1)

    def test_num_qubits_error_message(self):
        with pytest.raises(ValueError, match="num_qubits must be an integer"):
            UniformSuperpositionGate(5, num_qubits=1)

    def test_large_m(self):
        g = UniformSuperpositionGate(100)
        assert g.num_qubits == 7
        sv = Statevector(g.definition)
        expected = np.zeros(128, dtype=complex)
        expected[:100] = 1 / math.sqrt(100)
        np.testing.assert_allclose(sv.data, expected, atol=1e-8)

    def test_normalization_invariant(self):
        for m in [2, 3, 5, 6, 7, 9, 11, 13]:
            g = UniformSuperpositionGate(m)
            sv = Statevector(g.definition)
            assert math.isclose(np.linalg.norm(sv.data), 1.0, abs_tol=1e-8)
