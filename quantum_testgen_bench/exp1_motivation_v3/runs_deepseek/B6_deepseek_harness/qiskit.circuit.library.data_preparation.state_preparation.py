"""Comprehensive, deterministic pytest suite for the installed module
``qiskit.circuit.library.data_preparation.state_preparation``.

The suite imports exclusively from the real installed package (never from
``target_source_readonly``) and is self-contained: no network access, no
external fixtures, and all randomness is seeded.
"""

import math

import numpy as np
import pytest

from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import (
    StatePreparation,
    UniformSuperpositionGate,
    _EPS,
)
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Single-qubit target states for every accepted Pauli-eigenstate label.
_LABEL_STATES = {
    "0": np.array([1.0, 0.0], dtype=complex),
    "1": np.array([0.0, 1.0], dtype=complex),
    "+": np.array([1.0, 1.0], dtype=complex) / np.sqrt(2),
    "-": np.array([1.0, -1.0], dtype=complex) / np.sqrt(2),
    "r": np.array([1.0, 1.0j], dtype=complex) / np.sqrt(2),
    "l": np.array([1.0, -1.0j], dtype=complex) / np.sqrt(2),
}


def label_statevector(label):
    """Return the expected little-endian statevector for a label string.

    For a label string ``s`` of length ``n``, qubit ``i`` receives ``s[n-1-i]``
    (the constructor iterates over ``reversed(params)``), so the tensor factor
    order is ``s[0] (x) s[1] (x) ... (x) s[n-1]``.
    """
    state = np.array([1.0], dtype=complex)
    for char in label:
        state = np.kron(state, _LABEL_STATES[char])
    return state


def prepared_statevector(gate):
    """Statevector produced by a gate definition applied to |0...0>."""
    return Statevector(gate.definition).data


def random_unit_vector(dim, seed):
    """Deterministic complex unit vector of the given dimension."""
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return vector / np.linalg.norm(vector)


# ---------------------------------------------------------------------------
# Module level constants
# ---------------------------------------------------------------------------


def test_eps_constant_value():
    assert _EPS == 1e-10


# ---------------------------------------------------------------------------
# StatePreparation: construction metadata
# ---------------------------------------------------------------------------


class TestStatePreparationInit:
    def test_default_label_and_name(self):
        prep = StatePreparation("0")
        assert prep.name == "state_preparation"
        assert prep.label == "State Preparation"

    def test_inverse_label_and_name(self):
        prep = StatePreparation("0", inverse=True)
        assert prep.name == "state_preparation_dg"
        assert prep.label == "State Preparation Dg"

    def test_custom_label(self):
        prep = StatePreparation("0", label="My Prep")
        assert prep.label == "My Prep"
        assert prep.name == "state_preparation"

    def test_custom_label_inverse_suffix(self):
        prep = StatePreparation("0", label="My Prep", inverse=True)
        assert prep.label == "My Prep Dg"

    @pytest.mark.parametrize("label", ["0", "1", "+", "-", "r", "l", "01", "+-rl", "0000"])
    def test_label_num_qubits_is_string_length(self, label):
        prep = StatePreparation(label)
        assert prep.num_qubits == len(label)

    @pytest.mark.parametrize("label", ["0", "1", "+", "-", "r", "l"])
    def test_label_params_preserved_as_characters(self, label):
        prep = StatePreparation(label)
        assert list(prep.params) == [label]
        assert prep._from_label is True
        assert prep._from_int is False

    def test_statevector_input_unwrapped_to_data(self):
        vector = np.array([1, 0, 0, 0], dtype=complex)
        prep = StatePreparation(Statevector(vector))
        assert prep.num_qubits == 2
        assert prep._from_label is False
        assert prep._from_int is False
        np.testing.assert_allclose(np.array(prep.params), vector)

    def test_numpy_array_input(self):
        vector = np.array([0, 1, 0, 0], dtype=complex)
        prep = StatePreparation(vector)
        assert prep.num_qubits == 2
        np.testing.assert_allclose(prepared_statevector(prep), vector, atol=1e-8)

    def test_tuple_input_is_treated_as_vector(self):
        prep = StatePreparation((1 / np.sqrt(2), 1 / np.sqrt(2)))
        assert prep.num_qubits == 1
        assert prep._from_label is False
        assert prep._from_int is False

    @pytest.mark.parametrize(
        "value,expected",
        [(1, 1), (2, 2), (3, 2), (4, 3), (5, 3), (7, 3), (8, 4), (9, 4), (16, 5)],
    )
    def test_int_default_num_qubits(self, value, expected):
        prep = StatePreparation(value)
        assert prep.num_qubits == expected
        assert prep._from_int is True
        assert prep._from_label is False

    def test_int_params_boxed_as_single_complex(self):
        prep = StatePreparation(5)
        assert prep.params == [(5 + 0j)]

    def test_int_float_equivalence_for_num_qubits(self):
        # num_qubits must be an *exact* int (a str/list/float is rejected).
        with pytest.raises(QiskitError):
            StatePreparation(3, num_qubits=4.0)

    @pytest.mark.parametrize("bad_num_qubits", [1, 2, 4])
    def test_num_qubits_with_label_raises(self, bad_num_qubits):
        with pytest.raises(QiskitError, match="only be used when params is an integer"):
            StatePreparation("01", num_qubits=bad_num_qubits)

    def test_num_qubits_with_vector_raises(self):
        with pytest.raises(QiskitError, match="only be used when params is an integer"):
            StatePreparation([1, 0], num_qubits=1)

    def test_num_qubits_with_statevector_raises(self):
        with pytest.raises(QiskitError, match="only be used when params is an integer"):
            StatePreparation(Statevector([1, 0]), num_qubits=1)

    def test_params_arg_is_stored_verbatim(self):
        original = [0.5, 0.5, 0.5, 0.5]
        prep = StatePreparation(original)
        assert prep._params_arg is original

    def test_gate_is_pickle_free_instruction_metadata(self):
        prep = StatePreparation([1, 0])
        assert prep.num_clbits == 0


# ---------------------------------------------------------------------------
# StatePreparation: from labels
# ---------------------------------------------------------------------------


class TestStatePreparationFromLabel:
    @pytest.mark.parametrize("label", ["0", "1", "+", "-", "r", "l"])
    def test_single_label_prepares_expected_state(self, label):
        prep = StatePreparation(label)
        np.testing.assert_allclose(
            prepared_statevector(prep), label_statevector(label), atol=1e-12
        )

    @pytest.mark.parametrize("label", ["01", "10", "11", "00"])
    def test_two_qubit_label_prepares_expected_state(self, label):
        prep = StatePreparation(label)
        np.testing.assert_allclose(
            prepared_statevector(prep), label_statevector(label), atol=1e-12
        )

    def test_multi_char_label_prepares_tensor_product(self):
        label = "+-rl"
        prep = StatePreparation(label)
        np.testing.assert_allclose(
            prepared_statevector(prep), label_statevector(label), atol=1e-10
        )

    def test_full_alphabet_label_prepares_tensor_product(self):
        label = "01+-rl"
        prep = StatePreparation(label)
        assert prep.num_qubits == 6
        np.testing.assert_allclose(
            prepared_statevector(prep), label_statevector(label), atol=1e-10
        )

    def test_inverse_label_definition_ops_are_reversed_and_adjointed(self):
        prep = StatePreparation("r+", inverse=True)
        # Forward "r+" is H(q0), H(q1), S(q1); the inverse reverses the order and
        # replaces S by its adjoint Sdg.
        assert [item.operation.name for item in prep.definition.data] == ["sdg", "h", "h"]

    @pytest.mark.parametrize(
        "label,expected_ops",
        [
            ("0", []),
            ("1", ["x"]),
            ("+", ["h"]),
            ("-", ["x", "h"]),
            ("r", ["h", "s"]),
            ("l", ["h", "sdg"]),
        ],
    )
    def test_label_gate_sequences(self, label, expected_ops):
        prep = StatePreparation(label)
        assert [item.operation.name for item in prep.definition.data] == expected_ops

    def test_label_qubit_order_is_reversed(self):
        # '01' -> qubit 0 is |1>, qubit 1 is |0> -> basis index 1.
        prep = StatePreparation("01")
        expected = np.zeros(4, dtype=complex)
        expected[1] = 1.0
        np.testing.assert_allclose(prepared_statevector(prep), expected, atol=1e-12)

    def test_all_zero_label_is_empty_definition(self):
        prep = StatePreparation("000")
        assert len(prep.definition.data) == 0
        np.testing.assert_allclose(
            prepared_statevector(prep), np.array([1, 0, 0, 0, 0, 0, 0, 0]), atol=1e-12
        )

    def test_label_definition_is_named_init_def(self):
        prep = StatePreparation("01")
        assert prep.definition.name == "init_def"


# ---------------------------------------------------------------------------
# StatePreparation: from integers
# ---------------------------------------------------------------------------


class TestStatePreparationFromInt:
    @pytest.mark.parametrize("value", [1, 2, 3, 4, 5, 6, 7, 8, 13])
    def test_int_prepares_computational_basis_state(self, value):
        prep = StatePreparation(value)
        expected = np.zeros(2**prep.num_qubits, dtype=complex)
        expected[value] = 1.0
        np.testing.assert_allclose(prepared_statevector(prep), expected, atol=1e-12)

    @pytest.mark.parametrize("num_qubits", [3, 4, 5, 8])
    def test_int_with_explicit_num_qubits(self, num_qubits):
        prep = StatePreparation(5, num_qubits=num_qubits)
        assert prep.num_qubits == num_qubits
        expected = np.zeros(2**num_qubits, dtype=complex)
        expected[5] = 1.0
        np.testing.assert_allclose(prepared_statevector(prep), expected, atol=1e-12)

    @pytest.mark.parametrize("num_qubits", [3, 4])
    def test_int_x_gates_on_set_bits(self, num_qubits):
        value = 5  # binary 101
        prep = StatePreparation(value, num_qubits=num_qubits)
        x_qubits = sorted(
            item.qubits[0]._index for item in prep.definition.data if item.operation.name == "x"
        )
        expected_qubits = [bit for bit in range(num_qubits) if value >> bit & 1]
        assert x_qubits == expected_qubits
        assert all(item.operation.name == "x" for item in prep.definition.data)

    def test_int_definition_named_init_def(self):
        prep = StatePreparation(2)
        assert prep.definition.name == "init_def"

    def test_int_too_large_for_num_qubits_raises_on_define(self):
        prep = StatePreparation(8, num_qubits=3)  # 1000 needs 4 bits
        with pytest.raises(QiskitError, match="exceeds the"):
            _ = prep.definition

    def test_int_overflow_error_reports_bit_counts(self):
        prep = StatePreparation(8, num_qubits=3)
        with pytest.raises(QiskitError) as excinfo:
            _ = prep.definition
        message = str(excinfo.value)
        assert "4 bits" in message
        assert "3" in message

    @pytest.mark.parametrize("value,num_qubits", [(2, 2), (4, 3), (6, 3), (7, 3)])
    def test_int_that_fits_exactly_is_accepted(self, value, num_qubits):
        prep = StatePreparation(value, num_qubits=num_qubits)
        expected = np.zeros(2**num_qubits, dtype=complex)
        expected[value] = 1.0
        np.testing.assert_allclose(prepared_statevector(prep), expected, atol=1e-12)

    @pytest.mark.parametrize("value", [0, -1, -7])
    def test_int_non_positive_without_num_qubits_raises_value_error(self, value):
        with pytest.raises(ValueError):
            StatePreparation(value)

    def test_int_zero_with_explicit_num_qubits_gives_all_zero_state(self):
        prep = StatePreparation(0, num_qubits=3)
        assert prep.num_qubits == 3
        assert len(prep.definition.data) == 0
        assert prepared_statevector(prep)[0] == 1

    def test_int_x_gates_only_because_x_is_self_inverse(self):
        # Even for inverse=True the integer path keeps the same X-only circuit.
        forward = StatePreparation(5)
        backward = StatePreparation(5, inverse=True)
        np.testing.assert_allclose(
            Operator(forward.definition).data, Operator(backward.definition).data, atol=1e-12
        )


# ---------------------------------------------------------------------------
# StatePreparation: from amplitude vectors
# ---------------------------------------------------------------------------


class TestStatePreparationFromVector:
    def test_simple_vector_metadata_and_state(self):
        vector = [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
        prep = StatePreparation(vector)
        assert prep.num_qubits == 2
        assert prep._from_label is False
        assert prep._from_int is False
        np.testing.assert_allclose(prepared_statevector(prep), vector, atol=1e-10)

    @pytest.mark.parametrize("dim", [2, 4, 8, 16])
    def test_random_complex_unit_vector_is_prepared(self, dim):
        vector = random_unit_vector(dim, seed=1000 + dim)
        prep = StatePreparation(list(vector))
        assert prep.num_qubits == int(math.log2(dim))
        np.testing.assert_allclose(prepared_statevector(prep), vector, atol=1e-8)

    def test_complex_phases_are_preserved(self):
        vector = np.array([0.5, 0.5j, -0.5, 0.5j], dtype=complex)
        prep = StatePreparation(vector)
        np.testing.assert_allclose(prepared_statevector(prep), vector, atol=1e-10)

    def test_global_phase_is_preserved(self):
        vector = np.array([0.5, 0.5j, -0.5, 0.5j], dtype=complex)
        phased = vector * np.exp(1j * 0.7)
        prep = StatePreparation(list(phased))
        np.testing.assert_allclose(prepared_statevector(prep), phased, atol=1e-10)

    def test_integer_valued_list_is_accepted(self):
        prep = StatePreparation([1, 0, 0, 0])
        np.testing.assert_allclose(
            prepared_statevector(prep), np.array([1, 0, 0, 0], dtype=complex), atol=1e-10
        )

    def test_stored_params_are_complex(self):
        prep = StatePreparation([1, 0, 0, 0])
        assert all(isinstance(param, complex) for param in prep.params)

    @pytest.mark.parametrize("length", [3, 5, 6, 7, 9, 12])
    def test_non_power_of_two_length_raises(self, length):
        with pytest.raises(QiskitError, match="positive power of 2"):
            StatePreparation([1.0] + [0.0] * (length - 1))

    def test_single_element_length_raises(self):
        with pytest.raises(QiskitError, match="positive power of 2"):
            StatePreparation([1.0])

    def test_empty_vector_raises_norm_error(self):
        with pytest.raises(QiskitError, match="Sum of amplitudes-squared is not 1"):
            StatePreparation([])

    def test_unnormalized_vector_raises(self):
        with pytest.raises(QiskitError, match="Sum of amplitudes-squared is not 1, but"):
            StatePreparation([1.0, 1.0])

    def test_unnormalized_vector_error_reports_norm(self):
        with pytest.raises(QiskitError) as excinfo:
            StatePreparation([3.0, 4.0])
        assert "5.0" in str(excinfo.value)

    def test_normalize_true_normalizes_input(self):
        prep = StatePreparation([3.0, 4.0], normalize=True)
        np.testing.assert_allclose(
            prepared_statevector(prep), np.array([0.6, 0.8]), atol=1e-10
        )

    def test_normalize_true_scales_by_global_norm(self):
        vector = np.array([2.0, 2.0j], dtype=complex)
        prep = StatePreparation(vector, normalize=True)
        expected = vector / np.linalg.norm(vector)
        np.testing.assert_allclose(prepared_statevector(prep), expected, atol=1e-10)

    def test_near_unit_vector_within_tolerance_is_accepted(self):
        prep = StatePreparation([1.0, 1e-12])
        assert prep.num_qubits == 1

    def test_vector_length_just_above_tolerance_raises(self):
        # norm = sqrt(1 + 1e-8) ~= 1 + 5e-9, which exceeds the 1e-10 tolerance.
        with pytest.raises(QiskitError):
            StatePreparation([1.0, 1e-4])

    def test_normalize_does_not_mutate_input_list(self):
        vector = [3.0, 4.0]
        StatePreparation(vector, normalize=True)
        assert vector == [3.0, 4.0]

    def test_zero_vector_with_normalize_raises(self):
        # Dividing by a zero norm yields NaN amplitudes; Isometry rejects them.
        with np.errstate(invalid="ignore", divide="ignore"):
            prep = StatePreparation([0.0, 0.0], normalize=True)
            assert all(np.isnan(param.real) for param in prep.params)
            with pytest.raises(QiskitError, match="non orthonormal"):
                _ = prep.definition


# ---------------------------------------------------------------------------
# StatePreparation: num_qubits helper
# ---------------------------------------------------------------------------


class TestGetNumQubits:
    def test_from_string_uses_length(self):
        prep = StatePreparation("0")
        assert prep._get_num_qubits(3, "abcdefgh") == 8

    def test_from_int_without_hint(self):
        prep = StatePreparation(1)
        assert prep._get_num_qubits(None, 5) == 3
        assert prep._get_num_qubits(None, 8) == 4

    def test_from_int_with_hint_preserved(self):
        prep = StatePreparation(1)
        assert prep._get_num_qubits(7, 4) == 7

    def test_from_vector(self):
        prep = StatePreparation("0")
        assert prep._get_num_qubits(None, [0, 1, 0, 0]) == 2

    @pytest.mark.parametrize("bad_length", [3, 5, 1, 6])
    def test_from_bad_vector_length_raises(self, bad_length):
        prep = StatePreparation("0")
        with pytest.raises(QiskitError, match="positive power of 2"):
            prep._get_num_qubits(None, [0.0] * bad_length)


# ---------------------------------------------------------------------------
# StatePreparation: inverse
# ---------------------------------------------------------------------------


class TestStatePreparationInverse:
    @pytest.mark.parametrize("label", ["01", "+-", "rl"])
    def test_inverse_flag_definition_is_adjoint(self, label):
        forward = StatePreparation(label)
        backward = StatePreparation(label, inverse=True)
        np.testing.assert_allclose(
            Operator(backward.definition).data,
            Operator(forward.definition).data.conj().T,
            atol=1e-10,
        )

    def test_inverse_flag_metadata(self):
        prep = StatePreparation([1, 0], inverse=True)
        assert prep._inverse is True
        assert prep.name == "state_preparation_dg"
        assert prep.label == "State Preparation Dg"

    def test_inverse_method_toggles_flag(self):
        prep = StatePreparation([1, 0])
        inverted = prep.inverse()
        assert isinstance(inverted, StatePreparation)
        assert inverted._inverse is True
        assert inverted.num_qubits == prep.num_qubits

    def test_inverse_method_default_label_roundtrip(self):
        prep = StatePreparation([1, 0])
        double = prep.inverse().inverse()
        assert double._inverse is False
        assert double.label == "State Preparation"
        assert double.name == "state_preparation"

    def test_inverse_method_uses_default_label_for_inverse_default(self):
        prep = StatePreparation([1, 0], inverse=True)
        inverted = prep.inverse()
        assert inverted.label == "State Preparation"
        assert inverted._inverse is False

    def test_inverse_method_preserves_custom_label_with_suffix(self):
        prep = StatePreparation([1, 0], label="Custom")
        inverted = prep.inverse()
        assert inverted.label == "Custom Dg"

    def test_inverse_method_double_custom_label(self):
        prep = StatePreparation([1, 0], label="Custom")
        double = prep.inverse().inverse()
        assert double.label == "Custom Dg"

    def test_inverse_method_from_int_keeps_num_qubits(self):
        prep = StatePreparation(3, num_qubits=6)
        inverted = prep.inverse()
        assert inverted.num_qubits == 6
        assert inverted._inverse is True
        assert inverted.params == [(3 + 0j)]

    def test_inverse_method_vector_definition_is_adjoint(self):
        vector = random_unit_vector(4, seed=7)
        prep = StatePreparation(list(vector))
        inverted = prep.inverse()
        np.testing.assert_allclose(
            Operator(inverted.definition).data,
            Operator(prep.definition).data.conj().T,
            atol=1e-8,
        )

    def test_inverse_method_accepts_annotated_argument(self):
        inverted = StatePreparation([1, 0]).inverse(annotated=True)
        assert inverted._inverse is True

    def test_inverse_method_on_normalized_input_raises_due_to_raw_params(self):
        # inverse() replays the *raw* (unnormalized) params without normalize=True.
        prep = StatePreparation([1.0, 1.0], normalize=True)
        with pytest.raises(QiskitError, match="Sum of amplitudes-squared is not 1"):
            prep.inverse()

    def test_inverse_flag_definitions_are_unitary(self):
        for prep in (
            StatePreparation("+-"),
            StatePreparation([1, 0, 0, 0]),
            StatePreparation(3),
        ):
            operator = Operator(prep.definition)
            np.testing.assert_allclose(
                operator.data @ operator.data.conj().T, np.eye(2**prep.num_qubits), atol=1e-10
            )


# ---------------------------------------------------------------------------
# StatePreparation: broadcast_arguments
# ---------------------------------------------------------------------------


class TestBroadcastArguments:
    def test_flat_qargs_yielded(self):
        prep = StatePreparation("01")
        result = list(prep.broadcast_arguments([[0, 1]], []))
        assert result == [([0, 1], [])]

    def test_nested_qargs_are_flattened(self):
        prep = StatePreparation("01")
        result = list(prep.broadcast_arguments([[0], [1]], []))
        assert result == [([0, 1], [])]

    def test_cargs_are_ignored(self):
        prep = StatePreparation("01")
        result = list(prep.broadcast_arguments([[0, 1]], [[0], [1]]))
        assert result == [([0, 1], [])]

    @pytest.mark.parametrize("qargs", [[[0]], [[0, 1, 2]]])
    def test_wrong_number_of_qubits_raises(self, qargs):
        prep = StatePreparation("01")
        with pytest.raises(QiskitError, match="expects 2"):
            list(prep.broadcast_arguments(qargs, []))

    def test_error_message_reports_provided_count(self):
        prep = StatePreparation("01")
        with pytest.raises(QiskitError) as excinfo:
            list(prep.broadcast_arguments([[0], [1], [2]], []))
        assert "3 were provided" in str(excinfo.value)

    def test_broadcast_arguments_returns_generator(self):
        import types

        prep = StatePreparation("01")
        assert isinstance(prep.broadcast_arguments([[0, 1]], []), types.GeneratorType)


# ---------------------------------------------------------------------------
# StatePreparation: validate_parameter
# ---------------------------------------------------------------------------


class TestValidateParameter:
    @pytest.mark.parametrize("parameter", ["0", "1", "+", "-", "l", "r"])
    def test_valid_string_labels_pass_through(self, parameter):
        prep = StatePreparation("0")
        assert prep.validate_parameter(parameter) == parameter

    @pytest.mark.parametrize("parameter", ["2", "x", "", "R", "L", " "])
    def test_invalid_string_label_raises(self, parameter):
        prep = StatePreparation("0")
        with pytest.raises(CircuitError, match="invalid param label"):
            prep.validate_parameter(parameter)

    @pytest.mark.parametrize(
        "parameter,expected",
        [(5, 5 + 0j), (1.5, 1.5 + 0j), (1 + 2j, 1 + 2j), (-3, -3 + 0j), (0, 0j)],
    )
    def test_numeric_parameters_become_complex(self, parameter, expected):
        prep = StatePreparation("0")
        result = prep.validate_parameter(parameter)
        assert isinstance(result, complex)
        assert result == expected

    @pytest.mark.parametrize(
        "parameter", [np.float64(2.5), np.int64(4), np.complex128(1 - 1j), np.float32(0.5)]
    )
    def test_numpy_numbers_become_complex(self, parameter):
        prep = StatePreparation("0")
        result = prep.validate_parameter(parameter)
        assert isinstance(result, complex)
        assert result == complex(parameter.item())

    @pytest.mark.parametrize("parameter", [None, [1, 2], (1,), {"a": 1}, object()])
    def test_invalid_types_raise(self, parameter):
        prep = StatePreparation("0")
        with pytest.raises(CircuitError, match="invalid param type"):
            prep.validate_parameter(parameter)


# ---------------------------------------------------------------------------
# StatePreparation: misc methods
# ---------------------------------------------------------------------------


class TestStatePreparationMisc:
    def test_return_repeat_builds_named_gate(self):
        prep = StatePreparation("01")
        repeated = prep._return_repeat(3)
        assert repeated.name == "state_preparation*3"
        assert repeated.num_qubits == 2
        assert repeated.params == []

    def test_return_repeat_uses_inverse_name(self):
        prep = StatePreparation("01", inverse=True)
        assert prep._return_repeat(2).name == "state_preparation_dg*2"

    def test_equality_of_identical_preparations(self):
        vector = [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
        assert StatePreparation(vector) == StatePreparation(vector)

    def test_equality_distinguishes_inverse(self):
        vector = [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]
        assert StatePreparation(vector) != StatePreparation(vector, inverse=True)

    def test_definition_dispatch_for_each_input_kind(self):
        label_prep = StatePreparation("01")
        int_prep = StatePreparation(3)
        vector_prep = StatePreparation([1, 0, 0, 0])
        assert (label_prep._from_label, label_prep._from_int) == (True, False)
        assert (int_prep._from_label, int_prep._from_int) == (False, True)
        assert (vector_prep._from_label, vector_prep._from_int) == (False, False)
        for prep in (label_prep, int_prep, vector_prep):
            assert prep.definition is not None

    def test_definition_qubit_count_matches_num_qubits(self):
        for prep in (
            StatePreparation("0101"),
            StatePreparation(3, num_qubits=5),
            StatePreparation([0, 1, 0, 0]),
        ):
            assert prep.definition.num_qubits == prep.num_qubits

    def test_definition_is_cached_across_accesses(self):
        prep = StatePreparation("01")
        assert prep.definition is prep.definition

    def test_inverse_preserves_params_arg_identity(self):
        original = [1, 0, 0, 0]
        prep = StatePreparation(original)
        assert prep.inverse()._params_arg is original

    def test_validate_parameter_bool_is_int_subclass(self):
        prep = StatePreparation("0")
        result = prep.validate_parameter(True)
        assert isinstance(result, complex)
        assert result == 1 + 0j


# ---------------------------------------------------------------------------
# StatePreparation: circuit integration
# ---------------------------------------------------------------------------


class TestStatePreparationCircuitIntegration:
    def test_append_inside_quantum_circuit(self):
        from qiskit.circuit import QuantumCircuit

        vector = random_unit_vector(4, seed=42)
        circuit = QuantumCircuit(2)
        circuit.append(StatePreparation(list(vector)), [0, 1])
        np.testing.assert_allclose(Statevector(circuit).data, vector, atol=1e-8)

    def test_inverse_undoes_state_preparation(self):
        from qiskit.circuit import QuantumCircuit

        vector = random_unit_vector(4, seed=11)
        circuit = QuantumCircuit(2)
        circuit.append(StatePreparation(list(vector)), [0, 1])
        circuit.append(StatePreparation(list(vector)).inverse(), [0, 1])
        np.testing.assert_allclose(
            Statevector(circuit).data, np.array([1, 0, 0, 0], dtype=complex), atol=1e-8
        )

    def test_label_gate_appended_on_reversed_wires(self):
        from qiskit.circuit import QuantumCircuit

        circuit = QuantumCircuit(2)
        circuit.append(StatePreparation("01"), [0, 1])
        expected = np.zeros(4, dtype=complex)
        expected[1] = 1.0
        np.testing.assert_allclose(Statevector(circuit).data, expected, atol=1e-12)

    def test_int_gate_appended_with_extra_qubits(self):
        from qiskit.circuit import QuantumCircuit

        circuit = QuantumCircuit(4)
        circuit.append(StatePreparation(5, num_qubits=4), [0, 1, 2, 3])
        expected = np.zeros(16, dtype=complex)
        expected[5] = 1.0
        np.testing.assert_allclose(Statevector(circuit).data, expected, atol=1e-12)


# ---------------------------------------------------------------------------
# UniformSuperpositionGate
# ---------------------------------------------------------------------------


class TestUniformSuperpositionGateInit:
    def test_default_arguments(self):
        gate = UniformSuperpositionGate()
        assert gate.name == "USup"
        assert gate.num_qubits == 1
        assert gate.params == [2]

    def test_metadata_for_explicit_value(self):
        gate = UniformSuperpositionGate(5)
        assert gate.name == "USup"
        assert gate.num_qubits == 3
        assert gate.params == [5]

    @pytest.mark.parametrize(
        "value,expected_qubits",
        [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4), (16, 4), (17, 5), (32, 5)],
    )
    def test_auto_num_qubits_is_ceiling_log2(self, value, expected_qubits):
        gate = UniformSuperpositionGate(value)
        assert gate.num_qubits == expected_qubits

    def test_explicit_none_num_qubits_matches_auto(self):
        explicit = UniformSuperpositionGate(11, None)
        auto = UniformSuperpositionGate(11)
        assert explicit.num_qubits == auto.num_qubits == 4

    @pytest.mark.parametrize("bad_value", [1, 0, -1, -2, -100])
    def test_num_superpos_states_at_most_one_raises(self, bad_value):
        with pytest.raises(ValueError, match="greater than 1"):
            UniformSuperpositionGate(bad_value)

    @pytest.mark.parametrize("value,num_qubits", [(3, 2), (3, 5), (5, 3), (6, 4), (7, 4), (2, 1)])
    def test_explicit_num_qubits_ge_log2_is_accepted(self, value, num_qubits):
        gate = UniformSuperpositionGate(value, num_qubits)
        assert gate.num_qubits == num_qubits

    @pytest.mark.parametrize(
        "value,num_qubits", [(3, 1), (3, 0), (3, -1), (5, 2), (8, 2), (9, 3), (2, 0)]
    )
    def test_explicit_num_qubits_too_small_raises(self, value, num_qubits):
        with pytest.raises(ValueError, match="log2"):
            UniformSuperpositionGate(value, num_qubits)

    @pytest.mark.parametrize("value,num_qubits", [(3, 1.5), (3, 2.0), (5, 3.0), (3, "2")])
    def test_non_integer_num_qubits_raises(self, value, num_qubits):
        with pytest.raises(ValueError, match="log2"):
            UniformSuperpositionGate(value, num_qubits)


class TestUniformSuperpositionGateDefinition:
    @pytest.mark.parametrize("value", [2, 4, 8, 16])
    def test_power_of_two_uses_only_hadamards(self, value):
        gate = UniformSuperpositionGate(value)
        operations = [item.operation.name for item in gate.definition.data]
        assert operations == ["h"] * int(math.log2(value))
        qubit_indices = sorted(item.qubits[0]._index for item in gate.definition.data)
        assert qubit_indices == list(range(int(math.log2(value))))

    @pytest.mark.parametrize("value", [3, 5, 6, 7, 9, 10, 11, 12, 13, 17, 31])
    def test_non_power_of_two_uses_rotation_gates(self, value):
        gate = UniformSuperpositionGate(value)
        names = {item.operation.name for item in gate.definition.data}
        assert "ry" in names  # the binary decomposition always starts with RY

    @pytest.mark.parametrize("value", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 31, 32])
    def test_prepares_uniform_superposition(self, value):
        gate = UniformSuperpositionGate(value)
        state = prepared_statevector(gate)
        expected = np.zeros(2**gate.num_qubits, dtype=complex)
        expected[:value] = 1 / np.sqrt(value)
        np.testing.assert_allclose(state, expected, atol=1e-10)

    @pytest.mark.parametrize("value,num_qubits", [(3, 4), (5, 5), (6, 4), (9, 6), (12, 8)])
    def test_explicit_larger_num_qubits_pads_zeros(self, value, num_qubits):
        gate = UniformSuperpositionGate(value, num_qubits)
        state = prepared_statevector(gate)
        expected = np.zeros(2**num_qubits, dtype=complex)
        expected[:value] = 1 / np.sqrt(value)
        np.testing.assert_allclose(state, expected, atol=1e-10)

    @pytest.mark.parametrize("value", [2, 3, 5, 6, 7, 9, 12, 17])
    def test_definition_is_unitary(self, value):
        gate = UniformSuperpositionGate(value)
        operator = Operator(gate.definition)
        np.testing.assert_allclose(
            operator.data @ operator.data.conj().T, np.eye(2**gate.num_qubits), atol=1e-10
        )

    @pytest.mark.parametrize("value", [3, 5, 6, 7, 9, 12, 17])
    def test_number_of_nonzero_amplitudes_equals_value(self, value):
        gate = UniformSuperpositionGate(value)
        probabilities = np.abs(prepared_statevector(gate)) ** 2
        assert int(np.count_nonzero(probabilities > 1e-12)) == value
        np.testing.assert_allclose(probabilities[:value], 1 / value, atol=1e-10)
        np.testing.assert_allclose(probabilities[value:], 0.0, atol=1e-12)

    def test_definition_is_named_and_sized(self):
        gate = UniformSuperpositionGate(6)
        assert gate.definition.num_qubits == 3

    def test_definition_repeated_access_is_stable(self):
        gate = UniformSuperpositionGate(11)
        first = [item.operation.name for item in gate.definition.data]
        second = [item.operation.name for item in gate.definition.data]
        assert first == second

    def test_params_are_not_mutated_by_definition(self):
        gate = UniformSuperpositionGate(13)
        before = list(gate.params)
        _ = gate.definition
        assert list(gate.params) == before == [13]

    def test_power_of_two_hadamard_width_for_32(self):
        gate = UniformSuperpositionGate(32)
        assert gate.num_qubits == 5
        assert [item.operation.name for item in gate.definition.data] == ["h"] * 5

    def test_float_num_superpos_states_construction_then_define_raises(self):
        # A float passes the numeric guards but breaks the bitwise power-of-two
        # test inside ``_define``.
        gate = UniformSuperpositionGate(2.0)
        with pytest.raises(TypeError):
            _ = gate.definition

    @pytest.mark.parametrize("value", [2, 3, 4, 5, 8, 12])
    def test_gate_can_be_appended_to_circuit(self, value):
        from qiskit.circuit import QuantumCircuit

        gate = UniformSuperpositionGate(value)
        circuit = QuantumCircuit(gate.num_qubits)
        circuit.append(gate, list(range(gate.num_qubits)))
        expected = np.zeros(2**gate.num_qubits, dtype=complex)
        expected[:value] = 1 / np.sqrt(value)
        np.testing.assert_allclose(Statevector(circuit).data, expected, atol=1e-10)
