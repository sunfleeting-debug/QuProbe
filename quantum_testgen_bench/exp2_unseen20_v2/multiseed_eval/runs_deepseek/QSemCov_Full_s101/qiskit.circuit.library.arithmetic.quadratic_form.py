from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _apply_gate_to_basis(gate, input_bits):
    """Apply gate to computational basis state |input_bits> on input register,
    result register initialized to |0...0>. Return statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """Compute the expected phase 2*pi * f(x) / 2^num_result_qubits."""
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_required_result_qubits_small_positive_s0_1():
    assert QuadraticFormGate.required_result_qubits([], [1], 0) == 2

def test_required_result_qubits_larger_s0_2():
    assert QuadraticFormGate.required_result_qubits([], [3], 0) == 3

def test_required_result_qubits_negative_s0_3():
    assert QuadraticFormGate.required_result_qubits([], [-3], 0) == 3

def test_required_result_qubits_quadratic_s0_4():
    q = [[0, 1], [1, 0]]
    assert QuadraticFormGate.required_result_qubits(q, [], 0) == 3

def test_required_result_qubits_offset_s0_5():
    assert QuadraticFormGate.required_result_qubits([], [], 5) == 4

def test_required_result_qubits_mixed_s0_6():
    q = [[1, 2], [3, 4]]
    lin = [5, -6]
    off = -7
    assert QuadraticFormGate.required_result_qubits(q, lin, off) == 5

def test_required_result_qubits_static_matches_gate_s0_7():
    q = [[1, 0], [0, 1]]
    lin = [2, 3]
    off = 1
    assert QuadraticForm.required_result_qubits(q, lin, off) == QuadraticFormGate.required_result_qubits(q, lin, off)

def test_gate_mismatched_sizes_raises_s0_8():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_gate_explicit_num_result_qubits_s0_9():
    gate = QuadraticFormGate(num_result_qubits=4, linear=[1])
    assert gate.num_result_qubits == 4
    assert gate.num_qubits == 1 + 4

def test_gate_attributes_stored_s0_10():
    q = [[1, 2], [3, 4]]
    lin = [5, 6]
    gate = QuadraticFormGate(quadratic=q, linear=lin, offset=7)
    assert gate.quadratic == q
    assert gate.linear == lin
    assert gate.offset == 7
    assert gate.num_input_qubits == 2

def test_gate_validate_parameter_scalar_s0_11():
    gate = QuadraticFormGate()
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(1.5)) == 1.5

def test_gate_validate_parameter_sequence_s0_12():
    gate = QuadraticFormGate()
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_gate_validate_parameter_invalid_raises_s0_13():
    gate = QuadraticFormGate()
    with pytest.raises(CircuitError):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_gate_definition_structure_s0_14():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=1)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_mismatched_raises_s0_15():
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 2], [3, 4]], linear=[1])

def test_quadratic_form_parameterized_without_num_result_raises_s0_16():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match='parameterized'):
            QuadraticForm(linear=[theta])

def test_quadratic_form_parameterized_with_num_result_ok_s0_17():
    theta = Parameter('theta')
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(num_result_qubits=3, linear=[theta])
    assert qf.num_qubits == 1 + 3

def test_quadratic_form_required_result_qubits_static_s0_18():
    assert QuadraticForm.required_result_qubits([], [3], 0) == 3

def test_gate_definition_contains_qft_s0_19():
    gate = QuadraticFormGate(linear=[1])
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert any(('qft' in n.lower() for n in names))

def test_gate_definition_contains_phase_gates_s0_20():
    gate = QuadraticFormGate(linear=[1], offset=1)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' in names
    assert 'cp' in names

def test_gate_no_phase_gates_when_zero_s0_21():
    gate = QuadraticFormGate(linear=[0], offset=0)
    defn = gate.definition
    names = [inst.operation.name for inst in defn.data]
    assert 'p' not in names
    assert 'cp' not in names
    assert 'mcp' not in names

def test_gate_num_qubits_consistency_s0_22():
    for n_res in [1, 2, 3, 4]:
        gate = QuadraticFormGate(num_result_qubits=n_res, linear=[1])
        assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
        assert gate.num_qubits == 1 + n_res

def test_gate_label_s0_23():
    gate = QuadraticFormGate(label='my_label')
    assert gate.label == 'my_label'

def test_gate_parameter_expression_accepted_s0_24():
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=3, linear=[theta])
    assert gate.num_qubits == 1 + 3
    assert isinstance(gate.linear[0], ParameterExpression)

def test_quadratic_form_little_endian_false_s0_25():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm(linear=[1], little_endian=False)
    assert qf.num_qubits == 3

def test_gate_definition_qubit_count_s0_26():
    gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    defn = gate.definition
    assert defn.num_qubits == gate.num_qubits
    assert defn.num_clbits == 0

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _apply_gate_to_basis_s1(gate, input_bits):
    """Apply gate to computational basis state |input_bits> on input register,
    result register initialized to |0...0>. Return statevector."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase_s1(quadratic, linear, offset, x, num_result_qubits):
    """Compute the expected phase 2*pi * f(x) / 2^num_result_qubits."""
    n = len(x)
    val = offset
    for j in range(n):
        if j < len(linear):
            val += linear[j] * x[j]
        if j < len(quadratic):
            for k in range(n):
                if k < len(quadratic[j]):
                    val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_required_result_qubits_zero_s1_1():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

def test_gate_default_construction_s1_2():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.label == 'Q(x)'

def test_quadratic_form_default_s1_3():
    with pytest.warns(DeprecationWarning):
        qf = QuadraticForm()
    assert qf.num_qubits == 2
    assert qf.name == 'Q(x)'

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _expected_phase_s2(quadratic, linear, offset, x, num_result_qubits):
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def _apply_gate_to_basis_s2(gate, input_bits):
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def test_quadratic_form_init_parameterized_raises_when_num_result_unspecified_s2_1():
    """Line 116/121: parameterized quadratic with num_result_qubits=None raises."""
    theta = Parameter('theta')
    quadratic = [[theta, 0], [0, 1]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic)

def test_quadratic_form_init_parameterized_linear_raises_s2_2():
    theta = Parameter('theta')
    linear = [theta, 1.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=linear)

def test_quadratic_form_init_parameterized_offset_raises_s2_3():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=theta)

def test_quadratic_form_init_mismatching_sizes_raises_s2_4():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_quadratic_form_init_little_endian_true_matches_default_s2_5():
    qf_default = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0.5)
    qf_le = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0.5, little_endian=True)
    assert qf_default.num_qubits == qf_le.num_qubits

def test_quadratic_form_gate_validate_parameter_scalar_s2_6():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5

def test_quadratic_form_gate_validate_parameter_sequence_of_scalars_s2_7():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_quadratic_form_gate_validate_parameter_nested_sequence_s2_8():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_quadratic_form_gate_validate_parameter_invalid_nested_raises_s2_9():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_quadratic_form_gate_validate_parameter_falls_back_to_super_s2_10():
    """Line 321: non-sequence, non-scalar falls back to super().validate_parameter."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    theta = Parameter('theta')
    result = gate.validate_parameter(theta)
    assert isinstance(result, ParameterExpression)

def test_quadratic_form_gate_define_with_linear_none_s2_11():
    """_define with linear empty -> linear set to None (line 335)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_with_quadratic_none_s2_12():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1, 2])
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_define_with_both_none_s2_13():
    gate = QuadraticFormGate(num_result_qubits=2)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == gate.num_qubits

def test_quadratic_form_gate_required_result_qubits_s2_14():
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 0.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert isinstance(n, int)
    assert n >= 1

def test_quadratic_form_gate_mismatching_sizes_raises_s2_15():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_quadratic_form_gate_deduces_num_result_qubits_s2_16():
    gate = QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    assert gate.num_result_qubits is not None
    assert gate.num_result_qubits >= 1
    assert gate.num_input_qubits == 2

def test_quadratic_form_gate_label_s2_17():
    gate = QuadraticFormGate(num_result_qubits=2, label='my_label')
    assert gate.label == 'my_label'

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _apply_gate_to_basis_s3(gate, input_bits):
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    qc = QuantumCircuit(n_in + n_res)
    for i, b in enumerate(input_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(n_in + n_res))
    return Statevector(qc)

def _expected_phase_s3(quadratic, linear, offset, x, num_result_qubits):
    n = len(x)
    val = offset
    for j in range(n):
        val += linear[j] * x[j]
        for k in range(n):
            val += quadratic[j][k] * x[j] * x[k]
    return 2 * np.pi * val / 2 ** num_result_qubits

def test_quadratic_form_parameterized_quadratic_raises_s3_1():
    """If num_result_qubits is None and quadratic is parameterized -> ValueError."""
    a = Parameter('a')
    quadratic = [[a, 0], [0, 1]]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(quadratic=quadratic)

def test_quadratic_form_parameterized_linear_raises_s3_2():
    """If num_result_qubits is None and linear is parameterized -> ValueError."""
    b = Parameter('b')
    linear = [b, 1.0]
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(linear=linear)

def test_quadratic_form_parameterized_offset_raises_s3_3():
    """If num_result_qubits is None and offset is parameterized -> ValueError."""
    c = Parameter('c')
    with pytest.raises(ValueError, match='may not be parameterized'):
        QuadraticForm(offset=c)

def test_quadratic_form_little_endian_structural_difference_s3_4():
    """The two endianness variants should produce different circuits."""
    kwargs = dict(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=[1, 1], offset=0.0)
    qf_le = QuadraticForm(little_endian=True, **kwargs)
    qf_be = QuadraticForm(little_endian=False, **kwargs)
    assert qf_le.num_qubits == qf_be.num_qubits
    assert qf_le.count_ops() != qf_be.count_ops() or qf_le != qf_be

def test_quadratic_form_gate_validate_parameter_accepts_number_s3_5():
    """A plain number is a valid _ValueType and returned as-is."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5

def test_quadratic_form_gate_validate_parameter_accepts_parameter_expression_s3_6():
    """A ParameterExpression is a valid _ValueType."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    p = Parameter('p')
    assert gate.validate_parameter(p) is p

def test_quadratic_form_gate_validate_parameter_accepts_sequence_of_numbers_s3_7():
    """A flat sequence of numbers is accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    seq = [1, 2, 3]
    assert gate.validate_parameter(seq) is seq

def test_quadratic_form_gate_validate_parameter_accepts_nested_sequence_s3_8():
    """A nested sequence of numbers is accepted."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested

def test_quadratic_form_gate_validate_parameter_rejects_bad_nested_s3_9():
    """A nested sequence containing a non-number raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_quadratic_form_gate_validate_parameter_fallback_super_s3_10():
    """Line 321: a non-Sequence, non-_ValueType object falls back to super().

    A dict is not a Sequence and not a _ValueType, so it should reach the
    super().validate_parameter call. Gate.validate_parameter raises
    CircuitError for unsupported types.
    """
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError):
        gate.validate_parameter({'a': 1})

def test_quadratic_form_gate_validate_parameter_fallback_super_object_s3_11():
    """Another non-Sequence object (a set) reaches the super() fallback."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]])
    with pytest.raises(CircuitError):
        gate.validate_parameter({1, 2, 3})

def test_quadratic_form_gate_phase_encoding_small_s3_12():
    """Verify the gate encodes the quadratic form phase on basis states."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 0.0
    num_result_qubits = 3
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    n_in = gate.num_input_qubits
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        sv = _apply_gate_to_basis_s3(gate, x)
        probs = np.abs(sv.data) ** 2
        idx = int(np.argmax(probs))
        result_val = idx >> n_in
        expected_phase = _expected_phase_s3(quadratic, linear, offset, x, num_result_qubits)
        expected_val = int(round(expected_phase / (2 * np.pi) * 2 ** num_result_qubits)) % 2 ** num_result_qubits
        assert result_val == expected_val, (x, result_val, expected_val)

def test_quadratic_form_gate_required_result_qubits_matches_s3_13():
    """required_result_qubits should be consistent with the gate's deduction."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 1]
    offset = 0.0
    expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_result_qubits == expected

def test_quadratic_form_gate_mismatched_sizes_raises_s3_14():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

def test_quadratic_form_mismatched_sizes_raises_s3_15():
    """QuadraticForm also raises on mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 1, 1])

# === Segment 4 ===
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _make_qf_gate(num_result_qubits, quadratic, linear, offset):
    """Construct a QuadraticFormGate while silencing the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(num_result_qubits, quadratic, linear, offset, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _qf_value(x, quadratic, linear, offset):
    """Evaluate x^T Q x + l^T x + offset for a binary vector x."""
    x = np.asarray(x, dtype=float)
    q = np.asarray(quadratic, dtype=float) if quadratic is not None else np.zeros((len(x), len(x)))
    l = np.asarray(linear, dtype=float) if linear is not None else np.zeros(len(x))
    return float(x @ q @ x + l @ x + offset)

def _expected_phase_s4(value, num_result_qubits):
    """The phase that the QFT-based quadratic form applies to |x>|0>."""
    return 2.0 * np.pi * value / 2 ** num_result_qubits

def _input_basis_state(num_input_qubits, x):
    """Statevector |x> on the input register (little-endian bit ordering)."""
    label = ''.join((str(int(b)) for b in reversed(x)))
    return Statevector.from_label(label)

def _full_statevector(num_input_qubits, num_result_qubits, x):
    """Statevector |x>_input |0>_result with input register first."""
    n = num_input_qubits + num_result_qubits
    label = '0' * num_result_qubits + ''.join((str(int(b)) for b in reversed(x)))
    return Statevector.from_label(label)

def _apply_gate_to_state(gate, state):
    """Apply a gate (or circuit) to a Statevector and return the Statevector."""
    return state.evolve(gate)

def _phase_of_result_register(state, num_input_qubits, num_result_qubits, x):
    """Extract the phase accumulated on the |x>|0> branch after the QF gate."""
    ref = _full_statevector(num_input_qubits, num_result_qubits, x)
    overlap = np.vdot(ref.data, state.data)
    return overlap

def test_qsc_r1_validate_parameter_accepts_scalar_types_s4_1():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(1.25)) == 1.25
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_accepts_flat_and_nested_sequences_s4_2():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = gate.validate_parameter(arr)
    np.testing.assert_allclose(out, arr)

def test_qsc_r1_validate_parameter_rejects_bad_nested_sequence_s4_3():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r1_validate_parameter_rejects_bad_object_s4_4():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_r1_required_result_qubits_exact_values_s4_5():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[1, -1], [-1, 1]], [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [3, 3], 0) == 4
    assert QuadraticFormGate.required_result_qubits([], [-3, -3], 0) == 4

def test_qsc_r1_required_result_qubits_static_on_circuit_class_s4_6():
    assert QuadraticForm.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [], 0) == 3
    assert QuadraticForm.required_result_qubits([], [], 0) == 1

def test_qsc_r1_constructor_mismatched_sizes_raises_s4_7():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_gate(2, [[1, 0], [0, 1]], [1], 0)
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(2, [[1, 0], [0, 1]], [1], 0)

def test_qsc_r1_circuit_parameterized_without_result_qubits_raises_s4_8():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, [[theta, 0], [0, 1]], [0, 0], 0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, [[1, 0], [0, 1]], [theta, 0], 0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, [[1, 0], [0, 1]], [0, 0], theta)

def test_qsc_r1_circuit_parameterized_with_result_qubits_allowed_s4_9():
    theta = Parameter('theta')
    qc = _make_qf_circuit(3, [[theta, 0], [0, 1]], [0, 0], 0)
    assert qc.num_qubits == 2 + 3
    assert len(qc.parameters) >= 1

def test_qsc_r1_gate_definition_is_unitary_s4_10():
    gate = _make_qf_gate(3, [[1, 2], [2, 3]], [0.5, -0.25], 0.75)
    U = Operator(gate).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_attributes_s4_11():
    gate = _make_qf_gate(3, [[1, 2], [2, 3]], [0.5, -0.25], 0.75)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.quadratic == [[1, 2], [2, 3]]
    assert gate.linear == [0.5, -0.25]
    assert gate.offset == 0.75
    assert gate.label == 'Q(x)'

def test_qsc_r1_gate_custom_label_s4_12():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0, label='my_qf')
    assert gate.label == 'my_qf'

def test_qsc_r1_gate_defaults_s4_13():
    gate = _make_qf_gate(None, None, None, None)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_r1_circuit_attributes_s4_14():
    qc = _make_qf_circuit(3, [[1, 2], [2, 3]], [0.5, -0.25], 0.75)
    assert qc.num_qubits == 5
    assert qc.name == 'Q(x)'

def test_qsc_r1_circuit_defaults_s4_15():
    qc = _make_qf_circuit(None, None, None, None)
    assert qc.num_qubits == 2
    assert qc.name == 'Q(x)'

def test_qsc_r1_gate_inverse_round_trip_s4_16():
    quadratic = [[1, 2], [2, 3]]
    linear = [0.5, -0.25]
    offset = 0.75
    m = 4
    gate = _make_qf_gate(m, quadratic, linear, offset)
    inv = gate.inverse()
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        state = _full_statevector(2, m, x)
        out = _apply_gate_to_state(gate, state)
        back = _apply_gate_to_state(inv, out)
        np.testing.assert_allclose(back.data, state.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_inverse_round_trip_s4_17():
    quadratic = [[1, 2], [2, 3]]
    linear = [0.5, -0.25]
    offset = 0.75
    m = 4
    qc = _make_qf_circuit(m, quadratic, linear, offset)
    inv = qc.inverse()
    for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
        state = _full_statevector(2, m, x)
        out = _apply_gate_to_state(qc, state)
        back = _apply_gate_to_state(inv, out)
        np.testing.assert_allclose(back.data, state.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_contains_qft_and_iqft_s4_18():
    gate = _make_qf_gate(3, [[1, 0], [0, 1]], [1, 2], 0.5)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 5
    op_names = [inst.operation.name for inst in definition.data]
    assert any(('qft' in name.lower() for name in op_names))

def test_qsc_r1_gate_definition_phase_gates_for_offset_s4_19():
    gate = _make_qf_gate(3, [[0, 0], [0, 0]], [0, 0], 1.0)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert 'p' in op_names

def test_qsc_r1_gate_definition_cp_gates_for_linear_s4_20():
    gate = _make_qf_gate(3, [[0, 0], [0, 0]], [1, 0], 0)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert 'cp' in op_names

def test_qsc_r1_gate_zero_coefficients_skip_gates_s4_21():
    gate = _make_qf_gate(2, [[0, 0], [0, 0]], [0, 0], 0)
    definition = gate.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert 'p' not in op_names
    assert 'cp' not in op_names
    assert 'mcp' not in op_names

def test_qsc_r1_circuit_zero_coefficients_skip_gates_s4_22():
    qc = _make_qf_circuit(2, [[0, 0], [0, 0]], [0, 0], 0)
    op_names = [inst.operation.name for inst in qc.data]
    assert 'p' not in op_names
    assert 'cp' not in op_names
    assert 'mcp' not in op_names

def test_qsc_r1_gate_diagonal_quadratic_folded_into_linear_s4_23():
    m = 3
    gate_diag = _make_qf_gate(m, [[2, 0], [0, 3]], [1, 1], 0)
    gate_lin = _make_qf_gate(m, [[0, 0], [0, 0]], [3, 4], 0)
    U_diag = Operator(gate_diag).data
    U_lin = Operator(gate_lin).data
    overlap = abs(np.trace(U_diag.conj().T @ U_lin)) / U_diag.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_diagonal_quadratic_folded_into_linear_s4_24():
    m = 3
    qc_diag = _make_qf_circuit(m, [[2, 0], [0, 3]], [1, 1], 0)
    qc_lin = _make_qf_circuit(m, [[0, 0], [0, 0]], [3, 4], 0)
    U_diag = Operator(qc_diag).data
    U_lin = Operator(qc_lin).data
    overlap = abs(np.trace(U_diag.conj().T @ U_lin)) / U_diag.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_symmetric_off_diagonal_equivalence_s4_25():
    m = 3
    gate_sym = _make_qf_gate(m, [[0, 1], [1, 0]], [0, 0], 0)
    gate_asym = _make_qf_gate(m, [[0, 2], [0, 0]], [0, 0], 0)
    U_sym = Operator(gate_sym).data
    U_asym = Operator(gate_asym).data
    overlap = abs(np.trace(U_sym.conj().T @ U_asym)) / U_sym.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_emits_deprecation_warning_s4_26():
    with pytest.warns(DeprecationWarning):
        QuadraticForm(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=0)

def test_qsc_r1_gate_definition_deterministic_s4_27():
    gate = _make_qf_gate(3, [[1, 2], [2, 3]], [0.5, -0.25], 0.75)
    U1 = Operator(gate).data
    U2 = Operator(gate).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_parameter_accepts_parameter_expression_s4_28():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    theta = Parameter('theta')
    expr = 2 * theta + 1
    assert isinstance(expr, ParameterExpression)
    assert gate.validate_parameter(expr) is expr

def test_qsc_r1_validate_parameter_accepts_nested_parameter_expressions_s4_29():
    gate = _make_qf_gate(2, [[1, 0], [0, 1]], [1, 2], 3)
    theta = Parameter('theta')
    nested = [[theta, 0], [0, 1]]
    assert gate.validate_parameter(nested) == nested

def test_qsc_r1_gate_required_result_qubits_with_parameters_s4_30():
    assert QuadraticFormGate.required_result_qubits([[1, 0], [0, 1]], [0, 0], 0) == 3
    assert QuadraticFormGate.required_result_qubits([[0, 0], [0, 0]], [0, 0], 0) == 1

# === Segment 5 ===
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector, Operator

def _make_quadratic_form(*args, **kwargs):
    """Instantiate the deprecated QuadraticForm while silencing the warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(*args, **kwargs)

def _expected_phase_s5(quadratic, linear, offset, x, num_result_qubits):
    """First-principles reference for the phase encoded by the quadratic form.

    The circuit maps |x>|0> -> |x> * (1/sqrt(2^n)) sum_y exp(2*pi*i * y * f(x) / 2^n) |y>
    where f(x) = offset + sum_j linear_j x_j + sum_{j,k} quadratic[j][k] x_j x_k.
    """
    n = num_result_qubits
    f = offset
    for j, xj in enumerate(x):
        if xj:
            f += linear[j] if linear is not None else 0
            if quadratic is not None:
                f += quadratic[j][j]
    if quadratic is not None:
        for j in range(len(x)):
            for k in range(j + 1, len(x)):
                if x[j] and x[k]:
                    f += quadratic[j][k] + quadratic[k][j]
    return 2 * np.pi * f / 2 ** n

def _statevector_for_input(qc, x, num_input_qubits, num_result_qubits):
    """Prepare |x> on the input register and |0> on the result register."""
    init = QuantumCircuit(num_input_qubits + num_result_qubits)
    for j, bit in enumerate(x):
        if bit:
            init.x(j)
    return Statevector.from_instruction(init.compose(qc))

def test_qsc_r2_quadratic_form_parameterized_without_result_qubits_raises_s5_1():
    """Line 116: parameterized quadratic/linear/offset with num_result_qubits=None
    must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(num_result_qubits=None, quadratic=[[theta, 0], [0, 1]], linear=[1, 2], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[theta, 2], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=theta)

def test_qsc_r2_quadratic_form_parameterized_with_explicit_result_qubits_ok_s5_2():
    """When num_result_qubits is explicitly given, parameterized inputs are allowed."""
    theta = Parameter('theta')
    qc = _make_quadratic_form(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[1, 2], offset=theta)
    assert qc.num_qubits == 2 + 3
    params = qc.parameters
    assert theta in params

def test_qsc_r2_quadratic_form_non_parameterized_auto_result_qubits_s5_3():
    """Non-parameterized inputs with num_result_qubits=None should auto-compute."""
    qc = _make_quadratic_form(num_result_qubits=None, quadratic=[[1, 0], [0, 1]], linear=[1, 2], offset=0)
    expected = QuadraticForm.required_result_qubits([[1, 0], [0, 1]], [1, 2], 0)
    assert qc.num_qubits == 2 + expected

def test_qsc_r2_quadratic_form_gate_zero_inputs_s5_4():
    """Zero quadratic/linear/offset should produce identity on result register."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=0)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    qc = gate.definition
    sv = _statevector_for_input(qc, (0,), 1, 2)
    np.testing.assert_allclose(sv.data[0], 1.0, rtol=1e-06, atol=1e-07)
    for idx in range(1, len(sv.data)):
        np.testing.assert_allclose(sv.data[idx], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_required_result_qubits_boundary_s5_5():
    """Test required_result_qubits with negative, positive, and mixed bounds."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    n = QuadraticFormGate.required_result_qubits([], [], 5)
    assert n >= 1
    n_neg = QuadraticFormGate.required_result_qubits([], [], -5)
    assert n_neg >= 1
    n_mixed = QuadraticFormGate.required_result_qubits([[1, -2], [-3, 4]], [5, -6], 7)
    assert n_mixed >= 1

def test_qsc_r2_quadratic_form_gate_validate_parameter_contracts_s5_6():
    """Test validate_parameter accepts valid types and rejects invalid ones."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(3.5)) == 3.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    result = gate.validate_parameter([1, 2, 3])
    assert list(result) == [1, 2, 3]
    result2 = gate.validate_parameter([[1, 2], [3, 4]])
    assert result2 == [[1, 2], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [3, 4]])

def test_qsc_r2_quadratic_form_gate_mismatched_sizes_raises_s5_7():
    """Mismatching quadratic and linear sizes must raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_qsc_r2_quadratic_form_mismatched_sizes_raises_s5_8():
    """QuadraticForm also raises on mismatched sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_quadratic_form(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

def test_qsc_r2_quadratic_form_gate_definition_is_unitary_s5_9():
    """The definition circuit of QuadraticFormGate must be unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    U = Operator(gate.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_parameterized_definition_s5_10():
    """Parameterized QuadraticFormGate should produce a parameterized definition."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0], [0, 1]], linear=[1, 2], offset=0)
    assert theta in gate.definition.parameters
    bound = gate.definition.assign_parameters({theta: 0.5})
    U = Operator(bound).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_adjoint_roundtrip_s5_11():
    """Applying the gate then its inverse should return the identity."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    qc.append(gate.inverse(), range(gate.num_qubits))
    U = Operator(qc).data
    d = U.shape[0]
    np.testing.assert_allclose(U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_required_result_qubits_consistency_s5_12():
    """required_result_qubits should be consistent with the gate's num_result_qubits."""
    quadratic = [[1, 2], [3, 4]]
    linear = [5, 6]
    offset = 7
    expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=None, quadratic=quadratic, linear=linear, offset=offset)
    assert gate.num_result_qubits == expected

def test_qsc_r2_quadratic_form_gate_label_s5_13():
    """Test custom label is preserved."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 2], label='custom_label')
    assert gate.label == 'custom_label'
