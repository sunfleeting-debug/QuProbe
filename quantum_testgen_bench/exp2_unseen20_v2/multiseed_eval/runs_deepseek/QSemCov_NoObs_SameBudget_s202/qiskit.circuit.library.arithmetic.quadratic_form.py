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

def _make_qf_gate(num_result_qubits, quadratic=None, linear=None, offset=None):
    """Construct a QuadraticFormGate while silencing the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(num_result_qubits, quadratic=None, linear=None, offset=None, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _qf_value(x, quadratic, linear, offset):
    """Evaluate the quadratic form f(x) = x^T Q x + l^T x + offset for binary x."""
    x = np.asarray(x, dtype=float)
    q = np.asarray(quadratic, dtype=float) if quadratic is not None else np.zeros((len(x), len(x)))
    l = np.asarray(linear, dtype=float) if linear is not None else np.zeros(len(x))
    return float(x @ q @ x + l @ x + offset)

def _expected_phase_s4(x, quadratic, linear, offset, num_result_qubits):
    """Expected phase 2*pi * f(x) / 2**num_result_qubits (mod 2*pi)."""
    return 2.0 * np.pi * _qf_value(x, quadratic, linear, offset) / 2 ** num_result_qubits

def _input_bits(n, index):
    """Return little-endian bit list for integer index over n qubits."""
    return [index >> i & 1 for i in range(n)]

def test_qsc_noobs_r1_required_result_qubits_positive_and_negative_bounds_s4_1():
    quadratic = [[1.0, -2.0], [-2.0, 3.0]]
    linear = [-1.5, 2.5]
    offset = -0.5
    neg = 0.0
    pos = 0.0
    for row in quadratic:
        for v in row:
            if v < 0:
                neg += v
            elif v > 0:
                pos += v
    for v in linear:
        if v < 0:
            neg += v
        elif v > 0:
            pos += v
    if offset < 0:
        neg += offset
    elif offset > 0:
        pos += offset
    import math
    expected = 1 + max(math.ceil(math.log2(max(-neg, 1))), math.ceil(math.log2(pos + 1)))
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

def test_qsc_noobs_r1_required_result_qubits_zero_and_small_values_s4_2():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([[0.0]], [0.0], 0.0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1.0) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -1.0) == 1

def test_qsc_noobs_r1_required_result_qubits_large_positive_s4_3():
    assert QuadraticFormGate.required_result_qubits([], [], 7.0) == 4
    assert QuadraticFormGate.required_result_qubits([], [], 8.0) == 5

def test_qsc_noobs_r1_gate_attributes_and_num_qubits_s4_4():
    quadratic = [[1.0, 2.0], [2.0, 3.0]]
    linear = [0.5, -1.0]
    offset = 1.5
    gate = _make_qf_gate(3, quadratic, linear, offset)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset
    assert gate.name == 'QuadraticForm'

def test_qsc_noobs_r1_gate_defaults_empty_inputs_s4_5():
    gate = _make_qf_gate(2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s4_6():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_gate(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_noobs_r1_validate_parameter_scalars_and_sequences_s4_7():
    gate = _make_qf_gate(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(1.25)) == 1.25
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    seq = [1, 2.0, theta]
    assert gate.validate_parameter(seq) == seq
    mat = [[1, 2.0], [3, theta]]
    assert gate.validate_parameter(mat) == mat

def test_qsc_noobs_r1_validate_parameter_invalid_nested_raises_s4_8():
    gate = _make_qf_gate(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0])
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_noobs_r1_validate_parameter_invalid_object_raises_s4_9():
    gate = _make_qf_gate(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0, 2.0])
    with pytest.raises(CircuitError):
        gate.validate_parameter(object())

def test_qsc_noobs_r1_gate_define_structure_s4_10():
    quadratic = [[1.0, 2.0], [2.0, 3.0]]
    linear = [0.5, -1.0]
    offset = 1.5
    gate = _make_qf_gate(3, quadratic, linear, offset)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits
    op = Operator(definition)
    assert op.is_unitary()

def test_qsc_noobs_r1_gate_define_empty_quadratic_linear_s4_11():
    gate = _make_qf_gate(2, quadratic=[], linear=[], offset=0)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert Operator(definition).is_unitary()

def test_qsc_noobs_r1_circuit_attributes_and_qubits_s4_12():
    quadratic = [[1.0, 2.0], [2.0, 3.0]]
    linear = [0.5, -1.0]
    offset = 1.5
    qc = _make_qf_circuit(3, quadratic, linear, offset)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 5
    assert qc.num_clbits == 0
    assert qc.name == 'Q(x)'

def test_qsc_noobs_r1_circuit_mismatched_sizes_raises_s4_13():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(2, quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_noobs_r1_circuit_parameterized_without_result_qubits_raises_s4_14():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(None, quadratic=[[theta]], linear=[1.0], offset=0.0)

def test_qsc_noobs_r1_circuit_parameterized_with_result_qubits_ok_s4_15():
    theta = Parameter('theta')
    qc = _make_qf_circuit(2, quadratic=[[theta]], linear=[1.0], offset=0.0)
    assert qc.num_qubits == 3
    assert len(qc.parameters) == 1

def test_qsc_noobs_r1_circuit_unitary_and_inverse_roundtrip_s4_16():
    """The circuit is unitary; applying it then its inverse recovers identity."""
    quadratic = [[1.0, 2.0], [2.0, 3.0]]
    linear = [0.5, -1.0]
    offset = 1.5
    qc = _make_qf_circuit(3, quadratic, linear, offset)
    op = Operator(qc)
    assert op.is_unitary()
    prod = op.data @ op.adjoint().data
    np.testing.assert_allclose(prod, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_circuit_parameterized_binding_semantics_s4_17():
    """Binding a ParameterExpression should reproduce the numeric circuit semantics."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.5], [0.5, 1.0]]
    linear = [0.25, 0.75]
    offset = 0.5
    num_result = 3
    qc_param = _make_qf_circuit(num_result, quadratic, linear, offset)
    bound_val = 0.37
    qc_bound = qc_param.assign_parameters({theta: bound_val})
    qc_numeric = _make_qf_circuit(num_result, quadratic=[[bound_val, 0.5], [0.5, 1.0]], linear=linear, offset=offset)
    op_bound = Operator(qc_bound)
    op_numeric = Operator(qc_numeric)
    overlap = abs(np.trace(op_bound.data.conj().T @ op_numeric.data)) / op_bound.data.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_single_input_qubit_s4_18():
    """num_input_qubits defaults to 1 when quadratic/linear are empty."""
    qc = _make_qf_circuit(2, quadratic=[], linear=[], offset=0.0)
    assert qc.num_qubits == 3
    op = Operator(qc)
    assert op.is_unitary()

def test_qsc_noobs_r1_gate_definition_with_parameterized_values_s4_19():
    """QuadraticFormGate accepts ParameterExpression values and builds a valid definition."""
    theta = Parameter('theta')
    gate = _make_qf_gate(2, quadratic=[[theta, 0.5], [0.5, 1.0]], linear=[0.25, 0.75], offset=0.5)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits
    assert len(definition.parameters) >= 1

def test_qsc_noobs_r1_quadratic_form_deprecation_warning_s4_20():
    """QuadraticForm emits a DeprecationWarning on construction."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)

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

def _phase_from_statevector(sv: Statevector, num_result_qubits: int) -> int:
    """Extract the integer encoded in the result register of a QuadraticForm output.

    The circuit maps |x>|0> -> |x>|f(x) mod 2^n> (up to a global phase), where the
    result register is the *last* ``num_result_qubits`` qubits in Qiskit's
    little-endian ordering.  We read the computational-basis index of the
    result register and return it as an integer.
    """
    data = np.asarray(sv.data, dtype=complex)
    idx = int(np.argmax(np.abs(data)))
    num_total = int(np.log2(data.size))
    num_input = num_total - num_result_qubits
    result_bits = idx >> num_input & (1 << num_result_qubits) - 1
    return result_bits

def _quadratic_form_value(x_bits, quadratic, linear, offset) -> int:
    """Reference integer value f(x) = x^T Q x + l^T x + offset (mod 2^n)."""
    n = len(x_bits)
    val = offset
    for j in range(n):
        val += linear[j] * x_bits[j]
        for k in range(n):
            val += quadratic[j][k] * x_bits[j] * x_bits[k]
    return int(round(val))

def test_qsc_noobs_r2_quadratic_form_parameterized_requires_result_qubits_s5_1():
    """Line 116: parameterized quadratic/linear/offset without num_result_qubits
    must raise ValueError."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(quadratic=[[theta, 0], [0, 1]], linear=[0, 0], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(quadratic=[[1, 0], [0, 1]], linear=[theta, 0], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_quadratic_form(quadratic=[[1, 0], [0, 1]], linear=[0, 0], offset=theta)

def test_qsc_noobs_r2_quadratic_form_parameterized_with_explicit_result_qubits_s5_2():
    """When num_result_qubits is supplied, parameterized inputs are accepted."""
    theta = Parameter('theta')
    qf = _make_quadratic_form(num_result_qubits=3, quadratic=[[theta, 0], [0, 1]], linear=[0, 0], offset=0)
    assert qf.num_qubits == 5
    assert theta in qf.parameters

@pytest.mark.parametrize('quadratic,linear,offset', [([[1, 0], [0, 1]], [0, 0], 0), ([[0, 1], [1, 0]], [1, 0], 0), ([[1, 2], [0, 1]], [1, 1], 1), ([[0, 0], [0, 0]], [1, 2], 0)])
def test_qsc_noobs_r2_quadratic_form_exact_values_s5_3(quadratic, linear, offset):
    """Verify the QuadraticForm circuit computes f(x) = x^T Q x + l^T x + offset
    exactly for every computational basis input x."""
    qf = _make_quadratic_form(quadratic=quadratic, linear=linear, offset=offset)
    num_result = qf.num_qubits - 2
    assert num_result == QuadraticForm.required_result_qubits(quadratic, linear, offset)
    for x_int in range(4):
        x_bits = [x_int >> j & 1 for j in range(2)]
        init = QuantumCircuit(qf.num_qubits)
        for j, bit in enumerate(x_bits):
            if bit:
                init.x(j)
        sv_in = Statevector.from_instruction(init)
        sv_out = sv_in.evolve(qf)
        expected = _quadratic_form_value(x_bits, quadratic, linear, offset)
        expected_mod = expected % (1 << num_result)
        got = _phase_from_statevector(sv_out, num_result)
        assert got == expected_mod, f'x={x_bits}: expected {expected_mod}, got {got}'

def test_qsc_noobs_r2_quadratic_form_little_endian_flag_s5_4():
    """little_endian=False reverses the result register ordering; the encoded
    integer should be bit-reversed relative to the little_endian=True case."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    qf_le = _make_quadratic_form(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
    qf_be = _make_quadratic_form(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    num_result = qf_le.num_qubits - 2
    for x_int in range(4):
        x_bits = [x_int >> j & 1 for j in range(2)]
        init = QuantumCircuit(qf_le.num_qubits)
        for j, bit in enumerate(x_bits):
            if bit:
                init.x(j)
        sv_in = Statevector.from_instruction(init)
        got_le = _phase_from_statevector(sv_in.evolve(qf_le), num_result)
        got_be = _phase_from_statevector(sv_in.evolve(qf_be), num_result)
        expected = _quadratic_form_value(x_bits, quadratic, linear, offset) % (1 << num_result)
        assert got_le == expected
        rev = int(format(expected, f'0{num_result}b')[::-1], 2)
        assert got_be == rev

def test_qsc_noobs_r2_gate_definition_matches_operator_s5_5():
    """The gate's explicit definition must reproduce its Operator."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    U_gate = Operator(qc).data
    U_def = Operator(gate.definition).data
    overlap = abs(np.trace(U_gate.conj().T @ U_def)) / U_gate.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_required_result_qubits_matches_gate_static_s5_6():
    """QuadraticForm.required_result_qubits delegates to the gate's static method."""
    quadratic = [[1, 2], [3, 4]]
    linear = [1, -2]
    offset = 5
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)

def test_qsc_noobs_r2_mismatched_sizes_raise_s5_7():
    """Mismatching quadratic/linear sizes must raise ValueError in both classes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_quadratic_form(quadratic=[[1, 0], [0, 1]], linear=[1])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_noobs_r2_validate_parameter_contracts_s5_8():
    """validate_parameter accepts scalars, flat sequences, and nested sequences
    of valid value types, and rejects invalid nested types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(4)) == 4
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    flat = [1, 2.0, np.int64(3)]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) == nested
    bad = [[1, 'bad'], [3, 4]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_noobs_r2_gate_metadata_s5_9():
    """Gate stores its configuration and reports the correct qubit count."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 2
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset, label='myQ')
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.label == 'myQ'
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset

def test_qsc_noobs_r2_gate_defaults_s5_10():
    """Empty inputs default to a single input qubit and one result qubit."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_noobs_r2_quadratic_form_superposition_phase_s5_11():
    """Apply the QuadraticForm to a uniform superposition of inputs and verify
    the resulting state matches the reference phase encoding."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    qf = _make_quadratic_form(quadratic=quadratic, linear=linear, offset=offset)
    num_result = qf.num_qubits - 2
    init = QuantumCircuit(qf.num_qubits)
    init.h(0)
    init.h(1)
    sv_in = Statevector.from_instruction(init)
    sv_out = sv_in.evolve(qf)
    dim = 1 << qf.num_qubits
    ref = np.zeros(dim, dtype=complex)
    for x_int in range(4):
        x_bits = [x_int >> j & 1 for j in range(2)]
        val = _quadratic_form_value(x_bits, quadratic, linear, offset) % (1 << num_result)
        idx = val << 2 | x_int
        ref[idx] += 0.5
    overlap = abs(np.vdot(ref, sv_out.data))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_unitary_s5_12():
    """The QuadraticForm circuit must be unitary."""
    qf = _make_quadratic_form(quadratic=[[1, 2], [0, 1]], linear=[1, 1], offset=1)
    U = Operator(qf).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)
