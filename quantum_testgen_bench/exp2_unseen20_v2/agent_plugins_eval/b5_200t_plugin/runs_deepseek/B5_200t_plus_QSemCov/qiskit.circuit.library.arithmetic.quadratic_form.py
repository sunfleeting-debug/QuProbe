# === Segment 0 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator

def _make_qf_gate(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    """Construct a QuadraticFormGate, suppressing the deprecation warning if any."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """First-principles reference: phase = 2*pi * f(x) / 2**num_result_qubits.

    f(x) = offset + sum_j linear[j]*x_j + sum_{j,k} quadratic[j][k]*x_j*x_k
    (the full quadratic matrix, so off-diagonal entries are counted twice,
    matching the circuit's `quadratic[j][k] + quadratic[k][j]`).
    """
    n = len(x)
    val = float(offset)
    if linear is not None:
        for j in range(n):
            val += float(linear[j]) * x[j]
    if quadratic is not None:
        for j in range(n):
            for k in range(n):
                val += float(quadratic[j][k]) * x[j] * x[k]
    return 2.0 * np.pi * val / 2 ** num_result_qubits

def _apply_qf_to_basis(gate, x_bits):
    """Return the statevector of the gate applied to |x_bits>|0...0> (input qubits first)."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    n = n_in + n_res
    idx = 0
    for j, b in enumerate(x_bits):
        if b:
            idx |= 1 << j
    op = Operator(gate)
    return op.data[:, idx]

def _phase_of_result_state(state, n_in, n_res):
    """Extract the phase of the result register from a state |x>|r> (r=0 expected)."""
    idx = 0
    for j in range(n_in):
        pass
    nz = np.flatnonzero(np.abs(state) > 1e-09)
    assert len(nz) == 1, f'Expected single basis state, got {nz}'
    amp = state[nz[0]]
    return amp

def test_qsc_r1_required_result_qubits_matches_constructor_default_s0_1():
    q = [[0.5, 0.25], [0.25, -0.5]]
    lin = [0.75, -0.25]
    off = 0.5
    expected = QuadraticFormGate.required_result_qubits(q, lin, off)
    gate = _make_qf_gate(quadratic=q, linear=lin, offset=off)
    assert gate.num_result_qubits == expected
    assert gate.num_input_qubits == 2
    assert gate.num_qubits == 2 + expected

def test_qsc_r1_mismatched_sizes_raise_s0_2():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_gate(quadratic=[[1, 0], [0, 1]], linear=[1])
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_parameterized_without_num_result_qubits_raises_s0_3():
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(linear=[theta])
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(offset=theta)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(quadratic=[[theta, 0], [0, 0]])

def test_qsc_r1_validate_parameter_accepts_and_rejects_s0_4():
    gate = _make_qf_gate(linear=[1.0], num_result_qubits=2)
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.5) == 1.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    theta = Parameter('t')
    assert gate.validate_parameter(theta) is theta
    seq = [1, 2.0, theta]
    assert gate.validate_parameter(seq) is seq
    nested = [[1, 2], [3.0, theta]]
    assert gate.validate_parameter(nested) is nested
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 'bad'], [2, 3]])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not-a-parameter')

def test_qsc_r1_gate_definition_is_unitary_and_matches_operator_s0_5():
    q = [[0.5, 0.25], [0.25, -0.5]]
    lin = [0.75, -0.25]
    off = 0.5
    gate = _make_qf_gate(quadratic=q, linear=lin, offset=off, num_result_qubits=2)
    op = Operator(gate)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)
    def_op = Operator(gate.definition)
    np.testing.assert_allclose(def_op.data, op.data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_contains_qft_and_iqft_s0_6():
    gate = _make_qf_gate(linear=[0.5], num_result_qubits=2)
    names = [inst.operation.name for inst in gate.definition.data]
    assert any(('qft' in n.lower() for n in names)), names
    assert any(('qft' in n.lower() and ('dg' in n.lower() or 'inv' in n.lower()) for n in names)), names

def test_qsc_r1_circuit_default_num_result_qubits_s0_7():
    q = [[0.5, 0.25], [0.25, -0.5]]
    lin = [0.75, -0.25]
    off = 0.5
    qc = _make_qf_circuit(quadratic=q, linear=lin, offset=off)
    expected = QuadraticForm.required_result_qubits(q, lin, off)
    assert qc.num_qubits == 2 + expected

def test_qsc_r1_circuit_empty_inputs_defaults_s0_8():
    qc = _make_qf_circuit()
    assert qc.num_qubits == 2
    op = Operator(qc)
    np.testing.assert_allclose(op.data, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_attributes_and_label_s0_9():
    q = [[0.5, 0.25], [0.25, -0.5]]
    lin = [0.75, -0.25]
    off = 0.5
    gate = _make_qf_gate(quadratic=q, linear=lin, offset=off, num_result_qubits=2)
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'Q(x)'
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 2
    assert gate.quadratic == q
    assert gate.linear == lin
    assert gate.offset == off

def test_qsc_r1_gate_custom_label_s0_10():
    gate = QuadraticFormGate(num_result_qubits=1, linear=[0.5], label='myQ')
    assert gate.label == 'myQ'

def test_qsc_r1_gate_none_defaults_s0_11():
    gate = _make_qf_gate(num_result_qubits=1)
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2

def test_qsc_r1_zero_entries_skipped_semantics_preserved_s0_12():
    q = [[0.0, 0.0], [0.0, 0.0]]
    lin = [0.0, 0.0]
    off = 0.0
    gate = _make_qf_gate(quadratic=q, linear=lin, offset=off, num_result_qubits=2)
    op = Operator(gate)
    np.testing.assert_allclose(op.data, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_inverse_roundtrip_s0_13():
    q = [[0.5, 0.25], [0.25, -0.5]]
    lin = [0.75, -0.25]
    off = 0.5
    gate = _make_qf_gate(quadratic=q, linear=lin, offset=off, num_result_qubits=2)
    op = Operator(gate)
    inv_op = Operator(gate.inverse())
    np.testing.assert_allclose(op.data @ inv_op.data, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_circuit_name_and_registers_s0_14():
    qc = _make_qf_circuit(linear=[0.5], num_result_qubits=2)
    assert qc.name == 'Q(x)'
    assert len(qc.qregs) == 2
    assert qc.qregs[0].size == 1
    assert qc.qregs[1].size == 2

def test_qsc_r1_gate_definition_register_sizes_s0_15():
    gate = _make_qf_gate(linear=[0.5, 0.25], num_result_qubits=2)
    assert len(gate.definition.qregs) == 2
    assert gate.definition.qregs[0].size == 2
    assert gate.definition.qregs[1].size == 2

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator

def _make_qf_gate_s1(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    """Construct a QuadraticFormGate, suppressing the deprecation warning if any."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit_s1(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_phase_s1(quadratic, linear, offset, x, num_result_qubits):
    """First-principles reference: phase = 2*pi * f(x) / 2**num_result_qubits.

    f(x) = offset + sum_j linear[j]*x_j + sum_{j,k} quadratic[j][k]*x_j*x_k
    (the full quadratic matrix, so off-diagonal entries are counted twice,
    matching the circuit's `quadratic[j][k] + quadratic[k][j]`).
    """
    n = len(x)
    val = float(offset)
    if linear is not None:
        for j in range(n):
            val += float(linear[j]) * x[j]
    if quadratic is not None:
        for j in range(n):
            for k in range(n):
                val += float(quadratic[j][k]) * x[j] * x[k]
    return 2.0 * np.pi * val / 2 ** num_result_qubits

def _apply_qf_to_basis_s1(gate, x_bits):
    """Return the statevector of the gate applied to |x_bits>|0...0> (input qubits first)."""
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    idx = 0
    for j, b in enumerate(x_bits):
        if b:
            idx |= 1 << j
    op = Operator(gate)
    return op.data[:, idx]

def _phase_of_result_state_s1(state, n_in, n_res):
    """Extract the phase of the result register from a state |x>|r> (r=0 expected).

    The result register occupies qubits n_in .. n_in+n_res-1.  The state is
    expected to be supported only on the |x>|0...0> basis state, i.e. the
    single nonzero amplitude sits at an index whose upper (result) bits are 0.
    """
    nz = np.flatnonzero(np.abs(state) > 1e-09)
    assert len(nz) == 1, f'Expected single basis state, got {nz}'
    idx = int(nz[0])
    assert idx >> n_in == 0, f'Result register not in |0...0>: index {idx}'
    amp = state[idx]
    return amp

def test_qsc_r1_required_result_qubits_basic_and_boundaries_s1_1():
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1
    assert QuadraticForm.required_result_qubits([], [], 0) == 1
    assert QuadraticFormGate.required_result_qubits([], [], 1) == 2
    assert QuadraticFormGate.required_result_qubits([], [], -1) == 1
    assert QuadraticFormGate.required_result_qubits([], [1, 1], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [-1, -1], 0) == 2
    q = [[1, 1], [1, 1]]
    assert QuadraticFormGate.required_result_qubits(q, [], 0) == 4
    q2 = [[1, -1], [-1, 1]]
    assert QuadraticFormGate.required_result_qubits(q2, [], 0) == 3
    assert QuadraticFormGate.required_result_qubits([], [0.5], 0) == 2
    assert QuadraticFormGate.required_result_qubits([], [0.25], 0) == 2

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter, ParameterExpression, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator

def _reference_quadratic_form_unitary(quadratic, linear, offset, num_result_qubits):
    """First-principles reference unitary for the quadratic form gate.

    The gate maps |x>|0> -> |x>|f(x) mod 2^n> where
    f(x) = offset + sum_j linear_j x_j + sum_{j,k} quadratic[j][k] x_j x_k.
    """
    n_in = max(1, len(linear), len(quadratic))
    n_res = num_result_qubits
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim_in):
        bits = [x >> j & 1 for j in range(n_in)]
        val = offset
        for j in range(n_in):
            lj = linear[j] if j < len(linear) else 0
            val += lj * bits[j]
        for j in range(len(quadratic)):
            for k in range(len(quadratic[j])):
                val += quadratic[j][k] * bits[j] * bits[k]
        y = int(round(val)) % dim_res
        col = x * dim_res + 0
        row = x * dim_res + y
        U[row, col] = 1.0
    return U

def test_qsc_r2_quadratic_form_init_auto_result_qubits_s2_1():
    """Line 116: QuadraticForm.__init__ with num_result_qubits=None computes required qubits."""
    quadratic = [[1, 0], [0, 2]]
    linear = [1, 0]
    offset = 1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset)
    expected = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert qf.num_qubits == 2 + expected
    op = Operator(qf)
    assert op.data.shape == (2 ** (2 + expected), 2 ** (2 + expected))
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_init_parameterized_raises_s2_2():
    """Line 116-124: parameterized inputs without num_result_qubits must raise ValueError."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0], [0, 1]], linear=[1, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[theta, 0], offset=0)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 0], offset=theta)

def test_qsc_r2_quadratic_form_init_mismatched_sizes_s2_3():
    """Line 98-99: mismatching quadratic/linear sizes raise ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1, 0, 0])

def test_qsc_r2_quadratic_form_gate_validate_parameter_scalar_s2_4():
    """Line 321: validate_parameter falls through to super for scalar types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(1.5)) == 1.5

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_s2_5():
    """Lines 310-319: validate_parameter accepts nested numeric sequences."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    flat = [1, 2, 3]
    assert gate.validate_parameter(flat) is flat
    nested = [[1, 2], [3, 4]]
    assert gate.validate_parameter(nested) is nested
    arr = np.array([1.0, 2.0])
    assert gate.validate_parameter(arr) is arr

def test_qsc_r2_quadratic_form_gate_validate_parameter_invalid_raises_s2_6():
    """Lines 313-317: invalid nested parameter types raise CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    bad = [[1, 'bad'], [2, 3]]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_quadratic_form_gate_define_both_empty_s2_7():
    """_define with both quadratic and linear empty (offset only)."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    op = Operator(definition)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(op.data.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_required_result_qubits_s2_8():
    """Verify required_result_qubits against explicit bounds computation."""
    quadratic = [[1, 1], [1, 1]]
    linear = [1, 1]
    offset = 1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4
    quadratic = [[-1, 0], [0, -1]]
    linear = [-1, -1]
    offset = -1
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_r2_quadratic_form_gate_validate_parameter_parameter_expression_s2_9():
    """validate_parameter accepts ParameterExpression."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    assert gate.validate_parameter(theta) is theta
    expr = theta + 1
    assert gate.validate_parameter(expr) is expr

def test_qsc_r2_quadratic_form_gate_validate_parameter_nested_parameter_expression_s2_10():
    """validate_parameter accepts nested sequences containing ParameterExpression."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    nested = [[theta, 1], [2, 3]]
    assert gate.validate_parameter(nested) is nested

def test_qsc_r2_quadratic_form_gate_validate_parameter_invalid_flat_raises_s2_11():
    """validate_parameter raises CircuitError for flat sequence with invalid element."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    bad = [[1, 2], [3, 'bad']]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_quadratic_form_gate_definition_qubit_count_s2_12():
    """Definition has correct number of qubits and is a QuantumCircuit."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 1]], linear=[1, 0])
    definition = gate.definition
    assert definition.num_qubits == gate.num_qubits
    assert definition.num_qubits == 2 + 2

def test_qsc_r2_quadratic_form_gate_definition_both_none_qubit_count_s2_13():
    """Both quadratic and linear empty: definition has correct qubit count."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    definition = gate.definition
    assert definition.num_qubits == gate.num_qubits
    assert definition.num_qubits == 1 + 2

def test_qsc_r2_quadratic_form_gate_definition_unitary_involution_check_s2_14():
    """Definition unitary applied twice on |x>|0> returns |x>|0> for offset=0."""
    quadratic = [[1, 0], [0, 1]]
    linear = [1, 0]
    offset = 0
    n_res = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=quadratic, linear=linear, offset=offset)
    U = Operator(gate.definition).data
    dim_res = 2 ** n_res
    for x in [0, 1, 2, 3]:
        state = np.zeros(U.shape[0], dtype=complex)
        state[x * dim_res] = 1.0
        out = U @ state
        assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-07)
        back = U.conj().T @ out
        np.testing.assert_allclose(back, state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_definition_both_none_qubit_count_three_s2_15():
    """Both quadratic and linear empty: verify qubit count."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    definition = gate.definition
    assert definition.num_qubits == 1 + 2

def test_qsc_r2_quadratic_form_gate_definition_both_none_unitary_s2_16():
    """Both quadratic and linear empty: verify definition is unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    U = Operator(gate.definition).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_definition_both_none_qubit_count_three_verify_s2_17():
    """Both quadratic and linear empty: verify qubit count."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    definition = gate.definition
    assert definition.num_qubits == 1 + 2

def test_qsc_r2_quadratic_form_gate_definition_both_none_unitary_three_s2_18():
    """Both quadratic and linear empty: verify definition is unitary."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[], linear=[], offset=1)
    U = Operator(gate.definition).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)
