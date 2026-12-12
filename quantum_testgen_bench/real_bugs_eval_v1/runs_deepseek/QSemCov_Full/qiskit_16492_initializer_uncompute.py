# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def _random_state(n, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return vec / np.linalg.norm(vec)

def test_initialize_basic_construction_and_params_s0_1():
    vec = _random_state(2, seed=1)
    init = Initialize(vec)
    assert init.num_qubits == 2
    assert init.num_clbits == 0
    assert init.name == 'initialize'
    params = np.asarray(init.params, dtype=complex)
    assert params.shape == (4,)
    np.testing.assert_allclose(params, vec, atol=1e-12)

def test_initialize_normalize_flag_scales_amplitudes_s0_2():
    raw = np.array([1.0, 1.0, 1.0, 1.0], dtype=complex)
    init = Initialize(raw, normalize=True)
    params = np.asarray(init.params, dtype=complex)
    np.testing.assert_allclose(np.linalg.norm(params), 1.0, atol=1e-12)
    np.testing.assert_allclose(params, raw / 2.0, atol=1e-12)

def test_initialize_unnormalized_raises_s0_3():
    raw = np.array([1.0, 1.0, 1.0, 1.0], dtype=complex)
    with pytest.raises(Exception):
        Initialize(raw, normalize=False)

def test_initialize_from_statevector_s0_4():
    vec = _random_state(2, seed=7)
    sv = Statevector(vec)
    init = Initialize(sv)
    assert init.num_qubits == 2
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), vec, atol=1e-12)

def test_initialize_definition_prepares_correct_state_s0_5():
    vec = _random_state(2, seed=11)
    init = Initialize(vec)
    qc = QuantumCircuit(2)
    qc.append(init, [0, 1])
    sv = Statevector(qc)
    np.testing.assert_allclose(np.asarray(sv.data, dtype=complex), vec, atol=1e-10)

def test_gates_to_uncompute_inverts_stateprep_s0_6():
    vec = _random_state(2, seed=13)
    init = Initialize(vec)
    uncompute = init.gates_to_uncompute()
    assert isinstance(uncompute, QuantumCircuit)
    assert uncompute.num_qubits == 2
    qc = QuantumCircuit(2)
    qc.append(init._stateprep, [0, 1])
    qc.compose(uncompute, inplace=True)
    sv = Statevector(qc)
    expected = np.zeros(4, dtype=complex)
    expected[0] = 1.0
    np.testing.assert_allclose(np.asarray(sv.data, dtype=complex), expected, atol=1e-10)

def test_params_setter_updates_stateprep_s0_7():
    vec1 = _random_state(2, seed=21)
    vec2 = _random_state(2, seed=22)
    init = Initialize(vec1)
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), vec1, atol=1e-12)
    init.params = vec2
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), vec2, atol=1e-12)
    np.testing.assert_allclose(np.asarray(init._stateprep.params, dtype=complex), vec2, atol=1e-12)

def test_inverse_raises_circuit_error_s0_8():
    vec = _random_state(1, seed=31)
    init = Initialize(vec)
    with pytest.raises(CircuitError):
        init.inverse()

def test_initialize_single_qubit_plus_state_s0_9():
    vec = np.array([1, 1], dtype=complex) / np.sqrt(2)
    init = Initialize(vec)
    assert init.num_qubits == 1
    qc = QuantumCircuit(1)
    qc.append(init, [0])
    sv = Statevector(qc)
    np.testing.assert_allclose(np.asarray(sv.data, dtype=complex), vec, atol=1e-10)

def test_initialize_three_qubit_ghz_s0_10():
    vec = np.zeros(8, dtype=complex)
    vec[0] = 1 / np.sqrt(2)
    vec[7] = 1 / np.sqrt(2)
    init = Initialize(vec)
    assert init.num_qubits == 3
    qc = QuantumCircuit(3)
    qc.append(init, [0, 1, 2])
    sv = Statevector(qc)
    np.testing.assert_allclose(np.asarray(sv.data, dtype=complex), vec, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def _random_state_s1(n, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return vec / np.linalg.norm(vec)

def _get_state_vector(init):
    """Extract the state vector from an Initialize instance's params."""
    params = init.params
    if len(params) == 1 and hasattr(params[0], '__len__'):
        return np.asarray(params[0], dtype=complex)
    return np.asarray(params, dtype=complex)

def test_initialize_definition_structure_s1_1():
    vec = _random_state_s1(2, seed=3)
    init = Initialize(vec)
    defn = init.definition
    assert isinstance(defn, QuantumCircuit)
    assert defn.num_qubits == 2
    ops = defn.data
    reset_ops = [op for op in ops if op.operation.name == 'reset']
    assert len(reset_ops) == 2
    for op in reset_ops:
        assert len(op.qubits) == 1
    prep_ops = [op for op in ops if isinstance(op.operation, StatePreparation)]
    assert len(prep_ops) == 1
    assert prep_ops[0].operation.num_qubits == 2

def test_initialize_definition_reset_then_prep_order_s1_2():
    vec = _random_state_s1(2, seed=55)
    init = Initialize(vec)
    defn = init.definition
    names = [inst.operation.name for inst in defn.data]
    assert names[0] == 'reset'
    assert names[1] == 'reset'
    assert names[2] == 'state_preparation'

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector, Operator

def _complex_phase_state(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_inverse_raises_on_int_basis_state_s2_1():
    init = Initialize(3, num_qubits=2)
    with pytest.raises(CircuitError):
        init.inverse()

def test_qsc_r1_initialize_from_int_creates_basis_state_s2_2():
    init = Initialize(2, num_qubits=2)
    qc = QuantumCircuit(2)
    qc.append(init._stateprep, [0, 1])
    sv = Statevector.from_int(0, 4).evolve(qc)
    expected = np.zeros(4, dtype=complex)
    expected[2] = 1.0
    np.testing.assert_allclose(sv.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_invalid_params_raises_s2_3():
    with pytest.raises(Exception):
        Initialize([1.0, 2.0, 3.0], num_qubits=1)

def test_qsc_r1_invalid_string_label_raises_s2_4():
    with pytest.raises(Exception):
        Initialize('abc', num_qubits=2)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector, Operator

def _complex_phase_state_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def _complex_unitary_s3(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_inverse_raises_on_complex_phase_state_s3_1():
    psi = _complex_phase_state_s3(2, seed=1)
    init = Initialize(psi)
    with pytest.raises(CircuitError) as exc:
        init.inverse()
    assert 'not unitary' in str(exc.value)
    assert 'StatePreparation' in str(exc.value)

def test_qsc_r1_inverse_raises_on_entangled_2q_state_s3_2():
    psi = np.array([1.0, 0.0, 0.0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    init = Initialize(psi)
    with pytest.raises(CircuitError):
        init.inverse(annotated=True)

def test_qsc_r1_inverse_raises_on_string_label_s3_3():
    init = Initialize('01')
    with pytest.raises(CircuitError):
        init.inverse()

def test_qsc_r1_gates_to_uncompute_is_inverse_of_stateprep_definition_s3_4():
    psi = _complex_phase_state_s3(2, seed=3)
    init = Initialize(psi)
    g2u = init.gates_to_uncompute()
    sp_def = init._stateprep.definition
    expected = sp_def.inverse()
    U1 = Operator(g2u).data
    U2 = Operator(expected).data
    d = U1.shape[0]
    overlap = abs(np.trace(U2.conj().T @ U1)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector, Operator

def _complex_phase_state_s4(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_r2_initialize_from_int_index_s4_1():
    init = Initialize(2, num_qubits=2)
    init._define()
    qc = QuantumCircuit(2)
    qc.append(init, [0, 1])
    sv = Statevector.from_instruction(qc)
    expected = np.zeros(4, dtype=complex)
    expected[2] = 1.0
    np.testing.assert_allclose(sv.data, expected, rtol=1e-06, atol=1e-07)
