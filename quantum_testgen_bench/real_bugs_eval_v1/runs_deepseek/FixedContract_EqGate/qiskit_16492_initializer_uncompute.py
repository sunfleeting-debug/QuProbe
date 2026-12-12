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
from qiskit.quantum_info import Statevector

def test_fceg_r1_complex_phase_statevector_roundtrip_s2_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    init = Initialize(psi)
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), psi, rtol=1e-09, atol=1e-12)
    defn = init.definition
    assert defn.num_qubits == 1
    sp = init._stateprep
    np.testing.assert_allclose(np.asarray(sp.params, dtype=complex), psi, rtol=1e-09, atol=1e-12)
    proj = np.outer(psi, psi.conj())
    np.testing.assert_allclose(proj, proj.conj().T, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.trace(proj), 1.0, rtol=1e-09, atol=1e-12)

def test_fceg_r1_entangled_2q_statevector_projector_s2_2():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    init = Initialize(psi)
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), psi, rtol=1e-09, atol=1e-12)
    uncompute = init.gates_to_uncompute()
    assert isinstance(uncompute, QuantumCircuit)
    assert uncompute.num_qubits == 2
    proj = np.outer(psi, psi.conj())
    np.testing.assert_allclose(np.trace(proj), 1.0, rtol=1e-09, atol=1e-12)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    Y0 = np.kron(Y, I)
    expY = np.real(psi.conj() @ Y0 @ psi)
    np.testing.assert_allclose(expY, 0.0, atol=1e-09)

def test_fceg_r1_normalize_flag_scales_amplitudes_s2_3():
    raw = np.array([3.0 + 1j, 4.0 - 2j], dtype=complex)
    init = Initialize(raw, normalize=True)
    got = np.asarray(init.params, dtype=complex)
    expected = raw / np.linalg.norm(raw)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(got), 1.0, rtol=1e-09, atol=1e-12)

def test_fceg_r1_params_setter_updates_stateprep_s2_4():
    psi1 = np.array([1.0, 0.0], dtype=complex)
    psi2 = np.array([0.0, 1.0], dtype=complex)
    init = Initialize(psi1)
    init.params = psi2
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), psi2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.asarray(init._stateprep.params, dtype=complex), psi2, rtol=1e-09, atol=1e-12)

def test_fceg_r1_inverse_raises_circuit_error_s2_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    init = Initialize(psi)
    with pytest.raises(CircuitError) as excinfo:
        init.inverse()
    assert 'not unitary' in str(excinfo.value)
    assert 'StatePreparation' in str(excinfo.value)

def test_fceg_r1_broadcast_arguments_matches_stateprep_s2_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    init = Initialize(psi)
    qr = QuantumRegister(1, 'q')
    qargs = [[qr[0]]]
    cargs = []
    gen = init.broadcast_arguments(qargs, cargs)
    out = list(gen)
    assert len(out) == 1
    qarg_out, carg_out = out[0]
    assert list(qarg_out) == [qr[0]]
    assert list(carg_out) == []

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector, Operator

def _phase_state(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return v

def test_fceg_r2_gates_to_uncompute_is_inverse_of_stateprep_s3_1():
    """[O3] gates_to_uncompute == stateprep.definition.inverse() (round-trip)."""
    psi = _phase_state(4, seed=2)
    init = Initialize(psi)
    g2u = init.gates_to_uncompute()
    ref = init._stateprep.definition.inverse()
    U1 = Operator(g2u).data
    U2 = Operator(ref).data
    d = U1.shape[0]
    overlap = abs(np.trace(U2.conj().T @ U1)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_params_setter_updates_stateprep_s3_2():
    """[O4] Setting params must propagate to underlying StatePreparation."""
    psi1 = _phase_state(2, seed=3)
    psi2 = _phase_state(2, seed=4)
    init = Initialize(psi1)
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), psi1, rtol=1e-09, atol=1e-12)
    init.params = psi2
    np.testing.assert_allclose(np.asarray(init.params, dtype=complex), psi2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.asarray(init._stateprep.params, dtype=complex), psi2, rtol=1e-09, atol=1e-12)

def test_fceg_r2_inverse_raises_circuit_error_s3_3():
    """[O4] Documented exception contract: inverse() raises CircuitError."""
    psi = _phase_state(2, seed=5)
    init = Initialize(psi)
    with pytest.raises(CircuitError) as excinfo:
        init.inverse()
    msg = str(excinfo.value)
    assert 'not unitary' in msg
    assert 'StatePreparation' in msg

def test_fceg_r2_broadcast_arguments_matches_stateprep_s3_4():
    """[O4] broadcast_arguments delegates to StatePreparation (differential)."""
    psi = _phase_state(4, seed=6)
    init = Initialize(psi)
    qr = QuantumRegister(2, 'q')
    qargs = [[qr[0]], [qr[1]]]
    cargs = []
    got = list(init.broadcast_arguments(qargs, cargs))
    ref = list(init._stateprep.broadcast_arguments(qargs, cargs))
    assert len(got) == len(ref)
    for (gq, gc), (rq, rc) in zip(got, ref):
        assert gq == rq
        assert gc == rc

def test_fceg_r2_definition_acts_as_state_prep_on_zero_s3_5():
    """[O1] Applying Initialize.definition to |0...0> yields the target state."""
    psi = _phase_state(4, seed=7)
    init = Initialize(psi)
    qc = QuantumCircuit(2)
    qc.append(init, [0, 1])
    sv = Statevector.from_instruction(qc)
    got = np.asarray(sv.data, dtype=complex)
    np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(psi, psi.conj()), rtol=1e-06, atol=1e-07)
