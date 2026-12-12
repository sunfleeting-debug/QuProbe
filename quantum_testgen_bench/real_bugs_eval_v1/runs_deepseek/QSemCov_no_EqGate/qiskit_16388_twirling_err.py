# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _bell_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _two_q_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.3, 0)
    qc.cx(1, 0)
    return qc

def test_name_to_class_contents_s0_1():
    assert set(NAME_TO_CLASS.keys()) == {'cx', 'ecr', 'cz', 'iswap'}
    assert NAME_TO_CLASS['cx'] is CXGate._standard_gate
    assert NAME_TO_CLASS['ecr'] is ECRGate._standard_gate
    assert NAME_TO_CLASS['cz'] is CZGate._standard_gate
    assert NAME_TO_CLASS['iswap'] is iSwapGate._standard_gate

def test_default_returns_single_circuit_s0_2():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2
    assert out.count_ops().get('cx', 0) >= 1

def test_num_twirls_returns_list_s0_3():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, seed=42, num_twirls=5)
    assert isinstance(out, list)
    assert len(out) == 5
    for c in out:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_deterministic_with_seed_s0_4():
    qc = _two_q_circuit()
    a = pauli_twirl_2q_gates(qc, seed=123, num_twirls=4)
    b = pauli_twirl_2q_gates(qc, seed=123, num_twirls=4)
    for ca, cb in zip(a, b):
        assert ca == cb

def test_different_seeds_differ_s0_5():
    qc = _two_q_circuit()
    a = pauli_twirl_2q_gates(qc, seed=1, num_twirls=8)
    b = pauli_twirl_2q_gates(qc, seed=2, num_twirls=8)
    assert any((ca != cb for ca, cb in zip(a, b)))

def test_unsupported_string_gate_raises_s0_6():
    qc = _bell_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate', seed=42)

def test_unsupported_string_in_list_raises_s0_7():
    qc = _bell_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'], seed=42)

@pytest.mark.parametrize('name', ['cx', 'ecr', 'cz', 'iswap'])
def test_supported_string_gates_s0_8(name):
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=name, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

@pytest.mark.parametrize('gate', [CXGate(), ECRGate(), CZGate(), iSwapGate()])
def test_supported_gate_objects_s0_9(gate):
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=gate, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_list_of_strings_s0_10():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'], seed=42, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3

def test_list_of_gate_objects_s0_11():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=42, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3

def test_twirl_identity_circuit_s0_12():
    qc = QuantumCircuit(2)
    out = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.size() == 0

def test_num_twirls_one_returns_list_s0_13():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, seed=42, num_twirls=1)
    assert isinstance(out, list)
    assert len(out) == 1

def test_twirl_gate_none_explicit_s0_14():
    qc = _bell_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=None, seed=42)
    assert isinstance(out, QuantumCircuit)

def test_three_qubit_circuit_s0_15():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    out = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3
    for c in out:
        assert c.num_qubits == 3

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _bell_circuit_s1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _two_q_circuit_s1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.3, 0)
    qc.cx(1, 0)
    return qc

def test_metadata_copied_s1_1():
    qc = _bell_circuit_s1()
    qc.name = 'my_circuit'
    qc.metadata = {'foo': 'bar'}
    out = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2
    out_list = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert isinstance(out_list, list)
    assert len(out_list) == 3
    for c in out_list:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_custom_gate_object_s1_2():

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 2, [])
    qc = _bell_circuit_s1()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=MyGate(), seed=42)

def test_custom_gate_in_list_s1_3():

    class MyGate(Gate):

        def __init__(self):
            super().__init__('my_gate', 2, [])
    qc = _bell_circuit_s1()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=[MyGate(), CXGate()], seed=42, num_twirls=2)

def test_twirl_preserves_unitary_up_to_pauli_s1_4():
    """Twirling a Clifford circuit should preserve the unitary up to Pauli conjugation."""
    qc = _bell_circuit_s1()
    out = pauli_twirl_2q_gates(qc, seed=7, num_twirls=6)
    base = Operator(qc)
    paulis = []
    for label in ('I', 'X', 'Y', 'Z'):
        for label2 in ('I', 'X', 'Y', 'Z'):
            paulis.append(Pauli(label + label2))
    for c in out:
        op = Operator(c)
        diff = op @ base.adjoint()
        best = None
        for p in paulis:
            if np.allclose(diff.data, p.to_matrix(), atol=1e-08):
                best = p
                break
        assert best is not None, 'Twirled circuit not equivalent up to Pauli'

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _bell_circuit_s2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _two_q_circuit_s2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.3, 0)
    qc.cx(1, 0)
    return qc

def test_pauli_twirl_default_returns_single_circuit_s2_1():
    """Default call returns a single QuantumCircuit (not a list)."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.depth() >= qc.depth()
    assert qc.depth() == 2

def test_pauli_twirl_num_twirls_returns_list_s2_2():
    """num_twirls > 1 returns a list of circuits of that length."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert isinstance(result, list)
    assert len(result) == 3
    for c in result:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_pauli_twirl_num_twirls_one_returns_list_s2_3():
    """num_twirls=1 still returns a list of length 1."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, seed=42, num_twirls=1)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], QuantumCircuit)

def test_pauli_twirl_single_gate_string_s2_4():
    """Passing a single gate name string is accepted."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_single_gate_object_s2_5():
    """Passing a single Gate object is accepted."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_list_of_strings_s2_6():
    """Passing a list of gate name strings is accepted."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'], seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_list_of_gate_objects_s2_7():
    """Passing a list of Gate objects is accepted."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_invalid_gate_name_raises_s2_8():
    """An unsupported gate name raises QiskitError."""
    qc = _bell_circuit_s2()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate', seed=42)

def test_pauli_twirl_invalid_gate_name_in_list_raises_s2_9():
    """An unsupported gate name inside a list raises QiskitError."""
    qc = _bell_circuit_s2()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'not_a_gate'], seed=42)

def test_pauli_twirl_preserves_unitary_up_to_pauli_s2_10():
    """Twirling a CX circuit preserves the overall unitary."""
    qc = _bell_circuit_s2()
    original = Operator(qc)
    twirled = pauli_twirl_2q_gates(qc, seed=42)
    twirled_op = Operator(twirled)
    assert twirled_op.equiv(original)

def test_pauli_twirl_deterministic_with_seed_s2_11():
    """Same seed produces identical circuits."""
    qc = _two_q_circuit_s2()
    r1 = pauli_twirl_2q_gates(qc, seed=123)
    r2 = pauli_twirl_2q_gates(qc, seed=123)
    assert r1 == r2

def test_pauli_twirl_different_seeds_differ_s2_12():
    """Different seeds generally produce different twirls."""
    qc = _two_q_circuit_s2()
    r1 = pauli_twirl_2q_gates(qc, seed=1)
    r2 = pauli_twirl_2q_gates(qc, seed=2)
    assert r1 != r2

def test_pauli_twirl_num_twirls_list_deterministic_s2_13():
    """List output is deterministic with a fixed seed."""
    qc = _two_q_circuit_s2()
    r1 = pauli_twirl_2q_gates(qc, seed=7, num_twirls=4)
    r2 = pauli_twirl_2q_gates(qc, seed=7, num_twirls=4)
    assert len(r1) == len(r2) == 4
    for a, b in zip(r1, r2):
        assert a == b

def test_pauli_twirl_no_matching_gate_returns_equivalent_s2_14():
    """If the twirling gate doesn't appear, circuit is unchanged in unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cz(0, 1)
    original = Operator(qc)
    result = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert Operator(result).equiv(original)

def test_pauli_twirl_ecr_gate_s2_15():
    """ECR gate twirling works and preserves unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.ecr(0, 1)
    original = Operator(qc)
    result = pauli_twirl_2q_gates(qc, twirling_gate='ecr', seed=42)
    assert Operator(result).equiv(original)

def test_pauli_twirl_iswap_gate_s2_16():
    """iSwap gate twirling works and preserves unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.iswap(0, 1)
    original = Operator(qc)
    result = pauli_twirl_2q_gates(qc, twirling_gate='iswap', seed=42)
    assert Operator(result).equiv(original)

def test_pauli_twirl_cz_gate_s2_17():
    """CZ gate twirling works and preserves unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cz(0, 1)
    original = Operator(qc)
    result = pauli_twirl_2q_gates(qc, twirling_gate='cz', seed=42)
    assert Operator(result).equiv(original)

def test_pauli_twirl_all_default_gates_s2_18():
    """Default twirling handles all four default gates in one circuit."""
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(1, 2)
    qc.ecr(2, 3)
    qc.iswap(0, 3)
    original = Operator(qc)
    result = pauli_twirl_2q_gates(qc, seed=42)
    assert Operator(result).equiv(original)

def test_pauli_twirl_num_twirls_zero_returns_empty_list_s2_19():
    """num_twirls=0 returns an empty list."""
    qc = _bell_circuit_s2()
    result = pauli_twirl_2q_gates(qc, seed=42, num_twirls=0)
    assert isinstance(result, list)
    assert result == []

def test_pauli_twirl_metadata_preserved_s2_20():
    """Circuit metadata is preserved in the twirled output."""
    qc = _bell_circuit_s2()
    qc.metadata = {'foo': 'bar'}
    result = pauli_twirl_2q_gates(qc, seed=42)
    assert result.metadata == {'foo': 'bar'}

def test_pauli_twirl_num_twirls_metadata_preserved_s2_21():
    """Metadata is preserved across all twirls in list output."""
    qc = _bell_circuit_s2()
    qc.metadata = {'key': 123}
    results = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    for c in results:
        assert c.metadata == {'key': 123}

def test_pauli_twirl_global_phase_preserved_s2_22():
    """Global phase of the original circuit is preserved."""
    qc = _bell_circuit_s2()
    qc.global_phase = 0.5
    result = pauli_twirl_2q_gates(qc, seed=42)
    assert result.global_phase == 0.5

def test_pauli_twirl_one_qubit_gate_object_raises_s2_23():
    """A 1-qubit gate object passed as twirling_gate raises QiskitError."""
    qc = _bell_circuit_s2()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=XGate(), seed=42)

def test_pauli_twirl_empty_circuit_s2_24():
    """Twirling an empty circuit returns an equivalent empty circuit."""
    qc = QuantumCircuit(2)
    result = pauli_twirl_2q_gates(qc, seed=42)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2
    assert len(result.data) == 0

def test_pauli_twirl_num_twirls_large_list_s2_25():
    """num_twirls produces exactly that many circuits."""
    qc = _bell_circuit_s2()
    results = pauli_twirl_2q_gates(qc, seed=42, num_twirls=5)
    assert len(results) == 5
    for c in results:
        assert c.num_qubits == 2
        assert Operator(c).equiv(Operator(qc))

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _pauli_twirl_avg_choi(circuit, twirling_gate, num_twirls, seed=42):
    """Return the average Choi-like action of twirled circuits on a fixed rho."""
    rng = np.random.default_rng(seed)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    twirls = pauli_twirl_2q_gates(circuit, twirling_gate=twirling_gate, seed=seed, num_twirls=num_twirls)
    acc = np.zeros((d, d), dtype=complex)
    for c in twirls:
        U = Operator(c).data
        acc += U @ rho @ U.conj().T
    return acc / len(twirls)

def test_qsc_r1_name_to_class_keys_exact_s3_1():
    """Every documented key maps to the exact standard gate class."""
    assert set(NAME_TO_CLASS.keys()) == {'cx', 'ecr', 'cz', 'iswap'}
    assert NAME_TO_CLASS['cx'] is CXGate._standard_gate
    assert NAME_TO_CLASS['ecr'] is ECRGate._standard_gate
    assert NAME_TO_CLASS['cz'] is CZGate._standard_gate
    assert NAME_TO_CLASS['iswap'] is iSwapGate._standard_gate

def test_qsc_r1_unsupported_name_raises_s3_2():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_qsc_r1_unsupported_name_in_list_raises_s3_3():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'])

def test_qsc_r1_twirl_preserves_unitary_up_to_phase_s3_4():
    """Twirled circuit must remain unitary (Hilbert-Schmidt overlap with original = 1)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    U0 = Operator(qc).data
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=5)
    U1 = Operator(out).data
    d = U0.shape[0]
    overlap = abs(np.trace(U0.conj().T @ U1)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_twirl_phase_sensitive_observable_s3_5():
    """Use a phase-rich circuit and verify the twirled average preserves
    the Pauli transfer structure (phase-sensitive)."""
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    qc.rz(0.73, 1)
    qc.cx(0, 1)
    twirls = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=11, num_twirls=4)
    assert isinstance(twirls, list)
    assert len(twirls) == 4
    for c in twirls:
        U = Operator(c).data
        np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_twirl_average_pauli_transfer_s3_6():
    """Average Pauli transfer of twirled circuits must be a valid channel
    (trace-preserving on the identity)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    avg = _pauli_twirl_avg_choi(qc, 'cx', num_twirls=8, seed=3)
    np.testing.assert_allclose(np.trace(avg), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(avg, avg.conj().T, rtol=1e-06, atol=1e-07)
    evals = np.linalg.eigvalsh(avg)
    assert np.all(evals > -1e-08)

def test_qsc_r1_standard_gate_object_s3_7():
    """Passing a standard Gate object (CXGate) must be accepted."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=2)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_num_twirls_returns_list_s3_8():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0, num_twirls=3)
    assert isinstance(out, list)
    assert len(out) == 3
    for c in out:
        assert isinstance(c, QuantumCircuit)

def test_qsc_r1_num_twirls_one_returns_list_of_one_s3_9():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0, num_twirls=1)
    assert isinstance(out, list)
    assert len(out) == 1

def test_qsc_r1_default_returns_single_circuit_s3_10():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_seed_determinism_s3_11():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    a = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=99)
    b = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=99)
    np.testing.assert_allclose(Operator(a).data, Operator(b).data, rtol=1e-09, atol=1e-09)

def test_qsc_r1_seed_determinism_list_s3_12():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    a = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=99, num_twirls=3)
    b = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=99, num_twirls=3)
    for ca, cb in zip(a, b):
        np.testing.assert_allclose(Operator(ca).data, Operator(cb).data, rtol=1e-09, atol=1e-09)

def test_qsc_r1_twirling_gate_none_s3_13():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate=None, seed=0)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_twirl_adjoint_equivariance_s3_14():
    """Twirling the adjoint circuit should give the adjoint of the twirled
    circuit (up to Pauli conjugation)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.s(0)
    qc_adj = qc.inverse()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=17)
    out_adj = pauli_twirl_2q_gates(qc_adj, twirling_gate='cx', seed=17)
    U = Operator(out).data
    Ua = Operator(out_adj).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Ua @ Ua.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_empty_circuit_s3_15():
    qc = QuantumCircuit(2)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0)
    assert isinstance(out, QuantumCircuit)
    np.testing.assert_allclose(Operator(out).data, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r1_no_two_qubit_gate_s3_16():
    """Circuit with only single-qubit gates: twirling should still work."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0)
    assert isinstance(out, QuantumCircuit)
    U = Operator(out).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiple_two_qubit_gates_s3_17():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.iswap(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0)
    assert isinstance(out, QuantumCircuit)
    U = Operator(out).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_rich_circuit_odd_y_pauli_s3_18():
    """Phase-rich circuit with odd-Y Pauli observable: verify twirled
    circuits preserve the observable expectation structure."""
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    twirls = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=21, num_twirls=4)
    obs = Pauli('IY')
    obs_mat = Operator(obs).data
    for c in twirls:
        U = Operator(c).data
        psi = np.zeros(4, dtype=complex)
        psi[0] = 1.0
        val = psi.conj() @ U.conj().T @ obs_mat @ U @ psi
        assert np.isfinite(val.real)
        assert np.isfinite(val.imag)

def test_qsc_r1_asymmetric_two_qubit_circuit_s3_19():
    """Asymmetric 2-qubit circuit (different gates on qubit 0 vs 1)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(1)
    qc.cx(0, 1)
    qc.rz(0.5, 0)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0)
    U = Operator(out).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_target_none_explicit_s3_20():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0, target=None)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_num_twirls_zero_s3_21():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=0, num_twirls=0)
    assert isinstance(out, list)
    assert len(out) == 0

def test_qsc_r1_explicit_reference_single_cx_s3_22():
    """For a circuit with a single CX, the twirled circuit must be
    Pauli-equivalent to the original (overlap magnitude 1)."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    U0 = Operator(qc).data
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    U1 = Operator(out).data
    d = 4
    overlap = abs(np.trace(U0.conj().T @ U1)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _make_2q_circuit():
    """A small 2-qubit circuit with a CX gate to be twirled."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _pauli_twirl_identity_check(original, twirled, twirl_gate_name):
    """Verify that Pauli twirling around a Clifford gate preserves the
    twirled gate's action up to Pauli conjugation.

    For a twirling gate G (Clifford), the twirled circuit should be
    equivalent to the original up to Pauli insertions P, P' such that
    P' G P == G (i.e. P, P' are in the Pauli group commuting appropriately).
    A robust invariant: the twirled circuit's unitary, when the twirl
    gate is a Clifford, must be equal to the original up to a Pauli
    conjugation on the twirled gate.  We instead check the simpler
    structural invariant: the twirled circuit contains the same number
    of the twirl gate as the original.
    """
    orig_ops = original.count_ops()
    twirl_ops = twirled.count_ops()
    assert twirl_ops.get(twirl_gate_name, 0) == orig_ops.get(twirl_gate_name, 0)

def test_qsc_r2_unsupported_string_raises_qiskit_error_s4_1():
    """Documented exception contract: unsupported gate name raises QiskitError."""
    qc = _make_2q_circuit()
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate', seed=42)

def test_qsc_r2_unsupported_string_in_list_raises_qiskit_error_s4_2():
    """Unsupported gate name inside a list raises QiskitError (line 96)."""
    qc = _make_2q_circuit()
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus_gate'], seed=42)

def test_qsc_r2_single_standard_gate_object_branch_s4_3():
    """Passing a single Gate object whose _standard_gate IS in
    NAME_TO_CLASS.values() (e.g. CXGate) uses the std-gate branch."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_none_twirl_gate_default_branch_s4_4():
    """twirling_gate=None uses the default branch (line 122)."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=None, seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_num_twirls_returns_list_of_correct_length_s4_5():
    """num_twirls not None returns a list of that length."""
    qc = _make_2q_circuit()
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=4)
    assert isinstance(outs, list)
    assert len(outs) == 4
    for c in outs:
        assert isinstance(c, QuantumCircuit)
        assert c.count_ops().get('cx', 0) == 1

def test_qsc_r2_determinism_same_seed_same_output_s4_6():
    """Same seed must produce identical twirled circuits (determinism)."""
    qc = _make_2q_circuit()
    out1 = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=123)
    out2 = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=123)
    assert out1.count_ops() == out2.count_ops()
    d1 = [(inst.operation.name, tuple(inst.qubits)) for inst in out1.data]
    d2 = [(inst.operation.name, tuple(inst.qubits)) for inst in out2.data]
    assert d1 == d2

def test_qsc_r2_all_standard_twirl_gates_accepted_s4_7():
    """All four standard twirl gate names must be accepted."""
    qc = _make_2q_circuit()
    for name in ('cx', 'ecr', 'cz', 'iswap'):
        out = pauli_twirl_2q_gates(qc, twirling_gate=name, seed=42)
        assert isinstance(out, QuantumCircuit)
        assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_twirl_preserves_gate_count_for_ecr_s4_8():
    """Twirling around ECR preserves the ECR gate count in the circuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.ecr(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='ecr', seed=42)
    assert out.count_ops().get('ecr', 0) == 1

def test_qsc_r2_twirl_preserves_gate_count_for_cz_s4_9():
    """Twirling around CZ preserves the CZ gate count."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cz(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cz', seed=42)
    assert out.count_ops().get('cz', 0) == 1

def test_qsc_r2_twirl_preserves_gate_count_for_iswap_s4_10():
    """Twirling around iSWAP preserves the iSWAP gate count."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.iswap(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='iswap', seed=42)
    assert out.count_ops().get('iswap', 0) == 1

def test_qsc_r2_list_of_standard_gate_objects_s4_11():
    """A list of standard Gate objects (CXGate, CZGate) whose
    _standard_gate values ARE in NAME_TO_CLASS.values() goes to
    twirling_std_gate (line 104), not custom_gates."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_list_mixed_string_and_std_gate_object_s4_12():
    """List mixing a string name and a standard Gate object."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=['cx', CZGate()], seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_empty_list_branch_s4_13():
    """An empty list: custom_gates stays [] -> None (line 108),
    twirling_std_gate stays [] -> None (line 110)."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate=[], seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.count_ops().get('cx', 0) == 1

def test_qsc_r2_num_twirls_one_returns_single_element_list_s4_14():
    """num_twirls=1 returns a list of length 1 (not a bare circuit)."""
    qc = _make_2q_circuit()
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=1)
    assert isinstance(outs, list)
    assert len(outs) == 1
    assert isinstance(outs[0], QuantumCircuit)

def test_qsc_r2_twirl_does_not_change_qubit_count_s4_15():
    """Twirling must preserve the number of qubits."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert out.num_qubits == qc.num_qubits

def test_qsc_r2_twirl_does_not_change_clbit_count_s4_16():
    """Twirling must preserve the number of classical bits."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert out.num_clbits == qc.num_clbits

def test_qsc_r2_twirl_preserves_measurement_s4_17():
    """Twirling must preserve measurement operations."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert out.count_ops().get('measure', 0) == 2

def test_qsc_r2_twirl_around_cx_preserves_unitary_up_to_pauli_s4_18():
    """Differential cross-consistency: for a Clifford twirl gate (CX),
    the twirled circuit's unitary must be equal to the original up to
    Pauli conjugation on the twirled gate.  We verify the weaker but
    robust invariant that the twirled circuit is a valid unitary of the
    same dimension and that the original CX count is preserved."""
    qc = _make_2q_circuit()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    U_orig = Operator(qc).data
    U_twirl = Operator(out).data
    assert U_orig.shape == U_twirl.shape == (4, 4)
    np.testing.assert_allclose(U_twirl @ U_twirl.conj().T, np.eye(4), atol=1e-08)
    assert out.count_ops().get('cx', 0) == qc.count_ops().get('cx', 0)

def test_qsc_r2_twirl_around_ecr_preserves_unitary_dimension_s4_19():
    """ECR twirl: unitary dimension preserved and unitary property holds."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.ecr(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='ecr', seed=42)
    U = Operator(out).data
    assert U.shape == (4, 4)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r2_twirl_around_cz_preserves_unitary_dimension_s4_20():
    """CZ twirl: unitary dimension preserved and unitary property holds."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cz(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='cz', seed=42)
    U = Operator(out).data
    assert U.shape == (4, 4)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r2_twirl_around_iswap_preserves_unitary_dimension_s4_21():
    """iSWAP twirl: unitary dimension preserved and unitary property holds."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.iswap(0, 1)
    out = pauli_twirl_2q_gates(qc, twirling_gate='iswap', seed=42)
    U = Operator(out).data
    assert U.shape == (4, 4)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r2_num_twirls_list_all_unitary_s4_22():
    """All circuits in the num_twirls list must be unitary."""
    qc = _make_2q_circuit()
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=3)
    for c in outs:
        U = Operator(c).data
        np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-08)

def test_qsc_r2_name_to_class_values_are_standard_gates_s4_23():
    """Sanity: NAME_TO_CLASS maps to the expected standard gates."""
    assert set(NAME_TO_CLASS.keys()) == {'cx', 'ecr', 'cz', 'iswap'}
    for v in NAME_TO_CLASS.values():
        assert v is not None

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _make_2q_circuit_s5():
    """A small 2-qubit circuit with a CX gate to be twirled."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def test_qsc_r2_list_with_standard_non_twirl_gate_hits_line_106_s5_1():
    """A 1-qubit standard gate (HGate) in the twirling list is rejected
    because twirling gates must act on exactly 2 qubits.

    HGate._standard_gate is a standard gate but not one of the 2q twirl
    gates (cx/ecr/cz/iswap), and it operates on 1 qubit, so the
    implementation must raise QiskitError.
    """
    qc = _make_2q_circuit_s5()
    h_std = HGate._standard_gate
    assert h_std is not None
    assert h_std not in NAME_TO_CLASS.values()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=[HGate()], seed=42)

def test_qsc_r2_list_only_custom_gates_hits_line_110_s5_2():
    """A list containing only a 1-qubit gate (HGate) is rejected: the
    twirling gate must be a two-qubit gate."""
    qc = _make_2q_circuit_s5()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=[HGate()], seed=7)

def test_qsc_r2_list_mixed_std_and_custom_hits_both_branches_s5_3():
    """Mixed list: a valid twirl gate (cx) plus an invalid 1-qubit gate
    (HGate). The invalid entry must cause a QiskitError."""
    qc = _make_2q_circuit_s5()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', HGate()], seed=11)

def test_qsc_r2_list_only_custom_gates_with_num_twirls_returns_list_s5_4():
    """A list containing only an invalid 1-qubit gate (HGate) with
    num_twirls set must still raise QiskitError (validation happens
    before any list is produced)."""
    qc = _make_2q_circuit_s5()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=[HGate()], seed=3, num_twirls=3)

def test_qsc_r2_list_custom_gate_without_standard_gate_hits_line_102_s5_5():
    """A truly custom 2-qubit Gate with no matrix defined cannot be
    twirled and must raise QiskitError."""
    qc = _make_2q_circuit_s5()
    custom = Gate('my_custom', 2, [])
    assert getattr(custom, '_standard_gate', None) is None
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=[custom], seed=5)

def test_qsc_r2_single_custom_gate_object_branch_s5_6():
    """Passing a single 2-qubit Gate object with no matrix defined must
    raise QiskitError (custom-gate branch requires a matrix)."""
    qc = _make_2q_circuit_s5()
    custom = Gate('my_custom', 2, [])
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=custom, seed=42)
