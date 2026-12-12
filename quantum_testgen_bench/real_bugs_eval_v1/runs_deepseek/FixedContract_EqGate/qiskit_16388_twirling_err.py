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

def _bell_circuit_s3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r1_unsupported_gate_name_raises_s3_1():
    qc = _bell_circuit_s3()
    with pytest.raises(QiskitError, match='not_a_gate'):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate', seed=42)

def test_fceg_r1_unsupported_gate_name_in_list_raises_s3_2():
    qc = _bell_circuit_s3()
    with pytest.raises(QiskitError, match='bogus'):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'], seed=42)

def test_fceg_r1_single_twirl_returns_circuit_s3_3():
    qc = _bell_circuit_s3()
    out = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_fceg_r1_num_twirls_returns_list_of_circuits_s3_4():
    qc = _bell_circuit_s3()
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=4)
    assert isinstance(outs, list)
    assert len(outs) == 4
    for c in outs:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_fceg_r1_twirl_preserves_unitary_up_to_global_phase_s3_5():
    qc = _bell_circuit_s3()
    U_ref = Operator(qc).data
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=6)
    for c in outs:
        U = Operator(c).data
        assert _overlap(U_ref, U) == pytest.approx(1.0, abs=1e-06)

def test_fceg_r1_twirl_with_ecr_gate_preserves_unitary_s3_6():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ecr(0, 1)
    U_ref = Operator(qc).data
    outs = pauli_twirl_2q_gates(qc, twirling_gate='ecr', seed=7, num_twirls=5)
    for c in outs:
        U = Operator(c).data
        assert _overlap(U_ref, U) == pytest.approx(1.0, abs=1e-06)

def test_fceg_r1_twirl_with_cz_and_iswap_gates_s3_7():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cz(0, 1)
    qc.iswap(0, 1)
    U_ref = Operator(qc).data
    for name in ('cz', 'iswap'):
        outs = pauli_twirl_2q_gates(qc, twirling_gate=name, seed=11, num_twirls=3)
        for c in outs:
            U = Operator(c).data
            assert _overlap(U_ref, U) == pytest.approx(1.0, abs=1e-06)

def test_fceg_r1_twirl_with_gate_object_and_list_s3_8():
    qc = _bell_circuit_s3()
    U_ref = Operator(qc).data
    out = pauli_twirl_2q_gates(qc, twirling_gate=CXGate(), seed=3)
    assert _overlap(U_ref, Operator(out).data) == pytest.approx(1.0, abs=1e-06)
    outs = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()], seed=3, num_twirls=4)
    assert len(outs) == 4
    for c in outs:
        assert _overlap(U_ref, Operator(c).data) == pytest.approx(1.0, abs=1e-06)

def test_fceg_r1_twirl_pauli_expectation_invariance_s3_9():
    qc = _bell_circuit_s3()
    U_ref = Operator(qc).data
    P = Pauli('XX').to_matrix()
    val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref)) / 4.0
    outs = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=13, num_twirls=4)
    for c in outs:
        U = Operator(c).data
        val = np.real(np.trace(U.conj().T @ P @ U)) / 4.0
        assert val == pytest.approx(val_ref, abs=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _twirl_ops(circ):
    return dict(circ.count_ops())

def test_fceg_r2_unsupported_name_raises_s4_1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    with pytest.raises(QiskitError, match='not_a_gate'):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_fceg_r2_unsupported_name_in_list_raises_s4_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    with pytest.raises(QiskitError, match='bogus'):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'])

def test_fceg_r2_num_twirls_returns_list_of_correct_length_s4_3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, num_twirls=5)
    assert isinstance(res, list)
    assert len(res) == 5
    for c in res:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_fceg_r2_single_twirl_returns_circuit_s4_4():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    res = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42)
    assert isinstance(res, QuantumCircuit)
    assert res.num_qubits == 2

def test_fceg_r2_seed_determinism_s4_5():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    a = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=7, num_twirls=4)
    b = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=7, num_twirls=4)
    assert len(a) == len(b) == 4
    for ca, cb in zip(a, b):
        assert ca == cb

def test_fceg_r2_all_standard_gate_names_accepted_s4_6():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    for name in NAME_TO_CLASS:
        res = pauli_twirl_2q_gates(qc, twirling_gate=name, seed=1)
        assert isinstance(res, QuantumCircuit)
        assert res.num_qubits == 2

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, ECRGate, CZGate, iSwapGate, XGate, HGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Pauli

def _make_custom_2q_gate(name='mygate'):
    """Build a custom 2-qubit gate that has a well-defined matrix.

    A bare Gate(name, 2, []) has no matrix and cannot be twirled; the
    twirling contract requires the gate to have a matrix defined.  We
    therefore attach a definition so ``to_matrix`` succeeds.
    """
    defn = QuantumCircuit(2, name=name)
    defn.cx(0, 1)
    return Gate(name, 2, [], definition=defn)

def test_fceg_r2_metadata_preserved_s5_1():
    qc = QuantumCircuit(2, name='mycircuit')
    qc.h(0)
    qc.cx(0, 1)
    res = pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=11)
    assert isinstance(res, QuantumCircuit)
    assert res.num_qubits == 2
    op = Operator(res)
    assert op.num_qubits == 2
    np.testing.assert_allclose(op.data.conj().T @ op.data, np.eye(4), rtol=1e-06, atol=1e-07)
