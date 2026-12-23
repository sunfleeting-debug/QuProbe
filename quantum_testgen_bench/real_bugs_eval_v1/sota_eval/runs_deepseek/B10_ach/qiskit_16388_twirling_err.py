# === Segment 0 ===
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.standard_gates import CXGate, ECRGate, CZGate, iSwapGate
from qiskit.circuit.twirling import pauli_twirl_2q_gates
from qiskit.exceptions import QiskitError

def _make_bell_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _make_cx_circuit():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    return qc

def test_pauli_twirl_2q_gates_returns_quantum_circuit_by_default_s0_1():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc)
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_returns_list_when_num_twirls_given_s0_2():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, num_twirls=3)
    assert isinstance(result, list)
    assert len(result) == 3
    assert all((isinstance(c, QuantumCircuit) for c in result))

def test_pauli_twirl_2q_gates_num_twirls_one_returns_list_s0_3():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, num_twirls=1)
    assert isinstance(result, list)
    assert len(result) == 1

def test_pauli_twirl_2q_gates_preserves_qubit_count_s0_4():
    qc = _make_bell_circuit()
    result = pauli_twirl_2q_gates(qc)
    assert result.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_preserves_qubit_count_list_s0_5():
    qc = _make_bell_circuit()
    results = pauli_twirl_2q_gates(qc, num_twirls=4)
    for r in results:
        assert r.num_qubits == qc.num_qubits

def test_pauli_twirl_2q_gates_preserves_metadata_s0_6():
    qc = _make_cx_circuit()
    qc.metadata = {'key': 'value'}
    result = pauli_twirl_2q_gates(qc)
    assert result.metadata == {'key': 'value'}

def test_pauli_twirl_2q_gates_preserves_metadata_list_s0_7():
    qc = _make_cx_circuit()
    qc.metadata = {'key': 'value'}
    results = pauli_twirl_2q_gates(qc, num_twirls=2)
    for r in results:
        assert r.metadata == {'key': 'value'}

def test_pauli_twirl_2q_gates_does_not_mutate_input_s0_8():
    qc = _make_cx_circuit()
    original_data = list(qc.data)
    pauli_twirl_2q_gates(qc)
    assert list(qc.data) == original_data

def test_pauli_twirl_2q_gates_with_string_gate_cx_s0_9():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate='cx')
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_string_gate_ecr_s0_10():
    qc = QuantumCircuit(2)
    qc.ecr(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate='ecr')
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_string_gate_cz_s0_11():
    qc = QuantumCircuit(2)
    qc.cz(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate='cz')
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_string_gate_iswap_s0_12():
    qc = QuantumCircuit(2)
    qc.iswap(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate='iswap')
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_gate_instance_cx_s0_13():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate=CXGate())
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_gate_instance_ecr_s0_14():
    qc = QuantumCircuit(2)
    qc.ecr(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate=ECRGate())
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_gate_instance_cz_s0_15():
    qc = QuantumCircuit(2)
    qc.cz(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate=CZGate())
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_gate_instance_iswap_s0_16():
    qc = QuantumCircuit(2)
    qc.iswap(0, 1)
    result = pauli_twirl_2q_gates(qc, twirling_gate=iSwapGate())
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_list_of_strings_s0_17():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'])
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_list_of_gates_s0_18():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), CZGate()])
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_mixed_list_s0_19():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate=['cx', CZGate()])
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_none_twirling_gate_s0_20():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, twirling_gate=None)
    assert isinstance(result, QuantumCircuit)

def test_pauli_twirl_2q_gates_with_seed_is_deterministic_s0_21():
    qc = _make_cx_circuit()
    r1 = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    r2 = pauli_twirl_2q_gates(qc, seed=42, num_twirls=3)
    assert len(r1) == len(r2)
    for c1, c2 in zip(r1, r2):
        assert c1 == c2

def test_pauli_twirl_2q_gates_with_seed_single_circuit_deterministic_s0_22():
    qc = _make_cx_circuit()
    r1 = pauli_twirl_2q_gates(qc, seed=123)
    r2 = pauli_twirl_2q_gates(qc, seed=123)
    assert r1 == r2

def test_pauli_twirl_2q_gates_unsupported_string_gate_raises_s0_23():
    qc = _make_cx_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_pauli_twirl_2q_gates_unsupported_string_gate_in_list_raises_s0_24():
    qc = _make_cx_circuit()
    with pytest.raises(QiskitError):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'not_a_gate'])

def test_pauli_twirl_2q_gates_empty_circuit_s0_25():
    qc = QuantumCircuit(2)
    result = pauli_twirl_2q_gates(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_2q_gates_empty_circuit_list_s0_26():
    qc = QuantumCircuit(2)
    results = pauli_twirl_2q_gates(qc, num_twirls=2)
    assert isinstance(results, list)
    assert len(results) == 2

def test_pauli_twirl_2q_gates_circuit_without_2q_gates_s0_27():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(1)
    result = pauli_twirl_2q_gates(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_2q_gates_multiple_cx_gates_s0_28():
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    result = pauli_twirl_2q_gates(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3

def test_pauli_twirl_2q_gates_multiple_cx_gates_list_s0_29():
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    results = pauli_twirl_2q_gates(qc, num_twirls=3)
    assert len(results) == 3
    for r in results:
        assert r.num_qubits == 3

def test_pauli_twirl_2q_gates_with_register_s0_30():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.cx(qr[0], qr[1])
    result = pauli_twirl_2q_gates(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_pauli_twirl_2q_gates_num_twirls_zero_returns_empty_list_s0_31():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc, num_twirls=0)
    assert isinstance(result, list)
    assert len(result) == 0

def test_pauli_twirl_2q_gates_returns_distinct_circuit_objects_s0_32():
    qc = _make_cx_circuit()
    result = pauli_twirl_2q_gates(qc)
    assert result is not qc

def test_pauli_twirl_2q_gates_list_returns_distinct_objects_s0_33():
    qc = _make_cx_circuit()
    results = pauli_twirl_2q_gates(qc, num_twirls=3)
    assert len({id(r) for r in results}) == 3

# === Segment 1 ===
import pytest
from unittest.mock import patch, MagicMock
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.standard_gates import CXGate, ECRGate, CZGate, iSwapGate
from qiskit.exceptions import QiskitError
from qiskit.circuit import twirling
from qiskit.circuit.twirling import pauli_twirl_2q_gates, NAME_TO_CLASS

def _make_circuit():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    return qc

def _fake_twirl_rs(data, std_gates, custom_gates, seed, num_twirls, target):
    """Return a list of circuit data objects (mocked)."""
    return [MagicMock(name=f'data_{i}') for i in range(num_twirls)]

def _fake_from_circuit_data(data):
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    return qc

def test_name_to_class_contains_expected_gates_s1_1():
    assert set(NAME_TO_CLASS.keys()) == {'cx', 'ecr', 'cz', 'iswap'}
    assert NAME_TO_CLASS['cx'] is CXGate._standard_gate
    assert NAME_TO_CLASS['ecr'] is ECRGate._standard_gate
    assert NAME_TO_CLASS['cz'] is CZGate._standard_gate
    assert NAME_TO_CLASS['iswap'] is iSwapGate._standard_gate

def test_unsupported_string_gate_raises_s1_2():
    qc = _make_circuit()
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate='not_a_gate')

def test_unsupported_string_gate_in_list_raises_s1_3():
    qc = _make_circuit()
    with pytest.raises(QiskitError, match='not supported'):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'bogus'])

def test_unsupported_string_gate_in_list_raises_before_rs_call_s1_4():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs') as mock_rs:
        with pytest.raises(QiskitError):
            pauli_twirl_2q_gates(qc, twirling_gate=['bogus'])
        mock_rs.assert_not_called()

def test_string_gate_passes_std_gate_list_s1_5():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate='cx')
        args = mock_rs.call_args[0]
        assert args[1] == [CXGate._standard_gate]
        assert args[2] is None

def test_string_gate_ecr_passes_correct_std_gate_s1_6():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate='ecr')
        args = mock_rs.call_args[0]
        assert args[1] == [ECRGate._standard_gate]

def test_list_of_strings_all_std_gates_s1_7():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', 'cz'])
        args = mock_rs.call_args[0]
        assert args[1] == [CXGate._standard_gate, CZGate._standard_gate]
        assert args[2] is None

def test_list_with_custom_gate_object_s1_8():
    qc = _make_circuit()
    custom = Gate('my_gate', 2, [])
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=[custom])
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] == [custom]

def test_list_with_std_gate_object_s1_9():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=[CXGate()])
        args = mock_rs.call_args[0]
        assert args[1] == [CXGate._standard_gate]
        assert args[2] is None

def test_list_with_mixed_std_and_custom_s1_10():
    qc = _make_circuit()
    custom = Gate('my_gate', 2, [])
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=['cx', custom])
        args = mock_rs.call_args[0]
        assert args[1] == [CXGate._standard_gate]
        assert args[2] == [custom]

def test_list_with_gate_having_non_standard_std_gate_attr_s1_11():
    """A gate whose _standard_gate is not in NAME_TO_CLASS.values() -> custom."""
    qc = _make_circuit()
    fake_gate = MagicMock(spec=Gate)
    fake_gate._standard_gate = 'some_other_std_gate'
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=[fake_gate])
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] == [fake_gate]

def test_single_std_gate_object_s1_12():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=CZGate())
        args = mock_rs.call_args[0]
        assert args[1] == [CZGate._standard_gate]
        assert args[2] is None

def test_single_custom_gate_object_s1_13():
    qc = _make_circuit()
    custom = Gate('my_gate', 2, [])
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=custom)
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] == [custom]

def test_single_gate_with_non_standard_std_gate_attr_s1_14():
    qc = _make_circuit()
    fake_gate = MagicMock(spec=Gate)
    fake_gate._standard_gate = 'not_in_map'
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=fake_gate)
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] == [fake_gate]

def test_none_twirling_gate_passes_none_s1_15():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=None)
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] is None

def test_num_twirls_none_returns_single_circuit_s1_16():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        result = pauli_twirl_2q_gates(qc, twirling_gate='cx')
        assert isinstance(result, QuantumCircuit)
        assert mock_rs.call_args[0][4] == 1

def test_num_twirls_specified_returns_list_s1_17():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        result = pauli_twirl_2q_gates(qc, twirling_gate='cx', num_twirls=3)
        assert isinstance(result, list)
        assert len(result) == 3
        assert mock_rs.call_args[0][4] == 3

def test_num_twirls_one_returns_list_of_one_s1_18():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        result = pauli_twirl_2q_gates(qc, twirling_gate='cx', num_twirls=1)
        assert isinstance(result, list)
        assert len(result) == 1

def test_seed_and_target_passed_to_rs_s1_19():
    qc = _make_circuit()
    target = MagicMock()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=42, target=target)
        args = mock_rs.call_args[0]
        assert args[3] == 42
        assert args[5] is target

def test_seed_none_passed_through_s1_20():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate='cx', seed=None)
        assert mock_rs.call_args[0][3] is None

def test_metadata_copied_single_circuit_s1_21():
    qc = _make_circuit()
    qc.name = 'my_circuit'
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs), patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data), patch.object(twirling, '_copy_metadata') as mock_copy:
        pauli_twirl_2q_gates(qc, twirling_gate='cx')
        mock_copy.assert_called_once()
        assert mock_copy.call_args[0][0] is qc

def test_metadata_copied_for_each_twirl_in_list_s1_22():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs), patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data), patch.object(twirling, '_copy_metadata') as mock_copy:
        pauli_twirl_2q_gates(qc, twirling_gate='cx', num_twirls=4)
        assert mock_copy.call_count == 4

def test_circuit_data_passed_to_rs_s1_23():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate='cx')
        assert mock_rs.call_args[0][0] is qc._data

def test_empty_list_twirling_gate_s1_24():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=[])
        args = mock_rs.call_args[0]
        assert args[1] is None
        assert args[2] is None

def test_list_of_std_gate_objects_s1_25():
    qc = _make_circuit()
    with patch.object(twirling, 'twirl_rs', side_effect=_fake_twirl_rs) as mock_rs, patch.object(QuantumCircuit, '_from_circuit_data', side_effect=_fake_from_circuit_data):
        pauli_twirl_2q_gates(qc, twirling_gate=[CXGate(), ECRGate(), CZGate(), iSwapGate()])
        args = mock_rs.call_args[0]
        assert args[1] == [CXGate._standard_gate, ECRGate._standard_gate, CZGate._standard_gate, iSwapGate._standard_gate]
        assert args[2] is None
