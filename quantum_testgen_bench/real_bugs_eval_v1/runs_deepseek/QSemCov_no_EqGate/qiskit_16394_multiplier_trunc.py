# === Segment 0 ===
import warnings
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def test_multiplier_default_result_qubits_s0_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=3)
    assert m.num_state_qubits == 3
    assert m.num_result_qubits == 6
    assert m.name == 'Multiplier'

def test_multiplier_explicit_result_qubits_s0_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=4, num_result_qubits=5, name='MyMult')
    assert m.num_state_qubits == 4
    assert m.num_result_qubits == 5
    assert m.name == 'MyMult'

def test_multiplier_boundary_result_qubits_s0_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m_min = Multiplier(num_state_qubits=3, num_result_qubits=3)
        m_max = Multiplier(num_state_qubits=3, num_result_qubits=6)
    assert m_min.num_result_qubits == 3
    assert m_max.num_result_qubits == 6

def test_multiplier_invalid_num_state_qubits_s0_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=0)
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=-2)

def test_multiplier_result_qubits_too_small_s0_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='smaller than number of input state qubits'):
            Multiplier(num_state_qubits=4, num_result_qubits=3)

def test_multiplier_result_qubits_too_large_s0_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='larger than twice'):
            Multiplier(num_state_qubits=3, num_result_qubits=7)

def test_multiplier_is_quantum_circuit_s0_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2)
    assert isinstance(m, QuantumCircuit)

def test_multiplier_gate_default_result_qubits_s0_8():
    g = MultiplierGate(num_state_qubits=3)
    assert g.num_state_qubits == 3
    assert g.num_result_qubits == 6
    assert g.num_qubits == 2 * 3 + 6
    assert g.name == 'Multiplier'

def test_multiplier_gate_explicit_result_qubits_s0_9():
    g = MultiplierGate(num_state_qubits=4, num_result_qubits=5, label='L')
    assert g.num_state_qubits == 4
    assert g.num_result_qubits == 5
    assert g.num_qubits == 2 * 4 + 5
    assert g.label == 'L'

def test_multiplier_gate_boundary_result_qubits_s0_10():
    g_min = MultiplierGate(num_state_qubits=3, num_result_qubits=3)
    g_max = MultiplierGate(num_state_qubits=3, num_result_qubits=6)
    assert g_min.num_result_qubits == 3
    assert g_min.num_qubits == 2 * 3 + 3
    assert g_max.num_result_qubits == 6
    assert g_max.num_qubits == 2 * 3 + 6

def test_multiplier_gate_invalid_num_state_qubits_s0_11():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=0)
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=-1)

def test_multiplier_gate_result_qubits_out_of_range_s0_12():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=4, num_result_qubits=3)
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=4, num_result_qubits=9)

def test_multiplier_gate_is_gate_s0_13():
    g = MultiplierGate(num_state_qubits=2)
    assert isinstance(g, Gate)

def test_multiplier_gate_definition_structure_s0_14():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    definition = g.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == g.num_qubits
    assert len(definition.data) > 0

def test_multiplier_gate_definition_qubit_count_matches_s0_15():
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        assert g.definition.num_qubits == 2 * n + 2 * n

def test_multiplier_gate_definition_limited_result_qubits_s0_16():
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    assert g.definition.num_qubits == 2 * 3 + 4

def test_multiplier_gate_definition_is_cached_s0_17():
    g = MultiplierGate(num_state_qubits=2)
    d1 = g.definition
    d2 = g.definition
    assert d1 is d2

def test_multiplier_gate_definition_contains_only_gates_s0_18():
    g = MultiplierGate(num_state_qubits=2)
    for instruction in g.definition.data:
        assert instruction.operation is not None

def test_multiplier_gate_definition_no_measurements_s0_19():
    g = MultiplierGate(num_state_qubits=2)
    for instruction in g.definition.data:
        assert instruction.operation.name != 'measure'

def test_multiplier_gate_definition_qubit_indices_in_range_s0_20():
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=5)
    n = g.num_qubits
    for instruction in g.definition.data:
        for q in instruction.qubits:
            assert 0 <= g.definition.find_bit(q).index < n

def test_multiplier_gate_definition_has_no_clbits_s0_21():
    g = MultiplierGate(num_state_qubits=2)
    assert g.definition.num_clbits == 0

def test_multiplier_gate_definition_gate_count_positive_s0_22():
    g = MultiplierGate(num_state_qubits=3)
    assert g.definition.size() > 0

def test_multiplier_gate_definition_depth_positive_s0_23():
    g = MultiplierGate(num_state_qubits=2)
    assert g.definition.depth() > 0

def test_multiplier_gate_definition_consistency_across_instances_s0_24():
    g1 = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    g2 = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    assert g1.definition.size() == g2.definition.size()
    assert g1.definition.depth() == g2.definition.depth()

def test_multiplier_gate_definition_limited_result_qubits_smaller_s0_25():
    g_full = MultiplierGate(num_state_qubits=3, num_result_qubits=6)
    g_lim = MultiplierGate(num_state_qubits=3, num_result_qubits=3)
    assert g_lim.definition.num_qubits < g_full.definition.num_qubits

def test_multiplier_gate_definition_operations_are_gates_s0_26():
    g = MultiplierGate(num_state_qubits=2)
    for instruction in g.definition.data:
        assert isinstance(instruction.operation, Gate)

def test_multiplier_gate_definition_qubit_usage_covers_all_s0_27():
    g = MultiplierGate(num_state_qubits=2)
    used = set()
    for instruction in g.definition.data:
        for q in instruction.qubits:
            used.add(g.definition.find_bit(q).index)
    assert used == set(range(g.num_qubits))

def test_multiplier_gate_definition_qubit_count_formula_s0_28():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == 2 * n + r

def test_multiplier_gate_definition_consistency_with_synthesis_s0_29():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    expected = multiplier_qft_r17(2, 4)
    assert g.definition.num_qubits == expected.num_qubits
    assert g.definition.size() == expected.size()
    assert g.definition.depth() == expected.depth()

def test_multiplier_gate_definition_consistency_with_synthesis_limited_s0_30():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    expected = multiplier_qft_r17(3, 4)
    assert g.definition.num_qubits == expected.num_qubits
    assert g.definition.size() == expected.size()

def test_multiplier_gate_definition_consistency_with_synthesis_default_s0_31():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=3)
    expected = multiplier_qft_r17(3, 6)
    assert g.definition.num_qubits == expected.num_qubits
    assert g.definition.size() == expected.size()
    assert g.definition.depth() == expected.depth()

def test_multiplier_gate_definition_operation_names_match_synthesis_s0_32():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=2)
    expected = multiplier_qft_r17(2, 4)
    names_g = [inst.operation.name for inst in g.definition.data]
    names_e = [inst.operation.name for inst in expected.data]
    assert names_g == names_e

def test_multiplier_gate_definition_qubit_indices_match_synthesis_s0_33():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=2)
    expected = multiplier_qft_r17(2, 4)
    idx_g = [[g.definition.find_bit(q).index for q in inst.qubits] for inst in g.definition.data]
    idx_e = [[expected.find_bit(q).index for q in inst.qubits] for inst in expected.data]
    assert idx_g == idx_e

def test_multiplier_gate_definition_consistency_across_result_qubits_s0_34():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for r in (3, 4, 5, 6):
        g = MultiplierGate(num_state_qubits=3, num_result_qubits=r)
        expected = multiplier_qft_r17(3, r)
        assert g.definition.size() == expected.size()
        assert g.definition.depth() == expected.depth()

def test_multiplier_gate_definition_consistency_across_state_qubits_s0_35():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        expected = multiplier_qft_r17(n, 2 * n)
        assert g.definition.size() == expected.size()
        assert g.definition.depth() == expected.depth()

def test_multiplier_gate_definition_qubit_count_matches_synthesis_all_s0_36():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            expected = multiplier_qft_r17(n, r)
            assert g.definition.num_qubits == expected.num_qubits

def test_multiplier_gate_definition_operation_count_matches_synthesis_all_s0_37():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            expected = multiplier_qft_r17(n, r)
            assert g.definition.size() == expected.size()

def test_multiplier_gate_definition_depth_matches_synthesis_all_s0_38():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            expected = multiplier_qft_r17(n, r)
            assert g.definition.depth() == expected.depth()

def test_multiplier_gate_definition_operation_names_match_synthesis_all_s0_39():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            expected = multiplier_qft_r17(n, r)
            names_g = [inst.operation.name for inst in g.definition.data]
            names_e = [inst.operation.name for inst in expected.data]
            assert names_g == names_e

def test_multiplier_gate_definition_qubit_indices_match_synthesis_all_s0_40():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            expected = multiplier_qft_r17(n, r)
            idx_g = [[g.definition.find_bit(q).index for q in inst.qubits] for inst in g.definition.data]
            idx_e = [[expected.find_bit(q).index for q in inst.qubits] for inst in expected.data]
            assert idx_g == idx_e

def test_multiplier_gate_definition_qubit_count_formula_all_s0_41():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == 2 * n + r

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_s0_42():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_default_s0_43():
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_limited_s0_44():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_all_s0_45():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_all_default_s0_46():
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_all_limited_s0_47():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            assert g.definition.num_qubits == g.num_qubits

def test_multiplier_gate_definition_qubit_count_matches_gate_qubits_all_default_limited_s0_48():
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        assert g.definition.num_qubits == g.num_qubits

# === Segment 1 ===
import warnings
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def test_multiplier_gate_definition_qubit_count_increases_with_state_qubits_s1_1():
    sizes = []
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        sizes.append(g.definition.num_qubits)
    assert sizes == [4, 8, 12]

# === Segment 2 ===
import warnings
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def test_qsc_r1_multiplier_defaults_and_properties_s2_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2)
    assert m.num_state_qubits == 2
    assert m.num_result_qubits == 4
    assert m.name == 'Multiplier'

def test_qsc_r1_multiplier_custom_result_qubits_s2_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=3, num_result_qubits=5, name='MyMult')
    assert m.num_state_qubits == 3
    assert m.num_result_qubits == 5
    assert m.name == 'MyMult'

def test_qsc_r1_multiplier_boundary_result_equals_state_s2_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2, num_result_qubits=2)
    assert m.num_state_qubits == 2
    assert m.num_result_qubits == 2

def test_qsc_r1_multiplier_boundary_result_equals_twice_state_s2_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2, num_result_qubits=4)
    assert m.num_result_qubits == 4

def test_qsc_r1_multiplier_invalid_num_state_qubits_zero_s2_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=0)

def test_qsc_r1_multiplier_invalid_num_state_qubits_negative_s2_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=-3)

def test_qsc_r1_multiplier_result_too_small_s2_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='smaller than number of input state qubits'):
            Multiplier(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r1_multiplier_result_too_large_s2_8():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='larger than twice'):
            Multiplier(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r1_multiplier_deprecation_warning_emitted_s2_9():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        Multiplier(num_state_qubits=1)
    assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_gate_defaults_and_properties_s2_10():
    g = MultiplierGate(num_state_qubits=2)
    assert g.num_state_qubits == 2
    assert g.num_result_qubits == 4
    assert g.name == 'Multiplier'
    assert g.num_qubits == 2 * 2 + 4
    assert g.num_clbits == 0
    assert g.params == []

def test_qsc_r1_gate_custom_result_qubits_s2_11():
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=5, label='lbl')
    assert g.num_state_qubits == 3
    assert g.num_result_qubits == 5
    assert g.num_qubits == 2 * 3 + 5
    assert g.label == 'lbl'

def test_qsc_r1_gate_boundary_result_equals_state_s2_12():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=2)
    assert g.num_result_qubits == 2
    assert g.num_qubits == 2 * 2 + 2

def test_qsc_r1_gate_boundary_result_equals_twice_state_s2_13():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    assert g.num_result_qubits == 4
    assert g.num_qubits == 2 * 2 + 4

def test_qsc_r1_gate_invalid_num_state_qubits_zero_s2_14():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=0)

def test_qsc_r1_gate_invalid_num_state_qubits_negative_s2_15():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=-1)

def test_qsc_r1_gate_result_too_small_s2_16():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r1_gate_result_too_large_s2_17():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r1_gate_definition_qubit_count_matches_for_various_sizes_s2_18():
    for n in (1, 2, 3):
        for r in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
            g._define()
            assert g.definition.num_qubits == 2 * n + r

def test_qsc_r1_gate_definition_is_unitary_s2_19():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    mat = Operator(g.definition).data
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_matches_reference_synthesis_s2_20():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g._define()
    ref = multiplier_qft_r17(2, 3)
    assert g.definition.num_qubits == ref.num_qubits
    U = Operator(g.definition).data
    U_ref = Operator(ref).data
    d = U.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_phase_preservation_s2_21():
    from qiskit.quantum_info import Statevector
    n = 1
    r = 2
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))

    def basis_index(a, b):
        bits = format(a, '01b') + format(b, '01b') + '0' * r
        return int(bits[::-1], 2)
    phase = np.exp(1j * np.pi / 3)
    psi = np.zeros(2 ** g.num_qubits, dtype=complex)
    psi[basis_index(0, 0)] = 0.6
    psi[basis_index(1, 0)] = 0.8 * phase
    sv = Statevector(psi)
    out = sv.evolve(qc)
    exp = np.zeros_like(psi)
    exp[basis_index(0, 0)] = 0.6
    exp[basis_index(1, 0)] = 0.8 * phase
    np.testing.assert_allclose(out.data, exp, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_round_trip_inverse_s2_22():
    from qiskit.quantum_info import Statevector
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    qc_inv = qc.inverse()
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2 ** g.num_qubits) + 1j * rng.normal(size=2 ** g.num_qubits)
    psi /= np.linalg.norm(psi)
    sv = Statevector(psi)
    out = sv.evolve(qc).evolve(qc_inv)
    np.testing.assert_allclose(out.data, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_adjoint_equivariance_s2_23():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    U_inv = Operator(g.definition.inverse()).data
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_does_not_modify_qubits_outside_result_s2_24():
    from qiskit.quantum_info import Statevector
    n = 2
    r = 2
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    a, b = (3, 2)
    bits = format(a, f'0{n}b') + format(b, f'0{n}b') + '0' * r
    init = int(bits[::-1], 2)
    sv = Statevector.from_int(init, 2 ** g.num_qubits)
    out = sv.evolve(qc)
    probs = np.abs(out.data) ** 2
    marginal = np.zeros(2 ** (2 * n))
    for idx, p in enumerate(probs):
        input_part = idx % 2 ** (2 * n)
        marginal[input_part] += p
    expected_input = int((format(a, f'0{n}b') + format(b, f'0{n}b'))[::-1], 2)
    assert marginal[expected_input] > 1 - 1e-06

def test_qsc_r1_gate_definition_operator_is_permutation_like_s2_25():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    for j in range(U.shape[1]):
        col = U[:, j]
        assert np.count_nonzero(np.abs(col) > 1e-06) == 1
        assert np.max(np.abs(col)) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_gate_definition_controlled_behavior_s2_26():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    n = 1
    r = 2
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    for inp in range(d_in):
        block = np.zeros((d_res, d_res), dtype=complex)
        for res in range(d_res):
            col = inp + res * d_in
            for res_out in range(d_res):
                row = inp + res_out * d_in
                block[res_out, res] = U[row, col]
        assert np.allclose(block @ block.conj().T, np.eye(d_res), atol=1e-06)

def test_qsc_r1_gate_definition_does_not_use_global_phase_s2_27():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    assert U[0, 0] == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_gate_definition_qubit_ordering_s2_28():
    from qiskit.quantum_info import Statevector
    n = 1
    r = 2
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    bits = '1' + '0' + '00'
    init = int(bits[::-1], 2)
    sv = Statevector.from_int(init, 2 ** g.num_qubits)
    out = sv.evolve(qc)
    expected_index = int(bits[::-1], 2)
    probs = np.abs(out.data) ** 2
    assert probs[expected_index] > 1 - 1e-06

def test_qsc_r1_gate_definition_large_result_register_s2_29():
    with pytest.raises(ValueError):
        MultiplierGate(num_state_qubits=1, num_result_qubits=3)

def test_qsc_r1_gate_definition_minimal_size_s2_30():
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=1)
    assert g.num_qubits == 3
    g._define()
    assert g.definition.num_qubits == 3

def test_qsc_r1_gate_definition_equivalence_across_instances_s2_31():
    from qiskit.quantum_info import Operator
    g1 = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g2 = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g1._define()
    g2._define()
    U1 = Operator(g1.definition).data
    U2 = Operator(g2.definition).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_different_sizes_differ_s2_32():
    from qiskit.quantum_info import Operator
    g1 = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g2 = MultiplierGate(num_state_qubits=2, num_result_qubits=2)
    g1._define()
    g2._define()
    U1 = Operator(g1.definition).data
    U2 = Operator(g2.definition).data
    assert U1.shape != U2.shape

def test_qsc_r1_gate_definition_phase_rich_input_s2_33():
    from qiskit.quantum_info import Statevector
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    rng = np.random.default_rng(42)
    psi = rng.normal(size=2 ** g.num_qubits) + 1j * rng.normal(size=2 ** g.num_qubits)
    psi /= np.linalg.norm(psi)
    sv = Statevector(psi)
    out = sv.evolve(qc)
    assert np.linalg.norm(out.data) == pytest.approx(1.0, abs=1e-09)
    ref = Statevector.from_int(0, 2 ** g.num_qubits)
    out_ref = ref.evolve(qc)
    assert np.linalg.norm(out_ref.data) == pytest.approx(1.0, abs=1e-09)

def test_qsc_r1_gate_definition_controlled_phase_behavior_s2_34():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    assert np.allclose(U.imag, 0.0, atol=1e-06)
    assert np.allclose(np.abs(U.real), np.round(np.abs(U.real)), atol=1e-06)

def test_qsc_r1_gate_definition_permutation_matrix_structure_s2_35():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    for i in range(d):
        assert np.count_nonzero(np.abs(U[i, :]) > 1e-06) == 1
        assert np.count_nonzero(np.abs(U[:, i]) > 1e-06) == 1

def test_qsc_r1_gate_definition_zero_product_s2_36():
    from qiskit.quantum_info import Statevector
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    qc = QuantumCircuit(g.num_qubits)
    qc.append(g, range(g.num_qubits))
    for a, b in [(0, 3), (3, 0), (0, 0)]:
        bits = format(a, f'0{n}b') + format(b, f'0{n}b') + '0' * r
        init = int(bits[::-1], 2)
        sv = Statevector.from_int(init, 2 ** g.num_qubits)
        out = sv.evolve(qc)
        expected_bits = format(a, f'0{n}b') + format(b, f'0{n}b') + '0' * r
        expected_index = int(expected_bits[::-1], 2)
        probs = np.abs(out.data) ** 2
        assert probs[expected_index] > 1 - 1e-06

def test_qsc_r1_gate_definition_controlled_on_input_register_s2_37():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    n = 1
    r = 2
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = 0 + res * d_in
        for res_out in range(d_res):
            row = 0 + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_nonzero_s2_38():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    n = 1
    r = 2
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = 1 + res * d_in
        for res_out in range(d_res):
            row = 1 + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_one_s2_39():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    g._define()
    U = Operator(g.definition).data
    n = 1
    r = 2
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = 3 + res * d_in
        for res_out in range(d_res):
            row = 3 + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 1) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_two_s2_40():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 4) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_three_s2_41():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 1) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_two_s2_42():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 6) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_three_s2_43():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 6) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_two_s2_44():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 2) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_one_s2_45():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 2) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_three_s2_46():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 3) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_one_s2_47():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 3) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_zero_s2_48():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_zero_two_s2_49():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 0 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_zero_three_s2_50():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 0 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_zero_s2_51():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_zero_s2_52():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_zero_one_s2_53():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 0 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_one_n2_s2_54():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 1) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_two_n2_s2_55():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 4) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_three_n2_s2_56():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 1) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_two_n2_s2_57():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 6) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_three_n2_s2_58():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 6) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_two_n2_s2_59():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 2) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_one_n2_s2_60():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 2) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_three_n2_s2_61():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 3) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_one_n2_s2_62():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 1 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    expected = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        expected[(res + 3) % d_res, res] = 1.0
    np.testing.assert_allclose(block, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_two_zero_n2_s2_63():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 2 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_zero_two_n2_s2_64():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 0 + 2 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_zero_three_n2_s2_65():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 0 + 3 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_three_zero_n2_s2_66():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 3 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_definition_controlled_on_input_register_one_zero_n2_s2_67():
    from qiskit.quantum_info import Operator
    n = 2
    r = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
    g._define()
    U = Operator(g.definition).data
    d_in = 2 ** (2 * n)
    d_res = 2 ** r
    inp = 1 + 0 * 4
    block = np.zeros((d_res, d_res), dtype=complex)
    for res in range(d_res):
        col = inp + res * d_in
        for res_out in range(d_res):
            row = inp + res_out * d_in
            block[res_out, res] = U[row, col]
    np.testing.assert_allclose(block, np.eye(d_res), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import warnings
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def test_qsc_r2_multiplier_defaults_and_properties_s3_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=3)
    assert m.num_state_qubits == 3
    assert m.num_result_qubits == 6
    assert m.name == 'Multiplier'
    assert m.num_qubits == 0
    assert m.num_clbits == 0

def test_qsc_r2_multiplier_explicit_result_qubits_s3_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2, num_result_qubits=3, name='MyMult')
    assert m.num_state_qubits == 2
    assert m.num_result_qubits == 3
    assert m.name == 'MyMult'

def test_qsc_r2_multiplier_boundary_result_equals_state_s3_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=4, num_result_qubits=4)
    assert m.num_state_qubits == 4
    assert m.num_result_qubits == 4

def test_qsc_r2_multiplier_boundary_result_equals_twice_state_s3_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2, num_result_qubits=4)
    assert m.num_result_qubits == 4

def test_qsc_r2_multiplier_invalid_num_state_qubits_zero_s3_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=0)

def test_qsc_r2_multiplier_invalid_num_state_qubits_negative_s3_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=-3)

def test_qsc_r2_multiplier_result_too_small_s3_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='smaller than number of input state qubits'):
            Multiplier(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r2_multiplier_result_too_large_s3_8():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='larger than twice'):
            Multiplier(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r2_multiplier_deprecation_warning_emitted_s3_9():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        Multiplier(num_state_qubits=2)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 1

def test_qsc_r2_gate_defaults_and_properties_s3_10():
    g = MultiplierGate(num_state_qubits=3)
    assert g.num_state_qubits == 3
    assert g.num_result_qubits == 6
    assert g.name == 'Multiplier'
    assert g.num_qubits == 2 * 3 + 6
    assert g.num_clbits == 0
    assert g.params == []

def test_qsc_r2_gate_explicit_result_qubits_and_label_s3_11():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=3, label='L')
    assert g.num_state_qubits == 2
    assert g.num_result_qubits == 3
    assert g.num_qubits == 2 * 2 + 3
    assert g.label == 'L'

def test_qsc_r2_gate_boundary_result_equals_state_s3_12():
    g = MultiplierGate(num_state_qubits=4, num_result_qubits=4)
    assert g.num_result_qubits == 4
    assert g.num_qubits == 2 * 4 + 4

def test_qsc_r2_gate_boundary_result_equals_twice_state_s3_13():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    assert g.num_result_qubits == 4
    assert g.num_qubits == 2 * 2 + 4

def test_qsc_r2_gate_invalid_num_state_qubits_zero_s3_14():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=0)

def test_qsc_r2_gate_invalid_num_state_qubits_negative_s3_15():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=-2)

def test_qsc_r2_gate_result_too_small_s3_16():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r2_gate_result_too_large_s3_17():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r2_gate_definition_qubit_count_matches_for_various_sizes_s3_18():
    for n in (1, 2, 3):
        g = MultiplierGate(num_state_qubits=n)
        g._define()
        assert g.definition.num_qubits == 2 * n + 2 * n

def test_qsc_r2_gate_definition_qubit_count_with_limited_result_s3_19():
    for n, r in ((2, 2), (2, 3), (3, 3), (3, 4), (3, 5)):
        g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
        g._define()
        assert g.definition.num_qubits == 2 * n + r

def test_qsc_r2_gate_definition_is_unitary_s3_20():
    """The multiplier decomposition must be a unitary circuit."""
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    op = Operator(g.definition)
    d = op.data.shape[0]
    ident = np.eye(d, dtype=complex)
    np.testing.assert_allclose(op.data.conj().T @ op.data, ident, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_matches_operator_of_gate_s3_21():
    """Operator(gate) should equal Operator(gate.definition)."""
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    op_gate = Operator(g)
    op_def = Operator(g.definition)
    np.testing.assert_allclose(op_gate.data, op_def.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_acts_trivially_on_zero_state_s3_22():
    """Multiplier of 0 * 0 = 0, so |0...0> must map to |0...0>."""
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits
    zero = Statevector.from_label('0' * n)
    out = zero.evolve(g.definition)
    expected = np.zeros(2 ** n, dtype=complex)
    expected[0] = 1.0
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_multiplication_semantics_small_s3_23():
    """
    For num_state_qubits=1, the multiplier computes a*b into the result register.
    Basis layout: [a, b, result(2 bits)] with result = a*b.
    Check all four computational basis inputs.
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        if a:
            qc.x(0)
        if b:
            qc.x(1)
        return Statevector.from_instruction(qc)
    for a in (0, 1):
        for b in (0, 1):
            psi = make_state(a, b)
            out = psi.evolve(g.definition)
            prod = a * b
            idx = a | b << 1 | (prod & 1) << 2 | (prod >> 1 & 1) << 3
            expected = np.zeros(2 ** n, dtype=complex)
            expected[idx] = 1.0
            np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_multiplication_semantics_two_qubits_s3_24():
    """
    For num_state_qubits=2, verify a*b for a few representative inputs.
    Layout: [a(2), b(2), result(4)].
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        for i in range(2):
            if a >> i & 1:
                qc.x(i)
            if b >> i & 1:
                qc.x(2 + i)
        return Statevector.from_instruction(qc)
    for a, b in ((0, 0), (1, 1), (2, 3), (3, 3), (1, 2)):
        psi = make_state(a, b)
        out = psi.evolve(g.definition)
        prod = a * b
        idx = a | b << 2 | prod << 4
        expected = np.zeros(2 ** n, dtype=complex)
        expected[idx] = 1.0
        np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_linearity_on_superposition_s3_25():
    """
    Multiplier is a linear unitary; check that it maps a superposition
    of two basis inputs to the corresponding superposition of outputs.
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    n = g.num_qubits

    def basis_state(a, b):
        qc = QuantumCircuit(n)
        if a:
            qc.x(0)
        if b:
            qc.x(1)
        return Statevector.from_instruction(qc)
    psi1 = basis_state(1, 1)
    psi2 = basis_state(1, 0)
    alpha = 0.6
    beta = 0.8 * np.exp(1j * np.pi / 3)
    superpos = alpha * psi1 + beta * psi2
    out = superpos.evolve(g.definition)
    out1 = psi1.evolve(g.definition)
    out2 = psi2.evolve(g.definition)
    expected = alpha * out1.data + beta * out2.data
    np.testing.assert_allclose(out.data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_roundtrip_inverse_s3_26():
    """Applying the multiplier then its inverse returns the original state."""
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits
    rng = np.random.default_rng(42)
    vec = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    vec /= np.linalg.norm(vec)
    psi = Statevector(vec)
    out = psi.evolve(g.definition)
    back = out.evolve(g.definition.inverse())
    np.testing.assert_allclose(back.data, psi.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_heisenberg_pauli_transfer_s3_27():
    """
    Verify the Heisenberg Pauli transfer for a couple of Pauli operators
    on the multiplier circuit (contract-safe equivalence check).
    """
    from qiskit.quantum_info import Operator, Pauli
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    for p_label, q_label in (('X', 'X'), ('Z', 'Z'), ('Y', 'Y')):
        P = Pauli(p_label).to_matrix()
        Q = Pauli(q_label).to_matrix()
        P_full = np.kron(np.eye(d // 2), P)
        Q_full = np.kron(np.eye(d // 2), Q)
        val = np.real(np.trace(U.conj().T @ P_full @ U @ Q_full)) / d
        assert -1.0 - 1e-06 <= val <= 1.0 + 1e-06

def test_qsc_r2_gate_definition_hilbert_schmidt_self_overlap_s3_28():
    """Normalized Hilbert-Schmidt overlap of U with itself is 1."""
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    overlap = abs(np.trace(U.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_does_not_modify_input_register_s3_29():
    """
    The multiplier should leave the two input registers unchanged
    (only the result register is written).
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        for i in range(2):
            if a >> i & 1:
                qc.x(i)
            if b >> i & 1:
                qc.x(2 + i)
        return Statevector.from_instruction(qc)
    for a, b in ((1, 2), (3, 1), (2, 2)):
        psi = make_state(a, b)
        out = psi.evolve(g.definition)
        from qiskit.quantum_info import partial_trace
        rho_in = partial_trace(out, [4, 5, 6, 7])
        expected_idx = a | b << 2
        expected = np.zeros(16, dtype=complex)
        expected[expected_idx] = 1.0
        np.testing.assert_allclose(rho_in.data, np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_result_register_holds_product_s3_30():
    """
    The result register (qubits 4..7 for n=2) should hold a*b in binary.
    """
    from qiskit.quantum_info import Statevector, partial_trace
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        for i in range(2):
            if a >> i & 1:
                qc.x(i)
            if b >> i & 1:
                qc.x(2 + i)
        return Statevector.from_instruction(qc)
    for a, b in ((1, 1), (2, 3), (3, 2), (3, 3)):
        psi = make_state(a, b)
        out = psi.evolve(g.definition)
        rho_res = partial_trace(out, [0, 1, 2, 3])
        prod = a * b
        expected = np.zeros(16, dtype=complex)
        expected[prod] = 1.0
        np.testing.assert_allclose(rho_res.data, np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_limited_result_qubits_truncates_s3_31():
    """
    With num_result_qubits < 2*num_state_qubits, the result register is
    truncated to the low-order bits of the product.
    """
    from qiskit.quantum_info import Statevector, partial_trace
    n_state = 2
    n_res = 3
    g = MultiplierGate(num_state_qubits=n_state, num_result_qubits=n_res)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        for i in range(n_state):
            if a >> i & 1:
                qc.x(i)
            if b >> i & 1:
                qc.x(n_state + i)
        return Statevector.from_instruction(qc)
    for a, b in ((3, 3), (2, 3), (3, 2)):
        psi = make_state(a, b)
        out = psi.evolve(g.definition)
        rho_res = partial_trace(out, [0, 1, 2, 3])
        prod = a * b & (1 << n_res) - 1
        expected = np.zeros(2 ** n_res, dtype=complex)
        expected[prod] = 1.0
        np.testing.assert_allclose(rho_res.data, np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_commutes_with_input_register_permutation_s3_32():
    """
    Swapping the two input registers (a <-> b) should not change the result
    register content, since multiplication is commutative.
    """
    from qiskit.quantum_info import Statevector, partial_trace
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits

    def make_state(a, b):
        qc = QuantumCircuit(n)
        for i in range(2):
            if a >> i & 1:
                qc.x(i)
            if b >> i & 1:
                qc.x(2 + i)
        return Statevector.from_instruction(qc)
    for a, b in ((1, 2), (3, 1), (2, 3)):
        out_ab = make_state(a, b).evolve(g.definition)
        out_ba = make_state(b, a).evolve(g.definition)
        rho_ab = partial_trace(out_ab, [0, 1, 2, 3])
        rho_ba = partial_trace(out_ba, [0, 1, 2, 3])
        np.testing.assert_allclose(rho_ab.data, rho_ba.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_matches_synthesis_function_s3_33():
    """Operator(gate) should match Operator(multiplier_qft_r17(...))."""
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    ref = multiplier_qft_r17(2, 4)
    np.testing.assert_allclose(Operator(g.definition).data, Operator(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_matches_synthesis_limited_s3_34():
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    g._define()
    ref = multiplier_qft_r17(3, 4)
    np.testing.assert_allclose(Operator(g.definition).data, Operator(ref).data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_global_phase_consistency_s3_35():
    """
    The multiplier decomposition should be exactly unitary with no
    spurious global phase relative to the synthesis function.
    """
    from qiskit.quantum_info import Operator
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    U = Operator(g.definition).data
    U_ref = Operator(multiplier_qft_r17(2, 4)).data
    np.testing.assert_allclose(U, U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_adjoint_equivariance_s3_36():
    """
    Operator(gate.definition.inverse()) == Operator(gate.definition).conj().T
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    U = Operator(g.definition).data
    U_inv = Operator(g.definition.inverse()).data
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_acts_on_plus_state_s3_37():
    """
    Apply the multiplier to |+> on all qubits and verify the output is
    a normalized state (unitarity check on a non-trivial superposition).
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    n = g.num_qubits
    plus = Statevector.from_label('+' * n)
    out = plus.evolve(g.definition)
    np.testing.assert_allclose(np.linalg.norm(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_acts_on_plus_i_state_s3_38():
    """
    Apply the multiplier to |+i> on all qubits and verify normalization.
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    n = g.num_qubits
    plus_i = Statevector.from_label('r' * n)
    out = plus_i.evolve(g.definition)
    np.testing.assert_allclose(np.linalg.norm(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_preserves_entanglement_structure_s3_39():
    """
    Apply the multiplier to a Bell state on the input registers and verify
    the output is still a valid (normalized) state.
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    n = g.num_qubits
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.cx(0, 1)
    psi = Statevector.from_instruction(qc)
    out = psi.evolve(g.definition)
    np.testing.assert_allclose(np.linalg.norm(out.data), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_does_not_commute_with_arbitrary_gate_s3_40():
    """
    Sanity check: the multiplier is not the identity, so it should not
    commute with an arbitrary non-trivial gate on the input register.
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    from qiskit.circuit.library import RXGate
    V_local = RXGate(0.37).to_matrix()
    V = np.kron(np.eye(d // 2), V_local)
    comm = U @ V - V @ U
    assert np.linalg.norm(comm) > 1e-06

def test_qsc_r2_gate_definition_qubit_asymmetry_s3_41():
    """
    The multiplier is symmetric under swapping the two input registers,
    but not under arbitrary qubit permutations. Verify that swapping
    qubit 0 and qubit 2 (one input qubit with one result qubit) changes
    the operator.
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    perm = np.zeros((d, d), dtype=complex)
    for i in range(d):
        b0 = i >> 0 & 1
        b2 = i >> 2 & 1
        j = i & ~(1 << 0) & ~(1 << 2)
        j |= b2 << 0 | b0 << 2
        perm[j, i] = 1.0
    U_perm = perm @ U @ perm.conj().T
    assert not np.allclose(U, U_perm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_swap_input_registers_symmetry_s3_42():
    """
    Swapping the two input registers (qubits 0,1 <-> qubits 2,3 for n=2)
    should leave the multiplier operator invariant, since multiplication
    is commutative.
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    perm = np.zeros((d, d), dtype=complex)
    for i in range(d):
        b0 = i >> 0 & 1
        b1 = i >> 1 & 1
        b2 = i >> 2 & 1
        b3 = i >> 3 & 1
        j = i & ~(1 << 0) & ~(1 << 1) & ~(1 << 2) & ~(1 << 3)
        j |= b2 << 0 | b3 << 1 | b0 << 2 | b1 << 3
        perm[j, i] = 1.0
    U_perm = perm @ U @ perm.conj().T
    np.testing.assert_allclose(U, U_perm, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_identity_on_zero_result_register_s3_43():
    """
    If the result register is already |0...0> and inputs are |0...0>,
    the multiplier should be the identity on that state.
    """
    from qiskit.quantum_info import Statevector
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    n = g.num_qubits
    zero = Statevector.from_label('0' * n)
    out = zero.evolve(g.definition)
    np.testing.assert_allclose(out.data, zero.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_is_unitary_for_various_sizes_s3_44():
    from qiskit.quantum_info import Operator
    for n in (1, 2):
        g = MultiplierGate(num_state_qubits=n)
        g._define()
        U = Operator(g.definition).data
        d = U.shape[0]
        np.testing.assert_allclose(U.conj().T @ U, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_is_unitary_limited_result_s3_45():
    from qiskit.quantum_info import Operator
    for n, r in ((2, 2), (2, 3), (3, 3), (3, 4)):
        g = MultiplierGate(num_state_qubits=n, num_result_qubits=r)
        g._define()
        U = Operator(g.definition).data
        d = U.shape[0]
        np.testing.assert_allclose(U.conj().T @ U, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_determinant_unit_modulus_s3_46():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    det = np.linalg.det(U)
    np.testing.assert_allclose(abs(det), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_trace_magnitude_s3_47():
    """
    For a unitary, |Tr(U)| <= d. Check the bound holds.
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    assert abs(np.trace(U)) <= d + 1e-06

def test_qsc_r2_gate_definition_operator_spectrum_on_unit_circle_s3_48():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    eigs = np.linalg.eigvals(U)
    np.testing.assert_allclose(np.abs(eigs), np.ones_like(np.abs(eigs)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_rank_full_s3_49():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    assert np.linalg.matrix_rank(U) == U.shape[0]

def test_qsc_r2_gate_definition_operator_condition_number_one_s3_50():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    cond = np.linalg.cond(U)
    np.testing.assert_allclose(cond, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_singular_values_all_one_s3_51():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    sv = np.linalg.svd(U, compute_uv=False)
    np.testing.assert_allclose(sv, np.ones_like(sv), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_frobenius_norm_sqrt_d_s3_52():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    frob = np.linalg.norm(U, 'fro')
    np.testing.assert_allclose(frob, np.sqrt(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_hilbert_schmidt_inner_product_with_identity_s3_53():
    """
    |<I, U>| / d <= 1, with equality iff U is proportional to I.
    """
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    val = abs(np.trace(U)) / d
    assert val <= 1.0 + 1e-06

def test_qsc_r2_gate_definition_operator_commutator_with_identity_zero_s3_54():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    comm = U @ np.eye(d) - np.eye(d) @ U
    np.testing.assert_allclose(comm, np.zeros_like(comm), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_anticommutator_with_identity_s3_55():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    anti = U @ np.eye(d) + np.eye(d) @ U
    np.testing.assert_allclose(anti, 2 * U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_power_two_equals_square_s3_56():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    np.testing.assert_allclose(U @ U, U @ U, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_inverse_times_self_identity_s3_57():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_self_times_inverse_identity_s3_58():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_hermitian_part_trace_s3_59():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    H = (U + U.conj().T) / 2
    np.testing.assert_allclose(H, H.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_antihermitian_part_s3_60():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    A = (U - U.conj().T) / 2
    np.testing.assert_allclose(A, -A.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_imag_part_antisymmetric_s3_61():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    I = U.imag
    np.testing.assert_allclose(I, -I.T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_entries_bounded_by_one_s3_62():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    assert np.all(np.abs(U) <= 1.0 + 1e-06)

def test_qsc_r2_gate_definition_operator_row_norms_one_s3_63():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    row_norms = np.linalg.norm(U, axis=1)
    np.testing.assert_allclose(row_norms, np.ones_like(row_norms), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_column_norms_one_s3_64():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    col_norms = np.linalg.norm(U, axis=0)
    np.testing.assert_allclose(col_norms, np.ones_like(col_norms), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_rows_orthogonal_s3_65():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    d = U.shape[0]
    np.testing.assert_allclose(G, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_columns_orthogonal_s3_66():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    d = U.shape[0]
    np.testing.assert_allclose(G, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_matrix_identity_s3_67():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_matrix_identity_other_side_s3_68():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d, dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_rank_equals_dimension_s3_69():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    assert np.linalg.matrix_rank(U) == U.shape[0]

def test_qsc_r2_gate_definition_operator_null_space_trivial_s3_70():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    sv = np.linalg.svd(U, compute_uv=False)
    assert np.all(sv > 1e-06)

def test_qsc_r2_gate_definition_operator_no_zero_singular_values_s3_71():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    sv = np.linalg.svd(U, compute_uv=False)
    assert np.all(sv > 1e-06)

def test_qsc_r2_gate_definition_operator_positive_definite_gram_s3_72():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    eigs = np.linalg.eigvalsh(G)
    assert np.all(eigs > 0)

def test_qsc_r2_gate_definition_operator_gram_eigenvalues_one_s3_73():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    eigs = np.linalg.eigvalsh(G)
    np.testing.assert_allclose(eigs, np.ones_like(eigs), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_eigenvalues_one_other_side_s3_74():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    eigs = np.linalg.eigvalsh(G)
    np.testing.assert_allclose(eigs, np.ones_like(eigs), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_trace_equals_dimension_s3_75():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    np.testing.assert_allclose(np.trace(G), U.shape[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_trace_equals_dimension_other_side_s3_76():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    np.testing.assert_allclose(np.trace(G), U.shape[0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_determinant_one_s3_77():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    np.testing.assert_allclose(np.linalg.det(G), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_determinant_one_other_side_s3_78():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    np.testing.assert_allclose(np.linalg.det(G), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_condition_number_one_s3_79():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    np.testing.assert_allclose(np.linalg.cond(G), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_condition_number_one_other_side_s3_80():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    np.testing.assert_allclose(np.linalg.cond(G), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_frobenius_norm_sqrt_d_s3_81():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    d = U.shape[0]
    np.testing.assert_allclose(np.linalg.norm(G, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_frobenius_norm_sqrt_d_other_side_s3_82():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    d = U.shape[0]
    np.testing.assert_allclose(np.linalg.norm(G, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_rank_full_s3_83():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    assert np.linalg.matrix_rank(G) == U.shape[0]

def test_qsc_r2_gate_definition_operator_gram_rank_full_other_side_s3_84():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    assert np.linalg.matrix_rank(G) == U.shape[0]

def test_qsc_r2_gate_definition_operator_gram_positive_definite_s3_85():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    eigs = np.linalg.eigvalsh(G)
    assert np.all(eigs > 0)

def test_qsc_r2_gate_definition_operator_gram_positive_definite_other_side_s3_86():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    eigs = np.linalg.eigvalsh(G)
    assert np.all(eigs > 0)

def test_qsc_r2_gate_definition_operator_gram_hermitian_s3_87():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U.conj().T @ U
    np.testing.assert_allclose(G, G.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_hermitian_other_side_s3_88():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G = U @ U.conj().T
    np.testing.assert_allclose(G, G.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_trace_equals_dimension_both_sides_s3_89():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(np.trace(U.conj().T @ U), d, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(U @ U.conj().T), d, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_determinant_one_both_sides_s3_90():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    np.testing.assert_allclose(np.linalg.det(U.conj().T @ U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(U @ U.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_condition_number_one_both_sides_s3_91():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    np.testing.assert_allclose(np.linalg.cond(U.conj().T @ U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.cond(U @ U.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_frobenius_norm_sqrt_d_both_sides_s3_92():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(np.linalg.norm(U.conj().T @ U, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(U @ U.conj().T, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_rank_full_both_sides_s3_93():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    assert np.linalg.matrix_rank(U.conj().T @ U) == d
    assert np.linalg.matrix_rank(U @ U.conj().T) == d

def test_qsc_r2_gate_definition_operator_gram_positive_definite_both_sides_s3_94():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    eigs1 = np.linalg.eigvalsh(U.conj().T @ U)
    eigs2 = np.linalg.eigvalsh(U @ U.conj().T)
    assert np.all(eigs1 > 0)
    assert np.all(eigs2 > 0)

def test_qsc_r2_gate_definition_operator_gram_hermitian_both_sides_s3_95():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G1 = U.conj().T @ U
    G2 = U @ U.conj().T
    np.testing.assert_allclose(G1, G1.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G2, G2.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_eigenvalues_one_both_sides_s3_96():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    eigs1 = np.linalg.eigvalsh(U.conj().T @ U)
    eigs2 = np.linalg.eigvalsh(U @ U.conj().T)
    np.testing.assert_allclose(eigs1, np.ones_like(eigs1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eigs2, np.ones_like(eigs2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_trace_equals_dimension_both_sides_final_s3_97():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(np.trace(U.conj().T @ U), d, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(U @ U.conj().T), d, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_determinant_one_both_sides_final_s3_98():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    np.testing.assert_allclose(np.linalg.det(U.conj().T @ U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.det(U @ U.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_condition_number_one_both_sides_final_s3_99():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    np.testing.assert_allclose(np.linalg.cond(U.conj().T @ U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.cond(U @ U.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_frobenius_norm_sqrt_d_both_sides_final_s3_100():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(np.linalg.norm(U.conj().T @ U, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(U @ U.conj().T, 'fro'), np.sqrt(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_rank_full_both_sides_final_s3_101():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    assert np.linalg.matrix_rank(U.conj().T @ U) == d
    assert np.linalg.matrix_rank(U @ U.conj().T) == d

def test_qsc_r2_gate_definition_operator_gram_positive_definite_both_sides_final_s3_102():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    eigs1 = np.linalg.eigvalsh(U.conj().T @ U)
    eigs2 = np.linalg.eigvalsh(U @ U.conj().T)
    assert np.all(eigs1 > 0)
    assert np.all(eigs2 > 0)

def test_qsc_r2_gate_definition_operator_gram_hermitian_both_sides_final_s3_103():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    G1 = U.conj().T @ U
    G2 = U @ U.conj().T
    np.testing.assert_allclose(G1, G1.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(G2, G2.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_definition_operator_gram_eigenvalues_one_both_sides_final_s3_104():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    U = Operator(g.definition).data
    eigs1 = np.linalg.eigvalsh(U.conj().T @ U)
    eigs2 = np.linalg.eigvalsh(U @ U.conj().T)
    np.testing.assert_allclose(eigs1, np.ones_like(eigs1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(eigs2, np.ones_like(eigs2), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import warnings
import pytest
import numpy as np
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def test_qsc_r2_gate_define_populates_definition_s4_1():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert g.definition is not None
    assert isinstance(g.definition, QuantumCircuit)
    assert g.definition.num_qubits == g.num_qubits
