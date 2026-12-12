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

def test_qsc_r1_multiplier_default_result_qubits_s2_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=2)
    assert m.num_state_qubits == 2
    assert m.num_result_qubits == 4
    assert m.name == 'Multiplier'

def test_qsc_r1_multiplier_explicit_result_qubits_s2_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=3, num_result_qubits=5)
    assert m.num_state_qubits == 3
    assert m.num_result_qubits == 5

def test_qsc_r1_multiplier_boundary_result_qubits_s2_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m_min = Multiplier(num_state_qubits=2, num_result_qubits=2)
        m_max = Multiplier(num_state_qubits=2, num_result_qubits=4)
    assert m_min.num_result_qubits == 2
    assert m_max.num_result_qubits == 4

def test_qsc_r1_multiplier_invalid_state_qubits_s2_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=0)

def test_qsc_r1_multiplier_invalid_result_too_small_s2_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='smaller than'):
            Multiplier(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r1_multiplier_invalid_result_too_large_s2_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='larger than twice'):
            Multiplier(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r1_multiplier_custom_name_s2_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = Multiplier(num_state_qubits=1, name='MyMult')
    assert m.name == 'MyMult'

def test_qsc_r1_gate_default_result_qubits_s2_8():
    g = MultiplierGate(num_state_qubits=2)
    assert g.num_state_qubits == 2
    assert g.num_result_qubits == 4
    assert g.num_qubits == 2 * 2 + 4
    assert g.name == 'Multiplier'
    assert g.params == []

def test_qsc_r1_gate_explicit_result_qubits_s2_9():
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    assert g.num_state_qubits == 3
    assert g.num_result_qubits == 4
    assert g.num_qubits == 2 * 3 + 4

def test_qsc_r1_gate_boundary_result_qubits_s2_10():
    g_min = MultiplierGate(num_state_qubits=2, num_result_qubits=2)
    g_max = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    assert g_min.num_result_qubits == 2
    assert g_max.num_result_qubits == 4
    assert g_min.num_qubits == 2 * 2 + 2
    assert g_max.num_qubits == 2 * 2 + 4

def test_qsc_r1_gate_invalid_state_qubits_s2_11():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=0)

def test_qsc_r1_gate_invalid_result_too_small_s2_12():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r1_gate_invalid_result_too_large_s2_13():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r1_gate_label_s2_14():
    g = MultiplierGate(num_state_qubits=2, label='my_label')
    assert g.label == 'my_label'

def test_qsc_r1_gate_define_qubit_count_matches_s2_15():
    for n in (1, 2):
        g = MultiplierGate(num_state_qubits=n)
        g._define()
        assert g.definition.num_qubits == 2 * n + 2 * n

def test_qsc_r1_gate_define_explicit_result_qubits_s2_16():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g._define()
    assert g.definition.num_qubits == 2 * 2 + 3

def test_qsc_r1_gate_define_is_unitary_s2_17():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    mat = Operator(g.definition).data
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_multiplication_semantics_s2_18():
    """Verify the multiplier computes the product of the two input registers."""
    from qiskit.quantum_info import Operator
    n = 2
    g = MultiplierGate(num_state_qubits=n)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * n + 2 * n
    for a in range(2 ** n):
        for b in range(2 ** n):
            in_idx = a | b << n
            out_idx = a | b << n | a * b << 2 * n
            col = mat[:, in_idx]
            expected = np.zeros(2 ** total, dtype=complex)
            expected[out_idx] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_multiplication_semantics_truncated_s2_19():
    from qiskit.quantum_info import Operator
    n = 2
    num_res = 3
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=num_res)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * n + num_res
    for a in range(2 ** n):
        for b in range(2 ** n):
            in_idx = a | b << n
            prod = a * b % 2 ** num_res
            out_idx = a | b << n | prod << 2 * n
            col = mat[:, in_idx]
            expected = np.zeros(2 ** total, dtype=complex)
            expected[out_idx] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_single_qubit_s2_20():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=1)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * 1 + 2 * 1
    for a in (0, 1):
        for b in (0, 1):
            in_idx = a | b << 1
            out_idx = a | b << 1 | a * b << 2
            col = mat[:, in_idx]
            expected = np.zeros(2 ** total, dtype=complex)
            expected[out_idx] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_permutation_matrix_s2_21():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    mat = Operator(g.definition).data
    for j in range(mat.shape[1]):
        col = mat[:, j]
        assert np.count_nonzero(np.abs(col) > 1e-09) == 1
        assert np.isclose(np.abs(col).max(), 1.0, atol=1e-09)

def test_qsc_r1_gate_define_phase_free_s2_22():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    mat = Operator(g.definition).data
    np.testing.assert_allclose(mat.imag, np.zeros_like(mat), atol=1e-09)

def test_qsc_r1_gate_define_definition_has_no_measurements_s2_23():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert len(g.definition.cregs) == 0

def test_qsc_r1_gate_define_definition_qubit_count_consistency_s2_24():
    for n in (1, 2):
        for num_res in range(n, 2 * n + 1):
            g = MultiplierGate(num_state_qubits=n, num_result_qubits=num_res)
            g._define()
            assert g.definition.num_qubits == g.num_qubits

def test_qsc_r1_gate_define_operator_equivalence_across_calls_s2_25():
    from qiskit.quantum_info import Operator
    g1 = MultiplierGate(num_state_qubits=2)
    g1._define()
    g2 = MultiplierGate(num_state_qubits=2)
    g2._define()
    np.testing.assert_allclose(Operator(g1.definition).data, Operator(g2.definition).data, rtol=1e-09, atol=1e-09)

def test_qsc_r1_gate_define_identity_on_zero_inputs_s2_26():
    from qiskit.quantum_info import Operator
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * 2 + 2 * 2
    col = mat[:, 0]
    expected = np.zeros(2 ** total, dtype=complex)
    expected[0] = 1.0
    np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_identity_on_one_input_s2_27():
    from qiskit.quantum_info import Operator
    n = 2
    g = MultiplierGate(num_state_qubits=n)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * n + 2 * n
    for b in range(2 ** n):
        a = 1
        in_idx = a | b << n
        out_idx = a | b << n | a * b << 2 * n
        col = mat[:, in_idx]
        expected = np.zeros(2 ** total, dtype=complex)
        expected[out_idx] = 1.0
        np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_commutativity_s2_28():
    from qiskit.quantum_info import Operator
    n = 2
    g = MultiplierGate(num_state_qubits=n)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * n + 2 * n
    for a in range(2 ** n):
        for b in range(2 ** n):
            in_idx_ab = a | b << n
            in_idx_ba = b | a << n
            out_ab = a | b << n | a * b << 2 * n
            out_ba = b | a << n | b * a << 2 * n
            col_ab = mat[:, in_idx_ab]
            col_ba = mat[:, in_idx_ba]
            exp_ab = np.zeros(2 ** total, dtype=complex)
            exp_ab[out_ab] = 1.0
            exp_ba = np.zeros(2 ** total, dtype=complex)
            exp_ba[out_ba] = 1.0
            np.testing.assert_allclose(col_ab, exp_ab, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(col_ba, exp_ba, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_define_definition_gate_count_positive_s2_29():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert g.definition.size() > 0

def test_qsc_r1_gate_define_definition_depth_positive_s2_30():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert g.definition.depth() > 0

def test_qsc_r1_gate_define_definition_has_no_classical_bits_s2_31():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert g.definition.num_clbits == 0

def test_qsc_r1_gate_define_definition_is_quantum_circuit_s2_32():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert isinstance(g.definition, QuantumCircuit)

def test_qsc_r1_gate_define_definition_no_parameters_s2_33():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert len(g.definition.parameters) == 0

def test_qsc_r1_gate_define_definition_instruction_count_s2_34():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert len(g.definition.data) > 0

def test_qsc_r1_gate_define_definition_qubit_indices_valid_s2_35():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    for instruction in g.definition.data:
        for qubit in instruction.qubits:
            assert qubit in g.definition.qubits

def test_qsc_r1_gate_define_definition_no_duplicate_qubits_in_instruction_s2_36():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    for instruction in g.definition.data:
        qubit_indices = [g.definition.find_bit(q).index for q in instruction.qubits]
        assert len(qubit_indices) == len(set(qubit_indices))

def test_qsc_r1_gate_define_three_qubit_truncated_s2_37():
    from qiskit.quantum_info import Operator
    n = 3
    num_res = 4
    g = MultiplierGate(num_state_qubits=n, num_result_qubits=num_res)
    g._define()
    mat = Operator(g.definition).data
    total = 2 * n + num_res
    for a, b in [(3, 5), (7, 7), (6, 6)]:
        in_idx = a | b << n
        prod = a * b % 2 ** num_res
        out_idx = a | b << n | prod << 2 * n
        col = mat[:, in_idx]
        expected = np.zeros(2 ** total, dtype=complex)
        expected[out_idx] = 1.0
        np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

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
        Multiplier(num_state_qubits=1)
    assert any((issubclass(w.category, DeprecationWarning) for w in caught))

def test_qsc_r2_gate_defaults_and_properties_s3_10():
    g = MultiplierGate(num_state_qubits=3)
    assert g.num_state_qubits == 3
    assert g.num_result_qubits == 6
    assert g.name == 'Multiplier'
    assert g.num_qubits == 2 * 3 + 6
    assert g.params == []

def test_qsc_r2_gate_explicit_result_qubits_and_label_s3_11():
    g = MultiplierGate(num_state_qubits=2, num_result_qubits=3, label='my-label')
    assert g.num_state_qubits == 2
    assert g.num_result_qubits == 3
    assert g.num_qubits == 2 * 2 + 3
    assert g.label == 'my-label'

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
        MultiplierGate(num_state_qubits=-1)

def test_qsc_r2_gate_result_too_small_s3_16():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=2)

def test_qsc_r2_gate_result_too_large_s3_17():
    with pytest.raises(ValueError, match='must be in between'):
        MultiplierGate(num_state_qubits=2, num_result_qubits=5)

def test_qsc_r2_gate_definition_matches_synthesis_reference_s3_18():
    from qiskit.synthesis.arithmetic import multiplier_qft_r17
    for nsq, nrq in [(1, 1), (1, 2), (2, 2), (2, 3), (2, 4), (3, 3), (3, 5), (3, 6)]:
        g = MultiplierGate(num_state_qubits=nsq, num_result_qubits=nrq)
        g._define()
        ref = multiplier_qft_r17(nsq, nrq)
        assert g.definition.num_qubits == ref.num_qubits
        assert g.definition.num_clbits == ref.num_clbits
        assert g.definition.data == ref.data

def test_qsc_r2_gate_definition_qubit_count_consistency_s3_19():
    for nsq in [1, 2, 3]:
        g = MultiplierGate(num_state_qubits=nsq)
        g._define()
        assert g.definition.num_qubits == 2 * nsq + 2 * nsq

def test_qsc_r2_gate_definition_has_no_measurements_s3_20():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert g.definition.num_clbits == 0
    for instr in g.definition.data:
        assert instr.operation.name != 'measure'

def test_qsc_r2_gate_definition_operations_are_gates_s3_21():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    for instr in g.definition.data:
        assert isinstance(instr.operation, Gate)

def test_qsc_r2_gate_definition_qubit_indices_in_range_s3_22():
    g = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    g._define()
    n = g.num_qubits
    for instr in g.definition.data:
        for q in instr.qubits:
            idx = g.definition.find_bit(q).index
            assert 0 <= idx < n

def test_qsc_r2_gate_definition_deterministic_across_calls_s3_23():
    g1 = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g1._define()
    g2 = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    g2._define()
    assert g1.definition.data == g2.definition.data

def test_qsc_r2_gate_definition_instruction_count_positive_s3_24():
    g = MultiplierGate(num_state_qubits=2)
    g._define()
    assert len(g.definition.data) > 0

def test_qsc_r2_gate_definition_instruction_count_monotone_in_state_qubits_s3_25():
    counts = []
    for nsq in [1, 2, 3]:
        g = MultiplierGate(num_state_qubits=nsq)
        g._define()
        counts.append(len(g.definition.data))
    assert counts[0] <= counts[1] <= counts[2]

def test_qsc_r2_gate_definition_instruction_count_monotone_in_result_qubits_s3_26():
    counts = []
    for nrq in [2, 3, 4]:
        g = MultiplierGate(num_state_qubits=2, num_result_qubits=nrq)
        g._define()
        counts.append(len(g.definition.data))
    assert counts[0] <= counts[1] <= counts[2]

def test_qsc_r2_gate_definition_qubit_count_matches_formula_s3_27():
    for nsq in [1, 2, 3]:
        for nrq in range(nsq, 2 * nsq + 1):
            g = MultiplierGate(num_state_qubits=nsq, num_result_qubits=nrq)
            g._define()
            assert g.definition.num_qubits == 2 * nsq + nrq

def test_qsc_r2_gate_definition_qubit_count_matches_gate_num_qubits_s3_28():
    for nsq in [1, 2, 3]:
        for nrq in range(nsq, 2 * nsq + 1):
            g = MultiplierGate(num_state_qubits=nsq, num_result_qubits=nrq)
            g._define()
            assert g.definition.num_qubits == g.num_qubits
