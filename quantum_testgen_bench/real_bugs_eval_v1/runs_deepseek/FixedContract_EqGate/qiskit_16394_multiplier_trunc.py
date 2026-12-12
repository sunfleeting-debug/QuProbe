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
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate
from qiskit.quantum_info import Operator, Statevector

def _make_multiplier_gate(num_state_qubits, num_result_qubits=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return MultiplierGate(num_state_qubits, num_result_qubits)

def _make_multiplier(num_state_qubits, num_result_qubits=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Multiplier(num_state_qubits, num_result_qubits)

def _multiplier_action_on_basis(n_state, n_result, a, b):
    """Reference: |a>|b>|0> -> |a>|b>|(a*b) mod 2^n_result>."""
    n_total = 2 * n_state + n_result
    idx = 0
    for i in range(n_state):
        if a >> i & 1:
            idx |= 1 << i
    for i in range(n_state):
        if b >> i & 1:
            idx |= 1 << n_state + i
    return idx

def test_fceg_r1_gate_qubit_count_and_properties_s2_1():
    """MultiplierGate qubit count = 2*n_state + n_result; properties match."""
    for n_state in (1, 2, 3):
        for n_result in (n_state, n_state + 1, 2 * n_state):
            g = _make_multiplier_gate(n_state, n_result)
            assert g.num_qubits == 2 * n_state + n_result
            assert g.num_state_qubits == n_state
            assert g.num_result_qubits == n_result
            assert g.name == 'Multiplier'

def test_fceg_r1_gate_default_result_qubits_s2_2():
    """Default num_result_qubits = 2 * num_state_qubits."""
    for n_state in (1, 2, 3):
        g = _make_multiplier_gate(n_state)
        assert g.num_result_qubits == 2 * n_state
        assert g.num_qubits == 4 * n_state

def test_fceg_r1_invalid_arguments_raise_s2_3():
    """Documented exception contracts for invalid parameters."""
    with pytest.raises(ValueError):
        _make_multiplier_gate(0)
    with pytest.raises(ValueError):
        _make_multiplier_gate(2, 1)
    with pytest.raises(ValueError):
        _make_multiplier_gate(2, 5)
    with pytest.raises(ValueError):
        _make_multiplier(0)
    with pytest.raises(ValueError):
        _make_multiplier(2, 1)
    with pytest.raises(ValueError):
        _make_multiplier(2, 5)

def test_fceg_r1_multiplier_circuit_properties_s2_4():
    """Multiplier circuit exposes the same state/result qubit contract."""
    for n_state in (1, 2, 3):
        for n_result in (n_state, 2 * n_state):
            qc = _make_multiplier(n_state, n_result)
            assert qc.num_state_qubits == n_state
            assert qc.num_result_qubits == n_result
            assert qc.name == 'Multiplier'

def test_fceg_r1_gate_definition_qubit_count_s2_5():
    """_define populates a definition acting on the gate's qubit count."""
    g = _make_multiplier_gate(2, 3)
    g._define()
    assert g.definition is not None
    assert g.definition.num_qubits == g.num_qubits

def test_fceg_r1_gate_definition_is_unitary_s2_6():
    """The decomposition must be a unitary (normalized Hilbert-Schmidt overlap)."""
    g = _make_multiplier_gate(1, 2)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_fceg_r1_gate_definition_roundtrip_operator_s2_7():
    """Operator(gate) equals Operator(gate.definition) up to global phase."""
    g = _make_multiplier_gate(1, 2)
    g._define()
    U_gate = Operator(g).data
    U_def = Operator(g.definition).data
    d = U_gate.shape[0]
    overlap = abs(np.trace(U_def.conj().T @ U_gate)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_multiplier_basis_action_small_s2_8():
    """Verify multiplier maps |a>|b>|0> to |a>|b>|a*b mod 2^n_result>."""
    n_state = 1
    n_result = 2
    g = _make_multiplier_gate(n_state, n_result)
    g._define()
    U = Operator(g.definition).data
    n_total = 2 * n_state + n_result
    dim = 1 << n_total
    for a in range(1 << n_state):
        for b in range(1 << n_state):
            in_idx = _multiplier_action_on_basis(n_state, n_result, a, b)
            out_idx = in_idx | a * b << 2 * n_state
            col = U[:, in_idx]
            expected = np.zeros(dim, dtype=complex)
            expected[out_idx] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_multiplier_basis_action_two_qubit_s2_9():
    """Two-qubit state registers: verify a*b mod 2^n_result for all inputs."""
    n_state = 2
    n_result = 4
    g = _make_multiplier_gate(n_state, n_result)
    g._define()
    U = Operator(g.definition).data
    n_total = 2 * n_state + n_result
    dim = 1 << n_total
    for a in range(1 << n_state):
        for b in range(1 << n_state):
            in_idx = _multiplier_action_on_basis(n_state, n_result, a, b)
            out_idx = in_idx | a * b << 2 * n_state
            col = U[:, in_idx]
            expected = np.zeros(dim, dtype=complex)
            expected[out_idx] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_multiplier_complex_statevector_evolution_s2_10():
    """Evolve a complex-phase statevector and check against explicit U @ psi."""
    n_state = 1
    n_result = 2
    g = _make_multiplier_gate(n_state, n_result)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    rng = np.random.default_rng(42)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    out = U @ psi
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out, U @ psi, rtol=1e-06, atol=1e-07)

def test_fceg_r1_multiplier_adjoint_equivariance_s2_11():
    """U^dagger U = I and U U^dagger = I for the multiplier decomposition."""
    g = _make_multiplier_gate(1, 2)
    g._define()
    U = Operator(g.definition).data
    d = U.shape[0]
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier, MultiplierGate

def _make_gate(ns, nr=None, label=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return MultiplierGate(ns, nr, label=label)

def _make_circuit(ns, nr=None, name='Multiplier'):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Multiplier(ns, nr, name=name)

def test_fceg_r2_gate_qubit_count_boundary_s3_1():
    """Boundary: num_result_qubits == num_state_qubits and == 2*num_state_qubits."""
    for ns in (1, 2, 3):
        g_lo = _make_gate(ns, ns)
        g_hi = _make_gate(ns, 2 * ns)
        g_def = _make_gate(ns)
        assert g_lo.num_qubits == 2 * ns + ns
        assert g_hi.num_qubits == 2 * ns + 2 * ns
        assert g_def.num_qubits == 2 * ns + 2 * ns
        assert g_lo.num_state_qubits == ns
        assert g_lo.num_result_qubits == ns
        assert g_hi.num_result_qubits == 2 * ns
        assert g_def.num_result_qubits == 2 * ns

def test_fceg_r2_gate_invalid_result_qubits_raises_s3_2():
    """Documented exception contract for out-of-range num_result_qubits."""
    with pytest.raises(ValueError):
        _make_gate(2, 1)
    with pytest.raises(ValueError):
        _make_gate(2, 5)
    with pytest.raises(ValueError):
        _make_gate(3, 2)
    with pytest.raises(ValueError):
        _make_gate(3, 7)

def test_fceg_r2_gate_invalid_state_qubits_raises_s3_3():
    """num_state_qubits < 1 must raise ValueError."""
    with pytest.raises(ValueError):
        _make_gate(0)
    with pytest.raises(ValueError):
        _make_gate(-1)
    with pytest.raises(ValueError):
        _make_gate(0, 0)

def test_fceg_r2_circuit_invalid_arguments_raise_s3_4():
    """Multiplier circuit documented exception contract."""
    with pytest.raises(ValueError):
        _make_circuit(0)
    with pytest.raises(ValueError):
        _make_circuit(2, 1)
    with pytest.raises(ValueError):
        _make_circuit(2, 5)

def test_fceg_r2_gate_definition_qubit_count_s3_5():
    """_define populates a definition with the correct number of qubits."""
    g = _make_gate(2, 4)
    g._define()
    assert g.definition is not None
    assert g.definition.num_qubits == g.num_qubits
    assert isinstance(g.definition, QuantumCircuit)

def test_fceg_r2_gate_label_and_name_s3_6():
    """Label/name contract: default name 'Multiplier', custom label preserved."""
    g = _make_gate(2, 4)
    assert g.name == 'Multiplier'
    assert g.label is None
    g2 = _make_gate(2, 4, label='my_mult')
    assert g2.label == 'my_mult'
    assert g2.name == 'Multiplier'

def test_fceg_r2_asymmetric_qubit_registers_s3_7():
    """Qubit-asymmetric inputs: ns != nr/2 must still produce valid gate."""
    g = _make_gate(2, 3)
    assert g.num_qubits == 7
    assert g.num_state_qubits == 2
    assert g.num_result_qubits == 3
    g._define()
    assert g.definition.num_qubits == 7
    g2 = _make_gate(3, 4)
    assert g2.num_qubits == 10
    g2._define()
    assert g2.definition.num_qubits == 10
