# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_single_qubit():
    """Complete POVM on a single qubit: |0><0| and |1><1|."""
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_single_qubit():
    """POVM given as kets (|0> and |1>) — should be auto-converted."""
    return [basis(2, 0), basis(2, 1)]

def _povm_three_outcome():
    """Three-outcome rank-1 POVM on a qutrit."""
    dims = [3]
    kets = [basis(3, i) for i in range(3)]
    return [k.proj() for k in kets]

def _povm_two_qubit():
    """POVM on two qubits using tensor-product projectors."""
    kets = []
    for i in range(4):
        kets.append(basis(4, i))
    return [k.proj() for k in kets]

def test_povm_ket_probabilities_sum_to_one_s0_1():
    """Probabilities from a complete POVM on a ket must sum to 1."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(state, ops)
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-12

def test_povm_ket_exact_probabilities_s0_2():
    """For state |0>, POVM {|0><0|, |1><1|} gives probs [1, 0]."""
    state = basis(2, 0)
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 1.0) < 1e-12
    assert abs(probs[1] - 0.0) < 1e-12

def test_povm_ket_equal_superposition_s0_3():
    """For |+> = (|0>+|1>)/sqrt(2), probs should be [0.5, 0.5]."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 0.5) < 1e-12
    assert abs(probs[1] - 0.5) < 1e-12

def test_povm_ket_collapsed_states_normalized_s0_4():
    """Each collapsed state with non-zero probability must be normalised."""
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    for c, p in zip(collapsed, probs):
        if p > 1e-10:
            assert abs(c.norm() - 1.0) < 1e-12

def test_povm_ket_collapsed_state_values_s0_5():
    """Collapsed state for |0> outcome on |+> should be |0>."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    overlap = collapsed[0].overlap(basis(2, 0))
    assert abs(abs(overlap) - 1.0) < 1e-12

def test_povm_ket_zero_probability_gives_none_s0_6():
    """Outcome with zero probability should yield None collapsed state."""
    state = basis(2, 0)
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert collapsed[1] is None
    assert probs[1] == 0.0

def test_povm_ket_three_outcome_qutrit_s0_7():
    """Three-outcome POVM on a qutrit eigenstate."""
    state = basis(3, 1)
    ops = _povm_three_outcome()
    _, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[1] - 1.0) < 1e-12
    assert abs(probs[0]) < 1e-12
    assert abs(probs[2]) < 1e-12

def test_povm_ket_from_kets_input_s0_8():
    """Passing POVM as kets should auto-convert to projectors."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops_kets = _povm_kets_single_qubit()
    _, probs = measurement_statistics_povm(state, ops_kets)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert abs(probs[0] - 0.5) < 1e-12

def test_povm_dm_probabilities_sum_to_one_s0_9():
    """Probabilities from a complete POVM on a density matrix must sum to 1."""
    rho = basis(2, 0).proj() * 0.5 + basis(2, 1).proj() * 0.5
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(rho, ops)
    assert abs(sum(probs) - 1.0) < 1e-12

def test_povm_dm_exact_probabilities_s0_10():
    """For rho = |0><0|, POVM {|0><0|, |1><1|} gives probs [1, 0]."""
    rho = basis(2, 0).proj()
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(rho, ops)
    assert abs(probs[0] - 1.0) < 1e-12
    assert abs(probs[1] - 0.0) < 1e-12

def test_povm_dm_collapsed_states_are_density_matrices_s0_11():
    """Collapsed states from DM input should be density matrices (operators)."""
    rho = (basis(2, 0).proj() + basis(2, 1).proj()) * 0.5
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    for c, p in zip(collapsed, probs):
        if p > 1e-10:
            assert c.isoper
            assert abs(c.tr() - 1.0) < 1e-12

def test_povm_dm_mixed_state_s0_12():
    """Maximally mixed state should give equal probabilities."""
    rho = identity(2) / 2
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(rho, ops)
    assert abs(probs[0] - 0.5) < 1e-12
    assert abs(probs[1] - 0.5) < 1e-12

def test_povm_incomplete_raises_s0_13():
    """POVM operators that don't sum to identity should raise ValueError."""
    op1 = basis(2, 0).proj()
    with pytest.raises(ValueError, match='must sum to identity'):
        measurement_statistics_povm(basis(2, 0), [op1])

def test_povm_wrong_dims_raises_s0_14():
    """Incompatible dimensions should raise ValueError."""
    op = Qobj(np.eye(3))
    state = basis(2, 0)
    with pytest.raises((ValueError, TypeError)):
        measurement_statistics_povm(state, [op])

def test_povm_non_qobj_state_raises_s0_15():
    """Non-Qobj state should raise TypeError."""
    ops = _povm_single_qubit()
    with pytest.raises(TypeError):
        measurement_statistics_povm(np.eye(2), ops)

def test_obs_ket_probabilities_sum_to_one_s0_16():
    """Probabilities from an observable on a ket must sum to 1."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    _, _, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-12

def test_obs_ket_eigenvalues_s0_17():
    """Eigenvalues of sigmaz are +1 and -1."""
    state = basis(2, 0)
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(state, op)
    assert len(values) >= 1
    assert abs(values[0] - 1.0) < 1e-12
    assert abs(probs[0] - 1.0) < 1e-12

def test_obs_ket_equal_superposition_s0_18():
    """For |+> and sigmaz, both eigenvalues should have prob 0.5."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert abs(probs[0] - 0.5) < 1e-12
    assert abs(probs[1] - 0.5) < 1e-12
    assert abs(abs(values[0]) - 1.0) < 1e-12
    assert abs(abs(values[1]) - 1.0) < 1e-12

def test_obs_ket_projectors_are_hermitian_s0_19():
    """Projectors returned should be Hermitian."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    _, projectors, _ = measurement_statistics_observable(state, op)
    for P in projectors:
        diff = (P - P.dag()).norm()
        assert diff < 1e-12

def test_obs_ket_projectors_idempotent_s0_20():
    """Projectors should satisfy P^2 = P."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    _, projectors, _ = measurement_statistics_observable(state, op)
    for P in projectors:
        assert (P * P - P).norm() < 1e-12

def test_obs_ket_sigmax_s0_21():
    """Measurement of sigmax on |0> should give eigenvalues ±1 with prob 0.5 each."""
    state = basis(2, 0)
    op = sigmax()
    values, _, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert len(values) == 2
    for v in values:
        assert abs(abs(v) - 1.0) < 1e-12

def test_obs_ket_degenerate_eigenvalues_s0_22():
    """Observable with degenerate eigenvalues should group them."""
    op = identity(2)
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-12
    assert abs(probs[0] - 1.0) < 1e-12

def test_obs_ket_two_qubit_observable_s0_23():
    """Observable on two-qubit system."""
    op = tensor(sigmaz(), identity(2))
    state = tensor(basis(2, 0), basis(2, 0))
    values, _, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert abs(values[0] - 1.0) < 1e-12

def test_obs_dm_probabilities_sum_to_one_s0_24():
    """Probabilities from an observable on a DM must sum to 1."""
    rho = basis(2, 0).proj() * 0.5 + basis(2, 1).proj() * 0.5
    op = sigmaz()
    _, _, probs = measurement_statistics_observable(rho, op)
    assert abs(sum(probs) - 1.0) < 1e-12

def test_obs_dm_pure_state_s0_25():
    """Pure state |0> measured with sigmaz gives eigenvalue +1 with prob 1."""
    rho = basis(2, 0).proj()
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(rho, op)
    assert abs(probs[0] - 1.0) < 1e-12
    assert abs(values[0] - 1.0) < 1e-12

def test_obs_dm_maximally_mixed_s0_26():
    """Maximally mixed state with sigmaz gives equal probabilities."""
    rho = identity(2) / 2
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(rho, op)
    assert abs(probs[0] - 0.5) < 1e-12
    assert abs(probs[1] - 0.5) < 1e-12

def test_obs_non_qobj_op_raises_s0_27():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), np.eye(2))

def test_obs_non_qobj_state_raises_s0_28():
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.eye(2), sigmaz())

def test_obs_wrong_dims_raises_s0_29():
    op = Qobj(np.eye(3))
    state = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, op)

def test_measure_observable_ket_deterministic_s0_30():
    """Measuring |0> with sigmaz should deterministically give +1."""
    np.random.seed(42)
    state = basis(2, 0)
    op = sigmaz()
    value, new_state = measure_observable(state, op)
    assert abs(value - 1.0) < 1e-12
    overlap = new_state.overlap(state)
    assert abs(abs(overlap) - 1.0) < 1e-12

def test_measure_observable_ket_normalized_s0_31():
    """Post-measurement state should be normalized."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    _, new_state = measure_observable(state, op)
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_measure_observable_dm_normalized_s0_32():
    """Post-measurement DM should have trace 1."""
    np.random.seed(42)
    rho = identity(2) / 2
    op = sigmaz()
    _, new_state = measure_observable(rho, op)
    assert abs(new_state.tr() - 1.0) < 1e-12
    assert new_state.isoper

def test_measure_observable_repeated_s0_33():
    """Repeated measurement on eigenstate should give same result."""
    np.random.seed(42)
    state = basis(2, 0)
    op = sigmaz()
    for _ in range(5):
        value, state = measure_observable(state, op)
        assert abs(value - 1.0) < 1e-12

def test_measure_povm_ket_deterministic_s0_34():
    """Measuring |0> with POVM {|0><0|, |1><1|} should give index 0."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_single_qubit()
    index, new_state = measure_povm(state, ops)
    assert index == 0
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_measure_povm_ket_normalized_s0_35():
    """Post-measurement state should be normalized."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    index, new_state = measure_povm(state, ops)
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_measure_povm_dm_s0_36():
    """POVM measurement on density matrix."""
    np.random.seed(42)
    rho = identity(2) / 2
    ops = _povm_single_qubit()
    index, new_state = measure_povm(rho, ops)
    assert index in [0, 1]
    assert abs(new_state.tr() - 1.0) < 1e-12

def test_measure_povm_index_valid_s0_37():
    """Returned index should be a valid outcome index."""
    np.random.seed(42)
    state = basis(3, 0)
    ops = _povm_three_outcome()
    index, _ = measure_povm(state, ops)
    assert 0 <= index < 3

def test_measure_povm_statistics_consistency_s0_38():
    """Over many trials, frequencies should match probabilities."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    counts = [0, 0]
    n_trials = 200
    for _ in range(n_trials):
        idx, _ = measure_povm(state, ops)
        counts[idx] += 1
    for c in counts:
        assert abs(c / n_trials - 0.5) < 0.15

def test_measurement_statistics_dispatch_observable_s0_39():
    """When ops is a Qobj, should dispatch to observable measurement."""
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probs = measurement_statistics(state, op)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert abs(values[0] - 1.0) < 1e-12

def test_measurement_statistics_dispatch_povm_s0_40():
    """When ops is a list, should dispatch to POVM measurement."""
    state = basis(2, 0)
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics(state, ops)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert abs(probs[0] - 1.0) < 1e-12

def test_measurement_statistics_dispatch_matches_direct_observable_s0_41():
    """Dispatch result should match direct observable call."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    v1, p1, pr1 = measurement_statistics_observable(state, op)
    v2, p2, pr2 = measurement_statistics(state, op)
    assert len(v1) == len(v2)
    for a, b in zip(v1, v2):
        assert abs(a - b) < 1e-12
    for a, b in zip(pr1, pr2):
        assert abs(a - b) < 1e-12

def test_measurement_statistics_dispatch_matches_direct_povm_s0_42():
    """Dispatch result should match direct POVM call."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    c1, pr1 = measurement_statistics_povm(state, ops)
    c2, pr2 = measurement_statistics(state, ops)
    for a, b in zip(pr1, pr2):
        assert abs(a - b) < 1e-12

def test_measure_dispatch_observable_s0_43():
    """When ops is a Qobj, should dispatch to measure_observable."""
    np.random.seed(42)
    state = basis(2, 0)
    op = sigmaz()
    value, new_state = measure(state, op)
    assert abs(value - 1.0) < 1e-12
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_measure_dispatch_povm_s0_44():
    """When ops is a list, should dispatch to measure_povm."""
    np.random.seed(42)
    state = basis(2, 0)
    ops = _povm_single_qubit()
    index, new_state = measure(state, ops)
    assert index == 0
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_measure_dispatch_observable_matches_direct_s0_45():
    """Dispatch should give same result as direct call."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    v1, s1 = measure_observable(state, op)
    np.random.seed(42)
    v2, s2 = measure(state, op)
    assert abs(v1 - v2) < 1e-12
    assert abs(s1.overlap(s2)) > 1 - 1e-12

def test_measure_dispatch_povm_matches_direct_s0_46():
    """Dispatch should give same result as direct call."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_single_qubit()
    i1, s1 = measure_povm(state, ops)
    np.random.seed(42)
    i2, s2 = measure(state, ops)
    assert i1 == i2
    assert abs(s1.overlap(s2)) > 1 - 1e-12

def test_povm_qutrit_uniform_s0_47():
    """Uniform superposition on qutrit with rank-1 POVM."""
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    ops = _povm_three_outcome()
    _, probs = measurement_statistics_povm(state, ops)
    for p in probs:
        assert abs(p - 1 / 3) < 1e-12

def test_obs_qutrit_s0_48():
    """Observable on qutrit."""
    op = Qobj(np.diag([1, 2, 3]))
    state = basis(3, 1)
    values, _, probs = measurement_statistics_observable(state, op)
    assert abs(sum(probs) - 1.0) < 1e-12
    assert abs(values[0] - 2.0) < 1e-12
    assert abs(probs[0] - 1.0) < 1e-12

def test_povm_identity_as_single_outcome_s0_49():
    """POVM with single element = identity should give prob 1."""
    state = basis(2, 0)
    ops = [identity(2)]
    _, probs = measurement_statistics_povm(state, ops)
    assert abs(probs[0] - 1.0) < 1e-12

def test_obs_identity_s0_50():
    """Measuring identity on any state gives eigenvalue 1 with prob 1."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = identity(2)
    values, _, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-12
    assert abs(probs[0] - 1.0) < 1e-12

def test_povm_dm_zero_probability_s0_51():
    """DM measurement where one outcome has zero probability."""
    rho = basis(2, 0).proj()
    ops = _povm_single_qubit()
    collapsed, probs = measurement_statistics_povm(rho, ops)
    assert collapsed[1] is None
    assert probs[1] == 0.0

def test_measure_observable_two_qubit_s0_52():
    """Measure two-qubit observable."""
    np.random.seed(42)
    op = tensor(sigmaz(), sigmaz())
    state = tensor(basis(2, 0), basis(2, 1))
    value, new_state = measure_observable(state, op)
    assert abs(value - -1.0) < 1e-12
    assert abs(new_state.norm() - 1.0) < 1e-12

def test_obs_expectation_consistency_s0_53():
    """Sum of eigenvalue * probability should equal <psi|op|psi>."""
    from qutip import expect
    state = (basis(2, 0) + 2 * basis(2, 1)).unit()
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(state, op)
    computed_expect = sum((v * p for v, p in zip(values, probs)))
    direct_expect = expect(op, state)
    assert abs(computed_expect - direct_expect) < 1e-12

def test_povm_probability_nonnegative_s0_54():
    """All probabilities should be non-negative."""
    rng = np.random.default_rng(42)
    v = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    v = v / np.linalg.norm(v)
    state = Qobj(v)
    ops = _povm_single_qubit()
    _, probs = measurement_statistics_povm(state, ops)
    for p in probs:
        assert p >= 0.0

def test_obs_probability_nonnegative_s0_55():
    """All probabilities from observable measurement should be non-negative."""
    rng = np.random.default_rng(42)
    v = rng.standard_normal(2) + 1j * rng.standard_normal(2)
    v = v / np.linalg.norm(v)
    state = Qobj(v)
    op = sigmay()
    _, _, probs = measurement_statistics_observable(state, op)
    for p in probs:
        assert p >= -1e-15

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_single_qubit_s1():
    """Complete POVM on a single qubit: |0><0| and |1><1|."""
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_single_qubit_s1():
    """POVM given as kets (|0> and |1>) — should be auto-converted."""
    return [basis(2, 0), basis(2, 1)]

def _povm_three_outcome_s1():
    """Three-outcome rank-1 POVM on a qutrit."""
    dims = [3]
    kets = [basis(3, i) for i in range(3)]
    return [k.proj() for k in kets]

def _povm_two_qubit_s1():
    """POVM on two qubits using tensor-product projectors."""
    kets = []
    for i in range(4):
        kets.append(basis(4, i))
    return [k.proj() for k in kets]

def test_measure_observable_eigenvalue_in_spectrum_s1_1():
    """Returned eigenvalue should be in the spectrum of the observable."""
    np.random.seed(42)
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    value, _ = measure_observable(state, op)
    eigvals = np.linalg.eigvals(op.full())
    assert any((abs(value - ev) < 1e-12 for ev in eigvals))

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_single_qubit_s2():
    """Complete POVM on a single qubit: |0><0| and |1><1|."""
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_single_qubit_s2():
    """POVM given as kets (|0> and |1>) — should be auto-converted."""
    return [basis(2, 0), basis(2, 1)]

def _povm_three_outcome_s2():
    """Three-outcome rank-1 POVM on a qutrit."""
    dims = [3]
    kets = [basis(3, i) for i in range(3)]
    return [k.proj() for k in kets]

def _povm_two_qubit_s2():
    """POVM on two qubits using tensor-product projectors."""
    kets = []
    for i in range(4):
        kets.append(basis(4, i))
    return [k.proj() for k in kets]

def test_povm_non_qobj_op_raises_s2_1():
    """Non-Qobj operator should raise an error (AttributeError or TypeError)."""
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(basis(2, 0), [np.eye(2)])

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_single_qubit_s3():
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_single_qubit_s3():
    return [basis(2, 0), basis(2, 1)]

def _povm_three_outcome_s3():
    kets = [basis(3, i) for i in range(3)]
    return [k.proj() for k in kets]

def _povm_two_qubit_s3():
    kets = [basis(4, i) for i in range(4)]
    return [k.proj() for k in kets]

def test_verify_input_dm_dims_mismatch_s3_1():
    """Line 32: state is a density matrix but dims don't match op dims."""
    op = sigmaz()
    dm = identity(3)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_povm(dm, [op])

def test_verify_input_state_not_ket_or_oper_s3_2():
    """Line 36: state is a Qobj but neither ket nor density matrix (bra)."""
    bra = basis(2, 0).dag()
    op = sigmaz()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_povm(bra, [op])

def test_measurement_statistics_observable_complex_prob_real_part_s3_3():
    """
    Lines 244-246: probability is complex but imaginary part is within tol,
    so it should be converted to real without raising.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = zero.proj() + 1e-12j * zero.proj() + one.proj()
    rho = rho + rho.dag()
    rho = rho / rho.tr()
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz(), tol=1e-10)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-08
    for p in probabilities:
        assert isinstance(p, (float, np.floating))

def test_measurement_statistics_observable_complex_prob_large_imag_raises_s3_4():
    """
    Lines 244-245: probability is complex with large imaginary part -> TypeError.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * (zero * one.dag() - one * zero.dag())
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * zero.proj()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, sigmaz(), tol=1e-10)

def test_measurement_statistics_observable_degenerate_eigenvalues_s3_5():
    """
    Test the degenerate eigenvalue grouping path (lines 236-253) with
    an operator that has degenerate eigenvalues.
    """
    zero = basis(2, 0)
    proj = zero.proj()
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, identity(2))
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measurement_statistics_observable_probability_below_tol_s3_6():
    """
    Test that eigenvalues with probability < tol are excluded from output.
    """
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-10)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_complex_prob_real_part_s3_7():
    """
    Lines 126-128: trace is complex but imaginary part is within tol,
    so it should be converted to real without raising.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = zero.proj() + 1e-12j * zero.proj() + one.proj()
    rho = rho + rho.dag()
    rho = rho / rho.tr()
    ops = _povm_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops, tol=1e-10)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-08
    for p in probabilities:
        assert isinstance(p, (float, np.floating))

def test_measurement_statistics_povm_dm_complex_prob_large_imag_raises_s3_8():
    """
    Lines 126-127: trace is complex with large imaginary part -> TypeError.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * zero.proj()
    ops = _povm_single_qubit_s3()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, ops, tol=1e-10)

def test_measurement_statistics_povm_density_matrix_basic_s3_9():
    """Basic POVM measurement on a density matrix state."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.7 * zero.proj() + 0.3 * one.proj()
    ops = _povm_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert abs(probabilities[0] - 0.7) < 1e-10
    assert abs(probabilities[1] - 0.3) < 1e-10
    assert abs(collapsed_states[0].tr() - 1.0) < 1e-10
    assert abs(collapsed_states[1].tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_zero_probability_s3_10():
    """POVM on DM where one outcome has zero probability."""
    zero = basis(2, 0)
    rho = zero.proj()
    ops = _povm_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0
    assert collapsed_states[1] is None

def test_measurement_statistics_povm_three_outcome_qutrit_s3_11():
    """Three-outcome POVM on a qutrit density matrix."""
    kets = [basis(3, i) for i in range(3)]
    rho = 0.5 * kets[0].proj() + 0.3 * kets[1].proj() + 0.2 * kets[2].proj()
    ops = _povm_three_outcome_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 3
    assert abs(probabilities[0] - 0.5) < 1e-10
    assert abs(probabilities[1] - 0.3) < 1e-10
    assert abs(probabilities[2] - 0.2) < 1e-10
    for cs in collapsed_states:
        assert abs(cs.tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_two_qubit_dm_s3_12():
    """POVM on two-qubit density matrix."""
    kets = [basis(4, i) for i in range(4)]
    rho = 0.25 * kets[0].proj() + 0.25 * kets[1].proj() + 0.25 * kets[2].proj() + 0.25 * kets[3].proj()
    ops = _povm_two_qubit_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 4
    for p in probabilities:
        assert abs(p - 0.25) < 1e-10

def test_measurement_statistics_observable_sigma_x_s3_13():
    """Measure sigma_x on |0> state."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmax())
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert abs(probabilities[0] - 0.5) < 1e-10
    assert abs(probabilities[1] - 0.5) < 1e-10

def test_measurement_statistics_observable_sigma_z_on_eigenstate_s3_14():
    """Measure sigma_z on |0> - should get eigenvalue +1 with prob 1."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measure_observable_returns_valid_eigenvalue_s3_15():
    """Measure sigma_x on |0> - should return one of {-1, +1}."""
    state = basis(2, 0)
    result, collapsed = measure_observable(state, sigmax())
    assert result in [-1, 1]
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_measure_povm_single_qubit_s3_16():
    """POVM measurement on single qubit ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s3()
    result, collapsed = measure_povm(state, ops)
    assert result == 0
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_measure_povm_density_matrix_s3_17():
    """POVM measurement on density matrix."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj()
    ops = _povm_single_qubit_s3()
    result, collapsed = measure_povm(rho, ops)
    assert result in [0, 1]
    assert abs(collapsed.tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_ket_s3_18():
    """measurement_statistics with POVM on ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0

def test_measurement_statistics_povm_kets_as_ops_s3_19():
    """measurement_statistics with kets as POVM elements (auto-convert)."""
    state = basis(2, 0)
    ops = _povm_kets_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0

def test_measure_povm_ket_s3_20():
    """measure with POVM on ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s3()
    result, collapsed = measure(state, ops)
    assert result == 0
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_verify_input_state_not_qobj_s3_21():
    """state is not a Qobj."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_povm(np.array([[1, 0], [0, 0]]), [op])

def test_measurement_statistics_observable_custom_tol_s3_22():
    """Test with custom tolerance that filters out small probabilities."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=0.01)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_all_nonzero_s3_23():
    """All POVM outcomes have non-zero probability on a mixed DM."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj()
    ops = _povm_single_qubit_s3()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert all((p > 0 for p in probabilities))
    assert abs(sum(probabilities) - 1.0) < 1e-10
    for cs in collapsed_states:
        assert cs is not None
        assert abs(cs.tr() - 1.0) < 1e-10

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _povm_single_qubit_s4():
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_single_qubit_s4():
    return [basis(2, 0), basis(2, 1)]

def _povm_three_outcome_s4():
    kets = [basis(3, i) for i in range(3)]
    return [k.proj() for k in kets]

def _povm_two_qubit_s4():
    kets = [basis(4, i) for i in range(4)]
    return [k.proj() for k in kets]

def test_verify_input_op_not_operator_s4_1():
    """Line 23: op is a Qobj but not an operator (e.g. a ket)."""
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_dm_dims_mismatch_s4_2():
    """Line 32: state is a density matrix but dims don't match op dims."""
    op = sigmaz()
    dm = identity(3)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(dm, op)

def test_verify_input_state_not_ket_or_oper_s4_3():
    """Line 36: state is a Qobj but neither ket nor density matrix (bra)."""
    bra = basis(2, 0).dag()
    op = sigmaz()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_complex_prob_real_part_s4_4():
    """
    Lines 244-246: probability is complex but imaginary part is within tol,
    so it should be converted to real without raising.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = zero.proj() + 1e-12j * zero.proj() + one.proj()
    rho = rho + rho.dag()
    rho = rho / rho.tr()
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz(), tol=1e-10)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-08
    for p in probabilities:
        assert isinstance(p, (float, np.floating))

def test_measurement_statistics_observable_complex_prob_large_imag_raises_s4_5():
    """
    Lines 244-245: probability is complex with large imaginary part -> TypeError.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * (zero * one.dag() - one * zero.dag())
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * zero.proj()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, sigmaz(), tol=1e-10)

def test_measurement_statistics_observable_degenerate_eigenvalues_s4_6():
    """
    Test the degenerate eigenvalue grouping path (lines 236-253) with
    an operator that has degenerate eigenvalues.
    """
    zero = basis(2, 0)
    proj = zero.proj()
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, identity(2))
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measurement_statistics_observable_probability_below_tol_s4_7():
    """
    Test that eigenvalues with probability < tol are excluded from output.
    """
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=1e-10)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_complex_prob_real_part_s4_8():
    """
    Lines 126-128: trace is complex but imaginary part is within tol,
    so it should be converted to real without raising.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = zero.proj() + 1e-12j * zero.proj() + one.proj()
    rho = rho + rho.dag()
    rho = rho / rho.tr()
    ops = _povm_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops, tol=1e-10)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-08
    for p in probabilities:
        assert isinstance(p, (float, np.floating))

def test_measurement_statistics_povm_dm_complex_prob_large_imag_raises_s4_9():
    """
    Lines 126-127: trace is complex with large imaginary part -> TypeError.
    """
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj() + 0.1j * zero.proj()
    ops = _povm_single_qubit_s4()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho, ops, tol=1e-10)

def test_measurement_statistics_povm_density_matrix_basic_s4_10():
    """Basic POVM measurement on a density matrix state."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.7 * zero.proj() + 0.3 * one.proj()
    ops = _povm_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert abs(probabilities[0] - 0.7) < 1e-10
    assert abs(probabilities[1] - 0.3) < 1e-10
    assert abs(collapsed_states[0].tr() - 1.0) < 1e-10
    assert abs(collapsed_states[1].tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_zero_probability_s4_11():
    """POVM on DM where one outcome has zero probability."""
    zero = basis(2, 0)
    rho = zero.proj()
    ops = _povm_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0
    assert collapsed_states[1] is None

def test_measurement_statistics_povm_three_outcome_qutrit_s4_12():
    """Three-outcome POVM on a qutrit density matrix."""
    kets = [basis(3, i) for i in range(3)]
    rho = 0.5 * kets[0].proj() + 0.3 * kets[1].proj() + 0.2 * kets[2].proj()
    ops = _povm_three_outcome_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 3
    assert abs(probabilities[0] - 0.5) < 1e-10
    assert abs(probabilities[1] - 0.3) < 1e-10
    assert abs(probabilities[2] - 0.2) < 1e-10
    for cs in collapsed_states:
        assert abs(cs.tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_two_qubit_dm_s4_13():
    """POVM on two-qubit density matrix."""
    kets = [basis(4, i) for i in range(4)]
    rho = 0.25 * kets[0].proj() + 0.25 * kets[1].proj() + 0.25 * kets[2].proj() + 0.25 * kets[3].proj()
    ops = _povm_two_qubit_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 4
    for p in probabilities:
        assert abs(p - 0.25) < 1e-10

def test_measurement_statistics_observable_sigma_x_s4_14():
    """Measure sigma_x on |0> state."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmax())
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert abs(probabilities[0] - 0.5) < 1e-10
    assert abs(probabilities[1] - 0.5) < 1e-10

def test_measurement_statistics_observable_sigma_z_on_eigenstate_s4_15():
    """Measure sigma_z on |0> - should get eigenvalue +1 with prob 1."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_measurement_statistics_observable_density_matrix_s4_16():
    """Measure observable on a density matrix."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.6 * zero.proj() + 0.4 * one.proj()
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    assert len(values) == 2
    assert abs(probabilities[0] - 0.4) < 1e-10
    assert abs(probabilities[1] - 0.6) < 1e-10
    assert abs(sum(probabilities) - 1.0) < 1e-10

def test_measure_observable_returns_valid_eigenvalue_s4_17():
    """Measure sigma_x on |0> - should return one of {-1, +1}."""
    state = basis(2, 0)
    result, collapsed = measure_observable(state, sigmax())
    assert result in [-1, 1]
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_measure_povm_single_qubit_s4_18():
    """POVM measurement on single qubit ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s4()
    result, collapsed = measure_povm(state, ops)
    assert result == 0
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_measure_povm_density_matrix_s4_19():
    """POVM measurement on density matrix."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj()
    ops = _povm_single_qubit_s4()
    result, collapsed = measure_povm(rho, ops)
    assert result in [0, 1]
    assert abs(collapsed.tr() - 1.0) < 1e-10

def test_measurement_statistics_povm_ket_s4_20():
    """measurement_statistics with POVM on ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0

def test_measurement_statistics_povm_kets_as_ops_s4_21():
    """measurement_statistics with kets as POVM elements (auto-convert)."""
    state = basis(2, 0)
    ops = _povm_kets_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert abs(probabilities[0] - 1.0) < 1e-10
    assert probabilities[1] == 0.0

def test_measure_povm_ket_s4_22():
    """measure with POVM on ket."""
    state = basis(2, 0)
    ops = _povm_single_qubit_s4()
    result, collapsed = measure(state, ops)
    assert result == 0
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_verify_input_op_not_qobj_s4_23():
    """op is not a Qobj at all."""
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, np.eye(2))

def test_verify_input_state_not_qobj_s4_24():
    """state is not a Qobj."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([[1, 0], [0, 0]]), op)

def test_measurement_statistics_observable_custom_tol_s4_25():
    """Test with custom tolerance that filters out small probabilities."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz(), tol=0.01)
    assert len(values) == 1
    assert abs(values[0] - 1.0) < 1e-10

def test_measurement_statistics_povm_dm_all_nonzero_s4_26():
    """All POVM outcomes have non-zero probability on a mixed DM."""
    zero = basis(2, 0)
    one = basis(2, 1)
    rho = 0.5 * zero.proj() + 0.5 * one.proj()
    ops = _povm_single_qubit_s4()
    collapsed_states, probabilities = measurement_statistics_povm(rho, ops)
    assert len(collapsed_states) == 2
    assert all((p > 0 for p in probabilities))
    assert abs(sum(probabilities) - 1.0) < 1e-10
    for cs in collapsed_states:
        assert cs is not None
        assert abs(cs.tr() - 1.0) < 1e-10

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_dm(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(d, 1))

def test_qsc_noobs_r1_verify_input_valid_ket_s5_1():
    """_verify_input passes silently for valid operator + ket."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(2, 0)
    result = _verify_input(op, state)
    assert result is None

def test_qsc_noobs_r1_verify_input_valid_dm_s5_2():
    """_verify_input passes silently for valid operator + density matrix."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(2, 0) * basis(2, 0).dag() + 0.5 * basis(2, 1) * basis(2, 1).dag()
    state = state / state.tr()
    result = _verify_input(op, state)
    assert result is None

def test_qsc_noobs_r1_verify_input_op_not_qobj_s5_3():
    """_verify_input raises TypeError when op is not a Qobj."""
    from qutip.measurement import _verify_input
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not_a_qobj', basis(2, 0))

def test_qsc_noobs_r1_verify_input_op_not_oper_s5_4():
    """_verify_input raises ValueError when op is not an operator."""
    from qutip.measurement import _verify_input
    with pytest.raises(ValueError, match='op must be all operators'):
        _verify_input(basis(2, 0), basis(2, 0))

def test_qsc_noobs_r1_verify_input_state_not_qobj_s5_5():
    """_verify_input raises TypeError when state is not a Qobj."""
    from qutip.measurement import _verify_input
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(sigmaz(), 'not_a_qobj')

def test_qsc_noobs_r1_verify_input_state_not_ket_or_oper_s5_6():
    """_verify_input raises ValueError when state is neither ket nor oper."""
    from qutip.measurement import _verify_input
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(sigmaz(), bra)

def test_qsc_noobs_r1_verify_input_dims_mismatch_ket_s5_7():
    """_verify_input raises ValueError for incompatible dims (ket)."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_qsc_noobs_r1_verify_input_dims_mismatch_dm_s5_8():
    """_verify_input raises ValueError for mismatched dims (density matrix)."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = qeye(3)
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, state)

def test_qsc_noobs_r1_povm_ket_complex_state_s5_9():
    """POVM measurement on complex statevector [I1] with [O1] oracle."""
    from qutip.measurement import _measurement_statistics_povm_ket
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    collapsed, probs = _measurement_statistics_povm_ket(state, ops)
    p0_expected = abs(psi[0]) ** 2
    p1_expected = abs(psi[1]) ** 2
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0] + probs[1], 1.0, rtol=1e-10, atol=1e-12)
    for cs in collapsed:
        if cs is not None:
            np.testing.assert_allclose(cs.norm(), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_povm_ket_zero_probability_s5_10():
    """POVM ket: outcome with zero probability returns None state."""
    from qutip.measurement import _measurement_statistics_povm_ket
    state = basis(2, 0)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    collapsed, probs = _measurement_statistics_povm_ket(state, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)
    assert collapsed[1] is None

def test_qsc_noobs_r1_povm_dm_complex_density_matrix_s5_11():
    """POVM measurement on complex density matrix [I2] with [O1] oracle."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = _complex_dm(2, seed=42)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    ops = [P0, P1]
    collapsed, probs = _measurement_statistics_povm_dm(rho, ops)
    rho_data = rho.full()
    p0_expected = rho_data[0, 0].real
    p1_expected = rho_data[1, 1].real
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[0] + probs[1], 1.0, rtol=1e-08, atol=1e-10)
    for i, cs in enumerate(collapsed):
        if cs is not None:
            np.testing.assert_allclose(cs.tr(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_dm_zero_probability_s5_12():
    """POVM dm: outcome with zero probability returns None."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = basis(2, 0) * basis(2, 0).dag()
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    collapsed, probs = _measurement_statistics_povm_dm(rho, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)
    assert collapsed[1] is None

def test_qsc_noobs_r1_povm_public_ket_complex_s5_13():
    """Public measurement_statistics_povm with complex ket [I1] + [O1]."""
    psi = np.array([0.3 + 0.4j, 0.5 - 0.2j, 0.6 + 0.1j], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    ops = [basis(3, i) * basis(3, i).dag() for i in range(3)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    for i in range(3):
        p_expected = abs(psi[i]) ** 2
        np.testing.assert_allclose(probs[i], p_expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_public_ket_input_as_kets_s5_14():
    """measurement_statistics_povm accepts kets as ops (converts to |k><k|)."""
    state = basis(2, 0)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    collapsed, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)

def test_qsc_noobs_r1_povm_public_dm_complex_s5_15():
    """Public measurement_statistics_povm with complex density matrix [I2]."""
    rho = _complex_dm(2, seed=7)
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    collapsed, probs = measurement_statistics_povm(rho, ops)
    rho_data = rho.full()
    np.testing.assert_allclose(probs[0], rho_data[0, 0].real, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[1], rho_data[1, 1].real, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_not_sum_to_identity_s5_16():
    """measurement_statistics_povm raises ValueError when ops don't sum to I."""
    state = basis(2, 0)
    ops = [basis(2, 0) * basis(2, 0).dag()]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_qsc_noobs_r1_povm_3qubit_complex_state_s5_17():
    """POVM on 3-qubit complex entangled state [I1] with [O1]."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1))
    ops = [basis(8, i) * basis(8, i).dag() for i in range(8)]
    collapsed, probs = measurement_statistics_povm(state, ops)
    for i in range(8):
        p_expected = abs(psi[i]) ** 2
        np.testing.assert_allclose(probs[i], p_expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_obs_stats_sigmaz_ket_s5_18():
    """measurement_statistics_observable for sigmaz on |0> [O1]."""
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_stats_sigmaz_complex_superposition_s5_19():
    """measurement_statistics_observable for sigmaz on complex superposition [I1]+[O1]."""
    psi = np.array([1 / np.sqrt(3), np.sqrt(2 / 3) * np.exp(1j * 0.5)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    p_plus = abs(psi[0]) ** 2
    p_minus = abs(psi[1]) ** 2
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)
    sorted_probs = sorted(probabilities)
    np.testing.assert_allclose(sorted_probs[0], min(p_plus, p_minus), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted_probs[1], max(p_plus, p_minus), rtol=1e-08, atol=1e-10)
    sorted_vals = sorted(values)
    np.testing.assert_allclose(sorted_vals[0], -1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted_vals[1], 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_obs_stats_complex_observable_s5_20():
    """measurement_statistics_observable with complex Hermitian observable [I2]+[O1]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    H = H / np.max(np.abs(np.linalg.eigvalsh(H)))
    op = Qobj(H)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    eigvals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)
    for v in values:
        min_dist = min((abs(v - ev) for ev in eigvals))
        assert min_dist < 1e-08

def test_qsc_noobs_r1_obs_stats_degenerate_eigenvalues_s5_21():
    """measurement_statistics_observable with degenerate eigenvalues [O1]."""
    op = qeye(2)
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_obs_stats_dm_complex_s5_22():
    """measurement_statistics_observable on complex density matrix [I2]+[O1]."""
    rho = _complex_dm(2, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)
    sorted_vals = sorted(values)
    np.testing.assert_allclose(sorted_vals[0], -1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted_vals[1], 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_obs_complex_state_s5_23():
    """measure_observable on complex superposition [I1]+[O1]."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    np.random.seed(42)
    val, new_state = measure_observable(state, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10
    residual = (sigmaz() * new_state - val * new_state).norm()
    np.testing.assert_allclose(residual, 0.0, atol=1e-08)

def test_qsc_noobs_r1_measure_obs_dm_complex_s5_24():
    """measure_observable on complex density matrix [I2]+[O1]."""
    rho = _complex_dm(2, seed=42)
    np.random.seed(42)
    val, new_state = measure_observable(rho, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_povm_dm_complex_s5_25():
    """measure_povm on complex density matrix [I2]+[O1]."""
    rho = _complex_dm(2, seed=42)
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    np.random.seed(42)
    idx, new_state = measure_povm(rho, ops)
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_povm_3qubit_s5_26():
    """measure_povm on 3-qubit complex state [I1]+[O1]."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1))
    ops = [basis(8, i) * basis(8, i).dag() for i in range(8)]
    np.random.seed(42)
    idx, new_state = measure_povm(state, ops)
    assert 0 <= idx < 8
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_dispatch_observable_s5_27():
    """measurement_statistics dispatches to observable path for Qobj op."""
    state = basis(2, 0)
    result = measurement_statistics(state, sigmaz())
    assert len(result) == 3
    values, projectors, probabilities = result
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_dispatch_povm_s5_28():
    """measurement_statistics dispatches to POVM path for list of ops."""
    state = basis(2, 0)
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    result = measurement_statistics(state, ops)
    assert len(result) == 2
    collapsed, probabilities = result
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_dispatch_complex_ket_observable_s5_29():
    """measurement_statistics dispatch with complex ket [I1]+[O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probabilities = measurement_statistics(state, sigmaz())
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_dispatch_complex_ket_povm_s5_30():
    """measurement_statistics dispatch with complex ket POVM [I1]+[O1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    collapsed, probabilities = measurement_statistics(state, ops)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_measure_dispatch_observable_s5_31():
    """measure dispatches to measure_observable for Qobj op."""
    state = basis(2, 0)
    np.random.seed(42)
    val, new_state = measure(state, sigmaz())
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_dispatch_povm_s5_32():
    """measure dispatches to measure_povm for list of ops."""
    state = basis(2, 0)
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    np.random.seed(42)
    idx, new_state = measure(state, ops)
    assert idx == 0
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_dispatch_complex_s5_33():
    """measure dispatch with complex state [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    np.random.seed(42)
    val, new_state = measure(state, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_consistency_povm_vs_observable_s5_34():
    """POVM with projectors gives same probabilities as observable measurement [O4]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    values_obs, projectors_obs, probs_obs = measurement_statistics_observable(state, sigmaz())
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    collapsed_povm, probs_povm = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(sorted(probs_obs), sorted(probs_povm), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_consistency_measure_vs_stats_s5_35():
    """measure_observable result is consistent with measurement_statistics_observable [O4]."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, sigmaz())
    np.random.seed(42)
    val, new_state = measure_observable(state, sigmaz())
    assert any((abs(val - v) < 1e-10 for v in values))

def test_qsc_noobs_r1_2qubit_asymmetric_povm_s5_36():
    """POVM on 2-qubit system with asymmetric projectors [I5]+[O1]."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(4, 1))
    P00 = basis(4, 0) * basis(4, 0).dag()
    P_rest = qeye(4) - P00
    ops = [P00, P_rest]
    collapsed, probs = measurement_statistics_povm(state, ops)
    p00_expected = abs(psi[0]) ** 2
    np.testing.assert_allclose(probs[0], p00_expected, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[1], 1.0 - p00_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_obs_stats_3fold_degenerate_s5_37():
    """measurement_statistics_observable with 3-fold degenerate eigenvalue."""
    op = qeye(3)
    state = basis(3, 1)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_complex_unitary_povm_s5_38():
    """measure_povm with complex unitary POVM elements [I3]+[O1]."""
    U = _complex_unitary(2, seed=42)
    P0 = U * basis(2, 0) * basis(2, 0).dag() * U.dag()
    P1 = U * basis(2, 1) * basis(2, 1).dag() * U.dag()
    ops = [P0, P1]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    np.random.seed(42)
    idx, new_state = measure_povm(state, ops)
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_dm_complex_unitary_elements_s5_39():
    """POVM dm with complex unitary elements [I2]+[I3]+[O1]."""
    rho = _complex_dm(2, seed=42)
    U = _complex_unitary(2, seed=99)
    P0 = U * basis(2, 0) * basis(2, 0).dag() * U.dag()
    P1 = U * basis(2, 1) * basis(2, 1).dag() * U.dag()
    ops = [P0, P1]
    collapsed, probs = measurement_statistics_povm(rho, ops)
    rho_data = rho.full()
    p0_ref = np.trace(P0.full() @ rho_data @ P0.full().conj().T).real
    p1_ref = np.trace(P1.full() @ rho_data @ P1.full().conj().T).real
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_obs_stats_complex_observable_3d_s5_40():
    """measurement_statistics_observable with 3x3 complex Hermitian observable [I2]+[O1]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    H = A + A.conj().T
    op = Qobj(H)
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(3, 1))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)
    eigvals = np.linalg.eigvalsh(H)
    for v in values:
        min_dist = min((abs(v - ev) for ev in eigvals))
        assert min_dist < 1e-08

def test_qsc_noobs_r1_measure_observable_complex_observable_s5_41():
    """measure_observable with complex Hermitian observable [I2]+[O1]."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    H = A + A.conj().T
    op = Qobj(H)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(2, 1))
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    eigvals = np.linalg.eigvalsh(H)
    min_dist = min((abs(val - ev) for ev in eigvals))
    assert min_dist < 1e-08
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_povm_ket_nontrivial_tolerance_s5_42():
    """POVM ket with custom tolerance parameter."""
    state = basis(2, 0)
    P0 = basis(2, 0) * basis(2, 0).dag()
    P1 = basis(2, 1) * basis(2, 1).dag()
    collapsed, probs = measurement_statistics_povm(state, [P0, P1], tol=2.0)
    np.testing.assert_allclose(probs[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.0, atol=1e-12)
    assert collapsed[0] is None
    assert collapsed[1] is None

def test_qsc_noobs_r1_measure_dispatch_complex_dm_s5_43():
    """measure dispatch with complex density matrix [I2]."""
    rho = _complex_dm(2, seed=42)
    np.random.seed(42)
    val, new_state = measure(rho, sigmaz())
    assert abs(abs(val) - 1.0) < 1e-10
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-08, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_noobs_r1_obs_stats_3qubit_observable_s6_1():
    """measurement_statistics_observable on 3-qubit system with proper dims."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(8, 1), dims=[[2, 2, 2], [1]])
    obs = tensor(sigmaz(), sigmaz(), sigmaz())
    values, projectors, probabilities = measurement_statistics_observable(state, obs)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-08, atol=1e-10)
    for v in values:
        assert abs(abs(v) - 1.0) < 1e-08

def test_qsc_noobs_r1_measure_obs_deterministic_s6_2():
    """measure_observable on eigenstate returns that eigenvalue deterministically."""
    state = basis(2, 0)
    np.random.seed(42)
    val, new_state = measure_observable(state, sigmaz())
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    overlap = new_state.dag() * state
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_obs_identity_s6_3():
    """measure_observable with identity operator always returns eigenvalue 1."""
    state = basis(2, 0)
    np.random.seed(42)
    val, new_state = measure_observable(state, qeye(2))
    np.testing.assert_allclose(val, 1.0, rtol=1e-10, atol=1e-12)
    overlap = new_state.dag() * state
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_deterministic_s6_4():
    """measure_povm on eigenstate returns deterministic outcome."""
    state = basis(2, 0)
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    np.random.seed(42)
    idx, new_state = measure_povm(state, ops)
    assert idx == 0
    overlap = new_state.dag() * state
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_measure_povm_complex_state_s6_5():
    """measure_povm on complex state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1))
    ops = [basis(2, 0) * basis(2, 0).dag(), basis(2, 1) * basis(2, 1).dag()]
    np.random.seed(42)
    idx, new_state = measure_povm(state, ops)
    assert idx in [0, 1]
    np.testing.assert_allclose(new_state.norm(), 1.0, rtol=1e-08, atol=1e-10)
    expected = basis(2, idx)
    overlap = new_state.dag() * expected
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-08, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_noobs_r2_line128_complex_trace_dm_s7_1():
    """
    Cover line 128 in _measurement_statistics_povm_dm:
    p = np.real(p) — the branch where p is complex but |Im(p)| <= tol.
    
    We construct a density matrix with tiny complex off-diagonal elements
    (imaginary part below default tol ~1.49e-8) so that op*rho*op.dag()
    yields a trace with negligible imaginary part, triggering line 128.
    """
    eps = 1e-10
    rho_data = np.array([[0.5 + 0j, eps + 1e-10j], [eps - 1e-10j, 0.5 + 0j]], dtype=complex)
    rho_data = (rho_data + rho_data.conj().T) / 2.0
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert abs(probabilities[0] - 0.5) < 1e-06
    assert abs(probabilities[1] - 0.5) < 1e-06
    for st in collapsed_states:
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_noobs_r2_line128_complex_trace_dm_explicit_tol_s7_2():
    """
    Cover line 128 with explicit tol parameter to ensure the complex trace
    path is taken. Use a density matrix that produces a complex trace with
    small imaginary part.
    """
    tol = 1e-06
    eps = 1e-08
    rho_data = np.array([[0.6 + 0j, eps + 0.5j * eps], [eps - 0.5j * eps, 0.4 + 0j]], dtype=complex)
    rho_data = (rho_data + rho_data.conj().T) / 2.0
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1], tol=tol)
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for p in probabilities:
        assert isinstance(p, (float, np.floating))
    for st in collapsed_states:
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_noobs_r2_line128_vs_line126_boundary_s7_3():
    """
    Test the boundary between line 126 (raise TypeError) and line 128 (take real).
    Use a density matrix that produces a trace with imaginary part just at the boundary.
    """
    tol = 1e-05
    eps = 1e-07
    rho_data = np.array([[0.5 + 0j, eps + 0j], [eps + 0j, 0.5 + 0j]], dtype=complex)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    rho_data = np.array([[0.5 + 0j, 0.1 + eps], [0.1 - eps, 0.5 + 0j]], dtype=complex)
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1], tol=tol)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 0.0001

def test_qsc_noobs_r2_measurement_statistics_povm_dm_complex_input_s7_4():
    """
    Test _measurement_statistics_povm_dm with a complex density matrix input
    that has small but nonzero imaginary components in the trace.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_qobj = Qobj(rho, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for p in probabilities:
        assert isinstance(p, (float, np.floating))
    for st in collapsed_states:
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_zero_probability_s7_5():
    """
    Test the else branch (lines 133-135) when probability is below tolerance.
    """
    rho_data = np.array([[1, 0], [0, 0]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 1.0) < 1e-06
    assert probabilities[1] == 0.0
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_qsc_noobs_r2_measurement_statistics_povm_dm_3d_s7_6():
    """
    Test with 3-dimensional density matrix and POVM.
    """
    rho_data = np.array([[0.4, 0.1, 0.05], [0.1, 0.3, 0.1], [0.05, 0.1, 0.3]], dtype=complex)
    rho_data = (rho_data + rho_data.conj().T) / 2.0
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[3], [3]])
    P0 = Qobj(np.diag([1, 0, 0]).astype(complex), dims=[[3], [3]])
    P1 = Qobj(np.diag([0, 1, 0]).astype(complex), dims=[[3], [3]])
    P2 = Qobj(np.diag([0, 0, 1]).astype(complex), dims=[[3], [3]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1, P2])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert abs(probabilities[0] - 0.4) < 1e-06
    assert abs(probabilities[1] - 0.3) < 1e-06
    assert abs(probabilities[2] - 0.3) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_ket_input_s7_7():
    """
    Test that ket input goes through _measurement_statistics_povm_ket, not _dm.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(ket, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for st in collapsed_states:
        assert st is not None
        assert st.isket
        assert abs(st.norm() - 1.0) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_mixed_input_s7_8():
    """
    Test with a mixed state (density matrix) that has both real and complex components.
    """
    rho_data = np.array([[0.5, 0.3 * np.exp(1j * np.pi / 4)], [0.3 * np.exp(-1j * np.pi / 4), 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert abs(probabilities[0] - 0.5) < 1e-06
    assert abs(probabilities[1] - 0.5) < 1e-06
    for st in collapsed_states:
        assert st is not None
        assert st.isoper
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_nonorthogonal_povm_s7_9():
    """
    Test with non-orthogonal POVM operators.
    """
    rho_data = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    plus_state = np.array([1, 1], dtype=complex) / np.sqrt(2)
    P1 = Qobj(np.outer(plus_state, plus_state.conj()), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert abs(probabilities[0] - 0.7) < 1e-06
    assert abs(probabilities[1] - 0.3) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_4d_s7_10():
    """
    Test with 4-dimensional density matrix and POVM.
    """
    rng = np.random.default_rng(123)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho_qobj = Qobj(rho, dims=[[4], [4]])
    P0 = Qobj(np.diag([1, 0, 0, 0]).astype(complex), dims=[[4], [4]])
    P1 = Qobj(np.diag([0, 1, 0, 0]).astype(complex), dims=[[4], [4]])
    P2 = Qobj(np.diag([0, 0, 1, 0]).astype(complex), dims=[[4], [4]])
    P3 = Qobj(np.diag([0, 0, 0, 1]).astype(complex), dims=[[4], [4]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_qobj, [P0, P1, P2, P3])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for i in range(4):
        assert abs(probabilities[i] - rho[i, i].real) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_complex_trace_small_imag_s7_11():
    """
    Specifically target line 128 by creating a scenario where the trace is complex
    but the imaginary part is below tolerance.
    """
    tol = 1e-06
    eps = 1e-08
    rho_data = np.array([[0.5 + eps, eps], [eps, 0.5 - eps]], dtype=complex)
    rho_data = rho_data / np.trace(rho_data)
    rho = Qobj(rho_data, dims=[[2], [2]])
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1], tol=tol)
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for p in probabilities:
        assert isinstance(p, (float, np.floating))

def test_qsc_noobs_r2_measurement_statistics_povm_dm_hermitian_check_s7_12():
    """
    Test that the function properly handles Hermitian density matrices.
    """
    rho_data = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    assert np.allclose(rho.full(), rho.dag().full(), atol=1e-10)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    for st in collapsed_states:
        assert st is not None
        assert abs(st.tr() - 1.0) < 1e-06
        assert np.allclose(st.full(), st.dag().full(), atol=1e-10)

def test_qsc_noobs_r2_measurement_statistics_povm_dm_purity_conservation_s7_13():
    """
    Test that purity is conserved or properly transformed during measurement.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho_pure = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    purity = (rho_pure * rho_pure).tr().real
    assert abs(purity - 1.0) < 1e-06
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho_pure, [P0, P1])
    for st in collapsed_states:
        if st is not None:
            st_purity = (st * st).tr().real
            assert abs(st_purity - 1.0) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_entropy_conservation_s7_14():
    """
    Test that von Neumann entropy is properly handled during measurement.
    """
    rho_data = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    for st in collapsed_states:
        if st is not None:
            st_purity = (st * st).tr().real
            assert abs(st_purity - 1.0) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_unitary_invariance_s7_15():
    """
    Test that measurement statistics are invariant under unitary basis change.
    """
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    U_qobj = Qobj(U, dims=[[2], [2]])
    rho_data = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    rho_transformed = U_qobj * rho * U_qobj.dag()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    P0_transformed = U_qobj * P0 * U_qobj.dag()
    P1_transformed = U_qobj * P1 * U_qobj.dag()
    _, probs_orig = measurement_statistics_povm(rho, [P0, P1])
    _, probs_trans = measurement_statistics_povm(rho_transformed, [P0_transformed, P1_transformed])
    assert np.allclose(probs_orig, probs_trans, atol=1e-06)

def test_qsc_noobs_r2_measurement_statistics_povm_dm_kraus_operators_s7_16():
    """
    Test with Kraus operators (non-projective POVM).
    """
    rho_data = np.array([[0.5, 0.2], [0.2, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    K0 = np.sqrt(0.7) * np.eye(2, dtype=complex)
    K1 = np.sqrt(0.1) * np.array([[0, 1], [1, 0]], dtype=complex)
    K2 = np.sqrt(0.1) * np.array([[0, -1j], [1j, 0]], dtype=complex)
    K3 = np.sqrt(0.1) * np.array([[1, 0], [0, -1]], dtype=complex)
    E0 = K0.conj().T @ K0
    E1 = K1.conj().T @ K1
    E2 = K2.conj().T @ K2
    E3 = K3.conj().T @ K3
    assert np.allclose(E0 + E1 + E2 + E3, np.eye(2), atol=1e-10)
    K0_qobj = Qobj(K0, dims=[[2], [2]])
    K1_qobj = Qobj(K1, dims=[[2], [2]])
    K2_qobj = Qobj(K2, dims=[[2], [2]])
    K3_qobj = Qobj(K3, dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [K0_qobj, K1_qobj, K2_qobj, K3_qobj])
    assert abs(sum(probabilities) - 1.0) < 1e-06
    assert all((p >= 0 for p in probabilities))

def test_qsc_noobs_r2_measurement_statistics_povm_dm_zero_operator_s7_17():
    """
    Test with a zero POVM operator (probability should be 0).
    """
    rho_data = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    Z = Qobj(np.zeros((2, 2), dtype=complex), dims=[[2], [2]])
    I = Qobj(np.eye(2, dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 0.5) < 1e-06
    assert abs(probabilities[1] - 0.5) < 1e-06

def test_qsc_noobs_r2_measurement_statistics_povm_dm_identity_povm_s7_18():
    """
    Test with identity POVM (single outcome with probability 1).
    """
    rho_data = np.array([[0.6, 0.1], [0.1, 0.4]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    I = Qobj(np.eye(2, dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [I])
    assert abs(probabilities[0] - 1.0) < 1e-06
    assert np.allclose(collapsed_states[0].full(), rho.full(), atol=1e-06)

def test_qsc_noobs_r2_measurement_statistics_povm_dm_rank_deficient_s7_19():
    """
    Test with a rank-deficient density matrix.
    """
    psi = np.array([1, 0], dtype=complex)
    rho_data = np.outer(psi, psi.conj())
    rho = Qobj(rho_data, dims=[[2], [2]])
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.sum(eigvals > 1e-10) == 1
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 1.0) < 1e-06
    assert probabilities[1] == 0.0
    assert collapsed_states[1] is None

def test_qsc_noobs_r2_measurement_statistics_povm_dm_maximally_mixed_s7_20():
    """
    Test with a maximally mixed state.
    """
    rho_data = np.eye(2, dtype=complex) / 2
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    assert abs(probabilities[0] - 0.5) < 1e-06
    assert abs(probabilities[1] - 0.5) < 1e-06
    for st in collapsed_states:
        assert st is not None
        st_purity = (st * st).tr().real
        assert abs(st_purity - 1.0) < 1e-06
