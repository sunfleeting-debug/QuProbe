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
