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

def test_fceg_r1_povm_ket_complex_state_s5_1():
    """POVM measurement on a complex-phase statevector [I1] with [O1] first-principles check."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(state, [P0, P1])
    p0_expected = abs(np.vdot(psi, P0.full() @ psi))
    p1_expected = abs(np.vdot(psi, P1.full() @ psi))
    np.testing.assert_allclose(probabilities[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for cs in collapsed_states:
        if cs is not None:
            np.testing.assert_allclose(cs.overlap(cs), 1.0, rtol=1e-06, atol=1e-07)
    expected_0 = P0.full() @ psi / np.sqrt(p0_expected)
    np.testing.assert_allclose(collapsed_states[0].full().ravel(), expected_0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_povm_dm_complex_mixed_s5_2():
    """POVM measurement on a complex mixed density matrix [I2] with [O1] verification."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    M0 = 0.8 * qeye(2)
    M1 = 0.6 * sigmaz()
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    M0_full = M0.full()
    M1_full = M1.full()
    rho_full = rho.full()
    p0_expected = np.real(np.trace(M0_full @ rho_full @ M0_full.conj().T))
    p1_expected = np.real(np.trace(M1_full @ rho_full @ M1_full.conj().T))
    np.testing.assert_allclose(probabilities[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (cs, p) in enumerate(zip(collapsed_states, probabilities)):
        if p > 1e-10:
            Mi = M0_full if i == 0 else M1_full
            expected_rho = Mi @ rho_full @ Mi.conj().T / p
            np.testing.assert_allclose(cs.full(), expected_rho, rtol=1e-06, atol=1e-07)

def test_fceg_r1_observable_ket_complex_eigenstates_s5_3():
    """measurement_statistics_observable on complex eigenbasis observable [I1] with [O1]."""
    theta = 0.73
    op = np.cos(theta) * sigmaz().full() + np.sin(theta) * sigmax().full()
    op = Qobj(op)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (val, proj, prob) in enumerate(zip(values, projectors, probabilities)):
        expected_prob = np.real((proj * state).overlap(state))
        np.testing.assert_allclose(prob, expected_prob, rtol=1e-06, atol=1e-07)
        P = proj.full()
        np.testing.assert_allclose(P @ P, P, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(P.conj().T, P, rtol=1e-06, atol=1e-07)

def test_fceg_r1_measure_observable_deterministic_s5_4():
    """measure_observable returns valid eigenvalue and normalized state [O1]."""
    op = sigmaz()
    state = basis(2, 0)
    np.random.seed(42)
    eigenvalue, collapsed = measure_observable(state, op)
    np.testing.assert_allclose(eigenvalue, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(collapsed.full(), collapsed.full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r1_measure_povm_deterministic_s5_5():
    """measure_povm with deterministic POVM returns correct index and state [O1]."""
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    index, collapsed = measure_povm(state, [P0, P1])
    assert index == 0
    np.testing.assert_allclose(np.outer(collapsed.full(), collapsed.full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r1_measurement_statistics_dispatch_observable_s5_6():
    """measurement_statistics dispatches to observable path for Qobj op [O1]."""
    op = sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi)
    values, projectors, probabilities = measurement_statistics(state, op)
    v2, p2, pr2 = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, v2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities, pr2, rtol=1e-06, atol=1e-07)
    for proj1, proj2 in zip(projectors, p2):
        np.testing.assert_allclose(proj1.full(), proj2.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_measure_dispatch_povm_s5_7():
    """measure dispatches to POVM path for list of ops [O1]."""
    state = basis(2, 1)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    np.random.seed(42)
    index, collapsed = measure(state, [P0, P1])
    assert index == 1
    np.testing.assert_allclose(np.outer(collapsed.full(), collapsed.full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r1_povm_zero_probability_outcome_s5_8():
    """POVM with a zero-probability outcome returns None and 0.0 [O1]."""
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], 0.0, rtol=1e-06, atol=1e-07)
    assert collapsed_states[1] is None
    np.testing.assert_allclose(np.outer(collapsed_states[0].full(), collapsed_states[0].full().conj()), np.outer(state.full(), state.full().conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r1_observable_complex_density_matrix_s5_9():
    """measurement_statistics_observable on complex density matrix [I2] with [O1]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_mat = A @ A.conj().T
    rho_mat /= np.trace(rho_mat)
    rho = Qobj(rho_mat)
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (val, proj, prob) in enumerate(zip(values, projectors, probabilities)):
        expected_prob = np.real((proj * rho).tr())
        np.testing.assert_allclose(prob, expected_prob, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_fceg_r1_observable_degenerate_eigenvalues_s6_1():
    """measurement_statistics_observable with degenerate eigenvalues [O1] subspace projector check."""
    op_mat = np.diag([1.0, 1.0, 2.0]).astype(complex)
    op = Qobj(op_mat)
    psi = np.array([0.3 + 0.1j, 0.5 * np.exp(1j * 0.4), 0.6], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [1.0, 2.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    idx_1 = values.index(1.0)
    idx_2 = values.index(2.0)
    P1 = projectors[idx_1].full()
    P2 = projectors[idx_2].full()
    np.testing.assert_allclose(P1, np.diag([1, 1, 0]).astype(complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(P2, np.diag([0, 0, 1]).astype(complex), rtol=1e-06, atol=1e-07)
    p1_expected = np.abs(psi[0]) ** 2 + np.abs(psi[1]) ** 2
    p2_expected = np.abs(psi[2]) ** 2
    np.testing.assert_allclose(probabilities[idx_1], p1_expected, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(probabilities[idx_2], p2_expected, rtol=1e-05, atol=1e-06)

def test_fceg_r1_povm_kraus_ops_complex_s6_2():
    """POVM with non-projective Kraus operators [I4] and [O1] first-principles check."""
    P0 = np.array([[0.8 + 0.1j, 0.2 - 0.1j], [-0.2 + 0.1j, 0.8 - 0.1j]], dtype=complex)
    P0, _ = np.linalg.qr(P0)
    P1 = np.array([[0.1j, 1.0], [1.0, 0.0]], dtype=complex)
    P1, _ = np.linalg.qr(P1)
    M0 = Qobj(np.sqrt(0.7) * P0)
    M1 = Qobj(np.sqrt(0.3) * P1)
    E = M0.dag() * M0 + M1.dag() * M1
    np.testing.assert_allclose(E.full(), np.eye(2), rtol=1e-10, atol=1e-11)
    psi = np.array([0.7, 0.3 * np.exp(1j * 0.8)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi)
    collapsed_states, probabilities = measurement_statistics_povm(state, [M0, M1])
    p0_expected = np.real(np.vdot(psi, M0.dag().full() @ M0.full() @ psi))
    p1_expected = np.real(np.vdot(psi, M1.dag().full() @ M1.full() @ psi))
    np.testing.assert_allclose(probabilities[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (cs, p) in enumerate(zip(collapsed_states, probabilities)):
        Mi = M0.full() if i == 0 else M1.full()
        expected = Mi @ psi / np.sqrt(p)
        np.testing.assert_allclose(cs.full().ravel(), expected, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_fceg_r2_povm_ket_vs_dm_crosspath_s7_1():
    """[O4] Cross-path: POVM measurement on ket vs density matrix gives same probabilities."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    dm = Qobj(np.outer(psi, psi.conj()))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    states_ket, probs_ket = measurement_statistics_povm(ket, ops)
    states_dm, probs_dm = measurement_statistics_povm(dm, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-10, atol=1e-12)
    p0_expected = abs(np.dot(P0.full().conj().T @ psi, P0.full() @ psi)) ** 2
    p0_exp = np.real(np.dot(psi.conj(), P0.full() @ psi))
    p1_exp = np.real(np.dot(psi.conj(), P1.full() @ psi))
    np.testing.assert_allclose(probs_ket[0], p0_exp, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs_ket[1], p1_exp, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(probs_ket), 1.0, rtol=1e-10, atol=1e-12)

def test_fceg_r2_povm_kraus_ops_probability_conservation_s7_2():
    """[O4] POVM with Kraus operators (non-projective) conserves total probability."""
    psi = np.array([0.5 + 0.3j, 0.7 - 0.2j, 0.1 + 0.4j], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    K0 = Qobj(np.diag([1, 0, 0]).astype(complex))
    K1 = Qobj(np.diag([0, 1, 0]).astype(complex))
    K2 = Qobj(np.diag([0, 0, 1]).astype(complex))
    ops = [K0, K1, K2]
    states, probs = measurement_statistics_povm(ket, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0], abs(psi[0]) ** 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], abs(psi[1]) ** 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[2], abs(psi[2]) ** 2, rtol=1e-10, atol=1e-12)
    for i, st in enumerate(states):
        expected = np.zeros(3, dtype=complex)
        expected[i] = 1.0
        np.testing.assert_allclose(np.outer(st.full().ravel(), st.full().conj().ravel()), np.outer(expected, expected.conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r2_measure_observable_deterministic_state_s7_3():
    """[O4] measure_observable returns valid eigenvalue and normalized collapsed state."""
    op = sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    np.random.seed(42)
    results = set()
    for _ in range(20):
        val, state = measure_observable(ket, op)
        results.add(val)
        assert val in [1.0, -1.0]
        np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-10, atol=1e-12)
        residual = op * state - val * state
        np.testing.assert_allclose(residual.norm(), 0.0, atol=1e-10)
    assert len(results) == 2

def test_fceg_r2_measure_povm_probability_distribution_s7_4():
    """[O4] measure_povm samples outcomes consistent with POVM probabilities."""
    psi = np.array([0.9, 0.1 * np.exp(1j * 0.3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    np.random.seed(42)
    counts = [0, 0]
    n_trials = 200
    for _ in range(n_trials):
        idx, state = measure_povm(ket, ops)
        counts[idx] += 1
        np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-10, atol=1e-12)
    p0_theory = abs(psi[0]) ** 2
    p1_theory = abs(psi[1]) ** 2
    assert abs(counts[0] / n_trials - p0_theory) < 0.15
    assert abs(counts[1] / n_trials - p1_theory) < 0.15

def test_fceg_r2_measurement_statistics_dispatch_observable_s7_5():
    """[O4] measurement_statistics dispatches to observable path for Qobj ops."""
    op = sigmax()
    psi = np.array([0.3 + 0.4j, 0.5 - 0.2j], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    values, projectors, probabilities = measurement_statistics(ket, op)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)
    values2, projectors2, probabilities2 = measurement_statistics_observable(ket, op)
    np.testing.assert_allclose(values, values2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probabilities, probabilities2, rtol=1e-10, atol=1e-12)

def test_fceg_r2_measure_dispatch_povm_s7_6():
    """[O4] measure dispatches to POVM path for list ops."""
    psi = np.array([0.7, 0.3 * np.exp(1j * 1.2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    ops = [P0, P1]
    np.random.seed(42)
    idx, state = measure(ket, ops)
    assert idx in [0, 1]
    np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-10, atol=1e-12)
    if idx == 0:
        expected = Qobj(np.array([1, 0], dtype=complex))
    else:
        expected = Qobj(np.array([0, 1], dtype=complex))
    s = state.full().ravel()
    e = expected.full().ravel()
    np.testing.assert_allclose(np.outer(s, s.conj()), np.outer(e, e.conj()), rtol=1e-06, atol=1e-07)

def test_fceg_r2_povm_non_identity_sum_raises_s7_7():
    """[O4] POVM operators that don't sum to identity raise ValueError."""
    psi = np.array([0.6, 0.8], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    P0_bad = Qobj(np.array([[2, 0], [0, 0]], dtype=complex))
    P1_bad = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(ket, [P0_bad, P1_bad])

def test_fceg_r2_verify_input_type_errors_s7_8():
    """[O4] _verify_input raises appropriate errors for invalid inputs."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not_a_qobj', ket)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, 'not_a_qobj')
    with pytest.raises(ValueError, match='op must be all operators'):
        _verify_input(ket, ket)
    bra = ket.dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, bra)
    op_3 = identity(3)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op_3, ket)
    dm2 = Qobj(np.eye(2, dtype=complex))
    op_3b = identity(3)
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op_3b, dm2)

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_fceg_r2_observable_degenerate_eigenvalues_s8_1():
    """[O4] Observable with degenerate eigenvalues groups them correctly."""
    op_mat = np.diag([1.0, 1.0, -1.0]).astype(complex)
    op = Qobj(op_mat)
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.7), 0.3], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi)
    values, projectors, probabilities = measurement_statistics_observable(ket, op)
    assert len(values) == 2
    sorted_indices = np.argsort(values)
    sorted_values = np.array(values)[sorted_indices]
    sorted_probs = np.array(probabilities)[sorted_indices]
    sorted_projectors = [projectors[i] for i in sorted_indices]
    np.testing.assert_allclose(sorted_values[0], -1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sorted_values[1], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-10, atol=1e-12)
    p_neg1_expected = abs(psi[2]) ** 2
    p_1_expected = abs(psi[0]) ** 2 + abs(psi[1]) ** 2
    np.testing.assert_allclose(sorted_probs[0], p_neg1_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sorted_probs[1], p_1_expected, rtol=1e-10, atol=1e-12)
    P_degen_expected = np.diag([1, 1, 0]).astype(complex)
    np.testing.assert_allclose(sorted_projectors[1].full(), P_degen_expected, rtol=1e-10, atol=1e-12)
    P_neg1_expected = np.diag([0, 0, 1]).astype(complex)
    np.testing.assert_allclose(sorted_projectors[0].full(), P_neg1_expected, rtol=1e-10, atol=1e-12)
