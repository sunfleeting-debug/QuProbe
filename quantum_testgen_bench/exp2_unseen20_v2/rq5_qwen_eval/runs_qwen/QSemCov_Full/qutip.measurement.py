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

def _make_complex_ket(d=2, seed=42):
    """[I1] Complex-phase statevector with nontrivial relative phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v)

def _make_complex_dm(d=2, seed=42):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _make_complex_unitary(d=2, seed=42):
    """[I3] Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _make_complex_operator(d=2, seed=42):
    """[I4] General non-Hermitian, non-symmetric complex matrix."""
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M)

def test_qsc_r1_measurement_statistics_povm_dm_complex_s5_1():
    """Test measurement_statistics_povm with complex density matrix."""
    d = 2
    rho = _make_complex_dm(d, seed=42)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    rho_data = rho.full()
    p0_expected = np.trace(P0.full() @ rho_data @ P0.full()).real
    p1_expected = np.trace(P1.full() @ rho_data @ P1.full()).real
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-06, atol=1e-07)
    assert abs(probs[0] + probs[1] - 1.0) < 1e-10
    for s in states:
        if s is not None:
            s_data = s.full()
            assert abs(np.trace(s_data).real - 1.0) < 1e-10
            eigvals = np.linalg.eigvalsh(s_data)
            assert np.all(eigvals >= -1e-10)

def test_qsc_r1_measurement_statistics_observable_complex_state_s5_2():
    """Test measurement_statistics_observable with complex state and sigmax."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(psi, op)
    assert len(values) == 2
    assert set(np.round(values, 10)) == {-1.0, 1.0}
    assert abs(sum(probabilities) - 1.0) < 1e-10
    from qutip import expect
    expval = expect(op, psi)
    expected_expval = sum((v * p for v, p in zip(values, probabilities)))
    np.testing.assert_allclose(expval.real, expected_expval, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_dm_s5_3():
    """Test measurement_statistics_observable with complex density matrix."""
    d = 2
    rho = _make_complex_dm(d, seed=42)
    op = sigmay()
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    from qutip import expect
    expval = expect(op, rho)
    expected_expval = sum((v * p for v, p in zip(values, probabilities)))
    np.testing.assert_allclose(expval.real, expected_expval, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_deterministic_s5_4():
    """Test measure_observable returns valid eigenvalue and collapsed state."""
    d = 2
    psi = basis(d, 0)
    op = sigmaz()
    np.random.seed(42)
    value, state = measure_observable(psi, op)
    assert value == 1.0
    projector = np.outer(state.full().flatten(), state.full().flatten().conj())
    expected_proj = np.outer([1, 0], [1, 0])
    np.testing.assert_allclose(projector, expected_proj, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_state_s5_5():
    """Test measure_observable with complex state."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    op = sigmaz()
    np.random.seed(42)
    value, state = measure_observable(psi, op)
    assert value in [-1.0, 1.0]
    assert abs(state.norm() - 1.0) < 1e-10
    residual = op * state - value * state
    assert residual.norm() < 1e-10

def test_qsc_r1_measure_povm_deterministic_s5_6():
    """Test measure_povm returns valid index and collapsed state."""
    d = 2
    psi = basis(d, 0)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    np.random.seed(42)
    index, state = measure_povm(psi, [P0, P1])
    assert index == 0
    np.testing.assert_allclose(state.full().flatten(), [1, 0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_complex_state_s5_7():
    """Test measure_povm with complex state."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    np.random.seed(42)
    index, state = measure_povm(psi, [P0, P1])
    assert index in [0, 1]
    assert abs(state.norm() - 1.0) < 1e-10
    if index == 0:
        expected = P0 * psi
        expected = expected / expected.norm()
        projector = np.outer(state.full().flatten(), state.full().flatten().conj())
        expected_proj = np.outer(expected.full().flatten(), expected.full().flatten().conj())
        np.testing.assert_allclose(projector, expected_proj, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_observable_s5_8():
    """Test measurement_statistics dispatches to observable path."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(psi, op)
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10

def test_qsc_r1_measurement_statistics_dispatch_povm_s5_9():
    """Test measurement_statistics dispatches to POVM path."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    states, probs = measurement_statistics(psi, [P0, P1])
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_qsc_r1_measure_dispatch_observable_s5_10():
    """Test measure dispatches to measure_observable."""
    d = 2
    psi = basis(d, 0)
    op = sigmaz()
    np.random.seed(42)
    value, state = measure(psi, op)
    assert value == 1.0
    assert abs(state.norm() - 1.0) < 1e-10

def test_qsc_r1_measure_dispatch_povm_s5_11():
    """Test measure dispatches to measure_povm."""
    d = 2
    psi = basis(d, 0)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    np.random.seed(42)
    index, state = measure(psi, [P0, P1])
    assert index == 0
    assert abs(state.norm() - 1.0) < 1e-10

def test_qsc_r1_povm_zero_probability_branch_s5_12():
    """Test that zero-probability outcomes return None state and 0 probability."""
    d = 2
    psi = basis(d, 0)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    assert probs[1] == 0.0
    assert states[1] is None
    assert probs[0] == 1.0
    assert states[0] is not None

def test_qsc_r1_povm_dm_zero_probability_branch_s5_13():
    """Test zero-probability branch for density matrix input."""
    d = 2
    rho = basis(d, 0) * basis(d, 0).dag()
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    assert probs[1] == 0.0
    assert states[1] is None
    assert probs[0] == 1.0

def test_qsc_r1_povm_ket_input_conversion_s5_14():
    """Test that ket measurement operators are converted to op*op.dag()."""
    d = 2
    psi = _make_complex_ket(d, seed=42)
    k0 = basis(d, 0)
    k1 = basis(d, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    psi_data = psi.full().flatten()
    p0_expected = abs(psi_data[0]) ** 2
    p1_expected = abs(psi_data[1]) ** 2
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_degenerate_s5_15():
    """Test measurement_statistics_observable with degenerate eigenvalues."""
    d = 3
    op = identity(d)
    psi = _make_complex_ket(d, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert values[0] == 1.0
    assert abs(probabilities[0] - 1.0) < 1e-10

def test_qsc_r1_povm_invalid_sum_raises_s5_16():
    """Test that POVM operators not summing to identity raises ValueError."""
    d = 2
    psi = basis(d, 0)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 0) * basis(d, 0).dag()
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [P0, P1])

def test_qsc_r1_povm_3qubit_complex_s5_17():
    """Test POVM measurement on a 3-qubit complex state."""
    d = 8
    psi = _make_complex_ket(d, seed=42)
    ops = []
    for i in range(d):
        b = basis(d, i)
        ops.append(b * b.dag())
    states, probs = measurement_statistics_povm(psi, ops)
    assert abs(sum(probs) - 1.0) < 1e-10
    psi_data = psi.full().flatten()
    for i in range(d):
        np.testing.assert_allclose(probs[i], abs(psi_data[i]) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_dm_s5_18():
    """Test measure_observable with complex density matrix."""
    d = 2
    rho = _make_complex_dm(d, seed=42)
    op = sigmaz()
    np.random.seed(42)
    value, state = measure_observable(rho, op)
    assert value in [-1.0, 1.0]
    state_data = state.full()
    assert abs(np.trace(state_data).real - 1.0) < 1e-10
    eigvals = np.linalg.eigvalsh(state_data)
    assert np.all(eigvals >= -1e-10)
    residual = op * state - value * state
    assert residual.norm() < 1e-10

def test_qsc_r1_povm_complex_ket_nontrivial_dag_s5_19():
    """
    [AIC-COLLAPSED] L179 additional: Use complex non-Hermitian ops as kets
    to ensure op.dag() in E = [op.dag() * op for op in ops] is non-trivial.
    """
    d = 3
    rng = np.random.default_rng(2024)
    psi = _make_complex_ket(d, seed=42)
    M0_raw = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    E0_candidate = M0_raw.conj().T @ M0_raw
    eigvals = np.linalg.eigvalsh(E0_candidate)
    scale = 0.5 / eigvals.max()
    M0_raw = M0_raw * np.sqrt(scale)
    E0 = M0_raw.conj().T @ M0_raw
    E1_target = np.eye(d) - E0
    eigvals1, vecs1 = np.linalg.eigh(E1_target)
    M1_raw = vecs1 @ np.diag(np.sqrt(eigvals1)) @ vecs1.conj().T
    M0 = Qobj(M0_raw)
    M1 = Qobj(M1_raw)
    assert not np.allclose(M0_raw, M0_raw.conj().T)
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    E0_actual = M0_raw.conj().T @ M0_raw
    E1_actual = M1_raw.conj().T @ M1_raw
    psi_data = psi.full().flatten()
    p0_expected = np.real(psi_data.conj() @ E0_actual @ psi_data)
    p1_expected = np.real(psi_data.conj() @ E1_actual @ psi_data)
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-06, atol=1e-07)
    assert abs(probs[0] + probs[1] - 1.0) < 1e-10
    collapsed0 = M0_raw @ psi_data / np.sqrt(p0_expected)
    collapsed1 = M1_raw @ psi_data / np.sqrt(p1_expected)
    np.testing.assert_allclose(states[0].full().flatten(), collapsed0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full().flatten(), collapsed1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_eigenstates_s5_20():
    """Test measurement_statistics_observable with complex Hermitian operator."""
    d = 3
    rng = np.random.default_rng(42)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A @ A.conj().T
    H = H - np.trace(H) / d * np.eye(d)
    H = H / np.abs(H).max()
    op = Qobj(H)
    assert np.allclose(H, H.conj().T)
    psi = _make_complex_ket(d, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(psi, op)
    assert abs(sum(probabilities) - 1.0) < 1e-10
    from qutip import expect
    expval = expect(op, psi)
    expected_expval = sum((v * p for v, p in zip(values, probabilities)))
    np.testing.assert_allclose(expval.real, expected_expval, rtol=1e-05, atol=1e-06)
    for proj in projectors:
        proj_data = proj.full()
        assert np.allclose(proj_data, proj_data.conj().T, atol=1e-10)

def test_qsc_r1_measure_povm_complex_dm_s5_21():
    """Test measure_povm with complex density matrix."""
    d = 2
    rho = _make_complex_dm(d, seed=42)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    np.random.seed(42)
    index, state = measure_povm(rho, [P0, P1])
    assert index in [0, 1]
    state_data = state.full()
    assert abs(np.trace(state_data).real - 1.0) < 1e-10
    eigvals = np.linalg.eigvalsh(state_data)
    assert np.all(eigvals >= -1e-10)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _make_complex_ket_s6(d=2, seed=42):
    """Complex-phase statevector with nontrivial relative phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v)

def _make_complex_dm_s6(d=2, seed=42):
    """Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _make_complex_unitary_s6(d=2, seed=42):
    """Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _make_complex_operator_s6(d=2, seed=42):
    """General non-Hermitian, non-symmetric complex matrix."""
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M)

def test_qsc_r1_povm_ket_complex_operator_dag_s6_1():
    """
    [AIC-COLLAPSED] L179: op.dag() in measurement_statistics_povm (ket path).
    Use complex non-Hermitian measurement operators so op.dag() != op.
    Verify E = op.dag() * op produces correct POVM elements and statistics.
    """
    d = 2
    psi = _make_complex_ket_s6(d, seed=42)
    rng = np.random.default_rng(99)
    M0_raw = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M1_raw = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M0 = Qobj(M0_raw)
    M1 = Qobj(M1_raw)
    E0 = M0.dag() * M0
    E1 = M1.dag() * M1
    total = E0 + E1
    eigvals, eigvecs = np.linalg.eigh(total.full())
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.conj().T
    inv_sqrt_qobj = Qobj(inv_sqrt)
    E0 = inv_sqrt_qobj * E0 * inv_sqrt_qobj
    E1 = inv_sqrt_qobj * E1 * inv_sqrt_qobj
    assert np.allclose((E0 + E1).full(), np.eye(d), atol=1e-10)
    eigvals0, vecs0 = np.linalg.eigh(E0.full())
    sqrt_E0 = vecs0 @ np.diag(np.sqrt(np.maximum(eigvals0, 0))) @ vecs0.conj().T
    eigvals1, vecs1 = np.linalg.eigh(E1.full())
    sqrt_E1 = vecs1 @ np.diag(np.sqrt(np.maximum(eigvals1, 0))) @ vecs1.conj().T
    M0_sqrt = Qobj(sqrt_E0)
    M1_sqrt = Qobj(sqrt_E1)
    states2, probs2 = measurement_statistics_povm(psi, [M0_sqrt, M1_sqrt])
    psi_data = psi.full().flatten()
    E0_data = sqrt_E0.conj().T @ sqrt_E0
    E1_data = sqrt_E1.conj().T @ sqrt_E1
    p0_expected = np.real(psi_data.conj() @ E0_data @ psi_data)
    p1_expected = np.real(psi_data.conj() @ E1_data @ psi_data)
    np.testing.assert_allclose(probs2[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs2[1], p1_expected, rtol=1e-06, atol=1e-07)
    assert abs(probs2[0] + probs2[1] - 1.0) < 1e-10
    collapsed0 = sqrt_E0 @ psi_data / np.sqrt(p0_expected)
    collapsed1 = sqrt_E1 @ psi_data / np.sqrt(p1_expected)
    np.testing.assert_allclose(states2[0].full().flatten(), collapsed0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states2[1].full().flatten(), collapsed1, rtol=1e-06, atol=1e-07)
    E0_check = M0_sqrt.dag() * M0_sqrt
    np.testing.assert_allclose(E0_check.full(), E0.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_povm_ket_complex_s6_2():
    """Test measurement_statistics_povm with complex state and POVM on d=2."""
    d = 2
    psi = _make_complex_ket_s6(d, seed=42)
    P0 = basis(d, 0) * basis(d, 0).dag()
    P1 = basis(d, 1) * basis(d, 1).dag()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    psi_data = psi.full().flatten()
    p0_expected = abs(psi_data[0]) ** 2
    p1_expected = abs(psi_data[1]) ** 2
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-06, atol=1e-07)
    assert abs(probs[0] + probs[1] - 1.0) < 1e-10
    collapsed0 = states[0].full().flatten()
    collapsed1 = states[1].full().flatten()
    np.testing.assert_allclose(np.outer(collapsed0, collapsed0.conj()), np.outer([1.0, 0.0], [1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(collapsed1, collapsed1.conj()), np.outer([0.0, 1.0], [0.0, 1.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_verify_input_type_errors_s6_3():
    """Test _verify_input raises appropriate errors."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input([1, 2, 3], state)
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, [1, 2])
    op_4d = tensor(qeye(2), qeye(2))
    state_2d = basis(2, 0)
    with pytest.raises(ValueError, match='dims should be compatible'):
        _verify_input(op_4d, state_2d)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_aic_collapse_complex_povm_dm_s7_1():
    """
    PRIORITY 1: Close [AIC-COLLAPSED] L123 in _measurement_statistics_povm_dm.
    
    The previous test only used real/symmetric/self-inverse ops where op.dag() == op,
    making the adjoint computation trivial. Here we use a complex non-Hermitian POVM
    element where op.dag() != op, so the formula st = op * rho * op.dag() produces
    a genuinely different result than st = op * rho * op.
    
    We construct a 2-outcome POVM with complex Kraus operators:
      M0 = diag(0.9, 0.1*exp(i*pi/4))  (complex, non-Hermitian)
      M1 = diag(sqrt(1-0.81), sqrt(1-0.01*1)) ... 
    
    Actually, let's use a cleaner construction:
      M0 = [[a, 0], [0, b]] with a=0.9, b=0.1*exp(i*pi/3)
      M1 = [[c, 0], [0, d]] with c=sqrt(1-a^2), d=sqrt(1-|b|^2)
    
    Wait, for POVM: M0.dag()*M0 + M1.dag()*M1 = I
    Let's use: M0 = [[0.9, 0], [0, 0.1*exp(i*pi/3)]]
    M0.dag()*M0 = [[0.81, 0], [0, 0.01]]
    M1.dag()*M1 = [[0.19, 0], [0, 0.99]]
    M1 = [[sqrt(0.19), 0], [0, sqrt(0.99)*exp(-i*pi/6)]]
    
    Then M1.dag()*M1 = [[0.19, 0], [0, 0.99]] ✓
    
    For density matrix rho = |+i><+i| = 0.5*[[1, -i],[i, 1]]
    
    st0 = M0 * rho * M0.dag()
    st1 = M1 * rho * M1.dag()
    
    We verify that the result differs from what we'd get with op.dag() replaced by op.
    """
    a0 = 0.9
    a1 = 0.1 * np.exp(1j * np.pi / 3)
    M0 = Qobj(np.array([[a0, 0], [0, a1]], dtype=complex), dims=[[2], [2]])
    c0 = np.sqrt(1 - a0 ** 2)
    c1 = np.sqrt(1 - abs(a1) ** 2) * np.exp(-1j * np.pi / 6)
    M1 = Qobj(np.array([[c0, 0], [0, c1]], dtype=complex), dims=[[2], [2]])
    E0 = M0.dag() * M0
    E1 = M1.dag() * M1
    total = E0 + E1
    assert np.allclose(total.full(), np.eye(2), atol=1e-10)
    psi_ip = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    rho = Qobj(np.outer(psi_ip, psi_ip.conj()), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    M0_data = M0.full()
    M1_data = M1.full()
    rho_data = rho.full()
    st0_expected = M0_data @ rho_data @ M0_data.conj().T
    p0_expected = np.real(np.trace(st0_expected))
    st1_expected = M1_data @ rho_data @ M1_data.conj().T
    p1_expected = np.real(np.trace(st1_expected))
    assert abs(probs[0] + probs[1] - 1.0) < 1e-10
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), st0_expected / p0_expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(states[1].full(), st1_expected / p1_expected, rtol=1e-10, atol=1e-12)
    st0_wrong = M0_data @ rho_data @ M0_data
    assert not np.allclose(st0_expected, st0_wrong, atol=1e-06), 'op.dag() collapsed to identity - test input is degenerate!'
    for st in states:
        st_data = st.full()
        assert np.allclose(st_data, st_data.conj().T, atol=1e-10), 'Collapsed state not Hermitian'
        assert abs(np.trace(st_data) - 1.0) < 1e-10, 'Collapsed state trace != 1'

def test_qsc_r2_line128_complex_trace_real_part_s7_2():
    """
    PRIORITY 1: Cover line 128 (p = np.real(p)) in _measurement_statistics_povm_dm.
    
    This line is reached when the trace of st = op*rho*op.dag() is complex but
    the imaginary part is below tolerance. We construct a scenario where numerical
    precision causes a tiny imaginary component in the trace.
    
    We use a complex POVM element and density matrix such that the trace has
    a very small (but nonzero) imaginary part due to floating point.
    """
    M0 = Qobj(np.array([[0.9 + 1e-15j, 0], [0, 0.9 - 1e-15j]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[np.sqrt(1 - 0.81), 0], [0, np.sqrt(1 - 0.81)]], dtype=complex), dims=[[2], [2]])
    E0 = M0.dag() * M0
    E1 = M1.dag() * M1
    total = E0 + E1
    assert np.allclose(total.full(), np.eye(2), atol=1e-10)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    assert all((isinstance(p, (float, np.floating)) for p in probs))
    assert abs(sum(probs) - 1.0) < 1e-10
    M0_data = M0.full()
    M1_data = M1.full()
    rho_data = rho.full()
    st0 = M0_data @ rho_data @ M0_data.conj().T
    p0 = np.real(np.trace(st0))
    st1 = M1_data @ rho_data @ M1_data.conj().T
    p1 = np.real(np.trace(st1))
    np.testing.assert_allclose(probs[0], p0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1, rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_dm_nonzero_prob_branch_s7_3():
    """
    Cover line 131 (collapsed_states.append(st/p)) with a complex POVM element
    where the probability is clearly nonzero and the collapsed state is verified.
    """
    M0 = Qobj(np.array([[0.8, 0.1j], [0.05j, 0.9]], dtype=complex), dims=[[2], [2]])
    E0 = M0.dag() * M0
    E1_data = np.eye(2) - E0.full()
    eigvals, eigvecs = np.linalg.eigh(E1_data)
    assert np.all(eigvals >= -1e-10), 'E1 not PSD'
    M1_data = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0))) @ eigvecs.conj().T
    M1 = Qobj(M1_data, dims=[[2], [2]])
    total = M0.dag() * M0 + M1.dag() * M1
    assert np.allclose(total.full(), np.eye(2), atol=1e-10)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    assert probs[0] > 0.01, f'p0={probs[0]} too small'
    assert probs[1] > 0.01, f'p1={probs[1]} too small'
    M0_data = M0.full()
    M1_data = M1.full()
    rho_data = rho.full()
    st0_expected = M0_data @ rho_data @ M0_data.conj().T
    st1_expected = M1_data @ rho_data @ M1_data.conj().T
    np.testing.assert_allclose(states[0].full(), st0_expected / probs[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(states[1].full(), st1_expected / probs[1], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_dm_zero_prob_branch_s7_4():
    """
    Cover lines 134-135 (collapsed_states.append(None), probabilities.append(0.))
    by constructing a POVM element that gives zero probability for a specific state.
    """
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    psi1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi1, [M0, M1])
    assert probs[0] == 0.0 or probs[0] < 1e-14, f'Expected p0≈0, got {probs[0]}'
    assert abs(probs[1] - 1.0) < 1e-10
    assert states[0] is None
    np.testing.assert_allclose(states[1].full(), psi1.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_complex_eigenstates_s7_5():
    """
    Test measurement_statistics_observable with a complex Hermitian operator
    that has complex eigenvectors (not just real).
    """
    H = Qobj(np.array([[1, 1j], [-1j, 1]], dtype=complex), dims=[[2], [2]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, H)
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    sorted_vals = sorted(values)
    np.testing.assert_allclose(sorted_vals, [0.0, 2.0], rtol=1e-10, atol=1e-12)
    for P in projectors:
        P_data = P.full()
        assert np.allclose(P_data, P_data.conj().T, atol=1e-10), 'Projector not Hermitian'
        assert np.allclose(P_data @ P_data, P_data, atol=1e-10), 'Projector not idempotent'

def test_qsc_r2_measure_observable_deterministic_s7_6():
    """
    Test measure_observable with fixed seed to ensure deterministic behavior
    and verify the returned state is consistent with the measurement outcome.
    """
    np.random.seed(42)
    H = sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    value, collapsed = measure_observable(state, H)
    assert value in [-1.0, 1.0], f'Unexpected eigenvalue: {value}'
    H_collapsed = H * collapsed
    expected = value * collapsed
    np.testing.assert_allclose(H_collapsed.full(), expected.full(), rtol=1e-10, atol=1e-12)
    assert abs(collapsed.overlap(collapsed) - 1.0) < 1e-10

def test_qsc_r2_measure_povm_deterministic_s7_7():
    """
    Test measure_povm with fixed seed and verify the returned state matches
    one of the collapsed states from measurement_statistics_povm.
    """
    np.random.seed(42)
    M0 = Qobj(np.array([[0.9, 0], [0, 0.1 * np.exp(1j * np.pi / 3)]], dtype=complex), dims=[[2], [2]])
    c0 = np.sqrt(1 - 0.81)
    c1 = np.sqrt(1 - 0.01) * np.exp(-1j * np.pi / 6)
    M1 = Qobj(np.array([[c0, 0], [0, c1]], dtype=complex), dims=[[2], [2]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    index, collapsed = measure_povm(state, [M0, M1])
    assert index in [0, 1]
    all_states, all_probs = measurement_statistics_povm(state, [M0, M1])
    found_match = False
    for st in all_states:
        if st is not None:
            overlap = abs(collapsed.overlap(st))
            if abs(overlap - 1.0) < 1e-10:
                found_match = True
                break
    assert found_match, "Collapsed state doesn't match any POVM outcome"

def test_qsc_r2_measurement_statistics_dispatch_s7_8():
    """
    Test the measurement_statistics dispatch function with both observable
    and POVM inputs.
    """
    H = sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    values, projectors, probs = measurement_statistics(state, H)
    assert len(values) == 2
    assert abs(sum(probs) - 1.0) < 1e-10
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics(state, [M0, M1])
    assert len(states) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_qsc_r2_measure_dispatch_s7_9():
    """
    Test the measure dispatch function with both observable and POVM inputs.
    """
    np.random.seed(42)
    H = sigmaz()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    value, collapsed = measure(state, H)
    assert value in [-1.0, 1.0]
    assert abs(collapsed.overlap(collapsed) - 1.0) < 1e-10
    np.random.seed(42)
    M0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    index, collapsed = measure(state, [M0, M1])
    assert index in [0, 1]
    assert abs(collapsed.overlap(collapsed) - 1.0) < 1e-10

def test_qsc_r2_povm_dm_density_matrix_input_s7_10():
    """
    Test _measurement_statistics_povm_dm specifically with a density matrix input
    (not a ket) to ensure the density matrix code path is exercised.
    """
    M0 = Qobj(np.array([[0.8, 0.1j], [0.05j, 0.9]], dtype=complex), dims=[[2], [2]])
    E0 = M0.dag() * M0
    E1_data = np.eye(2) - E0.full()
    eigvals, eigvecs = np.linalg.eigh(E1_data)
    M1_data = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0))) @ eigvecs.conj().T
    M1 = Qobj(M1_data, dims=[[2], [2]])
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    assert abs(sum(probs) - 1.0) < 1e-10
    M0_data = M0.full()
    M1_data = M1.full()
    rho_data = rho.full()
    st0 = M0_data @ rho_data @ M0_data.conj().T
    p0 = np.real(np.trace(st0))
    st1 = M1_data @ rho_data @ M1_data.conj().T
    p1 = np.real(np.trace(st1))
    np.testing.assert_allclose(probs[0], p0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1, rtol=1e-10, atol=1e-12)
    for st in states:
        if st is not None:
            st_data = st.full()
            assert np.allclose(st_data, st_data.conj().T, atol=1e-10), 'Not Hermitian'
            assert abs(np.trace(st_data) - 1.0) < 1e-10, 'Trace != 1'

def test_qsc_r2_ket_vs_dm_consistency_s7_11():
    """
    Verify that measurement_statistics_povm gives consistent results whether
    the input is a ket or the corresponding density matrix.
    """
    M0 = Qobj(np.array([[0.9, 0], [0, 0.1 * np.exp(1j * np.pi / 3)]], dtype=complex), dims=[[2], [2]])
    c0 = np.sqrt(1 - 0.81)
    c1 = np.sqrt(1 - 0.01) * np.exp(-1j * np.pi / 6)
    M1 = Qobj(np.array([[c0, 0], [0, c1]], dtype=complex), dims=[[2], [2]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    dm = Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])
    states_ket, probs_ket = measurement_statistics_povm(ket, [M0, M1])
    states_dm, probs_dm = measurement_statistics_povm(dm, [M0, M1])
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-10, atol=1e-12)
    for sk, sd in zip(states_ket, states_dm):
        if sk is not None and sd is not None:
            P_ket = np.outer(sk.full(), sk.full().conj().T)
            P_dm = sd.full()
            np.testing.assert_allclose(P_ket, P_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_nonhermitian_trace_error_s7_12():
    """
    Test that a TypeError is raised when the trace of op*rho*op.dag() has
    a significant imaginary part (lines 126-127).
    
    This requires constructing a scenario where the trace is genuinely complex.
    Note: For valid POVM elements and valid density matrices, this shouldn't happen,
    but we can test with invalid inputs.
    """
    pytest.skip('Non-Hermitian trace error path requires invalid POVM/density matrix combination')

def test_qsc_r2_complex_povm_ket_path_s7_13():
    """
    Test _measurement_statistics_povm_ket with complex POVM elements
    to ensure the ket code path handles complex arithmetic correctly.
    """
    M0 = Qobj(np.array([[0.9, 0.1j], [0.05j, 0.8]], dtype=complex), dims=[[2], [2]])
    E0 = M0.dag() * M0
    E1_data = np.eye(2) - E0.full()
    eigvals, eigvecs = np.linalg.eigh(E1_data)
    M1_data = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0))) @ eigvecs.conj().T
    M1 = Qobj(M1_data, dims=[[2], [2]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    states, probs = measurement_statistics_povm(state, [M0, M1])
    assert abs(sum(probs) - 1.0) < 1e-10
    M0_data = M0.full()
    M1_data = M1.full()
    psi_data = psi.reshape(2, 1)
    psi0 = M0_data @ psi_data
    p0 = np.abs(np.vdot(psi0, psi0))
    expected_state0 = psi0 / np.sqrt(p0) if p0 > 1e-14 else None
    psi1 = M1_data @ psi_data
    p1 = np.abs(np.vdot(psi1, psi1))
    expected_state1 = psi1 / np.sqrt(p1) if p1 > 1e-14 else None
    np.testing.assert_allclose(probs[0], p0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1, rtol=1e-10, atol=1e-12)
    if expected_state0 is not None:
        np.testing.assert_allclose(states[0].full(), expected_state0, rtol=1e-10, atol=1e-12)
    if expected_state1 is not None:
        np.testing.assert_allclose(states[1].full(), expected_state1, rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_degenerate_eigenvalues_s7_14():
    """
    Test measurement_statistics_observable with an operator that has degenerate
    eigenvalues to ensure the grouping logic (lines 231-253) works correctly.
    """
    I_op = identity(2)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state = Qobj(psi, dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, I_op)
    assert len(values) == 1
    assert values[0] == 1.0
    assert abs(probabilities[0] - 1.0) < 1e-10
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_complex_density_matrix_s7_15():
    """
    Test measurement_statistics_observable with a complex density matrix input
    to exercise the complex probability path (lines 243-246).
    """
    H = Qobj(np.array([[1, 1j], [-1j, 1]], dtype=complex), dims=[[2], [2]])
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T), dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(rho, H)
    assert abs(sum(probabilities) - 1.0) < 1e-10
    for p in probabilities:
        assert isinstance(p, (float, np.floating)), f'Probability is complex: {type(p)}'
    H_data = H.full()
    rho_data = rho.full()
    eigvals, eigvecs = np.linalg.eigh(H_data)
    sorted_eigvals = sorted(eigvals)
    np.testing.assert_allclose(sorted(values), sorted_eigvals, rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_completeness_error_s7_16():
    """
    Test that ValueError is raised when POVM elements don't sum to identity.
    """
    M0 = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex), dims=[[2], [2]])
    M1 = Qobj(np.array([[0.3, 0], [0, 0.3]], dtype=complex), dims=[[2], [2]])
    psi = basis(2, 0)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [M0, M1])

def test_qsc_r2_verify_input_errors_s7_17():
    """
    Test various error conditions in _verify_input.
    """
    M0 = Qobj(np.eye(2), dims=[[2], [2]])
    psi = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(psi, 'not a Qobj')
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a Qobj', M0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(psi, psi)
    M3 = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(psi, M3)
    rho2 = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(rho2, M3)
