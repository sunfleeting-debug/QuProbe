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

def _make_complex_oper(d=2, seed=42):
    """[I4] General non-Hermitian, non-symmetric complex matrix."""
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def _make_complex_unitary(d=2, seed=42):
    """[I3] Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _make_hermitian_oper(d=2, seed=42):
    """Hermitian operator with complex off-diagonals (valid observable)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_r1_povm_ket_real_povm_elements_s5_1():
    """
    Test measurement_statistics_povm with ket input and real POVM elements
    (projectors). Verify probabilities and collapsed states against first principles.
    """
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(psi, [P0, P1])
    psi_data = psi.full().flatten()
    p0_ref = abs(psi_data[0]) ** 2
    p1_ref = abs(psi_data[1]) ** 2
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    for cs in collapsed_states:
        if cs is not None:
            np.testing.assert_allclose(cs.norm() ** 2, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_ket_input_as_kets_s5_2():
    """
    Test measurement_statistics_povm when ops are passed as kets (L173-174 path).
    When all ops are kets, they are converted to |op><op| before processing.
    """
    d = 2
    k0 = Qobj(np.array([1, 0], dtype=complex))
    k1 = Qobj(np.array([0, 1], dtype=complex))
    psi = Qobj(np.array([0.7 + 0.1j, 0.3 - 0.2j], dtype=complex))
    psi = psi / psi.norm()
    collapsed_states, probabilities = measurement_statistics_povm(psi, [k0, k1])
    psi_data = psi.full().flatten()
    p0_ref = abs(psi_data[0]) ** 2
    p1_ref = abs(psi_data[1]) ** 2
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_complex_hermitian_dm_s5_3():
    """
    Test measurement_statistics_observable with a complex density matrix.
    """
    d = 2
    H = _make_hermitian_oper(d=2, seed=55)
    rho = _make_complex_dm(d=2, seed=55)
    values, projectors, probabilities = measurement_statistics_observable(rho, H)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(values, probabilities)))
    exp_val_ref = (H * rho).tr().real
    np.testing.assert_allclose(exp_val, exp_val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_eigenvalues_s5_4():
    """
    Test measurement_statistics_observable with degenerate eigenvalues.
    Identity operator has all eigenvalues = 1, so should produce one group.
    """
    d = 2
    I_op = identity(d)
    psi = _make_complex_ket(d=2, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(psi, I_op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_deterministic_s5_5():
    """
    Test measure_observable with a non-degenerate observable on a known state.
    With fixed seed, verify the result is consistent.
    """
    np.random.seed(42)
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex))
    value, state = measure_observable(psi, sigmaz())
    np.testing.assert_allclose(value, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(state.full(), state.full().conj().T), np.outer(np.array([1, 0]), np.array([1, 0])), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_complex_state_s5_6():
    """
    Test measure_observable with a complex superposition state.
    """
    np.random.seed(42)
    d = 2
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    value, state = measure_observable(psi, sigmaz())
    assert value in [1.0, -1.0]
    sz = sigmaz()
    projected = sz * state - value * state
    np.testing.assert_allclose(projected.norm(), 0.0, atol=1e-07)

def test_qsc_r1_measure_observable_dm_s5_7():
    """
    Test measure_observable with a density matrix input.
    """
    np.random.seed(42)
    d = 2
    rho = Qobj(np.array([[0.7, 0.1 + 0.1j], [0.1 - 0.1j, 0.3]], dtype=complex))
    value, state = measure_observable(rho, sigmaz())
    assert value in [1.0, -1.0]
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.full(), state.full().conj().T, atol=1e-07)

def test_qsc_r1_measure_povm_dm_s5_8():
    """
    Test measure_povm with a density matrix input.
    """
    np.random.seed(42)
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    rho = _make_complex_dm(d=2, seed=42)
    index, state = measure_povm(rho, [P0, P1])
    assert index in [0, 1]
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.full(), state.full().conj().T, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_observable_s5_9():
    """
    Test measurement_statistics dispatches to observable path when ops is a Qobj.
    """
    d = 2
    psi = _make_complex_ket(d=2, seed=42)
    H = _make_hermitian_oper(d=2, seed=42)
    values, projectors, probabilities = measurement_statistics(psi, H)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_povm_s5_10():
    """
    Test measurement_statistics dispatches to POVM path when ops is a list.
    """
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    psi = _make_complex_ket(d=2, seed=42)
    result = measurement_statistics(psi, [P0, P1])
    assert len(result) == 2
    collapsed_states, probabilities = result
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_dispatch_observable_s5_11():
    """
    Test measure dispatches to measure_observable when ops is a Qobj.
    """
    np.random.seed(42)
    d = 2
    psi = Qobj(np.array([1, 0], dtype=complex))
    value, state = measure(psi, sigmaz())
    assert value in [1.0, -1.0]
    np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_dispatch_povm_s5_12():
    """
    Test measure dispatches to measure_povm when ops is a list.
    """
    np.random.seed(42)
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    psi = Qobj(np.array([0.6, 0.8], dtype=complex))
    index, state = measure(psi, [P0, P1])
    assert index in [0, 1]
    np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_verify_input_type_errors_s5_13():
    """Test _verify_input raises appropriate errors for invalid inputs."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(2, 0)
    with pytest.raises(TypeError):
        _verify_input('not_a_qobj', state)
    with pytest.raises(TypeError):
        _verify_input(op, 'not_a_qobj')
    with pytest.raises(ValueError):
        _verify_input(basis(2, 0), state)
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError):
        _verify_input(op, bra)

def test_qsc_r1_verify_input_dims_mismatch_ket_s5_14():
    """Test _verify_input raises ValueError for dimension mismatch with ket."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='dims should be compatible'):
        _verify_input(op, state)

def test_qsc_r1_verify_input_dims_mismatch_dm_s5_15():
    """Test _verify_input raises ValueError for dimension mismatch with density matrix."""
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = qeye(3)
    with pytest.raises(ValueError, match='dims should match'):
        _verify_input(op, state)

def test_qsc_r1_povm_sum_not_identity_s5_16():
    """Test that measurement_statistics_povm raises ValueError when ops don't sum to I."""
    d = 2
    P0 = Qobj(np.array([[0.5, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 0.3]], dtype=float), dims=[[d], [d]])
    psi = basis(2, 0)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, [P0, P1])

def test_qsc_r1_povm_zero_probability_ket_s5_17():
    """Test POVM measurement where one outcome has zero probability."""
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    psi = Qobj(np.array([1, 0], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(psi, [P0, P1])
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], 0.0, atol=1e-10)
    assert collapsed_states[1] is None

def test_qsc_r1_povm_zero_probability_dm_s5_18():
    """Test POVM measurement with density matrix where one outcome has zero probability."""
    d = 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(rho, [P0, P1])
    np.testing.assert_allclose(probabilities[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], 0.0, atol=1e-10)
    assert collapsed_states[1] is None

def test_qsc_r1_observable_expectation_consistency_s5_19():
    """
    Verify that the expectation value computed from measurement_statistics_observable
    matches the direct expectation value calculation.
    """
    d = 2
    H = _make_hermitian_oper(d=2, seed=42)
    rho = _make_complex_dm(d=2, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(rho, H)
    exp_from_stats = sum((v * p for v, p in zip(values, probabilities)))
    exp_direct = (H * rho).tr().real
    np.testing.assert_allclose(exp_from_stats, exp_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_post_measurement_projector_s5_20():
    """
    After measure_observable, the post-measurement state should be an eigenstate
    of the measured observable (projected onto the measured eigenspace).
    """
    np.random.seed(42)
    d = 2
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex))
    value, state = measure_observable(psi, sigmax())
    projected = sigmax() * state - value * state
    np.testing.assert_allclose(projected.norm(), 0.0, atol=1e-07)

def test_qsc_r1_povm_custom_tol_s5_21():
    """
    Test measurement_statistics_povm with a custom tolerance that causes
    a small-probability outcome to be treated as zero.
    """
    d = 2
    P0 = Qobj(np.array([[1.0, 0], [0, 0]], dtype=float), dims=[[d], [d]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=float), dims=[[d], [d]])
    eps = 1e-06
    psi = Qobj(np.array([eps, np.sqrt(1 - eps ** 2)], dtype=complex))
    collapsed_states, probabilities = measurement_statistics_povm(psi, [P0, P1], tol=0.0001)
    np.testing.assert_allclose(probabilities[0], 0.0, atol=1e-10)
    assert collapsed_states[0] is None
    np.testing.assert_allclose(probabilities[1], 1.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import sqrtm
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

def _sqrt_psd(M):
    """Compute matrix square root of a PSD matrix using scipy."""
    data = M.full() if isinstance(M, Qobj) else M
    sqrt_data = sqrtm(data)
    sqrt_data = np.real_if_close(sqrt_data)
    return Qobj(sqrt_data, dims=[[data.shape[0]], [data.shape[0]]])

def _make_povm_pair(M0, d=2):
    """Given M0, construct M1 such that M0†M0 + M1†M1 = I."""
    E0 = M0.dag() * M0
    E1 = identity(d) - E0
    M1 = _sqrt_psd(E1)
    return M1

def test_qsc_r1_povm_dm_complex_nonhermitian_ops_s6_1():
    """
    [AIC-COLLAPSED L123] Exercise op.dag() on complex non-Hermitian operators
    where op.dag() != op (dag is NOT identity). Verify that the POVM statistics
    for a density matrix input produce correct probabilities and collapsed states
    computed via op * rho * op.dag().
    """
    d = 2
    M0 = Qobj(np.array([[0.5 + 0.3j, 0.1], [0.0, 0.5 - 0.3j]], dtype=complex), dims=[[d], [d]])
    M1 = _make_povm_pair(M0, d)
    E_sum = M0.dag() * M0 + M1.dag() * M1
    np.testing.assert_allclose(E_sum.full(), np.eye(d), atol=1e-10)
    rho = _make_complex_dm_s6(d=2, seed=42)
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    rho_data = rho.full()
    M0_data = M0.full()
    M1_data = M1.full()
    p0_expected = np.trace(M0_data @ rho_data @ M0_data.conj().T).real
    p1_expected = np.trace(M1_data @ rho_data @ M1_data.conj().T).real
    np.testing.assert_allclose(probabilities[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (M, p) in enumerate(zip([M0, M1], probabilities)):
        if p > 1e-10:
            st_expected = M * rho * M.dag()
            st_expected = st_expected / p
            np.testing.assert_allclose(collapsed_states[i].full(), st_expected.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_complex_ops_dag_distinguishing_s6_2():
    """
    [AIC-COLLAPSED L123] Use operators where op.dag() is strictly different from op
    (complex entries, non-symmetric). Verify that the result differs from what
    would be obtained if op.dag() were replaced by op (i.e., op*op instead of op*op.dag()).
    """
    d = 2
    M0 = Qobj(np.array([[0.7 + 0.2j, 0.1 + 0.1j], [0.05, 0.3 - 0.1j]], dtype=complex), dims=[[d], [d]])
    assert not np.allclose(M0.full(), M0.full().conj().T)
    M1 = _make_povm_pair(M0, d)
    E_total = M0.dag() * M0 + M1.dag() * M1
    np.testing.assert_allclose(E_total.full(), np.eye(d), atol=1e-10)
    rho = _make_complex_dm_s6(d=2, seed=99)
    collapsed_states, probabilities = measurement_statistics_povm(rho, [M0, M1])
    rho_data = rho.full()
    M0_data = M0.full()
    M1_data = M1.full()
    p0_ref = np.trace(M0_data @ rho_data @ M0_data.conj().T).real
    p1_ref = np.trace(M1_data @ rho_data @ M1_data.conj().T).real
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    p0_wrong = np.trace(M0_data @ rho_data @ M0_data).real
    assert abs(p0_ref - p0_wrong) > 1e-06 or np.allclose(M0_data, M0_data.conj().T)

def test_qsc_r1_povm_ket_complex_ops_dag_distinguishing_s6_3():
    """
    [AIC-COLLAPSED L179] Exercise op.dag() * op in measurement_statistics_povm
    with complex non-Hermitian operators on a ket state. The dag() must produce
    a genuinely different result than identity.
    """
    d = 2
    M0 = Qobj(np.array([[0.6 + 0.3j, 0.2 - 0.1j], [0.1 + 0.05j, 0.4 - 0.2j]], dtype=complex), dims=[[d], [d]])
    M1 = _make_povm_pair(M0, d)
    E_total = M0.dag() * M0 + M1.dag() * M1
    np.testing.assert_allclose(E_total.full(), np.eye(d), atol=1e-10)
    psi = _make_complex_ket_s6(d=2, seed=42)
    collapsed_states, probabilities = measurement_statistics_povm(psi, [M0, M1])
    psi_data = psi.full().flatten()
    M0_data = M0.full()
    M1_data = M1.full()
    M0_psi = M0_data @ psi_data
    M1_psi = M1_data @ psi_data
    p0_ref = np.vdot(M0_psi, M0_psi).real
    p1_ref = np.vdot(M1_psi, M1_psi).real
    np.testing.assert_allclose(probabilities[0], p0_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probabilities[1], p1_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for i, (M_data, p) in enumerate(zip([M0_data, M1_data], probabilities)):
        if p > 1e-10:
            M_psi = M_data @ psi_data
            expected_state = M_psi / np.sqrt(p)
            np.testing.assert_allclose(collapsed_states[i].full().flatten(), expected_state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_complex_hermitian_ket_s6_4():
    """
    Test measurement_statistics_observable with a complex Hermitian operator
    and complex ket state. Verify eigenvalues, projectors, and probabilities.
    """
    d = 2
    H = Qobj(np.array([[1.5, 0.3 + 0.4j], [0.3 - 0.4j, 2.5]], dtype=complex), dims=[[d], [d]])
    psi = _make_complex_ket_s6(d=2, seed=42)
    values, projectors, probabilities = measurement_statistics_observable(psi, H)
    H_data = H.full()
    eigvals = np.linalg.eigvalsh(H_data)
    eigvals_sorted = np.sort(eigvals.real)
    np.testing.assert_allclose(sum(probabilities), 1.0, rtol=1e-06, atol=1e-07)
    for p in probabilities:
        assert p >= -1e-10
    for v in values:
        assert np.min(np.abs(eigvals_sorted - v)) < 1e-10
    eigvals_full, eigvecs_full = np.linalg.eigh(H_data)
    psi_data = psi.full().flatten()
    for i in range(d):
        P_i = np.outer(eigvecs_full[:, i], eigvecs_full[:, i].conj())
        p_expected = np.vdot(psi_data, P_i @ psi_data).real
        np.testing.assert_allclose(probabilities[i], p_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_complex_ops_s6_5():
    """
    Test measure_povm with complex non-Hermitian Kraus operators.
    """
    d = 2
    M0 = Qobj(np.array([[0.8, 0.1j], [0.05j, 0.6]], dtype=complex), dims=[[d], [d]])
    M1 = _make_povm_pair(M0, d)
    psi = _make_complex_ket_s6(d=2, seed=42)
    index, state = measure_povm(psi, [M0, M1])
    assert index in [0, 1]
    np.testing.assert_allclose(state.norm() ** 2, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_povm_dm_line128_complex_trace_s7_1():
    """Target line 128: p = np.real(p) when trace is complex but imaginary part <= tol.
    Construct a scenario where op * rho * op.dag() has a trace with tiny imaginary part
    due to floating point, forcing the code through line 128."""
    rho_data = np.array([[0.5 + 1e-15j, 0.3], [0.3, 0.5 - 1e-15j]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(rho, ops, tol=1e-10)
    assert abs(sum(probs) - 1.0) < 1e-06
    assert all((p >= 0 for p in probs))

def test_qsc_r2_povm_dm_nonhermitian_raises_s7_2():
    """Test that a non-Hermitian density matrix with significant imaginary trace raises TypeError."""
    rho_data = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    rho_nonherm = Qobj(np.array([[0.5 + 0.3j, 0.0], [0.0, 0.5 - 0.3j]], dtype=complex), dims=[[2], [2]])
    rho_nonherm = Qobj(np.array([[0.5, 0.5 + 0.3j], [0.0, 0.5]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    rho_nh = Qobj(np.array([[0.5, 0.3 + 0.2j], [0.1, 0.5]], dtype=complex), dims=[[2], [2]])
    rho_complex_diag = Qobj(np.array([[0.5 + 0.1j, 0.2], [0.3, 0.5 - 0.1j]], dtype=complex), dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho_complex_diag, ops)

def test_qsc_r2_povm_ket_zero_probability_s7_3():
    """Test that zero-probability outcomes return None state and 0 probability."""
    state = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None
    assert states[0] is not None

def test_qsc_r2_observable_complex_eigenstates_s7_4():
    """Test measurement_statistics_observable with a complex observable [I3]."""
    obs = sigmay()
    state = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, obs)
    assert sorted(values) == [-1.0, 1.0]
    np.testing.assert_allclose(sorted(probabilities), [0.5, 0.5], rtol=1e-06, atol=1e-07)
    assert abs(sum(probabilities) - 1.0) < 1e-10

def test_qsc_r2_observable_degenerate_eigenvalues_s7_5():
    """Test measurement_statistics_observable with degenerate eigenvalues."""
    obs = qeye(2)
    state = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 4)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, obs)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-10)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_observable_deterministic_s7_6():
    """Test measure_observable returns valid eigenvalue and collapsed state."""
    obs = sigmaz()
    state = Qobj(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    np.random.seed(42)
    eigenvalue, collapsed = measure_observable(state, obs)
    assert eigenvalue in [1.0, -1.0]
    assert abs(collapsed.norm() - 1.0) < 1e-10
    result = obs * collapsed - eigenvalue * collapsed
    assert result.norm() < 1e-10

def test_qsc_r2_measure_povm_deterministic_s7_7():
    """Test measure_povm returns valid index and collapsed state."""
    state = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    np.random.seed(42)
    index, collapsed = measure_povm(state, ops)
    assert index in [0, 1]
    assert collapsed is not None
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_qsc_r2_measurement_statistics_dispatch_observable_s7_8():
    """Test measurement_statistics dispatches correctly for observable (Qobj)."""
    obs = sigmaz()
    state = Qobj(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics(state, obs)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10

def test_qsc_r2_measurement_statistics_dispatch_povm_s7_9():
    """Test measurement_statistics dispatches correctly for POVM (list)."""
    state = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    states, probs = measurement_statistics(state, ops)
    assert len(states) == 2
    assert len(probs) == 2
    assert abs(sum(probs) - 1.0) < 1e-10

def test_qsc_r2_measure_dispatch_observable_s7_10():
    """Test measure dispatches correctly for observable (Qobj)."""
    obs = sigmaz()
    state = Qobj(np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    np.random.seed(42)
    eigenvalue, collapsed = measure(state, obs)
    assert eigenvalue in [1.0, -1.0]
    assert abs(collapsed.norm() - 1.0) < 1e-10

def test_qsc_r2_measure_dispatch_povm_s7_11():
    """Test measure dispatches correctly for POVM (list)."""
    state = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    np.random.seed(42)
    index, collapsed = measure(state, ops)
    assert index in [0, 1]
    assert collapsed is not None

def test_qsc_r2_povm_ket_3qubit_entangled_s7_12():
    """Test measurement_statistics_povm with 3-qubit entangled state [I1]."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[7] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    state = Qobj(psi.reshape(8, 1), dims=[[2, 2, 2], [1]])
    P0_data = np.kron(np.array([[1, 0], [0, 0]], dtype=complex), np.eye(4))
    P1_data = np.kron(np.array([[0, 0], [0, 1]], dtype=complex), np.eye(4))
    P0 = Qobj(P0_data, dims=[[2, 2, 2], [2, 2, 2]])
    P1 = Qobj(P1_data, dims=[[2, 2, 2], [2, 2, 2]])
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probs[0], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_3qubit_complex_s7_13():
    """Test measurement_statistics_observable with 3-qubit complex observable."""
    rng = np.random.default_rng(42)
    d = 8
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = A + A.conj().T
    H = Qobj(H_data, dims=[[2, 2, 2], [2, 2, 2]])
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1), dims=[[2, 2, 2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, H)
    assert abs(sum(probabilities) - 1.0) < 1e-10
    exp_val = sum((v * p for v, p in zip(values, probabilities)))
    exp_val_direct = np.real(np.vdot(psi, H_data @ psi))
    np.testing.assert_allclose(exp_val, exp_val_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_non_hermitian_ops_s7_14():
    """Test measurement_statistics_povm with non-Hermitian Kraus-like operators [I4].
    The function converts kets to projectors, but for operators it uses op.dag()*op."""
    ket0 = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    ket1 = Qobj(np.array([[0], [1]], dtype=complex), dims=[[2], [1]])
    state = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    ops_as_kets = [ket0, ket1]
    states, probs = measurement_statistics_povm(state, ops_as_kets)
    p0_expected = abs(state.full()[0, 0]) ** 2
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 1 - p0_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_sum_not_identity_raises_s7_15():
    """Test that POVM elements not summing to identity raises ValueError."""
    state = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_qsc_r2_verify_input_type_errors_s7_16():
    """Test _verify_input raises appropriate errors for invalid inputs."""
    state = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, 'not a Qobj')
    obs = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a Qobj', obs)
    ket_op = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    with pytest.raises(ValueError, match='op must be all operators'):
        measurement_statistics_observable(state, ket_op)
    bra = Qobj(np.array([[1, 0]], dtype=complex), dims=[[1], [2]])
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, obs)

def test_qsc_r2_verify_input_dims_mismatch_ket_s7_17():
    """Test dimension mismatch error for ket state."""
    obs = qeye(2)
    state_wrong_dims = Qobj(np.array([[1], [0], [0]], dtype=complex), dims=[[3], [1]])
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(state_wrong_dims, obs)

def test_qsc_r2_verify_input_dims_mismatch_dm_s7_18():
    """Test dimension mismatch error for density matrix state."""
    obs = qeye(2)
    rho_wrong = Qobj(np.eye(3, dtype=complex) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(rho_wrong, obs)

def test_qsc_r2_observable_density_matrix_input_s7_19():
    """Test measurement_statistics_observable with density matrix input."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_data, dims=[[2], [2]])
    obs = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(rho, obs)
    assert abs(sum(probabilities) - 1.0) < 1e-10
    assert sorted(values) == [-1.0, 1.0]
    P_plus = np.array([[1, 0], [0, 0]], dtype=complex)
    P_minus = np.array([[0, 0], [0, 1]], dtype=complex)
    p_plus_expected = np.real(np.trace(P_plus @ rho_data))
    p_minus_expected = np.real(np.trace(P_minus @ rho_data))
    for v, p in zip(values, probabilities):
        if v == 1.0:
            np.testing.assert_allclose(p, p_plus_expected, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(p, p_minus_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_partial_probability_s7_20():
    """Test _measurement_statistics_povm_dm where some outcomes have zero probability."""
    rho_data = np.array([[1, 0], [0, 0]], dtype=complex)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None
    assert states[0] is not None
    assert abs(states[0].tr() - 1.0) < 1e-10

def test_qsc_r2_observable_expectation_consistency_s7_21():
    """Test that measurement_statistics_observable gives consistent expectation values [O1]."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_data = A + A.conj().T
    H = Qobj(H_data, dims=[[3], [3]])
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(d, 1), dims=[[3], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, H)
    exp_from_stats = sum((v * p for v, p in zip(values, probabilities)))
    exp_direct = np.real(np.vdot(psi, H_data @ psi))
    np.testing.assert_allclose(exp_from_stats, exp_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_complex_mixed_4d_s7_22():
    """Test _measurement_statistics_povm_dm with 4-dimensional complex mixed state [I2]."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_data, dims=[[2, 2], [2, 2]])
    ops = []
    for i in range(4):
        P = np.zeros((4, 4), dtype=complex)
        P[i, i] = 1.0
        ops.append(Qobj(P, dims=[[2, 2], [2, 2]]))
    states, probs = measurement_statistics_povm(rho, ops)
    for i in range(4):
        np.testing.assert_allclose(probs[i], np.real(rho_data[i, i]), rtol=1e-06, atol=1e-07)
    assert abs(sum(probs) - 1.0) < 1e-10
    for i in range(4):
        if probs[i] > 1e-10:
            expected = np.zeros((4, 4), dtype=complex)
            expected[i, i] = 1.0
            np.testing.assert_allclose(states[i].full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_povm_probability_distribution_s7_23():
    """Test that measure_povm samples according to correct probability distribution [O4]."""
    state = Qobj(np.array([0.9, 0.1 * np.exp(1j * 0.5)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    state = state / state.norm()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    np.random.seed(42)
    n_trials = 1000
    counts = [0, 0]
    for _ in range(n_trials):
        idx, _ = measure_povm(state, ops)
        counts[idx] += 1
    freq = [c / n_trials for c in counts]
    p_expected = [abs(state.full()[0, 0]) ** 2, abs(state.full()[1, 0]) ** 2]
    for i in range(2):
        assert abs(freq[i] - p_expected[i]) < 0.05

def test_qsc_r2_observable_non_degenerate_complex_s7_24():
    """Test measurement_statistics_observable with non-degenerate complex eigenvalues."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    H_data = U @ np.diag([1.0, -1.0]) @ U.conj().T
    H = Qobj(H_data, dims=[[2], [2]])
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    values, projectors, probabilities = measurement_statistics_observable(state, H)
    assert len(values) == 2
    assert abs(sum(probabilities) - 1.0) < 1e-10
    exp_from_stats = sum((v * p for v, p in zip(values, probabilities)))
    exp_direct = np.real(np.vdot(psi, H_data @ psi))
    np.testing.assert_allclose(exp_from_stats, exp_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_full_workflow_complex_2qubit_s7_25():
    """End-to-end test with 2-qubit complex state and observable [I1+I6]."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 0.6
    psi[3] = 0.8 * np.exp(1j * np.pi / 4)
    state = Qobj(psi.reshape(4, 1), dims=[[2, 2], [1]])
    obs = tensor(sigmaz(), sigmaz())
    values, projectors, probabilities = measurement_statistics_observable(state, obs)
    total_p1 = sum((p for v, p in zip(values, probabilities) if v == 1.0))
    total_pm1 = sum((p for v, p in zip(values, probabilities) if v == -1.0))
    np.testing.assert_allclose(total_p1, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(total_pm1, 0.0, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, tensor, identity, qeye
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_povm_dm_complex_mixed_state_s8_1():
    """Exercise measurement_statistics_povm with a complex mixed density matrix.
    Verifies probabilities sum to 1, collapsed states are valid density matrices,
    and results match first-principles calculation."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_data, dims=[[2], [2]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(rho, ops)
    assert abs(sum(probs) - 1.0) < 1e-10
    p0_data = np.array(P0.full())
    p1_data = np.array(P1.full())
    p0_expected = np.real(np.trace(p0_data @ rho_data @ p0_data.conj().T))
    p1_expected = np.real(np.trace(p1_data @ rho_data @ p1_data.conj().T))
    np.testing.assert_allclose(probs[0], p0_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], p1_expected, rtol=1e-06, atol=1e-07)
    for i, st in enumerate(states):
        if probs[i] > 1e-10:
            assert abs(st.tr() - 1.0) < 1e-10
            st_data = np.array(st.full())
            eigvals = np.linalg.eigvalsh(st_data)
            assert np.all(eigvals.real >= -1e-10)

def test_qsc_r2_measure_observable_density_matrix_s8_2():
    """Test measure_observable with density matrix input."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho_data = A @ A.conj().T / np.trace(A @ A.conj().T)
    rho = Qobj(rho_data, dims=[[2], [2]])
    obs = sigmaz()
    np.random.seed(42)
    eigenvalue, collapsed = measure_observable(rho, obs)
    assert eigenvalue in [1.0, -1.0]
    assert abs(collapsed.tr() - 1.0) < 1e-10
    collapsed_data = np.array(collapsed.full())
    eigvals = np.linalg.eigvalsh(collapsed_data)
    assert np.all(eigvals.real >= -1e-10)

def test_qsc_r2_povm_complex_unitary_basis_change_s8_3():
    """Test POVM measurement consistency under unitary basis change."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(2, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    ops = [P0, P1]
    _, probs_orig = measurement_statistics_povm(state, ops)
    U_data = U
    state_rotated = Qobj(U_data @ psi.reshape(2, 1), dims=[[2], [1]])
    P0_data = np.array(P0.full())
    P1_data = np.array(P1.full())
    P0_rot = Qobj(U_data @ P0_data @ U_data.conj().T, dims=[[2], [2]])
    P1_rot = Qobj(U_data @ P1_data @ U_data.conj().T, dims=[[2], [2]])
    ops_rot = [P0_rot, P1_rot]
    _, probs_rot = measurement_statistics_povm(state_rotated, ops_rot)
    np.testing.assert_allclose(probs_orig, probs_rot, rtol=1e-06, atol=1e-07)
