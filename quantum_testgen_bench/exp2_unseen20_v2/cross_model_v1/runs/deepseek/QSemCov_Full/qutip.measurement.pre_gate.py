# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state():
    psi = _ket_state()
    return psi.proj()

def _bell_ket():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm():
    return _bell_ket().proj()

def test_measurement_statistics_observable_ket_sigmaz_s0_1():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == len(projs) == len(probs) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.allclose(projs[0].full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measurement_statistics_observable_ket_superposition_s0_2():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    total = projs[0] + projs[1]
    assert np.allclose(total.full(), qeye(2).full(), atol=1e-12)
    assert np.isclose((projs[0] * projs[1]).tr(), 0.0, atol=1e-12)

def test_measurement_statistics_observable_dm_s0_3():
    rho = _dm_state()
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_observable_zero_probability_omitted_s0_4():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)

def test_measurement_statistics_observable_composite_s0_5():
    psi = _bell_ket()
    op = tensor(sigmaz(), sigmaz())
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 1
    assert np.isclose(vals[0], 1.0, atol=1e-12)
    assert np.isclose(probs[0], 1.0, atol=1e-12)

def test_measurement_statistics_observable_invalid_op_type_s0_6():
    psi = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_measurement_statistics_observable_invalid_state_type_s0_7():
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1, 0]), sigmaz())

def test_measurement_statistics_observable_dim_mismatch_ket_s0_8():
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())

def test_measurement_statistics_observable_dim_mismatch_dm_s0_9():
    rho = basis(3, 0).proj()
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho, sigmaz())

def test_measurement_statistics_observable_non_operator_s0_10():
    psi = basis(2, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, basis(2, 0))

def test_measurement_statistics_povm_ket_computational_s0_11():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(states) == len(probs) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).full(), atol=1e-12)

def test_measurement_statistics_povm_dm_computational_s0_12():
    rho = _dm_state()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert len(states) == len(probs) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).proj().full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).proj().full(), atol=1e-12)

def test_measurement_statistics_povm_ket_operators_s0_13():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.allclose(states[0].full(), basis(2, 0).full(), atol=1e-12)
    assert np.allclose(states[1].full(), basis(2, 1).full(), atol=1e-12)

def test_measurement_statistics_povm_zero_probability_s0_14():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

def test_measurement_statistics_povm_zero_probability_dm_s0_15():
    rho = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

def test_measurement_statistics_povm_not_sum_to_identity_s0_16():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_measurement_statistics_povm_dim_mismatch_s0_17():
    psi = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_measurement_statistics_povm_composite_s0_18():
    psi = _bell_ket()
    ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measure_observable_ket_deterministic_s0_19():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_observable_dm_deterministic_s0_20():
    np.random.seed(42)
    rho = basis(2, 0).proj()
    val, state = measure_observable(rho, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measure_observable_ket_superposition_statistics_s0_21():
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    results = []
    for _ in range(200):
        val, state = measure_observable(psi, sigmaz())
        results.append(val)
        assert np.isclose(expect(sigmaz(), state), val, atol=1e-10)
    results = np.array(results)
    assert set(np.round(results, 6)).issubset({-1.0, 1.0})
    assert 0.35 < np.mean(results == 1.0) < 0.65

def test_measure_observable_dm_superposition_statistics_s0_22():
    np.random.seed(42)
    rho = _dm_state()
    results = []
    for _ in range(200):
        val, state = measure_observable(rho, sigmaz())
        results.append(val)
        assert np.isclose(expect(sigmaz(), state), val, atol=1e-10)
    results = np.array(results)
    assert 0.35 < np.mean(results == 1.0) < 0.65

def test_measure_observable_invalid_s0_23():
    with pytest.raises(TypeError):
        measure_observable(basis(2, 0), np.eye(2))

def test_measure_povm_ket_deterministic_s0_24():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_povm_dm_deterministic_s0_25():
    np.random.seed(42)
    rho = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).proj().full(), atol=1e-12)

def test_measure_povm_superposition_statistics_s0_26():
    np.random.seed(42)
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    counts = [0, 0]
    for _ in range(200):
        idx, state = measure_povm(psi, ops)
        counts[idx] += 1
        assert np.allclose(state.full(), basis(2, idx).full(), atol=1e-12)
    assert 0.35 < counts[0] / 200 < 0.65

def test_measure_povm_invalid_s0_27():
    with pytest.raises(ValueError):
        measure_povm(basis(2, 0), [basis(2, 0).proj()])

def test_measurement_statistics_dispatch_observable_s0_28():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    assert len(vals) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)

def test_measurement_statistics_dispatch_povm_s0_29():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    assert len(states) == 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)

def test_measure_dispatch_observable_s0_30():
    np.random.seed(42)
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert np.isclose(val, 1.0, atol=1e-12)
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measure_dispatch_povm_s0_31():
    np.random.seed(42)
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0
    assert np.allclose(state.full(), basis(2, 0).full(), atol=1e-12)

def test_measurement_statistics_observable_probabilities_sum_to_one_s0_32():
    psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
    for op in [sigmax(), sigmay(), sigmaz()]:
        vals, projs, probs = measurement_statistics_observable(psi, op)
        assert np.isclose(sum(probs), 1.0, atol=1e-12)
        exp_val = sum((p * v for p, v in zip(probs, vals)))
        assert np.isclose(exp_val, expect(op, psi), atol=1e-10)

def test_measurement_statistics_povm_probabilities_sum_to_one_s0_33():
    psi = (basis(2, 0) + 2 * basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_observable_tol_parameter_s0_34():
    op = Qobj(np.diag([1.0, 1.0 + 1e-10, -1.0]))
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    vals, projs, probs = measurement_statistics_observable(psi, op, tol=1e-06)
    assert len(vals) == 2
    assert np.isclose(sum(probs), 1.0, atol=1e-12)

def test_measurement_statistics_povm_tol_parameter_s0_35():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-06)
    assert np.isclose(probs[0], 1.0, atol=1e-12)
    assert np.isclose(probs[1], 0.0, atol=1e-12)
    assert states[1] is None

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s1():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s1():
    psi = _ket_state_s1()
    return psi.proj()

def _bell_ket_s1():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s1():
    return _bell_ket_s1().proj()

def test_measurement_statistics_observable_degenerate_s1_1():
    op = Qobj(np.diag([1.0, 1.0, -1.0, -1.0]), dims=[[2, 2], [2, 2]])
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 2
    assert np.allclose(sorted(vals), [-1.0, 1.0], atol=1e-12)
    assert np.allclose(probs, [0.5, 0.5], atol=1e-12)
    for p in projs:
        assert np.isclose(p.tr(), 2.0, atol=1e-12)

def test_measurement_statistics_povm_invalid_op_type_s1_2():
    psi = basis(2, 0)
    with pytest.raises((TypeError, AttributeError, ValueError)):
        measurement_statistics_povm(psi, [np.eye(2)])

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s2():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s2():
    psi = _ket_state_s2()
    return psi.proj()

def _bell_ket_s2():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s2():
    return _bell_ket_s2().proj()

def test_measurement_statistics_observable_ket_real_probabilities_s2_1():
    """Cover the np.iscomplexobj(probability) branch with real-valued
    probabilities (lines 243-246) for a ket state and Hermitian observable."""
    state = _ket_state_s2()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert not np.iscomplexobj(p) or np.imag(p) == 0
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    total = sum(projectors)
    assert np.allclose(total.full(), qeye(2).full(), atol=1e-12)
    for proj in projectors:
        assert proj.isherm
        assert np.allclose((proj * proj).full(), proj.full(), atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)

def test_measurement_statistics_observable_dm_real_probabilities_s2_2():
    """Cover the complex-probability branch for a density matrix input."""
    state = _dm_state_s2()
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)

def test_measurement_statistics_observable_degenerate_eigenvalues_s2_3():
    """Degenerate eigenvalues are grouped; probabilities still sum to 1."""
    state = _bell_ket_s2()
    op = tensor(qeye(2), sigmaz())
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.allclose(sorted(values), [-1.0, 1.0], atol=1e-12)
    for p in probabilities:
        assert np.isclose(p, 0.5, atol=1e-12)

def test_measurement_statistics_observable_zero_probability_filtered_s2_4():
    """Eigenstates with probability below tol are excluded from results."""
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert np.isclose(values[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)

def test_measurement_statistics_povm_dm_real_probabilities_s2_5():
    """Cover the complex-probability branch in _measurement_statistics_povm_dm
    (lines 125-128) using a density matrix and a POVM."""
    state = _dm_state_s2()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    for p in probabilities:
        assert np.isreal(p)
        assert p >= 0
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    assert np.isclose(probabilities[0], 0.5, atol=1e-12)
    assert np.isclose(probabilities[1], 0.5, atol=1e-12)
    for st in collapsed_states:
        assert st is not None
        assert np.isclose(st.tr(), 1.0, atol=1e-12)
        assert st.isherm

def test_measurement_statistics_povm_dm_zero_probability_s2_6():
    """POVM outcome with zero probability yields None and probability 0."""
    state = basis(2, 0).proj()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert np.isclose(probabilities[0], 1.0, atol=1e-12)
    assert np.isclose(probabilities[1], 0.0, atol=1e-12)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_verify_input_rejects_non_ket_non_operator_state_s2_7():
    """Cover line 36: state must be a ket or a density matrix."""
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_verify_input_rejects_non_qobj_operator_s2_8():
    """TypeError when op is not a Qobj."""
    state = _ket_state_s2()
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(state, np.eye(2))

def test_verify_input_rejects_non_qobj_state_s2_9():
    """TypeError when state is not a Qobj."""
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1, 0]), op)

def test_verify_input_rejects_incompatible_ket_dims_s2_10():
    """ValueError when ket state dims are incompatible with operator dims."""
    state = basis(3, 0)
    op = sigmaz()
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(state, op)

def test_verify_input_rejects_incompatible_dm_dims_s2_11():
    """ValueError when density matrix dims do not match operator dims."""
    state = basis(3, 0).proj()
    op = sigmaz()
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_measure_observable_returns_eigenvalue_and_collapsed_state_s2_12():
    """measure_observable returns a valid eigenvalue and normalized state."""
    state = _ket_state_s2()
    op = sigmaz()
    value, collapsed = measure_observable(state, op)
    assert np.isclose(abs(value), 1.0, atol=1e-12)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    assert np.allclose((op * collapsed).full(), (value * collapsed).full(), atol=1e-12)

def test_measurement_statistics_dispatch_observable_and_povm_s2_13():
    """measurement_statistics dispatches correctly for observable and POVM."""
    state = _ket_state_s2()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(state, op)
    assert len(values) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(collapsed_states) == 2
    assert np.isclose(np.sum(probabilities), 1.0, atol=1e-12)

def test_measure_dispatch_observable_and_povm_s2_14():
    """measure dispatches correctly for observable and POVM."""
    state = _ket_state_s2()
    op = sigmaz()
    value, collapsed = measure(state, op)
    assert np.isclose(abs(value), 1.0, atol=1e-12)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, collapsed = measure(state, ops)
    assert idx in (0, 1)
    assert np.isclose(collapsed.norm(), 1.0, atol=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _ket_state_s3():
    return (basis(2, 0) + 1j * basis(2, 1)).unit()

def _dm_state_s3():
    psi = _ket_state_s3()
    return psi.proj()

def _bell_ket_s3():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _bell_dm_s3():
    return _bell_ket_s3().proj()

def test_measurement_statistics_observable_hermitian_dm_real_probabilities_s3_1():
    """Cover the complex-probability branch with a valid Hermitian density matrix."""
    dm = _dm_state_s3()
    values, projectors, probabilities = measurement_statistics_observable(dm, sigmaz())
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0])
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(sum(probabilities), 1.0)
    total = projectors[0] + projectors[1]
    assert np.allclose(total.full(), qeye(2).full())
    assert np.isclose((projectors[0] * projectors[1]).tr(), 0.0)

def test_measurement_statistics_observable_ket_complex_probability_branch_s3_2():
    """Ket input also exercises the complex probability conversion branch."""
    ket = _ket_state_s3()
    values, projectors, probabilities = measurement_statistics_observable(ket, sigmax())
    assert len(values) == 2
    assert len(projectors) == 2
    assert len(probabilities) == 2
    assert np.allclose(sorted(values), [-1.0, 1.0])
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(expect(sigmax(), ket), 0.0)

def test_measurement_statistics_observable_degenerate_eigenvalues_grouped_s3_3():
    """Degenerate eigenvalues are grouped into a single projector."""
    op = 2.0 * qeye(2)
    values, projectors, probabilities = measurement_statistics_observable(_ket_state_s3(), op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probabilities) == 1
    assert np.isclose(values[0], 2.0)
    assert np.isclose(probabilities[0], 1.0)
    assert np.allclose(projectors[0].full(), qeye(2).full())

def test_measurement_statistics_observable_non_hermitian_dm_raises_s3_4():
    """A non-Hermitian density matrix with imaginary trace contribution raises TypeError."""
    bad_dm = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(bad_dm, sigmaz())

def test_measurement_statistics_povm_dm_complex_probability_branch_s3_5():
    """Cover the complex probability branch in _measurement_statistics_povm_dm."""
    dm = _dm_state_s3()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    collapsed, probabilities = measurement_statistics_povm(dm, ops)
    assert len(collapsed) == 2
    assert len(probabilities) == 2
    assert np.allclose(probabilities, [0.5, 0.5])
    assert np.isclose(sum(probabilities), 1.0)
    for state, p in zip(collapsed, probabilities):
        assert state is not None
        assert np.isclose(state.tr(), 1.0)
        assert np.isclose(p, 0.5)

def test_measurement_statistics_povm_dm_non_hermitian_raises_s3_6():
    """Non-Hermitian density matrix with imaginary trace raises TypeError in POVM path."""
    bad_dm = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex), dims=[[2], [2]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(bad_dm, ops)

def test_measure_observable_returns_eigenvalue_and_collapsed_state_s3_7():
    """measure_observable returns a valid eigenvalue and normalized collapsed state."""
    ket = _ket_state_s3()
    value, state = measure_observable(ket, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(state.norm(), 1.0)
    assert np.isclose(expect(sigmaz(), state), value)

def test_measure_povm_returns_index_and_collapsed_state_s3_8():
    """measure_povm returns a valid outcome index and normalized collapsed state."""
    ket = _ket_state_s3()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    index, state = measure_povm(ket, ops)
    assert index in (0, 1)
    assert np.isclose(state.norm(), 1.0)
    expected = basis(2, index)
    assert np.isclose(abs(expected.overlap(state)), 1.0)

def test_measurement_statistics_dispatch_observable_and_povm_s3_9():
    """measurement_statistics dispatches correctly for observable and POVM inputs."""
    ket = _ket_state_s3()
    values, projectors, probabilities = measurement_statistics(ket, sigmaz())
    assert len(values) == 2
    assert np.isclose(sum(probabilities), 1.0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(ket, ops)
    assert len(states) == 2
    assert np.isclose(sum(probs), 1.0)

def test_measure_dispatch_observable_and_povm_s3_10():
    """measure dispatches correctly for observable and POVM inputs."""
    ket = _ket_state_s3()
    value, state = measure(ket, sigmaz())
    assert value in (-1.0, 1.0)
    assert np.isclose(state.norm(), 1.0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    index, state = measure(ket, ops)
    assert index in (0, 1)
    assert np.isclose(state.norm(), 1.0)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _general_complex_op(d=2, seed=42):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M, dims=[[d], [d]])

def test_qsc_r1_measurement_statistics_observable_complex_ket_s4_1():
    """Observable measurement statistics on a complex-phase ket."""
    d = 2
    psi = _complex_ket(d, seed=3)
    H = Qobj(np.array([[0.4, 0.3 + 0.5j], [0.3 - 0.5j, -0.4]], dtype=complex), dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, H)
    evals, evecs = np.linalg.eigh(H.full())
    psi_v = psi.full().ravel()
    ref_probs = []
    ref_vals = []
    for k in range(d):
        v = evecs[:, k]
        p = np.abs(v.conj() @ psi_v) ** 2
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[k])
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    P_sum = sum((P.full() for P in projectors))
    np.testing.assert_allclose(P_sum, np.eye(d), atol=1e-07)
    for P in projectors:
        np.testing.assert_allclose(P.full(), P.full().conj().T, atol=1e-07)
        np.testing.assert_allclose(np.trace(P.full()), 1.0, atol=1e-07)

def test_qsc_r1_measurement_statistics_observable_complex_dm_s4_2():
    """Observable measurement statistics on a complex mixed density matrix."""
    d = 2
    rho = _complex_rho(d, seed=5)
    H = Qobj(np.array([[0.2, 0.6 + 0.4j], [0.6 - 0.4j, -0.2]], dtype=complex), dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(rho, H)
    evals, evecs = np.linalg.eigh(H.full())
    rho_m = rho.full()
    ref_probs = []
    ref_vals = []
    for k in range(d):
        v = evecs[:, k]
        P = np.outer(v, v.conj())
        p = np.real(np.trace(P @ rho_m))
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[k])
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, ref_vals, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)

def test_qsc_r1_measure_observable_ket_collapse_s4_3():
    """measure_observable collapses a complex ket onto an eigenstate."""
    d = 2
    psi = _complex_ket(d, seed=13)
    H = Qobj(np.array([[0.5, 0.2 + 0.7j], [0.2 - 0.7j, -0.5]], dtype=complex), dims=[[d], [d]])
    np.random.seed(0)
    val, state = measure_observable(psi, H)
    H_m = H.full()
    s_v = state.full().ravel()
    np.testing.assert_allclose(H_m @ s_v, val * s_v, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(s_v), 1.0, atol=1e-07)
    evals = np.linalg.eigvalsh(H_m)
    assert np.min(np.abs(evals - val)) < 1e-06

def test_qsc_r1_measure_observable_dm_collapse_s4_4():
    """measure_observable collapses a complex density matrix."""
    d = 2
    rho = _complex_rho(d, seed=17)
    H = Qobj(np.array([[0.3, 0.4 + 0.6j], [0.4 - 0.6j, -0.3]], dtype=complex), dims=[[d], [d]])
    np.random.seed(1)
    val, state = measure_observable(rho, H)
    s_m = state.full()
    np.testing.assert_allclose(s_m, s_m.conj().T, atol=1e-07)
    np.testing.assert_allclose(np.trace(s_m), 1.0, atol=1e-07)
    np.testing.assert_allclose(s_m @ s_m, s_m, atol=1e-07)
    H_m = H.full()
    np.testing.assert_allclose(H_m @ s_m, val * s_m, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measurement_statistics_dispatch_s4_5():
    """measurement_statistics dispatches Qobj -> observable, list -> povm."""
    d = 2
    psi = _complex_ket(d, seed=23)
    H = Qobj(np.array([[0.1, 0.5 + 0.5j], [0.5 - 0.5j, -0.1]], dtype=complex), dims=[[d], [d]])
    vals, projs, probs = measurement_statistics(psi, H)
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs2 = measurement_statistics(psi, [P0, P1])
    np.testing.assert_allclose(sum(probs2), 1.0, atol=1e-07)
    psi_v = psi.full().ravel()
    np.testing.assert_allclose(probs2, [abs(psi_v[0]) ** 2, abs(psi_v[1]) ** 2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_dispatch_s4_6():
    """measure dispatches Qobj -> measure_observable, list -> measure_povm."""
    d = 2
    psi = _complex_ket(d, seed=29)
    H = Qobj(np.array([[0.2, 0.3 + 0.4j], [0.3 - 0.4j, -0.2]], dtype=complex), dims=[[d], [d]])
    np.random.seed(3)
    val, state = measure(psi, H)
    evals = np.linalg.eigvalsh(H.full())
    assert np.min(np.abs(evals - val)) < 1e-06
    np.testing.assert_allclose(np.linalg.norm(state.full().ravel()), 1.0, atol=1e-07)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    np.random.seed(4)
    idx, state2 = measure(psi, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(np.linalg.norm(state2.full().ravel()), 1.0, atol=1e-07)

def test_qsc_r1_povm_ket_operator_elements_s4_7():
    """POVM given as ket operators (rank-1) is converted via op*op.dag()."""
    d = 2
    psi = _complex_ket(d, seed=31)
    U = _complex_unitary(d, seed=33)
    k0 = Qobj(U.full()[:, 0].reshape(d, 1), dims=[[d], [1]])
    k1 = Qobj(U.full()[:, 1].reshape(d, 1), dims=[[d], [1]])
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    np.testing.assert_allclose(sum(probs), 1.0, atol=1e-07)
    psi_v = psi.full().ravel()
    ref = [abs(k0.full().ravel().conj() @ psi_v) ** 2, abs(k1.full().ravel().conj() @ psi_v) ** 2]
    np.testing.assert_allclose(probs, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_dm_zero_probability_none_s4_8():
    """Zero-probability POVM outcome yields None collapsed state."""
    d = 2
    rho = _complex_rho(d, seed=37)
    psi = basis(2, 0)
    rho_pure = psi.proj()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(rho_pure, [P0, P1])
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-07)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full(), P0.full(), atol=1e-07)

def test_qsc_r1_povm_not_identity_raises_s4_9():
    """POVM elements not summing to identity must raise ValueError."""
    d = 2
    psi = _complex_ket(d, seed=41)
    P0 = basis(2, 0).proj()
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, [P0])

def test_qsc_r1_verify_input_type_errors_s4_10():
    """_verify_input contract: non-Qobj op/state raise TypeError."""
    d = 2
    psi = _complex_ket(d, seed=43)
    H = sigmaz()
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1, 0]), H)

def test_qsc_r1_verify_input_dim_mismatch_s4_11():
    """_verify_input contract: incompatible dims raise ValueError."""
    psi2 = _complex_ket(2, seed=45)
    H3 = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi2, H3)

def test_qsc_r1_observable_degenerate_grouping_s4_12():
    """Degenerate eigenvalues are grouped into a single projector."""
    d = 2
    psi = _complex_ket(d, seed=47)
    H = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), atol=1e-07)

def test_qsc_r1_povm_dm_non_hermitian_raises_s4_13():
    """Non-Hermitian density matrix with imaginary trace raises TypeError."""
    d = 2
    bad = Qobj(np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_povm(bad, [P0, P1])

def test_qsc_r1_measurement_statistics_observable_non_hermitian_raises_s4_14():
    """Non-Hermitian density matrix in observable stats raises TypeError."""
    d = 2
    bad = Qobj(np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    with pytest.raises(TypeError, match='non-hermitian'):
        measurement_statistics_observable(bad, sigmaz())

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _povm_from_unitary(U):
    """Build a 2-outcome POVM from a complex unitary: E0 = U P0 U†, E1 = U P1 U†."""
    d = U.shape[0]
    P0 = np.zeros((d, d), dtype=complex)
    P0[0, 0] = 1.0
    P1 = np.eye(d, dtype=complex) - P0
    Ud = U.full()
    E0 = Ud @ P0 @ Ud.conj().T
    E1 = Ud @ P1 @ Ud.conj().T
    return [Qobj(E0, dims=U.dims), Qobj(E1, dims=U.dims)]

def test_qsc_r2_povm_dm_op_dag_non_identity_s5_1():
    """Distinguishing input: complex unitary POVM where op.dag != op.

    Verifies st = op * rho * op.dag() uses the true adjoint (not identity).
    """
    U = _complex_unitary_s5(2, seed=7)
    assert not np.allclose(U.full(), U.full().conj().T, atol=1e-06)
    assert not np.allclose(U.full(), U.full().conj(), atol=1e-06)
    rho = _complex_rho_s5(2, seed=11)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(rho, ops)
    ref_probs = []
    ref_states = []
    for op in ops:
        st = op.full() @ rho.full() @ op.full().conj().T
        p = np.real(np.trace(st))
        ref_probs.append(p)
        ref_states.append(st / p)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for got, ref in zip(states, ref_states):
        np.testing.assert_allclose(got.full(), ref, rtol=1e-06, atol=1e-07)
    for got in states:
        np.testing.assert_allclose(got.full(), got.full().conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(got.full()), 1.0, rtol=1e-06, atol=1e-07)
    wrong = ops[0].full() @ rho.full()
    assert not np.allclose(states[0].full(), wrong / np.trace(wrong), atol=0.0001)

def test_qsc_r2_povm_ket_op_dag_non_identity_s5_2():
    """Distinguishing input: complex unitary POVM on complex ket.

    Verifies E = op.dag() * op uses the true adjoint (not identity).
    """
    U = _complex_unitary_s5(2, seed=13)
    assert not np.allclose(U.full(), U.full().conj().T, atol=1e-06)
    psi = _complex_ket_s5(2, seed=17)
    ops = _povm_from_unitary(U)
    states, probs = measurement_statistics_povm(psi, ops)
    ref_probs = []
    ref_states = []
    for op in ops:
        v = op.full() @ psi.full()
        p = float(np.real(np.vdot(v, v)))
        ref_probs.append(p)
        ref_states.append(v / np.sqrt(p))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for got, ref in zip(states, ref_states):
        np.testing.assert_allclose(got.full(), ref, rtol=1e-06, atol=1e-07)
    E_sum = sum((op.full().conj().T @ op.full() for op in ops))
    np.testing.assert_allclose(E_sum, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_dm_complex_trace_real_branch_s5_3():
    """Exercise line 128: complex trace with |imag| <= tol -> p = np.real(p)."""
    U = _complex_unitary_s5(2, seed=23)
    rho = _complex_rho_s5(2, seed=29)
    ops = _povm_from_unitary(U)
    st0 = ops[0].full() @ rho.full() @ ops[0].full().conj().T
    tr0 = np.trace(st0)
    assert np.iscomplexobj(tr0)
    assert abs(np.imag(tr0)) < 1e-10
    states, probs = measurement_statistics_povm(rho, ops, tol=1e-08)
    for p in probs:
        assert not np.iscomplexobj(p)
        assert isinstance(p, (float, np.floating))
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], np.real(tr0), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_vs_dm_consistency_s5_4():
    """Pure-state ket and its density matrix must give identical POVM stats."""
    U = _complex_unitary_s5(2, seed=31)
    psi = _complex_ket_s5(2, seed=37)
    rho = Qobj(psi.full() @ psi.full().conj().T, dims=[[2], [2]])
    ops = _povm_from_unitary(U)
    k_states, k_probs = measurement_statistics_povm(psi, ops)
    d_states, d_probs = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(k_probs, d_probs, rtol=1e-06, atol=1e-07)
    for ks, ds in zip(k_states, d_states):
        np.testing.assert_allclose(ks.full() @ ks.full().conj().T, ds.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_not_identity_raises_s5_5():
    """POVM operators not summing to identity must raise ValueError."""
    ops = [Qobj(0.5 * np.eye(2), dims=[[2], [2]]), Qobj(0.5 * np.eye(2), dims=[[2], [2]])]
    psi = _complex_ket_s5(2, seed=43)
    with pytest.raises(ValueError, match='sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r2_povm_zero_probability_branch_s5_6():
    """Exercise the p < tol branch: collapsed state None, probability 0."""
    psi = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-08)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full(), psi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_complex_state_and_operator_s5_7():
    """Observable measurement statistics on complex state with complex op."""
    U = _complex_unitary_s5(2, seed=47)
    H = U.full() @ np.diag([1.0, -1.0]) @ U.full().conj().T
    H = Qobj(H, dims=[[2], [2]])
    psi = _complex_ket_s5(2, seed=53)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    evals, evecs = np.linalg.eigh(H.full())
    ref_probs = []
    for i in range(2):
        v = evecs[:, i]
        ref_probs.append(abs(np.vdot(v, psi.full().ravel())) ** 2)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    got_map = dict(zip(np.round(values, 6), probs))
    ref_map = dict(zip(np.round(evals, 6), ref_probs))
    for k in ref_map:
        np.testing.assert_allclose(got_map[k], ref_map[k], rtol=1e-06, atol=1e-07)
    P_sum = sum((p.full() for p in projectors))
    np.testing.assert_allclose(P_sum, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_degenerate_grouping_s5_8():
    """Degenerate eigenvalues grouped into a single projector with mean value."""
    H = Qobj(np.diag([1.0, 1.0, -1.0]), dims=[[3], [3]])
    psi = _complex_ket_s5(3, seed=59)
    values, projectors, probs = measurement_statistics_observable(psi, H, tol=1e-08)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for v, P in zip(values, projectors):
        if np.isclose(v, 1.0):
            np.testing.assert_allclose(np.trace(P.full()), 2.0, rtol=1e-06, atol=1e-07)
        else:
            np.testing.assert_allclose(np.trace(P.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_collapse_s5_9():
    """measure_observable returns eigenvalue and collapsed state consistent."""
    np.random.seed(101)
    H = sigmaz()
    psi = _complex_ket_s5(2, seed=61)
    val, state = measure_observable(psi, H)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose((H * state).full(), val * state.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(state.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_povm_collapse_s5_10():
    """measure_povm returns index and collapsed state consistent with stats."""
    np.random.seed(103)
    U = _complex_unitary_s5(2, seed=67)
    psi = _complex_ket_s5(2, seed=71)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(state.full(), states[idx].full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_functions_s5_11():
    """measurement_statistics and measure dispatch on Qobj vs list."""
    np.random.seed(107)
    psi = _complex_ket_s5(2, seed=73)
    H = sigmaz()
    ops = [Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    v1, p1, pr1 = measurement_statistics(psi, H)
    v2, p2, pr2 = measurement_statistics_observable(psi, H)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)
    s1, pr3 = measurement_statistics(psi, ops)
    s2, pr4 = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(pr3, pr4, rtol=1e-06, atol=1e-07)
    val, st = measure(psi, H)
    assert val in (-1.0, 1.0)
    idx, st2 = measure(psi, ops)
    assert idx in (0, 1)

def test_qsc_r2_verify_input_errors_s5_12():
    """Boundary/exception contracts for _verify_input via public API."""
    psi = _complex_ket_s5(2, seed=79)
    H = sigmaz()
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1.0, 0.0]), H)
    psi3 = _complex_ket_s5(3, seed=83)
    with pytest.raises(ValueError, match='compatible'):
        measurement_statistics_observable(psi3, H)
    rho3 = _complex_rho_s5(3, seed=89)
    with pytest.raises(ValueError, match='dims should match'):
        measurement_statistics_observable(rho3, H)
    bra = psi.dag()
    with pytest.raises(ValueError, match='ket or a density matrix'):
        measurement_statistics_observable(bra, H)

def test_qsc_r2_povm_ket_zero_overlap_branch_s5_13():
    """Exercise _measurement_statistics_povm_ket p < tol branch."""
    psi = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]]), Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-08)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, qeye, sigmax, sigmay, sigmaz, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s6(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_rho_s6(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s6(d=2, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _povm_from_unitary_s6(U):
    """Build a 2-outcome POVM from a complex unitary: E0 = U P0 U†, E1 = U P1 U†."""
    d = U.shape[0]
    P0 = np.zeros((d, d), dtype=complex)
    P0[0, 0] = 1.0
    P1 = np.eye(d, dtype=complex) - P0
    Ud = U.full()
    E0 = Ud @ P0 @ Ud.conj().T
    E1 = Ud @ P1 @ Ud.conj().T
    return [Qobj(E0, dims=U.dims), Qobj(E1, dims=U.dims)]

def test_qsc_r2_povm_ket_operators_branch_s6_1():
    """Exercise the all-ket POVM branch (ops converted via op*op.dag()).

    Uses a complex (non-real) ket so that `op.dag()` is genuinely distinct
    from `op` and the projector construction is exercised non-trivially.
    """
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    psi = _complex_ket_s6(2, seed=41)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    ref_probs = [abs(psi.full()[0, 0]) ** 2, abs(psi.full()[1, 0]) ** 2]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, ref in zip(states, [k0, k1]):
        v = st.full().ravel()
        r = ref.full().ravel()
        np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(r, np.conj(r)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_ket_complex_operators_dag_distinguishing_s6_2():
    """AIC-COLLAPSED L179: `E = [op.dag() * op for op in ops]`.

    Use complex (non-real, non-symmetric) kets so that `op.dag()` differs
    from `op`; the resulting POVM elements must be the rank-1 projectors
    |k><k|, and the outcome probabilities must match |<k|psi>|^2.
    """
    k0 = _complex_ket_s6(2, seed=7)
    k1 = _complex_ket_s6(2, seed=13)
    v0 = k0.full().ravel()
    v1 = k1.full().ravel()
    v1 = v1 - np.vdot(v0, v1) * v0
    v1 = v1 / np.linalg.norm(v1)
    k0 = Qobj(v0.reshape(2, 1), dims=[[2], [1]])
    k1 = Qobj(v1.reshape(2, 1), dims=[[2], [1]])
    assert np.max(np.abs(k0.full() - k0.dag().full())) > 0.001
    assert np.max(np.abs(k1.full() - k1.dag().full())) > 0.001
    psi = _complex_ket_s6(2, seed=41)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    pv = psi.full().ravel()
    ref_probs = [abs(np.vdot(v0, pv)) ** 2, abs(np.vdot(v1, pv)) ** 2]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for st, ref in zip(states, [k0, k1]):
        v = st.full().ravel()
        r = ref.full().ravel()
        np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(r, np.conj(r)), rtol=1e-06, atol=1e-07)
