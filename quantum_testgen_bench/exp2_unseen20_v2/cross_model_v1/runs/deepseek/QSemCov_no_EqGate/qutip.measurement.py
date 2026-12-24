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

def test_qsc_r1_povm_ket_ops_branch_s4_1():
    """L173-174: ket POVM ops are converted via op * op.dag()."""
    d = 2
    psi = _complex_ket(d, seed=19)
    v0 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    v1 = np.array([0.8 * np.exp(1j * np.pi / 5), -0.6], dtype=complex)
    k0 = Qobj(v0.reshape(d, 1), dims=[[d], [1]])
    k1 = Qobj(v1.reshape(d, 1), dims=[[d], [1]])
    e0 = np.array([1.0, 0.0], dtype=complex)
    e1 = np.array([0.0, np.exp(1j * np.pi / 4)], dtype=complex)
    k0 = Qobj(e0.reshape(d, 1), dims=[[d], [1]])
    k1 = Qobj(e1.reshape(d, 1), dims=[[d], [1]])
    ops = [k0, k1]
    collapsed, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    p0_ref = abs(np.vdot(e0, psi_np)) ** 2
    p1_ref = abs(np.vdot(e1, psi_np)) ** 2
    np.testing.assert_allclose(probs, [p0_ref, p1_ref], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_complex_ket_s4_2():
    """Observable statistics on a complex-phase ket with a non-diagonal op."""
    d = 2
    psi = _complex_ket(d, seed=23)
    H = np.array([[0.7, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    evals, evecs = np.linalg.eigh(H)
    psi_np = psi.full().ravel()
    ref_probs = []
    ref_vals = []
    for k in range(d):
        v = evecs[:, k]
        p = abs(np.vdot(v, psi_np)) ** 2
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[k])
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), sorted(ref_vals), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    P_sum = sum((P.full() for P in projectors))
    np.testing.assert_allclose(P_sum, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_complex_dm_s4_3():
    """Observable statistics on a complex mixed density matrix."""
    d = 2
    rho = _complex_rho(d, seed=29)
    H = np.array([[0.2, 0.5 - 0.6j], [0.5 + 0.6j, -0.2]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(rho, op)
    evals, evecs = np.linalg.eigh(H)
    rho_np = rho.full()
    ref_probs = []
    ref_vals = []
    for k in range(d):
        v = evecs[:, k]
        P = np.outer(v, v.conj())
        p = np.real(np.trace(P @ rho_np))
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[k])
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), sorted(ref_vals), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_eigenspace_s4_4():
    """Degenerate eigenvalues are grouped into a single projector."""
    d = 2
    psi = _complex_ket(d, seed=31)
    op = Qobj(2.0 * np.eye(d, dtype=complex), dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_ket_s4_5():
    """measure_observable returns an eigenvalue and a normalized collapsed ket."""
    d = 2
    psi = _complex_ket(d, seed=37)
    H = np.array([[0.6, 0.4 + 0.3j], [0.4 - 0.3j, -0.6]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    np.random.seed(42)
    val, state = measure_observable(psi, op)
    assert state.isket
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    residual = op * state - val * state
    np.testing.assert_allclose(residual.full(), 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_dm_s4_6():
    """measure_observable on a density matrix returns a normalized dm."""
    d = 2
    rho = _complex_rho(d, seed=41)
    H = np.array([[0.3, 0.7 - 0.2j], [0.7 + 0.2j, -0.3]], dtype=complex)
    op = Qobj(H, dims=[[d], [d]])
    np.random.seed(42)
    val, state = measure_observable(rho, op)
    assert state.isoper
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    evals, evecs = np.linalg.eigh(H)
    idx = np.argmin(np.abs(evals - val))
    v = evecs[:, idx]
    P = np.outer(v, v.conj())
    np.testing.assert_allclose(P @ state.full() @ P, state.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_not_summing_to_identity_raises_s4_7():
    """POVM ops that do not sum to identity must raise ValueError."""
    d = 2
    psi = _complex_ket(d, seed=61)
    E0 = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex), dims=[[d], [d]])
    E1 = Qobj(np.array([[0.2, 0.0], [0.0, 0.2]], dtype=complex), dims=[[d], [d]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [E0, E1])

def test_qsc_r1_verify_input_type_errors_s4_8():
    """_verify_input rejects non-Qobj op/state and incompatible dims."""
    d = 2
    psi = _complex_ket(d, seed=67)
    H = Qobj(np.eye(d, dtype=complex), dims=[[d], [d]])
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(d))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.eye(d), H)
    psi3 = _complex_ket(3, seed=71)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi3, H)

def test_qsc_r1_povm_dm_non_hermitian_raises_s4_9():
    """Non-Hermitian density matrix with imaginary trace raises TypeError."""
    d = 2
    rho_bad = Qobj(np.array([[0.5 + 0.5j, 0.0], [0.0, 0.5 + 0.5j]], dtype=complex), dims=[[d], [d]])
    E0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[d], [d]])
    E1 = qeye(d) - E0
    with pytest.raises(TypeError):
        measurement_statistics_povm(rho_bad, [E0, E1])

def test_qsc_r1_observable_two_qubit_complex_s4_10():
    """Observable statistics on a 2-qubit complex entangled state."""
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))) / np.sqrt(2)
    H = np.array([[0.5, 0.0, 0.0, 0.2 + 0.3j], [0.0, -0.5, 0.4 - 0.1j, 0.0], [0.0, 0.4 + 0.1j, 0.3, 0.0], [0.2 - 0.3j, 0.0, 0.0, -0.3]], dtype=complex)
    op = Qobj(H, dims=[[2, 2], [2, 2]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    evals, evecs = np.linalg.eigh(H)
    psi_np = psi.full().ravel()
    ref_probs = []
    ref_vals = []
    for k in range(4):
        v = evecs[:, k]
        p = abs(np.vdot(v, psi_np)) ** 2
        if p >= 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[k])
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(values), sorted(ref_vals), rtol=1e-06, atol=1e-07)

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

def _complex_unitary_s5(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _povm_from_unitary(U):
    """Build a rank-1 POVM from rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    ops = []
    for i in range(d):
        v = U[i, :].conj().reshape(d, 1)
        ops.append(Qobj(v @ v.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_r2_povm_dm_op_dag_non_identity_s5_1():
    """
    [AIC-COLLAPSED] L123 in _measurement_statistics_povm_dm:
    `st = op * density_mat * op.dag()` must be exercised with a non-Hermitian
    (non-self-adjoint) POVM operator so that op.dag() != op, and the resulting
    collapsed state must match the explicit reference op @ rho @ op^dagger.
    """
    d = 2
    rho = _complex_rho_s5(d, seed=11)
    rng = np.random.default_rng(23)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    assert not np.allclose(A, A.conj().T)
    E0 = A.conj().T @ A
    s = np.linalg.norm(E0, 2) * 1.5
    E0 = E0 / s
    E1 = np.eye(d) - E0
    assert np.min(np.linalg.eigvalsh(E0)) >= -1e-12
    assert np.min(np.linalg.eigvalsh(E1)) >= -1e-12
    w, V = np.linalg.eigh(E0)
    w = np.clip(w, 0, None)
    sqrtE0 = V @ np.diag(np.sqrt(w)) @ V.conj().T
    U = _complex_unitary_s5(d, seed=31)
    op0 = sqrtE0 @ U
    op0 = U @ sqrtE0
    assert not np.allclose(op0, op0.conj().T), 'op0 must be non-Hermitian'
    np.testing.assert_allclose(op0.conj().T @ op0, E0, rtol=1e-10, atol=1e-12)
    w1, V1 = np.linalg.eigh(E1)
    w1 = np.clip(w1, 0, None)
    op1 = V1 @ np.diag(np.sqrt(w1)) @ V1.conj().T
    ops = [Qobj(op0, dims=[[d], [d]]), Qobj(op1, dims=[[d], [d]])]
    total = op0.conj().T @ op0 + op1.conj().T @ op1
    np.testing.assert_allclose(total, np.eye(d), rtol=1e-10, atol=1e-12)
    collapsed, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    ref_states = []
    ref_probs = []
    for op in (op0, op1):
        st = op @ rho_np @ op.conj().T
        p = np.real(np.trace(st))
        ref_probs.append(p)
        ref_states.append(st / p if p > 1e-12 else None)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-08, atol=1e-10)
    for got, ref in zip(collapsed, ref_states):
        if ref is None:
            assert got is None
        else:
            np.testing.assert_allclose(got.full(), ref, rtol=1e-08, atol=1e-10)
    naive = op0 @ rho_np @ op0
    naive_p = np.real(np.trace(naive))
    if naive_p > 1e-12:
        naive_state = naive / naive_p
        assert not np.allclose(collapsed[0].full(), naive_state, atol=1e-06), 'op.dag() appears to have collapsed to op (identity adjoint)'

def test_qsc_r2_povm_dm_non_hermitian_raises_typeerror_s5_2():
    """
    L128 in _measurement_statistics_povm_dm: when the trace of
    op * rho * op^dag has a non-negligible imaginary part, a TypeError must be
    raised ("Not defined for non-hermitian density matrix").
    """
    d = 2
    rho_nh = np.array([[0.5, 0.2j], [0.1, 0.5]], dtype=complex)
    rho_nh = rho_nh / np.trace(rho_nh)
    rho = Qobj(rho_nh, dims=[[d], [d]])
    rho_nh2 = np.array([[0.5 + 0.3j, 0.0], [0.0, 0.5 - 0.3j]], dtype=complex)
    rho_nh2 = rho_nh2 / np.trace(rho_nh2)
    rho2 = Qobj(rho_nh2, dims=[[d], [d]])
    op = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
    rng = np.random.default_rng(99)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    E0 = A.conj().T @ A
    s = np.linalg.norm(E0, 2) * 1.5
    E0 = E0 / s
    E1 = np.eye(d) - E0
    w, V = np.linalg.eigh(E0)
    w = np.clip(w, 0, None)
    sqrtE0 = V @ np.diag(np.sqrt(w)) @ V.conj().T
    U = _complex_unitary_s5(d, seed=55)
    op0 = U @ sqrtE0
    w1, V1 = np.linalg.eigh(E1)
    w1 = np.clip(w1, 0, None)
    op1 = V1 @ np.diag(np.sqrt(w1)) @ V1.conj().T
    B = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    rho_nh3 = E0 + 1j * 0.5 * B
    rho_nh3 = rho_nh3 / np.trace(rho_nh3)
    tr_val = np.trace(E0 @ rho_nh3)
    assert abs(np.imag(tr_val)) > 1e-06, 'Test setup failed to produce imaginary trace'
    rho3 = Qobj(rho_nh3, dims=[[d], [d]])
    ops = [Qobj(op0, dims=[[d], [d]]), Qobj(op1, dims=[[d], [d]])]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(rho3, ops)

def test_qsc_r2_observable_non_hermitian_raises_typeerror_s5_3():
    """
    L246 in measurement_statistics_observable: when expect(projector, state)
    has a non-negligible imaginary part, a TypeError must be raised.
    """
    d = 2
    rho_nh = np.array([[0.5 + 0.3j, 0.0], [0.0, 0.5 - 0.3j]], dtype=complex)
    rho_nh = rho_nh / np.trace(rho_nh)
    rho = Qobj(rho_nh, dims=[[d], [d]])
    op = sigmaz()
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(rho, op)

def test_qsc_r2_observable_statistics_complex_ket_s5_4():
    """
    Verify measurement_statistics_observable on a complex-phase ket with a
    non-diagonal Hermitian observable (sigmay). Check eigenvalues, projectors,
    and probabilities against explicit reference.
    """
    psi = _complex_ket_s5(2, seed=3)
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    evals, evecs = np.linalg.eigh(op.full())
    psi_np = psi.full().ravel()
    ref_probs = []
    ref_vals = []
    for i in range(len(evals)):
        v = evecs[:, i]
        p = float(np.real(np.vdot(v, psi_np) * np.conj(np.vdot(v, psi_np))))
        p = float(np.abs(np.vdot(v, psi_np)) ** 2)
        if p > 1e-12:
            ref_probs.append(p)
            ref_vals.append(evals[i])
    np.testing.assert_allclose(sorted(probs), sorted(ref_probs), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted(values), sorted(ref_vals), rtol=1e-08, atol=1e-10)
    assert abs(sum(probs) - 1.0) < 1e-08
    total = sum((p.full() for p in projectors))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-08, atol=1e-10)

def test_qsc_r2_observable_degenerate_spectrum_s5_5():
    """
    Degenerate observable: op = 2 * I. All eigenvalues equal, so a single
    group with projector = I and probability = 1.
    """
    psi = _complex_ket_s5(2, seed=13)
    op = 2.0 * qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probs) == 1
    np.testing.assert_allclose(values[0], 2.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_observable_collapse_consistency_s5_6():
    """
    measure_observable must return an eigenvalue and a collapsed state that
    is an eigenstate of the observable with that eigenvalue.
    """
    np.random.seed(42)
    psi = _complex_ket_s5(2, seed=19)
    op = sigmay()
    val, state = measure_observable(psi, op)
    op_state = op * state
    np.testing.assert_allclose(op_state.full().ravel(), val * state.full().ravel(), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r2_measure_povm_collapse_consistency_s5_7():
    """
    measure_povm must return an index and a collapsed state matching the
    corresponding POVM element's action.
    """
    np.random.seed(42)
    psi = _complex_ket_s5(2, seed=29)
    U = _complex_unitary_s5(2, seed=37)
    ops = _povm_from_unitary(U)
    idx, state = measure_povm(psi, ops)
    assert 0 <= idx < len(ops)
    op_np = ops[idx].full()
    psi_np = psi.full().ravel()
    v = op_np @ psi_np
    v = v / np.linalg.norm(v)
    np.testing.assert_allclose(state.full().ravel(), v, rtol=1e-08, atol=1e-10)

def test_qsc_r2_dispatch_consistency_s5_8():
    """
    measurement_statistics and measure must dispatch correctly based on
    whether ops is a Qobj (observable) or a list (POVM).
    """
    psi = _complex_ket_s5(2, seed=43)
    op = sigmay()
    U = _complex_unitary_s5(2, seed=47)
    povm_ops = _povm_from_unitary(U)
    v1, p1, pr1 = measurement_statistics(psi, op)
    v2, p2, pr2 = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(v1, v2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-10, atol=1e-12)
    c1, pr1 = measurement_statistics(psi, povm_ops)
    c2, pr2 = measurement_statistics_povm(psi, povm_ops)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-10, atol=1e-12)
    for a, b in zip(c1, c2):
        if a is None:
            assert b is None
        else:
            np.testing.assert_allclose(a.full(), b.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_completeness_error_s5_9():
    """
    POVM operators that do not sum to identity must raise ValueError.
    """
    psi = _complex_ket_s5(2, seed=53)
    ops = [qeye(2), qeye(2)]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(psi, ops)

def test_qsc_r2_verify_input_errors_s5_10():
    """
    _verify_input contract: invalid types and incompatible dims must raise.
    """
    psi = _complex_ket_s5(2, seed=61)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable(np.array([1, 0]), sigmaz())
    psi3 = _complex_ket_s5(3, seed=67)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        measurement_statistics_observable(psi3, sigmaz())
    rho3 = _complex_rho_s5(3, seed=71)
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(rho3, sigmaz())

def test_qsc_r2_povm_dm_complex_phase_s5_11():
    """
    POVM on a complex mixed density matrix with non-diagonal elements.
    Verify probabilities and collapsed states against explicit reference.
    """
    d = 2
    rho = _complex_rho_s5(d, seed=73)
    U = _complex_unitary_s5(d, seed=79)
    ops = _povm_from_unitary(U)
    collapsed, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    ref_probs = []
    ref_states = []
    for op in ops:
        op_np = op.full()
        st = op_np @ rho_np @ op_np.conj().T
        p = float(np.real(np.trace(st)))
        ref_probs.append(p)
        ref_states.append(st / p if p > 1e-12 else None)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-08, atol=1e-10)
    for got, ref in zip(collapsed, ref_states):
        if ref is None:
            assert got is None
        else:
            np.testing.assert_allclose(got.full(), ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_observable_ket_vs_dm_consistency_s5_12():
    """
    For a pure state, measurement_statistics_observable on the ket and on the
    corresponding density matrix must yield identical values and probabilities.
    """
    psi = _complex_ket_s5(2, seed=83)
    rho = Qobj(psi.full() @ psi.full().conj().T, dims=[[2], [2]])
    op = sigmay()
    v_ket, p_ket, pr_ket = measurement_statistics_observable(psi, op)
    v_dm, p_dm, pr_dm = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sorted(v_ket), sorted(v_dm), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted(pr_ket), sorted(pr_dm), rtol=1e-08, atol=1e-10)

def test_qsc_r2_povm_ket_vs_dm_consistency_s5_13():
    """
    For a pure state, measurement_statistics_povm on the ket and on the
    corresponding density matrix must yield identical probabilities.
    """
    psi = _complex_ket_s5(2, seed=89)
    rho = Qobj(psi.full() @ psi.full().conj().T, dims=[[2], [2]])
    U = _complex_unitary_s5(2, seed=97)
    ops = _povm_from_unitary(U)
    c_ket, pr_ket = measurement_statistics_povm(psi, ops)
    c_dm, pr_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(pr_ket, pr_dm, rtol=1e-08, atol=1e-10)
    for a, b in zip(c_ket, c_dm):
        if a is None:
            assert b is None
        else:
            np.testing.assert_allclose(a.full() @ a.full().conj().T, b.full(), rtol=1e-08, atol=1e-10)

def test_qsc_r2_measure_dispatch_s5_14():
    """
    measure() must dispatch to measure_observable for Qobj and measure_povm
    for list.
    """
    np.random.seed(42)
    psi = _complex_ket_s5(2, seed=101)
    op = sigmaz()
    val, state = measure(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-08, atol=1e-10)
    U = _complex_unitary_s5(2, seed=103)
    ops = _povm_from_unitary(U)
    idx, state2 = measure(psi, ops)
    assert 0 <= idx < len(ops)
    np.testing.assert_allclose(state2.norm(), 1.0, rtol=1e-08, atol=1e-10)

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

def _complex_unitary_s6(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return U

def _povm_from_unitary_s6(U):
    """Build a rank-1 POVM from rows of a unitary: E_i = |u_i><u_i|."""
    d = U.shape[0]
    ops = []
    for i in range(d):
        v = U[i, :].conj().reshape(d, 1)
        ops.append(Qobj(v @ v.conj().T, dims=[[d], [d]]))
    return ops

def test_qsc_r2_povm_ket_operators_s6_1():
    """
    measurement_statistics_povm must accept a list of kets as POVM operators
    (converted internally to op * op^dag).
    """
    psi = _complex_ket_s6(2, seed=59)
    kets = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(psi, kets)
    assert len(collapsed) == 2
    assert abs(sum(probs) - 1.0) < 1e-08
    for i, st in enumerate(collapsed):
        if st is not None:
            got_v = st.full().ravel()
            ref_v = basis(2, i).full().ravel()
            np.testing.assert_allclose(np.outer(got_v, got_v.conj()), np.outer(ref_v, ref_v.conj()), rtol=1e-08, atol=1e-10)
