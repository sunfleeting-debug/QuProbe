# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, basis, qeye, identity, tensor, destroy, create, fock
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure, _verify_input

def _povm_ops_qubit():
    """Return a valid POVM for a qubit: projectors onto |0> and |1>."""
    zero = basis(2, 0)
    one = basis(2, 1)
    return [zero.proj(), one.proj()]

def _povm_kets_qubit():
    """Return POVM kets for a qubit (|0> and |1>)."""
    return [basis(2, 0), basis(2, 1)]

def _povm_ops_qutrit():
    """Return a valid POVM for a qutrit: projectors onto |0>, |1>, |2>."""
    return [basis(3, 0).proj(), basis(3, 1).proj(), basis(3, 2).proj()]

def _qobj_close(a, b, abs_tol=1e-10):
    """Check if two Qobj objects are approximately equal using norm of difference."""
    diff = a - b
    return diff.norm().norm() == pytest.approx(0, abs=abs_tol)

def test_verify_input_valid_ket_state_s0_1_s0_1_s0_1_s0_1_s0_1():
    op = sigmaz()
    state = basis(2, 0)
    _verify_input(op, state)

def test_verify_input_valid_density_matrix_state_s0_2_s0_2_s0_2_s0_2_s0_2():
    op = sigmaz()
    state = basis(2, 0) * basis(2, 0).dag()
    _verify_input(op, state)

def test_verify_input_op_not_qobj_s0_3_s0_3_s0_3_s0_3_s0_3():
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not a Qobj', basis(2, 0))

def test_verify_input_op_not_operator_s0_4_s0_4_s0_4_s0_4_s0_4():
    with pytest.raises(ValueError, match='op must be all operators'):
        _verify_input(basis(2, 0), basis(2, 0))

def test_verify_input_state_not_qobj_s0_5_s0_5_s0_5_s0_5_s0_5():
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(sigmaz(), 'not a Qobj')

def test_verify_input_state_not_ket_or_oper_s0_6_s0_6_s0_6_s0_6_s0_6():
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(sigmaz(), bra)

def test_verify_input_dims_mismatch_ket_s0_7_s0_7_s0_7_s0_7_s0_7():
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_verify_input_dims_mismatch_density_matrix_s0_8_s0_8_s0_8_s0_8_s0_8():
    op = sigmaz()
    state = basis(3, 0) * basis(3, 0).dag()
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, state)

def test_measurement_statistics_povm_ket_state_superposition_s0_9_s0_9_s0_9_s0_9_s0_9():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)
    assert collapsed_states[0].norm() == pytest.approx(1.0, abs=1e-10)
    assert collapsed_states[1].norm() == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_povm_density_matrix_state_s0_10_s0_10_s0_10_s0_10_s0_10():
    state = basis(2, 0) * basis(2, 0).dag()
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(collapsed_states) == 2
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.0, abs=1e-10)
    assert collapsed_states[1] is None

def test_measurement_statistics_povm_density_matrix_mixed_state_s0_11_s0_11_s0_11_s0_11_s0_11():
    state = (basis(2, 0) * basis(2, 0).dag() + basis(2, 1) * basis(2, 1).dag()) / 2
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)

def test_measurement_statistics_povm_kets_input_s0_12_s0_12_s0_12_s0_12_s0_12():
    """POVM elements given as kets should be converted to projectors."""
    state = basis(2, 0)
    ops = _povm_kets_qubit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.0, abs=1e-10)

def test_measurement_statistics_povm_does_not_sum_to_identity_s0_13_s0_13_s0_13_s0_13_s0_13():
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(basis(2, 0), ops)

def test_measurement_statistics_povm_qutrit_s0_14_s0_14_s0_14_s0_14_s0_14():
    state = basis(3, 0)
    ops = _povm_ops_qutrit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(probabilities) == 3
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.0, abs=1e-10)
    assert probabilities[2] == pytest.approx(0.0, abs=1e-10)

def test_measurement_statistics_povm_probabilities_sum_to_one_s0_15_s0_15_s0_15_s0_15_s0_15():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_ops_qubit()
    _, probabilities = measurement_statistics_povm(state, ops)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_povm_custom_tol_s0_16_s0_16_s0_16_s0_16_s0_16():
    state = basis(2, 0)
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops, tol=1e-06)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_eigenstate_of_sigmaz_s0_17_s0_17_s0_17_s0_17_s0_17():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) >= 1
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_superposition_sigmaz_s0_18_s0_18_s0_18_s0_18_s0_18():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)
    assert len(values) == 2
    assert sorted(values) == pytest.approx([-1.0, 1.0], abs=1e-10)
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)

def test_measurement_statistics_observable_density_matrix_state_s0_19_s0_19_s0_19_s0_19_s0_19():
    state = basis(2, 0) * basis(2, 0).dag()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_mixed_density_matrix_s0_20_s0_20_s0_20_s0_20_s0_20():
    state = (basis(2, 0) * basis(2, 0).dag() + basis(2, 1) * basis(2, 1).dag()) / 2
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)
    assert len(values) == 2
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)

def test_measurement_statistics_observable_degenerate_eigenvalues_s0_21_s0_21_s0_21_s0_21_s0_21():
    """Identity operator has degenerate eigenvalues."""
    state = basis(2, 0)
    op = identity(2)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-10)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_custom_tol_s0_22_s0_22_s0_22_s0_22_s0_22():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=1e-08)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_invalid_op_raises_s0_23_s0_23_s0_23_s0_23_s0_23():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), 'not a Qobj')

def test_measure_observable_on_eigenstate_s0_24_s0_24_s0_24_s0_24_s0_24():
    """Measuring an eigenstate should always return the same eigenvalue."""
    state = basis(2, 0)
    op = sigmaz()
    eigenvalue, collapsed = measure_observable(state, op)
    assert eigenvalue == pytest.approx(1.0, abs=1e-10)
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_observable_on_superposition_ket_s0_25_s0_25_s0_25_s0_25_s0_25():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    eigenvalue, collapsed = measure_observable(state, op)
    assert eigenvalue in [pytest.approx(1.0), pytest.approx(-1.0)]
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_observable_on_density_matrix_s0_26_s0_26_s0_26_s0_26_s0_26():
    state = basis(2, 0) * basis(2, 0).dag()
    op = sigmaz()
    eigenvalue, collapsed = measure_observable(state, op)
    assert eigenvalue == pytest.approx(1.0, abs=1e-10)
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-10)

def test_measure_observable_returns_valid_eigenvalue_s0_27_s0_27_s0_27_s0_27_s0_27():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    eigenvalues, _, _ = measurement_statistics_observable(state, op)
    for _ in range(20):
        eigenvalue, collapsed = measure_observable(state, op)
        assert any((eigenvalue == pytest.approx(ev, abs=1e-10) for ev in eigenvalues))

def test_measure_observable_density_matrix_collapsed_s0_28_s0_28_s0_28_s0_28_s0_28():
    state = (basis(2, 0) * basis(2, 0).dag() + basis(2, 1) * basis(2, 1).dag()) / 2
    op = sigmaz()
    eigenvalue, collapsed = measure_observable(state, op)
    assert eigenvalue in [pytest.approx(1.0), pytest.approx(-1.0)]
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_on_eigenstate_s0_29_s0_29_s0_29_s0_29_s0_29():
    state = basis(2, 0)
    ops = _povm_ops_qubit()
    index, collapsed = measure_povm(state, ops)
    assert index == 0
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_returns_valid_index_s0_30_s0_30_s0_30_s0_30_s0_30():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_ops_qubit()
    for _ in range(20):
        index, collapsed = measure_povm(state, ops)
        assert index in [0, 1]
        assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_density_matrix_s0_31_s0_31_s0_31_s0_31_s0_31():
    state = basis(2, 0) * basis(2, 0).dag()
    ops = _povm_ops_qubit()
    index, collapsed = measure_povm(state, ops)
    assert index == 0
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_qutrit_s0_32_s0_32_s0_32_s0_32_s0_32():
    state = basis(3, 0)
    ops = _povm_ops_qutrit()
    index, collapsed = measure_povm(state, ops)
    assert index == 0
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_invalid_raises_s0_33_s0_33_s0_33_s0_33_s0_33():
    with pytest.raises(ValueError):
        measure_povm(basis(2, 0), [basis(2, 0).proj()])

def test_measurement_statistics_dispatch_observable_s0_34_s0_34_s0_34_s0_34_s0_34():
    """When ops is a Qobj, should dispatch to measurement_statistics_observable."""
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)
    assert len(values) == 2

def test_measurement_statistics_dispatch_povm_s0_35_s0_35_s0_35_s0_35_s0_35():
    """When ops is a list, should dispatch to measurement_statistics_povm."""
    state = basis(2, 0)
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert len(probabilities) == 2
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_dispatch_observable_density_matrix_s0_36_s0_36_s0_36_s0_36_s0_36():
    state = basis(2, 0) * basis(2, 0).dag()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_dispatch_povm_density_matrix_s0_37_s0_37_s0_37_s0_37_s0_37():
    state = basis(2, 0) * basis(2, 0).dag()
    ops = _povm_ops_qubit()
    collapsed_states, probabilities = measurement_statistics(state, ops)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_observable_s0_38_s0_38_s0_38_s0_38_s0_38():
    """When ops is a Qobj, should dispatch to measure_observable."""
    state = basis(2, 0)
    op = sigmaz()
    eigenvalue, collapsed = measure(state, op)
    assert eigenvalue == pytest.approx(1.0, abs=1e-10)
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_povm_s0_39_s0_39_s0_39_s0_39_s0_39():
    """When ops is a list, should dispatch to measure_povm."""
    state = basis(2, 0)
    ops = _povm_ops_qubit()
    index, collapsed = measure(state, ops)
    assert index == 0
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_observable_density_matrix_s0_40_s0_40_s0_40_s0_40_s0_40():
    state = basis(2, 0) * basis(2, 0).dag()
    op = sigmaz()
    eigenvalue, collapsed = measure(state, op)
    assert eigenvalue == pytest.approx(1.0, abs=1e-10)
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_povm_density_matrix_s0_41_s0_41_s0_41_s0_41_s0_41():
    state = basis(2, 0) * basis(2, 0).dag()
    ops = _povm_ops_qubit()
    index, collapsed = measure(state, ops)
    assert index == 0
    assert collapsed.tr() == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_observable_superposition_s0_42_s0_42_s0_42_s0_42_s0_42():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    eigenvalue, collapsed = measure(state, op)
    assert eigenvalue in [pytest.approx(1.0), pytest.approx(-1.0)]
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_dispatch_povm_superposition_s0_43_s0_43_s0_43_s0_43_s0_43():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_ops_qubit()
    index, collapsed = measure(state, ops)
    assert index in [0, 1]
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_povm_with_non_trivial_operators_s0_44_s0_44_s0_44_s0_44_s0_44():
    """POVM elements that are not simple projectors."""
    zero = basis(2, 0)
    one = basis(2, 1)
    ops = [zero, one]
    state = (zero + one).unit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measurement_statistics_observable_sigmax_s0_45_s0_45_s0_45_s0_45_s0_45():
    state = basis(2, 0)
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)
    assert sorted(values) == pytest.approx([-1.0, 1.0], abs=1e-10)
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)

def test_measure_povm_with_kets_s0_46_s0_46_s0_46_s0_46_s0_46():
    """measure_povm should accept kets as POVM elements."""
    state = basis(2, 0)
    ops = _povm_kets_qubit()
    index, collapsed = measure_povm(state, ops)
    assert index == 0
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_povm_three_outcomes_s0_47_s0_47_s0_47_s0_47_s0_47():
    """POVM with three outcomes on a qutrit."""
    state = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    ops = _povm_ops_qutrit()
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(probabilities) == 3
    for p in probabilities:
        assert p == pytest.approx(1.0 / 3.0, abs=1e-10)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-10)

def test_measure_observable_with_custom_tol_s0_48_s0_48_s0_48_s0_48_s0_48():
    state = (basis(2, 0) + basis(2, 1)).unit()
    op = sigmaz()
    eigenvalue, collapsed = measure_observable(state, op, tol=1e-08)
    assert eigenvalue in [pytest.approx(1.0), pytest.approx(-1.0)]
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)

def test_measure_povm_with_custom_tol_s0_49_s0_49_s0_49_s0_49_s0_49():
    state = (basis(2, 0) + basis(2, 1)).unit()
    ops = _povm_ops_qubit()
    index, collapsed = measure_povm(state, ops, tol=1e-08)
    assert index in [0, 1]
    assert collapsed.norm() == pytest.approx(1.0, abs=1e-10)
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, basis, qeye, identity, tensor, ket2dm

def test_verify_input_op_not_qobj_s1_1_s0_50_s0_50_s0_50_s0_50():
    from qutip.measurement import _verify_input
    state = basis(2, 0)
    with pytest.raises(TypeError, match='op must be a Qobj'):
        _verify_input('not_a_qobj', state)

def test_verify_input_op_not_operator_s1_2_s0_51_s0_51_s0_51_s0_51():
    from qutip.measurement import _verify_input
    op = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(op, state)

def test_verify_input_state_not_qobj_s1_3_s0_52_s0_52_s0_52_s0_52():
    from qutip.measurement import _verify_input
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        _verify_input(op, [1, 0])

def test_verify_input_ket_dims_mismatch_s1_4_s0_53_s0_53_s0_53_s0_53():
    from qutip.measurement import _verify_input
    op = sigmaz()
    state = basis(3, 0)
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_verify_input_density_matrix_dims_mismatch_s1_5_s0_54_s0_54_s0_54_s0_54():
    from qutip.measurement import _verify_input
    op = sigmaz()
    dm = ket2dm(basis(3, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, dm)

def test_verify_input_state_is_bra_s1_6_s0_55_s0_55_s0_55_s0_55():
    from qutip.measurement import _verify_input
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, bra)

def test_measurement_statistics_povm_ops_not_summing_to_identity_s1_7_s0_56_s0_56_s0_56_s0_56():
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 0) * basis(2, 0).dag()
    state = basis(2, 0)
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        from qutip.measurement import measurement_statistics_povm
        measurement_statistics_povm(state, [p0, p1])

def test_measurement_statistics_povm_ket_zero_probability_s1_8_s0_57_s0_57_s0_57_s0_57():
    from qutip.measurement import measurement_statistics_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, [p0, p1])
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_density_matrix_s1_9_s0_58_s0_58_s0_58_s0_58():
    from qutip.measurement import measurement_statistics_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    rho = ket2dm(basis(2, 0))
    collapsed, probs = measurement_statistics_povm(rho, [p0, p1])
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_input_converted_to_operators_s1_10_s0_59_s0_59_s0_59_s0_59():
    from qutip.measurement import measurement_statistics_povm
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, [k0, k1])
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_measurement_statistics_povm_custom_tol_s1_11_s0_60_s0_60_s0_60_s0_60():
    from qutip.measurement import measurement_statistics_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, [p0, p1], tol=10.0)
    assert all((p == 0.0 for p in probs))
    assert all((c is None for c in collapsed))

def test_measurement_statistics_observable_degenerate_eigenvalues_s1_12_s0_61_s0_61_s0_61_s0_61():
    from qutip.measurement import measurement_statistics_observable
    op = identity(2)
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_zero_probability_eigenvalue_s1_13_s0_62_s0_62_s0_62_s0_62():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_density_matrix_s1_14_s0_63_s0_63_s0_63_s0_63():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    rho = ket2dm(basis(2, 0))
    values, projectors, probabilities = measurement_statistics_observable(rho, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0)

def test_measurement_statistics_observable_equal_superposition_s1_15_s0_64_s0_64_s0_64_s0_64():
    from qutip.measurement import measurement_statistics_observable
    op = sigmaz()
    state = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert probabilities[0] == pytest.approx(0.5, abs=1e-10)
    assert probabilities[1] == pytest.approx(0.5, abs=1e-10)

def test_measure_observable_deterministic_s1_16_s0_65_s0_65_s0_65_s0_65():
    from qutip.measurement import measure_observable
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(1.0)
    overlap = new_state.overlap(state)
    assert abs(overlap) == pytest.approx(1.0)

def test_measure_observable_density_matrix_s1_17_s0_66_s0_66_s0_66_s0_66():
    from qutip.measurement import measure_observable
    op = sigmaz()
    rho = ket2dm(basis(2, 0))
    value, new_state = measure_observable(rho, op)
    assert value == pytest.approx(1.0)
    assert new_state.isoper

def test_measure_povm_deterministic_s1_18_s0_67_s0_67_s0_67_s0_67():
    from qutip.measurement import measure_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    index, new_state = measure_povm(state, [p0, p1])
    assert index == 0
    overlap = new_state.overlap(state)
    assert abs(overlap) == pytest.approx(1.0)

def test_measure_povm_density_matrix_s1_19_s0_68_s0_68_s0_68_s0_68():
    from qutip.measurement import measure_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    rho = ket2dm(basis(2, 0))
    index, new_state = measure_povm(rho, [p0, p1])
    assert index == 0
    assert new_state.isoper

def test_measurement_statistics_dispatch_observable_s1_20_s0_69_s0_69_s0_69_s0_69():
    from qutip.measurement import measurement_statistics
    op = sigmaz()
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)

def test_measurement_statistics_dispatch_povm_s1_21_s0_70_s0_70_s0_70_s0_70():
    from qutip.measurement import measurement_statistics
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    collapsed, probs = measurement_statistics(state, [p0, p1])
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_measure_dispatch_observable_s1_22_s0_71_s0_71_s0_71_s0_71():
    from qutip.measurement import measure
    op = sigmaz()
    state = basis(2, 0)
    value, new_state = measure(state, op)
    assert value == pytest.approx(1.0)

def test_measure_dispatch_povm_s1_23_s0_72_s0_72_s0_72_s0_72():
    from qutip.measurement import measure
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    index, new_state = measure(state, [p0, p1])
    assert index == 0

def test_measurement_statistics_povm_dm_nonhermitian_raises_s1_24_s0_73_s0_73_s0_73_s0_73():
    from qutip.measurement import measurement_statistics_povm
    dm = Qobj(np.array([[1j, 0], [0, 1]], dtype=complex))
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    with pytest.raises(TypeError, match='Not defined for non-hermitian'):
        measurement_statistics_povm(dm, [p0, p1])

def test_measurement_statistics_observable_nonhermitian_dm_raises_s1_25_s0_74_s0_74_s0_74_s0_74():
    from qutip.measurement import measurement_statistics_observable
    dm = Qobj(np.array([[1j, 0], [0, 1]], dtype=complex))
    op = sigmaz()
    with pytest.raises(TypeError, match='Not defined for non-hermitian'):
        measurement_statistics_observable(dm, op)

def test_measurement_statistics_povm_three_level_s1_26_s0_75_s0_75_s0_75_s0_75():
    from qutip.measurement import measurement_statistics_povm
    k0, k1, k2 = (basis(3, 0), basis(3, 1), basis(3, 2))
    p0 = k0 * k0.dag()
    p1 = k1 * k1.dag()
    p2 = k2 * k2.dag()
    state = k1
    collapsed, probs = measurement_statistics_povm(state, [p0, p1, p2])
    assert probs[0] == pytest.approx(0.0)
    assert probs[1] == pytest.approx(1.0)
    assert probs[2] == pytest.approx(0.0)
    assert collapsed[0] is None
    assert collapsed[2] is None

def test_measure_observable_three_level_s1_27_s0_76_s0_76_s0_76_s0_76():
    from qutip.measurement import measure_observable
    op = Qobj(np.diag([1.0, 2.0, 3.0]))
    state = basis(3, 1)
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(2.0)

def test_measure_povm_large_tol_all_zero_s1_28_s0_77_s0_77_s0_77_s0_77():
    from qutip.measurement import measurement_statistics_povm
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    collapsed, probs = measurement_statistics_povm(state, [p0, p1], tol=100.0)
    with pytest.raises(ValueError):
        np.random.choice(len(collapsed), p=probs)

def test_measure_dispatch_povm_passes_tol_s1_1_s0_78_s0_78_s0_78():
    """Verify that the tol parameter is forwarded to measure_povm via measure()."""
    import pytest
    from qutip.measurement import measure
    from qutip.core import basis
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    state = basis(2, 0)
    with pytest.raises(ValueError):
        measure(state, [p0, p1], tol=100.0)

def test_measurement_statistics_povm_dm_collapsed_states_are_normalized_s1_1_s0_79_s0_79():
    """Verify that collapsed states returned by _measurement_statistics_povm_dm are normalized."""
    import pytest
    from qutip.measurement import _measurement_statistics_povm_dm
    from qutip.core import basis, Qobj
    import numpy as np
    dm = 0.5 * basis(2, 0) * basis(2, 0).dag() + 0.5 * basis(2, 1) * basis(2, 1).dag()
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    collapsed, probs = _measurement_statistics_povm_dm(dm, [p0, p1])
    assert collapsed[0] is not None
    assert collapsed[1] is not None
    assert collapsed[0].tr() == pytest.approx(1.0)
    assert collapsed[1].tr() == pytest.approx(1.0)

def test_measurement_statistics_povm_ket_prob_exactly_equal_to_tol_s1_1_s0_80():
    """When p == tol, the original (>=) includes the state; the mutant (>) excludes it."""
    import pytest
    from qutip.measurement import _measurement_statistics_povm_ket
    from qutip.core import basis
    state = basis(2, 0)
    p0 = basis(2, 0) * basis(2, 0).dag()
    p1 = basis(2, 1) * basis(2, 1).dag()
    collapsed, probs = _measurement_statistics_povm_ket(state, [p0, p1], tol=1.0)
    assert collapsed[0] is not None
    assert probs[0] == pytest.approx(1.0)
    assert collapsed[1] is None
    assert probs[1] == pytest.approx(0.0)

# === Segment 1 ===
def test_verify_input_operator_with_mismatched_from_to_dims_s1_1():
    """An operator whose from_ and to_ dims differ should still be accepted
    when the state ket matches op._dims.from_ (original) but rejected by the
    mutant which incorrectly compares op._dims.to_ instead."""
    import numpy as np
    from qutip.core import Qobj, basis
    from qutip.measurement import _verify_input
    op = Qobj(np.ones((3, 2)), dims=[[3], [2]])
    state = basis(2, 0)
    _verify_input(op, state)
