# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmaz, sigmax, qeye, ket2dm, tensor, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture
def ket0():
    return basis(2, 0)

@pytest.fixture
def ket1():
    return basis(2, 1)

@pytest.fixture
def plus_ket():
    return (basis(2, 0) + basis(2, 1)).unit()

@pytest.fixture
def dm0(ket0):
    return ket2dm(ket0)

@pytest.fixture
def dm_plus(plus_ket):
    return ket2dm(plus_ket)

@pytest.fixture
def sz():
    return sigmaz()

@pytest.fixture
def sx():
    return sigmax()

@pytest.fixture
def z_projectors():
    return [basis(2, 0).proj(), basis(2, 1).proj()]

def test_measurement_statistics_observable_ket_eigenstates_s0_1_s0_1_s0_1(ket0, sz):
    values, projectors, probabilities = measurement_statistics_observable(ket0, sz)
    assert len(values) == len(projectors) == len(probabilities)
    assert values == [1.0]
    assert probabilities == [1.0]
    assert projectors[0] == basis(2, 0).proj()

def test_measurement_statistics_observable_ket_superposition_s0_2_s0_2_s0_2(plus_ket, sz):
    values, projectors, probabilities = measurement_statistics_observable(plus_ket, sz)
    assert len(values) == 2
    assert sorted(values) == [-1.0, 1.0]
    assert np.allclose(probabilities, [0.5, 0.5])

def test_measurement_statistics_observable_dm_s0_3_s0_3_s0_3(dm_plus, sz):
    values, projectors, probabilities = measurement_statistics_observable(dm_plus, sz)
    assert len(values) == 2
    assert np.allclose(probabilities, [0.5, 0.5])

def test_measurement_statistics_observable_degenerate_s0_4_s0_4_s0_4(sx):
    state = basis(2, 0)
    values, projectors, probabilities = measurement_statistics_observable(state, sx)
    assert np.allclose(probabilities, [0.5, 0.5])

def test_measurement_statistics_observable_identity_s0_5_s0_5_s0_5(ket0):
    values, projectors, probabilities = measurement_statistics_observable(ket0, qeye(2))
    assert len(values) == 1
    assert np.isclose(probabilities[0], 1.0)
    assert np.isclose(values[0], 1.0)

def test_measurement_statistics_observable_tol_s0_6_s0_6_s0_6(plus_ket, sz):
    values, projectors, probabilities = measurement_statistics_observable(plus_ket, sz, tol=1e-10)
    assert len(values) == 2

def test_measurement_statistics_povm_ket_s0_7_s0_7_s0_7(ket0, z_projectors):
    collapsed, probs = measurement_statistics_povm(ket0, z_projectors)
    assert len(collapsed) == 2
    assert np.isclose(probs[0], 1.0)
    assert np.isclose(probs[1], 0.0)
    assert collapsed[0] is not None
    assert collapsed[1] is None

def test_measurement_statistics_povm_ket_superposition_s0_8_s0_8_s0_8(plus_ket, z_projectors):
    collapsed, probs = measurement_statistics_povm(plus_ket, z_projectors)
    assert np.allclose(probs, [0.5, 0.5])
    assert collapsed[0] is not None
    assert collapsed[1] is not None

def test_measurement_statistics_povm_dm_s0_9_s0_9_s0_9(dm_plus, z_projectors):
    collapsed, probs = measurement_statistics_povm(dm_plus, z_projectors)
    assert np.allclose(probs, [0.5, 0.5])
    assert collapsed[0] is not None
    assert collapsed[1] is not None

def test_measurement_statistics_povm_ket_operators_s0_10_s0_10_s0_10(ket0):
    ops = [basis(2, 0), basis(2, 1)]
    collapsed, probs = measurement_statistics_povm(ket0, ops)
    assert np.isclose(probs[0], 1.0)
    assert np.isclose(probs[1], 0.0)

def test_measurement_statistics_povm_not_sum_to_identity_s0_11_s0_11_s0_11(ket0):
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(ket0, ops)

def test_measurement_statistics_povm_invalid_op_type_s0_12_s0_12_s0_12(ket0):
    with pytest.raises((TypeError, AttributeError)):
        measurement_statistics_povm(ket0, [1, 2])

def test_measurement_statistics_povm_invalid_state_type_s0_13_s0_13_s0_13(z_projectors):
    with pytest.raises(TypeError):
        measurement_statistics_povm('not a state', z_projectors)

def test_measure_observable_ket_s0_14_s0_14_s0_14(ket0, sz):
    value, state = measure_observable(ket0, sz)
    assert np.isclose(value, 1.0)
    assert state.isket
    assert state == basis(2, 0)

def test_measure_observable_dm_s0_15_s0_15_s0_15(dm0, sz):
    value, state = measure_observable(dm0, sz)
    assert np.isclose(value, 1.0)
    assert state.isoper

def test_measure_observable_superposition_s0_16_s0_16_s0_16(plus_ket, sz):
    value, state = measure_observable(plus_ket, sz)
    assert value in (1.0, -1.0)
    assert state.isket

def test_measure_povm_ket_s0_17_s0_17_s0_17(ket0, z_projectors):
    index, state = measure_povm(ket0, z_projectors)
    assert index == 0
    assert state is not None

def test_measure_povm_dm_s0_18_s0_18_s0_18(dm0, z_projectors):
    index, state = measure_povm(dm0, z_projectors)
    assert index == 0
    assert state is not None

def test_measure_povm_superposition_s0_19_s0_19_s0_19(plus_ket, z_projectors):
    index, state = measure_povm(plus_ket, z_projectors)
    assert index in (0, 1)
    assert state is not None

def test_measurement_statistics_dispatch_observable_s0_20_s0_20_s0_20(ket0, sz):
    result = measurement_statistics(ket0, sz)
    assert len(result) == 3

def test_measurement_statistics_dispatch_povm_s0_21_s0_21_s0_21(ket0, z_projectors):
    result = measurement_statistics(ket0, z_projectors)
    assert len(result) == 2

def test_measure_dispatch_observable_s0_22_s0_22_s0_22(ket0, sz):
    value, state = measure(ket0, sz)
    assert np.isclose(value, 1.0)

def test_measure_dispatch_povm_s0_23_s0_23_s0_23(ket0, z_projectors):
    index, state = measure(ket0, z_projectors)
    assert index == 0

def test_verify_input_op_not_qobj_s0_24_s0_24_s0_24(ket0):
    with pytest.raises(TypeError):
        measurement_statistics_observable(ket0, 'not a qobj')

def test_verify_input_state_not_qobj_s0_25_s0_25_s0_25(sz):
    with pytest.raises(TypeError):
        measurement_statistics_observable('not a qobj', sz)

def test_verify_input_op_not_operator_s0_26_s0_26_s0_26(ket0):
    with pytest.raises(ValueError):
        measurement_statistics_observable(ket0, basis(2, 0))

def test_verify_input_dimension_mismatch_s0_27_s0_27_s0_27():
    state = tensor(basis(2, 0), basis(2, 0))
    op = sigmaz()
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, op)

def test_verify_input_dm_dimension_mismatch_s0_28_s0_28_s0_28():
    state = tensor(ket2dm(basis(2, 0)), ket2dm(basis(2, 0)))
    op = sigmaz()
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_observable_tensor_s0_29_s0_29_s0_29():
    state = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert np.isclose(probabilities[0], 1.0)
    assert np.isclose(values[0], 1.0)

def test_measurement_statistics_povm_tensor_s0_30_s0_30_s0_30():
    state = tensor(basis(2, 0), basis(2, 0))
    ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(probs[0], 1.0)
    assert np.isclose(probs[1], 0.0)

def test_povm_probabilities_sum_to_one_s0_31_s0_31_s0_31(plus_ket, z_projectors):
    _, probs = measurement_statistics_povm(plus_ket, z_projectors)
    assert np.isclose(sum(probs), 1.0)

def test_observable_probabilities_sum_to_one_s0_32_s0_32_s0_32(plus_ket, sz):
    _, _, probs = measurement_statistics_observable(plus_ket, sz)
    assert np.isclose(sum(probs), 1.0)

def test_observable_probabilities_sum_to_one_dm_s0_33_s0_33_s0_33(dm_plus, sz):
    _, _, probs = measurement_statistics_observable(dm_plus, sz)
    assert np.isclose(sum(probs), 1.0)
import numpy as np
import pytest
from qutip import basis, ket2dm
from qutip.measurement import measurement_statistics_povm

def test_measurement_statistics_povm_dm_probability_equal_to_tol_s1_1_s0_34():
    tol = 0.25
    dm = ket2dm(basis(2, 0))
    m0 = np.sqrt(0.75) * basis(2, 0).proj()
    m1 = np.sqrt(0.25) * basis(2, 0).proj()
    m2 = basis(2, 1).proj()
    collapsed, probs = measurement_statistics_povm(dm, [m0, m1, m2], tol=tol)
    assert probs[1] == pytest.approx(tol)
    assert collapsed[1] is not None

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, ket2dm
from qutip.measurement import measurement_statistics_povm

def test_measurement_statistics_povm_ket_probability_equal_to_tol_s1_1():
    tol = 0.25
    ket = basis(2, 0)
    m0 = np.sqrt(0.75) * basis(2, 0).proj()
    m1 = np.sqrt(0.25) * basis(2, 0).proj()
    m2 = basis(2, 1).proj()
    collapsed, probs = measurement_statistics_povm(ket, [m0, m1, m2], tol=tol)
    assert probs[1] == pytest.approx(tol)
    assert collapsed[1] is not None
