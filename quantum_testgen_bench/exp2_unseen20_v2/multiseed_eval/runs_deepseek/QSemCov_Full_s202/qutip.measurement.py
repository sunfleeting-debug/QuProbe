# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(42)

def test_povm_statistics_ket_computational_basis_s0_1():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert len(states) == 2
    assert len(probs) == 2
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)
    assert states[0].overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)
    assert states[1].overlap(basis(2, 1)) == pytest.approx(1.0, abs=1e-12)

def test_povm_statistics_ket_deterministic_s0_2():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == pytest.approx(0.0, abs=1e-12)
    assert states[0] is not None
    assert states[1] is None

def test_povm_statistics_dm_s0_3():
    rho = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert states[0].tr() == pytest.approx(1.0, abs=1e-12)
    assert states[1].tr() == pytest.approx(1.0, abs=1e-12)
    assert expect(basis(2, 0).proj(), states[0]) == pytest.approx(1.0, abs=1e-12)

def test_povm_statistics_ket_operators_input_s0_4():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)

def test_povm_statistics_not_summing_to_identity_raises_s0_5():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_povm_statistics_incompatible_dims_raises_s0_6():
    psi = basis(3, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_observable_statistics_sigmaz_plus_s0_7():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 2
    assert values[0] == pytest.approx(-1.0, abs=1e-12)
    assert values[1] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_sigmax_plus_s0_8():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, sigmax())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_dm_s0_9():
    rho = ket2dm(basis(2, 0))
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_degenerate_s0_10():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(psi, qeye(2))
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert projectors[0].tr() == pytest.approx(2.0, abs=1e-12)

def test_observable_statistics_incompatible_dims_raises_s0_11():
    psi = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, sigmaz())

def test_observable_statistics_non_qobj_raises_s0_12():
    psi = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))

def test_measure_observable_deterministic_s0_13():
    psi = basis(2, 0)
    val, state = measure_observable(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_dm_deterministic_s0_14():
    rho = ket2dm(basis(2, 0))
    val, state = measure_observable(rho, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.tr() == pytest.approx(1.0, abs=1e-12)
    assert expect(basis(2, 0).proj(), state) == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_random_returns_valid_s0_15():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_deterministic_s0_16():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx == 0
    assert state.overlap(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_random_valid_s0_17():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

def test_measure_povm_dm_s0_18():
    rho = ket2dm(basis(2, 0))
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure_povm(rho, ops)
    assert idx == 0
    assert state.tr() == pytest.approx(1.0, abs=1e-12)

def test_measurement_statistics_dispatch_observable_s0_19():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics(psi, sigmaz())
    assert len(values) == 2
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_measurement_statistics_dispatch_povm_s0_20():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics(psi, ops)
    assert len(states) == 2
    assert sum(probs) == pytest.approx(1.0, abs=1e-12)

def test_measure_dispatch_observable_s0_21():
    psi = basis(2, 0)
    val, state = measure(psi, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)

def test_measure_dispatch_povm_s0_22():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    idx, state = measure(psi, ops)
    assert idx == 0

def test_povm_statistics_tol_zero_probability_s0_23():
    psi = basis(2, 0)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None

def test_observable_statistics_tol_s0_24():
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz(), tol=1e-10)
    assert len(values) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s1():
    np.random.seed(42)

def test_povm_statistics_bell_state_s1_1():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    ops = [tensor(basis(2, 0).proj(), qeye(2)), tensor(basis(2, 1).proj(), qeye(2))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert probs[0] == pytest.approx(0.5, abs=1e-12)
    assert probs[1] == pytest.approx(0.5, abs=1e-12)
    assert states[0].overlap(tensor(basis(2, 0), basis(2, 0))) == pytest.approx(1.0, abs=1e-12)
    assert states[1].overlap(tensor(basis(2, 1), basis(2, 1))) == pytest.approx(1.0, abs=1e-12)

def test_observable_statistics_two_qubit_s1_2():
    psi = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), qeye(2))
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_measure_observable_two_qubit_s1_3():
    psi = tensor(basis(2, 0), basis(2, 0))
    op = tensor(sigmaz(), qeye(2))
    val, state = measure_observable(psi, op)
    assert val == pytest.approx(1.0, abs=1e-12)
    assert state.norm() == pytest.approx(1.0, abs=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s2():
    np.random.seed(42)

def test_verify_input_op_not_operator_raises_valueerror_s2_1():
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_state_not_qobj_raises_typeerror_s2_2():
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a qobj', op)

def test_verify_input_dm_dims_mismatch_raises_valueerror_s2_3():
    op = Qobj(np.eye(4), dims=[[4], [4]])
    state = ket2dm(basis(2, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_verify_input_state_neither_ket_nor_oper_raises_valueerror_s2_4():
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_complex_probability_real_part_s2_5():
    op = sigmaz()
    tol = 0.001
    nh = np.array([[1.0, 1e-06j], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probabilities[0])

def test_measurement_statistics_observable_ket_basic_s2_6():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [pytest.approx(1.0)]
    assert projectors[0] == ket2dm(basis(2, 0))

def test_measurement_statistics_povm_dm_complex_trace_realified_s2_7():
    tol = 0.001
    nh = np.array([[1.0, 1e-06j], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    collapsed, probs = measurement_statistics_povm(state, ops, tol=tol)
    assert len(collapsed) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probs[0])

def test_measurement_statistics_povm_dm_standard_s2_8():
    state = ket2dm(basis(2, 0))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] == ket2dm(basis(2, 0))
    assert collapsed[1] is None

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

@pytest.fixture(autouse=True)
def _seed_s3():
    np.random.seed(42)

def test_verify_input_op_not_operator_raises_valueerror_s3_1():
    ket = basis(2, 0)
    state = basis(2, 0)
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        measurement_statistics_observable(state, ket)

def test_verify_input_state_not_qobj_raises_typeerror_s3_2():
    op = sigmaz()
    with pytest.raises(TypeError, match='state must be a Qobj'):
        measurement_statistics_observable('not a qobj', op)

def test_verify_input_dm_dims_mismatch_raises_valueerror_s3_3():
    op = Qobj(np.eye(4), dims=[[4], [4]])
    state = ket2dm(basis(2, 0))
    with pytest.raises(ValueError, match='op and state dims should match'):
        measurement_statistics_observable(state, op)

def test_verify_input_state_neither_ket_nor_oper_raises_valueerror_s3_4():
    op = sigmaz()
    bra = basis(2, 0).dag()
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        measurement_statistics_observable(bra, op)

def test_measurement_statistics_observable_nonhermitian_dm_raises_s3_5():
    op = sigmaz()
    nh = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_observable_complex_probability_real_part_s3_6():
    op = sigmaz()
    tol = 0.001
    nh = np.array([[1.0 + 1e-06j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=tol)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probabilities[0])

def test_measurement_statistics_observable_ket_basic_s3_7():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [pytest.approx(1.0)]
    assert projectors[0] == ket2dm(basis(2, 0))

def test_measurement_statistics_povm_dm_nonhermitian_raises_s3_8():
    nh = np.array([[1.0 + 0.5j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    with pytest.raises(TypeError, match='Not defined for non-hermitian density matrix'):
        measurement_statistics_povm(state, ops)

def test_measurement_statistics_povm_dm_complex_trace_realified_s3_9():
    tol = 0.001
    nh = np.array([[1.0 + 1e-06j, 0.0], [0.0, 0.0]], dtype=complex)
    state = Qobj(nh, dims=[[2], [2]])
    ops = [qeye(2)]
    collapsed, probs = measurement_statistics_povm(state, ops, tol=tol)
    assert len(collapsed) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-06)
    assert not np.iscomplexobj(probs[0])

def test_measurement_statistics_povm_dm_standard_s3_10():
    state = ket2dm(basis(2, 0))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    collapsed, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert collapsed[0] == ket2dm(basis(2, 0))
    assert collapsed[1] is None

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_rho(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(d=2, seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def _complex_ket(d=2, seed=3):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def test_qsc_r1_povm_dm_dag_non_identity_s4_1():
    """L123: op * density_mat * op.dag() must use a genuinely non-Hermitian op
    so that op.dag() != op and the collapsed state differs from op*rho*op."""
    d = 2
    rho = _complex_rho(d, seed=11)
    rng = np.random.default_rng(123)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U = _complex_unitary(d, seed=5)
    p = 0.37
    D = np.diag([np.sqrt(p), np.sqrt(1 - p)])
    K0 = Qobj(D @ U.full(), dims=[[d], [d]])
    K1 = Qobj(np.diag([np.sqrt(1 - p), np.sqrt(p)]) @ U.full(), dims=[[d], [d]])
    assert not np.allclose(K0.full(), K0.dag().full())
    ops = [K0, K1]
    states, probs = measurement_statistics_povm(rho, ops)
    for i, K in enumerate(ops):
        Kf = K.full()
        st_ref = Kf @ rho.full() @ Kf.conj().T
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    K0f = K0.full()
    wrong = K0f @ rho.full() @ K0f
    wrong = wrong / np.trace(wrong)
    assert not np.allclose(states[0].full(), wrong, rtol=0.0001, atol=1e-05)

def test_qsc_r1_povm_ket_dag_non_identity_s4_2():
    """L179: E = [op.dag() * op] must be exercised with non-Hermitian ops so
    op.dag() != op and the identity-sum check is non-trivial."""
    d = 2
    psi = _complex_ket(d, seed=17)
    U = _complex_unitary(d, seed=9)
    p = 0.42
    D0 = np.diag([np.sqrt(p), np.sqrt(1 - p)])
    D1 = np.diag([np.sqrt(1 - p), np.sqrt(p)])
    K0 = Qobj(D0 @ U.full(), dims=[[d], [d]])
    K1 = Qobj(D1 @ U.full(), dims=[[d], [d]])
    assert not np.allclose(K0.full(), K0.dag().full())
    ops = [K0, K1]
    states, probs = measurement_statistics_povm(psi, ops)
    for i, K in enumerate(ops):
        Kf = K.full()
        v = Kf @ psi.full()
        p_ref = float(np.real(np.vdot(v, v)))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(states[i].full(), v / np.sqrt(p_ref), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    E_sum = K0.dag().full() @ K0.full() + K1.dag().full() @ K1.full()
    np.testing.assert_allclose(E_sum, np.eye(d), rtol=1e-06, atol=1e-07)
    wrong_sum = K0.full() @ K0.full() + K1.full() @ K1.full()
    assert not np.allclose(wrong_sum, np.eye(d), rtol=0.0001, atol=1e-05)

def test_qsc_r1_povm_ket_ops_as_kets_s4_3():
    """When ops are kets, measurement_statistics_povm converts them via
    op * op.dag(); exercise with complex-phase kets."""
    d = 2
    psi = _complex_ket(d, seed=21)
    U = _complex_unitary(d, seed=13)
    k0 = Qobj(U.full()[:, 0].reshape(d, 1), dims=[[d], [1]])
    k1 = Qobj(U.full()[:, 1].reshape(d, 1), dims=[[d], [1]])
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    for i, k in enumerate([k0, k1]):
        v = k.full()
        p_ref = float(np.real(np.vdot(v, psi.full()) * np.conj(np.vdot(v, psi.full()))))
        amp = np.vdot(v, psi.full())
        p_ref = float(np.abs(amp) ** 2)
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_povm_not_summing_to_identity_raises_s4_4():
    d = 2
    psi = _complex_ket(d, seed=31)
    K0 = Qobj(np.diag([0.5, 0.5]), dims=[[d], [d]])
    K1 = Qobj(np.diag([0.5, 0.5]), dims=[[d], [d]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [K0, K1])

def test_qsc_r1_povm_zero_probability_gives_none_s4_5():
    d = 2
    psi = basis(2, 0)
    K0 = Qobj(np.diag([1.0, 0.0]), dims=[[d], [d]])
    K1 = Qobj(np.diag([0.0, 1.0]), dims=[[d], [d]])
    states, probs = measurement_statistics_povm(psi, [K0, K1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-06, atol=1e-07)
    assert states[1] is None

def test_qsc_r1_povm_dm_zero_probability_gives_none_s4_6():
    d = 2
    rho = ket2dm(basis(2, 1))
    K0 = Qobj(np.diag([1.0, 0.0]), dims=[[d], [d]])
    K1 = Qobj(np.diag([0.0, 1.0]), dims=[[d], [d]])
    states, probs = measurement_statistics_povm(rho, [K0, K1])
    np.testing.assert_allclose(probs[0], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[1], 1.0, rtol=1e-06, atol=1e-07)
    assert states[0] is None

def test_qsc_r1_observable_statistics_complex_ket_s4_7():
    """Observable with complex eigenvectors (Y-like) on a complex-phase ket."""
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex).reshape(2, 1), dims=[[2], [1]])
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(psi, op)
    evals, evecs = op.eigenstates()
    for val, proj, prob in zip(values, projectors, probs):
        Pf = proj.full()
        np.testing.assert_allclose(Pf, Pf.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(Pf @ Pf, Pf, rtol=1e-06, atol=1e-07)
        p_ref = float(np.real(np.vdot(psi.full(), Pf @ psi.full())))
        np.testing.assert_allclose(prob, p_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_val, expect(op, psi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_statistics_complex_dm_s4_8():
    rho = _complex_rho(2, seed=41)
    op = sigmay()
    values, projectors, probs = measurement_statistics_observable(rho, op)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_val, expect(op, rho), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_observable_degenerate_grouping_s4_9():
    """Degenerate observable: identity has a single eigenvalue group."""
    psi = _complex_ket(2, seed=51)
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(psi, op)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_ket_s4_10():
    np.random.seed(0)
    psi = _complex_ket(2, seed=61)
    op = sigmay()
    val, state = measure_observable(psi, op)
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose((op * state).full(), val * state.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_observable_dm_s4_11():
    np.random.seed(1)
    rho = _complex_rho(2, seed=71)
    op = sigmay()
    val, state = measure_observable(rho, op)
    assert val in (-1.0, 1.0)
    Pf = state.full()
    np.testing.assert_allclose(Pf @ Pf, Pf, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(Pf), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(op.full() @ Pf, Pf @ op.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_ket_s4_12():
    np.random.seed(2)
    psi = _complex_ket(2, seed=81)
    U = _complex_unitary(2, seed=15)
    p = 0.3
    K0 = Qobj(np.diag([np.sqrt(p), np.sqrt(1 - p)]) @ U.full(), dims=[[2], [2]])
    K1 = Qobj(np.diag([np.sqrt(1 - p), np.sqrt(p)]) @ U.full(), dims=[[2], [2]])
    idx, state = measure_povm(psi, [K0, K1])
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_povm_dm_s4_13():
    np.random.seed(3)
    rho = _complex_rho(2, seed=91)
    U = _complex_unitary(2, seed=19)
    p = 0.3
    K0 = Qobj(np.diag([np.sqrt(p), np.sqrt(1 - p)]) @ U.full(), dims=[[2], [2]])
    K1 = Qobj(np.diag([np.sqrt(1 - p), np.sqrt(p)]) @ U.full(), dims=[[2], [2]])
    idx, state = measure_povm(rho, [K0, K1])
    assert idx in (0, 1)
    np.testing.assert_allclose(np.trace(state.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dispatch_measurement_statistics_s4_14():
    psi = _complex_ket(2, seed=101)
    op = sigmay()
    res_obs = measurement_statistics(psi, op)
    assert len(res_obs) == 3
    K0 = Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]])
    K1 = Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])
    res_povm = measurement_statistics(psi, [K0, K1])
    assert len(res_povm) == 2

def test_qsc_r1_dispatch_measure_s4_15():
    np.random.seed(4)
    psi = _complex_ket(2, seed=111)
    op = sigmay()
    val, state = measure(psi, op)
    assert val in (-1.0, 1.0)
    K0 = Qobj(np.diag([1.0, 0.0]), dims=[[2], [2]])
    K1 = Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])
    idx, state2 = measure(psi, [K0, K1])
    assert idx in (0, 1)

def test_qsc_r1_verify_input_dim_mismatch_s4_16():
    psi = _complex_ket(3, seed=131)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [qeye(2)])

def test_qsc_r1_verify_input_non_oper_s4_17():
    psi = _complex_ket(2, seed=141)
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [psi])

def test_qsc_r1_observable_d3_complex_s4_18():
    d = 3
    psi = _complex_ket(d, seed=161)
    rng = np.random.default_rng(171)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    op = Qobj(H, dims=[[d], [d]])
    values, projectors, probs = measurement_statistics_observable(psi, op)
    exp_val = sum((v * p for v, p in zip(values, probs)))
    np.testing.assert_allclose(exp_val, expect(op, psi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_complex_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _phase_dm():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(np.outer(psi, psi.conj()), dims=[[2], [2]])

def _generic_povm(seed=7):
    """A 3-outcome POVM on a qubit built from a generic complex unitary."""
    U = _rand_complex_unitary(3, seed=seed)
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    Q, R = np.linalg.qr(Z)
    V = Q[:, :2]
    ops = []
    for k in range(3):
        row = V[k, :].reshape(1, 2)
        M = np.outer(row.conj().ravel(), row.ravel())
        ops.append(Qobj(M, dims=[[2], [2]]))
    return ops

def test_qsc_r2_povm_statistics_ket_ops_are_kets_s5_1():
    """[O4] When POVM ops are given as kets, they are converted to projectors
    op*op.dag() and statistics match the projector-based reference."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    U = _rand_complex_unitary(2, seed=23)
    kets = [Qobj(U[:, k].reshape(-1, 1), dims=[[2], [1]]) for k in range(2)]
    states, probs = measurement_statistics_povm(state, kets)
    ref_probs = [abs(np.vdot(U[:, k], psi)) ** 2 for k in range(2)]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for k in range(2):
        if ref_probs[k] > 1e-12:
            ref_vec = U[:, k] * np.vdot(U[:, k], psi) / np.sqrt(ref_probs[k])
            got = states[k].full().ravel()
            np.testing.assert_allclose(got, ref_vec, rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_zero_probability_returns_none_s5_2():
    """[O4] A POVM outcome with zero probability yields None state and 0 prob."""
    state = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1)), Qobj(np.zeros((2, 2)), dims=[[2], [2]])]
    states, probs = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    assert states[2] is None
    np.testing.assert_allclose(states[0].full().ravel(), [1.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_povm_not_summing_to_identity_raises_s5_3():
    """[O4] POVM operators not summing to identity raise ValueError."""
    state = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 0))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)

def test_qsc_r2_observable_statistics_complex_phase_ket_s5_4():
    """[I1][O1] Observable statistics on a complex-phase ket: eigenvalues,
    projectors, and probabilities against first-principles reference."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    for k in range(2):
        v = evecs[:, k]
        ref_probs.append(abs(np.vdot(v, psi)) ** 2)
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, evals, rtol=1e-06, atol=1e-07)
    for k in range(2):
        P = projectors[k].full()
        v = evecs[:, k]
        ref_P = np.outer(v, v.conj())
        np.testing.assert_allclose(P, ref_P, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_statistics_complex_dm_s5_5():
    """[I2][O1] Observable statistics on a complex non-diagonal density matrix."""
    rho = _rand_complex_dm(2, seed=29)
    state = Qobj(rho, dims=[[2], [2]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    evals, evecs = np.linalg.eigh(H)
    ref_probs = []
    for k in range(2):
        v = evecs[:, k]
        P = np.outer(v, v.conj())
        ref_probs.append(np.real(np.trace(P @ rho)))
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(values, evals, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_degenerate_eigenvalue_grouping_s5_6():
    """[O1] Degenerate eigenvalues are grouped: a single value (mean) and a
    single projector spanning the degenerate subspace."""
    H = np.diag([1.0, 1.0, -2.0]).astype(complex)
    op = Qobj(H, dims=[[3], [3]])
    psi = np.array([0.5, 0.5j, np.sqrt(0.5)], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[3], [1]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 2
    np.testing.assert_allclose(sorted(values), [-2.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    idx_deg = int(np.argmin(np.abs(np.array(values) - 1.0)))
    P_deg = projectors[idx_deg].full()
    np.testing.assert_allclose(P_deg, np.diag([1.0, 1.0, 0.0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[idx_deg], 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_observable_zero_probability_outcome_dropped_s5_7():
    """[O4] Eigenvalues with zero probability are omitted from the output."""
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    np.testing.assert_allclose(values, [1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_collapse_ket_s5_8():
    """[O1] measure_observable collapses a complex-phase ket onto an
    eigenstate of the observable; the returned state is normalized and
    consistent with the returned eigenvalue."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    evals, evecs = np.linalg.eigh(H)
    for _ in range(20):
        val, out = measure_observable(state, op)
        assert np.min(np.abs(evals - val)) < 1e-06
        v = out.full().ravel()
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(H @ v, val * v, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_collapse_dm_s5_9():
    """[O1] measure_observable on a density matrix returns a rank-1
    projector onto an eigenstate of the observable."""
    np.random.seed(42)
    rho = _rand_complex_dm(2, seed=31)
    state = Qobj(rho, dims=[[2], [2]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    evals, evecs = np.linalg.eigh(H)
    for _ in range(20):
        val, out = measure_observable(state, op)
        assert np.min(np.abs(evals - val)) < 1e-06
        M = out.full()
        np.testing.assert_allclose(np.trace(M), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(M, M.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(np.trace(M @ M), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(H @ M, val * M, rtol=1e-06, atol=1e-07)

def test_qsc_r2_verify_input_type_errors_s5_10():
    """[O4] _verify_input raises TypeError for non-Qobj op or state."""
    from qutip.measurement import _verify_input
    state = basis(2, 0)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), state)
    with pytest.raises(TypeError):
        _verify_input(sigmaz(), np.array([1.0, 0.0]))

def test_qsc_r2_verify_input_value_errors_s5_11():
    """[O4] _verify_input raises ValueError for incompatible dims / bad state."""
    from qutip.measurement import _verify_input
    with pytest.raises(ValueError):
        _verify_input(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        _verify_input(Qobj(np.eye(3), dims=[[3], [3]]), basis(2, 0))
    with pytest.raises(ValueError):
        _verify_input(Qobj(np.eye(3), dims=[[3], [3]]), Qobj(np.eye(2), dims=[[2], [2]]))
    with pytest.raises(ValueError):
        _verify_input(sigmaz(), basis(2, 0).dag())

def test_qsc_r2_povm_two_qubit_complex_dm_s5_12():
    """[I2][I5][O1] POVM statistics on a 2-qubit complex density matrix."""
    rho = _rand_complex_dm(4, seed=59)
    state = Qobj(rho, dims=[[2, 2], [2, 2]])
    U = _rand_complex_unitary(4, seed=61)
    ops = []
    for k in range(4):
        v = U[:, k]
        ops.append(Qobj(np.outer(v, v.conj()), dims=[[2, 2], [2, 2]]))
    states, probs = measurement_statistics_povm(state, ops)
    ref_probs = [np.real(np.trace(np.outer(U[:, k], U[:, k].conj()) @ rho)) for k in range(4)]
    np.testing.assert_allclose(probs, ref_probs, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for k in range(4):
        if ref_probs[k] > 1e-12:
            P = np.outer(U[:, k], U[:, k].conj())
            ref_rho = P @ rho @ P / ref_probs[k]
            np.testing.assert_allclose(states[k].full(), ref_rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_measurement_statistics_observable_basis_covariance_s5_13():
    """[O2] Observable statistics are covariant under a complex unitary
    basis change: measuring V H V^dag on V|psi> gives the same probabilities
    and eigenvalues as measuring H on |psi>."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    V = _rand_complex_unitary(2, seed=67)
    psi2 = V @ psi
    state2 = Qobj(psi2.reshape(-1, 1), dims=[[2], [1]])
    H2 = V @ H @ V.conj().T
    op2 = Qobj(H2, dims=[[2], [2]])
    v1, p1, pr1 = measurement_statistics_observable(state, op)
    v2, p2, pr2 = measurement_statistics_observable(state2, op2)
    o1 = np.argsort(v1)
    o2 = np.argsort(v2)
    np.testing.assert_allclose(np.array(v1)[o1], np.array(v2)[o2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.array(pr1)[o1], np.array(pr2)[o2], rtol=1e-06, atol=1e-07)

def test_qsc_r2_measure_observable_round_trip_identity_s5_14():
    """[O3] Measuring an observable on a state that is already an eigenstate
    returns that eigenvalue deterministically and leaves the state unchanged."""
    np.random.seed(42)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    for _ in range(10):
        val, out = measure_observable(state, sigmay())
        np.testing.assert_allclose(val, 1.0, rtol=1e-06, atol=1e-07)
        got = out.full().ravel()
        np.testing.assert_allclose(np.outer(got, got.conj()), np.outer(psi, psi.conj()), rtol=1e-06, atol=1e-07)
