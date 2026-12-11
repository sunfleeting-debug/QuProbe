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
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=42, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_fceg_r1_povm_ket_complex_phase_s4_1():
    psi = _complex_ket(seed=1, d=2)
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    assert len(states) == 2
    assert len(probs) == 2
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    v = psi.full().ravel()
    p0_ref = abs(v[0]) ** 2
    p1_ref = abs(v[1]) ** 2
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-09, atol=1e-12)
    for s, M in zip(states, [M0, M1]):
        if s is not None:
            np.testing.assert_allclose(s.norm(), 1.0, rtol=1e-09, atol=1e-12)
            ref = M.full() @ v
            ref = ref / np.linalg.norm(ref)
            np.testing.assert_allclose(np.outer(s.full().ravel(), s.full().ravel().conj()), np.outer(ref, ref.conj()), rtol=1e-07, atol=1e-09)

def test_fceg_r1_povm_dm_complex_mixed_s4_2():
    rho = _complex_rho(seed=2, d=2)
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(rho, [M0, M1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    R = rho.full()
    for M, p in zip([M0, M1], probs):
        Mf = M.full()
        p_ref = np.real(np.trace(Mf @ R @ Mf.conj().T))
        np.testing.assert_allclose(p, p_ref, rtol=1e-09, atol=1e-12)
    for s in states:
        if s is not None:
            S = s.full()
            np.testing.assert_allclose(S, S.conj().T, rtol=1e-09, atol=1e-12)
            np.testing.assert_allclose(np.trace(S), 1.0, rtol=1e-09, atol=1e-12)

def test_fceg_r1_observable_stats_complex_ket_s4_3():
    psi = _complex_ket(seed=3, d=2)
    U = _complex_unitary(seed=4, d=2)
    D = Qobj(np.diag([0.3, -1.7]).astype(complex), dims=[[2], [2]])
    A = U * D * U.dag()
    values, projectors, probs = measurement_statistics_observable(psi, A)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    Af = A.full()
    w, V = np.linalg.eigh(Af)
    v = psi.full().ravel()
    for val, proj, p in zip(values, projectors, probs):
        idx = int(np.argmin(np.abs(w - val)))
        vec = V[:, idx]
        P = np.outer(vec, vec.conj())
        p_ref = np.real(v.conj() @ P @ v)
        np.testing.assert_allclose(p, p_ref, rtol=1e-07, atol=1e-09)
        np.testing.assert_allclose(proj.full(), P, rtol=1e-07, atol=1e-09)

def test_fceg_r1_observable_stats_complex_dm_s4_4():
    rho = _complex_rho(seed=5, d=2)
    A = sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()
    values, projectors, probs = measurement_statistics_observable(rho, A)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    R = rho.full()
    for proj, p in zip(projectors, probs):
        Pf = proj.full()
        np.testing.assert_allclose(Pf @ Pf, Pf, rtol=1e-07, atol=1e-09)
        p_ref = np.real(np.trace(Pf @ R))
        np.testing.assert_allclose(p, p_ref, rtol=1e-07, atol=1e-09)

def test_fceg_r1_measure_observable_complex_ket_s4_5():
    np.random.seed(7)
    psi = _complex_ket(seed=6, d=2)
    A = sigmaz() + 0.5 * sigmax()
    val, state = measure_observable(psi, A)
    w = np.linalg.eigvalsh(A.full())
    assert np.min(np.abs(w - val)) < 1e-08
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-09, atol=1e-12)
    residual = A.full() @ state.full().ravel() - val * state.full().ravel()
    np.testing.assert_allclose(residual, 0, rtol=1e-07, atol=1e-09)

def test_fceg_r1_measure_povm_complex_ket_s4_6():
    np.random.seed(11)
    psi = _complex_ket(seed=8, d=2)
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    idx, state = measure_povm(psi, [M0, M1])
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-09, atol=1e-12)
    M = [M0, M1][idx]
    Mf = M.full()
    sf = state.full().ravel()
    np.testing.assert_allclose(Mf @ sf, sf, rtol=1e-07, atol=1e-09)

def test_fceg_r1_dispatch_consistency_s4_7():
    psi = _complex_ket(seed=9, d=2)
    A = sigmaz()
    vals, projs, probs = measurement_statistics(psi, A)
    vals2, projs2, probs2 = measurement_statistics_observable(psi, A)
    np.testing.assert_allclose(probs, probs2, rtol=1e-09, atol=1e-12)
    for p1, p2 in zip(projs, projs2):
        np.testing.assert_allclose(p1.full(), p2.full(), rtol=1e-09, atol=1e-12)
    M0 = basis(2, 0).proj()
    M1 = basis(2, 1).proj()
    s1, p1 = measurement_statistics(psi, [M0, M1])
    s2, p2 = measurement_statistics_povm(psi, [M0, M1])
    np.testing.assert_allclose(p1, p2, rtol=1e-09, atol=1e-12)

def test_fceg_r1_povm_complex_kraus_like_s4_8():
    psi = _complex_ket(seed=10, d=2)
    U = _complex_unitary(seed=12, d=2)
    M0 = U * basis(2, 0).proj()
    M1 = U * basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [M0, M1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    v = psi.full().ravel()
    for M, p in zip([M0, M1], probs):
        Mf = M.full()
        p_ref = np.linalg.norm(Mf @ v) ** 2
        np.testing.assert_allclose(p, p_ref, rtol=1e-09, atol=1e-12)

def test_fceg_r1_degenerate_observable_subspace_s4_9():
    psi = _complex_ket(seed=13, d=3)
    U = _complex_unitary(seed=14, d=3)
    D = Qobj(np.diag([1.0, 1.0, -1.0]).astype(complex), dims=[[3], [3]])
    A = U * D * U.dag()
    values, projectors, probs = measurement_statistics_observable(psi, A)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for val, proj in zip(values, projectors):
        if abs(val - 1.0) < 1e-06:
            Pf = proj.full()
            np.testing.assert_allclose(np.trace(Pf), 2.0, rtol=1e-07, atol=1e-09)
            np.testing.assert_allclose(Pf @ Pf, Pf, rtol=1e-07, atol=1e-09)
            np.testing.assert_allclose(A.full() @ Pf, 1.0 * Pf, rtol=1e-07, atol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s5(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def test_fceg_r2_povm_ket_ops_are_kets_s5_1():
    psi = _complex_ket_s5(seed=11, d=2)
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    st, p = measurement_statistics_povm(psi, [k0, k1])
    np.testing.assert_allclose(p, [abs(psi.full()[0, 0]) ** 2, abs(psi.full()[1, 0]) ** 2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(p), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_povm_not_summing_to_identity_raises_s5_2():
    psi = _complex_ket_s5(seed=3, d=2)
    M0 = Qobj(np.diag([0.5, 0.0]), dims=[[2], [2]])
    M1 = Qobj(np.diag([0.0, 0.5]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [M0, M1])

def test_fceg_r2_observable_degenerate_subspace_s5_3():
    psi = _complex_ket_s5(seed=5, d=2)
    op = Qobj(np.diag([1.0, 1.0]), dims=[[2], [2]])
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    P = projs[0].full()
    np.testing.assert_allclose(P, np.eye(2), rtol=1e-06, atol=1e-07)

def test_fceg_r2_observable_complex_ket_pauli_expectations_s5_4():
    psi = _complex_ket_s5(seed=13, d=2)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(sorted(vals), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    exp_val = sum((v * p for v, p in zip(vals, probs)))
    np.testing.assert_allclose(exp_val, expect(sigmaz(), psi), rtol=1e-06, atol=1e-07)

def test_fceg_r2_measure_observable_returns_valid_state_s5_5():
    np.random.seed(42)
    psi = _complex_ket_s5(seed=17, d=2)
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    residual = sigmaz() * state - val * state
    np.testing.assert_allclose(residual.full(), 0, atol=1e-06)

def test_fceg_r2_dispatch_equivalence_s5_6():
    psi = _complex_ket_s5(seed=23, d=2)
    v1, p1, pr1 = measurement_statistics(psi, sigmaz())
    v2, p2, pr2 = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pr1, pr2, rtol=1e-06, atol=1e-07)
    k0, k1 = (basis(2, 0), basis(2, 1))
    s1, q1 = measurement_statistics(psi, [k0, k1])
    s2, q2 = measurement_statistics_povm(psi, [k0, k1])
    np.testing.assert_allclose(q1, q2, rtol=1e-06, atol=1e-07)

def test_fceg_r2_measure_dispatch_equivalence_s5_7():
    np.random.seed(42)
    psi = _complex_ket_s5(seed=29, d=2)
    val, st = measure(psi, sigmaz())
    assert val in (-1.0, 1.0)
    idx, st2 = measure(psi, [basis(2, 0), basis(2, 1)])
    assert idx in (0, 1)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

def _complex_rho_s6(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _as_dm(state):
    """Normalize a returned post-measurement state to a density matrix."""
    if state is None:
        return None
    arr = state.full()
    if arr.ndim == 2 and arr.shape[1] == 1:
        return ket2dm(state)
    return state

def test_fceg_r2_povm_ket_vs_dm_consistency_s6_1():
    psi = _complex_ket_s6(seed=7, d=2)
    rho = ket2dm(psi)
    theta = 0.37
    c, s = (np.cos(theta), np.sin(theta))
    v0 = np.array([c, s * np.exp(1j * 0.73)])
    v1 = np.array([-s * np.exp(-1j * 0.73), c])
    M0 = Qobj(np.outer(v0, v0.conj()), dims=[[2], [2]])
    M1 = Qobj(np.outer(v1, v1.conj()), dims=[[2], [2]])
    ops = [M0, M1]
    st_k, p_k = measurement_statistics_povm(psi, ops)
    st_d, p_d = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(p_k, p_d, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sum(p_k), 1.0, rtol=1e-06, atol=1e-07)
    for sk, sd in zip(st_k, st_d):
        if sk is None:
            assert sd is None
        else:
            dm_k = _as_dm(sk)
            dm_d = _as_dm(sd)
            np.testing.assert_allclose(dm_k.full(), dm_d.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r2_measure_povm_returns_valid_index_s6_2():
    np.random.seed(42)
    psi = _complex_ket_s6(seed=19, d=2)
    M0 = ket2dm(basis(2, 0))
    M1 = ket2dm(basis(2, 1))
    idx, state = measure_povm(psi, [M0, M1])
    assert idx in (0, 1)
    expected = basis(2, 0) if idx == 0 else basis(2, 1)
    got = _as_dm(state)
    exp_dm = ket2dm(expected)
    np.testing.assert_allclose(got.full(), exp_dm.full(), rtol=1e-06, atol=1e-07)
