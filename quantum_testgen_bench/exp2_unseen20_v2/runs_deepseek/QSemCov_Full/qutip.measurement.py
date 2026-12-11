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

def _complex_povm_pair(d=2, seed=7):
    """Return a 2-element POVM {E0, E1} with E0 = M M^dag (M complex non-Hermitian),
    E1 = I - E0, both PSD.  M is chosen so M != M.dag() strictly."""
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    E0 = M @ M.conj().T
    w = np.linalg.eigvalsh(E0)
    E0 = E0 / (2.0 * w.max())
    E1 = np.eye(d) - E0
    return (Qobj(E0), Qobj(E1))

def _complex_povm_ops(d=2, seed=11):
    """Return a list of POVM operators (as Qobj) that sum to identity, each
    being a general complex (non-Hermitian) operator whose dag differs."""
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(3):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    return [Qobj(K) for K in ks]

def test_qsc_r1_aic_L179_povm_dag_ket_state_s4_1():
    """L179 with a complex-phase ket state and complex non-Hermitian Kraus
    operators; assert exact collapsed states and probabilities."""
    rng = np.random.default_rng(99)
    d = 2
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    for K in ks:
        assert not np.allclose(K, K.conj().T)
    ops = [Qobj(K) for K in ks]
    states, probs = measurement_statistics_povm(psi_q, ops)
    for i, K in enumerate(ks):
        v = K @ psi
        p_ref = np.real(np.vdot(v, v))
        if p_ref >= 1e-12:
            np.testing.assert_allclose(probs[i], p_ref, rtol=1e-08, atol=1e-10)
            v_ref = v / np.sqrt(p_ref)
            np.testing.assert_allclose(np.outer(states[i].full().ravel(), np.conj(states[i].full().ravel())), np.outer(v_ref, np.conj(v_ref)), rtol=1e-08, atol=1e-10)
        else:
            assert probs[i] == 0.0
            assert states[i] is None
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measurement_statistics_observable_complex_ket_s4_2():
    """measurement_statistics_observable on a complex-phase ket with a
    non-degenerate observable; assert exact eigenvalues, projectors, probs."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    values, projectors, probs = measurement_statistics_observable(psi_q, H_q)
    evals, evecs = np.linalg.eigh(H)
    for i, lam in enumerate(evals):
        v = evecs[:, i]
        p_ref = np.real(np.vdot(v, psi)) ** 2 + np.imag(np.vdot(v, psi)) ** 2
        p_ref = np.abs(np.vdot(v, psi)) ** 2
        if p_ref >= 1e-12:
            idx = int(np.argmin(np.abs(np.array(values) - lam)))
            np.testing.assert_allclose(values[idx], lam, rtol=1e-08, atol=1e-10)
            np.testing.assert_allclose(probs[idx], p_ref, rtol=1e-08, atol=1e-10)
            P = projectors[idx].full()
            np.testing.assert_allclose(P, np.outer(v, np.conj(v)), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measurement_statistics_observable_complex_dm_s4_3():
    """measurement_statistics_observable on a complex non-diagonal density
    matrix; assert exact probabilities and projectors."""
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    values, projectors, probs = measurement_statistics_observable(rho_q, H_q)
    evals, evecs = np.linalg.eigh(H)
    for i, lam in enumerate(evals):
        v = evecs[:, i]
        P = np.outer(v, np.conj(v))
        p_ref = np.real(np.trace(P @ rho))
        if p_ref >= 1e-12:
            idx = int(np.argmin(np.abs(np.array(values) - lam)))
            np.testing.assert_allclose(values[idx], lam, rtol=1e-08, atol=1e-10)
            np.testing.assert_allclose(probs[idx], p_ref, rtol=1e-08, atol=1e-10)
            np.testing.assert_allclose(projectors[idx].full(), P, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measure_observable_ket_returns_valid_state_s4_4():
    """measure_observable on a complex ket returns an eigenvalue and a
    normalized collapsed state consistent with the chosen projector."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    val, state = measure_observable(psi_q, H_q)
    evals = np.linalg.eigvalsh(H)
    assert np.min(np.abs(evals - val)) < 1e-08
    s = state.full().ravel()
    np.testing.assert_allclose(np.vdot(s, s), 1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(H @ s, val * s, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measure_observable_dm_returns_valid_state_s4_5():
    """measure_observable on a complex density matrix returns a valid
    collapsed density matrix."""
    np.random.seed(42)
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    val, state = measure_observable(rho_q, H_q)
    evals = np.linalg.eigvalsh(H)
    assert np.min(np.abs(evals - val)) < 1e-08
    st = state.full()
    np.testing.assert_allclose(np.trace(st), 1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(st, st.conj().T, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measure_povm_ket_complex_s4_6():
    """measure_povm on a complex ket with complex non-Hermitian Kraus ops."""
    np.random.seed(42)
    rng = np.random.default_rng(99)
    d = 2
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    ops = [Qobj(K) for K in ks]
    idx, state = measure_povm(psi_q, ops)
    assert idx in (0, 1)
    s = state.full().ravel()
    np.testing.assert_allclose(np.vdot(s, s), 1.0, rtol=1e-08, atol=1e-10)
    v = ks[idx] @ psi
    v = v / np.linalg.norm(v)
    np.testing.assert_allclose(np.outer(s, np.conj(s)), np.outer(v, np.conj(v)), rtol=1e-08, atol=1e-10)

def test_qsc_r1_measurement_statistics_dispatch_s4_7():
    """measurement_statistics dispatches to observable vs povm correctly."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    values, projectors, probs = measurement_statistics(psi_q, H_q)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)
    rng = np.random.default_rng(99)
    d = 2
    ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    ops = [Qobj(K) for K in ks]
    states, probs2 = measurement_statistics(psi_q, ops)
    np.testing.assert_allclose(sum(probs2), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_measure_dispatch_s4_8():
    """measure dispatches to observable vs povm correctly."""
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    H_q = Qobj(H)
    val, state = measure(psi_q, H_q)
    evals = np.linalg.eigvalsh(H)
    assert np.min(np.abs(evals - val)) < 1e-08
    rng = np.random.default_rng(99)
    d = 2
    ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    ops = [Qobj(K) for K in ks]
    idx, state2 = measure(psi_q, ops)
    assert idx in (0, 1)

def test_qsc_r1_povm_ket_ops_are_kets_s4_9():
    """measurement_statistics_povm accepts a list of kets (rank-1 POVM)."""
    psi0 = np.array([1.0, 0.0], dtype=complex)
    psi1 = np.array([0.0, 1.0], dtype=complex)
    ops = [Qobj(psi0), Qobj(psi1)]
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state = state / np.linalg.norm(state)
    state_q = Qobj(state)
    states, probs = measurement_statistics_povm(state_q, ops)
    p0_ref = np.abs(np.vdot(psi0, state)) ** 2
    p1_ref = np.abs(np.vdot(psi1, state)) ** 2
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_povm_not_summing_to_identity_raises_s4_10():
    """measurement_statistics_povm raises ValueError when POVM ops do not
    sum to identity."""
    state = Qobj(np.array([1.0, 0.0], dtype=complex))
    E0 = Qobj(np.array([[0.5, 0.0], [0.0, 0.0]], dtype=complex))
    E1 = Qobj(np.array([[0.0, 0.0], [0.0, 0.5]], dtype=complex))
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [E0, E1])

def test_qsc_r1_verify_input_type_errors_s4_11():
    """_verify_input raises TypeError for non-Qobj inputs."""
    from qutip.measurement import _verify_input
    with pytest.raises(TypeError):
        _verify_input('not a qobj', Qobj(np.array([1.0, 0.0])))
    with pytest.raises(TypeError):
        _verify_input(Qobj(np.array([[1.0, 0.0], [0.0, 1.0]])), 'not a qobj')

def test_qsc_r1_verify_input_dim_mismatch_s4_12():
    """_verify_input raises ValueError on dim mismatch."""
    from qutip.measurement import _verify_input
    op = Qobj(np.eye(2))
    state = Qobj(np.eye(3))
    with pytest.raises(ValueError):
        _verify_input(op, state)

def test_qsc_r1_measurement_statistics_observable_degenerate_s4_13():
    """Degenerate observable: projectors must be subspace projectors."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_q = Qobj(psi)
    H = np.eye(2, dtype=complex)
    H_q = Qobj(H)
    values, projectors, probs = measurement_statistics_observable(psi_q, H_q)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_povm_dm_hermiticity_check_s4_14():
    """_measurement_statistics_povm_dm raises TypeError for non-Hermitian
    density matrix (imaginary trace)."""
    from qutip.measurement import _measurement_statistics_povm_dm
    rho = np.array([[0.5, 0.0], [0.0, 0.5j]], dtype=complex)
    rho_q = Qobj(rho)
    E0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    E1 = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    with pytest.raises(TypeError):
        _measurement_statistics_povm_dm(rho_q, [E0, E1])

def test_qsc_r1_povm_ket_zero_probability_s4_15():
    """Outcome with zero probability yields None collapsed state."""
    psi0 = np.array([1.0, 0.0], dtype=complex)
    psi1 = np.array([0.0, 1.0], dtype=complex)
    ops = [Qobj(psi0), Qobj(psi1)]
    state = np.array([1.0, 0.0], dtype=complex)
    state_q = Qobj(state)
    states, probs = measurement_statistics_povm(state_q, ops)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-08, atol=1e-10)
    assert probs[1] == 0.0
    assert states[1] is None

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmaz, sigmay, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _normalized_kraus(d=2, n=3, seed=11):
    """Return n complex non-Hermitian Kraus operators K_i with
    sum_i K_i^dag K_i = I."""
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(K)
    S = sum((K.conj().T @ K for K in ks))
    w, V = np.linalg.eigh(S)
    Sinv_sqrt = V @ np.diag(1.0 / np.sqrt(w)) @ V.conj().T
    ks = [K @ Sinv_sqrt for K in ks]
    return ks

def test_qsc_r1_aic_L123_dm_dag_nonidentity_s5_1():
    """L123: st = op * density_mat * op.dag().

    Use complex non-Hermitian Kraus operators so op.dag() != op, and a
    complex non-diagonal density matrix.  Assert exact collapsed state and
    probability against a first-principles NumPy reference.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    ks = _normalized_kraus(d=d, n=2, seed=42)
    for K in ks:
        assert not np.allclose(K, K.conj().T)
    ops = [Qobj(K) for K in ks]
    E_sum = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(E_sum, np.eye(d), rtol=1e-08, atol=1e-10)
    states, probs = measurement_statistics_povm(rho_q, ops)
    for i, K in enumerate(ks):
        st_ref = K @ rho @ K.conj().T
        p_ref = np.real(np.trace(st_ref))
        if p_ref >= 1e-12:
            np.testing.assert_allclose(probs[i], p_ref, rtol=1e-08, atol=1e-10)
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-08, atol=1e-10)
        else:
            assert probs[i] == 0.0
            assert states[i] is None
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)
    K0 = ks[0]
    st_wrong = K0 @ rho @ K0
    st_right = K0 @ rho @ K0.conj().T
    assert not np.allclose(st_wrong, st_right), 'Test input must distinguish op.dag() from identity/op'

def test_qsc_r1_aic_L123_dm_dag_quantitative_imaginary_s5_2():
    """L123 with a complex Kraus operator whose dag introduces imaginary
    structure; assert exact complex entries of the collapsed state."""
    rng = np.random.default_rng(123)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    ks = _normalized_kraus(d=d, n=2, seed=123)
    for K in ks:
        assert not np.allclose(K, K.conj().T)
    ops = [Qobj(K) for K in ks]
    states, probs = measurement_statistics_povm(rho_q, ops)
    K0 = ks[0]
    st0_ref = K0 @ rho @ K0.conj().T
    p0_ref = np.real(np.trace(st0_ref))
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(states[0].full(), st0_ref / p0_ref, rtol=1e-08, atol=1e-10)
    st0 = states[0].full()
    np.testing.assert_allclose(st0, st0.conj().T, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(np.trace(st0), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_aic_L179_povm_dag_nonidentity_s5_3():
    """L179: E = [op.dag() * op for op in ops].

    Supply complex non-Hermitian Kraus operators so op.dag() != op, and
    verify the identity-sum check and the resulting statistics against a
    first-principles reference.
    """
    rng = np.random.default_rng(2024)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    ks = _normalized_kraus(d=d, n=3, seed=2024)
    for K in ks:
        assert not np.allclose(K, K.conj().T)
    ops = [Qobj(K) for K in ks]
    E_sum = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(E_sum, np.eye(d), rtol=1e-08, atol=1e-10)
    states, probs = measurement_statistics_povm(rho_q, ops)
    for i, K in enumerate(ks):
        st_ref = K @ rho @ K.conj().T
        p_ref = np.real(np.trace(st_ref))
        if p_ref >= 1e-12:
            np.testing.assert_allclose(probs[i], p_ref, rtol=1e-08, atol=1e-10)
            np.testing.assert_allclose(states[i].full(), st_ref / p_ref, rtol=1e-08, atol=1e-10)
        else:
            assert probs[i] == 0.0
            assert states[i] is None
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-08, atol=1e-10)
    K0 = ks[0]
    assert not np.allclose(K0.conj().T @ K0, K0 @ K0), 'Test input must distinguish op.dag() from identity/op'

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _complex_rho(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_povm_ket_phase_rich_rank1_s6_1():
    U = _complex_unitary(seed=11, d=2)
    U_np = U.full()
    ops = [Qobj(U_np[:, [i]], dims=[[2], [1]]) for i in range(2)]
    psi = _phase_ket()
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    expected = [abs(np.vdot(U_np[:, i], psi_np)) ** 2 for i in range(2)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for i in range(2):
        v = states[i].full().ravel()
        proj_v = np.outer(v, v.conj())
        proj_u = np.outer(U_np[:, i], U_np[:, i].conj())
        np.testing.assert_allclose(proj_v, proj_u, rtol=1e-07, atol=1e-09)

def test_qsc_r2_povm_dm_exact_probabilities_and_states_s6_2():
    rho = _complex_rho(seed=42, d=2)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    rho_np = rho.full()
    p0 = np.real(rho_np[0, 0])
    p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), np.diag([1, 0]), atol=1e-09)
    np.testing.assert_allclose(states[1].full(), np.diag([0, 1]), atol=1e-09)

def test_qsc_r2_povm_dm_rank1_ops_exact_s6_3():
    U = _complex_unitary(seed=13, d=2)
    U_np = U.full()
    ops = [Qobj(U_np[:, [i]], dims=[[2], [1]]) for i in range(2)]
    rho = _complex_rho(seed=42, d=2)
    rho_np = rho.full()
    states, probs = measurement_statistics_povm(rho, ops)
    expected = [np.real(np.vdot(U_np[:, i], rho_np @ U_np[:, i])) for i in range(2)]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for i in range(2):
        st = states[i].full()
        proj = np.outer(U_np[:, i], U_np[:, i].conj())
        np.testing.assert_allclose(st, proj, rtol=1e-07, atol=1e-09)

def test_qsc_r2_povm_zero_probability_returns_none_s6_4():
    psi = basis(2, 0)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == 0.0
    assert states[1] is None
    np.testing.assert_allclose(states[0].full().ravel(), [1, 0], atol=1e-12)

def test_qsc_r2_povm_sum_not_identity_raises_s6_5():
    psi = basis(2, 0)
    P0 = basis(2, 0).proj()
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [P0, P0])

def test_qsc_r2_povm_ket_ops_are_kets_s6_6():
    psi = _phase_ket()
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(probs, [abs(psi_np[0]) ** 2, abs(psi_np[1]) ** 2], rtol=1e-09, atol=1e-12)

def test_qsc_r2_observable_sigmaz_exact_s6_7():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    psi_np = psi.full().ravel()
    p_plus = abs(psi_np[0]) ** 2
    p_minus = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(vals, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probs, [p_minus, p_plus], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(projs[0].full(), np.diag([0, 1]), atol=1e-09)
    np.testing.assert_allclose(projs[1].full(), np.diag([1, 0]), atol=1e-09)

def test_qsc_r2_observable_dm_exact_s6_8():
    rho = _complex_rho(seed=42, d=2)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    rho_np = rho.full()
    np.testing.assert_allclose(vals, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probs, [np.real(rho_np[1, 1]), np.real(rho_np[0, 0])], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_observable_degenerate_grouping_s6_9():
    op = Qobj(np.diag([1.0, 1.0, 2.0]), dims=[[3], [3]])
    psi = Qobj(np.array([1, 1, 1], dtype=complex).reshape(-1, 1) / np.sqrt(3), dims=[[3], [1]])
    vals, projs, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sorted(vals), [1.0, 2.0], atol=1e-12)
    probs_sorted = [p for _, p in sorted(zip(vals, probs))]
    np.testing.assert_allclose(probs_sorted, [2.0 / 3.0, 1.0 / 3.0], rtol=1e-09, atol=1e-12)
    idx1 = vals.index(1.0)
    np.testing.assert_allclose(projs[idx1].full(), np.diag([1, 1, 0]), atol=1e-09)

def test_qsc_r2_observable_phase_rich_offdiag_s6_10():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, sigmay())
    psi_np = psi.full().ravel()
    plus_i = np.array([1, 1j]) / np.sqrt(2)
    minus_i = np.array([1, -1j]) / np.sqrt(2)
    p_plus = abs(np.vdot(plus_i, psi_np)) ** 2
    p_minus = abs(np.vdot(minus_i, psi_np)) ** 2
    np.testing.assert_allclose(vals, [-1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(probs, [p_minus, p_plus], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_measure_observable_deterministic_s6_11():
    np.random.seed(0)
    val, st = measure_observable(basis(2, 0), sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(st.full().ravel(), [1, 0], atol=1e-12)

def test_qsc_r2_measure_observable_dm_deterministic_s6_12():
    np.random.seed(0)
    rho = ket2dm(basis(2, 1))
    val, st = measure_observable(rho, sigmaz())
    assert val == pytest.approx(-1.0, abs=1e-12)
    np.testing.assert_allclose(st.full(), np.diag([0, 1]), atol=1e-12)

def test_qsc_r2_measure_povm_deterministic_s6_13():
    np.random.seed(0)
    psi = basis(2, 0)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, st = measure_povm(psi, [P0, P1])
    assert idx == 0
    np.testing.assert_allclose(st.full().ravel(), [1, 0], atol=1e-12)

def test_qsc_r2_measure_povm_dm_deterministic_s6_14():
    np.random.seed(0)
    rho = ket2dm(basis(2, 1))
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, st = measure_povm(rho, [P0, P1])
    assert idx == 1
    np.testing.assert_allclose(st.full(), np.diag([0, 1]), atol=1e-12)

def test_qsc_r2_dispatch_observable_matches_direct_s6_15():
    psi = _phase_ket()
    a = measurement_statistics(psi, sigmaz())
    b = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(a[0], b[0], atol=1e-12)
    np.testing.assert_allclose(a[2], b[2], atol=1e-12)
    for pa, pb in zip(a[1], b[1]):
        np.testing.assert_allclose(pa.full(), pb.full(), atol=1e-12)

def test_qsc_r2_dispatch_povm_matches_direct_s6_16():
    psi = _phase_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    a = measurement_statistics(psi, [P0, P1])
    b = measurement_statistics_povm(psi, [P0, P1])
    np.testing.assert_allclose(a[1], b[1], atol=1e-12)
    for sa, sb in zip(a[0], b[0]):
        np.testing.assert_allclose(sa.full(), sb.full(), atol=1e-12)

def test_qsc_r2_measure_dispatch_observable_s6_17():
    np.random.seed(1)
    val, st = measure(basis(2, 0), sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(st.full().ravel(), [1, 0], atol=1e-12)

def test_qsc_r2_measure_dispatch_povm_s6_18():
    np.random.seed(1)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, st = measure(basis(2, 0), [P0, P1])
    assert idx == 0
    np.testing.assert_allclose(st.full().ravel(), [1, 0], atol=1e-12)

def test_qsc_r2_verify_input_dim_mismatch_ket_s6_19():
    psi3 = basis(3, 0)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi3, [P0, P1])

def test_qsc_r2_verify_input_dim_mismatch_dm_s6_20():
    rho3 = ket2dm(basis(3, 0))
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    with pytest.raises(ValueError):
        measurement_statistics_povm(rho3, [P0, P1])

def test_qsc_r2_verify_input_state_not_ket_or_dm_s6_21():
    sup = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]])
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    with pytest.raises(ValueError):
        measurement_statistics_povm(sup, [P0, P1])

def test_qsc_r2_povm_probabilities_sum_to_one_complex_s6_22():
    rng = np.random.default_rng(123)
    for _ in range(3):
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = A @ A.conj().T
        rho = rho / np.trace(rho)
        rho_q = Qobj(rho, dims=[[2], [2]])
        U = _complex_unitary(seed=int(rng.integers(0, 1000)), d=2)
        U_np = U.full()
        ops = [Qobj(U_np[:, [i]], dims=[[2], [1]]) for i in range(2)]
        _, probs = measurement_statistics_povm(rho_q, ops)
        np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_observable_probabilities_sum_to_one_s6_23():
    rho = _complex_rho(seed=99, d=2)
    for op in [sigmax(), sigmay(), sigmaz()]:
        _, _, probs = measurement_statistics_observable(rho, op)
        np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_observable_expectation_consistency_s6_24():
    psi = _phase_ket()
    for op in [sigmax(), sigmay(), sigmaz()]:
        vals, _, probs = measurement_statistics_observable(psi, op)
        weighted = sum((v * p for v, p in zip(vals, probs)))
        expected = expect(op, psi)
        np.testing.assert_allclose(weighted, np.real(expected), rtol=1e-09, atol=1e-12)

def test_qsc_r2_povm_rank1_choi_consistency_s6_25():
    U = _complex_unitary(seed=21, d=2)
    U_np = U.full()
    ops = [Qobj(U_np[:, [i]], dims=[[2], [1]]) for i in range(2)]
    rho = _complex_rho(seed=42, d=2)
    rho_np = rho.full()
    _, probs = measurement_statistics_povm(rho, ops)
    for i in range(2):
        proj = np.outer(U_np[:, i], U_np[:, i].conj())
        expected = np.real(np.trace(proj @ rho_np))
        np.testing.assert_allclose(probs[i], expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_measure_observable_returns_eigenvalue_and_state_s6_26():
    np.random.seed(5)
    psi = _phase_ket()
    val, st = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    n = st.norm()
    np.testing.assert_allclose(n, 1.0, rtol=1e-09, atol=1e-12)
    residual = sigmaz() * st - val * st
    np.testing.assert_allclose(residual.full(), 0, atol=1e-09)

def test_qsc_r2_measure_povm_returns_valid_index_and_state_s6_27():
    np.random.seed(5)
    psi = _phase_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, st = measure_povm(psi, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(st.norm(), 1.0, rtol=1e-09, atol=1e-12)
    if idx == 0:
        np.testing.assert_allclose(st.full().ravel(), [1, 0], atol=1e-09)
    else:
        np.testing.assert_allclose(st.full().ravel(), [0, 1], atol=1e-09)

def test_qsc_r2_povm_tol_parameter_effect_s6_28():
    psi = Qobj(np.array([np.sqrt(0.999), np.sqrt(0.001)], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [P0, P1], tol=0.01)
    assert probs[0] == pytest.approx(0.999, abs=1e-09)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r2_observable_tol_parameter_effect_s6_29():
    psi = Qobj(np.array([np.sqrt(0.999), np.sqrt(0.001)], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz(), tol=0.01)
    assert len(vals) == 1
    assert vals[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(0.999, abs=1e-09)

def test_qsc_r2_observable_identity_operator_s6_30():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, qeye(2))
    assert len(vals) == 1
    assert vals[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(projs[0].full(), np.eye(2), atol=1e-09)

def test_qsc_r2_measure_observable_identity_s6_31():
    np.random.seed(3)
    psi = _phase_ket()
    val, st = measure_observable(psi, qeye(2))
    assert val == pytest.approx(1.0, abs=1e-12)
    proj_in = np.outer(psi.full().ravel(), psi.full().ravel().conj())
    proj_out = np.outer(st.full().ravel(), st.full().ravel().conj())
    np.testing.assert_allclose(proj_in, proj_out, rtol=1e-07, atol=1e-09)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _phase_ket_s7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi.reshape(-1, 1), dims=[[2], [1]])

def _complex_rho_s7(seed=42, d=2):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _complex_unitary_s7(seed=7, d=2):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_povm_ket_exact_probabilities_and_states_s7_1():
    psi = _phase_ket_s7()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    psi_np = psi.full().ravel()
    p0 = abs(psi_np[0]) ** 2
    p1 = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for s, ref in zip(states, [np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)]):
        v = s.full().ravel()
        np.testing.assert_allclose(np.outer(v, np.conj(v)), np.outer(ref, np.conj(ref)), rtol=1e-09, atol=1e-12)

def test_qsc_r2_observable_sigmax_on_plus_state_s7_2():
    plus = (basis(2, 0) + basis(2, 1)).unit()
    vals, projs, probs = measurement_statistics_observable(plus, sigmax())
    vals = np.asarray(vals, dtype=float)
    probs = np.asarray(probs, dtype=float)
    idx = int(np.argmax(probs))
    np.testing.assert_allclose(vals[idx], 1.0, atol=1e-12)
    np.testing.assert_allclose(probs[idx], 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-12)
    P_plus = np.array([[0.5, 0.5], [0.5, 0.5]])
    found = False
    for v, p in zip(vals, projs):
        if abs(v - 1.0) < 1e-12:
            np.testing.assert_allclose(p.full(), P_plus, atol=1e-09)
            found = True
    assert found
