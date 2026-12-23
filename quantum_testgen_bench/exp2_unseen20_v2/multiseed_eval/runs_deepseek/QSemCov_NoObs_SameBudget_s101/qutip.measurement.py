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
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm(d=2, seed=42):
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

def _complex_hermitian(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def test_qsc_noobs_r1_povm_statistics_ket_operators_as_kets_s4_1():
    """POVM given as list of kets (rank-1 elements) with complex phases."""
    psi = _complex_ket(2, seed=31)
    U = _complex_unitary(2, seed=37)
    U_np = U.full()
    kets = [Qobj(U_np[:, i].reshape(2, 1), dims=[[2], [1]]) for i in range(2)]
    states, probs = measurement_statistics_povm(psi, kets)
    psi_np = psi.full().ravel()
    for i in range(2):
        v = U_np[:, i]
        p_ref = abs(np.vdot(v, psi_np)) ** 2
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-07)
        if p_ref > 1e-12:
            st_ref = v * np.vdot(v, psi_np) / np.sqrt(p_ref)
            np.testing.assert_allclose(states[i].full().ravel(), st_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_statistics_zero_probability_none_s4_2():
    """Outcome with zero probability yields None collapsed state and 0 prob."""
    psi = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)
    assert states[1] is None
    np.testing.assert_allclose(states[0].full().ravel(), basis(2, 0).full().ravel(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_povm_statistics_not_sum_to_identity_raises_s4_3():
    """POVM elements not summing to identity must raise ValueError."""
    psi = _complex_ket(2, seed=41)
    E0 = 0.3 * np.eye(2)
    E1 = 0.3 * np.eye(2)
    ops = [Qobj(E0, dims=[[2], [2]]), Qobj(E1, dims=[[2], [2]])]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r1_povm_statistics_non_hermitian_dm_raises_s4_4():
    """Non-Hermitian density matrix with complex trace must raise TypeError."""
    rho_nh = np.array([[0.5 + 0.2j, 0.1], [0.1, 0.5]], dtype=complex)
    rho = Qobj(rho_nh, dims=[[2], [2]])
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    with pytest.raises(TypeError):
        measurement_statistics_povm(rho, ops)

def test_qsc_noobs_r1_observable_statistics_complex_hermitian_ket_s4_5():
    """Complex Hermitian observable on complex ket; verify eigenvalues,
    projectors, probabilities against NumPy eigh."""
    psi = _complex_ket(3, seed=51)
    H = _complex_hermitian(3, seed=53)
    H_np = H.full()
    evals_ref, evecs_ref = np.linalg.eigh(H_np)
    values, projectors, probs = measurement_statistics_observable(psi, H)
    psi_np = psi.full().ravel()
    for val, proj, p in zip(values, projectors, probs):
        idx = np.argmin(np.abs(evals_ref - val))
        v = evecs_ref[:, idx]
        p_ref = abs(np.vdot(v, psi_np)) ** 2
        np.testing.assert_allclose(p, p_ref, rtol=1e-06, atol=1e-07)
        P_ref = np.outer(v, v.conj())
        np.testing.assert_allclose(proj.full(), P_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_complex_hermitian_dm_s4_6():
    """Complex Hermitian observable on complex mixed density matrix."""
    rho = _complex_dm(3, seed=61)
    H = _complex_hermitian(3, seed=63)
    H_np = H.full()
    evals_ref, evecs_ref = np.linalg.eigh(H_np)
    rho_np = rho.full()
    values, projectors, probs = measurement_statistics_observable(rho, H)
    for val, proj, p in zip(values, projectors, probs):
        idx = np.argmin(np.abs(evals_ref - val))
        v = evecs_ref[:, idx]
        P_ref = np.outer(v, v.conj())
        p_ref = np.real(np.trace(P_ref @ rho_np))
        np.testing.assert_allclose(p, p_ref, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(proj.full(), P_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_degenerate_subspace_s4_7():
    """Degenerate observable: projectors must be subspace projectors, not
    single eigenvectors."""
    psi = _complex_ket(3, seed=71)
    U = _complex_unitary(3, seed=73)
    U_np = U.full()
    D = np.diag([1.0, 1.0, -1.0])
    H_np = U_np @ D @ U_np.conj().T
    H = Qobj(H_np, dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(psi, H)
    assert len(values) == 2
    for val, proj in zip(values, projectors):
        if np.isclose(val, 1.0):
            P_ref = U_np[:, :2] @ U_np[:, :2].conj().T
            np.testing.assert_allclose(proj.full(), P_ref, rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(np.trace(proj.full()), 2.0, rtol=1e-06, atol=1e-07)
        else:
            P_ref = np.outer(U_np[:, 2], U_np[:, 2].conj())
            np.testing.assert_allclose(proj.full(), P_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_observable_statistics_zero_probability_omitted_s4_8():
    """Eigenvalue with zero probability is omitted from returned lists."""
    psi = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_observable_ket_complex_s4_9():
    """measure_observable on complex ket returns eigenvalue and collapsed
    eigenstate consistent with statistics."""
    np.random.seed(101)
    psi = _complex_ket(3, seed=81)
    H = _complex_hermitian(3, seed=83)
    H_np = H.full()
    evals_ref, evecs_ref = np.linalg.eigh(H_np)
    val, state = measure_observable(psi, H)
    assert np.min(np.abs(evals_ref - val)) < 1e-06
    st_np = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(st_np), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(H_np @ st_np, val * st_np, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_observable_dm_complex_s4_10():
    """measure_observable on complex density matrix returns eigenvalue and
    collapsed density matrix."""
    np.random.seed(103)
    rho = _complex_dm(3, seed=91)
    H = _complex_hermitian(3, seed=93)
    H_np = H.full()
    evals_ref, evecs_ref = np.linalg.eigh(H_np)
    val, state = measure_observable(rho, H)
    assert np.min(np.abs(evals_ref - val)) < 1e-06
    st_np = state.full()
    np.testing.assert_allclose(np.trace(st_np), 1.0, rtol=1e-06, atol=1e-07)
    idx = np.argmin(np.abs(evals_ref - val))
    v = evecs_ref[:, idx]
    P = np.outer(v, v.conj())
    np.testing.assert_allclose(P @ st_np @ P, st_np, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_povm_ket_complex_s4_11():
    """measure_povm on complex ket returns index and collapsed state."""
    np.random.seed(107)
    psi = _complex_ket(2, seed=111)
    U = _complex_unitary(2, seed=113)
    U_np = U.full()
    kets = [Qobj(U_np[:, i].reshape(2, 1), dims=[[2], [1]]) for i in range(2)]
    idx, state = measure_povm(psi, kets)
    assert idx in (0, 1)
    st_np = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(st_np), 1.0, rtol=1e-06, atol=1e-07)
    v = U_np[:, idx]
    overlap = abs(np.vdot(v, st_np))
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measurement_statistics_dispatch_observable_s4_12():
    """measurement_statistics dispatches to observable when ops is Qobj."""
    psi = _complex_ket(2, seed=131)
    H = _complex_hermitian(2, seed=133)
    res_dispatch = measurement_statistics(psi, H)
    res_direct = measurement_statistics_observable(psi, H)
    assert len(res_dispatch) == len(res_direct) == 3
    np.testing.assert_allclose(res_dispatch[0], res_direct[0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_dispatch[2], res_direct[2], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measurement_statistics_dispatch_povm_s4_13():
    """measurement_statistics dispatches to POVM when ops is a list."""
    psi = _complex_ket(2, seed=141)
    U = _complex_unitary(2, seed=143)
    U_np = U.full()
    kets = [Qobj(U_np[:, i].reshape(2, 1), dims=[[2], [1]]) for i in range(2)]
    res_dispatch = measurement_statistics(psi, kets)
    res_direct = measurement_statistics_povm(psi, kets)
    assert len(res_dispatch) == len(res_direct) == 2
    np.testing.assert_allclose(res_dispatch[1], res_direct[1], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_dispatch_observable_s4_14():
    """measure dispatches to measure_observable when ops is Qobj."""
    np.random.seed(151)
    psi = _complex_ket(2, seed=153)
    H = _complex_hermitian(2, seed=155)
    val, state = measure(psi, H)
    H_np = H.full()
    evals_ref, _ = np.linalg.eigh(H_np)
    assert np.min(np.abs(evals_ref - val)) < 1e-06
    np.testing.assert_allclose(np.linalg.norm(state.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_measure_dispatch_povm_s4_15():
    """measure dispatches to measure_povm when ops is a list."""
    np.random.seed(157)
    psi = _complex_ket(2, seed=159)
    U = _complex_unitary(2, seed=161)
    U_np = U.full()
    kets = [Qobj(U_np[:, i].reshape(2, 1), dims=[[2], [1]]) for i in range(2)]
    idx, state = measure(psi, kets)
    assert idx in (0, 1)
    np.testing.assert_allclose(np.linalg.norm(state.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_verify_input_type_errors_s4_16():
    """Non-Qobj op or state must raise TypeError."""
    psi = _complex_ket(2, seed=171)
    H = _complex_hermitian(2, seed=173)
    with pytest.raises(TypeError):
        measurement_statistics_observable(psi, np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.eye(2), H)

def test_qsc_noobs_r1_verify_input_dim_mismatch_ket_s4_17():
    """op and ket state with incompatible dims must raise ValueError."""
    psi = _complex_ket(3, seed=181)
    H = _complex_hermitian(2, seed=183)
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi, H)

def test_qsc_noobs_r1_verify_input_dim_mismatch_dm_s4_18():
    """op and density matrix with mismatched dims must raise ValueError."""
    rho = _complex_dm(3, seed=191)
    H = _complex_hermitian(2, seed=193)
    with pytest.raises(ValueError):
        measurement_statistics_observable(rho, H)

def test_qsc_noobs_r1_verify_input_state_not_ket_or_oper_s4_19():
    """State that is neither ket nor oper (e.g. bra) must raise ValueError."""
    bra = basis(2, 0).dag()
    H = _complex_hermitian(2, seed=201)
    with pytest.raises(ValueError):
        measurement_statistics_observable(bra, H)

def test_qsc_noobs_r1_observable_statistics_unitary_covariance_s4_20():
    """Covariance: measuring V H V^dag on V psi gives same probabilities and
    conjugated projectors."""
    psi = _complex_ket(3, seed=211)
    H = _complex_hermitian(3, seed=213)
    V = _complex_unitary(3, seed=215)
    V_np = V.full()
    psi_rot = Qobj(V_np @ psi.full(), dims=[[3], [1]])
    H_rot = Qobj(V_np @ H.full() @ V_np.conj().T, dims=[[3], [3]])
    vals1, projs1, probs1 = measurement_statistics_observable(psi, H)
    vals2, projs2, probs2 = measurement_statistics_observable(psi_rot, H_rot)
    np.testing.assert_allclose(np.sort(vals1), np.sort(vals2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.sort(probs1), np.sort(probs2), rtol=1e-06, atol=1e-07)
    for P1 in projs1:
        P1_rot = V_np @ P1.full() @ V_np.conj().T
        matches = [P2 for P2 in projs2 if np.allclose(P2.full(), P1_rot, rtol=1e-06, atol=1e-07)]
        assert len(matches) == 1

def test_qsc_noobs_r1_observable_tol_groups_close_eigenvalues_s4_21():
    """Custom tol merges eigenvalues closer than tol into one group."""
    psi = _complex_ket(2, seed=241)
    H_np = np.array([[1.0, 0.0], [0.0, 1.0 + 1e-09]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(psi, H, tol=1e-06)
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0 + 5e-10, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(projectors[0].full()), 2.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(d, 1), dims=[[d], [1]])

def _complex_dm_s5(d=2, seed=42):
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

def _complex_hermitian_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = A + A.conj().T
    return Qobj(H, dims=[[d], [d]])

def _povm_from_effect(E0):
    """Build a valid 2-outcome POVM [E0, I - E0] as Qobjs."""
    E1 = np.eye(E0.shape[0]) - E0
    return [Qobj(E0, dims=[[E0.shape[0]], [E0.shape[0]]]), Qobj(E1, dims=[[E0.shape[0]], [E0.shape[0]]])]

def _valid_effect(d=2, seed=21, scale=0.6):
    """Construct a Hermitian positive effect E0 with 0 <= E0 <= I."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    M = A / np.linalg.norm(A, 2) * np.sqrt(scale)
    E0 = M.conj().T @ M
    E0 = 0.5 * (E0 + E0.conj().T)
    return E0

def test_qsc_noobs_r1_povm_statistics_two_qubit_entangled_s5_1():
    """Entangled 2-qubit complex state with tensor-product POVM."""
    psi = (tensor(basis(2, 0), basis(2, 0)) + np.exp(1j * np.pi / 3) * tensor(basis(2, 1), basis(2, 1))) / np.sqrt(2)
    P0 = tensor(ket2dm(basis(2, 0)), qeye(2))
    P1 = tensor(ket2dm(basis(2, 1)), qeye(2))
    ops = [P0, P1]
    states, probs = measurement_statistics_povm(psi, ops)
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)
    ref0 = tensor(basis(2, 0), basis(2, 0)).full().ravel()
    ref1 = tensor(basis(2, 1), basis(2, 1)).full().ravel()
    for st, ref in zip(states, [ref0, ref1]):
        v = st.full().ravel()
        np.testing.assert_allclose(np.outer(v, v.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect, tensor
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phase_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    return Qobj(psi, dims=[[2], [1]])

def test_qsc_noobs_r2_verify_input_type_errors_s6_1():
    from qutip.measurement import _verify_input
    op = sigmaz()
    st = basis(2, 0)
    with pytest.raises(TypeError):
        _verify_input(np.eye(2), st)
    with pytest.raises(TypeError):
        _verify_input(op, np.array([1, 0]))

def test_qsc_noobs_r2_verify_input_value_errors_s6_2():
    from qutip.measurement import _verify_input
    with pytest.raises(ValueError):
        _verify_input(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        _verify_input(qeye(3), basis(2, 0))
    with pytest.raises(ValueError):
        _verify_input(qeye(3), ket2dm(basis(2, 0)))
    with pytest.raises(ValueError):
        _verify_input(sigmaz(), basis(2, 0).dag())

def test_qsc_noobs_r2_verify_input_valid_returns_none_s6_3():
    from qutip.measurement import _verify_input
    assert _verify_input(sigmaz(), basis(2, 0)) is None
    assert _verify_input(sigmaz(), ket2dm(basis(2, 0))) is None

def test_qsc_noobs_r2_povm_ket_complex_exact_s6_4():
    psi = _phase_ket()
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    expected_p0 = abs(psi_np[0]) ** 2
    expected_p1 = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full().ravel(), [1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full().ravel(), [0, np.exp(1j * np.pi / 3)], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_zero_probability_none_s6_5():
    psi = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(psi, ops)
    assert states[1] is None
    assert probs[1] == 0.0
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_ops_as_kets_s6_6():
    psi = _phase_ket()
    ops = [basis(2, 0), basis(2, 1)]
    states, probs = measurement_statistics_povm(psi, ops)
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(probs, [abs(psi_np[0]) ** 2, abs(psi_np[1]) ** 2], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_nonorthogonal_rank1_s6_7():
    psi = _phase_ket()
    v0 = np.array([1.0, 0.0], dtype=complex)
    v1 = np.array([0.5, np.sqrt(3) / 2], dtype=complex)
    ops = [Qobj(np.outer(v0, v0.conj())), Qobj(np.outer(v1, v1.conj()))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_povm_sum_not_identity_raises_s6_8():
    psi = _phase_ket()
    ops = [ket2dm(basis(2, 0)), 0.5 * ket2dm(basis(2, 1))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, ops)

def test_qsc_noobs_r2_povm_dm_complex_exact_s6_9():
    rho = _rand_dm(2, seed=7)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected_p0 = np.real(rho_np[0, 0])
    expected_p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(probs, [expected_p0, expected_p1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[0].full(), [[1, 0], [0, 0]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(states[1].full(), [[0, 0], [0, 1]], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_dm_zero_probability_none_s6_10():
    rho = ket2dm(basis(2, 0))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(rho, ops)
    assert states[1] is None
    assert probs[1] == 0.0

def test_qsc_noobs_r2_povm_dm_nonhermitian_raises_s6_11():
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]]))
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    with pytest.raises(TypeError):
        measurement_statistics_povm(rho, ops)

def test_qsc_noobs_r2_povm_dm_general_rank1_povm_s6_12():
    U = _rand_unitary(2, seed=11)
    ops = [Qobj(np.outer(U[i], U[i].conj())) for i in range(2)]
    rho = _rand_dm(2, seed=13)
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected = [np.real(np.trace(ops[i].full() @ rho_np)) for i in range(2)]
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    for i in range(2):
        E = ops[i].full()
        ref = E @ rho_np @ E.conj().T / expected[i]
        np.testing.assert_allclose(states[i].full(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_ket_complex_exact_s6_13():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    np.testing.assert_allclose(sorted(vals), [-1.0, 1.0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    psi_np = psi.full().ravel()
    pmap = dict(zip(vals, probs))
    np.testing.assert_allclose(pmap[1.0], abs(psi_np[0]) ** 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pmap[-1.0], abs(psi_np[1]) ** 2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_dm_complex_exact_s6_14():
    rho = _rand_dm(2, seed=17)
    vals, projs, probs = measurement_statistics_observable(rho, sigmaz())
    rho_np = rho.full()
    pmap = dict(zip(vals, probs))
    np.testing.assert_allclose(pmap[1.0], np.real(rho_np[0, 0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pmap[-1.0], np.real(rho_np[1, 1]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_degenerate_grouping_s6_15():
    psi = _phase_ket()
    op = 2.0 * qeye(2)
    vals, projs, probs = measurement_statistics_observable(psi, op)
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 2.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(projs[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_zero_probability_dropped_s6_16():
    psi = basis(2, 0)
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_nonhermitian_dm_raises_s6_17():
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5 + 0.5j]]))
    with pytest.raises(TypeError):
        measurement_statistics_observable(rho, sigmaz())

def test_qsc_noobs_r2_observable_pauli_y_expectation_s6_18():
    psi = Qobj(np.array([1.0, 1j]) / np.sqrt(2), dims=[[2], [1]])
    vals, projs, probs = measurement_statistics_observable(psi, sigmay())
    assert len(vals) == 1
    np.testing.assert_allclose(vals[0], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_ket_s6_19():
    np.random.seed(42)
    psi = _phase_ket()
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)
    ev = expect(sigmaz(), state)
    np.testing.assert_allclose(ev, val, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_observable_dm_s6_20():
    np.random.seed(42)
    rho = _rand_dm(2, seed=21)
    val, state = measure_observable(rho, sigmaz())
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)
    ev = expect(sigmaz(), state)
    np.testing.assert_allclose(ev, val, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_ket_s6_21():
    np.random.seed(42)
    psi = _phase_ket()
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    idx, state = measure_povm(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_measure_povm_dm_s6_22():
    np.random.seed(42)
    rho = _rand_dm(2, seed=23)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    idx, state = measure_povm(rho, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.tr(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_statistics_observable_s6_23():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics(psi, sigmaz())
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    assert len(vals) == len(projs) == len(probs)

def test_qsc_noobs_r2_dispatch_statistics_povm_s6_24():
    psi = _phase_ket()
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics(psi, ops)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_measure_observable_s6_25():
    np.random.seed(42)
    psi = _phase_ket()
    val, state = measure(psi, sigmaz())
    assert val in (-1.0, 1.0)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_dispatch_measure_povm_s6_26():
    np.random.seed(42)
    psi = _phase_ket()
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    idx, state = measure(psi, ops)
    assert idx in (0, 1)
    np.testing.assert_allclose(state.norm(), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_qubit_observable_s6_27():
    psi_np = np.zeros(4, dtype=complex)
    psi_np[0] = 1.0 / np.sqrt(2)
    psi_np[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    psi = Qobj(psi_np, dims=[[2, 2], [1, 1]])
    op = tensor(sigmaz(), qeye(2))
    vals, projs, probs = measurement_statistics_observable(psi, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)
    pmap = dict(zip(vals, probs))
    np.testing.assert_allclose(pmap[1.0], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pmap[-1.0], 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_two_qubit_povm_dm_s6_28():
    rho = _rand_dm(4, seed=31)
    ops = [ket2dm(basis(4, i)) for i in range(4)]
    states, probs = measurement_statistics_povm(rho, ops)
    rho_np = rho.full()
    expected = [np.real(rho_np[i, i]) for i in range(4)]
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_vs_povm_consistency_s6_29():
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, sigmaz())
    povm_ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    pstates, pprobs = measurement_statistics_povm(psi, povm_ops)
    np.testing.assert_allclose(sorted(probs), sorted(pprobs), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_ket_vs_dm_consistency_s6_30():
    psi = _phase_ket()
    rho = ket2dm(psi)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    _, probs_ket = measurement_statistics_povm(psi, ops)
    _, probs_dm = measurement_statistics_povm(rho, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_ket_vs_dm_consistency_s6_31():
    psi = _phase_ket()
    rho = ket2dm(psi)
    vals_k, _, probs_k = measurement_statistics_observable(psi, sigmaz())
    vals_d, _, probs_d = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(sorted(vals_k), sorted(vals_d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(probs_k), sorted(probs_d), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_observable_unitary_covariance_s6_32():
    psi = _phase_ket()
    U = _rand_unitary(2, seed=41)
    Uq = Qobj(U)
    op = sigmaz()
    psi_rot = Uq * psi
    op_rot = Uq * op * Uq.dag()
    vals1, _, probs1 = measurement_statistics_observable(psi, op)
    vals2, _, probs2 = measurement_statistics_observable(psi_rot, op_rot)
    np.testing.assert_allclose(sorted(vals1), sorted(vals2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sorted(probs1), sorted(probs2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_povm_tol_zero_probability_s6_33():
    psi = basis(2, 0)
    ops = [ket2dm(basis(2, 0)), ket2dm(basis(2, 1))]
    states, probs = measurement_statistics_povm(psi, ops, tol=1e-10)
    assert states[1] is None
    assert probs[1] == 0.0

def test_qsc_noobs_r2_observable_tol_grouping_s6_34():
    op = Qobj(np.diag([1.0, 1.0 + 1e-12]))
    psi = _phase_ket()
    vals, projs, probs = measurement_statistics_observable(psi, op, tol=1e-08)
    assert len(vals) == 1
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s7():
    v = np.array([1.0, 1j * np.exp(1j * 0.37)], dtype=complex)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[2], [1]])

def _complex_dm_s7():
    k = _complex_ket_s7()
    return k * k.dag()

def _povm_complex():
    a = np.array([1.0, 1j], dtype=complex)
    a = a / np.linalg.norm(a)
    b = np.array([1j, 1.0], dtype=complex)
    b = b / np.linalg.norm(b)
    b = b - np.vdot(a, b) * a
    b = b / np.linalg.norm(b)
    M0 = Qobj(np.outer(a, a.conj()), dims=[[2], [2]])
    M1 = Qobj(np.outer(b, b.conj()), dims=[[2], [2]])
    return [M0, M1]

def test_qsc_noobs_r2_close_povm_ket_complex_phases_s7_1():
    state = _complex_ket_s7()
    ops = _povm_complex()
    states, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for p in probs:
        assert np.isreal(p)
        assert p >= -1e-12
    for st, op, p in zip(states, ops, probs):
        if p > 1e-12:
            assert np.isclose(st.norm(), 1.0, rtol=1e-09, atol=1e-12)
            expected = op * state
            expected = expected / expected.norm()
            np.testing.assert_allclose(np.outer(st.full().ravel(), st.full().ravel().conj()), np.outer(expected.full().ravel(), expected.full().ravel().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_povm_dm_complex_phases_s7_2():
    state = _complex_dm_s7()
    ops = _povm_complex()
    states, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for st, op, p in zip(states, ops, probs):
        if p > 1e-12:
            assert np.isclose(st.tr(), 1.0, rtol=1e-09, atol=1e-12)
            expected = op * state * op.dag()
            expected = expected / expected.tr()
            np.testing.assert_allclose(st.full(), expected.full(), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_povm_ket_ops_as_kets_s7_3():
    a = np.array([1.0, 1j], dtype=complex)
    a = a / np.linalg.norm(a)
    b = np.array([1j, 1.0], dtype=complex)
    b = b / np.linalg.norm(b)
    b = b - np.vdot(a, b) * a
    b = b / np.linalg.norm(b)
    k0 = Qobj(a, dims=[[2], [1]])
    k1 = Qobj(b, dims=[[2], [1]])
    state = _complex_ket_s7()
    states, probs = measurement_statistics_povm(state, [k0, k1])
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    ops = [k0 * k0.dag(), k1 * k1.dag()]
    states2, probs2 = measurement_statistics_povm(state, ops)
    np.testing.assert_allclose(probs, probs2, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_povm_zero_probability_none_s7_4():
    state = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    states, probs = measurement_statistics_povm(state, ops)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == pytest.approx(0.0, abs=1e-12)
    assert states[1] is None
    assert states[0] is not None
    np.testing.assert_allclose(states[0].full().ravel(), np.array([1.0, 0.0]), atol=1e-12)

def test_qsc_noobs_r2_close_povm_not_sum_identity_raises_s7_5():
    state = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 0.5]))]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)

def test_qsc_noobs_r2_close_observable_complex_ket_s7_6():
    state = _complex_ket_s7()
    op = Qobj(np.array([[1.0, 1j], [-1j, -1.0]], dtype=complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_val = expect(op, state)
    weighted = sum((p * v for p, v in zip(probs, values)))
    assert np.isclose(weighted, np.real(exp_val), rtol=1e-09, atol=1e-12)
    total = sum(projectors)
    np.testing.assert_allclose(total.full(), np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_observable_complex_dm_s7_7():
    state = _complex_dm_s7()
    op = Qobj(np.array([[1.0, 1j], [-1j, -1.0]], dtype=complex), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_val = expect(op, state)
    weighted = sum((p * v for p, v in zip(probs, values)))
    assert np.isclose(weighted, np.real(exp_val), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_observable_degenerate_subspace_s7_8():
    state = _complex_ket_s7()
    op = qeye(2)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_observable_zero_probability_omitted_s7_9():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_close_measure_observable_ket_collapse_s7_10():
    np.random.seed(42)
    state = _complex_ket_s7()
    op = Qobj(np.array([[1.0, 1j], [-1j, -1.0]], dtype=complex), dims=[[2], [2]])
    val, new_state = measure_observable(state, op)
    assert np.isclose(new_state.norm(), 1.0, rtol=1e-09, atol=1e-12)
    residual = op * new_state - val * new_state
    assert np.linalg.norm(residual.full()) < 1e-09

def test_qsc_noobs_r2_close_measure_observable_dm_collapse_s7_11():
    np.random.seed(42)
    state = _complex_dm_s7()
    op = Qobj(np.array([[1.0, 1j], [-1j, -1.0]], dtype=complex), dims=[[2], [2]])
    val, new_state = measure_observable(state, op)
    assert np.isclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(new_state.full(), new_state.full().conj().T, rtol=1e-09, atol=1e-12)
    assert np.isclose(np.trace(new_state.full() @ new_state.full()), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_measure_povm_returns_index_and_state_s7_12():
    np.random.seed(42)
    state = _complex_ket_s7()
    ops = _povm_complex()
    idx, new_state = measure_povm(state, ops)
    assert idx in (0, 1)
    assert np.isclose(new_state.norm(), 1.0, rtol=1e-09, atol=1e-12)
    expected = ops[idx] * state
    expected = expected / expected.norm()
    np.testing.assert_allclose(np.outer(new_state.full().ravel(), new_state.full().ravel().conj()), np.outer(expected.full().ravel(), expected.full().ravel().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_dispatch_measurement_statistics_observable_s7_13():
    state = _complex_ket_s7()
    op = sigmax()
    res_dispatch = measurement_statistics(state, op)
    res_direct = measurement_statistics_observable(state, op)
    assert len(res_dispatch) == len(res_direct) == 3
    np.testing.assert_allclose(res_dispatch[0], res_direct[0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(res_dispatch[2], res_direct[2], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_dispatch_measurement_statistics_povm_s7_14():
    state = _complex_ket_s7()
    ops = _povm_complex()
    res_dispatch = measurement_statistics(state, ops)
    res_direct = measurement_statistics_povm(state, ops)
    assert len(res_dispatch) == len(res_direct) == 2
    np.testing.assert_allclose(res_dispatch[1], res_direct[1], rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_dispatch_measure_observable_s7_15():
    np.random.seed(42)
    state = _complex_ket_s7()
    op = sigmax()
    val, st = measure(state, op)
    assert val in (-1.0, 1.0)
    assert np.isclose(st.norm(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_dispatch_measure_povm_s7_16():
    np.random.seed(42)
    state = _complex_ket_s7()
    ops = _povm_complex()
    idx, st = measure(state, ops)
    assert idx in (0, 1)
    assert np.isclose(st.norm(), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_verify_input_type_errors_s7_17():
    with pytest.raises(TypeError):
        measurement_statistics_observable(basis(2, 0), np.eye(2))
    with pytest.raises(TypeError):
        measurement_statistics_observable(np.array([1.0, 0.0]), sigmax())
    with pytest.raises(ValueError):
        measurement_statistics_observable(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        measurement_statistics_observable(basis(2, 0).dag(), sigmax())

def test_qsc_noobs_r2_close_verify_input_dim_mismatch_s7_18():
    with pytest.raises(ValueError):
        measurement_statistics_observable(basis(3, 0), sigmax())
    with pytest.raises(ValueError):
        measurement_statistics_observable(ket2dm(basis(3, 0)), sigmax())

def test_qsc_noobs_r2_close_povm_three_outcome_complex_s7_19():
    a = np.array([1.0, 1j, 0.0], dtype=complex)
    a = a / np.linalg.norm(a)
    b = np.array([0.0, 1.0, 1j], dtype=complex)
    b = b / np.linalg.norm(b)
    c = np.array([1j, 0.0, 1.0], dtype=complex)
    c = c / np.linalg.norm(c)
    b = b - np.vdot(a, b) * a
    b = b / np.linalg.norm(b)
    c = c - np.vdot(a, c) * a - np.vdot(b, c) * b
    c = c / np.linalg.norm(c)
    ops = [Qobj(np.outer(v, v.conj()), dims=[[3], [3]]) for v in (a, b, c)]
    state = Qobj(a, dims=[[3], [1]])
    states, probs = measurement_statistics_povm(state, ops)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == pytest.approx(0.0, abs=1e-12)
    assert probs[2] == pytest.approx(0.0, abs=1e-12)
    assert states[1] is None and states[2] is None

def test_qsc_noobs_r2_close_observable_three_level_complex_s7_20():
    op = Qobj(np.array([[1.0, 1j, 0.0], [-1j, 0.0, 1.0], [0.0, 1.0, -1.0]], dtype=complex), dims=[[3], [3]])
    state = Qobj(np.array([1.0, 1j, 1.0], dtype=complex) / np.sqrt(3), dims=[[3], [1]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert np.isclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_val = expect(op, state)
    weighted = sum((p * v for p, v in zip(probs, values)))
    assert np.isclose(weighted, np.real(exp_val), rtol=1e-09, atol=1e-12)
    total = sum(projectors)
    np.testing.assert_allclose(total.full(), np.eye(3), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r2_close_observable_tol_parameter_s7_21():
    eps = 1e-06
    op = Qobj(np.diag([1.0, 1.0 + eps]), dims=[[2], [2]])
    state = Qobj(np.array([1.0, 1.0], dtype=complex) / np.sqrt(2), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert len(values) == 2
    values2, projectors2, probs2 = measurement_statistics_observable(state, op, tol=0.001)
    assert len(values2) == 1
    assert values2[0] == pytest.approx(1.0 + eps / 2, abs=1e-09)
    assert probs2[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_noobs_r2_close_measure_observable_returns_eigenvalue_s7_22():
    np.random.seed(42)
    state = basis(2, 0)
    val, st = measure_observable(state, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(st.full().ravel(), np.array([1.0, 0.0]), atol=1e-12)

def test_qsc_noobs_r2_close_measure_povm_zero_probability_never_selected_s7_23():
    np.random.seed(42)
    state = basis(2, 0)
    ops = [Qobj(np.diag([1.0, 0.0])), Qobj(np.diag([0.0, 1.0]))]
    for _ in range(10):
        idx, st = measure_povm(state, ops)
        assert idx == 0
        assert st is not None
