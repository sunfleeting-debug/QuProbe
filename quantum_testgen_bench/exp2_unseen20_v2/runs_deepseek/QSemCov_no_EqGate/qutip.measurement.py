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

def _complex_ket():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return Qobj(psi, dims=[[2], [1]])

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

def test_qsc_r1_aic_collapsed_L123_dm_op_dag_nontrivial_s4_1():
    """L123: st = op * density_mat * op.dag() must use a genuinely non-Hermitian
    (non-self-adjoint) op so that op.dag() != op, and the resulting collapsed
    state must match the explicit textbook formula."""
    U = _complex_unitary(seed=11, d=2)
    U_np = U.full()
    assert not np.allclose(U_np, U_np.conj().T, atol=1e-08)
    assert not np.allclose(U_np, U_np.T, atol=1e-08)
    M1 = Qobj(U_np / np.sqrt(2), dims=[[2], [2]])
    M2 = Qobj(U_np.conj().T / np.sqrt(2), dims=[[2], [2]])
    ops = [M1, M2]
    rho = _complex_rho(seed=3, d=2)
    rho_np = rho.full()
    states, probs = measurement_statistics_povm(rho, ops)
    for i, M in enumerate([M1.full(), M2.full()]):
        st_ref = M @ rho_np @ M.conj().T
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-08)
        if p_ref > 1e-12:
            rho_ref = st_ref / p_ref
            np.testing.assert_allclose(states[i].full(), rho_ref, rtol=1e-06, atol=1e-08)
        else:
            assert states[i] is None
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    assert not np.allclose(states[0].full(), rho_np, atol=1e-06)

def test_qsc_r1_aic_collapsed_L179_povm_op_dag_nontrivial_s4_2():
    """L179: E = [op.dag() * op for op in ops] must be exercised with a
    non-Hermitian op so op.dag() != op, and the identity-sum check must
    actually depend on the adjoint."""
    U = _complex_unitary(seed=13, d=2)
    U_np = U.full()
    assert not np.allclose(U_np, U_np.conj().T, atol=1e-08)
    M1 = Qobj(U_np / np.sqrt(2), dims=[[2], [2]])
    M2 = Qobj(U_np.conj().T / np.sqrt(2), dims=[[2], [2]])
    E1 = M1.dag() * M1
    E2 = M2.dag() * M2
    np.testing.assert_allclose((E1 + E2).full(), np.eye(2), rtol=1e-06, atol=1e-08)
    E1_wrong = M1 * M1
    assert not np.allclose(E1.full(), E1_wrong.full(), atol=1e-06)
    psi = _complex_ket()
    psi_np = psi.full().ravel()
    states, probs = measurement_statistics_povm(psi, [M1, M2])
    for i, M in enumerate([M1.full(), M2.full()]):
        v = M @ psi_np
        p_ref = np.real(np.vdot(v, v))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-08)
        if p_ref > 1e-12:
            v_ref = v / np.sqrt(p_ref)
            np.testing.assert_allclose(states[i].full().ravel(), v_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_ket_complex_phase_statistics_s4_3():
    """POVM on a complex-phase ket: verify collapsed states and probabilities
    against explicit linear algebra."""
    psi = _complex_ket()
    psi_np = psi.full().ravel()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    p0_ref = abs(psi_np[0]) ** 2
    p1_ref = abs(psi_np[1]) ** 2
    np.testing.assert_allclose(probs[0], p0_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], p1_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.abs(states[0].full().ravel()), np.array([1.0, 0.0]), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.abs(states[1].full().ravel()), np.array([0.0, 1.0]), rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_dm_complex_offdiagonal_s4_4():
    """POVM on a complex mixed density matrix with non-zero off-diagonals."""
    rho = _complex_rho(seed=5, d=2)
    rho_np = rho.full()
    assert abs(rho_np[0, 1]) > 1e-06
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    np.testing.assert_allclose(probs[0], np.real(rho_np[0, 0]), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], np.real(rho_np[1, 1]), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(states[0].full(), np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(states[1].full(), np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-08)

def test_qsc_r1_observable_statistics_complex_ket_s4_5():
    """measurement_statistics_observable on a complex ket with sigmay."""
    psi = _complex_ket()
    psi_np = psi.full().ravel()
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    sy = sigmay().full()
    evals, evecs = np.linalg.eigh(sy)
    for i, val in enumerate(values):
        idx = int(np.argmin(np.abs(evals - val)))
        v = evecs[:, idx]
        P_ref = np.outer(v, v.conj())
        p_ref = np.real(np.vdot(psi_np, P_ref @ psi_np))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-08)
        np.testing.assert_allclose(projectors[i].full(), P_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_observable_statistics_complex_dm_s4_6():
    """measurement_statistics_observable on a complex density matrix."""
    rho = _complex_rho(seed=9, d=2)
    rho_np = rho.full()
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    P0 = basis(2, 0).proj().full()
    P1 = basis(2, 1).proj().full()
    p0_ref = np.real(np.trace(P0 @ rho_np))
    p1_ref = np.real(np.trace(P1 @ rho_np))
    idx_minus = int(np.argmin(values))
    idx_plus = int(np.argmax(values))
    np.testing.assert_allclose(probs[idx_minus], p1_ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[idx_plus], p0_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_observable_ket_returns_valid_state_s4_7():
    """measure_observable on a complex ket returns a valid collapsed state."""
    np.random.seed(42)
    psi = _complex_ket()
    val, state = measure_observable(psi, sigmaz())
    assert val in (-1.0, 1.0)
    sz = sigmaz().full()
    s = state.full().ravel()
    np.testing.assert_allclose(sz @ s, val * s, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.linalg.norm(s), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_observable_dm_returns_valid_state_s4_8():
    """measure_observable on a complex density matrix returns a valid state."""
    np.random.seed(42)
    rho = _complex_rho(seed=17, d=2)
    val, state = measure_observable(rho, sigmaz())
    assert val in (-1.0, 1.0)
    s = state.full()
    np.testing.assert_allclose(s @ s, s, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.trace(s), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_povm_ket_s4_9():
    """measure_povm on a complex ket returns a valid index and state."""
    np.random.seed(42)
    psi = _complex_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, state = measure_povm(psi, [P0, P1])
    assert idx in (0, 1)
    s = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(s), 1.0, rtol=1e-06, atol=1e-08)
    if idx == 0:
        np.testing.assert_allclose(np.abs(s), [1.0, 0.0], rtol=1e-06, atol=1e-08)
    else:
        np.testing.assert_allclose(np.abs(s), [0.0, 1.0], rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_povm_dm_s4_10():
    """measure_povm on a complex density matrix returns a valid state."""
    np.random.seed(42)
    rho = _complex_rho(seed=21, d=2)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    s = state.full()
    np.testing.assert_allclose(np.trace(s), 1.0, rtol=1e-06, atol=1e-08)
    if idx == 0:
        np.testing.assert_allclose(s, np.diag([1.0, 0.0]), rtol=1e-06, atol=1e-08)
    else:
        np.testing.assert_allclose(s, np.diag([0.0, 1.0]), rtol=1e-06, atol=1e-08)

def test_qsc_r1_measurement_statistics_dispatch_observable_s4_11():
    """measurement_statistics dispatches to observable path for Qobj op."""
    psi = _complex_ket()
    values, projectors, probs = measurement_statistics(psi, sigmaz())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measurement_statistics_dispatch_povm_s4_12():
    """measurement_statistics dispatches to POVM path for list of ops."""
    psi = _complex_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics(psi, [P0, P1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_dispatch_observable_s4_13():
    """measure dispatches to measure_observable for Qobj op."""
    np.random.seed(42)
    psi = _complex_ket()
    val, state = measure(psi, sigmaz())
    assert val in (-1.0, 1.0)
    s = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(s), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_dispatch_povm_s4_14():
    """measure dispatches to measure_povm for list of ops."""
    np.random.seed(42)
    psi = _complex_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    idx, state = measure(psi, [P0, P1])
    assert idx in (0, 1)
    s = state.full().ravel()
    np.testing.assert_allclose(np.linalg.norm(s), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_ket_ops_are_kets_s4_15():
    """POVM given as kets: ops = [op * op.dag()] path (L173-174)."""
    psi = _complex_ket()
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(probs[0], abs(psi_np[0]) ** 2, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], abs(psi_np[1]) ** 2, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_identity_sum_validation_s4_16():
    """POVM ops that do not sum to identity must raise ValueError."""
    psi = _complex_ket()
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    with pytest.raises(ValueError):
        measurement_statistics_povm(psi, [P0, P1, P0])

def test_qsc_r1_verify_input_dim_mismatch_s4_17():
    """_verify_input raises ValueError for incompatible dims."""
    psi3 = Qobj(np.array([1.0, 0.0, 0.0], dtype=complex), dims=[[3], [1]])
    with pytest.raises(ValueError):
        measurement_statistics_observable(psi3, sigmaz())

def test_qsc_r1_observable_degenerate_eigenvalues_s4_18():
    """Degenerate observable: identity has all eigenvalues equal; the code
    groups them into a single projector with probability 1."""
    psi = _complex_ket()
    values, projectors, probs = measurement_statistics_observable(psi, qeye(2))
    assert len(values) == 1
    np.testing.assert_allclose(values[0], 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_ket_zero_probability_branch_s4_19():
    """POVM branch with zero probability yields None collapsed state."""
    psi = basis(2, 0)
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(psi, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-06, atol=1e-08)
    assert states[1] is None
    assert states[0] is not None

def test_qsc_r1_povm_dm_zero_probability_branch_s4_20():
    """POVM on density matrix with zero-probability branch yields None."""
    rho = ket2dm(basis(2, 0))
    P0 = basis(2, 0).proj()
    P1 = basis(2, 1).proj()
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    np.testing.assert_allclose(probs[0], 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], 0.0, rtol=1e-06, atol=1e-08)
    assert states[1] is None

def test_qsc_r1_povm_complex_unitary_full_cycle_s4_21():
    """Full POVM cycle with complex unitary ops: verify against explicit
    reference for both ket and density matrix inputs."""
    U = _complex_unitary(seed=31, d=2)
    U_np = U.full()
    M1 = Qobj(U_np / np.sqrt(2), dims=[[2], [2]])
    M2 = Qobj(U_np.conj().T / np.sqrt(2), dims=[[2], [2]])
    psi = _complex_ket()
    psi_np = psi.full().ravel()
    states_k, probs_k = measurement_statistics_povm(psi, [M1, M2])
    for i, M in enumerate([M1.full(), M2.full()]):
        v = M @ psi_np
        p_ref = np.real(np.vdot(v, v))
        np.testing.assert_allclose(probs_k[i], p_ref, rtol=1e-06, atol=1e-08)
    rho = _complex_rho(seed=33, d=2)
    rho_np = rho.full()
    states_d, probs_d = measurement_statistics_povm(rho, [M1, M2])
    for i, M in enumerate([M1.full(), M2.full()]):
        st_ref = M @ rho_np @ M.conj().T
        p_ref = np.real(np.trace(st_ref))
        np.testing.assert_allclose(probs_d[i], p_ref, rtol=1e-06, atol=1e-08)
        if p_ref > 1e-12:
            np.testing.assert_allclose(states_d[i].full(), st_ref / p_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_observable_complex_offdiagonal_operator_s4_22():
    """Observable with complex off-diagonal entries (sigmay) on complex ket."""
    psi = _complex_ket()
    psi_np = psi.full().ravel()
    values, projectors, probs = measurement_statistics_observable(psi, sigmay())
    sy = sigmay().full()
    evals, evecs = np.linalg.eigh(sy)
    for i, val in enumerate(values):
        idx = int(np.argmin(np.abs(evals - val)))
        v = evecs[:, idx]
        P_ref = np.outer(v, v.conj())
        p_ref = np.real(np.vdot(psi_np, P_ref @ psi_np))
        np.testing.assert_allclose(probs[i], p_ref, rtol=1e-06, atol=1e-08)
        np.testing.assert_allclose(projectors[i].full(), P_ref, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measurement_statistics_povm_ket_ops_identity_check_s4_23():
    """POVM with ket ops: identity-sum check uses op*op.dag() path."""
    psi = _complex_ket()
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(psi, [k0, k1])
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-06, atol=1e-08)
    psi_np = psi.full().ravel()
    np.testing.assert_allclose(probs[0], abs(psi_np[0]) ** 2, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(probs[1], abs(psi_np[1]) ** 2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_measure_observable_complex_offdiagonal_s4_24():
    """measure_observable with sigmay on complex ket: collapsed state must be
    an eigenstate of sigmay."""
    np.random.seed(42)
    psi = _complex_ket()
    val, state = measure_observable(psi, sigmay())
    assert val in (-1.0, 1.0)
    sy = sigmay().full()
    s = state.full().ravel()
    np.testing.assert_allclose(sy @ s, val * s, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(np.linalg.norm(s), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_povm_dm_complex_unitary_offdiagonal_s4_25():
    """POVM on complex density matrix with complex unitary ops: verify
    collapsed states have correct off-diagonal structure."""
    U = _complex_unitary(seed=41, d=2)
    U_np = U.full()
    M1 = Qobj(U_np / np.sqrt(2), dims=[[2], [2]])
    M2 = Qobj(U_np.conj().T / np.sqrt(2), dims=[[2], [2]])
    rho = _complex_rho(seed=43, d=2)
    rho_np = rho.full()
    states, probs = measurement_statistics_povm(rho, [M1, M2])
    for i, M in enumerate([M1.full(), M2.full()]):
        st_ref = M @ rho_np @ M.conj().T
        p_ref = np.real(np.trace(st_ref))
        if p_ref > 1e-12:
            rho_ref = st_ref / p_ref
            np.testing.assert_allclose(states[i].full(), rho_ref, rtol=1e-06, atol=1e-08)
            np.testing.assert_allclose(np.trace(states[i].full()), 1.0, rtol=1e-06, atol=1e-08)
            s = states[i].full()
            np.testing.assert_allclose(s, s.conj().T, rtol=1e-06, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def _complex_ket_s5(d=2, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v / np.linalg.norm(v)
    return Qobj(v.reshape(-1, 1), dims=[[d], [1]])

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

def test_qsc_r2_povm_ket_exact_probabilities_and_states_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(states[0].full().ravel(), states[0].full().ravel().conj()), np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(states[1].full().ravel(), states[1].full().ravel().conj()), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_dm_exact_probabilities_and_states_s5_2():
    rho = _complex_rho_s5(d=2, seed=7)
    rho_np = rho.full()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    np.testing.assert_allclose(probs, [rho_np[0, 0].real, rho_np[1, 1].real], rtol=1e-10, atol=1e-12)
    expected0 = np.zeros((2, 2), dtype=complex)
    expected0[0, 0] = 1.0
    expected1 = np.zeros((2, 2), dtype=complex)
    expected1[1, 1] = 1.0
    np.testing.assert_allclose(states[0].full(), expected0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(states[1].full(), expected1, rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_ket_operator_form_s5_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_zero_probability_returns_none_s5_4():
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    assert probs[0] == pytest.approx(1.0, abs=1e-12)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r2_povm_sum_not_identity_raises_s5_5():
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [P0, P1])

def test_qsc_r2_povm_dims_mismatch_raises_s5_6():
    state = basis(3, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, [P0, P1])

def test_qsc_r2_observable_sigmaz_exact_s5_7():
    plus = (basis(2, 0) + basis(2, 1)).unit()
    values, projectors, probs = measurement_statistics_observable(plus, sigmaz())
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sorted(probs), [0.5, 0.5], rtol=1e-10, atol=1e-12)
    total = sum((p.full() for p in projectors))
    np.testing.assert_allclose(total, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_complex_ket_exact_s5_8():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, sigmax())
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    p_plus = abs(np.vdot(plus, psi)) ** 2
    p_minus = abs(np.vdot(minus, psi)) ** 2
    expected = sorted([(1.0, p_plus), (-1.0, p_minus)])
    exp_vals = [e[0] for e in expected]
    exp_probs = [e[1] for e in expected]
    np.testing.assert_allclose(values, exp_vals, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, exp_probs, rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_dm_exact_s5_9():
    rho = _complex_rho_s5(d=2, seed=11)
    rho_np = rho.full()
    values, projectors, probs = measurement_statistics_observable(rho, sigmaz())
    expected = sorted([(1.0, rho_np[0, 0].real), (-1.0, rho_np[1, 1].real)])
    exp_vals = [e[0] for e in expected]
    exp_probs = [e[1] for e in expected]
    np.testing.assert_allclose(values, exp_vals, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, exp_probs, rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_degenerate_eigenvalues_s5_10():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, qeye(2))
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(projectors[0].full(), np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_zero_probability_omitted_s5_11():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_dims_mismatch_raises_s5_12():
    state = basis(3, 0)
    with pytest.raises(ValueError):
        measurement_statistics_observable(state, sigmaz())

def test_qsc_r2_observable_non_qobj_raises_s5_13():
    state = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(state, np.eye(2))

def test_qsc_r2_measure_observable_deterministic_case_s5_14():
    np.random.seed(42)
    state = basis(2, 0)
    val, new_state = measure_observable(state, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(np.outer(new_state.full().ravel(), new_state.full().ravel().conj()), np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_observable_dm_deterministic_case_s5_15():
    np.random.seed(42)
    rho = ket2dm(basis(2, 0))
    val, new_state = measure_observable(rho, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(new_state.full(), np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_povm_deterministic_case_s5_16():
    np.random.seed(42)
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(state, [P0, P1])
    assert idx == 0
    np.testing.assert_allclose(np.outer(new_state.full().ravel(), new_state.full().ravel().conj()), np.array([[1, 0], [0, 0]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_povm_dm_deterministic_case_s5_17():
    np.random.seed(42)
    rho = ket2dm(basis(2, 1))
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx == 1
    np.testing.assert_allclose(new_state.full(), np.array([[0, 0], [0, 1]], dtype=complex), rtol=1e-10, atol=1e-12)

def test_qsc_r2_measurement_statistics_dispatch_observable_s5_18():
    state = basis(2, 0)
    res = measurement_statistics(state, sigmaz())
    values, projectors, probs = res
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_measurement_statistics_dispatch_povm_s5_19():
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics(state, [P0, P1])
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_dispatch_observable_s5_20():
    np.random.seed(42)
    state = basis(2, 0)
    val, new_state = measure(state, sigmaz())
    assert val == pytest.approx(1.0, abs=1e-12)

def test_qsc_r2_measure_dispatch_povm_s5_21():
    np.random.seed(42)
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure(state, [P0, P1])
    assert idx == 0

def test_qsc_r2_povm_ket_vs_dm_consistency_s5_22():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    dm = ket2dm(ket)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    _, probs_ket = measurement_statistics_povm(ket, [P0, P1])
    _, probs_dm = measurement_statistics_povm(dm, [P0, P1])
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_ket_vs_dm_consistency_s5_23():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    dm = ket2dm(ket)
    v1, _, p1 = measurement_statistics_observable(ket, sigmax())
    v2, _, p2 = measurement_statistics_observable(dm, sigmax())
    np.testing.assert_allclose(v1, v2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(p1, p2, rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_probabilities_sum_to_one_s5_24():
    rho = _complex_rho_s5(d=2, seed=13)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    _, probs = measurement_statistics_povm(rho, [P0, P1])
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_observable_probabilities_sum_to_one_s5_25():
    rho = _complex_rho_s5(d=2, seed=17)
    _, _, probs = measurement_statistics_observable(rho, sigmay())
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_observable_expectation_consistency_s5_26():
    rho = _complex_rho_s5(d=2, seed=19)
    op = sigmaz()
    values, _, probs = measurement_statistics_observable(rho, op)
    weighted = sum((v * p for v, p in zip(values, probs)))
    expected = expect(op, rho)
    assert weighted == pytest.approx(expected.real, abs=1e-10)

def test_qsc_r2_observable_three_level_s5_27():
    state = basis(3, 1)
    op = Qobj(np.diag([1.0, 2.0, 3.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, [2.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_complex_offdiagonal_s5_28():
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, sigmay())
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_ket_operator_form_consistency_s5_29():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    P0 = ket2dm(k0)
    P1 = ket2dm(k1)
    _, probs_ket = measurement_statistics_povm(state, [k0, k1])
    _, probs_proj = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(probs_ket, probs_proj, rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_observable_state_normalized_s5_30():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    val, new_state = measure_observable(state, sigmax())
    n = new_state.norm()
    assert n == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_povm_state_normalized_s5_31():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(state, [P0, P1])
    n = new_state.norm()
    assert n == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_observable_dm_trace_preserved_s5_32():
    np.random.seed(42)
    rho = _complex_rho_s5(d=2, seed=23)
    val, new_state = measure_observable(rho, sigmaz())
    assert new_state.tr().real == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_povm_dm_trace_preserved_s5_33():
    np.random.seed(42)
    rho = _complex_rho_s5(d=2, seed=29)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert new_state.tr().real == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_observable_tol_parameter_s5_34():
    state = basis(2, 0)
    op = Qobj(np.diag([1.0, 1.0 + 1e-10]), dims=[[2], [2]])
    values, projectors, probs = measurement_statistics_observable(state, op, tol=1e-06)
    assert len(values) == 1
    assert values[0] == pytest.approx(1.0, abs=1e-06)

def test_qsc_r2_povm_tol_parameter_s5_35():
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1], tol=1e-06)
    assert probs[1] == 0.0
    assert states[1] is None

def test_qsc_r2_measurement_statistics_observable_returns_three_s5_36():
    state = basis(2, 0)
    res = measurement_statistics_observable(state, sigmaz())
    assert len(res) == 3

def test_qsc_r2_measurement_statistics_povm_returns_two_s5_37():
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res = measurement_statistics_povm(state, [P0, P1])
    assert len(res) == 2

def test_qsc_r2_measure_observable_returns_tuple_s5_38():
    np.random.seed(42)
    state = basis(2, 0)
    res = measure_observable(state, sigmaz())
    assert len(res) == 2

def test_qsc_r2_measure_povm_returns_tuple_s5_39():
    np.random.seed(42)
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res = measure_povm(state, [P0, P1])
    assert len(res) == 2

def test_qsc_r2_observable_identity_returns_single_s5_40():
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, qeye(2))
    assert len(values) == 1
    assert len(projectors) == 1
    assert len(probs) == 1

def test_qsc_r2_povm_identity_returns_single_s5_41():
    state = basis(2, 0)
    E = Qobj(np.eye(2), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [E])
    assert len(states) == 1
    assert len(probs) == 1
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

def test_qsc_r2_observable_sigmay_on_plusi_s5_42():
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, _, probs = measurement_statistics_observable(state, sigmay())
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_sigmay_on_minusi_s5_43():
    psi = np.array([1, -1j], dtype=complex) / np.sqrt(2)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, _, probs = measurement_statistics_observable(state, sigmay())
    np.testing.assert_allclose(values, [-1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_complex_phase_state_exact_s5_44():
    psi = np.array([0.5, 0.5 * np.exp(1j * np.pi / 4), 0.5 * np.exp(1j * np.pi / 2), 0.5 * np.exp(1j * 3 * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[4], [1]])
    ops = [ket2dm(basis(4, i)) for i in range(4)]
    states, probs = measurement_statistics_povm(state, ops)
    expected = np.abs(psi) ** 2
    np.testing.assert_allclose(probs, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_qutrit_complex_s5_45():
    op_np = np.array([[1, 1j, 0], [-1j, 2, 0], [0, 0, 3]], dtype=complex)
    op = Qobj(op_np, dims=[[3], [3]])
    state = basis(3, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)
    for v in values:
        assert np.isreal(v)

def test_qsc_r2_measure_observable_repeated_runs_s5_46():
    np.random.seed(42)
    state = basis(2, 0)
    for _ in range(5):
        val, new_state = measure_observable(state, sigmaz())
        assert val == pytest.approx(1.0, abs=1e-12)

def test_qsc_r2_measure_povm_repeated_runs_s5_47():
    np.random.seed(42)
    state = basis(2, 0)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    for _ in range(5):
        idx, new_state = measure_povm(state, [P0, P1])
        assert idx == 0

def test_qsc_r2_povm_ket_operator_form_with_complex_phases_s5_48():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = Qobj(np.array([1, 0], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    k1 = Qobj(np.array([0, np.exp(1j * np.pi / 5)], dtype=complex).reshape(-1, 1), dims=[[2], [1]])
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_hermitian_complex_offdiag_s5_49():
    op_np = np.array([[1, 1j], [-1j, 1]], dtype=complex)
    op = Qobj(op_np, dims=[[2], [2]])
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [0.0, 2.0], rtol=1e-10, atol=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measurement_statistics_dispatch_returns_correct_type_s5_50():
    state = basis(2, 0)
    res_obs = measurement_statistics(state, sigmaz())
    assert len(res_obs) == 3
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res_povm = measurement_statistics(state, [P0, P1])
    assert len(res_povm) == 2

def test_qsc_r2_measure_dispatch_returns_correct_type_s5_51():
    np.random.seed(42)
    state = basis(2, 0)
    res_obs = measure(state, sigmaz())
    assert len(res_obs) == 2
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res_povm = measure(state, [P0, P1])
    assert len(res_povm) == 2

def test_qsc_r2_povm_ket_operator_form_three_outcomes_s5_52():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_sigmax_on_plus_s5_53():
    plus = (basis(2, 0) + basis(2, 1)).unit()
    values, _, probs = measurement_statistics_observable(plus, sigmax())
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_sigmax_on_minus_s5_54():
    minus = (basis(2, 0) - basis(2, 1)).unit()
    values, _, probs = measurement_statistics_observable(minus, sigmax())
    np.testing.assert_allclose(values, [-1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_dm_complex_offdiagonal_s5_55():
    rho = _complex_rho_s5(d=2, seed=31)
    rho_np = rho.full()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    np.testing.assert_allclose(probs, [rho_np[0, 0].real, rho_np[1, 1].real], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_dm_complex_offdiagonal_s5_56():
    rho = _complex_rho_s5(d=2, seed=37)
    rho_np = rho.full()
    values, _, probs = measurement_statistics_observable(rho, sigmaz())
    expected = sorted([(1.0, rho_np[0, 0].real), (-1.0, rho_np[1, 1].real)])
    exp_vals = [e[0] for e in expected]
    exp_probs = [e[1] for e in expected]
    np.testing.assert_allclose(values, exp_vals, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, exp_probs, rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_observable_complex_ket_s5_57():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    val, new_state = measure_observable(state, sigmaz())
    assert val in (-1.0, 1.0)
    assert new_state.norm() == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_povm_complex_ket_s5_58():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(state, [P0, P1])
    assert idx in (0, 1)
    assert new_state.norm() == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_observable_identity_on_complex_ket_s5_59():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, projectors, probs = measurement_statistics_observable(state, qeye(2))
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_identity_on_complex_ket_s5_60():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    E = Qobj(np.eye(2), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [E])
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.outer(states[0].full().ravel(), states[0].full().ravel().conj()), np.outer(psi, psi.conj()), rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_three_level_degenerate_s5_61():
    state = basis(3, 0)
    op = Qobj(np.diag([1.0, 1.0, 2.0]), dims=[[3], [3]])
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(values, [1.0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs, [1.0], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_three_level_s5_62():
    psi = np.array([0.5, 0.5 * np.exp(1j * np.pi / 4), 0.5 * np.exp(1j * np.pi / 2), 0.5 * np.exp(1j * 3 * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[4], [1]])
    ops = [ket2dm(basis(4, i)) for i in range(4)]
    states, probs = measurement_statistics_povm(state, ops)
    expected = np.abs(psi) ** 2
    np.testing.assert_allclose(probs, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_observable_dm_complex_s5_63():
    np.random.seed(42)
    rho = _complex_rho_s5(d=2, seed=41)
    val, new_state = measure_observable(rho, sigmaz())
    assert val in (-1.0, 1.0)
    assert new_state.tr().real == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measure_povm_dm_complex_s5_64():
    np.random.seed(42)
    rho = _complex_rho_s5(d=2, seed=43)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    assert new_state.tr().real == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_observable_sigmaz_on_complex_superposition_s5_65():
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    values, _, probs = measurement_statistics_observable(state, sigmaz())
    np.testing.assert_allclose(sorted(probs), [0.5, 0.5], rtol=1e-10, atol=1e-12)

def test_qsc_r2_povm_ket_operator_form_three_outcomes_qubit_s5_66():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    k0 = basis(2, 0)
    k1 = basis(2, 1)
    states, probs = measurement_statistics_povm(state, [k0, k1])
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)

def test_qsc_r2_observable_hermitian_complex_offdiag_2_s5_67():
    op_np = np.array([[0, 1j], [-1j, 0]], dtype=complex)
    op = Qobj(op_np, dims=[[2], [2]])
    state = basis(2, 0)
    values, projectors, probs = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(sorted(values), [-1.0, 1.0], rtol=1e-10, atol=1e-12)
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measurement_statistics_dispatch_observable_complex_s5_68():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    res = measurement_statistics(state, sigmaz())
    values, projectors, probs = res
    assert sum(probs) == pytest.approx(1.0, abs=1e-10)

def test_qsc_r2_measurement_statistics_dispatch_povm_complex_s5_69():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    res = measurement_statistics(state, [P0, P1])
    states, probs = res
    np.testing.assert_allclose(probs, [0.36, 0.64], rtol=1e-10, atol=1e-12)

def test_qsc_r2_measure_dispatch_observable_complex_s5_70():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    val, new_state = measure(state, sigmaz())
    assert val in (-1.0, 1.0)

def test_qsc_r2_measure_dispatch_povm_complex_s5_71():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    idx, new_state = measure(state, [P0, P1])
    assert idx in (0, 1)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm, expect
from qutip.measurement import measurement_statistics_povm, measurement_statistics_observable, measure_observable, measure_povm, measurement_statistics, measure

def test_qsc_r2_povm_non_qobj_raises_s6_1():
    state = basis(2, 0)
    with pytest.raises((TypeError, AttributeError, ValueError)):
        measurement_statistics_povm(state, [np.eye(2), np.eye(2)])
