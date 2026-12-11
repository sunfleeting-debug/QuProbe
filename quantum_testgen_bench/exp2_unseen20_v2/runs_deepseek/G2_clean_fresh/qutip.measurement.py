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

def test_g2_r1_povm_dm_complex_offdiag_oracle_s4_1():
    rho = _complex_rho(seed=7, d=2)
    rho_np = rho.full()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(rho, [P0, P1])
    p0 = np.real(rho_np[0, 0])
    p1 = np.real(rho_np[1, 1])
    np.testing.assert_allclose(probs, [p0, p1], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), np.array([[1, 0], [0, 0]], dtype=complex), atol=1e-09)

def test_g2_r1_observable_complex_ket_eigenvalues_s4_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    vals, projs, probs = measurement_statistics_observable(state, op)
    evals_np = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    for v in vals:
        assert np.min(np.abs(evals_np - v)) < 1e-08
    exp_val = sum((p * v for p, v in zip(probs, vals)))
    expected = np.real(psi.conj() @ H @ psi)
    np.testing.assert_allclose(exp_val, expected, rtol=1e-08, atol=1e-10)

def test_g2_r1_observable_dm_complex_offdiag_s4_3():
    rho = _complex_rho(seed=11, d=2)
    rho_np = rho.full()
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    vals, projs, probs = measurement_statistics_observable(rho, op)
    np.testing.assert_allclose(sum(probs), 1.0, rtol=1e-09, atol=1e-12)
    exp_val = sum((p * v for p, v in zip(probs, vals)))
    expected = np.real(np.trace(rho_np @ H))
    np.testing.assert_allclose(exp_val, expected, rtol=1e-08, atol=1e-10)

def test_g2_r1_povm_unitary_covariance_s4_4():
    rho = _complex_rho(seed=13, d=2)
    U = _complex_unitary(seed=17, d=2)
    rho_rot = U * rho * U.dag()
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    _, probs_orig = measurement_statistics_povm(rho, [P0, P1])
    _, probs_rot = measurement_statistics_povm(rho_rot, [P0, P1])
    np.testing.assert_allclose(sum(probs_orig), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sum(probs_rot), 1.0, rtol=1e-09, atol=1e-12)
    P0r = U * P0 * U.dag()
    P1r = U * P1 * U.dag()
    _, probs_rot2 = measurement_statistics_povm(rho_rot, [P0r, P1r])
    np.testing.assert_allclose(probs_orig, probs_rot2, rtol=1e-08, atol=1e-10)

def test_g2_r1_observable_unitary_covariance_s4_5():
    rho = _complex_rho(seed=19, d=2)
    U = _complex_unitary(seed=23, d=2)
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    op_rot = U * op * U.dag()
    rho_rot = U * rho * U.dag()
    vals1, _, probs1 = measurement_statistics_observable(rho, op)
    vals2, _, probs2 = measurement_statistics_observable(rho_rot, op_rot)
    np.testing.assert_allclose(sorted(vals1), sorted(vals2), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(sorted(probs1), sorted(probs2), rtol=1e-08, atol=1e-10)

def test_g2_r1_measure_observable_roundtrip_s4_6():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    np.random.seed(42)
    val, new_state = measure_observable(state, op)
    H_new = op.full() @ new_state.full()
    np.testing.assert_allclose(H_new, val * new_state.full(), rtol=1e-07, atol=1e-09)

def test_g2_r1_measure_povm_roundtrip_s4_7():
    rho = _complex_rho(seed=29, d=2)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    np.random.seed(42)
    idx, new_state = measure_povm(rho, [P0, P1])
    assert idx in (0, 1)
    np.testing.assert_allclose(new_state.tr(), 1.0, rtol=1e-09, atol=1e-12)
    arr = new_state.full()
    np.testing.assert_allclose(arr[0, 1], 0, atol=1e-09)
    np.testing.assert_allclose(arr[1, 0], 0, atol=1e-09)

def test_g2_r1_dispatch_consistency_s4_8():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = np.array([[0.3, 0.4 - 0.5j], [0.4 + 0.5j, -0.7]], dtype=complex)
    op = Qobj(H, dims=[[2], [2]])
    vals1, projs1, probs1 = measurement_statistics(state, op)
    vals2, projs2, probs2 = measurement_statistics_observable(state, op)
    np.testing.assert_allclose(vals1, vals2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(probs1, probs2, rtol=1e-09, atol=1e-12)
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    s1, p1 = measurement_statistics(state, [P0, P1])
    s2, p2 = measurement_statistics_povm(state, [P0, P1])
    np.testing.assert_allclose(p1, p2, rtol=1e-09, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.measurement import measurement_statistics_povm

def test_g2_r1_povm_ket_complex_phase_oracle_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    P0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    P1 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex), dims=[[2], [2]])
    states, probs = measurement_statistics_povm(state, [P0, P1])
    expected = [abs(psi[0]) ** 2, abs(psi[1]) ** 2]
    np.testing.assert_allclose(probs, expected, rtol=1e-09, atol=1e-12)
    s0 = states[0].full().ravel()
    s1 = states[1].full().ravel()
    s0 = s0 / np.linalg.norm(s0)
    s1 = s1 / np.linalg.norm(s1)
    for s in (s0, s1):
        nz = np.flatnonzero(np.abs(s) > 1e-12)
        if len(nz):
            ph = s[nz[0]] / abs(s[nz[0]])
            s /= ph
    np.testing.assert_allclose(s0, [1, 0], atol=1e-09)
    np.testing.assert_allclose(s1, [0, 1], atol=1e-09)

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

def test_g2_r2_povm_dm_matches_explicit_numpy_s6_1():
    rho = _complex_rho_s6(seed=7, d=2)
    rho_np = rho.full()
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    states, probs = measurement_statistics_povm(rho, ops)
    expected_probs = [np.real(rho_np[0, 0]), np.real(rho_np[1, 1])]
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(states[0].full(), np.diag([1.0, 0.0]), atol=1e-09)
    np.testing.assert_allclose(states[1].full(), np.diag([0.0, 1.0]), atol=1e-09)

def test_g2_r2_observable_statistics_matches_eigendecomposition_s6_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = Qobj(np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, -0.7]]), dims=[[2], [2]])
    vals, projs, probs = measurement_statistics_observable(state, H)
    evals_np, evecs_np = np.linalg.eigh(H.full())
    order = np.argsort(evals_np)
    evals_np = evals_np[order]
    evecs_np = evecs_np[:, order]
    expected_probs = [abs(evecs_np[:, k].conj() @ psi) ** 2 for k in range(2)]
    np.testing.assert_allclose(vals, evals_np, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(probs, expected_probs, rtol=1e-09, atol=1e-12)
    total = sum((p.full() for p in projs))
    np.testing.assert_allclose(total, np.eye(2), atol=1e-09)

def test_g2_r2_observable_degenerate_grouping_s6_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = qeye(2)
    vals, projs, probs = measurement_statistics_observable(state, H)
    assert len(vals) == 1
    assert len(projs) == 1
    np.testing.assert_allclose(probs, [1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(vals, [1.0], rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(projs[0].full(), np.eye(2), atol=1e-09)

def test_g2_r2_povm_ket_vs_dm_consistency_s6_4():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    dm = ket2dm(ket)
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(ket, ops)
    _, probs_dm = measurement_statistics_povm(dm, ops)
    np.testing.assert_allclose(probs_ket, probs_dm, rtol=1e-09, atol=1e-12)

def test_g2_r2_povm_ket_operators_path_s6_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    ket_ops = [basis(2, 0), basis(2, 1)]
    proj_ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    _, probs_ket = measurement_statistics_povm(state, ket_ops)
    _, probs_proj = measurement_statistics_povm(state, proj_ops)
    np.testing.assert_allclose(probs_ket, probs_proj, rtol=1e-09, atol=1e-12)

def test_g2_r2_povm_not_summing_to_identity_raises_s6_6():
    state = basis(2, 0)
    ops = [basis(2, 0).proj()]
    with pytest.raises(ValueError):
        measurement_statistics_povm(state, ops)

def test_g2_r2_measure_observable_returns_valid_outcome_s6_7():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    H = Qobj(np.array([[1.0, 0.3 + 0.2j], [0.3 - 0.2j, -0.7]]), dims=[[2], [2]])
    evals_np = np.linalg.eigvalsh(H.full())
    for _ in range(20):
        val, out = measure_observable(state, H)
        assert np.min(np.abs(evals_np - val)) < 1e-09
        assert out.isket
        np.testing.assert_allclose(out.norm(), 1.0, rtol=1e-09, atol=1e-12)

def test_g2_r2_measure_povm_returns_valid_index_and_state_s6_8():
    np.random.seed(42)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    ops = [basis(2, 0).proj(), basis(2, 1).proj()]
    for _ in range(20):
        idx, out = measure_povm(state, ops)
        assert idx in (0, 1)
        assert out.isket
        np.testing.assert_allclose(out.norm(), 1.0, rtol=1e-09, atol=1e-12)
