# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def _random_herm(dim, rng):
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m + m.conj().T
    return Qobj(m)

def test_propagator_list_time_returns_list_s0_1():
    H = sigmaz() * 0.3
    tlist = [0.0, 0.5, 1.0, 1.5]
    out = propagator(H, tlist)
    assert isinstance(out, list)
    assert len(out) == len(tlist)
    assert (out[0] - qeye(2)).norm() < 1e-08
    for t, U in zip(tlist, out):
        expected = (-1j * H * t).expm()
        assert (U - expected).norm() < 1e-06

def test_propagator_composition_identity_s0_2():
    H = sigmay() * 0.7
    tlist = [0.0, 0.4, 0.9, 1.3]
    out = propagator(H, tlist)
    U01 = out[1]
    U12 = propagator(H, tlist[2] - tlist[1])
    U02 = out[2]
    assert (U02 - U12 * U01).norm() < 1e-06

def test_propagator_steadystate_dissipative_s0_3():
    H = 0 * sigmaz()
    c_ops = [0.5 * sigmax(), 0.5 * sigmay(), 0.5 * sigmaz()]
    U = propagator(H, 5.0, c_ops=c_ops)
    rho = propagator_steadystate(U)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06
    expected = 0.5 * qeye(2)
    assert (rho - expected).norm() < 0.001

def test_propagator_class_inv_s0_4():
    H = sigmax() * 0.5
    prop = Propagator(H)
    U = prop(1.0)
    Uinv = prop.inv(1.0)
    assert (U * Uinv - qeye(2)).norm() < 1e-06
    assert (Uinv * U - qeye(2)).norm() < 1e-06

def test_propagator_class_t_start_equal_t_s0_5():
    H = sigmax() * 0.5
    prop = Propagator(H)
    U = prop(0.5, t_start=0.5)
    assert (U - qeye(2)).norm() < 1e-06

def test_propagator_class_multitraj_raises_s0_6():
    from qutip.solver.mcsolve import MCSolver
    H = sigmax() * 0.5
    c_ops = [0.1 * sigmaz()]
    solver = MCSolver(H, c_ops=c_ops)
    with pytest.raises(TypeError, match='Non-deterministic'):
        Propagator(solver)

def test_propagator_class_composition_s0_7():
    H = sigmax() * 0.5
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop(1.0)
    assert (U2 - U1 * U1).norm() < 1e-06

def test_propagator_class_memoize_min_s0_8():
    H = sigmax() * 0.5
    prop = Propagator(H, memoize=1)
    assert prop.memoize >= 3

def test_propagator_class_tol_s0_9():
    H = sigmax() * 0.5
    prop = Propagator(H, tol=1e-10)
    assert prop.tol == 1e-10

def test_propagator_steadystate_complex_s0_10():
    H = qutip.Qobj(np.diag([0.0, 1.0, 2.0]))
    c_ops = [0.5 * qutip.Qobj(np.diag([1.0, 0.0, 0.0]))]
    U = propagator(H, 5.0, c_ops=c_ops)
    rho = propagator_steadystate(U)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-06
    expected = qutip.Qobj(np.diag([1.0, 0.0, 0.0]))
    assert (rho - expected).norm() < 0.001

def test_propagator_class_lookup_exact_s0_11():
    H = sigmax() * 0.5
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop(0.5)
    assert (U1 - U2).norm() < 1e-12

def test_propagator_class_lookup_nearby_s0_12():
    H = sigmax() * 0.5
    prop = Propagator(H, tol=1e-06)
    U1 = prop(0.5)
    U2 = prop(0.5 + 1e-08)
    assert (U1 - U2).norm() < 1e-06

def test_propagator_class_insert_removal_s0_13():
    H = sigmax() * 0.5
    prop = Propagator(H, memoize=3)
    for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
        prop(t)
    assert len(prop.times) <= 3

def test_propagator_class_constant_args_no_reset_s0_14():
    H = sigmax() * 0.5
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop(0.5, a=1.0)
    assert (U1 - U2).norm() < 1e-12

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def _random_herm_s1(dim, rng):
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m + m.conj().T
    return Qobj(m)

def test_propagator_piecewise_constant_s1_1():
    H = QobjEvo([[sigmaz(), lambda t: 1.0 if t < 0.5 else 2.0]])
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    out = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(out, list)
    assert len(out) == 3
    assert (out[0] - qeye(2)).norm() < 1e-08
    expected_05 = (-1j * sigmaz() * 0.5).expm()
    assert (out[1] - expected_05).norm() < 1e-06
    expected_10 = (-1j * sigmaz() * 1.0).expm() @ expected_05
    assert (out[2] - expected_10).norm() < 1e-06

def test_propagator_piecewise_scalar_time_s1_2():
    H = QobjEvo([[sigmaz(), lambda t: 1.0 if t < 0.5 else 2.0]])
    U = propagator(H, 1.0, piecewise_t=[0.5])
    assert isinstance(U, Qobj)
    expected = (-1j * sigmaz() * 1.0).expm() @ (-1j * sigmaz() * 0.5).expm()
    assert (U - expected).norm() < 1e-06

def test_propagator_steadystate_unitary_s1_3():
    H = sigmaz() * 0.5
    U = propagator(H, 2 * np.pi)
    U_super = qutip.to_super(U)
    rho = propagator_steadystate(U_super)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08
    evals = rho.eigenenergies()
    assert abs(evals[0]) < 1e-08
    assert abs(evals[1] - 1.0) < 1e-08

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def _random_herm_s2(dim, rng):
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m + m.conj().T
    return Qobj(m)

def test_propagator_init_with_solver_s2_1():
    H = sigmaz()
    solver = qutip.SESolver(H)
    prop = Propagator(solver)
    assert prop.solver is solver
    U0 = prop(0)
    assert U0 == qeye(2)

def test_propagator_init_with_c_ops_uses_mesolver_s2_2():
    H = sigmaz()
    c_ops = [sigmax()]
    prop = Propagator(H, c_ops=c_ops)
    assert isinstance(prop.solver, qutip.MESolver)
    U = prop(0.1)
    assert U.type == 'super'
    assert U.dims == [[[2], [2]], [[2], [2]]]

def test_propagator_init_with_super_hamiltonian_uses_mesolver_s2_3():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    prop = Propagator(L)
    assert isinstance(prop.solver, qutip.MESolver)
    U = prop(0.1)
    assert U.type == 'super'

def test_propagator_init_multitraj_raises_s2_4():
    H = sigmaz()
    c_ops = [sigmax()]
    mcsolve = qutip.MCSolver(H, c_ops)
    with pytest.raises(TypeError):
        Propagator(mcsolve)

def test_propagator_call_with_args_s2_5():
    H = sigmaz() * qutip.QobjEvo([[sigmaz(), lambda t, args: args.get('w', 1.0)]])
    prop = Propagator(H, args={'w': 1.0})
    U1 = prop(0.5, w=2.0)
    U2 = prop(0.5, w=1.0)
    assert (U1 - U2).norm() > 1e-06

def test_propagator_call_identity_at_zero_s2_6():
    H = sigmax()
    prop = Propagator(H)
    U = prop(0)
    assert (U - qeye(2)).norm() < 1e-12

def test_propagator_call_memoization_s2_7():
    H = sigmaz()
    prop = Propagator(H, memoize=5)
    U1 = prop(0.3)
    U2 = prop(0.3)
    assert (U1 - U2).norm() < 1e-12

def test_propagator_piecewise_basic_s2_8():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    assert (props[0] - qeye(2)).norm() < 1e-12
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-08

def test_propagator_piecewise_with_c_ops_s2_9():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(sigmax())]
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t, c_ops=c_ops)
    assert len(props) == 3
    assert props[0].type == 'super'
    assert props[0].dims == [[[2], [2]], [[2], [2]]]

def test_propagator_piecewise_with_args_s2_10():
    H = QobjEvo([[sigmaz(), lambda t, args: args.get('w', 1.0)]])
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t, args={'w': 2.0})
    assert len(props) == 3
    expected = (-1j * sigmaz() * 2.0 * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-08

def test_propagator_piecewise_piecewise_t_outside_range_s2_11():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.5, 1.0]
    piecewise_t = [-1.0, 2.0]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-08

def test_propagator_piecewise_multiple_pieces_s2_12():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.25, 0.5, 0.75, 1.0]
    piecewise_t = [0.25, 0.5, 0.75]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 5
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[-1] - expected).norm() < 1e-08

def test_propagator_steadystate_pure_s2_13():
    H = sigmaz()
    U = (-1j * qutip.liouvillian(H) * 1.0).expm()
    rho_ss = propagator_steadystate(U)
    assert abs(rho_ss.tr() - 1.0) < 1e-08

def test_propagator_inv_s2_14():
    H = sigmaz()
    prop = Propagator(H)
    t = 0.5
    U = prop(t)
    U_inv = prop.inv(t)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-08

def test_propagator_inv_with_t_start_s2_15():
    H = sigmaz()
    prop = Propagator(H)
    t = 1.0
    t_start = 0.5
    U = prop(t, t_start=t_start)
    U_inv = prop.inv(t, t_start=t_start)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-08

def test_propagator_inv_method_s2_16():
    H = sigmaz()
    prop = Propagator(H)
    t = 0.4
    U = prop(t)
    U_inv = prop._inv(U)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-08

def test_propagator_nonunitary_s2_17():
    H = sigmaz() - 0.1j * sigmax()
    prop = Propagator(H)
    U = prop(0.5)
    assert not U.isherm or (U * U.dag() - qeye(2)).norm() > 1e-06

def test_propagator_piecewise_composite_s2_18():
    H = QobjEvo(tensor(sigmaz(), qeye(2)))
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    assert props[0].dims == [[2, 2], [2, 2]]

def test_propagator_call_t_start_equals_t_s2_19():
    H = sigmaz()
    prop = Propagator(H)
    U = prop(0.5, t_start=0.5)
    assert (U - qeye(2)).norm() < 1e-12

def test_propagator_steadystate_trace_s2_20():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    U = (-L * 50.0).expm()
    rho_ss = propagator_steadystate(U)
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def _random_herm_s3(dim, rng):
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m + m.conj().T
    return Qobj(m)

def test_propagator_init_with_solver_s3_1():
    H = sigmaz()
    solver = qutip.SESolver(H)
    prop = Propagator(solver)
    assert prop.solver is solver
    U0 = prop(0)
    assert (U0 - qeye(2)).norm() < 1e-12

def test_propagator_init_with_c_ops_uses_mesolver_s3_2():
    H = sigmaz()
    c_ops = [sigmax()]
    prop = Propagator(H, c_ops=c_ops)
    assert isinstance(prop.solver, qutip.MESolver)
    U = prop(0.1)
    assert U.type == 'super'
    assert U.dims == [[[2], [2]], [[2], [2]]]

def test_propagator_init_with_super_hamiltonian_uses_mesolver_s3_3():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    prop = Propagator(L)
    assert isinstance(prop.solver, qutip.MESolver)
    U = prop(0.1)
    assert U.type == 'super'

def test_propagator_init_multitraj_raises_s3_4():
    H = sigmaz()
    c_ops = [sigmax()]
    mcsolve = qutip.MCSolver(H, c_ops)
    with pytest.raises(TypeError):
        Propagator(mcsolve)

def test_propagator_call_with_args_s3_5():
    H = QobjEvo([[sigmaz(), lambda t, args: args.get('w', 1.0)]])
    prop = Propagator(H, args={'w': 1.0})
    U1 = prop(0.5, w=2.0)
    U2 = prop(0.5, w=1.0)
    assert (U1 - U2).norm() > 1e-06

def test_propagator_call_returns_correct_unitary_s3_6():
    H = sigmaz()
    prop = Propagator(H)
    t = 0.7
    U = prop(t)
    expected = (-1j * H * t).expm()
    assert (U - expected).norm() < 1e-06

def test_propagator_call_identity_at_zero_s3_7():
    H = sigmax()
    prop = Propagator(H)
    U = prop(0)
    assert (U - qeye(2)).norm() < 1e-12

def test_propagator_call_memoization_s3_8():
    H = sigmaz()
    prop = Propagator(H, memoize=5)
    U1 = prop(0.3)
    U2 = prop(0.3)
    assert (U1 - U2).norm() < 1e-12

def test_propagator_piecewise_basic_s3_9():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    assert (props[0] - qeye(2)).norm() < 1e-12
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-06

def test_propagator_piecewise_with_c_ops_s3_10():
    H = QobjEvo(sigmaz())
    c_ops = [QobjEvo(sigmax())]
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t, c_ops=c_ops)
    assert len(props) == 3
    assert props[0].type == 'super'
    assert props[0].dims == [[[2], [2]], [[2], [2]]]

def test_propagator_piecewise_with_args_s3_11():
    H = QobjEvo([[sigmaz(), lambda t, args: args.get('w', 1.0)]])
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t, args={'w': 2.0})
    assert len(props) == 3
    expected = (-1j * sigmaz() * 2.0 * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-06

def test_propagator_piecewise_piecewise_t_outside_range_s3_12():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.5, 1.0]
    piecewise_t = [-1.0, 2.0]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[2] - expected).norm() < 1e-06

def test_propagator_piecewise_multiple_pieces_s3_13():
    H = QobjEvo(sigmaz())
    tlist = [0, 0.25, 0.5, 0.75, 1.0]
    piecewise_t = [0.25, 0.5, 0.75]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 5
    expected = (-1j * sigmaz() * 1.0).expm()
    assert (props[-1] - expected).norm() < 1e-06

def test_propagator_steadystate_pure_s3_14():
    H = sigmaz()
    U = (-1j * qutip.liouvillian(H) * 1.0).expm()
    rho_ss = propagator_steadystate(U)
    assert abs(rho_ss.tr() - 1.0) < 1e-06

def test_propagator_inv_s3_15():
    H = sigmaz()
    prop = Propagator(H)
    t = 0.5
    U = prop(t)
    U_inv = prop.inv(t)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-06

def test_propagator_inv_with_t_start_s3_16():
    H = sigmaz()
    prop = Propagator(H)
    t = 1.0
    t_start = 0.5
    U = prop(t, t_start=t_start)
    U_inv = prop.inv(t, t_start=t_start)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-06

def test_propagator_inv_method_s3_17():
    H = sigmaz()
    prop = Propagator(H)
    t = 0.4
    U = prop(t)
    U_inv = prop._inv(U)
    prod = U * U_inv
    assert (prod - qeye(2)).norm() < 1e-06

def test_propagator_nonunitary_s3_18():
    H = sigmaz() - 0.1j * sigmax()
    prop = Propagator(H)
    U = prop(0.5)
    assert (U * U.dag() - qeye(2)).norm() > 1e-06

def test_propagator_composite_system_s3_19():
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmax())
    prop = Propagator(H)
    t = 0.3
    U = prop(t)
    expected = (-1j * H * t).expm()
    assert (U - expected).norm() < 1e-06
    assert U.dims == [[2, 2], [2, 2]]

def test_propagator_piecewise_composite_s3_20():
    H = QobjEvo(tensor(sigmaz(), qeye(2)))
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    assert props[0].dims == [[2, 2], [2, 2]]

def test_propagator_call_negative_t_s3_21():
    H = sigmaz()
    prop = Propagator(H)
    U = prop(-0.5)
    expected = (-1j * H * -0.5).expm()
    assert (U - expected).norm() < 1e-06

def test_propagator_call_t_start_equals_t_s3_22():
    H = sigmaz()
    prop = Propagator(H)
    U = prop(0.5, t_start=0.5)
    assert (U - qeye(2)).norm() < 1e-12

def test_propagator_steadystate_trace_s3_23():
    L = qutip.liouvillian(sigmaz(), [sigmax()])
    U = (-L * 50.0).expm()
    rho_ss = propagator_steadystate(U)
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    assert (rho_ss - rho_ss.dag()).norm() < 1e-06

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo
from qutip.core import data as _data
from scipy.linalg import expm

def test_qsc_r1_steadystate_diagonal_exact_s4_1():
    """[SHALLOW-ORACLE-API] exact quantitative check on diagonal superoperator."""
    phases = np.array([1.0, np.exp(1j * 0.5), np.exp(1j * 1.0), np.exp(1j * 1.5)])
    U = Qobj(np.diag(phases), dims=[[[2], [2]], [[2], [2]]])
    res = propagator_steadystate(U)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(res.full(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(res.full()), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_steadystate_amplitude_damping_s4_2():
    """[SHALLOW-ORACLE-API] exact steady state of amplitude damping channel."""
    gamma = 0.3
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    U_np = np.kron(K0, K0.conj()) + np.kron(K1, K1.conj())
    U = Qobj(U_np, dims=[[[2], [2]], [[2], [2]]])
    res = propagator_steadystate(U)
    expected = np.array([[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_allclose(res.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_steadystate_depolarizing_s4_3():
    """[SHALLOW-ORACLE-API] exact steady state of depolarizing channel is I/2."""
    p = 0.3
    vecI = np.eye(2).flatten(order='F')
    vecI2 = (np.eye(2) / 2).flatten(order='F')
    U_np = (1 - p) * np.eye(4) + p * np.outer(vecI2, vecI.conj())
    U = Qobj(U_np, dims=[[[2], [2]], [[2], [2]]])
    res = propagator_steadystate(U)
    expected = np.eye(2) / 2
    np.testing.assert_allclose(res.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_with_c_ops_s4_4():
    """[O1] propagator with c_ops returns superoperator; U(0) = I."""
    H = 0.7 * sigmax() + 0.3 * sigmay() + 0.5 * sigmaz()
    c_ops = [0.1 * sigmaz()]
    U0 = propagator(H, 0.0, c_ops=c_ops)
    assert U0.shape == (4, 4)
    np.testing.assert_allclose(U0.full(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_piecewise_complex_s4_5():
    """[O1] piecewise propagator matches expm on each interval."""
    H = QobjEvo(0.7 * sigmax() + 0.3 * sigmay() + 0.5 * sigmaz())
    tlist = [0, 0.5, 1.0]
    piecewise_t = [0.5]
    out = propagator_piecewise(H, tlist, piecewise_t)
    assert len(out) == 3
    np.testing.assert_allclose(out[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)
    H_np = H(0.25).full()
    np.testing.assert_allclose(out[1].full(), expm(-1j * H_np * 0.5), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[2].full(), expm(-1j * H_np * 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_call_t_start_cte_s4_6():
    """[O1] constant H: U(t, t_start) = U(t - t_start)."""
    H = 0.7 * sigmax() + 0.3 * sigmay() + 0.5 * sigmaz()
    prop = Propagator(H)
    assert prop.cte is True
    U_partial = prop(1.0, t_start=0.5)
    U_half = prop(0.5)
    np.testing.assert_allclose(U_partial.full(), U_half.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_memoize_s4_7():
    """[O3] memoize bounds cache size."""
    H = 0.7 * sigmax() + 0.3 * sigmay() + 0.5 * sigmaz()
    prop = Propagator(H, memoize=3)
    for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
        prop(t)
    assert len(prop.times) <= 3
    assert len(prop.props) <= 3

def test_qsc_r1_propagator_lookup_cache_s4_8():
    """[O3] repeated lookup returns cached object."""
    H = 0.7 * sigmax() + 0.3 * sigmay() + 0.5 * sigmaz()
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop(0.5)
    assert U1 is U2

def test_qsc_r1_propagator_multitraj_error_s4_9():
    """[O4] MultiTrajSolver rejected with TypeError."""
    from qutip.solver.mcsolve import MCSolver
    H = sigmax()
    solver = MCSolver(H, [sigmaz()])
    with pytest.raises(TypeError, match='Non-deterministic'):
        Propagator(solver)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def test_qsc_r2_inv_nonunitary_branch_s5_1():
    H = Qobj(np.array([[0.5, 1.0 + 0.5j], [0.0, -0.3j]]), dims=[[2], [2]])
    prop = Propagator(H)
    assert prop.unitary is False
    U = prop(0.5)
    Uinv = prop._inv(U)
    np.testing.assert_allclose((U * Uinv).full(), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((Uinv * U).full(), np.eye(2), rtol=1e-06, atol=1e-07)
    Uinv2 = prop.inv(0.5)
    np.testing.assert_allclose(Uinv2.full(), Uinv.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_H_not_qobj_s5_2():
    H = [[sigmax(), lambda t, args: 1.0]]
    U = propagator(H, 0.5)
    H_ev = QobjEvo(H)
    U_ref = propagator(H_ev, 0.5)
    np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_c_ops_not_list_s5_3():
    H = sigmaz() * 0.5
    c_ops = sigmax()
    U = propagator(H, 0.3, c_ops=c_ops)
    U_ref = propagator(H, 0.3, c_ops=[sigmax()])
    np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_call_t_start_nonconstant_s5_4():
    H = [[sigmaz(), lambda t, args: 1.0 + 0.1 * t]]
    prop = Propagator(H)
    assert prop.cte is False
    U = prop(1.0, t_start=0.3)
    U_full = prop(1.0)
    U_start = prop(0.3)
    Uinv_start = prop._inv(U_start)
    expected = U_full * Uinv_start
    np.testing.assert_allclose(U.full(), expected.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_call_t_start_constant_s5_5():
    H = sigmaz() * 0.5
    prop = Propagator(H)
    assert prop.cte is True
    U = prop(1.0, t_start=0.3)
    U_ref = prop(0.7)
    np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_vs_expm_complex_s5_6():
    rng = np.random.default_rng(123)
    d = 2
    H_np = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = Qobj(H_np, dims=[[2], [2]])
    t = 0.37
    U = propagator(H, t)
    from scipy.linalg import expm
    U_ref = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_list_output_s5_7():
    H = sigmaz() * 0.5
    tlist = [0.0, 0.3, 0.7]
    Us = propagator(H, tlist)
    assert isinstance(Us, list)
    assert len(Us) == 3
    np.testing.assert_allclose(Us[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)
    from scipy.linalg import expm
    for t, U in zip(tlist, Us):
        U_ref = expm(-1j * H.full() * t)
        np.testing.assert_allclose(U.full(), U_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_inv_roundtrip_s5_8():
    H = Qobj(np.array([[0.5, 1.0 + 0.5j], [0.0, -0.3j]]), dims=[[2], [2]])
    prop = Propagator(H)
    t = 0.4
    U = prop(t)
    Uinv = prop.inv(t)
    np.testing.assert_allclose((U * Uinv).full(), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((Uinv * U).full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_basis_covariance_s5_9():
    rng = np.random.default_rng(99)
    d = 2
    H_np = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = Qobj(H_np, dims=[[2], [2]])
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    H2 = Qobj(V @ H_np @ V.conj().T, dims=[[2], [2]])
    t = 0.3
    U1 = propagator(H, t)
    U2 = propagator(H2, t)
    expected = V @ U1.full() @ V.conj().T
    np.testing.assert_allclose(U2.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_args_memoize_s5_10():
    H = [[sigmaz(), lambda t, args: args.get('w', 1.0)]]
    prop = Propagator(H, args={'w': 0.5}, memoize=5)
    U1 = prop(0.5)
    U2 = prop(0.5)
    np.testing.assert_allclose(U1.full(), U2.full(), rtol=1e-06, atol=1e-07)
    U3 = prop(0.5, w=1.0)
    assert not np.allclose(U1.full(), U3.full(), atol=0.001)

def test_qsc_r2_propagator_compute_backward_s5_11():
    H = [[sigmaz(), lambda t, args: 1.0 + 0.1 * t]]
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop(0.2)
    from scipy.linalg import expm
    integral = 0.2 + 0.05 * 0.04
    U_ref = expm(-1j * sigmaz().full() * integral)
    np.testing.assert_allclose(U2.full(), U_ref, rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_superoperator_s5_12():
    H = sigmaz() * 0.5
    c_ops = [sigmax() * 0.1]
    L = qutip.liouvillian(H, c_ops)
    U = propagator(L, 0.3)
    U_ref = propagator(H, 0.3, c_ops=c_ops)
    np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_solver_input_s5_13():
    from qutip.solver.sesolve import SESolver
    H = sigmaz() * 0.5
    solver = SESolver(H)
    prop = Propagator(solver)
    U = prop(0.4)
    U_ref = propagator(H, 0.4)
    np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_multitraj_raises_s5_14():
    from qutip.solver.mcsolve import MCSolver
    H = sigmaz()
    c_ops = [sigmax() * 0.1]
    solver = MCSolver(H, c_ops=c_ops)
    with pytest.raises(TypeError, match='Non-deterministic solvers'):
        Propagator(solver)

def test_qsc_r2_propagator_piecewise_param_s5_15():
    H = QobjEvo(sigmaz() * 0.5)
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    Us = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(Us, list)
    assert len(Us) == 3
    Us_ref = propagator_piecewise(H, tlist, piecewise_t)
    for U, U_ref in zip(Us, Us_ref):
        np.testing.assert_allclose(U.full(), U_ref.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_piecewise_scalar_t_s5_16():
    H = QobjEvo(sigmaz() * 0.5)
    piecewise_t = [0.5]
    U = propagator(H, 1.0, piecewise_t=piecewise_t)
    Us = propagator(H, [0.0, 1.0], piecewise_t=piecewise_t)
    np.testing.assert_allclose(U.full(), Us[-1].full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_insert_eviction_s5_17():
    H = [[sigmaz(), lambda t, args: 1.0 + 0.1 * t]]
    prop = Propagator(H, memoize=3)
    for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
        prop(t)
    assert len(prop.times) <= 3
    assert len(prop.props) <= 3

def test_qsc_r2_propagator_lookup_exact_s5_18():
    H = sigmaz() * 0.5
    prop = Propagator(H)
    U1 = prop(0.5)
    U2 = prop._lookup_or_compute(0.5)
    np.testing.assert_allclose(U1.full(), U2.full(), rtol=1e-06, atol=1e-07)
    assert 0.5 in prop.times

def test_qsc_r2_propagator_3level_s5_19():
    rng = np.random.default_rng(77)
    d = 3
    H_np = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_np = (H_np + H_np.conj().T) / 2
    H = Qobj(H_np, dims=[[3], [3]])
    t = 0.25
    U = propagator(H, t)
    from scipy.linalg import expm
    U_ref = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), U_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((U * U.dag()).full(), np.eye(3), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def test_qsc_r2_init_heom_raises_s6_1():
    from qutip.solver.heom.bofin_solvers import HEOMSolver
    from qutip.solver.heom.bofin_baths import DrudeLorentzBath
    H = sigmaz()
    Q = sigmax()
    bath = DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=1.0, Nk=2)
    heom = HEOMSolver(H, bath, max_depth=2)
    with pytest.raises(NotImplementedError, match='HEOM is not supported'):
        Propagator(heom)

def test_qsc_r2_piecewise_vs_direct_s6_2():
    H = QobjEvo(sigmaz() * 0.5)
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    Us = propagator_piecewise(H, tlist, piecewise_t)
    assert len(Us) == 3
    np.testing.assert_allclose(Us[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)
    from scipy.linalg import expm
    H0 = H(0).full()
    U_ref = expm(-1j * H0 * 0.5)
    np.testing.assert_allclose(Us[1].full(), U_ref, rtol=1e-06, atol=1e-07)
    U_ref2 = expm(-1j * H0 * 1.0)
    np.testing.assert_allclose(Us[2].full(), U_ref2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_piecewise_with_c_ops_s6_3():
    H = QobjEvo(sigmaz() * 0.5)
    c_ops = [QobjEvo(sigmax() * 0.1)]
    tlist = [0.0, 0.5]
    Us = propagator_piecewise(H, tlist, [], c_ops=c_ops)
    assert len(Us) == 2
    np.testing.assert_allclose(Us[0].full(), np.eye(4), rtol=1e-06, atol=1e-07)
    from qutip import liouvillian
    L = liouvillian(H(0), [c(0) for c in c_ops])
    from scipy.linalg import expm
    U_ref = expm(L.full() * 0.5)
    np.testing.assert_allclose(Us[1].full(), U_ref, rtol=1e-06, atol=1e-07)
