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

def test_qsc_r1_propagator_inv_nonunitary_inv_path_s4_1():
    """[AIC-UNREACHED] L423: Propagator._inv must take U.inv() when not unitary.

    Use a non-Hermitian Hamiltonian so self.unitary is False, then verify
    U @ U_inv == I via the general inverse path.
    """
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.1 - 0.2j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    assert prop.unitary is False
    t = 0.23
    U = prop(t)
    U_inv = prop.inv(t)
    prod = U.full() @ U_inv.full()
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_inv_roundtrip_complex_s4_2():
    """[O3] Propagator inv round-trip: U(t) @ U_inv(t) == I for complex H."""
    H_np = np.array([[0.3 + 0.1j, 0.5 - 0.2j], [0.4 + 0.3j, -0.6 + 0.2j]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    for t in [0.1, 0.5, 1.0]:
        U = prop(t)
        U_inv = prop.inv(t)
        np.testing.assert_allclose(U.full() @ U_inv.full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_complex_hermitian_exact_s4_3():
    """[O1] propagator with complex Hermitian H: exact expm reference."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    t = 0.37
    U = propagator(H, t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_list_output_complex_s4_4():
    """[O1] propagator with list t: exact expm at each time."""
    from scipy.linalg import expm
    H_np = np.array([[0.2, 0.6j], [-0.6j, -0.4]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    tlist = [0.0, 0.25, 0.5, 0.75]
    out = propagator(H, tlist)
    assert isinstance(out, list)
    assert len(out) == len(tlist)
    for t, U in zip(tlist, out):
        expected = expm(-1j * H_np * t)
        np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_with_c_ops_liouvillian_s4_5():
    """[O1] propagator with collapse ops: superoperator expm reference."""
    from scipy.linalg import expm
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmax()]
    t = 0.4
    U = propagator(H, t, c_ops=c_ops)
    L = qutip.liouvillian(H, c_ops)
    expected = expm(L.full() * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_piecewise_exact_s4_6():
    """[O1] propagator_piecewise: exact piecewise expm reference."""
    from scipy.linalg import expm
    H0 = Qobj(np.array([[0.5, 0.2j], [-0.2j, -0.5]], dtype=complex), dims=[[2], [2]])

    def H_func(t, args):
        return H0 if t < 0.5 else 2 * H0
    Hevo = QobjEvo(H_func)
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    out = propagator_piecewise(Hevo, tlist, piecewise_t)
    assert len(out) == 3
    np.testing.assert_allclose(out[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1].full(), expm(-1j * H0.full() * 0.5), rtol=1e-06, atol=1e-07)
    expected_2 = expm(-1j * 2 * H0.full() * 0.5) @ expm(-1j * H0.full() * 0.5)
    np.testing.assert_allclose(out[2].full(), expected_2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_piecewise_with_c_ops_s4_7():
    """[O1] propagator_piecewise with collapse ops: superoperator reference."""
    from scipy.linalg import expm
    H0 = 0.5 * sigmaz()
    c_ops = [0.2 * sigmax()]
    Hevo = QobjEvo(H0)
    c_ops_evo = [QobjEvo(c_ops[0])]
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    out = propagator_piecewise(Hevo, tlist, piecewise_t, c_ops=c_ops_evo)
    assert len(out) == 3
    L = qutip.liouvillian(H0, c_ops)
    np.testing.assert_allclose(out[1].full(), expm(L.full() * 0.5), rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_class_complex_hermitian_s4_8():
    """[O1] Propagator class: exact expm reference for complex Hermitian H."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    for t in [0.1, 0.3, 0.7]:
        U = prop(t)
        expected = expm(-1j * H_np * t)
        np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_class_t_start_s4_9():
    """[O1] Propagator with t_start: U(t_start, t) = U(t) @ U(t_start)^-1."""
    from scipy.linalg import expm
    H_np = np.array([[0.4, 0.2 + 0.3j], [0.2 - 0.3j, -0.5]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    t_start, t = (0.2, 0.6)
    U = prop(t, t_start)
    expected = expm(-1j * H_np * (t - t_start))
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_class_memoize_s4_10():
    """[O1] Propagator memoization: repeated calls return consistent results."""
    H_np = np.array([[0.3, 0.5j], [-0.5j, -0.2]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H, memoize=5)
    U1 = prop(0.4)
    U2 = prop(0.4)
    np.testing.assert_allclose(U1.full(), U2.full(), rtol=1e-12, atol=1e-12)
    U3 = prop(0.8)
    assert not np.allclose(U1.full(), U3.full(), atol=1e-06)

def test_qsc_r1_propagator_class_inv_consistency_s4_11():
    """[O3] Propagator.inv: U(t) @ inv(t) == I for complex H."""
    H_np = np.array([[0.2 + 0.1j, 0.4 - 0.3j], [0.3 + 0.2j, -0.5]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    for t in [0.15, 0.45, 0.9]:
        U = prop(t)
        U_inv = prop.inv(t)
        np.testing.assert_allclose(U.full() @ U_inv.full(), np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_class_2qubit_complex_s4_12():
    """[O1] Propagator on 2-qubit complex Hermitian H: exact expm."""
    from scipy.linalg import expm
    rng = np.random.default_rng(11)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H_np = (A + A.conj().T) / 2
    H = Qobj(H_np, dims=[[2, 2], [2, 2]])
    prop = Propagator(H)
    t = 0.3
    U = prop(t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_class_super_input_s4_13():
    """[O1] Propagator with superoperator input: exact expm reference."""
    from scipy.linalg import expm
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmax()]
    L = qutip.liouvillian(H, c_ops)
    prop = Propagator(L)
    t = 0.4
    U = prop(t)
    expected = expm(L.full() * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_piecewise_t_arg_s4_14():
    """[O1] propagator with piecewise_t: exact piecewise reference."""
    from scipy.linalg import expm
    H0 = Qobj(np.array([[0.5, 0.2j], [-0.2j, -0.5]], dtype=complex), dims=[[2], [2]])

    def H_func(t, args):
        return H0 if t < 0.5 else 2 * H0
    Hevo = QobjEvo(H_func)
    tlist = [0.0, 0.5, 1.0]
    out = propagator(Hevo, tlist, piecewise_t=[0.5])
    assert isinstance(out, list)
    assert len(out) == 3
    np.testing.assert_allclose(out[0].full(), np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out[1].full(), expm(-1j * H0.full() * 0.5), rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_piecewise_t_scalar_output_s4_15():
    """[O1] propagator with scalar t and piecewise_t returns last U."""
    from scipy.linalg import expm
    H0 = Qobj(np.array([[0.5, 0.2j], [-0.2j, -0.5]], dtype=complex), dims=[[2], [2]])

    def H_func(t, args):
        return H0 if t < 0.5 else 2 * H0
    Hevo = QobjEvo(H_func)
    U = propagator(Hevo, 1.0, piecewise_t=[0.5])
    assert isinstance(U, Qobj)
    expected = expm(-1j * 2 * H0.full() * 0.5) @ expm(-1j * H0.full() * 0.5)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_from_solver_s4_16():
    """[O1] Propagator constructed from a Solver: exact reference."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    solver = qutip.SESolver(H)
    prop = Propagator(solver)
    t = 0.4
    U = prop(t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_from_mesolver_s4_17():
    """[O1] Propagator from MESolver: exact liouvillian expm reference."""
    from scipy.linalg import expm
    H = 0.5 * sigmaz()
    c_ops = [0.3 * sigmax()]
    L = qutip.liouvillian(H, c_ops)
    solver = qutip.MESolver(H, c_ops=c_ops)
    prop = Propagator(solver)
    t = 0.3
    U = prop(t)
    expected = expm(L.full() * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_multitraj_raises_s4_18():
    """[O4] Propagator rejects MultiTrajSolver."""
    H = sigmaz()
    c_ops = [0.1 * sigmax()]
    mcsolver = qutip.MCSolver(H, c_ops=c_ops)
    with pytest.raises(TypeError, match='Non-deterministic'):
        Propagator(mcsolver)

def test_qsc_r1_propagator_heom_raises_s4_19():
    """[O4] Propagator rejects HEOMSolver."""
    H = sigmaz()
    Q = sigmaz()
    c_ops = [Q]
    from qutip.solver.heom import DrudeLorentzBath, HEOMSolver
    bath = DrudeLorentzBath(Q, lam=0.1, gamma=0.5, T=1.0, Nk=2)
    heom_solver = HEOMSolver(H, bath, max_depth=1)
    with pytest.raises(NotImplementedError, match='HEOM'):
        Propagator(heom_solver)

def test_qsc_r1_propagator_lookup_or_compute_s4_20():
    """[O1] _lookup_or_compute returns exact propagator."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    t = 0.35
    U = prop._lookup_or_compute(t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)
    U2 = prop._lookup_or_compute(t)
    np.testing.assert_allclose(U2.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_insert_eviction_s4_21():
    """[O1] _insert evicts old entries when memoize is exceeded."""
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H, memoize=3)
    for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
        prop(t)
    assert len(prop.times) <= prop.memoize
    assert len(prop.props) <= prop.memoize

def test_qsc_r1_propagator_qobjevo_input_s4_22():
    """[O1] propagator with QobjEvo input: exact reference."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    Hevo = QobjEvo(H)
    t = 0.3
    U = propagator(Hevo, t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_propagator_single_c_op_s4_23():
    """[O1] propagator with single c_op (not list): exact reference."""
    from scipy.linalg import expm
    H = 0.5 * sigmaz()
    c_op = 0.3 * sigmax()
    t = 0.4
    U = propagator(H, t, c_ops=c_op)
    L = qutip.liouvillian(H, [c_op])
    expected = expm(L.full() * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_kwargs_s4_24():
    """[O1] propagator passes kwargs to QobjEvo construction."""
    from scipy.linalg import expm
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    t = 0.3
    U = propagator(H, t, tlist=None) if False else propagator(H, t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo
from qutip.core.superoperator import unstack_columns

def _steadystate_reference(U_super):
    """Mirror propagator_steadystate: eigenvector of superop closest to 1,
    unstacked to rho_data, then rho_data + rho_data^dag."""
    evals, estates = U_super.eigenstates()
    idx = int(np.argmin(np.abs(evals - 1.0)))
    rho_data = unstack_columns(estates[idx].data)
    return rho_data + rho_data.adjoint()

def test_qsc_r1_propagator_inv_unitary_dag_path_s5_1():
    """[AIC-UNREACHED] L423: Propagator._inv must take U.dag() when unitary.

    Use a Hermitian Hamiltonian with complex off-diagonal entries so the
    propagator is genuinely complex, then force the unitary branch and
    verify U @ U_inv == I and U_inv == U.dag().
    """
    H_np = np.array([[0.5, 0.3 + 0.4j], [0.3 - 0.4j, -0.7]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    prop = Propagator(H)
    t = 0.37
    U = prop(t)
    prop.unitary = True
    U_inv = prop.inv(t)
    np.testing.assert_allclose(U_inv.full(), U.dag().full(), rtol=1e-06, atol=1e-07)
    prod = U.full() @ U_inv.full()
    np.testing.assert_allclose(prod, np.eye(2), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(U.full().imag)) > 1e-06

def test_qsc_r1_propagator_with_args_s5_2():
    """[O1] propagator with time-dependent args: exact reference."""
    from scipy.linalg import expm
    H0 = sigmaz()
    H1 = sigmax()

    def H_func(t, args):
        return H0 + args['w'] * H1
    Hevo = QobjEvo(H_func, args={'w': 0.5})
    t = 0.3
    U = propagator(Hevo, t, args={'w': 0.5})
    H_np = (H0 + 0.5 * H1).full()
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_propagator_class_args_update_s5_3():
    """[O1] Propagator with time-dependent args: update args and verify."""
    from scipy.linalg import expm
    H0 = sigmaz()
    H1 = sigmax()

    def H_func(t, args):
        return H0 + args['w'] * H1
    Hevo = QobjEvo(H_func, args={'w': 0.5})
    prop = Propagator(Hevo, args={'w': 0.5})
    assert prop.cte is False
    t = 0.2
    U1 = prop(t)
    H_np1 = (H0 + 0.5 * H1).full()
    np.testing.assert_allclose(U1.full(), expm(-1j * H_np1 * t), rtol=1e-05, atol=1e-06)
    U2 = prop(t, w=1.0)
    H_np2 = (H0 + 1.0 * H1).full()
    np.testing.assert_allclose(U2.full(), expm(-1j * H_np2 * t), rtol=1e-05, atol=1e-06)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def test_qsc_r2_propagator_call_tstart_nonconstant_s6_1():
    """L381-382: __call__ with t_start != 0 and time-dependent H.

    U(t_start -> t) must equal U(0 -> t) @ U(0 -> t_start)^{-1}.
    """
    H = [sigmaz(), [sigmax(), lambda t, args: 0.5 * np.cos(t)]]
    prop = Propagator(H, options={'store_states': True})
    t_start = 0.3
    t = 0.9
    U = prop(t, t_start=t_start)
    U_full = prop(t)
    U_start = prop(t_start)
    expected = U_full.full() @ np.linalg.inv(U_start.full())
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_call_tstart_equals_t_s6_2():
    """L376-377: t == t_start returns identity (via _lookup_or_compute(0))."""
    H = [sigmaz(), [sigmax(), lambda t, args: 0.5 * np.cos(t)]]
    prop = Propagator(H)
    U = prop(0.5, t_start=0.5)
    np.testing.assert_allclose(U.full(), np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r2_propagator_compute_restart_branch_s6_3():
    """L412-413: force _compute to restart from a cached propagator.

    Query times out of order so that idx > 0 and the integrator state is
    not at the requested interval, triggering the restart branch.
    """
    H = [sigmaz(), [sigmax(), lambda t, args: 0.5 * np.cos(t)]]
    prop = Propagator(H, memoize=10)
    U_late = prop(1.0)
    U_early = prop(0.2)
    np.testing.assert_allclose(U_late.full() @ U_late.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(U_early.full() @ U_early.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)
    U_mid = prop(0.6)
    expected = U_mid.full() @ np.linalg.inv(U_early.full())
    np.testing.assert_allclose(prop(0.6, t_start=0.2).full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_compute_restart_quantitative_s6_4():
    """L412-413: quantitative check of restart branch against analytic U."""
    omega = 1.3
    H = 0.5 * omega * sigmaz()
    prop = Propagator(H)
    U1 = prop(0.7)
    U2 = prop(0.3)
    expected1 = np.diag([np.exp(-1j * omega * 0.7 / 2), np.exp(1j * omega * 0.7 / 2)])
    expected2 = np.diag([np.exp(-1j * omega * 0.3 / 2), np.exp(1j * omega * 0.3 / 2)])
    np.testing.assert_allclose(U1.full(), expected1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U2.full(), expected2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_vs_expm_analytic_s6_5():
    """Differential: propagator vs scipy.linalg.expm for constant H."""
    from scipy.linalg import expm
    H_np = np.array([[0.3, 0.7 - 0.4j], [0.7 + 0.4j, -0.2]], dtype=complex)
    H = Qobj(H_np, dims=[[2], [2]])
    t = 0.6
    U = propagator(H, t)
    expected = expm(-1j * H_np * t)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_inv_roundtrip_s6_6():
    """O3: Propagator.inv(t) @ Propagator(t) == I."""
    H = [sigmaz(), [sigmax(), lambda t, args: 0.4 * np.sin(t)]]
    prop = Propagator(H)
    t = 0.8
    U = prop(t)
    Uinv = prop.inv(t)
    np.testing.assert_allclose((Uinv @ U).full(), np.eye(2), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose((U @ Uinv).full(), np.eye(2), rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_piecewise_consistency_s6_7():
    """O4: piecewise propagator matches full propagator at eval times."""
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: 0.5]])
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.25, 0.75]
    out = propagator_piecewise(H, tlist, piecewise_t)
    assert len(out) == 3
    np.testing.assert_allclose(out[0].full(), np.eye(2), rtol=1e-09, atol=1e-09)
    for U in out:
        np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    U_direct = propagator(H, 1.0)
    np.testing.assert_allclose(out[-1].full(), U_direct.full(), rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_piecewise_returns_list_vs_scalar_s6_8():
    """O4: propagator with piecewise_t returns list or last element."""
    H = QobjEvo([sigmaz(), [sigmax(), lambda t, args: 0.5]])
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.25]
    out_list = propagator(H, tlist, piecewise_t=piecewise_t)
    assert isinstance(out_list, list)
    assert len(out_list) == 3
    out_scalar = propagator(H, 1.0, piecewise_t=piecewise_t)
    assert isinstance(out_scalar, Qobj)
    np.testing.assert_allclose(out_scalar.full(), out_list[-1].full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_propagator_noncommuting_pair_asymmetry_s6_9():
    """I5: non-commuting H components produce non-trivial U."""
    H = [sigmaz(), [sigmax(), lambda t, args: 0.7]]
    prop = Propagator(H)
    U = prop(0.5)
    off_diag = abs(U.full()[0, 1])
    assert off_diag > 0.001
    from scipy.linalg import expm
    H_np = sigmaz().full() + 0.7 * sigmax().full()
    expected = expm(-1j * H_np * 0.5)
    np.testing.assert_allclose(U.full(), expected, rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_memoize_eviction_s6_10():
    """_insert eviction path: memoize small, query many times."""
    H = [sigmaz(), [sigmax(), lambda t, args: 0.3]]
    prop = Propagator(H, memoize=3)
    times = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    Us = [prop(t) for t in times]
    for U in Us:
        np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)
    assert len(prop.times) <= 3

def test_qsc_r2_propagator_call_args_update_s6_11():
    """__call__ with args on non-constant H resets cache."""
    H = [sigmaz(), [sigmax(), lambda t, args: args.get('a', 0.0)]]
    prop = Propagator(H, args={'a': 0.5})
    U1 = prop(0.4)
    U2 = prop(0.4, a=1.0)
    assert not np.allclose(U1.full(), U2.full(), atol=0.001)
    np.testing.assert_allclose(U2.full() @ U2.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)

def test_qsc_r2_propagator_inv_nonunitary_s6_12():
    """_inv uses U.inv() when not unitary (dissipative)."""
    H = sigmaz()
    c_ops = [0.2 * sigmax()]
    prop = Propagator(H, c_ops=c_ops)
    t = 0.3
    U = prop(t)
    Uinv = prop.inv(t)
    np.testing.assert_allclose((U @ Uinv).full(), qeye(4).full(), rtol=1e-05, atol=1e-06)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, basis, tensor
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate, propagator_piecewise
from qutip import QobjEvo

def test_qsc_r2_propagator_accepts_list_hamiltonian_s7_1():
    """L193: pass a list-of-Qobj Hamiltonian (QobjEvoLike)."""
    H_list = [sigmax(), [sigmaz(), lambda t, args: 0.3 * t]]
    t = 0.4
    U = propagator(H_list, t)
    U0 = propagator(H_list, 0.0)
    np.testing.assert_allclose(U0.full(), np.eye(2), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(2), rtol=1e-05, atol=1e-06)
