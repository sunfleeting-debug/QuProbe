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
