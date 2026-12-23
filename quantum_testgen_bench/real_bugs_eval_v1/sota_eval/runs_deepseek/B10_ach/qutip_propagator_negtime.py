# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, basis, destroy, qeye, sigmax, sigmay, sigmaz, tensor, liouvillian
from qutip.solver.propagator import Propagator, propagator, propagator_steadystate

@pytest.fixture
def sx():
    return sigmax()

@pytest.fixture
def sz():
    return sigmaz()

@pytest.fixture
def two_qubit_ham():
    return tensor(sigmax(), sigmax()) + tensor(sigmaz(), sigmaz())

def test_propagator_scalar_time_returns_qobj_s0_1_s0_1_s0_1_s0_1(sx):
    U = propagator(sx, 1.0)
    assert isinstance(U, Qobj)
    assert U.dims == sx.dims

def test_propagator_list_time_returns_list_s0_2_s0_2_s0_2_s0_2(sx):
    tlist = [0.0, 0.5, 1.0]
    out = propagator(sx, tlist)
    assert isinstance(out, list)
    assert len(out) == len(tlist)
    assert all((isinstance(u, Qobj) for u in out))

def test_propagator_accepts_list_hamiltonian_s0_3_s0_3_s0_3_s0_3(sx, sz):
    H = [sx, sz]
    U = propagator(H, 0.5)
    assert isinstance(U, Qobj)
    assert U.dims == sx.dims

def test_propagator_with_c_ops_returns_superoperator_s0_4_s0_4_s0_4_s0_4(sx):
    c_ops = [destroy(2)]
    U = propagator(sx, 0.5, c_ops=c_ops)
    assert isinstance(U, Qobj)
    assert U.issuper

def test_propagator_with_single_c_op_not_list_s0_5_s0_5_s0_5_s0_5(sx):
    c_op = destroy(2)
    U = propagator(sx, 0.5, c_ops=c_op)
    assert U.issuper

def test_propagator_with_c_ops_list_time_s0_6_s0_6_s0_6_s0_6(sx):
    c_ops = [destroy(2)]
    out = propagator(sx, [0.0, 0.5, 1.0], c_ops=c_ops)
    assert isinstance(out, list)
    assert len(out) == 3
    assert all((u.issuper for u in out))

def test_propagator_superoperator_input_s0_7_s0_7_s0_7_s0_7(sx):
    L = liouvillian(sx, [])
    U = propagator(L, 0.5)
    assert U.issuper

def test_propagator_piecewise_switching_hamiltonian_s0_8_s0_8_s0_8_s0_8(sx, sz):
    H = [[sx, lambda t, args: 1.0 if t < 0.5 else 0.0], [sz, lambda t, args: 0.0 if t < 0.5 else 1.0]]
    U = propagator(H, 1.0, piecewise_t=[0.5])
    assert isinstance(U, Qobj)
    assert U.dims == sx.dims

def test_propagator_steadystate_with_c_ops_s0_9_s0_9_s0_9_s0_9(sx):
    c_ops = [destroy(2)]
    U = propagator(sx, 0.5, c_ops=c_ops)
    rho = propagator_steadystate(U)
    assert rho.tr() == pytest.approx(1.0, abs=1e-06)
    assert rho.isherm

def test_propagator_class_from_qobj_s0_10_s0_10_s0_10_s0_10(sx):
    prop = Propagator(sx)
    assert isinstance(prop, Propagator)

def test_propagator_class_from_qobjevo_s0_11_s0_11_s0_11_s0_11(sx):
    prop = Propagator(QobjEvo(sx))
    assert isinstance(prop, Propagator)

def test_propagator_class_from_solver_s0_12_s0_12_s0_12_s0_12(sx):
    from qutip.solver.sesolve import SESolver
    solver = SESolver(sx)
    prop = Propagator(solver)
    assert isinstance(prop, Propagator)

def test_propagator_class_non_unitary_flag_s0_13_s0_13_s0_13_s0_13(sx):
    c_ops = [destroy(2)]
    prop = Propagator(sx, c_ops=c_ops)
    assert prop.unitary is False

def test_propagator_class_cte_flag_s0_14_s0_14_s0_14_s0_14(sx):
    prop = Propagator(sx)
    assert prop.cte is True

def test_propagator_class_time_dependent_cte_flag_s0_15_s0_15_s0_15_s0_15(sx):
    H = [[sx, lambda t, args: 1.0]]
    prop = Propagator(H)
    assert prop.cte is False

def test_propagator_class_memoize_minimum_s0_16_s0_16_s0_16_s0_16(sx):
    prop = Propagator(sx, memoize=1)
    assert prop.memoize >= 3

def test_propagator_class_tol_stored_s0_17_s0_17_s0_17_s0_17(sx):
    prop = Propagator(sx, tol=1e-10)
    assert prop.tol == 1e-10

def test_propagator_class_rejects_multitraj_solver_s0_18_s0_18_s0_18_s0_18(sx):
    from qutip.solver.multitraj import MultiTrajSolver

    class DummyMultiTraj(MultiTrajSolver):
        pass
    with pytest.raises(TypeError):
        Propagator(DummyMultiTraj.__new__(DummyMultiTraj))

def test_propagator_class_rejects_heom_solver_s0_19_s0_19_s0_19_s0_19(sx):
    from qutip.solver.heom.bofin_solvers import HEOMSolver
    with pytest.raises(NotImplementedError):
        Propagator(HEOMSolver.__new__(HEOMSolver))

def test_propagator_class_call_returns_qobj_s0_20_s0_20_s0_20_s0_20(sx):
    prop = Propagator(sx)
    U = prop(0.5)
    assert isinstance(U, Qobj)

def test_propagator_class_call_with_c_ops_s0_21_s0_21_s0_21_s0_21(sx):
    c_ops = [destroy(2)]
    prop = Propagator(sx, c_ops=c_ops)
    U = prop(0.5)
    assert U.issuper

def test_propagator_class_inv_returns_qobj_s0_22_s0_22_s0_22_s0_22(sx):
    prop = Propagator(sx)
    Uinv = prop.inv(0.5)
    assert isinstance(Uinv, Qobj)

def test_propagator_class_cache_grows_s0_23_s0_23_s0_23_s0_23(sx):
    prop = Propagator(sx, memoize=10)
    prop(0.1)
    prop(0.2)
    prop(0.3)
    assert len(prop.times) >= 4

def test_propagator_class_cache_respects_memoize_limit_s0_24_s0_24_s0_24_s0_24(sx):
    prop = Propagator(sx, memoize=4)
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        prop(t)
    assert len(prop.times) <= prop.memoize

def test_propagator_class_cache_times_sorted_s0_25_s0_25_s0_25_s0_25(sx):
    prop = Propagator(sx, memoize=10)
    for t in [0.5, 0.1, 0.3, 0.2]:
        prop(t)
    assert prop.times == sorted(prop.times)

def test_propagator_class_two_qubit_s0_26_s0_26_s0_26_s0_26(two_qubit_ham):
    prop = Propagator(two_qubit_ham)
    U = prop(0.5)
    assert isinstance(U, Qobj)
    assert U.dims == two_qubit_ham.dims

def test_propagator_class_dissipative_call_t_start_s0_27_s0_27_s0_27_s0_27(sx):
    c_ops = [destroy(2)]
    prop = Propagator(sx, c_ops=c_ops)
    U = prop(1.0, t_start=0.5)
    assert U.issuper
import numpy as np
import pytest
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, liouvillian
from qutip.solver.propagator import propagator_piecewise

def test_propagator_piecewise_noncommuting_order_s1_1_s0_28_s0_28():
    H1 = sigmax()
    H2 = sigmay()

    def H(t, args):
        return H1 if t < 0.5 else H2
    tlist = [0.0, 0.5, 1.0]
    piecewise_t = [0.5]
    props = propagator_piecewise(H, tlist, piecewise_t)
    assert len(props) == 3
    dt = 0.5
    U1 = (-1j * H1 * dt).expm()
    U2 = (-1j * H2 * dt).expm()
    expected_final = U2 @ U1
    diff = (props[-1] - expected_final).norm()
    assert diff < 1e-10, f'Final propagator does not match correct order; diff={diff}'
    wrong_final = U1 @ U2
    diff_wrong = (props[-1] - wrong_final).norm()
    assert diff_wrong > 1e-06, 'Final propagator matches mutated order'
import numpy as np
import pytest
from qutip import Qobj, qeye, sigmax, sigmay, sigmaz, destroy, liouvillian, basis, expect
from qutip.solver.propagator import Propagator

def test_propagator_call_t_start_nonconstant_correct_order_s1_1_s0_29():

    def H(t, args):
        return sigmax() if t < 0.5 else sigmay()
    prop = Propagator(H)
    t_start = 0.3
    t = 0.8
    U = prop(t, t_start=t_start)
    U_t = prop(t)
    U_tstart = prop(t_start)
    expected = U_t @ U_tstart.inv()
    diff = (U - expected).norm()
    assert diff < 1e-10, f'Propagator from t_start to t is incorrect; diff={diff}'
    wrong = U_tstart @ U_t.inv()
    diff_wrong = (U - wrong).norm()
    assert diff_wrong > 1e-06, 'Propagator matches the mutated (inverted) order'

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, destroy, basis, expect
from qutip.solver.propagator import Propagator

def test_propagator_inv_is_actual_inverse_s0_new_s1_1():
    c_ops = [destroy(2)]
    prop = Propagator(sigmax(), c_ops=c_ops)
    t = 0.5
    U = prop(t)
    Uinv = prop.inv(t)
    prod = Uinv @ U
    eye = Qobj(np.eye(prod.shape[0]), dims=prod.dims)
    diff = (prod - eye).norm()
    assert diff < 1e-10, f'inv(t) is not the inverse of U(t); diff={diff}'
    prod2 = U @ Uinv
    diff2 = (prod2 - eye).norm()
    assert diff2 < 1e-10, f'U(t) @ inv(t) is not identity; diff={diff2}'
    wrong = Uinv.dag() @ U
    diff_wrong = (wrong - eye).norm()
    assert diff_wrong > 1e-06, 'Mutated .dag() result unexpectedly matches the inverse'
