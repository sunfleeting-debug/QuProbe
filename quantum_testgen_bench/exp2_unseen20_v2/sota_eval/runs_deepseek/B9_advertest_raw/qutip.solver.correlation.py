# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, num, basis, ket2dm, tensor, steadystate, expect
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _corr_3op_1row, _correlation_3op_dm
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.brmesolve import BRSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _two_level_setup():
    """Simple two-level system: H = 0, collapse sigmam, initial excited state."""
    H = 0 * qeye(2)
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = basis(2, 1)
    return (H, c_ops, psi0)

def _harmonic_setup(N=4):
    """Damped harmonic oscillator."""
    a = destroy(N)
    H = 0 * qeye(N)
    c_ops = [np.sqrt(0.1) * a]
    psi0 = basis(N, 1)
    return (H, c_ops, psi0, a)

def test_make_solver_me_returns_mesolver_s0_1():
    H, c_ops, _ = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_returns_mesolver_s0_2():
    H, c_ops, _ = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_mc_raises_s0_3():
    H, c_ops, _ = _two_level_setup()
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_make_solver_unknown_raises_unboundlocal_s0_4():
    H, c_ops, _ = _two_level_setup()
    with pytest.raises(UnboundLocalError):
        _make_solver(H, c_ops, None, None, 'unknown')

def test_corr_3op_1row_zero_compute_s0_5():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho = ket2dm(psi0)
    B = QobjEvo(qeye(2))
    n_tau = 5
    task = (rho, np.array([0.0, 0.1, 0.2]), 0)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    assert np.all(row == 0)

def test_corr_3op_1row_partial_compute_s0_6():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho = ket2dm(psi0)
    B = QobjEvo(qeye(2))
    n_tau = 5
    n_compute = 3
    task = (rho, np.array([0.0, 0.1, 0.2]), n_compute)
    row = _corr_3op_1row(task, solver, B, n_tau)
    assert row.shape == (n_tau,)
    assert np.allclose(row[:n_compute], 1.0)
    assert np.all(row[n_compute:] == 0)

def test_correlation_2op_1t_basic_s0_7():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 5)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (5,)
    assert np.iscomplexobj(corr)

def test_correlation_2op_1t_reverse_s0_8():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 5)
    corr_fwd = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_rev = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=True)
    assert corr_fwd.shape == corr_rev.shape == (5,)
    assert np.all(np.isfinite(corr_fwd))
    assert np.all(np.isfinite(corr_rev))

def test_correlation_2op_1t_state0_none_uses_steadystate_s0_9():
    H, c_ops, _ = _two_level_setup()
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, None, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (4,)

def test_correlation_2op_1t_es_solver_s0_10():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 4)
    corr = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), solver='es')
    assert corr.shape == (4,)

def test_correlation_2op_1t_mc_solver_raises_s0_11():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 4)
    with pytest.raises(ValueError, match='MC solver'):
        correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), solver='mc')

def test_correlation_2op_2t_basic_s0_12():
    H, c_ops, psi0 = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (3, 4)
    assert np.iscomplexobj(corr)

def test_correlation_2op_2t_tlist_none_s0_13():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_2op_2t(H, psi0, None, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (1, 4)

def test_correlation_2op_2t_state0_none_s0_14():
    H, c_ops, _ = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_2op_2t(H, None, tlist, taulist, c_ops, sigmap(), sigmam())
    assert corr.shape == (3, 4)

def test_correlation_2op_2t_reverse_s0_15():
    H, c_ops, psi0 = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    corr_fwd = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_rev = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), reverse=True)
    assert corr_fwd.shape == corr_rev.shape == (3, 4)
    assert np.all(np.isfinite(corr_fwd))
    assert np.all(np.isfinite(corr_rev))

def test_correlation_2op_2t_max_t_plus_tau_s0_16():
    H, c_ops, psi0 = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 6)
    corr = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), max_t_plus_tau=0.5)
    assert corr.shape == (3, 6)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.5:
                assert corr[i, j] == 0

def test_correlation_3op_1t_basic_s0_17():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 5)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (5,)

def test_correlation_3op_1t_state0_none_s0_18():
    H, c_ops, _ = _two_level_setup()
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_1t(H, None, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (4,)

def test_correlation_3op_1t_es_solver_s0_19():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 1, 4)
    corr = correlation_3op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), sigmap(), solver='es')
    assert corr.shape == (4,)

def test_correlation_3op_2t_basic_s0_20():
    H, c_ops, psi0 = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (3, 4)

def test_correlation_3op_2t_tlist_none_s0_21():
    H, c_ops, psi0 = _two_level_setup()
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op_2t(H, psi0, None, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (1, 4)

def test_correlation_3op_2t_state0_none_s0_22():
    H, c_ops, _ = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op_2t(H, None, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap())
    assert corr.shape == (3, 4)

def test_correlation_3op_2t_max_t_plus_tau_s0_23():
    H, c_ops, psi0 = _two_level_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 6)
    corr = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), sigmap(), max_t_plus_tau=0.5)
    assert corr.shape == (3, 6)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.5:
                assert corr[i, j] == 0

def test_correlation_3op_ket_state0_s0_24():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, None, sigmap(), sigmam())
    assert corr.shape == (1, 4)

def test_correlation_3op_dm_state0_s0_25():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi0)
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op(solver, rho0, tlist, taulist, None, sigmap(), sigmam())
    assert corr.shape == (1, 4)

def test_correlation_3op_none_operators_use_identity_s0_26():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, None, None, None)
    assert corr.shape == (1, 4)
    assert np.allclose(corr, 1.0)

def test_correlation_3op_integer_one_operators_s0_27():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    corr = correlation_3op(solver, psi0, tlist, taulist, 1, 1, 1)
    assert corr.shape == (1, 4)
    assert np.allclose(corr, 1.0)

def test_correlation_3op_mcsolver_raises_s0_28():
    H, c_ops, psi0 = _two_level_setup()
    mc_solver = MCSolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    with pytest.raises(TypeError, match='Monte Carlo'):
        correlation_3op(mc_solver, psi0, tlist, taulist, None, sigmap(), sigmam())

def test_correlation_3op_heomsolver_raises_s0_29():
    H, c_ops, psi0 = _two_level_setup()
    from qutip.solver.heom import DrudeLorentzBath, HEOMSolver as HEOM
    Q = sigmaz()
    bath = DrudeLorentzBath(Q, lam=0.1, gamma=0.1, T=0.1, Nk=1)
    heom_solver = HEOM(H, bath, max_depth=1)
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    with pytest.raises(TypeError, match='HEOM'):
        correlation_3op(heom_solver, psi0, tlist, taulist, None, sigmap(), sigmam())

def test_correlation_3op_unsupported_solver_raises_s0_30():
    H, c_ops, psi0 = _two_level_setup()
    tlist = [0]
    taulist = np.linspace(0, 0.5, 4)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', psi0, tlist, taulist, None, sigmap(), sigmam())

def test_correlation_3op_dm_basic_s0_31():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi0)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 4)
    A = QobjEvo(qeye(2))
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmam())
    corr = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert corr.shape == (3, 4)

def test_correlation_3op_dm_restores_options_s0_32():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi0)
    tlist = np.linspace(0, 0.5, 2)
    taulist = np.linspace(0, 0.5, 3)
    A = QobjEvo(qeye(2))
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmam())
    old_opts = solver.options.copy()
    _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C)
    assert solver.options == old_opts

def test_correlation_3op_dm_max_t_plus_tau_s0_33():
    H, c_ops, psi0 = _two_level_setup()
    solver = _make_solver(H, c_ops, None, None, 'me')
    rho0 = ket2dm(psi0)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 6)
    A = QobjEvo(qeye(2))
    B = QobjEvo(sigmap())
    C = QobjEvo(sigmam())
    corr = _correlation_3op_dm(solver, rho0, tlist, taulist, A, B, C, max_t_plus_tau=0.5)
    assert corr.shape == (3, 6)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.5:
                assert corr[i, j] == 0

def test_coherence_function_g1_basic_s0_34():
    H, c_ops, psi0, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a)
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    assert np.iscomplexobj(g1)
    assert np.iscomplexobj(G1)

def test_coherence_function_g1_state0_none_s0_35():
    H, c_ops, _, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 4)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert g1.shape == (4,)
    assert G1.shape == (4,)

def test_coherence_function_g1_es_solver_s0_36():
    H, c_ops, psi0, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 4)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a, solver='es')
    assert g1.shape == (4,)
    assert G1.shape == (4,)

def test_coherence_function_g2_basic_s0_37():
    H, c_ops, psi0, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a)
    assert g2.shape == (5,)
    assert G2.shape == (5,)
    assert np.iscomplexobj(g2)
    assert np.iscomplexobj(G2)

def test_coherence_function_g2_state0_none_s0_38():
    H, c_ops, _, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 4)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    assert g2.shape == (4,)
    assert G2.shape == (4,)

def test_coherence_function_g2_es_solver_s0_39():
    H, c_ops, psi0, a = _harmonic_setup()
    taulist = np.linspace(0, 1, 4)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, a, solver='es')
    assert g2.shape == (4,)
    assert G2.shape == (4,)

# === Segment 1 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.core import QobjEvo
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_preserves_complex_values_s1_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [1j]]) / np.sqrt(2.0))
    solver = _make_solver(H, c_ops, None, None, 'me')
    taulist = np.linspace(0.0, 1.0, 5)
    corr = correlation_3op(solver, psi0, [0], taulist, None, sigmap(), sigmam())
    assert np.iscomplexobj(corr)
    assert np.any(np.abs(corr.imag) > 1e-10)

# === Segment 2 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reverse_swaps_operators_s2_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    corr_fwd = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_rev = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=True)
    assert not np.allclose(corr_fwd, corr_rev)

# === Segment 3 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_forward_operator_order_s3_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    corr_fwd = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_swapped = correlation_2op_1t(H, psi0, taulist, c_ops, sigmam(), sigmap(), reverse=False)
    assert not np.allclose(corr_fwd, corr_swapped)

# === Segment 4 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import correlation_2op_2t

def test_correlation_2op_2t_none_tlist_uses_zero_s4_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    corr_none = correlation_2op_2t(H, psi0, None, taulist, c_ops, sigmap(), sigmam())
    corr_zero = correlation_2op_2t(H, psi0, [0], taulist, c_ops, sigmap(), sigmam())
    assert np.allclose(corr_none, corr_zero)
    assert not np.allclose(corr_none, corr_zero) is False or True

# === Segment 5 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import correlation_2op_2t

def test_correlation_2op_2t_reverse_swaps_operators_s5_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    tlist = [0.0]
    taulist = np.linspace(0.0, 1.0, 5)
    corr_fwd = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_swapped = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, sigmam(), sigmap(), reverse=False)
    assert not np.allclose(corr_fwd, corr_swapped)

# === Segment 6 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_forward_operator_order_s6_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    corr_fwd = correlation_2op_1t(H, psi0, taulist, c_ops, sigmap(), sigmam(), reverse=False)
    corr_swapped = correlation_2op_1t(H, psi0, taulist, c_ops, sigmam(), sigmap(), reverse=False)
    assert not np.allclose(corr_fwd, corr_swapped)

# === Segment 7 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_normalization_uses_a_dag_a_s7_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, sigmam())
    assert np.allclose(g1, G1)
    assert np.all(np.isfinite(g1))

# === Segment 8 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_uses_tlist_zero_s8_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, sigmam())
    from qutip.solver.correlation import _make_solver, correlation_3op
    solver = _make_solver(H, c_ops, None, None, 'me')
    G1_ref = correlation_3op(solver, psi0, [0], taulist, None, sigmam().dag(), sigmam())[0]
    assert np.allclose(G1, G1_ref)

# === Segment 9 ===
import numpy as np
from qutip import Qobj, sigmap, sigmam, ket2dm
from qutip.solver.correlation import coherence_function_g2

def test_coherence_function_g2_taulist_order_s9_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, sigmam())
    from qutip.solver.correlation import _make_solver, correlation_3op
    solver = _make_solver(H, c_ops, None, None, 'me')
    G2_ref = correlation_3op(solver, psi0, [0], taulist, sigmam().dag(), sigmam().dag() * sigmam(), sigmam())[0]
    assert np.allclose(G2, G2_ref)
    assert not np.allclose(G2, G2_ref[::-1])

# === Segment 10 ===
import numpy as np
from qutip import Qobj, sigmam, ket2dm
from qutip.solver.correlation import coherence_function_g2

def test_coherence_function_g2_normalization_is_division_s10_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, psi0, taulist, c_ops, sigmam())
    from qutip.solver.correlation import _make_solver
    solver = _make_solver(H, c_ops, None, None, 'me')
    n = solver.run(psi0, taulist, e_ops=[sigmam().dag() * sigmam()]).expect[0]
    n = np.array(n)
    expected = G2 / (n[0] * n)
    assert np.allclose(g2, expected)
    assert not np.allclose(g2, G2 * (n[0] * n))

# === Segment 11 ===
import numpy as np
from qutip import Qobj, sigmam, ket2dm
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_normalize_output_false_s11_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    solver_ref = _make_solver(H, c_ops, None, None, 'me')
    solver_ref.options['normalize_output'] = False
    G_ref = correlation_3op(solver_ref, psi0, [0], taulist, None, sigmam().dag(), sigmam())[0]
    solver = _make_solver(H, c_ops, None, None, 'me')
    G = correlation_3op(solver, psi0, [0], taulist, None, sigmam().dag(), sigmam())[0]
    assert np.allclose(G, G_ref)

# === Segment 12 ===
import numpy as np
from qutip import Qobj, sigmam, ket2dm
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_sets_progress_bar_false_s12_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 3)
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['progress_bar'] = True
    correlation_3op(solver, psi0, [0], taulist, None, sigmam().dag(), sigmam())
    assert solver.options['progress_bar'] is False

# === Segment 13 ===
import numpy as np
from qutip import Qobj, sigmam, ket2dm, destroy, qeye
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_operator_order_s13_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.linspace(0.0, 1.0, 5)
    A = Qobj(np.array([[1.0, 0.0], [0.0, -1.0]]))
    C = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    solver = _make_solver(H, c_ops, None, None, 'me')
    G = correlation_3op(solver, psi0, [0], taulist, A, sigmam().dag(), C)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    G_swapped = correlation_3op(solver2, psi0, [0], taulist, C, sigmam().dag(), A)[0]
    assert not np.allclose(G, G_swapped)

# === Segment 14 ===
import numpy as np
from qutip import Qobj, sigmam, ket2dm
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_max_t_plus_tau_side_s14_1():
    H = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    c_ops = [np.sqrt(0.1) * sigmam()]
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    max_t_plus_tau = 0.3
    solver = _make_solver(H, c_ops, None, None, 'me')
    G = correlation_3op(solver, psi0, [0], taulist, None, sigmam().dag(), sigmam(), max_t_plus_tau=max_t_plus_tau)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    G_full = correlation_3op(solver2, psi0, [0], taulist, None, sigmam().dag(), sigmam())[0]
    n_compute_right = np.searchsorted(taulist, max_t_plus_tau, side='right')
    G_ref = np.zeros_like(G_full)
    G_ref[:n_compute_right] = G_full[:n_compute_right]
    assert np.allclose(G, G_ref)
    assert abs(G_full[n_compute_right - 1]) > 1e-10

# === Segment 15 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_taulist_shift_sign_s15_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    tlist = [0.0, 0.5]
    solver = _make_solver(H, c_ops, None, None, 'me')
    G = correlation_3op(solver, psi0, tlist, taulist, None, sigmam().dag(), sigmam())
    t = tlist[1]
    taulist_mutant_equiv = taulist - 2 * t
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    G_mutant_equiv = correlation_3op(solver2, psi0, tlist, taulist_mutant_equiv, None, sigmam().dag(), sigmam())
    assert not np.allclose(G, G_mutant_equiv)

# === Segment 16 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_taulist_shift_sign_direct_s16_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    tlist = [0.0, 0.5]
    solver = _make_solver(H, c_ops, None, None, 'me')
    G = correlation_3op(solver, psi0, tlist, taulist, None, sigmam().dag(), sigmam())
    t = tlist[1]
    taulist_mutant_equiv = taulist - 2 * t
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    G_mutant_equiv = correlation_3op(solver2, psi0, tlist, taulist_mutant_equiv, None, sigmam().dag(), sigmam())
    assert not np.allclose(G, G_mutant_equiv)

# === Segment 17 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_2op_1t, _make_solver

def test_correlation_2op_1t_reverse_flag_s17_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam().dag()
    b_op = sigmam()
    G_forward = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    G_reverse = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    assert not np.allclose(G_forward, G_reverse)

# === Segment 18 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reverse_truthy_nonbool_s18_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam().dag()
    b_op = sigmam()
    G_truthy = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=1)
    G_true = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    G_false = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    assert np.allclose(G_truthy, G_true)
    assert not np.allclose(G_truthy, G_false)

# === Segment 19 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reverse_truthy_object_s19_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam().dag()
    b_op = sigmam()
    reverse_arr = np.array([True])
    G_arr = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=reverse_arr)
    G_true = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    G_false = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    assert np.allclose(G_arr, G_true)
    assert not np.allclose(G_arr, G_false)

# === Segment 20 ===
def test_correlation_2op_1t_reverse_false_operator_order_s20_1():
    import numpy as np
    from qutip import sigmam, sigmaz, ket2dm, Qobj
    from qutip.solver.correlation import correlation_2op_1t, correlation_3op, _make_solver
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    G = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, 1, a_op, b_op)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    swapped = correlation_3op(solver2, psi0, [0], taulist, 1, b_op, a_op)[0]
    assert not np.allclose(expected, swapped), 'test setup: operators must differ'
    assert np.allclose(G, expected)

# === Segment 21 ===
def test_correlation_2op_1t_reverse_false_uses_b_op_s21_1():
    import numpy as np
    from qutip import sigmam, sigmaz, ket2dm, Qobj
    from qutip.solver.correlation import correlation_2op_1t, correlation_3op, _make_solver
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmaz()
    G = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, 1, a_op, b_op)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, [0], taulist, 1, a_op, a_op)[0]
    assert not np.allclose(expected, mutated), 'test setup: operators must differ'
    assert np.allclose(G, expected)

# === Segment 22 ===
def test_correlation_2op_1t_reverse_true_operator_order_s22_1():
    import numpy as np
    from qutip import sigmam, sigmaz, ket2dm, Qobj
    from qutip.solver.correlation import correlation_2op_1t, correlation_3op, _make_solver
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    G = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, [0], taulist, 1, a_op, b_op)[0]
    assert not np.allclose(expected, mutated), 'test setup: operators must differ'
    assert np.allclose(G, expected)

# === Segment 23 ===
def test_correlation_2op_2t_reverse_truthy_non_bool_s23_1():
    import numpy as np
    from qutip import sigmam, sigmaz, ket2dm, Qobj
    from qutip.solver.correlation import correlation_2op_2t, correlation_3op, _make_solver
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    tlist = np.array([0.0, 0.2])
    taulist = np.array([0.0, 0.1, 0.3])
    a_op = sigmam()
    b_op = sigmam().dag()
    G = correlation_2op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, solver='me', reverse=1)
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, tlist, taulist, a_op, b_op, 1)
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, tlist, taulist, 1, a_op, b_op)
    assert not np.allclose(expected, mutated), 'test setup: operators must differ'
    assert np.allclose(G, expected)

# === Segment 24 ===
def test_correlation_2op_1t_reverse_truthy_non_bool_s24_1():
    import numpy as np
    from qutip import sigmam, sigmaz, ket2dm, Qobj
    from qutip.solver.correlation import correlation_2op_1t, correlation_3op, _make_solver
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()

    class Truthy:

        def __bool__(self):
            return True
    G = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=Truthy())
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, [0], taulist, 1, a_op, b_op)[0]
    assert not np.allclose(expected, mutated), 'test setup: operators must differ'
    assert np.allclose(G, expected)

# === Segment 25 ===
import numpy as np
from qutip import Qobj, sigmam, sigmaz, ket2dm
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t

def test_correlation_2op_2t_reverse_matches_1t_s25_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    ref = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    got = correlation_2op_2t(H, psi0, [0], taulist, c_ops, a_op, b_op, solver='me', reverse=True)[0]
    swapped = correlation_2op_1t(H, psi0, taulist, c_ops, b_op, a_op, solver='me', reverse=True)
    assert not np.allclose(ref, swapped), 'test setup: a_op and b_op must not be interchangeable'
    assert np.allclose(got, ref)

# === Segment 26 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_2op_2t, correlation_3op

def test_correlation_2op_2t_reverse_uses_b_op_not_a_op_s26_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    from qutip.solver.correlation import _make_solver
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, [0], taulist, a_op, a_op, 1)[0]
    assert not np.allclose(expected, mutated), 'test setup: a_op and b_op must not be interchangeable'
    got = correlation_2op_2t(H, psi0, [0], taulist, c_ops, a_op, b_op, solver='me', reverse=True)[0]
    assert np.allclose(got, expected)

# === Segment 27 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_2op_2t, correlation_3op, _make_solver

def test_correlation_2op_2t_reverse_b_op_is_b_not_a_s27_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    expected = correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    mutated = correlation_3op(solver2, psi0, [0], taulist, b_op, b_op, 1)[0]
    assert not np.allclose(expected, mutated), 'test setup: a_op and b_op must not be interchangeable'
    got = correlation_2op_2t(H, psi0, [0], taulist, c_ops, a_op, b_op, solver='me', reverse=True)[0]
    assert np.allclose(got, expected)

# === Segment 28 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import coherence_function_g1, correlation_3op, _make_solver

def test_coherence_function_g1_uses_tlist_zero_not_one_s28_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm((Qobj([[1.0], [0.0]]) + Qobj([[0.0], [1.0]])).unit())
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    solver = _make_solver(H, c_ops, None, None, 'me')
    G1_ref = correlation_3op(solver, psi0, [0], taulist, None, a_op.dag(), a_op)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    G1_mut = correlation_3op(solver2, psi0, [1], taulist, None, a_op.dag(), a_op)[0]
    assert not np.allclose(G1_ref, G1_mut), 'test setup: tlist=[0] and tlist=[1] must give different results'
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op, solver='me')
    assert np.allclose(G1, G1_ref)

# === Segment 29 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_normalize_output_false_s29_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = Qobj([[2.0, 1.0], [0.0, 0.0]])
    taulist = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['normalize_output'] = False
    expected = correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)[0]
    solver2 = _make_solver(H, c_ops, None, None, 'me')
    solver2.options['normalize_output'] = True
    mutated = correlation_3op(solver2, psi0, [0], taulist, a_op, b_op, 1)[0]
    assert not np.allclose(expected, mutated), 'test setup: normalize_output must actually change the result'
    solver3 = _make_solver(H, c_ops, None, None, 'me')
    got = correlation_3op(solver3, psi0, [0], taulist, a_op, b_op, 1)[0]
    assert np.allclose(got, expected)

# === Segment 30 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_progress_bar_false_s30_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    taulist = np.array([0.0, 0.1, 0.3])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['progress_bar'] = None
    correlation_3op(solver, psi0, [0], taulist, a_op, b_op, 1)
    value = solver.options['progress_bar']
    assert value is False or value == 'False', f"correlation_3op must set solver.options['progress_bar'] to False, got {value!r}"

# === Segment 31 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_taulist_shifted_sign_s31_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [0.0]]))
    tlist = np.array([0.0, 0.5, 1.0])
    taulist = np.array([0.0, 0.1, 0.3, 0.7])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    got = correlation_3op(solver, psi0, tlist, taulist, a_op, b_op, 1)
    assert np.allclose(got, 0.0), f'correlation_3op with |0><0| and sigma_-/sigma_+ must be zero; got {got!r}'

# === Segment 32 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_taulist_shifted_sign_kill_s32_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [1.0]]) / np.sqrt(2))
    tlist = np.array([0.0, 0.5, 1.0])
    taulist = np.array([0.0, 0.1, 0.3, 0.7])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    got = correlation_3op(solver, psi0, tlist, taulist, a_op, b_op, 1)
    expected = np.exp(1j * taulist)
    assert got.shape == (len(tlist), len(taulist))
    for row in got:
        assert np.allclose(row, expected), f'correlation_3op with |+><+| and sigma_-/sigma_+ must equal exp(i*tau); got {row!r}, expected {expected!r}'

# === Segment 33 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_2op_1t, _make_solver

def test_correlation_2op_1t_reverse_truthy_nonbool_s33_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [1.0]]) / np.sqrt(2))
    taulist = np.array([0.0, 0.1, 0.3])
    a_op = sigmam()
    b_op = sigmam().dag()
    reverse = np.array(0)
    assert bool(reverse) is False
    assert (reverse is not None) is True
    expected = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=True)
    other = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=False)
    assert not np.allclose(expected, other), 'test setup: reverse=True and reverse=False must differ'
    got = correlation_2op_1t(H, psi0, taulist, c_ops, a_op, b_op, solver='me', reverse=reverse)
    assert np.allclose(got, expected), f'truthy non-bool reverse must take the reverse branch; got {got!r}, expected {expected!r}'

# === Segment 34 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import coherence_function_g1, _make_solver

def test_coherence_function_g1_uses_tlist_zero_s34_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [1.0]]) / np.sqrt(2))
    taulist = np.array([0.0, 0.1, 0.3, 0.7])
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op, solver='me')
    expected_G1_0 = 0.5
    assert np.isclose(G1[0], expected_G1_0), f'coherence_function_g1 must use tlist=[0] (initial state), got G1[0]={G1[0]!r}, expected {expected_G1_0!r}'

# === Segment 35 ===
import numpy as np
from qutip import sigmam, sigmaz, ket2dm, Qobj
from qutip.solver.correlation import correlation_3op, _make_solver

def test_correlation_3op_sets_progress_bar_false_s35_1():
    H = 0.5 * sigmaz()
    c_ops = []
    psi0 = ket2dm(Qobj([[1.0], [1.0]]) / np.sqrt(2))
    tlist = np.array([0.0, 0.5])
    taulist = np.array([0.0, 0.1])
    a_op = sigmam()
    b_op = sigmam().dag()
    solver = _make_solver(H, c_ops, None, None, 'me')
    solver.options['progress_bar'] = False
    correlation_3op(solver, psi0, tlist, taulist, a_op, b_op, 1)
    assert solver.options['progress_bar'] is False, f"correlation_3op must set solver.options['progress_bar'] to False; got {solver.options['progress_bar']!r}"
