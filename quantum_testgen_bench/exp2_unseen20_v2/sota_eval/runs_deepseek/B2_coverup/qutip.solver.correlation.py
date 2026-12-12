# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import correlation_2op_2t

def test_correlation_2op_2t_basic_s0_1():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1, 0.2]
    taulist = [0, 0.1, 0.2]
    state0 = qutip.basis(2, 0)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_2op_2t_reverse_s0_2():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1]
    taulist = [0, 0.1]
    state0 = qutip.basis(2, 0)
    forward = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, reverse=False)
    reverse = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    assert forward.shape == reverse.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(forward))
    assert np.all(np.isfinite(reverse))

def test_correlation_2op_2t_tlist_none_s0_3():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    taulist = [0, 0.1, 0.2]
    state0 = qutip.basis(2, 0)
    result = correlation_2op_2t(H, state0, None, taulist, c_ops, a_op, b_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_2op_2t_state0_none_s0_4():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1]
    taulist = [0, 0.1]
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_2op_2t_max_t_plus_tau_s0_5():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1, 0.2]
    taulist = [0, 0.1, 0.2]
    state0 = qutip.basis(2, 0)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=0.15)
    assert result.shape == (len(tlist), len(taulist))
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 0.15:
                assert result[i, j] == 0

def test_correlation_2op_2t_solver_es_s0_6():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1]
    taulist = [0, 0.1]
    state0 = qutip.basis(2, 0)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, solver='es')
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_2op_2t_map_kw_s0_7():
    H = qutip.sigmaz() * 0.5
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmap()
    b_op = qutip.sigmam()
    tlist = [0, 0.1]
    taulist = [0, 0.1]
    state0 = qutip.basis(2, 0)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, map='serial', map_kw={})
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isfinite(result))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, steadystate
from qutip.solver.correlation import correlation_2op_1t

def test_correlation_2op_1t_reverse_and_state0_none_s1_1(monkeypatch):
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    a_op = sigmaz()
    b_op = sigmax()
    taulist = np.linspace(0, 1, 5)
    called = {'n': 0}
    real_ss = steadystate

    def spy_ss(*args, **kwargs):
        called['n'] += 1
        return real_ss(*args, **kwargs)
    monkeypatch.setattr('qutip.solver.correlation.steadystate', spy_ss, raising=False)
    corr_rev = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, reverse=True)
    assert called['n'] == 1
    assert isinstance(corr_rev, np.ndarray)
    assert corr_rev.shape == taulist.shape
    assert np.all(np.isfinite(corr_rev))
    rho0 = steadystate(H, c_ops)
    corr_fwd = correlation_2op_1t(H, rho0, taulist, c_ops, a_op, b_op, reverse=False)
    assert isinstance(corr_fwd, np.ndarray)
    assert corr_fwd.shape == taulist.shape
    assert np.all(np.isfinite(corr_fwd))
    corr_swapped = correlation_2op_1t(H, rho0, taulist, c_ops, b_op, a_op, reverse=False)
    assert np.allclose(corr_rev, corr_swapped, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmaz, sigmax, destroy, basis, steadystate
from qutip.solver.correlation import correlation_3op_2t

def _two_level_system():
    """A simple damped two-level system with a constant Hamiltonian."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    a_op = sigmaz()
    b_op = sigmaz()
    c_op = sigmaz()
    return (H, c_ops, a_op, b_op, c_op)

def test_correlation_3op_2t_tlist_none_s2_1():
    """Cover line 355-356: tlist is None -> tlist = [0]."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    state0 = basis(2, 0)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, state0, None, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_state0_none_s2_2():
    """Cover line 357-358: state0 is None -> use steadystate."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    tlist = [0]
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))
    rho_ss = steadystate(H, c_ops)
    expected = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert np.allclose(result, expected)

def test_correlation_3op_2t_tlist_and_state0_none_s2_3():
    """Cover both branches together: tlist None and state0 None."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    taulist = np.linspace(0, 1, 4)
    result = correlation_3op_2t(H, None, None, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_es_solver_s2_4():
    """Cover the 'es' solver branch in _make_solver (line 353)."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    state0 = basis(2, 0)
    tlist = [0]
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_me_solver_with_options_s2_5():
    """Cover the 'me' solver branch with explicit options (line 353)."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    state0 = basis(2, 0)
    tlist = [0]
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, solver='me', options={'method': 'diag'})
    assert result.shape == (1, len(taulist))
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_max_t_plus_tau_s2_6():
    """Cover the max_t_plus_tau pass-through (line 360)."""
    H, c_ops, a_op, b_op, c_op = _two_level_system()
    state0 = basis(2, 0)
    tlist = [0, 0.5, 1.0]
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, c_op, max_t_plus_tau=1.0)
    assert result.shape == (len(tlist), len(taulist))
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 1.0:
                assert result[i, j] == 0

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import coherence_function_g1

def test_coherence_function_g1_state0_none_s3_1(monkeypatch):
    H = qutip.sigmaz()
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmam()
    called = {}

    def fake_steadystate(H, c_ops):
        called['steadystate'] = True
        return qutip.ket2dm(qutip.basis(2, 0))
    monkeypatch.setattr('qutip.solver.correlation.steadystate', fake_steadystate)
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op, solver='me')
    assert called.get('steadystate', False)
    assert isinstance(g1, np.ndarray)
    assert isinstance(G1, np.ndarray)
    assert g1.shape == taulist.shape
    assert G1.shape == taulist.shape
    assert np.isclose(g1[0], 1.0)

def test_coherence_function_g1_state0_given_s3_2():
    H = qutip.sigmaz()
    c_ops = [np.sqrt(0.1) * qutip.sigmam()]
    a_op = qutip.sigmam()
    state0 = qutip.ket2dm(qutip.basis(2, 0))
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op, solver='me')
    assert isinstance(g1, np.ndarray)
    assert isinstance(G1, np.ndarray)
    assert g1.shape == taulist.shape
    assert G1.shape == taulist.shape
    assert np.isclose(g1[0], 1.0)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import coherence_function_g2

def _cavity_setup():
    N = 4
    a = qutip.destroy(N)
    wc = 1.0
    kappa = 0.1
    nth = 0.5
    H = wc * a.dag() * a
    c_ops = [np.sqrt(kappa * (nth + 1)) * a, np.sqrt(kappa * nth) * a.dag()]
    return (H, c_ops, a)

def test_coherence_function_g2_state0_none_s4_1():
    """Cover the branch where state0 is None (lines 481-483)."""
    H, c_ops, a = _cavity_setup()
    taulist = np.linspace(0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a, solver='me')
    assert isinstance(g2, np.ndarray)
    assert isinstance(G2, np.ndarray)
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))
    assert np.iscomplexobj(g2)
    assert np.iscomplexobj(G2)

def test_coherence_function_g2_state0_provided_s4_2():
    """Cover the else branch where state0 is provided (lines 485-492)."""
    H, c_ops, a = _cavity_setup()
    taulist = np.linspace(0, 1.0, 5)
    state0 = qutip.fock(4, 1)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a, solver='me')
    assert isinstance(g2, np.ndarray)
    assert isinstance(G2, np.ndarray)
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))
    assert np.isclose(g2[0], 0.0, atol=1e-06)

def test_coherence_function_g2_state0_provided_es_solver_s4_3():
    """Cover the else branch with the 'es' solver option."""
    H, c_ops, a = _cavity_setup()
    taulist = np.linspace(0, 1.0, 5)
    state0 = qutip.fock(4, 2)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a, solver='es')
    assert g2.shape == taulist.shape
    assert G2.shape == taulist.shape
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmam, sigmap, sigmax, sigmay, sigmaz, qeye, destroy, steadystate
from qutip.solver.correlation import correlation_3op_1t

def _two_level_system_s5():
    """A simple damped two-level system with a well-defined steady state."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmam()]
    return (H, c_ops)

def test_correlation_3op_1t_with_state0_s5_1():
    """Cover the branch where state0 is provided (line 275, 278)."""
    H, c_ops = _two_level_system_s5()
    state0 = qutip.basis(2, 0).proj()
    taulist = np.linspace(0, 1, 5)
    a_op = sigmap()
    b_op = sigmam()
    c_op = sigmap()
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)
    assert np.isfinite(result).all()
    assert np.isclose(result[0].imag, 0.0, atol=1e-08)

def test_correlation_3op_1t_state0_none_uses_steadystate_s5_2():
    """Cover lines 276-277: state0 is None -> steadystate is used."""
    H, c_ops = _two_level_system_s5()
    taulist = np.linspace(0, 1, 5)
    a_op = sigmap()
    b_op = sigmam()
    c_op = sigmap()
    result = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)
    assert np.isfinite(result).all()
    rho_ss = steadystate(H, c_ops)
    expected = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op, solver='me')
    assert np.allclose(result, expected)

def test_correlation_3op_1t_state0_none_es_solver_s5_3():
    """Cover lines 276-277 with the 'es' solver branch of _make_solver."""
    H, c_ops = _two_level_system_s5()
    taulist = np.linspace(0, 1, 5)
    a_op = sigmap()
    b_op = sigmam()
    c_op = sigmap()
    result = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='es')
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)
    assert np.isfinite(result).all()

def test_correlation_3op_1t_state0_none_with_args_s5_4(monkeypatch):
    """Cover lines 275-278 with args passed through to _make_solver."""
    H, c_ops = _two_level_system_s5()
    taulist = np.linspace(0, 1, 5)
    a_op = sigmap()
    b_op = sigmam()
    c_op = sigmap()
    import qutip.solver.correlation as corr_mod
    called = {'n': 0}
    real_ss = corr_mod.steadystate

    def spy_ss(*args, **kwargs):
        called['n'] += 1
        return real_ss(*args, **kwargs)
    monkeypatch.setattr(corr_mod, 'steadystate', spy_ss)
    result = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op, solver='me', args={}, options=None)
    assert called['n'] == 1
    assert result.shape == (len(taulist),)
    assert np.isfinite(result).all()

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.solver.correlation import _make_solver

def test_make_solver_mc_raises_value_error_s6_1():
    """Lines 503-504: solver == 'mc' must raise ValueError."""
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, args=None, options=None, solver='mc')

def test_make_solver_mc_raises_via_public_api_s6_2():
    """Exercise the 'mc' branch through the public correlation API."""
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    a_op = qutip.sigmam()
    b_op = qutip.sigmam().dag()
    taulist = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        qutip.solver.correlation.correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, solver='mc')

def test_make_solver_me_returns_solver_s6_3():
    """Sanity check: 'me' branch returns a solver instance."""
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='me')
    assert solver is not None

def test_make_solver_es_returns_solver_s6_4():
    """Sanity check: 'es' branch returns a solver instance."""
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    solver = _make_solver(H, c_ops, args=None, options=None, solver='es')
    assert solver is not None

# === Segment 7 ===
import pytest
import qutip
from qutip.solver.correlation import _make_solver

def test_make_solver_unknown_solver_reaches_return_s7_1():
    """Branch 503->505: solver is not 'me', 'es', or 'mc'.

    The elif at line 503 is False, so control falls through to line 505
    (return solver_instance). Since solver_instance was never assigned,
    an UnboundLocalError is raised, proving line 505 executed.
    """
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    with pytest.raises(UnboundLocalError):
        _make_solver(H, c_ops, args={}, options=None, solver='unknown')

def test_make_solver_mc_raises_value_error_s7_2():
    """Sanity check: the 'mc' branch raises ValueError (line 504)."""
    H = qutip.sigmax()
    c_ops = [qutip.sigmam()]
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, args={}, options=None, solver='mc')
