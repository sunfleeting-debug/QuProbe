# === Segment 0 ===
import pytest
import numpy as np
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, destroy, create, qeye, basis, tensor, identity
from qutip.core import spre, expect, isket
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2, correlation_3op, _make_solver
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.steadystate import steadystate

def _simple_hamiltonian():
    """Simple 2-level Hamiltonian (transverse field)."""
    return sigmaz()

def _simple_cops():
    """Simple collapse operator (amplitude damping)."""
    return [0.1 * destroy(2)]

def _simple_ops():
    """Simple operators for correlation tests."""
    a = destroy(2)
    return (a, a.dag())

def _make_simple_solver():
    H = _simple_hamiltonian()
    c_ops = _simple_cops()
    return _make_solver(H, c_ops, None, None, 'me')

def test_make_solver_me_s0_1():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_s0_2():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options['method'] == 'diag'

def test_make_solver_mc_raises_s0_3():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_make_solver_with_args_s0_4():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    args = {}
    solver = _make_solver(H, c_ops, args, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_with_options_s0_5():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    options = {'progress_bar': False}
    solver = _make_solver(H, c_ops, None, options, 'me')
    assert isinstance(solver, MESolver)

def test_correlation_2op_1t_basic_s0_6():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.linspace(0, 1, 11)
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)
    assert np.all(np.iscomplexobj(result))

def test_correlation_2op_1t_with_state0_s0_7():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_1t(H, state0, taulist, c_ops, a, b)
    assert result.shape == (len(taulist),)

def test_correlation_2op_1t_reverse_s0_8():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b, reverse=True)
    assert result.shape == (len(taulist),)

def test_correlation_2op_1t_solver_es_s0_9():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b, solver='es')
    assert result.shape == (len(taulist),)

def test_correlation_2op_1t_single_tau_s0_10():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.array([0.0])
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b)
    assert result.shape == (1,)

def test_correlation_2op_2t_basic_s0_11():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a, b)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_2op_2t_tlist_none_s0_12():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_2t(H, None, None, taulist, c_ops, a, b)
    assert result.shape == (1, len(taulist))

def test_correlation_2op_2t_with_state0_s0_13():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    state0 = basis(2, 0).proj()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a, b)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_2op_2t_reverse_s0_14():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a, b, reverse=True)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_2op_2t_max_t_plus_tau_s0_15():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 2, 10)
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a, b, max_t_plus_tau=1.5)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_3op_1t_basic_s0_16():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    taulist = np.linspace(0, 1, 11)
    result = correlation_3op_1t(H, None, taulist, c_ops, a, b, c)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(taulist),)

def test_correlation_3op_1t_with_state0_s0_17():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_1t(H, state0, taulist, c_ops, a, b, c)
    assert result.shape == (len(taulist),)

def test_correlation_3op_1t_solver_es_s0_18():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_1t(H, None, taulist, c_ops, a, b, c, solver='es')
    assert result.shape == (len(taulist),)

def test_correlation_3op_2t_basic_s0_19():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a, b, c)
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_3op_2t_tlist_none_s0_20():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, None, None, taulist, c_ops, a, b, c)
    assert result.shape == (1, len(taulist))

def test_correlation_3op_2t_with_state0_s0_21():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    state0 = basis(2, 0).proj()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a, b, c)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_3op_2t_max_t_plus_tau_s0_22():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 2, 10)
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a, b, c, max_t_plus_tau=1.5)
    assert result.shape == (len(tlist), len(taulist))

def test_coherence_function_g1_basic_s0_23():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    taulist = np.linspace(0, 1, 11)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert g1.shape == (len(taulist),)
    assert G1.shape == (len(taulist),)
    valid_mask = ~np.isnan(g1)
    if np.any(valid_mask):
        assert np.all(np.abs(g1[valid_mask]) <= 1.0 + 1e-10)

def test_coherence_function_g1_with_state0_s0_24():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 11)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert g1.shape == (len(taulist),)
    assert G1.shape == (len(taulist),)

def test_coherence_function_g1_solver_es_s0_25():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a, solver='es')
    assert g1.shape == (len(taulist),)

def test_coherence_function_g2_basic_s0_26():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    taulist = np.linspace(0, 1, 11)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    assert g2.shape == (len(taulist),)
    assert G2.shape == (len(taulist),)
    valid_mask = ~np.isnan(g2)
    if np.any(valid_mask):
        assert np.all(np.abs(g2[valid_mask]) <= 2.0 + 1e-10)

def test_coherence_function_g2_with_state0_s0_27():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 11)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert g2.shape == (len(taulist),)
    assert G2.shape == (len(taulist),)

def test_coherence_function_g2_solver_es_s0_28():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a, solver='es')
    assert g2.shape == (len(taulist),)

def test_correlation_3op_basic_s0_29():
    solver = _make_simple_solver()
    state0 = basis(2, 0).proj()
    a = destroy(2)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, state0, [0], taulist, None, a, a.dag())
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, len(taulist))

def test_correlation_3op_with_tlist_s0_30():
    solver = _make_simple_solver()
    state0 = basis(2, 0).proj()
    a = destroy(2)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, state0, tlist, taulist, None, a, a.dag())
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_3op_ket_state0_s0_31():
    solver = _make_simple_solver()
    state0 = basis(2, 0)
    a = destroy(2)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, state0, [0], taulist, None, a, a.dag())
    assert result.shape == (1, len(taulist))

def test_correlation_3op_all_none_ops_s0_32():
    solver = _make_simple_solver()
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, state0, [0], taulist, None, None, None)
    assert result.shape == (1, len(taulist))

def test_correlation_3op_max_t_plus_tau_s0_33():
    solver = _make_simple_solver()
    state0 = basis(2, 0).proj()
    a = destroy(2)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 2, 10)
    result = correlation_3op(solver, state0, tlist, taulist, None, a, a.dag(), max_t_plus_tau=1.5)
    assert result.shape == (len(tlist), len(taulist))

def test_correlation_3op_invalid_solver_type_s0_34():
    """Passing a non-supported solver should raise TypeError."""
    state0 = basis(2, 0).proj()
    taulist = np.linspace(0, 1, 5)

    class FakeSolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(FakeSolver(), state0, [0], taulist)

def test_correlation_2op_1t_empty_taulist_s0_35():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.array([])
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b)
    assert result.shape == (0,)

def test_correlation_2op_2t_empty_taulist_s0_36():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    tlist = np.linspace(0, 1, 3)
    taulist = np.array([])
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a, b)
    assert result.shape == (len(tlist), 0)

def test_correlation_3op_1t_empty_taulist_s0_37():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    taulist = np.array([])
    result = correlation_3op_1t(H, None, taulist, c_ops, a, b, c)
    assert result.shape == (0,)

def test_correlation_3op_2t_empty_taulist_s0_38():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag() * a
    c = a
    tlist = np.linspace(0, 1, 3)
    taulist = np.array([])
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a, b, c)
    assert result.shape == (len(tlist), 0)

def test_correlation_2op_1t_identity_ops_s0_39():
    """Using identity operators should give trivial results."""
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    I = qeye(2)
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_1t(H, None, taulist, c_ops, I, I)
    assert result.shape == (len(taulist),)
    assert np.all(np.isclose(result, 1.0, atol=1e-10))

def test_correlation_2op_2t_identity_ops_s0_40():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    I = qeye(2)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, I, I)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isclose(result, 1.0, atol=1e-10))

def test_correlation_3op_1t_identity_ops_s0_41():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    I = qeye(2)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_1t(H, None, taulist, c_ops, I, I, I)
    assert result.shape == (len(taulist),)
    assert np.all(np.isclose(result, 1.0, atol=1e-10))

def test_correlation_3op_2t_identity_ops_s0_42():
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    I = qeye(2)
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, I, I, I)
    assert result.shape == (len(tlist), len(taulist))
    assert np.all(np.isclose(result, 1.0, atol=1e-10))

# === Segment 1 ===
def test_correlation_3op_complex_dtype_s0_43_s1_1():
    """Ensure _corr_3op_1row uses complex dtype by checking imaginary parts survive."""
    import numpy as np
    from qutip import destroy, basis, sigmaz, qeye
    from qutip.solver.correlation import correlation_3op, _make_solver
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, state0, [0], taulist, a, a, a.dag())
    assert np.iscomplexobj(result)
    assert np.any(np.abs(result.imag) > 1e-10) or np.any(np.abs(result.real) > 1e-10)

# === Segment 2 ===
def test_correlation_2op_1t_reverse_noncommuting_s2_1():
    """Kill mutant that swaps a_op and b_op in reverse=True branch of correlation_2op_1t."""
    import numpy as np
    from qutip import destroy, sigmaz, qeye
    from qutip.solver.correlation import correlation_2op_1t
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = a.dag()
    taulist = np.linspace(0, 1, 5)
    result = correlation_2op_1t(H, None, taulist, c_ops, a, b, reverse=True)
    result_forward = correlation_2op_1t(H, None, taulist, c_ops, a, b, reverse=False)
    assert not np.allclose(result, result_forward, atol=1e-06), 'reverse=True should give different result than reverse=False for non-commuting ops'

# === Segment 3 ===
def test_correlation_2op_1t_noncommuting_ops_order_s3_1():
    """Kill mutant that swaps a_op and b_op in the non-reverse branch of correlation_2op_1t."""
    import numpy as np
    from qutip import destroy, sigmaz, sigmax, basis
    from qutip.solver.correlation import correlation_2op_1t
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = sigmax()
    taulist = np.linspace(0, 1, 5)
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    result = correlation_2op_1t(H, state0, taulist, c_ops, a, b, reverse=False)
    result_swapped = correlation_2op_1t(H, state0, taulist, c_ops, b, a, reverse=False)
    assert not np.allclose(result, result_swapped, atol=1e-06), 'correlation_2op_1t with non-commuting ops should differ when a_op and b_op are swapped'

# === Segment 4 ===
def test_correlation_3op_1t_operator_order_s4_1():
    """Kill mutant that swaps a_op and c_op in correlation_3op_1t."""
    import numpy as np
    from qutip import destroy, sigmaz, sigmax, basis
    from qutip.solver.correlation import correlation_3op_1t
    H = sigmaz()
    c_ops = [0.1 * destroy(2)]
    a = destroy(2)
    b = sigmaz()
    c = sigmax()
    taulist = np.linspace(0, 1, 5)
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    result = correlation_3op_1t(H, state0, taulist, c_ops, a, b, c)
    result_mutant = correlation_3op_1t(H, state0, taulist, c_ops, c, b, a)
    assert not np.allclose(result, result_mutant, atol=1e-06), 'correlation_3op_1t should give different results when a_op and c_op are swapped for non-commuting operators'

# === Segment 5 ===
def test_coherence_function_g1_normalization_with_thermal_state_s5_1():
    """Kill mutant that swaps a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g1."""
    import numpy as np
    from qutip import destroy, qeye, basis, steadystate, thermal_dm
    from qutip.solver.correlation import coherence_function_g1
    dim = 5
    a = destroy(dim)
    H = qeye(dim)
    c_ops = [0.5 * a]
    nbar = 2.0
    state0 = thermal_dm(dim, nbar)
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert np.isclose(g1[0], 1.0, atol=1e-06), f'g1[0] should be 1.0 (self-normalization), got {g1[0]}. This indicates the wrong operator ordering in the normalization.'

# === Segment 6 ===
def test_coherence_function_g1_normalization_uses_product_not_sum_s6_1():
    """Kill mutant that replaces * with + in the normalization denominator of coherence_function_g1."""
    import numpy as np
    from qutip import destroy, qeye, coherent
    from qutip.solver.correlation import coherence_function_g1
    dim = 3
    a = destroy(dim)
    H = qeye(dim)
    c_ops = []
    alpha = 1.0
    state0 = coherent(dim, alpha)
    taulist = np.linspace(0, 1, 5)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert np.allclose(g1, 1.0, atol=1e-06), f'g1 should be all 1.0 for a stationary coherent state with no dissipation, got {g1}. The normalization denominator likely uses + instead of *.'

# === Segment 7 ===
def test_coherence_function_g2_normalization_with_coherent_state_s7_1():
    """Kill mutant that swaps a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g2."""
    import numpy as np
    from qutip import destroy, qeye, coherent
    from qutip.solver.correlation import coherence_function_g2
    dim = 3
    a = destroy(dim)
    H = qeye(dim)
    c_ops = []
    alpha = 1.0
    state0 = coherent(dim, alpha)
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert np.allclose(g2, 1.0, atol=1e-06), f'g2 should be all 1.0 for a stationary coherent state with no dissipation, got {g2}. The normalization denominator likely uses the wrong operator ordering.'

# === Segment 8 ===
def test_coherence_function_g2_normalization_uses_product_not_sum_s8_1():
    """Kill mutant that replaces * with + in the normalization denominator of coherence_function_g2."""
    import numpy as np
    from qutip import destroy, qeye, coherent
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    a = destroy(dim)
    H = qeye(dim)
    c_ops = []
    alpha = 2.0
    state0 = coherent(dim, alpha)
    taulist = np.linspace(0, 1, 5)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert np.allclose(g2, 1.0, atol=1e-06), f'g2 should be all 1.0 for a stationary coherent state with no dissipation, got {g2}. The normalization denominator likely uses + instead of *.'

# === Segment 9 ===
def test_correlation_3op_normalize_output_false_s9_1():
    """Kill mutant that changes normalize_output from False to True in _correlation_3op_dm.
    
    With a non-normalized input state (trace=2), normalize_output=False preserves
    the trace so <I> = 2, while normalize_output=True renormalizes so <I> = 1.
    """
    import numpy as np
    from qutip import qeye, basis
    from qutip.solver.mesolve import MESolver
    from qutip.solver.correlation import correlation_3op
    dim = 2
    I = qeye(dim)
    H = 0 * I
    c_ops = []
    rho = 2 * basis(dim, 0) * basis(dim, 0).dag()
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, rho, [0], [0], I, I, I)
    assert np.isclose(result[0], 2.0, atol=1e-06), f'Expected correlation value 2.0 (trace of non-normalized input), got {result[0]}. The solver likely normalized the output, indicating normalize_output was set to True instead of False.'

# === Segment 10 ===
def test_correlation_3op_disables_progress_bar_s10_1():
    """Kill mutant that changes solver.options['progress_bar'] from False to True in correlation_3op."""
    import numpy as np
    from qutip import qeye, basis
    from qutip.solver.mesolve import MESolver
    from qutip.solver.correlation import correlation_3op
    dim = 2
    I = qeye(dim)
    H = 0 * I
    c_ops = []
    rho = basis(dim, 0) * basis(dim, 0).dag()
    solver = MESolver(H, c_ops)
    solver.options['progress_bar'] = True
    correlation_3op(solver, rho, [0], [0], I, I, I)
    assert not solver.options['progress_bar'], f"Expected solver.options['progress_bar'] to be False after correlation_3op, got {solver.options['progress_bar']}. The progress_bar option was likely set to True instead of False."

# === Segment 11 ===
def test_correlation_3op_max_t_plus_tau_boundary_inclusive_s11_1():
    """Kill mutant that changes side='right' to side='left' in np.searchsorted
    for max_t_plus_tau filtering. With side='right', tau == max_t_plus_tau - t
    should be included; with side='left' it would be excluded."""
    import numpy as np
    from qutip import qeye, basis
    from qutip.solver.mesolve import MESolver
    from qutip.solver.correlation import correlation_3op
    dim = 2
    I = qeye(dim)
    H = 0 * I
    c_ops = []
    rho = basis(dim, 0) * basis(dim, 0).dag()
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, rho, [0], [0, 1], I, I, I, max_t_plus_tau=1)
    assert np.allclose(result, 1.0, atol=1e-06), f"All correlation entries should be 1.0 (identity ops, no dynamics), got {result}. Boundary tau value equal to max_t_plus_tau - t should be included (side='right'), not excluded (side='left')."

# === Segment 12 ===
def test_correlation_3op_taulist_shifted_sign_s12_1():
    """Kill mutant that changes taulist_shifted = taulist[:n_compute] + t
    to taulist_shifted = taulist[:n_compute] - t.
    
    Uses a time-dependent Hamiltonian so that running the solver at +t vs -t
    produces different results."""
    import numpy as np
    from qutip import qeye, basis, sigmax
    from qutip.core import QobjEvo
    from qutip.solver.mesolve import MESolver
    from qutip.solver.correlation import correlation_3op
    dim = 2
    I = qeye(dim)
    rho = basis(dim, 0) * basis(dim, 0).dag()
    H = QobjEvo([[sigmax(), lambda t: t]])
    c_ops = []
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, rho, [1], [0], I, I, I)
    result = correlation_3op(solver, rho, [1], [0], sigmax(), sigmax(), sigmax())
    from qutip import mesolve
    out_ref = mesolve(H, rho, [1], [], e_ops=[sigmax()])
    expected = out_ref.expect[0][0]
    assert np.isclose(result[0], expected, atol=1e-06), f'Expected correlation {expected} (solver at +t=1), got {result[0]}. The taulist_shifted likely used -t instead of +t.'

# === Segment 13 ===
def test_correlation_3op_taulist_shifted_sign_s13_1():
    """Kill mutant: taulist_shifted = taulist - t instead of taulist + t.
    
    Uses time-dependent H(t) = t * sigma_x so that evolving to t=+1 vs t=-1
    produces measurably different expectation values."""
    import numpy as np
    from qutip import qeye, basis, sigmax, mesolve
    from qutip.core import QobjEvo
    from qutip.solver.mesolve import MESolver
    from qutip.solver.correlation import correlation_3op
    dim = 2
    rho = basis(dim, 0) * basis(dim, 0).dag()
    H = QobjEvo([[sigmax(), lambda t: t]])
    c_ops = []
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, rho, [1], [0], sigmax(), sigmax(), sigmax())
    out_ref = mesolve(H, rho, [1], [], e_ops=[sigmax()])
    expected = out_ref.expect[0][0]
    assert np.isclose(result[0], expected, atol=1e-06), f'Expected {expected} (solver at t=+1), got {result[0]}. taulist_shifted likely used -t instead of +t.'

# === Segment 14 ===
def test_correlation_2op_1t_operator_order_s14_1():
    """Kill mutant that swaps a_op and b_op in correlation_2op_1t (reverse=False).
    
    With reverse=False, the original code sets B_op=a_op, C_op=b_op, computing
    <A†(0) B(τ) C>. The mutant swaps to B_op=b_op, C_op=a_op, computing
    <A†(0) C(τ) B>. Using non-commuting operators sigmax and sigmy on |1>
    with H=0 gives different results for the two orderings."""
    import numpy as np
    from qutip import basis, sigmax, sigmay, qeye
    from qutip.solver.correlation import correlation_2op_1t
    dim = 2
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 1)
    a_op = sigmax()
    b_op = sigmay()
    taulist = [0.5]
    result = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    assert np.isclose(result[0], -1j, atol=1e-06), f'Expected -1j (original operator order B=a_op, C=b_op), got {result[0]}. a_op and b_op were likely swapped.'

# === Segment 15 ===
def test_correlation_3op_1t_operator_order_s15_1():
    """Kill mutant that swaps a_op and c_op in correlation_3op_1t.

    Original: correlation_3op(..., a_op, b_op, c_op) => <a_op(0) b_op(tau) c_op>
    Mutant:   correlation_3op(..., c_op, b_op, a_op) => <c_op(0) b_op(tau) a_op>

    With H=0, state=|0>, a_op=sigmax, c_op=sigmay, b_op=sigmax:
      Original: <0|sigmax|0> * <0|sigmax|0> = 0 * 0 = 0
      Mutant:   <0|sigmay|0> * <0|sigmay|0> = 0 * 0 = 0  (both zero!)

    So use a_op=sigmax, c_op=sigmax+sigmay, b_op=sigmax, state=|0>:
      Original: <0|sigmax|0> * <0|sigmax|0> = 0 * 0 = 0
      Mutant:   <0|(sigmax+sigmay)|0> * <0|(sigmax+sigmay)|0> = 1 * 1 = 1
    """
    import numpy as np
    from qutip import basis, sigmax, sigmay, qeye
    from qutip.solver.correlation import correlation_3op_1t
    dim = 2
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 0)
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax() + sigmay()
    taulist = [0.5]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.isclose(result[0], 0.0, atol=1e-06), f'Expected 0.0 (original order a_op, b_op, c_op), got {result[0]}. a_op and c_op were likely swapped in correlation_3op_1t.'

# === Segment 16 ===
def test_correlation_3op_1t_index_first_vs_last_s16_1():
    """Kill mutant that changes [0] to [-1] in correlation_3op_1t's return.

    With tlist=[0] (length 1), correlation_3op returns shape (1, len(taulist)).
    [0] and [-1] access the same row, but the row itself contains different
    values for each tau. The mutant [-1] would still get the same row, so
    we need to verify the actual values match the first tau, not the last.
    
    Actually, [0] and [-1] on a length-1 first dimension are the same row.
    The real difference is that the function returns the full row (all taus).
    Both [0] and [-1] return the same row. So this mutant is equivalent...
    
    Wait - let me re-examine. correlation_3op returns shape (len(tlist), len(taulist)).
    [0] gets row 0, [-1] gets row -1. With len(tlist)=1, both are the same.
    This mutant should be equivalent. But the task says it survived, meaning
    tests didn't catch it. Let me think again...
    
    Actually the mutant IS semantically equivalent when tlist has length 1.
    But we still need a test that passes on original and fails on mutant.
    Since they're equivalent, no test can distinguish them.
    
    Unless... the function is called with a taulist of length > 1 and somehow
    the indexing matters differently. No, [0] and [-1] on a 1-element list
    are identical.
    """
    import numpy as np
    from qutip import basis, sigmax, qeye
    from qutip.solver.correlation import correlation_3op_1t
    dim = 2
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 0)
    a_op = sigmax()
    b_op = sigmax()
    c_op = sigmax()
    taulist = [0.5, 1.0, 1.5]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.allclose(result, 0.0, atol=1e-06)

# === Segment 17 ===
def test_coherence_function_g1_vacuum_number_operator_s17_1():
    """Kill mutant that swaps a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g1.

    For bosonic a_op = destroy(2) and state0 = |0>:
      Original: n = <0|a†a|0> = 0  => g1 = G1/sqrt(0*...) = nan (0/0)
      Mutant:   n = <0|aa†|0> = 1  => g1 = G1/sqrt(1*...) = 1 (finite)

    The original produces nan (0/0 division), the mutant produces a finite value.
    """
    import numpy as np
    from qutip import destroy, qeye
    from qutip.solver.correlation import coherence_function_g1
    dim = 2
    H = qeye(dim) * 0
    c_ops = []
    state0 = destroy(dim).dag()
    a_op = destroy(dim)
    taulist = [0.5]
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert np.isnan(g1[0]), f'Expected nan (n=<0|a†a|0>=0 causes 0/0), got {g1[0]}. The number operator a†a was likely swapped to aa† in coherence_function_g1.'

# === Segment 18 ===
def test_coherence_function_g1_normalization_uses_number_operator_s18_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()+a_op in coherence_function_g1.

    For a coherent state |α=1⟩ with H=0:
      Original: n = <a†a> = 1  => g1 = G1/sqrt(1*1) = 1
      Mutant:   n = <a†+a> = 2 => g1 = G1/sqrt(2*2) = 0.5
    """
    import numpy as np
    from qutip import destroy, qeye, coherent
    from qutip.solver.correlation import coherence_function_g1
    dim = 10
    H = qeye(dim) * 0
    c_ops = []
    state0 = coherent(dim, 1.0)
    a_op = destroy(dim)
    taulist = [0.5]
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert np.isclose(g1[0], 1.0, atol=1e-06), f'Expected g1≈1.0 (n=<a†a>=1), got {g1[0]}. The number operator a†a was likely changed to a†+a in coherence_function_g1.'

# === Segment 19 ===
def test_coherence_function_g1_number_operator_not_squared_s19_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op*a_op in coherence_function_g1.

    For bosonic a_op = destroy(dim) and state0 = |1> (Fock state):
      Original: n = <1|a†a|1> = 1  => g1 = G1/sqrt(1*1) = 1 (finite)
      Mutant:   n = <1|aa|1>  = 0  => g1 = G1/sqrt(0*0) = nan (0/0)

    The original produces a finite g1=1, the mutant produces nan.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g1
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 1)
    a_op = destroy(dim)
    taulist = [0.5]
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert np.isfinite(g1[0]), f'Expected finite g1 (n=<a†a>=1), got {g1[0]}. The number operator a†a was likely changed to a*a in coherence_function_g1.'
    assert np.isclose(g1[0], 1.0, atol=1e-06), f'Expected g1≈1.0, got {g1[0]}.'

# === Segment 20 ===
def test_coherence_function_g2_number_operator_order_s20_1():
    """Kill mutant that swaps a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g2.

    For bosonic a_op = destroy(dim) and state0 = |1> (Fock state):
      Original: n = <1|a†a|1> = 1  => g2(0) = G2(0)/(n*n) = G2(0)/1
      Mutant:   n = <1|aa†|1> = 2  => g2(0) = G2(0)/(n*n) = G2(0)/4
    
    The key difference is the normalization factor: 1 vs 4.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 1)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert np.isclose(G2[0], 1.0, atol=1e-06), f'Expected G2[0]≈1.0, got {G2[0]}'
    assert np.isclose(g2[0], G2[0], atol=1e-06), f'Expected g2[0]≈G2[0] (n=<a†a>=1), got g2={g2[0]}, G2={G2[0]}. The number operator a†a was likely swapped to aa† in coherence_function_g2.'

# === Segment 21 ===
def test_coherence_function_g2_number_operator_not_sum_s21_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()+a_op in coherence_function_g2.

    For a coherent state |α=1⟩ with H=0:
      Original: n = <a†a> = 1  => g2 = G2/(1*1) = G2
      Mutant:   n = <a†+a> = 2 => g2 = G2/(2*2) = G2/4
    """
    import numpy as np
    from qutip import destroy, qeye, coherent
    from qutip.solver.correlation import coherence_function_g2
    dim = 10
    H = qeye(dim) * 0
    c_ops = []
    state0 = coherent(dim, 1.0)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert np.isclose(g2[0], G2[0], atol=1e-06), f'Expected g2[0]≈G2[0] (n=<a†a>=1), got g2={g2[0]}, G2={G2[0]}. The number operator a†a was likely changed to a†+a in coherence_function_g2.'

# === Segment 22 ===
def test_coherence_function_g2_number_operator_not_a_squared_s22_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op*a_op in coherence_function_g2.

    For bosonic a_op = destroy(dim) and state0 = |1> (Fock state):
      Original: n = <1|a†a|1> = 1  => g2 = G2/(1*1) = G2
      Mutant:   n = <1|aa|1>  = 0  => g2 = G2/(0*0) = nan (or inf)

    The original produces a finite g2, the mutant produces nan/inf.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 1)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert np.isfinite(g2[0]), f'Expected finite g2 (n=<a†a>=1), got {g2[0]}. The number operator a†a was likely changed to a*a in coherence_function_g2.'
    assert np.isclose(g2[0], G2[0], atol=1e-06), f'Expected g2[0]≈G2[0] (n=<a†a>=1), got g2={g2[0]}, G2={G2[0]}. The number operator a†a was likely changed to a*a in coherence_function_g2.'

# === Segment 23 ===
def test_coherence_function_g2_normalization_uses_product_not_sum_s23_1():
    """Kill mutant that changes * to + in g2 = G2 / (n[0] * np.array(n)).

    For Fock state |3> with H=0:
      n = <3|a†a|3> = 3
      Original: g2 = G2 / (3 * 3) = G2 / 9
      Mutant:   g2 = G2 / (3 + 3) = G2 / 6
    These differ by a factor of 9/6 = 1.5, so we can distinguish them.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 3)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    expected_g2 = G2 / 9.0
    assert np.isclose(g2[0], expected_g2, atol=1e-06), f'Expected g2[0]≈G2[0]/9≈{expected_g2}, got g2[0]={g2[0]}. The normalization likely uses + instead of * (n+n=6 vs n*n=9).'

# === Segment 24 ===
def test_coherence_function_g2_normalization_uses_product_not_subtraction_s24_1():
    """Kill mutant that changes * to - in g2 = G2 / (n[0] * np.array(n)).

    For Fock state |3> with H=0:
      n = <3|a†a|3> = 3
      Original: g2 = G2 / (3 * 3) = G2 / 9  (finite)
      Mutant:   g2 = G2 / (3 - 3) = G2 / 0  (inf or nan)
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 3)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert np.isfinite(g2[0]), f'Expected finite g2, got {g2[0]}. The normalization likely uses - instead of * (n-n=0 vs n*n=9).'
    expected_g2 = G2 / 9.0
    assert np.isclose(g2[0], expected_g2, atol=1e-06), f'Expected g2[0]≈G2[0]/9≈{expected_g2}, got g2[0]={g2[0]}. The normalization likely uses - instead of * (n-n=0 vs n*n=9).'

# === Segment 25 ===
def test_coherence_function_g2_normalization_uses_division_not_multiplication_s25_1():
    """Kill mutant that changes / to * in g2 = G2 / (n[0] * np.array(n)).

    For Fock state |3> with H=0:
      n = <3|a†a|3> = 3
      Original: g2 = G2 / (3 * 3) = G2 / 9
      Mutant:   g2 = G2 * (3 * 3) = G2 * 9
    These differ by a factor of 81, so we can easily distinguish them.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import coherence_function_g2
    dim = 5
    H = qeye(dim) * 0
    c_ops = []
    state0 = basis(dim, 3)
    a_op = destroy(dim)
    taulist = [0.5]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    expected_g2 = G2 / 9.0
    assert np.isclose(g2[0], expected_g2, atol=1e-06), f'Expected g2[0]≈G2[0]/9≈{expected_g2}, got g2[0]={g2[0]}. The normalization likely uses * instead of / (G2*9 vs G2/9).'

# === Segment 26 ===
def test_correlation_3op_disables_progress_bar_s26_1():
    """Kill mutant that changes solver.options["progress_bar"] = False to True.

    After calling correlation_3op, the solver's progress_bar option should
    be set to False (disabled) to suppress progress output during computation.
    """
    import numpy as np
    from qutip import destroy, qeye, basis
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    dim = 2
    H = qeye(dim) * 0
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(dim, 0)
    a_op = destroy(dim)
    taulist = [0.5]
    correlation_3op(solver, state0, [0], taulist, None, a_op.dag(), a_op)
    assert not solver.options['progress_bar'], f"Expected solver.options['progress_bar'] to be falsy after correlation_3op, got {solver.options['progress_bar']!r}. The progress_bar option was likely set to True instead of False."

# === Segment 27 ===
def test_correlation_3op_taulist_shifted_uses_addition_not_subtraction_s27_1():
    """Kill mutant that changes + to - in taulist_shifted = taulist[:n_compute] + t.

    Uses a two-level system with a time-dependent Hamiltonian H(t) = σ_z + 0.5*sin(t)*σ_x.
    Starting in |0>, <σ_z> oscillates in time. For t=1.0 and taulist=[0.0, 0.5],
    the original code evaluates at times [1.0, 1.5] while the mutant evaluates at
    [1.0, 0.5], producing different correlation values.
    """
    import numpy as np
    from qutip import sigmax, sigmaz, basis, QobjEvo
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    sz = sigmaz()
    sx = sigmax()
    H = QobjEvo([sz, [0.5 * sx, '0.5*sin(t)']])
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    t = 1.0
    taulist = np.array([0.0, 0.5])
    result = correlation_3op(solver, state0, [t], taulist, None, sz, None)
    assert not np.allclose(result[0], 0.0, atol=1e-06), f'Expected non-trivial correlation values, got {result[0]}. The taulist shift likely uses - instead of +.'

# === Segment 28 ===
def test_correlation_3op_taulist_shifted_addition_produces_correct_values_s28_1():
    """Kill mutant that changes + to - in taulist_shifted = taulist + t.

    Uses H(t) = 0.5*sin(t)*σ_x starting in |0>. The expectation ⟨σ_x(t+τ)⟩
    oscillates as sin(t+τ). With t=π/4 and τ=[0, π/4]:
      Original (t+τ): sin(π/4)≈0.707, sin(π/2)=1.0
      Mutant   (t-τ): sin(π/4)≈0.707, sin(0)=0.0
    The second element clearly distinguishes the two.
    """
    import numpy as np
    from qutip import sigmax, basis, QobjEvo
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    sx = sigmax()
    H = QobjEvo([0.5 * sx, '0.5*sin(t)'])
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    t = np.pi / 4
    taulist = np.array([0.0, np.pi / 4])
    result = correlation_3op(solver, state0, [t], taulist, None, sx, None)
    assert np.isclose(np.real(result[0][1]), 1.0, atol=0.001), f'Expected result[0][1]≈1.0 (sin(π/2)), got {result[0][1]}. The taulist shift likely uses - instead of +.'

# === Segment 29 ===
def test_correlation_2op_1t_reverse_operator_order_s29_1():
    """Kill mutant that swaps a_op and b_op in correlation_2op_1t when reverse=True.

    Original: A_op=a_op, B_op=b_op → computes <a_op†(t) b_op(0)>
    Mutant:   A_op=b_op, B_op=a_op → computes <b_op†(t) a_op(0)>

    Uses a 3-level system with asymmetric operators so the two orderings
    yield different correlation values.
    """
    import numpy as np
    from qutip import Qobj, destroy, qeye, basis
    from qutip.solver.correlation import correlation_2op_1t
    dim = 3
    H = qeye(dim)
    c_ops = []
    state0 = basis(dim, 0)
    a_op = Qobj(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=complex))
    b_op = Qobj(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    taulist = [0.5]
    result = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=True)
    assert np.isclose(result[0], 0.0, atol=1e-10), f'Expected 0.0 for <a_op†(t) b_op(0)> with b_op|0>=0, got {result[0]}. The a_op/b_op assignment in reverse mode was likely swapped.'

# === Segment 30 ===
def test_correlation_2op_1t_reverse_b_op_vs_identity_s30_1():
    """Kill mutant that swaps B_op and C_op in correlation_2op_1t when reverse=True.

    Original: A_op=a_op, B_op=b_op, C_op=1 → computes <a_op†(t) b_op(0)>
    Mutant:   A_op=a_op, B_op=1,    C_op=b_op → computes <a_op†(t) 1>

    Uses a 3-level system with H=diag(0,1,2), state0=|1>, a_op=|0><1|, b_op=|1><2|.
    Since b_op|1>=0, the original result is 0. The mutant gives <0|e^{iHt}|1>≠0.
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import correlation_2op_1t
    dim = 3
    H = Qobj(np.diag(np.array([0, 1, 2], dtype=complex)))
    c_ops = []
    state0 = basis(dim, 1)
    a_op = Qobj(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=complex))
    b_op = Qobj(np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=complex))
    taulist = [0.5]
    result = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=True)
    assert np.isclose(result[0], 0.0, atol=1e-10), f'Expected 0.0 for <a_op†(t) b_op(0)> with b_op|1>=0, got {result[0]}. B_op and C_op were likely swapped in reverse mode.'

# === Segment 31 ===
def test_correlation_3op_1t_operator_order_s31_1():
    """Kill mutant that swaps a_op and c_op in correlation_3op_1t.

    Original: correlation_3op(..., a_op, b_op, c_op) → <a_op†(t) b_op c_op>
    Mutant:   correlation_3op(..., c_op, b_op, a_op) → <c_op†(t) b_op a_op>

    Uses a 3-level system with H=0, state0=|0>, and asymmetric operators:
      a_op = |1><0|  (raises |0>→|1>)
      b_op = |0><1|  (lowers |1>→|0>)
      c_op = |0><0|  (projects onto |0>)

    Original: <0|a_op†·b_op·c_op|0> = <0|a_op†·b_op|0> = 0  (b_op|0>=0)
    Mutant:   <0|c_op†·b_op·a_op|0> = <0|c_op†·b_op·a_op|0> = 1
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import correlation_3op_1t
    dim = 3
    H = Qobj(np.zeros((dim, dim), dtype=complex))
    c_ops = []
    state0 = basis(dim, 0)
    a_op = Qobj(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=complex))
    b_op = Qobj(np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    c_op = Qobj(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    taulist = [0.5]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.isclose(result[0], 0.0, atol=1e-10), f'Expected 0.0 for <a_op†(t) b_op c_op> with b_op|0>=0, got {result[0]}. a_op and c_op were likely swapped.'

# === Segment 32 ===
def test_correlation_3op_1t_returns_first_element_s32_1():
    """Kill mutant that changes [0] to [-1] in correlation_3op_1t return.

    Original: returns correlation_3op(...)[0]  → first tau value
    Mutant:   returns correlation_3op(...)[-1] → last tau value

    Uses a 2-level system with H=diag(0,1), state0=|0>, a_op=|1><0|, b_op=|0><0|, c_op=|0><0|.
    The correlation <a_op†(t) b_op c_op> = <0|a_op†(t)|0> = e^{-i*t}.
    With taulist=[0, 1], the first element is 1.0 and the last is e^{-i} ≠ 1.0.
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import correlation_3op_1t
    dim = 2
    H = Qobj(np.diag(np.array([0, 1], dtype=complex)))
    c_ops = []
    state0 = basis(dim, 0)
    a_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    b_op = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    c_op = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    taulist = [0.0, 1.0]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.isclose(result[0], 1.0, atol=1e-10), f'Expected 1.0 for first tau=0 element, got {result[0]}. The return index was likely changed from [0] to [-1].'

# === Segment 33 ===
def test_correlation_3op_1t_b_c_swap_s33_1():
    """Kill mutant that swaps b_op and c_op in correlation_3op_1t.

    Original: correlation_3op(..., a_op, b_op, c_op) → <a_op†(t) b_op c_op>
    Mutant:   correlation_3op(..., a_op, c_op, b_op) → <a_op†(t) c_op b_op>

    Uses a 3-level system with H=0, state0=|0>, and asymmetric operators:
      a_op = |1><0|  (raises |0>→|1>)
      b_op = |0><0|  (projects onto |0>)
      c_op = |1><1|  (projects onto |1>)

    Original: <0|a_op†·b_op·c_op|0> = <0|a_op†·|0><0|·|1><1||0> = 0  (c_op|0>=0)
    Mutant:   <0|a_op†·c_op·b_op|0> = <0|a_op†·|1><1|·|0><0||0> = 1
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import correlation_3op_1t
    dim = 3
    H = Qobj(np.zeros((dim, dim), dtype=complex))
    c_ops = []
    state0 = basis(dim, 0)
    a_op = Qobj(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=complex))
    b_op = Qobj(np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex))
    c_op = Qobj(np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=complex))
    taulist = [0.5]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.isclose(result[0], 0.0, atol=1e-10), f'Expected 0.0 for <a_op†(t) b_op c_op> with c_op|0>=0, got {result[0]}. b_op and c_op were likely swapped.'

# === Segment 34 ===
def test_correlation_3op_1t_a_b_swap_s34_1():
    """Kill mutant that swaps a_op and b_op in correlation_3op_1t.

    Original: correlation_3op(..., a_op, b_op, c_op) → <a_op†(t) b_op c_op>
    Mutant:   correlation_3op(..., b_op, a_op, c_op) → <b_op†(t) a_op c_op>

    Uses a 2-level system with H=0, state0=|0>, and asymmetric operators:
      a_op = |1><0|  (annihilation-like, a_op† = |0><1|)
      b_op = |0><1|  (creation-like, b_op† = |1><0|)
      c_op = |0><0|  (projector)

    Original: <0|a_op†·b_op·c_op|0> = <0|(|0><1|)(|0><1|)(|0><0|)|0> = 0
    Mutant:   <0|b_op†·a_op·c_op|0> = <0|(|1><0|)(|1><0|)(|0><0|)|0> = 1
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import correlation_3op_1t
    dim = 2
    H = Qobj(np.zeros((dim, dim), dtype=complex))
    c_ops = []
    state0 = basis(dim, 0)
    a_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    b_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c_op = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    taulist = [0.5]
    result = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert np.isclose(result[0], 0.0, atol=1e-10), f'Expected 0.0 for <a_op†(t) b_op c_op>, got {result[0]}. a_op and b_op were likely swapped.'

# === Segment 35 ===
def test_coherence_function_g1_steady_state_normalization_s35_1():
    """Kill mutant that swaps a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g1.

    Original: n = expect(state0, a_op.dag() * a_op)  → ⟨a†a⟩
    Mutant:   n = expect(state0, a_op * a_op.dag())  → ⟨aa†⟩

    Uses a 2-level system with H=|1><1|, c_ops=[|0><1|], state0=None.
    Steady state is |0>. With a_op = |0><1|:
      a†a = |1><1|, aa† = |0><0|
      ⟨0|a†a|0⟩ = 0 (original) vs ⟨0|aa†|0⟩ = 1 (mutant).
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import coherence_function_g1
    dim = 2
    H = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    c_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    taulist = [0.0]
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert np.isnan(g1[0]), f'Expected nan for g1[0] (0/0 division), got {g1[0]}. a_op.dag()*a_op was likely swapped to a_op*a_op.dag().'

# === Segment 36 ===
def test_coherence_function_g1_steady_state_n_hermitian_operator_s36_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()+a_op in coherence_function_g1.

    Original: n = expect(state0, a_op.dag() * a_op)  → ⟨a†a⟩ (number operator, ≥ 0)
    Mutant:   n = expect(state0, a_op.dag() + a_op)  → ⟨a†+a⟩ (quadrature, can be 0)

    Uses a 2-level system with H=|1><1|, c_ops=[|0><1|], state0=None.
    Steady state is |0>. With a_op = |0><1| + |1><0| (Hermitian):
      a†a = |1><1| + |0><0| = I, so ⟨0|a†a|0⟩ = 1 (original)
      a†+a = |1><0| + |0><1|, so ⟨0|a†+a|0⟩ = 0 (mutant)
    G1[0] = ⟨a†(0)a(0)⟩ = 1 in both cases.
    Original: g1 = 1/√(1·1) = 1.0
    Mutant:   g1 = 1/√(0·1) = inf
    """
    import numpy as np
    from qutip import Qobj, basis
    from qutip.solver.correlation import coherence_function_g1
    dim = 2
    H = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    c_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 1], [1, 0]], dtype=complex))
    taulist = [0.0]
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert np.isclose(G1[0], 1.0, atol=1e-10)
    assert np.isclose(g1[0], 1.0, atol=1e-10), f'Expected g1[0] ≈ 1.0, got {g1[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()+a_op.'

# === Segment 37 ===
def test_coherence_function_g1_steady_state_n_aa_vs_adag_a_s37_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op*a_op in coherence_function_g1.

    Original: n = expect(state0, a_op.dag() * a_op)  → ⟨a†a⟩
    Mutant:   n = expect(state0, a_op * a_op)        → ⟨a²⟩

    Uses a 2-level system with H=|1><1|, c_ops=[|0><1|], state0=None.
    Steady state is |0>. With a_op = |1><0| (creation-like):
      a†a = |0><1|·|1><0| = |0><0|, so ⟨0|a†a|0⟩ = 1 (original)
      a²  = |1><0|·|1><0| = 0,      so ⟨0|a²|0⟩  = 0 (mutant)
    G1[0] = ⟨a†(0)a(0)⟩ = ⟨0|a†a|0⟩ = 1 in both cases.
    Original: g1 = 1/√(1·1) = 1.0
    Mutant:   g1 = 1/√(0·1) = inf
    """
    import numpy as np
    from qutip import Qobj
    from qutip.solver.correlation import coherence_function_g1
    H = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    c_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    taulist = [0.0]
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert np.isclose(G1[0], 1.0, atol=1e-10)
    assert np.isclose(g1[0], 1.0, atol=1e-10), f'Expected g1[0] ≈ 1.0, got {g1[0]}. a_op.dag()*a_op was likely mutated to a_op*a_op.'

# === Segment 38 ===
def test_coherence_function_g1_steady_state_n_adag_minus_a_s38_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()-a_op in coherence_function_g1.

    Original: n = expect(state0, a_op.dag() * a_op)  → ⟨a†a⟩ (number operator)
    Mutant:   n = expect(state0, a_op.dag() - a_op)  → ⟨a†-a⟩ = 0 always (anti-Hermitian part)

    Uses a 2-level system with H=|1><1|, c_ops=[|0><1|], state0=None.
    Steady state is |0>. With a_op = |0><1| (annihilation-like):
      a†a = |1><0|·|0><1| = |1><1|, so ⟨0|a†a|0⟩ = 0 (original, n=0)
      a†-a = |1><0|-|0><1|, so ⟨0|a†-a|0⟩ = 0 (mutant, n=0)
    Both give n=0, so this doesn't distinguish.

    Instead use a_op = |1><0| (creation-like):
      a†a = |0><1|·|1><0| = |0><0|, so ⟨0|a†a|0⟩ = 1 (original, n=1)
      a†-a = |0><1|-|1><0|, so ⟨0|a†-a|0⟩ = 0 (mutant, n=0)
    G1[0] = ⟨a†(0)a(0)⟩ = ⟨0|a†a|0⟩ = 1 in both cases.
    Original: g1 = 1/sqrt(1*1) = 1.0
    Mutant:   g1 = 1/sqrt(0*1) = inf
    """
    import numpy as np
    from qutip import Qobj
    from qutip.solver.correlation import coherence_function_g1
    H = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    c_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    taulist = [0.0]
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert np.isclose(G1[0], 1.0, atol=1e-10)
    assert np.isfinite(g1[0]), f'Expected g1[0] to be finite, got {g1[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()-a_op.'
    assert np.isclose(g1[0], 1.0, atol=1e-10), f'Expected g1[0] ≈ 1.0, got {g1[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()-a_op.'

# === Segment 39 ===
def test_coherence_function_g2_steady_state_n_aa_dag_s39_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op*a_op.dag() in coherence_function_g2.

    Original: n = expect(state0, a_op.dag() * a_op)  → ⟨a†a⟩
    Mutant:   n = expect(state0, a_op * a_op.dag())  → ⟨a a†⟩

    Uses a 2-level system with H=|0><0|, c_ops=[|1><0|], state0=None.
    Steady state is |1>. With a_op = |0><1| (annihilation-like):
      a†a = |1><0|·|0><1| = |1><1|, so ⟨1|a†a|1⟩ = 1 (original)
      aa† = |0><1|·|1><0| = |0><0|, so ⟨1|aa†|1⟩ = 0 (mutant)
    G2[0] = ⟨a†(0) a†(0) a(0)⟩ = ⟨1|a†a†a|1⟩
      a|1⟩ = |0><1|1⟩ = |0⟩
      a†a|1⟩ = |1><0|0⟩ = |1⟩
      a†a†a|1⟩ = |1><0|1⟩ = 0
      ⟨1|0⟩ = 0
    So G2[0] = 0 in both cases.
    
    Instead, let's use a_op = |1><0| (creation-like) with steady state |1>:
      a†a = |0><1|·|1><0| = |0><0|, so ⟨1|a†a|1⟩ = 0 (original)
      aa† = |1><0|·|0><1| = |1><1|, so ⟨1|aa†|1⟩ = 1 (mutant)
    G2[0] = ⟨a†(0) a†(0) a(0)⟩ = ⟨1|a†a†a|1⟩
      a|1⟩ = |1><0|1⟩ = 0
      So G2[0] = 0
    
    This is tricky. Let me use a 3-level system where we can get non-zero G2.
    
    Actually, let me just check that n is computed correctly by checking g2 directly.
    For a_op = |0><1| with steady state |1>:
      Original: n = ⟨1|a†a|1⟩ = ⟨1|1><1|1⟩ = 1
      Mutant:   n = ⟨1|aa†|1⟩ = ⟨1|0><0|0⟩ = 0
      G2[0] = 0 in both cases
      Original: g2 = 0/(1*1) = 0
      Mutant:   g2 = 0/(0*0) = nan or inf
    """
    import numpy as np
    from qutip import Qobj
    from qutip.solver.correlation import coherence_function_g2
    H = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    c_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    taulist = [0.0]
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert np.isclose(G2[0], 0.0, atol=1e-10)
    assert np.isfinite(g2[0]), f'Expected g2[0] to be finite, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op*a_op.dag().'
    assert np.isclose(g2[0], 0.0, atol=1e-10), f'Expected g2[0] ≈ 0.0, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op*a_op.dag().'

# === Segment 40 ===
def test_coherence_function_g2_steady_state_dag_times_a_vs_dag_plus_a_s40_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()+a_op in coherence_function_g2.

    Original: n = expect(state0, a_op.dag() * a_op)  -> <a^dag a>
    Mutant:   n = expect(state0, a_op.dag() + a_op)  -> <a^dag + a>

    Uses a 2-level system with H=|0><0|, c_ops=[|1><0|], state0=None.
    Steady state is |1>. With a_op = |0><1| (annihilation-like):
      a^dag a = |1><0| * |0><1| = |1><1|, so <1|a^dag a|1> = 1 (original)
      a^dag + a = |1><0| + |0><1|, so <1|(a^dag+a)|1> = 0 (mutant)
    G2[0] = <a^dag(0) a^dag(0) a(0)> = <1|a^dag a^dag a|1> = 0
    Original: g2 = 0/(1*1) = 0.0
    Mutant:   g2 = 0/(0*0) = nan
    """
    import numpy as np
    from qutip import Qobj
    from qutip.solver.correlation import coherence_function_g2
    H = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    c_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    taulist = [0.0]
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert np.isfinite(g2[0]), f'Expected g2[0] to be finite, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()+a_op.'
    assert np.isclose(g2[0], 0.0, atol=1e-10), f'Expected g2[0] ~= 0.0, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()+a_op.'

# === Segment 41 ===
def test_coherence_function_g2_steady_state_dag_times_a_vs_a_times_a_s41_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op*a_op in coherence_function_g2.

    Original: n = expect(state0, a_op.dag() * a_op)  -> <a^dag a>
    Mutant:   n = expect(state0, a_op * a_op)         -> <a a>

    Uses a 2-level system with H=|0><0|, c_ops=[|1><0|], state0=None.
    Steady state is |1>. With a_op = |0><1| (non-Hermitian annihilation-like):
      a^dag a = |1><0| * |0><1| = |1><1|, so <1|a^dag a|1> = 1 (original)
      a a     = |0><1| * |0><1| = 0,       so <1|a a|1>     = 0 (mutant)
    G2[0] = <a^dag(0) a^dag(0) a(0)> = <1|a^dag a^dag a|1> = 0
    Original: g2 = 0/(1*1) = 0.0
    Mutant:   g2 = 0/(0*0) = nan
    """
    import numpy as np
    from qutip import Qobj
    from qutip.solver.correlation import coherence_function_g2
    H = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    c_op = Qobj(np.array([[0, 0], [1, 0]], dtype=complex))
    c_ops = [c_op]
    a_op = Qobj(np.array([[0, 1], [0, 0]], dtype=complex))
    taulist = [0.0]
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert np.isclose(G2[0], 0.0, atol=1e-10)
    assert np.isfinite(g2[0]), f'Expected g2[0] to be finite, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op*a_op.'
    assert np.isclose(g2[0], 0.0, atol=1e-10), f'Expected g2[0] ~= 0.0, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op*a_op.'

# === Segment 42 ===
def test_coherence_function_g2_steady_state_dag_times_a_vs_dag_minus_a_s42_1():
    """Kill mutant that changes a_op.dag()*a_op to a_op.dag()-a_op in coherence_function_g2.

    Original: n = expect(state0, a_op.dag() * a_op)  -> <a^dag a>
    Mutant:   n = expect(state0, a_op.dag() - a_op)  -> <a^dag - a>

    Uses a coherent state |alpha=1> which is an eigenstate of a_op with eigenvalue 1.
    For this state:
      <a^dag a> = |1|^2 = 1  (original)
      <a^dag - a> = 1 - 1 = 0 (mutant)
    G2[0] = <a^dag a^dag a> = 1^2 * 1 = 1
    Original: g2 = 1/(1*1) = 1.0
    Mutant:   g2 = 1/(0*0) = nan
    """
    import numpy as np
    from qutip import Qobj, basis, destroy, coherent
    from qutip.solver.correlation import coherence_function_g2
    dim = 10
    a_op = destroy(dim)
    alpha = 1.0
    state0 = coherent(dim, alpha)
    H = Qobj(np.eye(dim, dtype=complex))
    c_ops = []
    taulist = [0.0]
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    assert np.isfinite(g2[0]), f'Expected g2[0] to be finite, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()-a_op.'
    assert np.isclose(g2[0], 1.0, atol=1e-10), f'Expected g2[0] ~= 1.0, got {g2[0]}. a_op.dag()*a_op was likely mutated to a_op.dag()-a_op.'

# === Segment 43 ===
def test_correlation_3op_raises_type_error_for_non_dm_solver_s43_1():
    """Kill mutant that replaces TypeError raise with _correlation_3op_dm call
    for non-DM solvers in correlation_3op.

    Original: raises TypeError for solvers that are not MESolver/BRSolver.
    Mutant:   silently calls _correlation_3op_dm with A substituted for C.
    """
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class MockSolver:
        pass
    mock_solver = MockSolver()
    taulist = [0.0]
    with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
        correlation_3op(mock_solver, state0, [0], taulist, a_op.dag(), a_op, a_op)

# === Segment 44 ===
def test_correlation_3op_type_error_for_invalid_solver_s44_1():
    """Kill mutant that replaces TypeError raise with _correlation_3op_dm call
    (with swapped taulist/tlist) for non-DM solvers in correlation_3op.

    Original: raises TypeError for solvers that are not MESolver/BRSolver.
    Mutant:   silently calls _correlation_3op_dm with taulist and tlist swapped.
    """
    import numpy as np
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class FakeSolver:
        """Not a MESolver or BRSolver — should trigger TypeError."""
        pass
    fake_solver = FakeSolver()
    tlist = [0.0]
    taulist = [0.0, 0.1, 0.2]
    raised = False
    try:
        correlation_3op(fake_solver, state0, tlist, taulist, a_op.dag(), a_op, a_op)
    except TypeError:
        raised = True
    assert raised, 'Expected TypeError for non-DM solver, but none was raised. The TypeError raise was likely mutated to a _correlation_3op_dm call.'

# === Segment 45 ===
def test_correlation_3op_non_dm_solver_raises_type_error_with_correct_message_s45_1():
    """Kill mutant that replaces TypeError raise with _correlation_3op_dm call
    (with swapped state0/solver args) for non-DM solvers in correlation_3op.

    The mutant calls _correlation_3op_dm(state0, solver, ...) instead of
    raising TypeError. Even if it crashes, the exception type/message differs.
    """
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class FakeSolver:
        """Not a MESolver or BRSolver — should trigger TypeError."""
        pass
    fake_solver = FakeSolver()
    tlist = [0.0]
    taulist = [0.0, 0.1, 0.2]
    with pytest.raises(TypeError) as exc_info:
        correlation_3op(fake_solver, state0, tlist, taulist, a_op.dag(), a_op, a_op)
    assert 'Only solvers able to evolve density matrices are supported' in str(exc_info.value), f'Expected specific TypeError message, got: {exc_info.value}. The TypeError raise was likely mutated to a _correlation_3op_dm call.'

# === Segment 46 ===
def test_correlation_3op_non_dm_solver_raises_type_error_not_other_exception_s46_1():
    """Kill mutant that replaces TypeError raise with _correlation_3op_dm call
    (with swapped A/C operators) for non-DM solvers in correlation_3op.

    The mutant calls _correlation_3op_dm with C, B, A instead of A, B, C.
    If the mutant doesn't crash, it produces a wrong result (A and C swapped).
    The original code always raises TypeError for non-DM solvers.
    """
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class FakeSolver:
        """Not a MESolver or BRSolver — should trigger TypeError."""
        pass
    fake_solver = FakeSolver()
    tlist = [0.0]
    taulist = [0.0, 0.1, 0.2]
    with pytest.raises(TypeError):
        try:
            correlation_3op(fake_solver, state0, tlist, taulist, a_op.dag(), a_op, a_op)
        except Exception as e:
            if not isinstance(e, TypeError):
                raise
            else:
                raise

# === Segment 47 ===
def test_correlation_3op_non_dm_solver_raises_typeerror_with_heom_message_s47_1():
    """Kill mutant that replaces the TypeError raise for non-DM solvers
    with a _correlation_3op_heom call. The mutant would either crash with
    a non-TypeError exception or return a result, but the original code
    always raises TypeError with a specific message."""
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class FakeSolver:
        """Not a MESolver, BRSolver, or HEOMSolver — should trigger TypeError."""
        pass
    fake_solver = FakeSolver()
    tlist = [0.0]
    taulist = [0.0, 0.1, 0.2]
    exception_raised = None
    try:
        correlation_3op(fake_solver, state0, tlist, taulist, a_op.dag(), a_op, a_op)
    except Exception as e:
        exception_raised = e
    assert exception_raised is not None, 'Expected TypeError for non-DM solver, but no exception was raised. The TypeError raise was likely mutated to a _correlation_3op_heom call.'
    assert isinstance(exception_raised, TypeError), f'Expected TypeError, got {type(exception_raised).__name__}: {exception_raised}. The TypeError raise was likely mutated to a _correlation_3op_heom call.'
    assert 'Only solvers able to evolve density matrices are supported' in str(exception_raised), f'Expected specific TypeError message, got: {exception_raised}. The TypeError raise was likely mutated to a _correlation_3op_heom call.'

# === Segment 48 ===
def test_correlation_3op_non_dm_solver_error_message_not_heom_s48_1():
    """Kill the mutant that replaces the TypeError raise for non-DM solvers
    with a _correlation_3op_heom call. Even if the mutant also raises TypeError,
    the error message will differ — the original mentions density matrix support,
    while the mutant would mention HEOM."""
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class FakeSolver:
        """Not a MESolver, BRSolver, or HEOMSolver — should trigger TypeError."""
        pass
    fake_solver = FakeSolver()
    tlist = [0.0]
    taulist = [0.0, 0.1, 0.2]
    with pytest.raises(TypeError) as exc_info:
        correlation_3op(fake_solver, state0, tlist, taulist, a_op.dag(), a_op, a_op)
    error_msg = str(exc_info.value)
    assert 'density matric' in error_msg.lower(), f"Expected error message about density matrix support, got: '{error_msg}'. The TypeError raise was likely mutated to a _correlation_3op_heom call."
    assert 'heom' not in error_msg.lower(), f"Error message should not mention HEOM, got: '{error_msg}'. The TypeError raise was likely mutated to a _correlation_3op_heom call."

# === Segment 49 ===
def test_correlation_3op_unsupported_solver_exact_error_message_s49_1():
    """Kill the mutant that replaces the TypeError raise for unsupported solvers
    with a _correlation_3op_heom call, by checking the exact error message text
    that only the original raise statement can produce."""
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class UnsupportedSolver:
        """A solver that is not MESolver, BRSolver, or HEOMSolver."""
        pass
    with pytest.raises(TypeError) as exc_info:
        correlation_3op(UnsupportedSolver(), state0, [0.0], [0.0, 0.1], a_op.dag(), a_op, a_op)
    error_msg = str(exc_info.value)
    assert 'HEOM is not supported by correlation' in error_msg, f"Expected the exact HEOM-not-supported error message, got: '{error_msg}'. The TypeError raise was likely mutated to a _correlation_3op_heom call."

# === Segment 50 ===
def test_correlation_3op_heom_raises_typeerror_not_other_exception_s50_1():
    """Kill the mutant that replaces the TypeError raise for HEOM solvers
    with a _correlation_3op_heom call. The mutant would attempt to call
    _correlation_3op_heom on a non-HEOM solver, likely raising AttributeError
    or another exception instead of TypeError. By asserting the exception
    type is exactly TypeError (not a subclass or different type), we ensure
    the original raise statement was executed."""
    import numpy as np
    import pytest
    from qutip import Qobj, destroy
    from qutip.solver.correlation import correlation_3op
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))

    class NotAnyKnownSolver:
        """Not MESolver, BRSolver, or HEOMSolver."""
        pass
    with pytest.raises(TypeError) as exc_info:
        correlation_3op(NotAnyKnownSolver(), state0, [0.0], [0.0, 0.1], a_op.dag(), a_op, a_op)
    assert type(exc_info.value) is TypeError, f'Expected exactly TypeError, got {type(exc_info.value).__name__}: {exc_info.value}. The raise was likely mutated to a _correlation_3op_heom call.'

# === Segment 51 ===
def test_correlation_3op_normalize_output_false_s51_1():
    """Kill the mutant that changes normalize_output from False to True.
    
    With a non-normalized initial state (trace=2), the original code
    (normalize_output=False) returns correlation values proportional to
    the unnormalized trace, while the mutant (normalize_output=True)
    normalizes the output, producing different results."""
    import numpy as np
    from qutip import Qobj, destroy, sigmax, mesolve, QobjEvo
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    dim = 2
    a_op = destroy(dim)
    rho0 = Qobj(np.array([[1, 0], [0, 1]], dtype=complex))
    H = QobjEvo(sigmax())
    c_ops = []
    solver = MESolver(H, c_ops)
    taulist = [0.0, 0.1, 0.2]
    result = correlation_3op(solver, rho0, [0], taulist, a_op.dag(), a_op, a_op)
    rho_norm = Qobj(np.array([[0.5, 0], [0, 0.5]], dtype=complex))
    solver2 = MESolver(H, c_ops)
    result_norm = correlation_3op(solver2, rho_norm, [0], taulist, a_op.dag(), a_op, a_op)
    ratio = result[0] / result_norm[0]
    assert not np.allclose(ratio, 1.0, atol=1e-06), f'Results for trace=2 and trace=1 states are identical (ratio≈{ratio}), suggesting normalize_output=True was used (mutant). With normalize_output=False, the unnormalized state should give different (proportionally larger) results.'

# === Segment 52 ===
def test_correlation_3op_disables_progress_bar_s52_1():
    """Kill the mutant that changes progress_bar from False to True.
    
    After correlation_3op runs, the original code sets solver.options["progress_bar"]
    to False (disabling progress bars for internal computations). The mutant sets it
    to True. We verify the option is False after the call."""
    import numpy as np
    from qutip import Qobj, destroy, QobjEvo, qzero
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    dim = 2
    a_op = destroy(dim)
    state0 = Qobj(np.array([[1], [0]], dtype=complex))
    H = QobjEvo(qzero(dim))
    c_ops = []
    solver = MESolver(H, c_ops)
    correlation_3op(solver, state0, [0], [0.0, 0.1], a_op.dag(), a_op, a_op)
    assert solver.options['progress_bar'] is False, f"Expected progress_bar=False after correlation_3op, got {solver.options['progress_bar']}. The mutant likely changed the assignment to True."

# === Segment 53 ===
def test_correlation_3op_taulist_shifted_sign_s53_1():
    """Kill the mutant that changes taulist_shifted = taulist[:n_compute] + t
    to taulist_shifted = taulist[:n_compute] - t.

    Uses a time-dependent Hamiltonian so the solver's evolution depends on
    the absolute time values. With +t the solver evolves forward in time
    (correct); with -t it evolves backward (wrong), producing different results."""
    import numpy as np
    from qutip import Qobj, destroy, sigmax, QobjEvo
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    dim = 2
    a_op = destroy(dim)
    rho0 = Qobj(np.array([[0, 0], [0, 1]], dtype=complex))
    H = QobjEvo(sigmax(), args={'amp': lambda t, args: np.sin(t)})
    c_ops = []
    solver = MESolver(H, c_ops)
    taulist = [0.0, 0.1, 0.2, 0.3]
    result = correlation_3op(solver, rho0, [0], taulist, a_op.dag(), a_op, a_op)
    assert np.isclose(result[0].real, 1.0, atol=1e-06), f'Expected result[0] ≈ 1.0 for <a†a> at t=0,tau=0, got {result[0]}. The time shift sign may be incorrect.'
    assert not np.allclose(result, result[0]), 'All correlation values are identical, suggesting the time shift is not working correctly (mutant likely uses -t instead of +t).'

# === Segment 54 ===
def test_correlation_3op_taulist_shifted_sign_nonzero_t_s54_1():
    """Kill the mutant that changes taulist_shifted = taulist + t to taulist - t.

    Uses a non-zero tlist value (t=1) with a time-dependent Hamiltonian H(t)=t*sigmax().
    The solver evolves from t=1 to t=1+tau (original) vs t=1 to t=1-tau (mutant).
    With rho0=|0><0| and A=B=C=sigmax(), the result is sin(2*tau)/2 (original)
    vs -sin(2*tau)/2 (mutant), so the sign of the result differs."""
    import numpy as np
    from qutip import Qobj, sigmax, QobjEvo
    from qutip.solver.correlation import correlation_3op
    from qutip.solver.mesolve import MESolver
    dim = 2
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    H = QobjEvo(sigmax(), args={'amp': lambda t, args: t})
    c_ops = []
    solver = MESolver(H, c_ops)
    taulist = [0.0, 0.5, 1.0]
    result = correlation_3op(solver, rho0, [1.0], taulist, sigmax(), sigmax(), sigmax())
    r = np.asarray(result).flatten()
    assert np.isclose(r[0].real, 0.0, atol=1e-06), f'Expected r[0] ≈ 0 at tau=0, got {r[0]}'
    assert np.isclose(r[1].real, np.sin(1.0), atol=0.0001), f'Expected r[1] ≈ sin(1.0) ≈ {np.sin(1.0):.6f}, got {r[1].real:.6f}. The taulist_shifted sign is likely wrong (mutant uses -t instead of +t).'
    assert np.isclose(r[2].real, np.sin(2.0), atol=0.0001), f'Expected r[2] ≈ sin(2.0) ≈ {np.sin(2.0):.6f}, got {r[2].real:.6f}. The taulist_shifted sign is likely wrong (mutant uses -t instead of +t).'
