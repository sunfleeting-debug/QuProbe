# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_labels_and_idx_s0_1():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert all((isinstance(lbl, tuple) for lbl in ados.labels))
    assert all((sum(lbl) <= 2 for lbl in ados.labels))
    for i, lbl in enumerate(ados.labels):
        assert ados.idx(lbl) == i
    assert ados.labels[0] == tuple((0 for _ in ados.dims))

def test_hierarchy_ados_next_prev_s0_2():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.dims))
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert sum(nxt) == 1
    assert ados.prev(zero, 0) is None
    deep = tuple((ados.dims[0] - 1 if i == 0 else 0 for i in range(len(ados.dims))))
    max_lbl = tuple((0 for _ in ados.dims))
    max_lbl = (min(ados.max_depth, ados.dims[0] - 1),) + max_lbl[1:]
    assert ados.next(max_lbl, 0) is None

def test_hierarchy_ados_exps_s0_3():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = tuple((0 for _ in ados.dims))
    assert ados.exps(zero) == ()
    one = ados.next(zero, 0)
    exps = ados.exps(one)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_4():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    lvl0 = ados.filter(level=0)
    assert lvl0 == [tuple((0 for _ in ados.dims))]
    lvl1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in lvl1))
    assert len(lvl1) == len(ados.dims)

def test_hierarchy_ados_filter_errors_s0_5():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[1, 2], dims=[1])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[1, 2, 3])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[1, 2])

def test_hierarchy_ados_state_extract_s0_6():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = qutip.ket2dm(qutip.basis(2, 0))
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    ado_state[0] = rho.full()
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert extracted.dims == rho.dims
    np.testing.assert_allclose(extracted.full(), rho.full(), atol=1e-12)
    zero_label = tuple((0 for _ in ados.dims))
    extracted2 = state.extract(zero_label)
    np.testing.assert_allclose(extracted2.full(), rho.full(), atol=1e-12)
    assert state.max_depth == ados.max_depth

def test_heomsolver_construction_s0_7():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    assert solver.ados.max_depth == 2
    assert solver._n_ados == len(solver.ados.labels)
    assert solver._n_exponents == len(solver.ados.exponents)
    assert solver._sys_shape == 2
    assert solver._sup_shape == 4
    assert solver.rhs.dims == [[4 * solver._n_ados], [4 * solver._n_ados]]

def test_heomsolver_type_error_s0_8():
    with pytest.raises(TypeError):
        HEOMSolver('not a qobj', bath=_make_bosonic_bath(), max_depth=1)

def test_heomsolver_to_bath_invalid_s0_9():
    solver = _make_heom_solver()
    with pytest.raises(ValueError):
        solver._to_bath('not a bath')

def test_heomsolver_grad_n_s0_10():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_n(zero)
    assert op.shape == (solver._sup_shape, solver._sup_shape)
    one = solver.ados.next(zero, 0)
    op1 = solver._grad_n(one)
    vk = solver.ados.vk[0]
    expected = -vk
    arr = op1.to_array()
    np.testing.assert_allclose(np.diag(arr), expected, atol=1e-12)

def test_heomsolver_grad_prev_bosonic_s0_11():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    one = solver.ados.next(zero, 0)
    op = solver._grad_prev(one, 0)
    assert op.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_grad_next_bosonic_s0_12():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = tuple((0 for _ in solver.ados.dims))
    op = solver._grad_next(zero, 0)
    assert op.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_rhs_structure_s0_13():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rhs = solver.rhs
    assert isinstance(rhs, QobjEvo)
    n = solver._sup_shape * solver._n_ados
    assert rhs.dims == [[n], [n]]

def test_heomsolver_prepare_state_dims_mismatch_s0_14():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(3, 0))
    with pytest.raises(ValueError):
        solver._prepare_state(rho0)

def test_heomsolver_prepare_state_ados_bad_shape_s0_15():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    arr = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError):
        solver._prepare_state(arr)

def test_heomsolver_prepare_state_bad_type_s0_16():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    with pytest.raises(TypeError):
        solver._prepare_state('bad')

def test_heomsolver_restore_state_s0_17():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    arr = np.zeros(n * n * n_ados, dtype=complex)
    arr[:n * n] = np.eye(n).ravel('F')
    from qutip.core import data as _data
    state = _data.create(arr)
    restored = solver._restore_state(state)
    assert isinstance(restored, HierarchyADOsState)
    np.testing.assert_allclose(restored.rho.full(), np.eye(n), atol=1e-12)

def test_heomsolver_run_store_ados_s0_18():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    solver.options['store_ados'] = True
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0, 0.3, 4)
    res = solver.run(rho0, tlist)
    assert len(res.ado_states) == 4
    assert isinstance(res.ado_states[0], HierarchyADOsState)

def test_heomsolver_initialize_stats_s0_19():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 1
    assert 'init ados time' in stats
    assert 'init superop cache time' in stats
    assert 'init rhs time' in stats

def test_hsolver_dl_construction_s0_20():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    assert solver.ados.max_depth == 2

def test_hsolver_dl_bnd_cut_approx_s0_21():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_heomsolver_environment_api_invalid_s0_22():
    solver = _make_heom_solver()
    with pytest.raises(ValueError):
        solver._to_bath((object(), sigmaz()))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s1(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s1(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolver_combine_bath_exponents_mismatch_s1_1():
    Q1 = sigmaz()
    Q2 = sigmax()
    bath1 = _make_bosonic_bath_s1(Q=Q1, Nk=1)
    bath2 = _make_bosonic_bath_s1(Q=Q2, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=[bath1, bath2], max_depth=1)
    exps = solver._combine_bath_exponents([bath1, bath2])
    assert len(exps) == len(bath1.exponents) + len(bath2.exponents)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s2(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s2(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_filter_level_only_s2_1():
    bath = _make_bosonic_bath_s2(Nk=2)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    labels0 = ados.filter(level=0)
    assert len(labels0) == 1
    assert all((sum(lbl) == 0 for lbl in labels0))
    labels1 = ados.filter(level=1)
    assert len(labels1) >= 1
    assert all((sum(lbl) == 1 for lbl in labels1))
    labels2 = ados.filter(level=2)
    assert all((sum(lbl) == 2 for lbl in labels2))

def test_hierarchy_ados_filter_mismatched_lengths_raises_s2_2():
    bath = _make_bosonic_bath_s2(Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])

def test_hierarchy_ados_filter_no_match_returns_empty_s2_3():
    bath = _make_bosonic_bath_s2(Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=['nonexistent_tag_xyz'])
    assert labels == []

def test_heomsolver_steady_state_heomsolve_wrapper_s2_4():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0, 1, 3)
    result = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(result, HEOMResult)
    assert len(result.states) == 3

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, sigmaz, sigmax, destroy, tensor, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s3(Q=None, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s3(max_depth=2, Nk=1):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def _combine_exponents(bath):
    solver = _make_heom_solver_s3(max_depth=1, Nk=1)
    return solver._combine_bath_exponents(bath)

def test_hierarchy_ados_filter_level_s3_1():
    """filter(level=...) returns only labels at that hierarchy depth."""
    bath = _make_bosonic_bath_s3(Nk=1)
    ados = HierarchyADOs(HEOMSolver._combine_bath_exponents(None, bath) if False else _combine_exponents(bath), max_depth=2)
    labels0 = ados.filter(level=0)
    assert labels0 == [(0, 0)]
    labels1 = ados.filter(level=1)
    assert len(labels1) == 2
    for lab in labels1:
        assert sum(lab) == 1
    labels2 = ados.filter(level=2)
    assert len(labels2) == 3
    for lab in labels2:
        assert sum(lab) == 2

def test_hierarchy_ados_filter_tags_s3_2():
    """filter(tags=...) matches the exponent tag attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(tags=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_dims_s3_3():
    """filter(dims=...) matches the exponent dim attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(dims=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_types_s3_4():
    """filter(types=...) matches the exponent type attribute."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels_r = ados.filter(types=['R'])
    assert len(labels_r) >= 1
    for lab in labels_r:
        assert sum(lab) == 1
    labels_i = ados.filter(types=['I'])
    for lab in labels_i:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_combined_s3_5():
    """filter with multiple parameters must all match."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    labels = ados.filter(tags=[None], dims=[None], types=[None])
    assert len(labels) == 2
    for lab in labels:
        assert sum(lab) == 1

def test_hierarchy_ados_filter_mismatched_lengths_raises_s3_6():
    """filter with mismatched parameter list lengths raises ValueError."""
    bath = _make_bosonic_bath_s3(Nk=1)
    exps = _combine_exponents(bath)
    ados = HierarchyADOs(exps, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s4(Q, ck_list, vk_list, types=None):
    """Build a BosonicBath with explicit exponents."""
    if types is None:
        types = ['R'] * len(ck_list)
    exps = []
    for ck, vk, t in zip(ck_list, vk_list, types):
        exps.append(BathExponent(t, Q=Q, ck=ck, vk=vk))
    return BosonicBath(Q, exps)

def _make_fermionic_bath(Q, ck_list, vk_list, types=None):
    if types is None:
        types = ['+'] * len(ck_list)
    exps = []
    for ck, vk, t in zip(ck_list, vk_list, types):
        exps.append(BathExponent(t, Q=Q, ck=ck, vk=vk))
    return FermionicBath(Q, exps)

def test_qsc_r1_hsolverdl_public_api_s4_1():
    """HSolverDL public API."""
    H = sigmaz() * 0.5
    solver = HSolverDL(H, coup_op=sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s5(H=None, Q=None, max_depth=2, **bath_kw):
    if H is None:
        H = sigmaz() * 0.5
    if Q is None:
        Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, **bath_kw)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def _make_fermionic_solver(odd_parity=False, max_depth=2):
    """Build a HEOMSolver with a fermionic bath."""
    Q = destroy(2)
    ck = 0.3 + 0.4j
    vk = 0.5 - 0.2j
    exp_plus = BathExponent('+', 2, Q=Q, ck=ck, vk=vk)
    exp_minus = BathExponent('-', 2, Q=Q, ck=ck, vk=vk)
    bath = FermionicBath(Q, [exp_plus, exp_minus])
    H = sigmaz() * 0.5
    return HEOMSolver(H, bath=bath, max_depth=max_depth, odd_parity=odd_parity)

def test_qsc_r2_extract_transpose_nontrivial_s5_1():
    """extract must return the transpose of the stored ADO slice, not identity.

    Use a non-symmetric complex ADO state so that .T is distinguishable from
    the identity / symmetric collapse.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    n_ados = len(ados.labels)
    n = d
    ado_state = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    rho_q = Qobj(rho, dims=[[2], [2]])
    state = HierarchyADOsState(rho_q, ados, ado_state)
    idx = 0
    extracted = state.extract(idx)
    expected = ado_state[idx, :].T
    np.testing.assert_allclose(extracted.full(), expected, rtol=1e-12, atol=1e-12)
    idx2 = min(1, n_ados - 1)
    extracted2 = state.extract(idx2)
    np.testing.assert_allclose(extracted2.full(), ado_state[idx2, :].T, rtol=1e-12, atol=1e-12)
    label = ados.labels[idx2]
    extracted3 = state.extract(label)
    np.testing.assert_allclose(extracted3.full(), ado_state[idx2, :].T, rtol=1e-12, atol=1e-12)

def test_qsc_r2_spreQdag_nontrivial_s5_2():
    """_spreQdag / _spostQdag must use op.dag(), not op itself.

    Use a non-Hermitian coupling operator so that Q != Q.dag().
    """
    Q = Qobj(np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex))
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    from qutip.core.superoperator import spre, spost
    Qdag = Q.dag()
    for k in range(solver._n_exponents):
        expected_spre = spre(Qdag).data.to_array()
        expected_spost = spost(Qdag).data.to_array()
        np.testing.assert_allclose(solver._spreQdag[k].to_array(), expected_spre, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(solver._spostQdag[k].to_array(), expected_spost, rtol=1e-12, atol=1e-12)
        assert not np.allclose(solver._spreQdag[k].to_array(), solver._spreQ[k].to_array())

def test_qsc_r2_solver_options_keys_exact_s5_3():
    """All solver_options keys must be present with exact documented values."""
    opts = HEOMSolver.solver_options
    assert opts['progress_bar'] == 'text'
    assert opts['progress_kwargs'] == {'chunk_size': 10}
    assert opts['store_final_state'] is False
    assert opts['store_states'] is None
    assert opts['normalize_output'] is False
    assert opts['method'] == 'adams'
    assert opts['store_ados'] is False
    assert opts['state_data_type'] == 'dense'

def test_qsc_r2_initialize_stats_keys_exact_s5_4():
    """_initialize_stats must populate all documented keys with exact values."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=3)
    stats = solver._initialize_stats()
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 3
    assert 'init time' in stats
    assert 'init ados time' in stats
    assert 'init superop cache time' in stats
    assert 'init rhs time' in stats
    base_init = stats['init time'] - (stats['init ados time'] + stats['init superop cache time'] + stats['init rhs time'])
    assert base_init >= 0.0
    assert stats['init ados time'] >= 0.0
    assert stats['init superop cache time'] >= 0.0
    assert stats['init rhs time'] >= 0.0

def test_qsc_r2_steady_state_hermitian_projection_s5_5():
    """steady_state must return a Hermitian density matrix with trace 1."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_ss, ado_ss = solver.steady_state(use_mkl=False)
    np.testing.assert_allclose(rho_ss.full(), rho_ss.full().conj().T, rtol=1e-08, atol=1e-10)
    assert abs(rho_ss.tr() - 1.0) < 1e-06
    evals = np.linalg.eigvalsh(rho_ss.full())
    assert np.min(evals) > -1e-08
    assert rho_ss.shape == (2, 2)
    assert isinstance(ado_ss, HierarchyADOsState)
    sys_ado = ado_ss.extract(0)
    np.testing.assert_allclose(sys_ado.full(), rho_ss.full(), rtol=1e-08, atol=1e-10)

def test_qsc_r2_steady_state_time_dependent_raises_s5_6():
    """steady_state must raise ValueError for time-dependent systems."""
    H = QobjEvo([[sigmaz() * 0.5, lambda t, args: 1.0 + 0.1 * t]])
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(ValueError, match='time-dependent'):
        solver.steady_state(use_mkl=False)

def test_qsc_r2_hierarchy_ados_idx_s5_7():
    """HierarchyADOs.idx must return the correct index for each label."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    for i, label in enumerate(ados.labels):
        assert ados.idx(label) == i
    for label in ados.labels:
        assert ados.labels[ados.idx(label)] == label
    with pytest.raises(KeyError):
        ados.idx((99, 99))

def test_qsc_r2_heomsolve_matches_solver_run_s5_8():
    """heomsolve must produce the same result as HEOMSolver.run."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    tlist = np.linspace(0, 0.1, 5)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    res1 = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res2 = solver.run(rho0, tlist)
    assert len(res1.states) == len(res2.states)
    for s1, s2 in zip(res1.states, res2.states):
        np.testing.assert_allclose(s1.full(), s2.full(), rtol=1e-08, atol=1e-10)

def test_qsc_r2_grad_next_bosonic_exact_s5_9():
    """_grad_next_bosonic must equal -1j * (spre - spost)."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    k = 0
    label = (0,) * len(solver.ados.dims)
    op = solver._grad_next_bosonic(label, k)
    arr = op.to_array()
    from qutip.core.superoperator import spre, spost
    ref = (spre(Q).data.to_array() - spost(Q).data.to_array()) * -1j
    np.testing.assert_allclose(arr, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_grad_n_exact_s5_10():
    """_grad_n must equal -sum(he_n[i] * vk[i]) * identity."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    label = (1,) * len(solver.ados.dims)
    op = solver._grad_n(label)
    arr = op.to_array()
    vk = solver.ados.vk
    vk_sum = sum((label[i] * vk[i] for i in range(len(vk))))
    n = solver._sup_shape
    ref = np.eye(n, dtype=complex) * -vk_sum
    np.testing.assert_allclose(arr, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_prepare_restore_roundtrip_s5_11():
    """_prepare_state followed by _restore_state must recover the input."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    prepared = solver._prepare_state(rho_q)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), rho, rtol=1e-10, atol=1e-12)

def test_qsc_r2_prepare_state_wrong_dims_raises_s5_12():
    """_prepare_state must raise ValueError for mismatched dims."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_bad = Qobj(np.eye(3) / 3.0, dims=[[3], [3]])
    with pytest.raises(ValueError, match='dims'):
        solver._prepare_state(rho_bad)

def test_qsc_r2_combine_bath_exponents_mismatch_raises_s5_13():
    """_combine_bath_exponents must raise for mismatched Q dims."""
    Q1 = sigmax()
    Q2 = tensor(sigmax(), identity(2))
    bath1 = _make_bosonic_bath_s5(Q1, Nk=1)
    bath2 = _make_bosonic_bath_s5(Q2, Nk=1)
    H = sigmaz() * 0.5
    with pytest.raises(ValueError, match='dimensions'):
        HEOMSolver(H, bath=[bath1, bath2], max_depth=2)

def test_qsc_r2_to_bath_invalid_raises_s5_14():
    """_to_bath must raise ValueError for invalid bath specs."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(ValueError, match='Environments must be passed'):
        solver._to_bath('not a bath')

def test_qsc_r2_hsolverdl_run_s5_15():
    """HSolverDL must construct and run, producing a valid density matrix."""
    H = sigmaz() * 0.5
    Q = sigmax()
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    solver = HSolverDL(H, Q, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    np.testing.assert_allclose(final.full(), final.full().conj().T, rtol=1e-08, atol=1e-10)

def test_qsc_r2_gather_heom_rhs_block_structure_s5_16():
    """_GatherHEOMRHS.gather must produce a CSR with correct block layout."""
    from qutip.solver.heom.bofin_solvers import _GatherHEOMRHS
    from qutip.core import data as _data
    block = 2
    nhe = 3
    f_idx = lambda x: x
    gather = _GatherHEOMRHS(f_idx, block=block, nhe=nhe)
    op = _data.identity(block, dtype='csr')
    gather.add_op(0, 0, op)
    gather.add_op(1, 2, op)
    result = gather.gather()
    assert isinstance(result, _data.CSR)
    arr = result.to_array()
    assert arr.shape == (block * nhe, block * nhe)
    np.testing.assert_allclose(arr[:block, :block], np.eye(block), atol=1e-12)
    np.testing.assert_allclose(arr[block:2 * block, 2 * block:3 * block], np.eye(block), atol=1e-12)
    np.testing.assert_allclose(arr[:block, block:2 * block], 0.0, atol=1e-12)

def test_qsc_r2_hierarchy_ados_next_prev_exps_s5_17():
    """next/prev/exps must obey their documented contracts."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label = (0,) * len(ados.dims)
    nxt = ados.next(label, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert ados.prev(label, 0) is None
    assert ados.exps(label) == ()
    exps = ados.exps(nxt)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]
    deep = (ados.max_depth,) + (0,) * (len(ados.dims) - 1)
    assert ados.next(deep, 0) is None

def test_qsc_r2_hierarchy_ados_filter_s5_18():
    """filter must return labels matching the requested level."""
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    all_labels = ados.filter()
    assert all_labels == ados.labels
    level0 = ados.filter(level=0)
    assert all((sum(l) == 0 for l in level0))
    assert (0,) * len(ados.dims) in level0
    level1 = ados.filter(level=1)
    assert all((sum(l) == 1 for l in level1))
    with pytest.raises(ValueError, match='same length'):
        ados.filter(tags=[None], dims=[None, None])
    with pytest.raises(ValueError, match='maximum depth'):
        ados.filter(tags=[None, None, None])

def test_qsc_r2_e_op_func_types_s5_19():
    """_e_op_func must accept Qobj, QobjEvo, callable; reject others."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s5(Q, Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res = solver.run(Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)), np.linspace(0, 0.05, 3))
    f_qobj = res._e_op_func(sigmaz())
    assert callable(f_qobj)
    f_evo = res._e_op_func(QobjEvo(sigmaz()))
    assert callable(f_evo)
    f_call = res._e_op_func(lambda t, ado: 1.0)
    assert f_call(0.0, None) == 1.0
    with pytest.raises(TypeError, match='unsupported type'):
        res._e_op_func(42)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s6(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_fermionic_solver_s6(odd_parity=False, max_depth=2):
    """Build a HEOMSolver with a fermionic bath.

    BathExponent of type '+'/'-' requires sigma_bar_k_offset pointing to the
    paired exponent.  We use a two-exponent bath: index 0 is '+', index 1 is
    '-', so the offsets are +1 and -1 respectively.
    """
    Q = destroy(2)
    ck = 0.3 + 0.4j
    vk = 0.5 - 0.2j
    exp_plus = BathExponent('+', 2, Q=Q, ck=ck, vk=vk, sigma_bar_k_offset=1)
    exp_minus = BathExponent('-', 2, Q=Q, ck=ck, vk=vk, sigma_bar_k_offset=-1)
    bath = FermionicBath(Q, [exp_plus, exp_minus])
    H = sigmaz() * 0.5
    return HEOMSolver(H, bath=bath, max_depth=max_depth, odd_parity=odd_parity)

def test_qsc_r2_solver_options_used_in_run_s6_1():
    """Exercise each solver option through the public run API."""
    H = sigmaz() * 0.5
    Q = sigmax()
    bath = _make_bosonic_bath_s6(Q, Nk=1)
    tlist = np.linspace(0, 0.1, 5)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    options = {'progress_bar': False, 'progress_kwargs': {'chunk_size': 2}, 'store_final_state': True, 'store_states': True, 'normalize_output': False, 'method': 'adams', 'store_ados': True, 'state_data_type': 'dense'}
    solver = HEOMSolver(H, bath=bath, max_depth=2, options=options)
    res = solver.run(rho0, tlist)
    assert res.options['store_final_state'] is True
    assert res.options['store_states'] is True
    assert res.options['store_ados'] is True
    assert res.options['method'] == 'adams'
    assert res.options['state_data_type'] == 'dense'
    assert res.options['normalize_output'] is False
    assert res.options['progress_bar'] is False
    assert res.options['progress_kwargs'] == {'chunk_size': 2}
    assert len(res.states) == len(tlist)
    assert res.final_state is not None
    assert len(res.ado_states) == len(tlist)
    assert res.final_ado_state is not None

def test_qsc_r2_grad_prev_bosonic_type_I_s6_2():
    """_grad_prev_bosonic for type I must use the +1j factor (L800)."""
    Q = sigmax()
    ck_imag = [0.3 + 0.4j]
    vk_imag = [0.5 - 0.2j]
    bath = BosonicBath(Q, [], [], ck_imag, vk_imag)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    k = 0
    assert solver.ados.exponents[k].type == BathExponent.types.I
    label = [0] * len(solver.ados.dims)
    label[k] = 1
    label = tuple(label)
    op = solver._grad_prev_bosonic(label, k)
    arr = op.to_array()
    from qutip.core.superoperator import spre, spost
    ck = solver.ados.ck[k]
    ref = (spre(Q).data.to_array() + spost(Q).data.to_array()) * (-1j * label[k] * 1j * ck)
    np.testing.assert_allclose(arr, ref, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(arr.imag)) > 1e-06

def test_qsc_r2_grad_prev_bosonic_type_RI_s6_3():
    """_grad_prev_bosonic for type RI must combine both terms."""
    Q = sigmax()
    ck_real = [0.3 + 0.4j]
    vk_real = [0.5 - 0.2j]
    ck_imag = [-0.2 + 0.1j]
    vk_imag = [0.5 - 0.2j]
    bath = BosonicBath(Q, ck_real, vk_real, ck_imag, vk_imag)
    H = sigmaz() * 0.5
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    k = 0
    assert solver.ados.exponents[k].type == BathExponent.types.RI
    label = [0] * len(solver.ados.dims)
    label[k] = 1
    label = tuple(label)
    op = solver._grad_prev_bosonic(label, k)
    arr = op.to_array()
    from qutip.core.superoperator import spre, spost
    ck = solver.ados.ck[k]
    ck2 = solver.ados.ck2[k]
    term1 = (spre(Q).data.to_array() - spost(Q).data.to_array()) * (label[k] * -1j * ck)
    term2 = (spre(Q).data.to_array() + spost(Q).data.to_array()) * (label[k] * ck2)
    ref = term1 + term2
    np.testing.assert_allclose(arr, ref, rtol=1e-10, atol=1e-12)
