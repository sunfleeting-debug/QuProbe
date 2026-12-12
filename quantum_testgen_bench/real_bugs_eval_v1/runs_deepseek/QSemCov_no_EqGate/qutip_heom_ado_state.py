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

def _make_bosonic_bath_s4(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def test_qsc_r1_extract_transpose_non_symmetric_s4_1():
    """L386: extract must transpose the ADO slice. Use a non-symmetric
    ADO state so .T strictly changes the matrix."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(42)
    ado_state = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    rho = Qobj(np.eye(n) / n, dims=solver._sys_dims)
    hs = HierarchyADOsState(rho, solver.ados, ado_state)
    for idx in range(n_ados):
        extracted = hs.extract(idx)
        expected = ado_state[idx, :].T
        np.testing.assert_allclose(extracted.full(), expected, rtol=1e-12, atol=1e-12)
        assert not np.allclose(ado_state[idx], ado_state[idx].T)

def test_qsc_r1_extract_by_label_matches_index_s4_2():
    """extract by label must equal extract by index."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(7)
    ado_state = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    rho = Qobj(np.eye(n) / n, dims=solver._sys_dims)
    hs = HierarchyADOsState(rho, solver.ados, ado_state)
    for i, label in enumerate(solver.ados.labels):
        a = hs.extract(i)
        b = hs.extract(label)
        np.testing.assert_allclose(a.full(), b.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_spreQdag_uses_adjoint_non_hermitian_s4_3():
    """L685/L686: _spreQdag/_spostQdag must use op.dag(), not op.
    Use a non-Hermitian coupling operator so dag != op."""
    Q = destroy(2)
    assert not (Q - Q.dag()).norm() < 1e-12
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    from qutip.core.superoperator import spre, spost
    for k, exp in enumerate(solver.ados.exponents):
        Qk = exp.Q
        ref_spre_dag = spre(Qk.dag()).data.to_array()
        ref_spost_dag = spost(Qk.dag()).data.to_array()
        got_spre_dag = solver._spreQdag[k].to_array()
        got_spost_dag = solver._spostQdag[k].to_array()
        np.testing.assert_allclose(got_spre_dag, ref_spre_dag, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(got_spost_dag, ref_spost_dag, rtol=1e-10, atol=1e-12)
        ref_spre = spre(Qk).data.to_array()
        assert not np.allclose(got_spre_dag, ref_spre)

def test_qsc_r1_spreQdag_complex_phase_operator_s4_4():
    """Use a complex-phase non-Hermitian operator to distinguish dag."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q = Qobj(A)
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    from qutip.core.superoperator import spre, spost
    for k, exp in enumerate(solver.ados.exponents):
        Qk = exp.Q
        np.testing.assert_allclose(solver._spreQdag[k].to_array(), spre(Qk.dag()).data.to_array(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(solver._spostQdag[k].to_array(), spost(Qk.dag()).data.to_array(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_solver_options_keys_present_s4_5():
    """L632: all solver_options keys must be present with documented defaults."""
    opts = HEOMSolver.solver_options
    expected = {'progress_bar': 'text', 'progress_kwargs': {'chunk_size': 10}, 'store_final_state': False, 'store_states': None, 'normalize_output': False, 'method': 'adams', 'store_ados': False, 'state_data_type': 'dense'}
    for key, val in expected.items():
        assert key in opts, f'missing solver option {key}'
        assert opts[key] == val, f'option {key} default mismatch'

def test_qsc_r1_solver_options_exercised_s4_6():
    """Exercise each solver option through the public API."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    options = {'progress_bar': None, 'progress_kwargs': {'chunk_size': 5}, 'store_final_state': True, 'store_states': True, 'normalize_output': False, 'method': 'adams', 'store_ados': True, 'state_data_type': 'dense'}
    solver = HEOMSolver(H, bath=bath, max_depth=2, options=options)
    res = solver.run(rho0, tlist)
    assert res.final_state is not None
    assert len(res.states) == len(tlist)
    assert len(res.ado_states) == len(tlist)
    assert res.final_ado_state is not None
    assert abs(res.states[-1].tr() - 1.0) < 1e-06

def test_qsc_r1_solver_options_normalize_output_s4_7():
    """normalize_output=True must renormalize the state."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    options = {'normalize_output': True, 'store_states': True}
    solver = HEOMSolver(H, bath=bath, max_depth=2, options=options)
    res = solver.run(rho0, tlist)
    for st in res.states:
        assert abs(st.tr() - 1.0) < 1e-06

def test_qsc_r1_initialize_stats_keys_s4_8():
    """L711: stats must contain all documented keys with correct semantics."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    solver = HEOMSolver(H, bath=bath, max_depth=3)
    stats = solver._initialize_stats()
    for key in ['init time', 'init ados time', 'init superop cache time', 'init rhs time', 'solver', 'max_depth']:
        assert key in stats, f'missing stats key {key}'
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 3
    sub_sum = stats['init ados time'] + stats['init superop cache time'] + stats['init rhs time']
    assert stats['init time'] >= sub_sum - 1e-09
    for key in ['init ados time', 'init superop cache time', 'init rhs time']:
        assert stats[key] >= 0.0

def test_qsc_r1_steady_state_hermitian_output_s4_9():
    """L1047: steady_state must symmetrize via adjoint. Output must be
    Hermitian even if raw solution has small imaginary asymmetry."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ss, ss_ados = solver.steady_state(use_mkl=False)
    np.testing.assert_allclose(ss.full(), ss.full().conj().T, rtol=1e-08, atol=1e-10)
    assert abs(ss.tr() - 1.0) < 1e-06
    assert isinstance(ss_ados, HierarchyADOsState)
    root = ss_ados.extract(0)
    np.testing.assert_allclose(root.full(), ss.full(), rtol=1e-08, atol=1e-10)

def test_qsc_r1_steady_state_complex_hamiltonian_s4_10():
    """steady_state with a complex non-Hermitian coupling operator."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q = Qobj(A)
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.3 * sigmax() + 0.2 * sigmay())
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ss, _ = solver.steady_state(use_mkl=False)
    np.testing.assert_allclose(ss.full(), ss.full().conj().T, rtol=1e-07, atol=1e-09)
    assert abs(ss.tr() - 1.0) < 1e-05

def test_qsc_r1_hierarchy_ados_idx_s4_11():
    """idx lookup must match labels list."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    ados = solver.ados
    for i, label in enumerate(ados.labels):
        assert ados.idx(label) == i

def test_qsc_r1_heom_result_e_op_qobj_s4_12():
    """_e_op_func with Qobj returns trace of rho*e_op."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res = solver.run(rho0, tlist, e_ops=[sigmaz()])
    assert len(res.expect) == 1
    for v in res.expect[0]:
        assert abs(np.imag(v)) < 1e-08
        assert -1.0 - 1e-06 <= np.real(v) <= 1.0 + 1e-06

def test_qsc_r1_heom_result_e_op_callable_s4_13():
    """_e_op_func with callable."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res = solver.run(rho0, tlist, e_ops=[lambda t, ado: ado.rho.tr()])
    for v in res.expect[0]:
        assert abs(v - 1.0) < 1e-06

def test_qsc_r1_prepare_restore_state_roundtrip_s4_14():
    """_prepare_state then _restore_state must recover the input rho."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rng = np.random.default_rng(5)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T), dims=[[2], [2]])
    prepared = solver._prepare_state(rho)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), rho.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_prepare_state_wrong_dims_raises_s4_15():
    """_prepare_state with wrong dims raises ValueError."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    rho_bad = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(ValueError):
        solver._prepare_state(rho_bad)

def test_qsc_r1_prepare_state_ado_array_s4_16():
    """_prepare_state with a numpy array of correct hierarchy shape."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    n = solver._sys_shape
    n_ados = solver._n_ados
    arr = np.zeros((n_ados, n, n), dtype=complex)
    arr[0] = np.eye(n) / n
    prepared = solver._prepare_state(arr)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), np.eye(n) / n, rtol=1e-10, atol=1e-12)

def test_qsc_r1_prepare_state_ado_wrong_shape_raises_s4_17():
    """_prepare_state with wrong hierarchy shape raises ValueError."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    arr = np.zeros((3, 3, 3), dtype=complex)
    with pytest.raises(ValueError):
        solver._prepare_state(arr)

def test_qsc_r1_to_bath_invalid_raises_s4_18():
    """_to_bath with invalid spec raises ValueError."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(Qobj(0 * sigmaz()), bath=bath, max_depth=2)
    with pytest.raises(ValueError):
        solver._to_bath('not a bath')

def test_qsc_r1_heomsolve_runs_s4_19():
    """heomsolve must run and return a HEOMResult."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(res, HEOMResult)
    assert len(res.states) == len(tlist)

def test_qsc_r1_hsolverdl_runs_s4_20():
    """HSolverDL must run and produce a physical result."""
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    assert abs(res.states[-1].tr() - 1.0) < 1e-05

def test_qsc_r1_hsolverdl_bnd_cut_approx_s4_21():
    """HSolverDL with bnd_cut_approx=True must run."""
    H = Qobj(0.5 * sigmax())
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)

def test_qsc_r1_gather_heom_rhs_s4_22():
    """_GatherHEOMRHS.gather must build a block matrix."""
    from qutip.solver.heom.bofin_solvers import _GatherHEOMRHS
    from qutip.core import data as _data
    block = 2
    nhe = 2
    f_idx = {0: 0, 1: 1}
    gather = _GatherHEOMRHS(f_idx.__getitem__, block=block, nhe=nhe)
    op = _data.identity(block, dtype='csr')
    gather.add_op(0, 0, op)
    gather.add_op(1, 1, op)
    result = gather.gather()
    assert result.shape == (block * nhe, block * nhe)
    arr = result.to_array()
    np.testing.assert_allclose(arr[:block, :block], np.eye(block), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(arr[block:, block:], np.eye(block), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(arr[:block, block:], np.zeros((block, block)), rtol=1e-12, atol=1e-12)

def test_qsc_r1_heomsolver_invalid_H_raises_s4_23():
    """HEOMSolver with non-Qobj H raises TypeError."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    with pytest.raises(TypeError):
        HEOMSolver('not a Qobj', bath=bath, max_depth=2)

def test_qsc_r1_heomsolver_liouvillian_input_s4_24():
    """HEOMSolver accepts a Liouvillian (superoperator) input."""
    from qutip.core.superoperator import liouvillian
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    L = liouvillian(Qobj(0.5 * sigmax()))
    solver = HEOMSolver(L, bath=bath, max_depth=2)
    assert solver.L_sys.shape[0] == 4

def test_qsc_r1_heomsolver_time_dependent_H_s4_25():
    """HEOMSolver with time-dependent H (QobjEvo)."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = QobjEvo([[sigmax(), lambda t: 0.5 * np.cos(t)]])
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho0 = Qobj([[1, 0], [0, 0]], dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 5)
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)

def test_qsc_r1_steady_state_time_dependent_raises_s4_26():
    """steady_state on time-dependent system raises ValueError."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    H = QobjEvo([[sigmax(), lambda t: 0.5 * np.cos(t)]])
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(ValueError):
        solver.steady_state(use_mkl=False)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def test_qsc_heomsolver_options_keys_exercised_s5_1():
    """Exercise every option key listed in TDS-UNEXERCISED-KEYS at L632 and
    assert exact semantics of the resulting solver state."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1)
    H = Qobj(0.5 * sigmaz())
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    options = {'progress_bar': False, 'progress_kwargs': {'chunk_size': 5}, 'store_final_state': True, 'store_states': True, 'normalize_output': False, 'method': 'bdf', 'store_ados': True, 'state_data_type': 'dense'}
    solver = HEOMSolver(H, bath, max_depth=2, options=options)
    assert solver.options['progress_bar'] is False
    assert solver.options['progress_kwargs'] == {'chunk_size': 5}
    assert solver.options['store_final_state'] is True
    assert solver.options['store_states'] is True
    assert solver.options['normalize_output'] is False
    assert solver.options['method'] == 'bdf'
    assert solver.options['store_ados'] is True
    assert solver.options['state_data_type'] == 'dense'
    tlist = np.linspace(0.0, 0.05, 3)
    result = solver.run(rho0, tlist)
    assert isinstance(result, HEOMResult)
    assert result.states is not None
    assert len(result.states) == len(tlist)
    assert result.final_state is not None
    assert result.ado_states is not None
    tr = result.states[-1].tr()
    np.testing.assert_allclose(tr, 1.0, rtol=1e-06, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s6(combine=True, Nk=2):
    Q = sigmaz()
    bath = DrudeLorentzBath(Q=Q, lam=0.1, gamma=0.5, T=0.2, Nk=Nk, combine=combine)
    return bath

def _make_fermionic_bath():
    """Fermionic bath with both '+' and '-' exponent types."""
    Q = destroy(2)
    ck_plus = 0.3 + 0.2j
    ck_minus = 0.25 - 0.15j
    exp_plus = BathExponent('plus', Q=Q, ck=ck_plus, vk=0.5, fermionic=True)
    exp_minus = BathExponent('minus', Q=Q, ck=ck_minus, vk=0.7, fermionic=True)
    exp_plus.sigma_bar_k_offset = 1
    exp_minus.sigma_bar_k_offset = -1
    bath = FermionicBath(Q, [exp_plus, exp_minus])
    return bath

def test_qsc_r2_initialize_stats_all_keys_s6_1():
    """Exercise every key added by HEOMSolver._initialize_stats."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    stats = solver._initialize_stats()
    for key in ['init time', 'init ados time', 'init superop cache time', 'init rhs time', 'solver', 'max_depth']:
        assert key in stats, f'missing stats key {key}'
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 2
    expected_init = stats['init ados time'] + stats['init superop cache time'] + stats['init rhs time']
    assert stats['init time'] >= expected_init - 1e-12
    for key in ['init ados time', 'init superop cache time', 'init rhs time']:
        assert isinstance(stats[key], float)
        assert stats[key] >= 0.0

def test_qsc_r2_initialize_stats_max_depth_reflects_solver_s6_2():
    """max_depth in stats must equal the solver's ados.max_depth."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    for depth in (1, 2, 3):
        solver = HEOMSolver(H, bath=bath, max_depth=depth)
        stats = solver._initialize_stats()
        assert stats['max_depth'] == depth
        assert stats['max_depth'] == solver.ados.max_depth

def test_qsc_r2_final_ado_state_from_ado_states_list_s6_3():
    """final_ado_state falls back to ado_states[-1] (L426)."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    solver = HEOMSolver(H, bath=bath, max_depth=2, options={'store_ados': True, 'store_final_state': False})
    res = solver.run(rho0, tlist)
    assert res._final_ado_state is None
    assert len(res.ado_states) > 0
    fas = res.final_ado_state
    assert fas is res.ado_states[-1]

def test_qsc_r2_final_ado_state_none_when_no_ados_s6_4():
    """final_ado_state returns None when nothing stored (L426)."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    solver = HEOMSolver(H, bath=bath, max_depth=2, options={'store_ados': False, 'store_final_state': False})
    res = solver.run(rho0, tlist)
    assert res._final_ado_state is None
    assert res.ado_states == []
    assert res.final_ado_state is None

def test_qsc_r2_heomsolve_matches_solver_run_s6_5():
    """heomsolve must match HEOMSolver.run on the same input."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    tlist = np.linspace(0, 0.1, 5)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    res1 = heomsolve(H, bath, 2, rho0, tlist)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    res2 = solver.run(rho0, tlist)
    np.testing.assert_allclose(res1.final_state.full(), res2.final_state.full(), rtol=1e-08, atol=1e-10)

def test_qsc_r2_prepare_restore_state_roundtrip_s6_6():
    """_prepare_state then _restore_state recovers the original rho."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho)
    prepared = solver._prepare_state(rho_q)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), rho, rtol=1e-10, atol=1e-12)

def test_qsc_r2_prepare_state_wrong_dims_raises_s6_7():
    """_prepare_state raises for mismatched dims."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    rho_bad = Qobj(np.eye(3) / 3.0)
    with pytest.raises(ValueError, match='dims'):
        solver._prepare_state(rho_bad)

def test_qsc_r2_prepare_state_ado_array_roundtrip_s6_8():
    """_prepare_state accepts a full ADO array and round-trips."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(7)
    ado_arr = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    prepared = solver._prepare_state(ado_arr)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored._ado_state, ado_arr, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_bath_invalid_spec_raises_s6_9():
    """_to_bath raises for invalid bath specs."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s6()
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    with pytest.raises(ValueError, match='Environments must be passed'):
        solver._to_bath('not a bath')

def test_qsc_r2_heomsolver_invalid_H_raises_s6_10():
    """HEOMSolver raises TypeError for non-Qobj H."""
    bath = _make_bosonic_bath_s6()
    with pytest.raises(TypeError, match='must be a Qobj or QobjEvo'):
        HEOMSolver('not a Qobj', bath=bath, max_depth=2)

def test_qsc_r2_hsolverdl_basic_s6_11():
    """HSolverDL constructs and runs, storing its parameters."""
    H = sigmaz() * 0.5
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=0.2, N_cut=2, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 0.2
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    res = solver.run(rho0, tlist)
    np.testing.assert_allclose(res.final_state.tr(), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hsolverdl_bnd_cut_approx_s6_12():
    """HSolverDL with bnd_cut_approx=True adds the terminator."""
    H = sigmaz() * 0.5
    solver = HSolverDL(H, sigmaz(), coup_strength=0.1, temperature=0.2, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    res = solver.run(rho0, tlist)
    np.testing.assert_allclose(res.final_state.tr(), 1.0, rtol=1e-06, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, tensor
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s7(combine=True, Nk=2):
    Q = sigmaz()
    bath = DrudeLorentzBath(Q=Q, lam=0.1, gamma=0.5, T=0.2, Nk=Nk, combine=combine)
    return bath

def _make_fermionic_bath_s7():
    """Fermionic bath with both '+' and '-' exponent types.

    BathExponent signature: BathExponent(type, dim, Q, ck, vk, ...).
    Fermionic-ness is derived from type being '+' or '-'.
    """
    Q = destroy(2)
    ck_plus = 0.3 + 0.2j
    ck_minus = 0.25 - 0.15j
    exp_plus = BathExponent('+', 2, Q=Q, ck=ck_plus, vk=0.5)
    exp_minus = BathExponent('-', 2, Q=Q, ck=ck_minus, vk=0.7)
    exp_plus.sigma_bar_k_offset = 1
    exp_minus.sigma_bar_k_offset = -1
    bath = FermionicBath(Q, [exp_plus, exp_minus])
    return bath

def test_qsc_r2_solver_options_all_keys_exercised_s7_1():
    """Exercise every key in HEOMSolver.solver_options via public API."""
    opts = HEOMSolver.solver_options
    assert opts['progress_bar'] == 'text'
    assert opts['progress_kwargs'] == {'chunk_size': 10}
    assert opts['store_final_state'] is False
    assert opts['store_states'] is None
    assert opts['normalize_output'] is False
    assert opts['method'] == 'adams'
    assert opts['store_ados'] is False
    assert opts['state_data_type'] == 'dense'
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s7()
    tlist = np.linspace(0, 0.1, 5)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    options = {'progress_bar': None, 'progress_kwargs': {'chunk_size': 5}, 'store_final_state': True, 'store_states': True, 'normalize_output': True, 'method': 'bdf', 'store_ados': True, 'state_data_type': 'dense'}
    solver = HEOMSolver(H, bath=bath, max_depth=2, options=options)
    assert solver.options['progress_bar'] == 'text'
    assert solver.options['progress_kwargs'] == {'chunk_size': 5}
    assert solver.options['store_final_state'] is True
    assert solver.options['store_states'] is True
    assert solver.options['normalize_output'] is True
    assert solver.options['method'] == 'bdf'
    assert solver.options['store_ados'] is True
    assert solver.options['state_data_type'] == 'dense'
    res = solver.run(rho0, tlist)
    assert res.final_state is not None
    assert len(res.states) == len(tlist)
    assert len(res.ado_states) == len(tlist)
    np.testing.assert_allclose(res.final_state.tr(), 1.0, rtol=1e-06, atol=1e-08)
    assert isinstance(res.final_state, Qobj)

def test_qsc_r2_solver_options_defaults_via_run_s7_2():
    """Default options path: store_states=None means store states."""
    H = sigmaz() * 0.5
    bath = _make_bosonic_bath_s7()
    tlist = np.linspace(0, 0.1, 4)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    assert solver.options['store_states'] is None
    assert solver.options['store_ados'] is False
    res = solver.run(rho0, tlist)
    assert len(res.states) == len(tlist)
    assert res.ado_states == []
    assert res.final_ado_state is None
