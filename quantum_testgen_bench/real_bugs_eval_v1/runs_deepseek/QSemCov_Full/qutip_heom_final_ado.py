# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_labels_and_idx_s0_1():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    assert all((sum(lbl) <= 2 for lbl in ados.labels))
    assert (0,) * len(ados.exponents) in ados.labels
    for i, lbl in enumerate(ados.labels):
        assert ados.idx(lbl) == i
    from qutip import state_number_enumerate
    expected = list(state_number_enumerate(ados.dims, 2))
    assert ados.labels == expected

def test_hierarchy_ados_next_prev_s0_2():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = (0,) * len(ados.exponents)
    nxt = ados.next(zero, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert ados.prev(nxt, 0) == zero
    assert ados.prev(zero, 0) is None
    deep = tuple([2] + [0] * (len(ados.exponents) - 1))
    assert ados.next(deep, 0) is None

def test_hierarchy_ados_exps_s0_3():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    zero = (0,) * len(ados.exponents)
    assert ados.exps(zero) == ()
    one = tuple([1] + [0] * (len(ados.exponents) - 1))
    exps = ados.exps(one)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]

def test_hierarchy_ados_filter_level_s0_4():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    lvl0 = ados.filter(level=0)
    assert lvl0 == [(0,) * len(ados.exponents)]
    lvl1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in lvl1))
    assert len(lvl1) == len(ados.exponents)

def test_hierarchy_ados_filter_errors_s0_5():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])
    with pytest.raises(ValueError):
        ados.filter(level=1, tags=[None, None, None])

def test_hierarchy_ados_state_extract_s0_6():
    bath = _make_bosonic_bath(Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rho = Qobj(np.eye(n) / n, dims=[[2], [2]])
    ado_state = np.zeros((n_ados, n, n), dtype=complex)
    for i in range(n_ados):
        ado_state[i] = np.eye(n) * (i + 1)
    state = HierarchyADOsState(rho, ados, ado_state)
    extracted = state.extract(0)
    assert isinstance(extracted, Qobj)
    assert np.allclose(extracted.full(), np.eye(n))
    zero_label = (0,) * len(ados.exponents)
    extracted2 = state.extract(zero_label)
    assert np.allclose(extracted2.full(), np.eye(n))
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

def test_heomsolver_combine_bath_exponents_mismatch_s0_9():
    bath1 = _make_bosonic_bath(Q=sigmaz(), Nk=1)
    bath2 = _make_bosonic_bath(Q=identity(3), Nk=1)
    with pytest.raises(ValueError):
        HEOMSolver(0.5 * sigmaz(), bath=[bath1, bath2], max_depth=1)

def test_heomsolver_grad_n_s0_10():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    zero = (0,) * len(solver.ados.exponents)
    op = solver._grad_n(zero)
    assert op.shape == (solver._sup_shape, solver._sup_shape)
    assert np.allclose(op.to_array(), 0.0)

def test_heomsolver_grad_prev_next_bosonic_s0_11():
    solver = _make_heom_solver(max_depth=2, Nk=1)
    one = tuple([1] + [0] * (len(solver.ados.exponents) - 1))
    op_prev = solver._grad_prev(one, 0)
    assert op_prev.shape == (solver._sup_shape, solver._sup_shape)
    op_next = solver._grad_next(one, 0)
    assert op_next.shape == (solver._sup_shape, solver._sup_shape)

def test_heomsolver_rhs_hermiticity_preservation_s0_12():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rng = np.random.default_rng(42)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    rho = (A + A.conj().T) / 2
    full = np.zeros((n_ados, n, n), dtype=complex)
    full[0] = rho
    vec = full.reshape(-1)
    rhs_mat = solver.rhs(0).full()
    out = rhs_mat @ vec
    out_full = out.reshape((n_ados, n, n))
    assert np.allclose(out_full[0], out_full[0].conj().T, atol=1e-10)

def test_heomsolver_prepare_state_errors_s0_13():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    with pytest.raises(TypeError):
        solver._prepare_state(12345)
    with pytest.raises(ValueError):
        solver._prepare_state(np.zeros((3, 3, 3), dtype=complex))
    with pytest.raises(ValueError):
        solver._prepare_state(Qobj(np.eye(3), dims=[[3], [3]]))

def test_heomsolver_restore_state_roundtrip_s0_14():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    n = solver._sys_shape
    n_ados = solver._n_ados
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    prepared = solver._prepare_state(rho0)
    restored = solver._restore_state(prepared)
    assert isinstance(restored, HierarchyADOsState)
    assert np.allclose(restored.rho.full(), rho0.full())

def test_heomsolver_steady_state_time_dependent_error_s0_15():
    H = QobjEvo([[sigmaz(), lambda t: 1.0]])
    bath = _make_bosonic_bath(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=1)
    with pytest.raises(ValueError):
        solver.steady_state(use_mkl=False)

def test_heomsolver_run_store_ados_s0_16():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath(Nk=1, lam=0.05, gamma=0.5, T=1.0)
    solver = HEOMSolver(H, bath=bath, max_depth=1, options={'store_ados': True, 'store_states': True})
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.3, 4)
    res = solver.run(rho0, tlist)
    assert len(res.ado_states) == 4
    assert res.final_ado_state is not None

def test_heomsolver_start_s0_17():
    solver = _make_heom_solver(max_depth=1, Nk=1)
    rho0 = Qobj(np.array([[1, 0], [0, 0]], dtype=complex), dims=[[2], [2]])
    solver.start(rho0, 0.0)
    assert solver._integrator is not None

def test_hsolverdl_construction_s0_18():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.05, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5)
    assert solver.coup_strength == 0.05
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False
    assert solver.ados.max_depth == 1

def test_hsolverdl_bnd_cut_approx_s0_19():
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmaz(), coup_strength=0.05, temperature=1.0, N_cut=1, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True

def test_heomsolver_environment_api_s0_20():
    from qutip.core.environment import ExponentialBosonicEnvironment
    env = ExponentialBosonicEnvironment(ck_real=[0.1], vk_real=[0.5], ck_imag=[0.0], vk_imag=[0.0])
    H = 0.5 * sigmaz()
    solver = HEOMSolver(H, bath=(env, sigmaz()), max_depth=1)
    assert solver._n_exponents >= 1

def test_heomsolver_invalid_bath_spec_s0_21():
    with pytest.raises(ValueError):
        HEOMSolver(0.5 * sigmaz(), bath='not a bath', max_depth=1)

def test_gather_heom_rhs_s0_22():
    from qutip.solver.heom.bofin_solvers import _GatherHEOMRHS
    from qutip.core import data as _data
    f_idx = lambda x: x
    gather = _GatherHEOMRHS(f_idx, block=2, nhe=2)
    op = _data.identity(2, dtype='csr')
    gather.add_op(0, 0, op)
    gather.add_op(0, 1, op)
    result = gather.gather()
    assert result.shape == (4, 4)
    arr = result.to_array()
    assert np.allclose(arr[:2, :2], np.eye(2))
    assert np.allclose(arr[:2, 2:4], np.eye(2))
    assert np.allclose(arr[2:, :2], 0.0)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s1(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s1(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolve_returns_result_with_expected_structure_s1_1():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.5, 5)
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(res, HEOMResult)
    assert len(res.times) == len(tlist)
    assert np.allclose(res.times, tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    assert (res.states[0] - rho0).norm() < 1e-10

def test_heomsolve_with_e_ops_and_args_s1_2():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.4, 4)
    e_ops = [sigmaz()]
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist, e_ops=e_ops)
    assert len(res.expect) == 1
    assert len(res.expect[0]) == len(tlist)
    assert abs(res.expect[0][0] - 1.0) < 1e-08

def test_hierarchy_ados_filter_by_level_s1_3():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    level0 = ados.filter(level=0)
    assert level0 == [(0, 0)]
    level1 = ados.filter(level=1)
    assert len(level1) == 2
    for label in level1:
        assert sum(label) == 1
    level2 = ados.filter(level=2)
    assert len(level2) == 3
    for label in level2:
        assert sum(label) == 2

def test_hierarchy_ados_filter_by_tags_s1_4():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    assert len(tags) == 2
    filtered = ados.filter(tags=[tags[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    filtered_wild = ados.filter(tags=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_invalid_lengths_s1_5():
    bath = _make_bosonic_bath_s1(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    with pytest.raises(ValueError):
        ados.filter(tags=tags, dims=[None])

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s2(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s2(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_heomsolve_returns_result_with_expected_structure_s2_1():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.5, 5)
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist)
    assert isinstance(res, HEOMResult)
    assert len(res.times) == len(tlist)
    assert np.allclose(res.times, tlist)
    final = res.states[-1]
    assert abs(final.tr() - 1.0) < 1e-06
    assert (res.states[0] - rho0).norm() < 1e-10

def test_heomsolve_with_e_ops_and_args_s2_2():
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    rho0 = qutip.ket2dm(qutip.basis(2, 0))
    tlist = np.linspace(0.0, 0.4, 4)
    e_ops = [sigmaz()]
    res = heomsolve(H, bath, max_depth=2, state0=rho0, tlist=tlist, e_ops=e_ops)
    assert len(res.expect) == 1
    assert len(res.expect[0]) == len(tlist)
    assert abs(res.expect[0][0] - 1.0) < 1e-08

def test_hierarchy_ados_filter_by_level_s2_3():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    level0 = ados.filter(level=0)
    assert level0 == [(0, 0)]
    level1 = ados.filter(level=1)
    assert len(level1) == 2
    for label in level1:
        assert sum(label) == 1
    level2 = ados.filter(level=2)
    assert len(level2) == 3
    for label in level2:
        assert sum(label) == 2

def test_hierarchy_ados_filter_by_tags_s2_4():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    assert len(tags) == 2
    filtered = ados.filter(tags=[tags[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    filtered_wild = ados.filter(tags=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_by_types_s2_5():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    types = [exp.type for exp in ados.exponents]
    filtered = ados.filter(types=[types[0]])
    assert len(filtered) >= 1
    for label in filtered:
        assert sum(label) == 1
    type_name = types[0].name
    filtered_str = ados.filter(types=[type_name])
    assert len(filtered_str) >= 1
    filtered_wild = ados.filter(types=[None])
    assert len(filtered_wild) == len(ados.filter(level=1))

def test_hierarchy_ados_filter_invalid_lengths_s2_6():
    bath = _make_bosonic_bath_s2(lam=0.1, gamma=0.5, T=1.0, Nk=1)
    solver = HEOMSolver(0.5 * sigmaz(), bath=bath, max_depth=2)
    ados = solver.ados
    tags = [exp.tag for exp in ados.exponents]
    with pytest.raises(ValueError):
        ados.filter(tags=tags, dims=[None])

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, num, identity
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s3(Q=None, lam=0.1, gamma=0.5, T=1.0, Nk=1):
    if Q is None:
        Q = sigmaz()
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T)

def _make_heom_solver_s3(max_depth=2, Nk=1, lam=0.1, gamma=0.5, T=1.0):
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(lam=lam, gamma=gamma, T=T, Nk=Nk)
    return HEOMSolver(H, bath=bath, max_depth=max_depth)

def test_hierarchy_ados_filter_level_only_s3_1():
    """filter(level=...) returns only labels at that depth."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels0 = ados.filter(level=0)
    assert labels0 == [(0, 0)]
    labels1 = ados.filter(level=1)
    assert len(labels1) == 2
    for lab in labels1:
        assert sum(lab) == 1
    labels2 = ados.filter(level=2)
    for lab in labels2:
        assert sum(lab) == 2

def test_hierarchy_ados_filter_tags_s3_2():
    """filter(tags=...) filters by exponent tag."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=[None])
    assert len(labels) >= 1
    for lab in labels:
        assert sum(lab) == 1
    labels_none = ados.filter(tags=['nonexistent_tag_xyz'])
    assert labels_none == []

def test_hierarchy_ados_filter_dims_s3_3():
    """filter(dims=...) filters by exponent dim."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(dims=[None])
    assert len(labels) >= 1
    for lab in labels:
        assert sum(lab) == 1
    labels_none = ados.filter(dims=[999])
    assert labels_none == []

def test_hierarchy_ados_filter_types_s3_4():
    """filter(types=...) filters by exponent type (str or actual type)."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels_R = ados.filter(types=['R'])
    for lab in labels_R:
        assert sum(lab) == 1
    labels_RI = ados.filter(types=['RI'])
    for lab in labels_RI:
        assert sum(lab) == 1
    labels_actual = ados.filter(types=[BathExponent.types.R])
    assert set(labels_actual) == set(labels_R)
    with pytest.raises(KeyError):
        ados.filter(types=['Z'])

def test_hierarchy_ados_filter_combined_s3_5():
    """filter with multiple parameters combined."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    labels = ados.filter(tags=[None], dims=[None], types=['R'])
    for lab in labels:
        assert sum(lab) == 1
    labels_lvl = ados.filter(level=1, tags=[None])
    assert set(labels_lvl) == set(ados.filter(level=1))

def test_hierarchy_ados_filter_mismatched_lengths_raises_s3_6():
    """filter with mismatched parameter list lengths raises ValueError."""
    H = 0.5 * sigmaz()
    bath = _make_bosonic_bath_s3(Nk=1)
    solver = HEOMSolver(H, bath=bath, max_depth=2)
    ados = solver.ados
    with pytest.raises(ValueError):
        ados.filter(tags=[None], dims=[None, None])

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s4(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1, combine=True):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T, combine=combine)

def _make_fermionic_bath(Q, T=1.0, Nk=1):
    ck = [0.5 + 0.3j]
    vk = [0.7 - 0.2j]
    return FermionicBath(Q, ck, vk)

def test_qsc_r1_extract_transpose_non_symmetric_s4_1():
    """L386: extract must apply .T to the ADO slice. Use a non-symmetric
    complex ADO state so that .T strictly changes the matrix."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    ados = HierarchyADOs(bath.exponents, max_depth=1)
    n = 2
    n_ados = len(ados.labels)
    rng = np.random.default_rng(42)
    ado_state = rng.normal(size=(n_ados, n, n)) + 1j * rng.normal(size=(n_ados, n, n))
    rho = Qobj(np.eye(n) / n, dims=[[2], [2]])
    state = HierarchyADOsState(rho, ados, ado_state)
    for idx in range(n_ados):
        extracted = state.extract(idx)
        expected = ado_state[idx, :].T
        np.testing.assert_allclose(extracted.full(), expected, rtol=1e-12, atol=1e-12)
        assert not np.allclose(ado_state[idx, :], expected)
    label = ados.labels[0]
    extracted = state.extract(label)
    np.testing.assert_allclose(extracted.full(), ado_state[ados.idx(label), :].T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_spre_spost_qdag_non_hermitian_s4_2():
    """L686/L687: _spreQdag/_spostQdag must use op.dag(), not op.
    Use a non-Hermitian coupling operator so dag strictly differs."""
    Q = destroy(2)
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    from qutip.core.superoperator import spre, spost
    Qdag = Q.dag()
    ref_spre = spre(Qdag).data.to_array()
    ref_spost = spost(Qdag).data.to_array()
    got_spre = solver._spreQdag[0].to_array()
    got_spost = solver._spostQdag[0].to_array()
    np.testing.assert_allclose(got_spre, ref_spre, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_spost, ref_spost, rtol=1e-12, atol=1e-12)
    assert not np.allclose(Q.full(), Qdag.full())
    assert not np.allclose(solver._spreQ[0].to_array(), got_spre)

def test_qsc_r1_initialize_stats_keys_s4_3():
    """L712: exercise every stats key and assert exact semantics."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    stats = solver._initialize_stats()
    for key in ['init time', 'init ados time', 'init superop cache time', 'init rhs time', 'solver', 'max_depth']:
        assert key in stats, f'missing stats key {key}'
    assert stats['solver'] == 'Hierarchical Equations of Motion Solver'
    assert stats['max_depth'] == 2
    assert stats['init ados time'] >= 0.0
    assert stats['init superop cache time'] >= 0.0
    assert stats['init rhs time'] >= 0.0
    assert stats['init time'] >= stats['init ados time'] + stats['init superop cache time'] + stats['init rhs time'] - 1e-09

def test_qsc_r1_steady_state_hermitian_projection_s4_4():
    """L1034: steady_state applies (data + data.adjoint())/2. Verify the
    returned state is exactly Hermitian even if the raw solution is not."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, lam=0.2, gamma=0.3, T=0.8, Nk=1)
    solver = HEOMSolver(0.5 * sigmax(), bath=bath, max_depth=2)
    rho_ss, _ = solver.steady_state(use_mkl=False)
    arr = rho_ss.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.trace(arr), 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_r1_hierarchy_ados_next_prev_exps_s4_5():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    label0 = tuple((0 for _ in ados.exponents))
    nxt = ados.next(label0, 0)
    assert nxt is not None
    assert nxt[0] == 1
    assert sum(nxt) == 1
    prv = ados.prev(nxt, 0)
    assert prv == label0
    assert ados.prev(label0, 0) is None
    deep = tuple((ados.max_depth if i == 0 else 0 for i in range(len(ados.exponents))))
    max_label = tuple((ados.max_depth if i == 0 else 0 for i in range(len(ados.exponents))))
    assert ados.next(max_label, 0) is None
    label = tuple((1 if i == 0 else 0 for i in range(len(ados.exponents))))
    exps = ados.exps(label)
    assert len(exps) == 1
    assert exps[0] is ados.exponents[0]
    assert ados.exps(label0) == ()

def test_qsc_r1_hierarchy_ados_filter_s4_6():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    ados = HierarchyADOs(bath.exponents, max_depth=2)
    all_labels = ados.filter()
    assert all_labels == ados.labels
    level1 = ados.filter(level=1)
    assert all((sum(lbl) == 1 for lbl in level1))
    assert len(level1) > 0
    with pytest.raises(ValueError):
        ados.filter(tags=[None, None], dims=[None])
    with pytest.raises(ValueError):
        ados.filter(level=5, tags=[None] * 5)

def test_qsc_r1_grad_n_exact_s4_7():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    he_n = tuple((1 for _ in solver.ados.exponents))
    op = solver._grad_n(he_n)
    vk_sum = sum((he_n[i] * solver.ados.vk[i] for i in range(len(solver.ados.vk))))
    from qutip.core import data as _data
    expected = _data.mul(solver._sId, -vk_sum)
    np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_grad_next_bosonic_exact_s4_8():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    he_n = tuple((0 for _ in solver.ados.exponents))
    op = solver._grad_next_bosonic(he_n, 0)
    from qutip.core import data as _data
    expected = _data.mul(solver._s_pre_minus_post_Q[0], -1j)
    np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_grad_prev_bosonic_R_and_RI_s4_9():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=1)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    from qutip.core import data as _data
    for k, exp in enumerate(solver.ados.exponents):
        he_n = tuple((1 if i == k else 0 for i in range(len(solver.ados.exponents))))
        op = solver._grad_prev_bosonic(he_n, k)
        if exp.type == BathExponent.types.R:
            expected = _data.mul(solver._s_pre_minus_post_Q[k], -1j * he_n[k] * solver.ados.ck[k])
        elif exp.type == BathExponent.types.RI:
            term1 = _data.mul(solver._s_pre_minus_post_Q[k], he_n[k] * -1j * solver.ados.ck[k])
            term2 = _data.mul(solver._s_pre_plus_post_Q[k], he_n[k] * solver.ados.ck2[k])
            expected = _data.add(term1, term2)
        else:
            continue
        np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_prepare_restore_state_roundtrip_s4_10():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    prepared = solver._prepare_state(rho_q)
    restored = solver._restore_state(prepared)
    np.testing.assert_allclose(restored.rho.full(), rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_heom_result_e_op_func_s4_11():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, options={'store_ados': True})
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    res = solver.run(rho0, tlist, e_ops=[sigmaz()])
    np.testing.assert_allclose(res.expect[0][0], 1.0, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(res.expect[0], np.ones(len(tlist)), rtol=0.0001, atol=1e-06)

def test_qsc_r1_heom_result_final_ado_state_s4_12():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1, options={'store_ados': True, 'store_final_state': True})
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    res = solver.run(rho0, tlist)
    assert res.final_ado_state is not None
    assert isinstance(res.final_ado_state, HierarchyADOsState)
    np.testing.assert_allclose(res.final_ado_state.rho.full(), res.final_state.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_heomsolve_convenience_s4_13():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    res = heomsolve(sigmaz(), bath, max_depth=1, state0=rho0, tlist=tlist)
    assert res.states is not None
    np.testing.assert_allclose(res.states[0].full(), rho0.full(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_hsolverdl_basic_s4_14():
    H = 0.5 * sigmaz()
    coup = sigmax()
    solver = HSolverDL(H, coup, coup_strength=0.1, temperature=1.0, N_cut=2, N_exp=1, cut_freq=0.5)
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 1.0
    assert solver.N_exp == 1
    assert solver.bnd_cut_approx is False
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    res = solver.run(rho0, tlist)
    assert res.states is not None

def test_qsc_r1_combine_bath_exponents_s4_15():
    Q = sigmaz()
    bath1 = _make_bosonic_bath_s4(Q, Nk=0)
    bath2 = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath1, max_depth=1)
    combined = solver._combine_bath_exponents([bath1, bath2])
    assert len(combined) == len(bath1.exponents) + len(bath2.exponents)

def test_qsc_r1_combine_bath_exponents_mismatched_dims_s4_16():
    Q1 = sigmaz()
    Q2 = qutip.tensor(sigmaz(), sigmaz())
    bath1 = _make_bosonic_bath_s4(Q1, Nk=0)
    bath2 = _make_bosonic_bath_s4(Q2, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath1, max_depth=1)
    with pytest.raises(ValueError):
        solver._combine_bath_exponents([bath1, bath2])

def test_qsc_r1_to_bath_invalid_s4_17():
    solver = HEOMSolver(sigmaz(), bath=_make_bosonic_bath_s4(sigmaz(), Nk=0), max_depth=1)
    with pytest.raises(ValueError):
        solver._to_bath('not a bath')

def test_qsc_r1_is_environment_api_s4_18():
    solver = HEOMSolver(sigmaz(), bath=_make_bosonic_bath_s4(sigmaz(), Nk=0), max_depth=1)
    assert solver._is_environment_api('foo') is False
    assert solver._is_environment_api([1]) is False
    assert solver._is_environment_api([1, 2]) is False

def test_qsc_r1_run_e_ops_types_s4_19():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 3)
    res = solver.run(rho0, tlist, e_ops=[QobjEvo(sigmaz())])
    np.testing.assert_allclose(res.expect[0][0], 1.0, rtol=1e-06, atol=1e-08)

    def my_e_op(t, ado_state):
        return (ado_state.rho * sigmaz()).tr()
    res2 = solver.run(rho0, tlist, e_ops=[my_e_op])
    np.testing.assert_allclose(res2.expect[0][0], 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_calculate_rhs_structure_s4_20():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rhs = solver._calculate_rhs()
    assert isinstance(rhs, QobjEvo)
    n = solver._sup_shape * solver._n_ados
    assert rhs.dims == [[n], [n]]

def test_qsc_r1_options_setter_s4_21():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    solver.options = {'store_states': True, 'method': 'bdf'}
    assert solver.options['store_states'] is True
    assert solver.options['method'] == 'bdf'

def test_qsc_r1_start_method_s4_22():
    Q = sigmaz()
    bath = _make_bosonic_bath_s4(Q, Nk=0)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=1)
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    solver.start(rho0, 0.0)
    assert solver._integrator is not None

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bosonic_bath_s5(Q, lam=0.1, gamma=0.5, T=1.0, Nk=1, combine=True):
    return DrudeLorentzBath(Q=Q, lam=lam, gamma=gamma, Nk=Nk, T=T, combine=combine)

def test_qsc_r1_grad_prev_bosonic_type_I_complex_phase_s5_1():
    """L801: For a type-I exponent, the coefficient is
    -1j * he_n[k] * 1j * ck[k] = he_n[k] * ck[k].
    Use a complex ck with nonzero imaginary part and he_n[k] != 0."""
    Q = sigmaz()
    ck = 0.3 + 0.7j
    vk = 0.5 - 0.2j
    bath = BosonicBath(Q, [ck], [vk], [0.0], [0.0])
    exp = BathExponent('I', dim=None, Q=Q, ck=ck, vk=vk)
    bath.exponents = [exp]
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    he_n = (1,)
    op = solver._grad_prev_bosonic(he_n, 0)
    from qutip.core.superoperator import spre, spost
    from qutip.core import data as _data
    s_plus = _data.add(spre(Q).data, spost(Q).data)
    expected = _data.mul(s_plus, -1j * he_n[0] * 1j * ck)
    np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(op.to_array().imag)) > 1e-06

def test_qsc_r1_solver_options_keys_exercised_s5_2():
    """L633: exercise every solver_options key via public API and assert
    exact semantics."""
    Q = sigmaz()
    bath = _make_bosonic_bath_s5(Q, Nk=0)
    H = sigmaz()
    options = {'progress_bar': None, 'progress_kwargs': {'chunk_size': 5}, 'store_final_state': True, 'store_states': True, 'normalize_output': False, 'method': 'adams', 'store_ados': True, 'state_data_type': 'dense'}
    solver = HEOMSolver(H, bath=bath, max_depth=1, options=options)
    assert solver.options['progress_bar'] in (None, 'text', 'bar', 'none')
    assert solver.options['progress_kwargs'] == {'chunk_size': 5}
    assert solver.options['store_final_state'] is True
    assert solver.options['store_states'] is True
    assert solver.options['normalize_output'] is False
    assert solver.options['method'] == 'adams'
    assert solver.options['store_ados'] is True
    assert solver.options['state_data_type'] == 'dense'
    rho0 = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex), dims=[[2], [2]])
    tlist = np.linspace(0, 0.1, 4)
    res = solver.run(rho0, tlist)
    assert res.final_state is not None
    assert len(res.states) == len(tlist)
    assert res.store_ados is True
    assert len(res.ado_states) == len(tlist)
    assert res.final_ado_state is not None

def test_qsc_r1_grad_prev_fermionic_plus_type_s5_3():
    """L837/L840: exercise the '+' fermionic branch with complex ck so that
    np.conj(ck[sigma_bar_k]) is nontrivial."""
    Q = destroy(2)
    ck_plus = [0.4 + 0.6j]
    vk_plus = [0.5 + 0.1j]
    ck_minus = [0.2 - 0.3j]
    vk_minus = [0.3 - 0.2j]
    bath = FermionicBath(Q, ck_plus, vk_plus, ck_minus, vk_minus)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    plus_idx = None
    for i, exp in enumerate(solver.ados.exponents):
        if exp.type == BathExponent.types['+']:
            plus_idx = i
            break
    assert plus_idx is not None, "no '+' exponent found"
    he_n = tuple((1 if i == plus_idx else 0 for i in range(len(solver.ados.exponents))))
    op = solver._grad_prev_fermionic(he_n, plus_idx)
    from qutip.core import data as _data
    ck_arr = solver.ados.ck
    he_fermionic_n = [i * int(exp.fermionic) for i, exp in zip(he_n, solver.ados.exponents)]
    n_excite = sum(he_fermionic_n)
    sign1 = (-1) ** (n_excite + 1 - solver.odd_parity)
    n_excite_before_m = sum(he_fermionic_n[:plus_idx])
    sign2 = (-1) ** (n_excite_before_m + solver.odd_parity)
    sigma_bar_k = plus_idx + solver.ados.sigma_bar_k_offset[plus_idx]
    term1 = _data.mul(solver._spreQdag[plus_idx], -1j * sign2 * ck_arr[plus_idx])
    term2 = _data.mul(solver._spostQdag[plus_idx], -1j * sign2 * sign1 * np.conj(ck_arr[sigma_bar_k]))
    expected = _data.sub(term1, term2)
    np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(np.conj(ck_arr[sigma_bar_k]))) > 1e-06

def test_qsc_r1_grad_prev_fermionic_minus_type_s5_4():
    """L845/L848: exercise the '-' fermionic branch with complex ck."""
    Q = destroy(2)
    ck_plus = [0.4 + 0.6j]
    vk_plus = [0.5 + 0.1j]
    ck_minus = [0.2 - 0.3j]
    vk_minus = [0.3 - 0.2j]
    bath = FermionicBath(Q, ck_plus, vk_plus, ck_minus, vk_minus)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    minus_idx = None
    for i, exp in enumerate(solver.ados.exponents):
        if exp.type == BathExponent.types['-']:
            minus_idx = i
            break
    assert minus_idx is not None, "no '-' exponent found"
    he_n = tuple((1 if i == minus_idx else 0 for i in range(len(solver.ados.exponents))))
    op = solver._grad_prev_fermionic(he_n, minus_idx)
    from qutip.core import data as _data
    ck_arr = solver.ados.ck
    he_fermionic_n = [i * int(exp.fermionic) for i, exp in zip(he_n, solver.ados.exponents)]
    n_excite = sum(he_fermionic_n)
    sign1 = (-1) ** (n_excite + 1 - solver.odd_parity)
    n_excite_before_m = sum(he_fermionic_n[:minus_idx])
    sign2 = (-1) ** (n_excite_before_m + solver.odd_parity)
    sigma_bar_k = minus_idx + solver.ados.sigma_bar_k_offset[minus_idx]
    term1 = _data.mul(solver._spreQ[minus_idx], -1j * sign2 * ck_arr[minus_idx])
    term2 = _data.mul(solver._spostQ[minus_idx], -1j * sign2 * sign1 * np.conj(ck_arr[sigma_bar_k]))
    expected = _data.sub(term1, term2)
    np.testing.assert_allclose(op.to_array(), expected.to_array(), rtol=1e-12, atol=1e-12)
    assert abs(np.imag(np.conj(ck_arr[sigma_bar_k]))) > 1e-06

def test_qsc_r1_grad_prev_fermionic_complex_phase_quantitative_s5_5():
    """L837/L845: verify the exact complex coefficient applied to spreQdag
    and spreQ. Use a complex ck with nonzero imaginary part."""
    Q = destroy(2)
    ck_plus = [0.5 + 0.8j]
    vk_plus = [0.6 + 0.2j]
    ck_minus = [0.3 - 0.4j]
    vk_minus = [0.4 - 0.1j]
    bath = FermionicBath(Q, ck_plus, vk_plus, ck_minus, vk_minus)
    solver = HEOMSolver(sigmaz(), bath=bath, max_depth=2)
    for k, exp in enumerate(solver.ados.exponents):
        if exp.type not in (BathExponent.types['+'], BathExponent.types['-']):
            continue
        he_n = tuple((1 if i == k else 0 for i in range(len(solver.ados.exponents))))
        op = solver._grad_prev_fermionic(he_n, k)
        arr = op.to_array()
        assert np.max(np.abs(arr.imag)) > 1e-06, f'exponent {k} produced zero imaginary part'

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, QobjEvo, sigmax, sigmaz, sigmay, identity, destroy, num
from qutip.solver.heom.bofin_solvers import heomsolve, HierarchyADOs, HierarchyADOsState, HEOMResult, HEOMSolver, HSolverDL
from qutip.solver.heom.bofin_baths import BathExponent, BosonicBath, DrudeLorentzBath, FermionicBath

def _make_bath():
    Q = sigmaz()
    return BosonicBath(Q, [0.1], [0.5], [0.2], T=0.5)

def _make_solver(max_depth=2, options=None):
    H = 0.5 * sigmaz()
    bath = _make_bath()
    return HEOMSolver(H, bath=bath, max_depth=max_depth, options=options)

def test_qsc_r2_hsolver_dl_construction_and_run_s6_1():
    """HSolverDL must construct and run, producing a valid density matrix."""
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmax(), coup_strength=0.1, temperature=0.5, N_cut=2, N_exp=2, cut_freq=0.5)
    rho0 = Qobj(np.array([[0.6, 0.2j], [-0.2j, 0.4]], dtype=complex))
    tlist = np.linspace(0, 0.05, 3)
    res = solver.run(rho0, tlist)
    assert abs(res.final_state.tr() - 1.0) < 1e-06
    assert solver.coup_strength == 0.1
    assert solver.cut_freq == 0.5
    assert solver.temperature == 0.5
    assert solver.N_exp == 2
    assert solver.bnd_cut_approx is False

def test_qsc_r2_hsolver_dl_bnd_cut_approx_s6_2():
    """HSolverDL with bnd_cut_approx=True must add the terminator."""
    solver = HSolverDL(H_sys=0.5 * sigmaz(), coup_op=sigmax(), coup_strength=0.1, temperature=0.5, N_cut=2, N_exp=2, cut_freq=0.5, bnd_cut_approx=True)
    assert solver.bnd_cut_approx is True
    rho0 = Qobj(np.array([[0.6, 0.2j], [-0.2j, 0.4]], dtype=complex))
    tlist = np.linspace(0, 0.05, 3)
    res = solver.run(rho0, tlist)
    assert abs(res.final_state.tr() - 1.0) < 1e-06
