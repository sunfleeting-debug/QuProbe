"""Deterministic pytest suite for the installed ``qutip.solver.steadystate``.

All public symbols are imported from the real installed package.  Private
helpers are pulled from the same module object (imported, never patched from
the read-only reference file) purely to exercise otherwise unreachable
branches.
"""

import importlib

import numpy as np
import pytest
import scipy.sparse.csgraph

import qutip
import qutip.core.data as _data
from qutip import (
    Qobj,
    liouvillian,
    lindblad_dissipator,
    operator_to_vector,
    qeye_like,
    sigmam,
    sigmaz,
    sigmax,
)
from qutip.solver.steadystate import (
    pseudo_inverse,
    steadystate,
    steadystate_floquet,
    steadystate_fourier,
)

# ``qutip.solver.steadystate`` is shadowed by the function of the same name in
# the parent package, so grab the module object explicitly for the internals.
MOD = importlib.import_module("qutip.solver.steadystate")

RATE = 0.1
ATOL = 1e-6

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _deterministic_rng():
    """Seed the global RNG used by helpers such as ``qutip.rand_dm``."""
    state = np.random.get_state()
    np.random.seed(0)
    yield
    np.random.set_state(state)


@pytest.fixture
def ham():
    """Simple two-level Hamiltonian."""
    return 0.5 * sigmaz()


@pytest.fixture
def c_ops():
    """Single amplitude-damping collapse operator."""
    return [np.sqrt(RATE) * sigmam()]


@pytest.fixture
def liouv(ham, c_ops):
    """Liouvillian of the damped two-level system."""
    return liouvillian(ham, c_ops)


@pytest.fixture
def rho_ss():
    """Analytic steady state ``|1><1|`` (the ground state of +0.5 sigmaz)."""
    return Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])


@pytest.fixture
def drive():
    """Drive operator used by the Fourier/Floquet helpers."""
    return sigmax()


def assert_is_density_matrix(rho, dims=[[2], [2]], atol=1e-8):
    """Common structural assertions for a steady-state density matrix."""
    assert isinstance(rho, Qobj)
    assert rho.shape == (2, 2)
    assert rho.dims == dims
    assert rho.isherm
    assert np.isclose(rho.tr().real, 1.0, atol=atol)
    assert np.isclose(rho.tr().imag, 0.0, atol=atol)
    eigvals = np.linalg.eigvalsh(rho.full())
    assert np.all(eigvals >= -atol)


def _patch_recorder(monkeypatch, func_name):
    """Replace ``MOD.<func_name>`` with a recorder returning a valid Qobj."""
    calls = {"count": 0, "args": None, "kwargs": None}

    def fake(*args, **kwargs):
        calls["count"] += 1
        calls["args"] = args
        calls["kwargs"] = kwargs
        return Qobj(np.diag([0.0, 1.0]), dims=[[2], [2]])

    monkeypatch.setattr(MOD, func_name, fake)
    return calls


# ---------------------------------------------------------------------------
# steadystate: core behaviour
# ---------------------------------------------------------------------------


def test_steadystate_direct_returns_ground_state(ham, c_ops, rho_ss):
    rho = steadystate(ham, c_ops, method="direct")
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_no_c_ops_with_liouvillian(liouv, rho_ss):
    rho = steadystate(liouv, method="direct")
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_liouvillian_and_hamiltonian_inputs_agree(ham, c_ops, liouv):
    from_ham = steadystate(ham, c_ops, method="direct")
    from_liouv = steadystate(liouv, method="direct")
    assert np.allclose(from_ham.full(), from_liouv.full(), atol=ATOL)


def test_steadystate_superoperator_with_c_ops_adds_dissipators(ham, c_ops, rho_ss):
    bare = liouvillian(ham)
    rho = steadystate(bare, c_ops, method="direct")
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_explicit_lindblad_dissipator_matches_c_ops(ham, c_ops, rho_ss):
    bare = liouvillian(ham)
    rho = steadystate(bare, [c_ops[0]], method="direct")
    manual = bare + lindblad_dissipator(c_ops[0])
    rho_manual = steadystate(manual, method="direct")
    assert np.allclose(rho.full(), rho_manual.full(), atol=ATOL)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("direct", {}),
        ("eigen", {}),
        ("svd", {}),
        ("power", {"solver": "solve"}),
        ("propagator", {}),
    ],
)
def test_steadystate_methods_agree(ham, c_ops, rho_ss, method, kwargs):
    rho = steadystate(ham, c_ops, method=method, **kwargs)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_iterative_method_is_direct_alias(ham, c_ops, rho_ss):
    rho = steadystate(ham, c_ops, method="iterative")
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_is_idempotent(ham, c_ops):
    first = steadystate(ham, c_ops)
    second = steadystate(ham, c_ops)
    assert np.allclose(first.full(), second.full(), atol=ATOL)


def test_steadystate_unknown_method_raises(ham, c_ops):
    with pytest.raises(ValueError, match="not supported"):
        steadystate(ham, c_ops, method="bogus")


def test_steadystate_dashed_method_with_too_many_parts_raises(ham, c_ops):
    # v4 only ever had a single dash, e.g. "power-gmres".
    with pytest.raises(ValueError, match="too many values to unpack"):
        steadystate(ham, c_ops, method="power-gmres-extra")


def test_steadystate_non_dissipative_raises_type_error(ham):
    with pytest.raises(TypeError, match="non-dissipative"):
        steadystate(ham)


def test_steadystate_deprecated_return_info_warns(ham, c_ops):
    with pytest.warns(DeprecationWarning, match="return_info"):
        rho = steadystate(ham, c_ops, return_info=True)
    assert_is_density_matrix(rho)


# ---------------------------------------------------------------------------
# steadystate: option parsing and dtype / solver selection
# ---------------------------------------------------------------------------


def test_steadystate_mkl_solver_alias(ham, c_ops, monkeypatch):
    calls = _patch_recorder(monkeypatch, "_steadystate_direct")
    steadystate(ham, c_ops, solver="mkl")
    assert calls["count"] == 1
    assert calls["kwargs"]["method"] == "mkl_spsolve"


@pytest.mark.parametrize(
    "method,expected_method,expected_solver",
    [
        ("iterative-spsolve", "iterative", "spsolve"),
        ("power-solve", "power", "solve"),
    ],
)
def test_steadystate_dashed_method_splits_solver(
    ham, c_ops, monkeypatch, method, expected_method, expected_solver
):
    func = "_steadystate_power" if expected_method == "power" else "_steadystate_direct"
    calls = _patch_recorder(monkeypatch, func)
    steadystate(ham, c_ops, method=method)
    assert calls["count"] == 1
    assert calls["kwargs"]["method"] == expected_solver


def test_steadystate_mtol_maps_to_power_tol(ham, c_ops, monkeypatch):
    calls = _patch_recorder(monkeypatch, "_steadystate_power")
    steadystate(ham, c_ops, method="power", mtol=1e-7)
    assert calls["kwargs"]["power_tol"] == pytest.approx(1e-7)
    assert "mtol" not in calls["kwargs"]


def test_steadystate_mtol_does_not_override_explicit_power_tol(
    ham, c_ops, monkeypatch
):
    calls = _patch_recorder(monkeypatch, "_steadystate_power")
    steadystate(ham, c_ops, method="power", mtol=1e-3, power_tol=1e-9)
    assert calls["kwargs"]["power_tol"] == pytest.approx(1e-9)


def test_steadystate_direct_drops_unused_kwargs(ham, c_ops, monkeypatch):
    calls = _patch_recorder(monkeypatch, "_steadystate_direct")
    steadystate(
        ham,
        c_ops,
        method="direct",
        sparse=False,
        power_tol=1e-3,
        power_maxiter=7,
        power_eps=1e-3,
    )
    assert calls["kwargs"]["method"] == "solve"
    for key in ("sparse", "power_tol", "power_maxiter", "power_eps"):
        assert key not in calls["kwargs"]


@pytest.mark.parametrize(
    "sparse,allowed_methods",
    [(True, {"spsolve", "mkl_spsolve"}), (False, {"solve"})],
)
def test_steadystate_sparse_flag_sets_default_solver(
    ham, c_ops, monkeypatch, sparse, allowed_methods
):
    # ``sparse=True`` selects a sparse default solver (mkl when available),
    # ``sparse=False`` explicitly selects the dense numpy solver.
    calls = _patch_recorder(monkeypatch, "_steadystate_direct")
    steadystate(ham, c_ops, sparse=sparse)
    assert calls["kwargs"]["method"] in allowed_methods


@pytest.mark.parametrize("data_type", ["csr", "dense"])
@pytest.mark.parametrize("solver", ["solve", "lstsq", "spsolve"])
def test_steadystate_solver_dtype_combinations(liouv, rho_ss, data_type, solver):
    A = liouv if data_type == "csr" else liouv.to("dense")
    rho = steadystate(A, solver=solver)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_use_rcm_and_wbm_on_sparse(ham, c_ops, rho_ss):
    rho = steadystate(ham, c_ops, method="direct", use_rcm=True, use_wbm=True)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


@pytest.mark.parametrize("option", ["use_rcm", "use_wbm", "use_precond"])
def test_steadystate_sparse_only_options_warn_on_dense(liouv, option):
    with pytest.warns(RuntimeWarning):
        steadystate(liouv.to("dense"), method="direct", **{option: True})


def test_steadystate_use_precond_with_gmres(ham, c_ops, rho_ss):
    rho = steadystate(
        ham,
        c_ops,
        method="direct",
        solver="gmres",
        use_precond=True,
        use_wbm=True,
        use_rcm=True,
    )
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


# ---------------------------------------------------------------------------
# steadystate: power / propagator failure modes
# ---------------------------------------------------------------------------


def test_steadystate_power_non_convergence_raises(ham, c_ops):
    with pytest.raises(Exception, match="Failed to find steady state"):
        steadystate(ham, c_ops, method="power", solver="solve", power_maxiter=0)


def test_steadystate_propagator_non_convergence_raises(ham, c_ops):
    with pytest.raises(RuntimeError, match="Did not converge"):
        steadystate(ham, c_ops, method="propagator", propagator_max_iter=0)


def test_steadystate_propagator_accepts_initial_state_and_params(ham, c_ops, rho_ss):
    seed = Qobj(np.diag([0.25, 0.75]), dims=[[2], [2]])
    rho = steadystate(
        ham,
        c_ops,
        method="propagator",
        rho=seed,
        propagator_T=5.0,
        propagator_tol=1e-7,
        propagator_max_iter=50,
    )
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_power_accepts_eps_and_maxiter(ham, c_ops, rho_ss):
    rho = steadystate(
        ham,
        c_ops,
        method="power",
        solver="solve",
        power_eps=1e-15,
        power_tol=1e-12,
        power_maxiter=25,
    )
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-4)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_steadystate_direct_with_explicit_weight(liouv, rho_ss):
    rho = MOD._steadystate_direct(liouv, 1.0)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_direct_dia_input_is_converted(liouv, rho_ss):
    rho = MOD._steadystate_direct(liouv.to("dia"), 0)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


@pytest.mark.parametrize("sparse", [True, False])
def test_steadystate_eigen_sparse_flag(liouv, rho_ss, sparse):
    rho = MOD._steadystate_eigen(liouv, sparse=sparse)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


@pytest.mark.parametrize("data_type", ["csr", "dense"])
def test_steadystate_svd_matches_reference(liouv, rho_ss, data_type):
    A = liouv if data_type == "csr" else liouv.to("dense")
    rho = MOD._steadystate_svd(A)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_svd_ignores_extra_kwargs(liouv):
    rho = MOD._steadystate_svd(liouv, sparse=True, some_unknown_option=3)
    assert_is_density_matrix(rho)


def test_steadystate_expm_with_initial_rho(liouv, rho_ss):
    seed = Qobj(np.diag([0.2, 0.8]), dims=[[2], [2]])
    rho = MOD._steadystate_expm(liouv, rho=seed)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_expm_default_initial_rho(liouv, rho_ss):
    # ``rho=None`` makes the helper draw a random initial state; the autouse
    # seeding fixture keeps this deterministic.
    rho = MOD._steadystate_expm(liouv)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_expm_returns_valid_state_with_loose_tolerance(liouv):
    rho = MOD._steadystate_expm(liouv, propagator_tol=1e-1, propagator_T=1.0)
    assert_is_density_matrix(rho)


def test_steadystate_power_dense_input(liouv, rho_ss):
    rho = MOD._steadystate_power(liouv.to("dense"), method="solve")
    assert_is_density_matrix(rho)
    assert rho.isherm
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-4)


@pytest.mark.parametrize("option", ["use_rcm", "use_wbm", "use_precond"])
def test_steadystate_power_dense_warns_for_sparse_options(liouv, option):
    with pytest.warns(RuntimeWarning):
        MOD._steadystate_power(liouv.to("dense"), method="solve", **{option: True})


def test_permute_wbm_preserves_shape(liouv):
    N = liouv.shape[0]
    b = _data.one_element[_data.CSR]((N, 1), (0, 0), 1.0)
    L_perm, b_perm = MOD._permute_wbm(liouv.data, b)
    assert L_perm.shape == (N, N)
    assert b_perm.shape == (N, 1)
    assert isinstance(L_perm, _data.CSR)


def test_permute_rcm_and_reverse_roundtrip(liouv):
    N = liouv.shape[0]
    b = _data.one_element[_data.CSR]((N, 1), (0, 0), 1.0)
    L_perm, b_perm, perm = MOD._permute_rcm(liouv.data, b)
    assert L_perm.shape == (N, N)
    assert b_perm.shape == (N, 1)
    assert sorted(perm.tolist()) == list(range(N))

    vec = np.arange(N, dtype=complex).reshape(N, 1)
    permuted = _data.permute.indices(
        _data.Dense(vec), perm, None, dtype=_data.Dense
    )
    restored = MOD._reverse_rcm(permuted, perm)
    assert np.allclose(restored.to_array(), vec)


def test_compute_precond_returns_linear_operator(liouv):
    A = (liouv + 0.5 * qeye_like(liouv)).to("csr").data
    args = {"fill_factor": 2.0, "drop_tol": 1e-8}
    precond = MOD._compute_precond(A, args)
    assert isinstance(precond, scipy.sparse.linalg.LinearOperator)
    assert precond.shape == liouv.shape
    out = precond.matvec(np.ones(liouv.shape[0], dtype=complex))
    assert out.shape == (liouv.shape[0],)
    # recognised spilu keywords must be consumed from the option dict
    assert "fill_factor" not in args
    assert "drop_tol" not in args


# ---------------------------------------------------------------------------
# pseudo_inverse
# ---------------------------------------------------------------------------


def test_pseudo_inverse_with_given_rhoss(liouv, rho_ss):
    R = pseudo_inverse(liouv, rho_ss, method="pinv")
    assert isinstance(R, Qobj)
    assert R.shape == liouv.shape
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_computes_rhoss_when_none(liouv, rho_ss):
    R = pseudo_inverse(liouv, None, method="pinv")
    assert isinstance(R, Qobj)
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


@pytest.mark.parametrize("method", ["pinv", "solve", "lstsq"])
def test_pseudo_inverse_dense_methods(liouv, rho_ss, method):
    R = pseudo_inverse(liouv, rho_ss, method=method)
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_projector_invariant(liouv, rho_ss):
    R = pseudo_inverse(liouv, rho_ss, method="pinv")
    rvec = operator_to_vector(rho_ss).full()
    trvec = operator_to_vector(qeye_like(rho_ss)).full()
    projector = np.kron(rvec, trvec.T)
    # The pseudo-inverse is projected onto the complement of the steady state.
    assert np.allclose(projector @ R.full(), 0.0, atol=1e-8)
    assert np.allclose(R.full() @ projector, 0.0, atol=1e-8)


@pytest.mark.parametrize("w", [None, 0.0, 0.5])
def test_pseudo_inverse_frequency_argument(liouv, rho_ss, w):
    R = pseudo_inverse(liouv, rho_ss, w=w, method="solve")
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_direct_method_maps_to_pinv(liouv, rho_ss):
    R = pseudo_inverse(liouv, rho_ss, method="direct")
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_dia_input(liouv, rho_ss):
    R = pseudo_inverse(liouv.to("dia"), rho_ss, method="pinv")
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_use_rcm_branch(liouv, rho_ss, monkeypatch):
    rcm_calls = []
    real_rcm = scipy.sparse.csgraph.reverse_cuthill_mckee

    def spy(matrix, *args, **kwargs):
        rcm_calls.append(matrix)
        return real_rcm(matrix, *args, **kwargs)

    monkeypatch.setattr(scipy.sparse.csgraph, "reverse_cuthill_mckee", spy)
    # Keep the data sparse and stub the solve so the RCM reordering path runs.
    monkeypatch.setattr(
        MOD._data,
        "solve",
        lambda A, Q, method, options=None: MOD._data.Dense(np.eye(Q.shape[0])),
    )
    R = pseudo_inverse(liouv, rho_ss, method="splu", use_rcm=True)
    assert rcm_calls, "reverse_cuthill_mckee should be called when use_rcm=True"
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


# ---------------------------------------------------------------------------
# steadystate_fourier / steadystate_floquet
# ---------------------------------------------------------------------------


def test_steadystate_fourier_returns_density_matrix(ham, c_ops, drive):
    rho = steadystate_fourier(ham, c_ops, drive)
    assert_is_density_matrix(rho)


def test_steadystate_fourier_sparse_matches_dense(ham, c_ops, drive):
    dense = steadystate_fourier(ham, c_ops, drive, sparse=False)
    sparse = steadystate_fourier(ham, c_ops, drive, sparse=True)
    assert np.allclose(dense.full(), sparse.full(), atol=1e-6)


def test_steadystate_fourier_dense_hamiltonian_branch(ham, c_ops, drive):
    dense_h = ham.to("dense")
    dense_drive = drive.to("dense")
    rho = steadystate_fourier(dense_h, c_ops, dense_drive)
    reference = steadystate_fourier(ham, c_ops, drive)
    assert np.allclose(rho.full(), reference.full(), atol=1e-6)


def test_steadystate_fourier_n_it_zero_is_bare_steady_state(ham, c_ops, drive):
    rho = steadystate_fourier(ham, c_ops, drive, n_it=0)
    reference = steadystate(ham, c_ops)
    assert np.allclose(rho.full(), reference.full(), atol=1e-6)


def test_steadystate_fourier_more_iterations_shift_state(ham, c_ops, drive):
    one = steadystate_fourier(ham, c_ops, drive, n_it=1)
    three = steadystate_fourier(ham, c_ops, drive, n_it=3)
    assert not np.allclose(one.full(), three.full(), atol=1e-3)
    assert_is_density_matrix(one)
    assert_is_density_matrix(three)


def test_steadystate_fourier_solver_and_frequency(ham, c_ops, drive):
    default = steadystate_fourier(ham, c_ops, drive)
    with_solver = steadystate_fourier(ham, c_ops, drive, solver="lstsq")
    with_freq = steadystate_fourier(ham, c_ops, drive, w_d=0.5)
    assert np.allclose(default.full(), with_solver.full(), atol=1e-6)
    assert not np.allclose(default.full(), with_freq.full(), atol=1e-3)
    assert_is_density_matrix(with_freq)


def test_steadystate_floquet_deprecated_but_delegates(ham, c_ops, drive):
    with pytest.warns(FutureWarning, match="deprecated"):
        old = steadystate_floquet(ham, c_ops, drive)
    new = steadystate_fourier(ham, c_ops, drive)
    assert np.allclose(old.full(), new.full(), atol=1e-8)
    assert_is_density_matrix(old)


def test_steadystate_fourier_accepts_extra_solver_kwargs(ham, c_ops, drive):
    # ``atol``/``rtol`` are valid options for the default dense solver.
    rho = steadystate_fourier(ham, c_ops, drive, solver="solve", atol=1e-12)
    assert_is_density_matrix(rho)


def test_steadystate_floquet_forwards_kwargs(ham, c_ops, drive):
    with pytest.warns(FutureWarning):
        rho = steadystate_floquet(ham, c_ops, drive, sparse=True, n_it=1)
    reference = steadystate_fourier(ham, c_ops, drive, sparse=True, n_it=1)
    assert np.allclose(rho.full(), reference.full(), atol=1e-8)


# ---------------------------------------------------------------------------
# Additional physical / larger-system invariants
# ---------------------------------------------------------------------------


def test_steadystate_qutrit_ground_state():
    N = 3
    a = qutip.destroy(N)
    rho = steadystate(qutip.num(N), [np.sqrt(0.1) * a])
    assert rho.shape == (N, N)
    assert rho.dims == [[N], [N]]
    assert rho.isherm
    assert np.isclose(rho.tr().real, 1.0)
    assert np.allclose(rho.full(), np.diag([1.0, 0.0, 0.0]), atol=ATOL)


def test_steadystate_two_qubit_tensor_product():
    H = (
        qutip.tensor(sigmaz(), qutip.qeye(2)) / 2
        + qutip.tensor(qutip.qeye(2), sigmaz()) / 2
    )
    c = [
        np.sqrt(0.1) * qutip.tensor(sigmam(), qutip.qeye(2)),
        np.sqrt(0.2) * qutip.tensor(qutip.qeye(2), sigmam()),
    ]
    rho = steadystate(H, c)
    assert rho.dims == [[2, 2], [2, 2]]
    assert rho.isherm
    assert np.isclose(rho.tr().real, 1.0)
    assert np.allclose(rho.full(), np.diag([0.0, 0.0, 0.0, 1.0]), atol=1e-6)


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("direct", {}),
        ("eigen", {}),
        ("svd", {}),
        ("power", {"solver": "solve"}),
        ("propagator", {}),
    ],
)
def test_steadystate_satisfies_liouvillian_equation(ham, c_ops, method, kwargs):
    rho = steadystate(ham, c_ops, method=method, **kwargs)
    L = liouvillian(ham, c_ops)
    residual = qutip.vector_to_operator(L @ operator_to_vector(rho))
    assert residual.norm() < 1e-6


def test_steadystate_does_not_mutate_inputs(ham, c_ops):
    L = liouvillian(ham)
    before = L.full().copy()
    c_before = list(c_ops)
    steadystate(L, c_ops)
    assert np.allclose(L.full(), before)
    assert len(c_ops) == len(c_before)


def test_steadystate_explicit_weight(ham, c_ops, rho_ss):
    rho = steadystate(ham, c_ops, weight=1.0)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_svd_ignores_extra_kwargs(ham, c_ops, rho_ss):
    rho = steadystate(ham, c_ops, method="svd", sparse=True)
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_gmres_solver(liouv, rho_ss):
    rho = steadystate(liouv, solver="gmres")
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-5)


def test_steadystate_use_rcm_matches_default(ham, c_ops, rho_ss):
    plain = steadystate(ham, c_ops)
    reordered = steadystate(
        ham, c_ops, use_rcm=True, use_wbm=True, solver="spsolve"
    )
    assert np.allclose(plain.full(), reordered.full(), atol=1e-6)
    assert np.allclose(reordered.full(), rho_ss.full(), atol=1e-6)


def test_steadystate_power_dense_non_convergence_raises(liouv):
    with pytest.raises(Exception, match="Failed to find steady state"):
        MOD._steadystate_power(
            liouv.to("dense"), method="solve", power_maxiter=0
        )


def test_compute_precond_without_extra_options(liouv):
    A = (liouv + 0.5 * qeye_like(liouv)).to("csr").data
    args = {}
    precond = MOD._compute_precond(A, args)
    assert precond.shape == liouv.shape
    assert args == {}


# ---------------------------------------------------------------------------
# pseudo_inverse: error conditions and frequency dependence
# ---------------------------------------------------------------------------


def test_pseudo_inverse_rhoss_none_non_dissipative_raises(ham):
    with pytest.raises(TypeError, match="non-dissipative"):
        pseudo_inverse(ham, None, method="pinv")


@pytest.mark.parametrize("w", [0.0, 0.5, 1.5])
def test_pseudo_inverse_projector_invariant_all_frequencies(liouv, rho_ss, w):
    R = pseudo_inverse(liouv, rho_ss, w=w, method="pinv")
    rvec = operator_to_vector(rho_ss).full()
    trvec = operator_to_vector(qeye_like(rho_ss)).full()
    projector = np.kron(rvec, trvec.T)
    assert np.allclose(projector @ R.full(), 0.0, atol=1e-8)
    assert np.allclose(R.full() @ projector, 0.0, atol=1e-8)


def test_pseudo_inverse_result_is_scaled_by_frequency(liouv, rho_ss):
    zero = pseudo_inverse(liouv, rho_ss, w=0.0, method="solve")
    shifted = pseudo_inverse(liouv, rho_ss, w=0.5, method="solve")
    assert not np.allclose(zero.full(), shifted.full(), atol=1e-6)
    assert np.all(np.isfinite(shifted.full()))


@pytest.mark.parametrize("method", ["pinv", "numpy", "scipy", "scipy2"])
def test_pseudo_inverse_pinv_aliases_agree(liouv, rho_ss, method):
    reference = pseudo_inverse(liouv, rho_ss, method="pinv")
    alias = pseudo_inverse(liouv, rho_ss, method=method)
    assert alias.dims == liouv.dims
    assert np.allclose(alias.full(), reference.full(), atol=1e-8)


def test_pseudo_inverse_spilu_on_sparse(liouv, rho_ss):
    # A shifted Liouvillian is non-singular so the ILU factorisation succeeds.
    shifted = (liouv + 0.5 * qeye_like(liouv)).to("csr")
    R = pseudo_inverse(shifted, rho_ss, method="spilu")
    assert R.shape == liouv.shape
    assert np.all(np.isfinite(R.full()))


def test_pseudo_inverse_use_rcm_ignored_for_dense(liouv, rho_ss):
    plain = pseudo_inverse(liouv, rho_ss, method="pinv")
    reordered = pseudo_inverse(
        liouv.to("dense"), rho_ss, method="pinv", use_rcm=True
    )
    assert np.allclose(plain.full(), reordered.full(), atol=1e-8)


def test_pseudo_inverse_accepts_sparse_kwarg(liouv, rho_ss):
    # ``sparse`` is consumed by pseudo_inverse and must not leak to the solver.
    R = pseudo_inverse(liouv, rho_ss, method="solve", sparse=True)
    assert R.dims == liouv.dims
    assert np.all(np.isfinite(R.full()))


def test_compute_precond_consumes_all_recognised_keys(liouv):
    A = (liouv + 0.5 * qeye_like(liouv)).to("csr").data
    args = {
        "permc_spec": "NATURAL",
        "drop_tol": 1e-4,
        "diag_pivot_thresh": 1.0,
        "fill_factor": 1.0,
        "options": {},
    }
    precond = MOD._compute_precond(A, args)
    assert precond.shape == liouv.shape
    assert args == {}


# ---------------------------------------------------------------------------
# Additional error / dtype branches
# ---------------------------------------------------------------------------


def test_steadystate_dia_input(liouv, rho_ss):
    rho = steadystate(liouv.to("dia"))
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


@pytest.mark.parametrize("option", ["use_wbm", "use_rcm"])
def test_steadystate_single_permutation_option(ham, c_ops, rho_ss, option):
    rho = steadystate(ham, c_ops, **{option: True})
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=1e-6)


def test_steadystate_precond_with_spsolve_raises_type_error(liouv):
    # ``spsolve`` does not accept the ``M`` preconditioner keyword.
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        steadystate(liouv, solver="spsolve", use_precond=True, use_wbm=True)


def test_steadystate_bicgstab_failure_propagates(liouv):
    with pytest.raises(RuntimeError):
        steadystate(liouv, solver="bicgstab")


def test_steadystate_power_use_precond_invokes_preconditioner(liouv, monkeypatch):
    called = {}

    def fake_precond(matrix, args):
        called["hit"] = True
        raise RuntimeError("preconditioner-requested")

    monkeypatch.setattr(MOD, "_compute_precond", fake_precond)
    with pytest.raises(RuntimeError, match="preconditioner-requested"):
        MOD._steadystate_power(
            (liouv + 0.5 * qeye_like(liouv)).to("csr"),
            method="gmres",
            use_precond=True,
        )
    assert called["hit"] is True


def test_steadystate_eigen_dense_input(liouv, rho_ss):
    rho = MOD._steadystate_eigen(liouv.to("dense"))
    assert_is_density_matrix(rho)
    assert np.allclose(rho.full(), rho_ss.full(), atol=ATOL)


def test_steadystate_fourier_dense_h0_with_sparse_flag(ham, c_ops, drive):
    rho = steadystate_fourier(
        ham.to("dense"), c_ops, drive.to("dense"), sparse=True
    )
    reference = steadystate_fourier(ham, c_ops, drive)
    assert np.allclose(rho.full(), reference.full(), atol=1e-6)


