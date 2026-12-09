# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, destroy, liouvillian
from qutip.solver.steadystate import steadystate_fourier

def _make_system(sparse=False):
    H_0 = 0.5 * sigmaz()
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    return (H_0, c_ops, Op_t)

def test_steadystate_fourier_dense_basic_s0_1():
    H_0, c_ops, Op_t = _make_system()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert isinstance(dm, Qobj)
    assert dm.dims == H_0.dims
    assert abs(dm.tr() - 1.0) < 1e-06
    assert (dm - dm.dag()).norm() < 1e-06

def test_steadystate_fourier_sparse_input_dense_path_s0_2():
    H_0 = 0.5 * sigmaz()
    H_0 = H_0.to('CSR')
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=False)
    assert isinstance(dm, Qobj)
    assert abs(dm.tr() - 1.0) < 1e-06

def test_steadystate_fourier_sparse_true_s0_3():
    H_0 = 0.5 * sigmaz()
    H_0 = H_0.to('CSR')
    c_ops = [0.1 * sigmax()]
    Op_t = sigmax()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert isinstance(dm, Qobj)
    assert abs(dm.tr() - 1.0) < 1e-06

def test_steadystate_fourier_n_it_one_s0_4():
    H_0, c_ops, Op_t = _make_system()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=0.5, n_it=1)
    assert isinstance(dm, Qobj)
    assert abs(dm.tr() - 1.0) < 1e-06

def test_steadystate_fourier_solver_kwarg_s0_5():
    H_0, c_ops, Op_t = _make_system()
    dm = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, solver='solve')
    assert isinstance(dm, Qobj)
    assert abs(dm.tr() - 1.0) < 1e-06

# === Segment 1 ===
import warnings
import importlib
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy
from qutip.solver.steadystate import steadystate_floquet, steadystate_fourier

def _get_ss_module():
    """Return the actual qutip.solver.steadystate module object."""
    return importlib.import_module('qutip.solver.steadystate')

def test_steadystate_floquet_deprecation_warning_s1_1():
    """Cover lines 462-467: the deprecation warning is emitted."""
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = [sigmax()]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
        except Exception:
            pass
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) >= 1
    messages = [str(w.message) for w in future_warnings]
    assert any(('steadystate_floquet is deprecated' in m for m in messages))
    assert any(('steadystate_fourier' in m for m in messages))

def test_steadystate_floquet_delegates_to_fourier_s1_2(monkeypatch):
    """Cover line 468: the wrapper delegates to steadystate_fourier."""
    sentinel = Qobj(np.eye(2))
    calls = {}

    def fake_fourier(*args, **kwargs):
        calls['args'] = args
        calls['kwargs'] = kwargs
        return sentinel
    ss_mod = _get_ss_module()
    monkeypatch.setattr(ss_mod, 'steadystate_fourier', fake_fourier)
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = [sigmax()]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=1, sparse=False)
    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(future_warnings) >= 1
    assert any(('steadystate_floquet is deprecated' in str(w.message) for w in future_warnings))
    assert result is sentinel
    assert calls['args'] == (H_0, c_ops, Op_t)
    assert calls['kwargs'] == {'w_d': 1.0, 'n_it': 1, 'sparse': False}

def test_steadystate_floquet_kwargs_forwarded_s1_3(monkeypatch):
    """Cover line 468 with only kwargs and no positional args."""
    sentinel = Qobj(np.eye(2))
    calls = {}

    def fake_fourier(*args, **kwargs):
        calls['args'] = args
        calls['kwargs'] = kwargs
        return sentinel
    ss_mod = _get_ss_module()
    monkeypatch.setattr(ss_mod, 'steadystate_fourier', fake_fourier)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        result = steadystate_floquet(w_d=3.0, n_it=5)
    assert result is sentinel
    assert calls['args'] == ()
    assert calls['kwargs'] == {'w_d': 3.0, 'n_it': 5}

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, qeye, sigmaz, liouvillian, rand_dm, hilbert_dist
from qutip.solver.steadystate import _steadystate_expm

def _make_simple_liouvillian():
    H = 0.5 * sigmaz()
    return liouvillian(H, [])

def test_steadystate_expm_rho_none_converges_s2_1():
    """Cover lines 299-301 (rho is None branch) and 303-314 (loop)."""
    L = _make_simple_liouvillian()
    result = _steadystate_expm(L, rho=None, propagator_tol=0.1, propagator_T=100.0, propagator_max_iter=50)
    assert isinstance(result, Qobj)
    assert abs(result.tr() - 1.0) < 1e-06
    assert (result - result.dag()).norm() < 1e-06
    evals = np.linalg.eigvalsh(result.full())
    assert np.all(evals > -1e-08)

def test_steadystate_expm_rho_provided_converges_s2_2():
    """Cover lines 303-314 with a provided rho (skips 299-301)."""
    L = _make_simple_liouvillian()
    rho0 = rand_dm(2, seed=1234)
    result = _steadystate_expm(L, rho=rho0, propagator_tol=0.1, propagator_T=100.0, propagator_max_iter=50)
    assert isinstance(result, Qobj)
    assert abs(result.tr() - 1.0) < 1e-06
    assert (result - result.dag()).norm() < 1e-06

def test_steadystate_expm_raises_runtime_error_s2_3():
    """Cover lines 316-318: non-convergence raises RuntimeError."""
    L = _make_simple_liouvillian()
    rho0 = rand_dm(2, seed=42)
    with pytest.raises(RuntimeError, match='Did not converge'):
        _steadystate_expm(L, rho=rho0, propagator_tol=1e-12, propagator_T=1.0, propagator_max_iter=0)

def test_steadystate_expm_raises_runtime_error_after_iterations_s2_4():
    """Cover lines 316-318 after some iterations with tiny tol."""
    L = _make_simple_liouvillian()
    rho0 = rand_dm(2, seed=7)
    with pytest.raises(RuntimeError, match='Did not converge'):
        _steadystate_expm(L, rho=rho0, propagator_tol=0.0, propagator_T=1.0, propagator_max_iter=2)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, liouvillian, sigmaz, sigmax, qzero, destroy
from qutip.solver.steadystate import _steadystate_svd

def test_steadystate_svd_basic_s3_1():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    rho = _steadystate_svd(L)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[2], [2]]
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-10
    vec = qutip.operator_to_vector(rho)
    residual = (L * vec).norm()
    assert residual < 1e-08

def test_steadystate_svd_three_level_s3_2():
    N = 3
    H = qutip.qzero(N)
    c_ops = [np.sqrt(0.1) * qutip.destroy(N)]
    L = liouvillian(H, c_ops)
    rho = _steadystate_svd(L)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[N], [N]]
    assert abs(rho.tr() - 1.0) < 1e-10
    vec = qutip.operator_to_vector(rho)
    assert (L * vec).norm() < 1e-08

def test_steadystate_svd_identity_liouvillian_s3_3():
    N = 2
    H = qutip.qzero(N)
    c_ops = []
    L = liouvillian(H, c_ops)
    rho = _steadystate_svd(L)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[N], [N]]
    assert abs(rho.tr() - 1.0) < 1e-10
    assert rho.isherm

# === Segment 4 ===
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import qutip
from qutip import Qobj
import qutip.core.data as _data
from qutip.solver.steadystate import _permute_wbm

def test_permute_wbm_returns_permuted_L_and_b_s4_1():
    dense = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=complex)
    L = _data.create(scipy.sparse.csr_matrix(dense))
    b = _data.create(scipy.sparse.csr_matrix(np.arange(4, dtype=complex).reshape(4, 1)))
    perm = np.argsort(scipy.sparse.csgraph.maximum_bipartite_matching(L.as_scipy()))
    L_out, b_out = _permute_wbm(L, b)
    assert L_out is not None
    assert b_out is not None
    expected_L = _data.permute.indices(L, perm, None, dtype=type(L))
    expected_b = _data.permute.indices(b, perm, None, dtype=type(b))
    assert np.allclose(L_out.to_array(), expected_L.to_array())
    assert np.allclose(b_out.to_array(), expected_b.to_array())

def test_permute_wbm_identity_permutation_s4_2():
    L = _data.create(scipy.sparse.csr_matrix(np.eye(3, dtype=complex)))
    b = _data.create(scipy.sparse.csr_matrix(np.array([1.0, 2.0, 3.0], dtype=complex).reshape(3, 1)))
    L_out, b_out = _permute_wbm(L, b)
    assert L_out is not None
    assert b_out is not None
    assert np.allclose(L_out.to_array(), L.to_array())
    assert np.allclose(b_out.to_array(), b.to_array())

# === Segment 5 ===
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import pytest
from qutip import Qobj
from qutip.solver.steadystate import _compute_precond

class _FakeQobj:
    """Minimal stand-in exposing the interface _compute_precond needs."""

    def __init__(self, mat):
        self._mat = scipy.sparse.csr_matrix(mat)
        self.shape = self._mat.shape

    def as_scipy(self):
        return self._mat

def test_compute_precond_basic_s5_1():
    data = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=complex)
    L = _FakeQobj(data)
    args = {}
    P = _compute_precond(L, args)
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L.shape
    b = np.array([1.0, 2.0], dtype=complex)
    x = P.matvec(b)
    np.testing.assert_allclose(data @ x, b, atol=1e-10)

def test_compute_precond_with_spilu_keys_s5_2():
    n = 5
    diag = np.arange(1.0, n + 1.0)
    data = scipy.sparse.diags(diag, format='csr').astype(complex)
    L = _FakeQobj(data)
    args = {'permc_spec': 'NATURAL', 'drop_tol': 0.0001, 'fill_factor': 10, 'unrelated_key': 42}
    P = _compute_precond(L, args)
    assert 'permc_spec' not in args
    assert 'drop_tol' not in args
    assert 'fill_factor' not in args
    assert args['unrelated_key'] == 42
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L.shape
    b = np.ones(n, dtype=complex)
    x = P.matvec(b)
    np.testing.assert_allclose(data @ x, b, atol=1e-10)

def test_compute_precond_all_spilu_keys_s5_3():
    n = 4
    data = (scipy.sparse.eye(n, format='csr') * 2.0).astype(complex)
    L = _FakeQobj(data)
    args = {'permc_spec': 'MMD_AT_PLUS_A', 'drop_tol': 1e-05, 'diag_pivot_thresh': 0.1, 'fill_factor': 5, 'options': {}}
    P = _compute_precond(L, args)
    for key in ['permc_spec', 'drop_tol', 'diag_pivot_thresh', 'fill_factor', 'options']:
        assert key not in args
    assert isinstance(P, scipy.sparse.linalg.LinearOperator)
    assert P.shape == L.shape
    b = np.array([1.0, 2.0, 3.0, 4.0], dtype=complex)
    x = P.matvec(b)
    np.testing.assert_allclose(data @ x, b, atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, liouvillian, sigmaz, sigmax, sigmay, destroy, qeye
from qutip.solver.steadystate import _steadystate_eigen

def test_steadystate_eigen_returns_normalized_density_matrix_s6_1():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    rho = _steadystate_eigen(L)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[2], [2]]
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-10)
    expected = qeye(2) / 2
    assert (rho - expected).norm() < 1e-08

def test_steadystate_eigen_sparse_kwarg_popped_s6_2():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    rho = _steadystate_eigen(L, sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-10)
    assert (rho - qeye(2) / 2).norm() < 1e-08

def test_steadystate_eigen_unique_steady_state_s6_3():
    sm = Qobj([[0, 1], [0, 0]])
    c_ops = [np.sqrt(0.5) * sm]
    L = liouvillian(0 * sigmaz(), c_ops)
    rho = _steadystate_eigen(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-10)
    expected = Qobj([[1, 0], [0, 0]])
    assert (rho - expected).norm() < 1e-08

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian, steadystate
from qutip.core import data as _data
from qutip.solver.steadystate import _steadystate_direct

def _make_liouvillian():
    H = sigmaz() + 0.3 * sigmax()
    c_ops = [0.5 * sigmaz()]
    return liouvillian(H, c_ops)

def test_steadystate_direct_dia_input_s7_1():
    L = _make_liouvillian()
    L_dia = L.to('dia')
    assert isinstance(L_dia.data, _data.Dia)
    rho = _steadystate_direct(L_dia, 0.0)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_weight_zero_s7_2():
    L = _make_liouvillian()
    rho = _steadystate_direct(L, 0.0)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_dia_dtype_branch_s7_3():
    L = _make_liouvillian()
    L_dia = L.to('dia')
    rho = _steadystate_direct(L_dia, 1.0)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_wbm_csr_s7_4():
    L = _make_liouvillian().to('csr')
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_wbm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_wbm_non_csr_warns_s7_5():
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, _data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = _steadystate_direct(L, 1.0, use_wbm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_rcm_csr_s7_6():
    L = _make_liouvillian().to('csr')
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_rcm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_rcm_non_csr_warns_s7_7():
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, _data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted'):
        rho = _steadystate_direct(L, 1.0, use_rcm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_precond_csr_s7_8():
    L = _make_liouvillian().to('csr')
    assert isinstance(L.data, _data.CSR)
    rho = _steadystate_direct(L, 1.0, use_precond=True, method='gmres')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_precond_dia_s7_9():
    L = _make_liouvillian().to('dia')
    assert isinstance(L.data, _data.Dia)
    rho = _steadystate_direct(L, 1.0, use_precond=True, method='gmres')
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_precond_non_sparse_warns_s7_10():
    L = _make_liouvillian().to('dense')
    assert not isinstance(L.data, (_data.CSR, _data.Dia))
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = _steadystate_direct(L, 1.0, use_precond=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08

def test_steadystate_direct_use_rcm_reverse_s7_11():
    L = _make_liouvillian().to('csr')
    rho = _steadystate_direct(L, 1.0, use_rcm=True)
    assert isinstance(rho, Qobj)
    assert abs(rho.tr() - 1.0) < 1e-08
    rho_ref = steadystate(_make_liouvillian())
    assert (rho - rho_ref).norm() < 1e-06
