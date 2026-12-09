# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, destroy, liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator
from qutip.solver.steadystate import steadystate, steadystate_fourier, steadystate_floquet, pseudo_inverse

@pytest.fixture
def two_level_hamiltonian():
    """Simple two-level Hamiltonian."""
    return 0.5 * sigmaz()

@pytest.fixture
def collapse_ops():
    """Single collapse operator for a two-level system."""
    return [np.sqrt(0.1) * sigmax()]

@pytest.fixture
def liouvillian_superop(two_level_hamiltonian, collapse_ops):
    """Liouvillian superoperator for a two-level system."""
    return liouvillian(two_level_hamiltonian, collapse_ops)

@pytest.fixture
def liouvillian_sparse(two_level_hamiltonian, collapse_ops):
    """Sparse Liouvillian superoperator for a two-level system."""
    return liouvillian(two_level_hamiltonian, collapse_ops).to('csr')

def test_steadystate_returns_qobj_s0_1(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert rho.dims == [[2], [2]]

def test_steadystate_trace_is_one_s0_2(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_is_positive_semidefinite_s0_3(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops)
    eigs = np.linalg.eigvalsh(rho.full())
    assert np.all(eigs > -1e-08)

def test_steadystate_accepts_liouvillian_s0_4(liouvillian_superop):
    rho = steadystate(liouvillian_superop)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_accepts_liouvillian_with_c_ops_s0_5(liouvillian_superop, collapse_ops):
    rho = steadystate(liouvillian_superop, collapse_ops)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_non_dissipative_raises_s0_6(two_level_hamiltonian):
    with pytest.raises(TypeError):
        steadystate(two_level_hamiltonian)

def test_steadystate_invalid_method_raises_s0_7(two_level_hamiltonian, collapse_ops):
    with pytest.raises(ValueError):
        steadystate(two_level_hamiltonian, collapse_ops, method='not_a_method')

@pytest.mark.parametrize('method', ['direct', 'eigen', 'svd', 'power', 'propagator'])
def test_steadystate_methods_s0_8(method, two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method=method)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_direct_sparse_s0_9(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_direct_dense_s0_10(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_direct_with_weight_s0_11(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, weight=1.0)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_direct_use_wbm_s0_12(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, sparse=True, use_wbm=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_direct_use_rcm_s0_13(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, sparse=True, use_rcm=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_power_with_tol_s0_14(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='power', power_tol=1e-10, power_maxiter=100)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_eigen_sparse_s0_15(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='eigen', sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_eigen_dense_s0_16(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='eigen', sparse=False)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_propagator_s0_17(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='propagator', propagator_tol=0.0001, propagator_T=5)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=0.0001)

def test_steadystate_method_with_solver_suffix_s0_18(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='direct-spsolve')
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_return_info_deprecation_s0_19(two_level_hamiltonian, collapse_ops):
    with pytest.warns(DeprecationWarning):
        steadystate(two_level_hamiltonian, collapse_ops, return_info=True)

def test_steadystate_mtol_maps_to_power_tol_s0_20(two_level_hamiltonian, collapse_ops):
    rho = steadystate(two_level_hamiltonian, collapse_ops, method='power', mtol=1e-10, power_maxiter=100)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_methods_agree_s0_21(two_level_hamiltonian, collapse_ops):
    rho_direct = steadystate(two_level_hamiltonian, collapse_ops, method='direct')
    rho_eigen = steadystate(two_level_hamiltonian, collapse_ops, method='eigen')
    rho_svd = steadystate(two_level_hamiltonian, collapse_ops, method='svd')
    assert np.allclose(rho_direct.full(), rho_eigen.full(), atol=1e-06)
    assert np.allclose(rho_direct.full(), rho_svd.full(), atol=1e-06)

def test_steadystate_fourier_returns_qobj_s0_22():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_fourier_sparse_s0_23():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=2, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_fourier_n_it_s0_24():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    rho = steadystate_fourier(H_0, c_ops, Op_t, w_d=1.0, n_it=1)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_floquet_deprecation_s0_25():
    H_0 = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    Op_t = sigmax()
    with pytest.warns(FutureWarning):
        rho = steadystate_floquet(H_0, c_ops, Op_t, w_d=1.0, n_it=2)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_pseudo_inverse_returns_qobj_s0_26(liouvillian_superop):
    R = pseudo_inverse(liouvillian_superop, method='pinv')
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_superop.dims

def test_pseudo_inverse_with_rhoss_s0_27(liouvillian_superop):
    rhoss = steadystate(liouvillian_superop)
    R = pseudo_inverse(liouvillian_superop, rhoss=rhoss, method='pinv')
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_superop.dims

def test_pseudo_inverse_with_w_s0_28(liouvillian_superop):
    R = pseudo_inverse(liouvillian_superop, w=0.5, method='pinv')
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_superop.dims

def test_pseudo_inverse_direct_method_s0_29(liouvillian_superop):
    R = pseudo_inverse(liouvillian_superop, method='direct')
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_superop.dims

def test_pseudo_inverse_pinv_method_s0_30(liouvillian_superop):
    R = pseudo_inverse(liouvillian_superop, method='pinv')
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_superop.dims

def test_pseudo_inverse_sparse_s0_31(liouvillian_sparse):
    R = pseudo_inverse(liouvillian_sparse, sparse=True)
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_sparse.dims

def test_pseudo_inverse_use_rcm_s0_32(liouvillian_sparse):
    R = pseudo_inverse(liouvillian_sparse, sparse=True, use_rcm=True)
    assert isinstance(R, Qobj)
    assert R.dims == liouvillian_sparse.dims

def test_pseudo_inverse_satisfies_property_s0_33(liouvillian_superop):
    """Check that L @ R @ L == L for the pseudo-inverse."""
    R = pseudo_inverse(liouvillian_superop, method='pinv')
    L = liouvillian_superop
    LRL = L @ R @ L
    assert np.allclose(LRL.full(), L.full(), atol=1e-06)

def test_steadystate_larger_system_s0_34():
    """Test on a 3-level system."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [np.sqrt(0.1) * a]
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.dims == [[N], [N]]
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    eigs = np.linalg.eigvalsh(rho.full())
    assert np.all(eigs > -1e-08)

def test_steadystate_thermal_equilibrium_s0_35():
    """Thermal state of a harmonic oscillator should be diagonal."""
    N = 4
    a = destroy(N)
    H = a.dag() * a
    c_ops = [np.sqrt(0.1) * a, np.sqrt(0.1) * a.dag()]
    rho = steadystate(H, c_ops)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    diag = np.diag(rho.full())
    off_diag = rho.full() - np.diag(diag)
    assert np.allclose(off_diag, 0, atol=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_with_csr_liouvillian_s1_1():
    """Execute the branch where L is a CSR data layer object."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_with_dia_liouvillian_s1_2():
    """Execute the branch where L is a Dia data layer object."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('dia')
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_power_use_wbm_csr_s2_1():
    """
    Execute the branch in `_steadystate_power` where `use_wbm=True` and the
    Liouvillian data is a `_data.CSR` instance (line 329:
    `if isinstance(L, _data.CSR):`).

    We build a sparse (CSR) Liouvillian and call `steadystate` with
    `method="power"` and `use_wbm=True` so that the internal power solver
    receives a CSR-backed operator and enters the WBM branch.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    assert L.data.__class__.__name__ == 'CSR'
    rho = steadystate(L, method='power', use_wbm=True, sparse=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)
    eigs = np.linalg.eigvalsh(rho.full())
    assert np.all(eigs > -1e-08)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

@pytest.fixture
def two_level_hamiltonian_s3():
    return 0.5 * sigmaz()

@pytest.fixture
def collapse_ops_s3():
    return [np.sqrt(0.1) * sigmax()]

def test_steadystate_power_use_rcm_csr_s3_1(two_level_hamiltonian_s3, collapse_ops_s3):
    """Execute the `if isinstance(L, _data.CSR):` branch in _steadystate_power
    by using method='power' with use_rcm=True on a CSR Liouvillian."""
    rho = steadystate(two_level_hamiltonian_s3, collapse_ops_s3, method='power', use_rcm=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

def test_steadystate_power_use_rcm_csr_sparse_s3_2(two_level_hamiltonian_s3, collapse_ops_s3):
    """Same as above but explicitly requesting sparse data."""
    rho = steadystate(two_level_hamiltonian_s3, collapse_ops_s3, method='power', sparse=True, use_rcm=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate
from qutip.core import data as _data

def test_steadystate_accepts_dense_liouvillian_s4_1():
    """Line 581: steadystate should handle a dense (non-CSR/Dia) Liouvillian."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense')
    assert isinstance(L_dense.data, _data.Dense)
    assert not isinstance(L_dense.data, (_data.CSR, _data.Dia))
    rho = steadystate(L_dense)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    assert rho.isherm

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_dense_conversion_path_s5_1():
    """Exercise the branch that converts A to dense (line 180)."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    assert rho.isherm
    eigs = np.linalg.eigvalsh(rho.full())
    assert np.all(eigs > -1e-08)

def test_steadystate_dense_conversion_with_method_s5_2():
    """Same dense-conversion path but with an explicit solver method."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L, method='direct')
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_accepts_liouvillian_with_c_ops_s6_1():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    rho = steadystate(L, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

def test_steadystate_accepts_liouvillian_with_c_ops_sparse_s6_2():
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L, c_ops)
    assert isinstance(rho, Qobj)
    assert rho.isherm
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_accepts_csr_liouvillian_s7_1():
    """Execute the branch that sets dtype = _data.CSR for CSR input."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops).to('csr')
    rho = steadystate(L)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)
    assert rho.isherm
    eigs = np.linalg.eigvalsh(rho.full())
    assert np.all(eigs > -1e-08)

# === Segment 8 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_warns_on_non_csr_permutation_s8_1():
    """
    Execute the uncovered line:
        warn("Only CSR matrices can be permuted.", RuntimeWarning)

    This warning is emitted when the Liouvillian is not in CSR format
    and a permutation is requested (permute=True) during steady-state
    computation.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_non_csr = L.to('dense')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            rho = steadystate(L_non_csr, permute=True)
        except TypeError:
            rho = steadystate(L_non_csr, None, True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)
    messages = [str(w.message) for w in caught]
    assert any(('Only CSR matrices can be permuted.' in m for m in messages)), f'Expected CSR permutation warning, got: {messages}'

# === Segment 9 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_permute_non_csr_warns_s9_1():
    """Trigger the RuntimeWarning for non-CSR matrices in steadystate."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_dia = L.to('dia')
    assert L_dia.data.format != 'csr'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rho = steadystate(L_dia, method='direct', use_rcm=True)
    assert isinstance(rho, Qobj)
    assert any((issubclass(w.category, RuntimeWarning) and 'Only CSR matrices can be permuted.' in str(w.message) for w in caught))

# === Segment 10 ===
import warnings
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_sparse_preconditioner_warning_s10_1():
    """
    Executes the branch in qutip.solver.steadystate that emits:
        warn("Only sparse solver use preconditioners.", RuntimeWarning)

    This happens when a non-sparse (dense) Liouvillian is passed together
    with a preconditioner argument, so the solver falls back to the dense
    path and warns that preconditioners are only used by the sparse solver.
    """
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense') if L.type == 'super' else L
    precond = qeye(L_dense.shape[0])
    with pytest.warns(RuntimeWarning, match='Only sparse solver use preconditioners'):
        rho = steadystate(L_dense, method='direct', use_precond=True, preconditioner=precond)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-08)

# === Segment 11 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, liouvillian
from qutip.solver.steadystate import steadystate

def test_steadystate_power_use_wbm_dense_warns_s11_1():
    """Executes the warning branch in _steadystate_power when use_wbm=True
    but the Liouvillian data is not a CSR matrix (dense)."""
    H = 0.5 * sigmaz()
    c_ops = [np.sqrt(0.1) * sigmax()]
    L = liouvillian(H, c_ops)
    L_dense = L.to('dense')
    assert not isinstance(L_dense.data, qutip.core.data.CSR)
    with pytest.warns(RuntimeWarning, match='Only CSR matrices can be permuted.'):
        rho = steadystate(L_dense, method='power', use_wbm=True)
    assert isinstance(rho, Qobj)
    assert np.isclose(rho.tr(), 1.0, atol=1e-06)
