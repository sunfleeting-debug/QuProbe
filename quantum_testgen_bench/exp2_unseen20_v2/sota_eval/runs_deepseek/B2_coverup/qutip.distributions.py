# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, tensor, basis, state_number_index
from qutip.distributions import TwoModeQuadratureCorrelation

def test_two_mode_quadrature_correlation_update_rho_s0_1():
    """Exercise TwoModeQuadratureCorrelation.update_rho (lines 336-376)."""
    N = 2
    psi = tensor(basis(N, 0), basis(N, 0))
    rho = psi * psi.dag()
    assert rho.dims == [[N, N], [N, N]]
    theta1 = 0.3
    theta2 = -0.7
    steps = 5
    extent = [[-2.0, 2.0], [-1.5, 1.5]]
    dist = TwoModeQuadratureCorrelation(state=None, theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    assert dist.theta1 == theta1
    assert dist.theta2 == theta2
    assert len(dist.xvecs) == 2
    assert len(dist.xvecs[0]) == steps
    assert len(dist.xvecs[1]) == steps
    dist.update_rho(rho)
    assert dist.data is not None
    assert dist.data.shape == (steps, steps)
    assert dist.data.dtype == complex
    assert np.all(np.isfinite(dist.data))
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    expected = 1.0 / np.pi * np.exp(-X1 ** 2) * np.exp(-X2 ** 2)
    assert np.allclose(dist.data.real, expected, atol=1e-10)

def test_two_mode_quadrature_correlation_update_rho_mixed_state_s0_2():
    """Exercise update_rho with a non-trivial mixed two-mode state."""
    N = 2
    rho = 0.5 * (tensor(basis(N, 0), basis(N, 0)) * tensor(basis(N, 0), basis(N, 0)).dag())
    rho += 0.5 * (tensor(basis(N, 1), basis(N, 1)) * tensor(basis(N, 1), basis(N, 1)).dag())
    assert rho.dims == [[N, N], [N, N]]
    steps = 4
    dist = TwoModeQuadratureCorrelation(state=None, theta1=0.0, theta2=0.0, extent=[[-3.0, 3.0], [-3.0, 3.0]], steps=steps)
    dist.update_rho(rho)
    assert dist.data.shape == (steps, steps)
    assert dist.data.dtype == complex
    assert np.all(np.isfinite(dist.data))
    assert np.allclose(dist.data.imag, 0.0, atol=1e-10)
    assert np.all(dist.data.real >= -1e-12)
    from numpy import pi, exp, sqrt
    from scipy.special import hermite, factorial
    X1, X2 = np.meshgrid(dist.xvecs[0], dist.xvecs[1])
    M1 = np.zeros((N, N, steps, steps), dtype=complex)
    M2 = np.zeros((N, N, steps, steps), dtype=complex)
    for m in range(N):
        for n in range(N):
            M1[m, n] = exp(-1j * dist.theta1 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X1 ** 2) * np.polyval(hermite(m), X1) * np.polyval(hermite(n), X1)
            M2[m, n] = exp(-1j * dist.theta2 * (m - n)) / sqrt(pi * 2 ** (m + n) * factorial(n) * factorial(m)) * exp(-X2 ** 2) * np.polyval(hermite(m), X2) * np.polyval(hermite(n), X2)
    expected = np.zeros((steps, steps), dtype=complex)
    for n1 in range(N):
        for n2 in range(N):
            i = state_number_index([N, N], [n1, n2])
            for p1 in range(N):
                for p2 in range(N):
                    j = state_number_index([N, N], [p1, p2])
                    expected += M1[n1, p1] * M2[n2, p2] * rho.full()[i, j]
    assert np.allclose(dist.data, expected, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import basis, ket2dm, Qobj
from qutip.distributions import HarmonicOscillatorProbabilityFunction

def test_harmonic_oscillator_probability_function_with_ket_s1_1():
    """Cover lines 514-515 (isket branch) and 517-532 (loops)."""
    psi = basis(3, 1)
    assert psi.isket
    dist = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-5, 5], steps=50)
    assert dist.data is not None
    assert dist.data.shape == (50,)
    assert np.all(np.isfinite(dist.data))
    assert np.allclose(dist.data.imag, 0.0)
    assert np.all(dist.data.real >= -1e-12)
    rho_dm = ket2dm(psi)
    ref = HarmonicOscillatorProbabilityFunction(rho=rho_dm, omega=1.0, extent=[-5, 5], steps=50)
    assert np.allclose(dist.data, ref.data)

def test_harmonic_oscillator_probability_function_with_density_matrix_s1_2():
    """Cover lines 517-532 with a density matrix (no isket branch)."""
    psi0 = basis(3, 0)
    psi1 = basis(3, 1)
    rho = 0.5 * ket2dm(psi0) + 0.5 * ket2dm(psi1)
    assert not rho.isket
    dist = HarmonicOscillatorProbabilityFunction(rho=rho, omega=2.0, extent=[-4, 4], steps=40)
    assert dist.data.shape == (40,)
    assert np.all(np.isfinite(dist.data))
    assert np.allclose(dist.data.imag, 0.0)
    assert np.all(dist.data.real >= -1e-12)
    xvec = dist.xvecs[0]
    omega = 2.0
    from scipy.special import hermite, factorial
    from numpy import pi, exp, sqrt
    M, N = rho.shape
    expected = np.zeros(len(xvec), dtype=complex)
    for m in range(M):
        k_m = pow(omega / pi, 0.25) / sqrt(2 ** m * factorial(m)) * exp(-xvec ** 2 / 2.0) * np.polyval(hermite(m), xvec)
        for n in range(N):
            k_n = pow(omega / pi, 0.25) / sqrt(2 ** n * factorial(n)) * exp(-xvec ** 2 / 2.0) * np.polyval(hermite(n), xvec)
            expected += np.conjugate(k_n) * k_m * rho.full()[m, n]
    assert np.allclose(dist.data, expected)

def test_harmonic_oscillator_probability_function_update_after_init_s1_3():
    """Exercise update() directly to ensure lines 514-532 run on re-update."""
    dist = HarmonicOscillatorProbabilityFunction(rho=None, omega=1.0, extent=[-5, 5], steps=30)
    assert not hasattr(dist, 'data')
    psi = basis(2, 0)
    dist.update(psi)
    assert dist.data is not None
    assert dist.data.shape == (30,)
    assert np.all(np.isfinite(dist.data))
    assert np.allclose(dist.data.imag, 0.0)
    assert np.all(dist.data.real >= -1e-12)

# === Segment 2 ===
import pytest
from qutip.distributions import Distribution

def test_visualize_2d_colormap_s2_1(monkeypatch):
    dist = Distribution.__new__(Distribution)
    dist.xvecs = [1, 2]
    calls = {}

    def fake_colormap(self, **kwargs):
        calls['colormap'] = kwargs
        return ('fig_cm', 'ax_cm')
    monkeypatch.setattr(Distribution, '_visualize_2d_colormap', fake_colormap)
    result = dist.visualize(style='colormap', colorbar=False)
    assert result == ('fig_cm', 'ax_cm')
    assert calls['colormap']['colorbar'] is False

def test_visualize_2d_surface_s2_2(monkeypatch):
    dist = Distribution.__new__(Distribution)
    dist.xvecs = [1, 2]
    calls = {}

    def fake_surface(self, **kwargs):
        calls['surface'] = kwargs
        return ('fig_s', 'ax_s')
    monkeypatch.setattr(Distribution, '_visualize_2d_surface', fake_surface)
    result = dist.visualize(style='surface', colorbar=True)
    assert result == ('fig_s', 'ax_s')
    assert calls['surface']['colorbar'] is True

def test_visualize_1d_s2_3(monkeypatch):
    dist = Distribution.__new__(Distribution)
    dist.xvecs = [1]
    calls = {}

    def fake_1d(self, **kwargs):
        calls['1d'] = kwargs
        return ('fig_1d', 'ax_1d')
    monkeypatch.setattr(Distribution, '_visualize_1d', fake_1d)
    result = dist.visualize(show_xlabel=False, show_ylabel=False)
    assert result == ('fig_1d', 'ax_1d')
    assert calls['1d']['show_xlabel'] is False
    assert calls['1d']['show_ylabel'] is False

def test_visualize_unsupported_dimensions_s2_4():
    dist = Distribution.__new__(Distribution)
    dist.xvecs = [1, 2, 3]
    with pytest.raises(NotImplementedError):
        dist.visualize()

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.distributions import TwoModeQuadratureCorrelation

def test_update_psi_executes_missing_lines_s3_1():
    """Exercise TwoModeQuadratureCorrelation.update_psi (lines 317-334)."""
    N = 3
    psi = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 0))
    assert psi.isket
    steps = 5
    extent = [[-2, 2], [-2, 2]]
    theta1 = 0.3
    theta2 = -0.7
    dist = TwoModeQuadratureCorrelation(theta1=theta1, theta2=theta2, extent=extent, steps=steps)
    dist.update_psi(psi)
    assert dist.data is not None
    assert dist.data.shape == (steps, steps)
    assert np.all(np.isfinite(dist.data))
    assert np.all(dist.data >= 0)
    dx1 = (extent[0][1] - extent[0][0]) / (steps - 1)
    dx2 = (extent[1][1] - extent[1][0]) / (steps - 1)
    integral = np.sum(dist.data) * dx1 * dx2
    assert integral == pytest.approx(1.0, abs=0.01)
    peak_idx = np.unravel_index(np.argmax(dist.data), dist.data.shape)
    center = steps // 2
    assert abs(peak_idx[0] - center) <= 1
    assert abs(peak_idx[1] - center) <= 1

def test_update_psi_via_update_dispatch_s3_2():
    """Ensure update() dispatches kets to update_psi and produces data."""
    N = 2
    psi = qutip.tensor(qutip.basis(N, 1), qutip.basis(N, 0))
    assert psi.isket
    steps = 4
    dist = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-3, 3], [-3, 3]], steps=steps)
    dist.update(psi)
    assert dist.data.shape == (steps, steps)
    assert np.all(np.isfinite(dist.data))
    assert np.all(dist.data >= 0)

def test_update_psi_constructor_with_ket_s3_3():
    """Constructor with a ket state should invoke update_psi."""
    N = 2
    psi = qutip.tensor(qutip.basis(N, 0), qutip.basis(N, 1))
    assert psi.isket
    steps = 3
    dist = TwoModeQuadratureCorrelation(state=psi, theta1=0.1, theta2=0.2, extent=[[-1, 1], [-1, 1]], steps=steps)
    assert dist.data is not None
    assert dist.data.shape == (steps, steps)
    assert np.all(np.isfinite(dist.data))
    assert np.all(dist.data >= 0)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.distributions import HarmonicOscillatorWaveFunction

def test_harmonic_oscillator_wave_function_init_no_psi_s4_1():
    """Cover lines 445-447 and the False branch of line 449 (psi is None)."""
    extent = [-3.0, 4.0]
    steps = 17
    omega = 2.5
    dist = HarmonicOscillatorWaveFunction(psi=None, omega=omega, extent=extent, steps=steps)
    assert isinstance(dist.xvecs, list)
    assert len(dist.xvecs) == 1
    expected = np.linspace(extent[0], extent[1], steps)
    np.testing.assert_allclose(dist.xvecs[0], expected)
    assert dist.xlabels == ['$x$']
    assert dist.omega == omega
    assert not hasattr(dist, 'data')

def test_harmonic_oscillator_wave_function_init_with_psi_s4_2(monkeypatch):
    """Cover the True branch of line 449 and line 450 (update called)."""
    calls = []

    def fake_update(self, psi):
        calls.append(psi)
        self.data = np.zeros(len(self.xvecs[0]), dtype=complex)
    monkeypatch.setattr(HarmonicOscillatorWaveFunction, 'update', fake_update, raising=True)
    sentinel_psi = object()
    dist = HarmonicOscillatorWaveFunction(psi=sentinel_psi, omega=1.0)
    assert calls == [sentinel_psi]
    assert dist.data is not None
    assert dist.data.shape == (len(dist.xvecs[0]),)

def test_harmonic_oscillator_wave_function_init_with_real_psi_s4_3():
    """Cover lines 445-450 end-to-end with a real Qobj psi."""
    qutip = pytest.importorskip('qutip')
    psi = qutip.basis(3, 0)
    dist = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, steps=11)
    assert dist.omega == 1.0
    assert dist.xlabels == ['$x$']
    assert dist.data is not None
    assert dist.data.shape == (11,)
    assert np.iscomplexobj(dist.data)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.distributions import TwoModeQuadratureCorrelation

def test_update_with_density_matrix_executes_update_rho_s5_1():
    """Passing a density matrix (not a ket) to update() must execute
    the update_rho branch (line 304)."""
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    rho = psi * psi.dag()
    assert not qutip.isket(rho)
    assert rho.isket is False
    dist = TwoModeQuadratureCorrelation(state=rho, theta1=0.1, theta2=0.2, extent=[[-2, 2], [-2, 2]], steps=10)
    assert dist.data is not None
    assert dist.data.shape == (10, 10)
    assert np.allclose(dist.data.imag, 0.0)
    assert np.all(dist.data.real >= -1e-12)
    assert dist.data.real.sum() > 0.0

def test_update_rho_directly_matches_update_dispatch_s5_2():
    """Calling update() with a density matrix should give the same result
    as calling update_rho() directly."""
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    rho = psi * psi.dag()
    dist_dispatch = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.4, extent=[[-2, 2], [-2, 2]], steps=8)
    dist_dispatch.update(rho)
    dist_direct = TwoModeQuadratureCorrelation(theta1=0.3, theta2=0.4, extent=[[-2, 2], [-2, 2]], steps=8)
    dist_direct.update_rho(rho)
    assert np.allclose(dist_dispatch.data, dist_direct.data)

def test_update_rho_does_not_mutate_input_state_s5_3():
    """update_rho must not modify the input density matrix (no state pollution)."""
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    rho = psi * psi.dag()
    rho_before = rho.full().copy()
    dist = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-2, 2], [-2, 2]], steps=6)
    dist.update(rho)
    assert np.allclose(rho.full(), rho_before)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_distribution_init_defaults_s6_1():
    dist = Distribution()
    assert dist.data is None
    assert dist.xvecs == []
    assert dist.xlabels == []

def test_distribution_init_with_data_s6_2():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(-1, 1, 3)]
    xlabels = ['x']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert dist.data is data
    assert dist.xvecs is xvecs
    assert dist.xlabels is xlabels
    np.testing.assert_array_equal(dist.data, data)
    assert dist.xlabels == ['x']

def test_distribution_init_mutable_defaults_are_shared_s6_3():
    d1 = Distribution()
    d2 = Distribution()
    assert d1.xvecs is d2.xvecs
    assert d1.xlabels is d2.xlabels
    d1.xvecs.clear()
    d1.xlabels.clear()
    assert d2.xvecs == []
    assert d2.xlabels == []

# === Segment 7 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_marginal_returns_new_distribution_s7_1():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    result = dist.marginal(dim=0)
    assert isinstance(result, Distribution)
    assert result is not dist
    np.testing.assert_array_equal(result.data, data.mean(axis=0))
    assert len(result.xvecs) == 1
    np.testing.assert_array_equal(result.xvecs[0], xvecs[0])
    assert result.xlabels == [xlabels[0]]

def test_marginal_dim_one_s7_2():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    result = dist.marginal(dim=1)
    np.testing.assert_array_equal(result.data, data.mean(axis=1))
    np.testing.assert_array_equal(result.xvecs[0], xvecs[1])
    assert result.xlabels == [xlabels[1]]

def test_marginal_default_dim_s7_3():
    data = np.arange(12, dtype=float).reshape(3, 4)
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 4)]
    xlabels = ['x', 'y']
    dist = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    result = dist.marginal()
    np.testing.assert_array_equal(result.data, data.mean(axis=0))
    np.testing.assert_array_equal(result.xvecs[0], xvecs[0])
    assert result.xlabels == [xlabels[0]]

# === Segment 8 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_project_1d_s8_1():
    data = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    xvec = np.linspace(-2, 2, 5)
    xlabel = 'x'
    dist = Distribution(data=data, xvecs=[xvec], xlabels=[xlabel])
    projected = dist.project(dim=0)
    assert isinstance(projected, Distribution)
    assert projected is not dist
    assert projected.data == data.max()
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvec)
    assert projected.xlabels == [xlabel]

def test_project_2d_axis0_s8_2():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvec0 = np.array([0.0, 1.0])
    xvec1 = np.array([10.0, 20.0, 30.0])
    dist = Distribution(data=data, xvecs=[xvec0, xvec1], xlabels=['x0', 'x1'])
    projected = dist.project(dim=0)
    assert isinstance(projected, Distribution)
    np.testing.assert_array_equal(projected.data, data.max(axis=0))
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvec0)
    assert projected.xlabels == ['x0']

def test_project_2d_axis1_s8_3():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvec0 = np.array([0.0, 1.0])
    xvec1 = np.array([10.0, 20.0, 30.0])
    dist = Distribution(data=data, xvecs=[xvec0, xvec1], xlabels=['x0', 'x1'])
    projected = dist.project(dim=1)
    assert isinstance(projected, Distribution)
    np.testing.assert_array_equal(projected.data, data.max(axis=1))
    assert len(projected.xvecs) == 1
    np.testing.assert_array_equal(projected.xvecs[0], xvec1)
    assert projected.xlabels == ['x1']

def test_project_default_dim_s8_4():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvec0 = np.array([0.0, 1.0])
    xvec1 = np.array([10.0, 20.0, 30.0])
    dist = Distribution(data=data, xvecs=[xvec0, xvec1], xlabels=['x0', 'x1'])
    projected = dist.project()
    np.testing.assert_array_equal(projected.data, data.max(axis=0))
    np.testing.assert_array_equal(projected.xvecs[0], xvec0)
    assert projected.xlabels == ['x0']

def test_project_does_not_mutate_original_s8_5():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvec0 = np.array([0.0, 1.0])
    xvec1 = np.array([10.0, 20.0, 30.0])
    dist = Distribution(data=data, xvecs=[xvec0, xvec1], xlabels=['x0', 'x1'])
    original_data = dist.data.copy()
    original_xvecs = [v.copy() for v in dist.xvecs]
    original_xlabels = list(dist.xlabels)
    dist.project(dim=0)
    np.testing.assert_array_equal(dist.data, original_data)
    for got, exp in zip(dist.xvecs, original_xvecs):
        np.testing.assert_array_equal(got, exp)
    assert dist.xlabels == original_xlabels
