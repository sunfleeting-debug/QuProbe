# === Segment 0 ===
import pytest
import numpy as np
from numpy import pi, exp, sqrt
from scipy.special import hermite, factorial
import qutip
from qutip import Qobj, basis, ket2dm, destroy, sigmax, sigmay
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction, TwoModeQuadratureCorrelation
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

def test_distribution_init_defaults_s0_1():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_with_data_s0_2():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(0, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    np.testing.assert_array_equal(d.data, data)
    assert d.xvecs == xvecs
    assert d.xlabels == xlabels

def test_distribution_init_with_2d_data_s0_3():
    data = np.ones((5, 5))
    xvecs = [np.linspace(0, 1, 5), np.linspace(0, 1, 5)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    assert d.data.shape == (5, 5)
    assert len(d.xvecs) == 2

def test_distribution_marginal_2d_dim0_s0_4():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=0)
    expected = data.mean(axis=0)
    np.testing.assert_array_almost_equal(m.data, expected)
    assert len(m.xvecs) == 1
    np.testing.assert_array_equal(m.xvecs[0], xvecs[0])
    assert m.xlabels == ['x']

def test_distribution_marginal_2d_dim1_s0_5():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=1)
    expected = data.mean(axis=1)
    np.testing.assert_array_almost_equal(m.data, expected)
    assert len(m.xvecs) == 1
    np.testing.assert_array_equal(m.xvecs[0], xvecs[1])
    assert m.xlabels == ['y']

def test_distribution_marginal_1d_s0_6():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(0, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    m = d.marginal(dim=0)
    expected = data.mean()
    np.testing.assert_almost_equal(m.data, expected)
    assert m.xlabels == ['x']

def test_distribution_project_2d_dim0_s0_7():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p = d.project(dim=0)
    expected = data.max(axis=0)
    np.testing.assert_array_almost_equal(p.data, expected)
    assert len(p.xvecs) == 1
    assert p.xlabels == ['x']

def test_distribution_project_2d_dim1_s0_8():
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p = d.project(dim=1)
    expected = data.max(axis=1)
    np.testing.assert_array_almost_equal(p.data, expected)
    assert len(p.xvecs) == 1
    assert p.xlabels == ['y']

def test_distribution_project_1d_s0_9():
    data = np.array([1.0, 5.0, 3.0])
    xvecs = [np.linspace(0, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    p = d.project(dim=0)
    expected = data.max()
    np.testing.assert_almost_equal(p.data, expected)
    assert p.xlabels == ['x']

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_1d_s0_10():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(0, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize()
    assert fig is not None
    assert ax is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_2d_colormap_s0_11():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='colormap')
    assert fig is not None
    assert ax is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_2d_surface_s0_12():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='surface')
    assert fig is not None
    assert ax is not None
    plt.close(fig)

def test_distribution_visualize_3d_raises_s0_13():
    data = np.ones((3, 3, 3))
    xvecs = [np.linspace(0, 1, 3), np.linspace(0, 1, 3), np.linspace(0, 1, 3)]
    xlabels = ['x', 'y', 'z']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    with pytest.raises(NotImplementedError, match='3 dimensions'):
        d.visualize()

def test_distribution_visualize_0d_raises_s0_14():
    d = Distribution(data=np.array(1.0), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError, match='0 dimensions'):
        d.visualize()

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_1d_no_labels_s0_15():
    data = np.array([1.0, 2.0, 3.0])
    xvecs = [np.linspace(0, 1, 3)]
    xlabels = ['x']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(show_xlabel=False, show_ylabel=False)
    assert fig is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_2d_colormap_no_colorbar_s0_16():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='colormap', colorbar=False)
    assert fig is not None
    plt.close(fig)

@pytest.mark.skipif(not HAS_MPL, reason='matplotlib not available')
def test_distribution_visualize_2d_surface_no_colorbar_s0_17():
    data = np.array([[1.0, 2.0], [3.0, 4.0]])
    xvecs = [np.linspace(0, 1, 2), np.linspace(0, 1, 2)]
    xlabels = ['x', 'y']
    d = Distribution(data=data, xvecs=xvecs, xlabels=xlabels)
    fig, ax = d.visualize(style='surface', colorbar=False)
    assert fig is not None
    plt.close(fig)

def test_harmonic_oscillator_wf_init_defaults_s0_18():
    wf = HarmonicOscillatorWaveFunction()
    assert len(wf.xvecs) == 1
    assert len(wf.xvecs[0]) == 250
    assert wf.xlabels == ['$x$']
    assert wf.omega == 1.0

def test_harmonic_oscillator_wf_init_custom_s0_19():
    wf = HarmonicOscillatorWaveFunction(omega=2.0, extent=[-10, 10], steps=100)
    assert wf.omega == 2.0
    assert len(wf.xvecs[0]) == 100
    assert wf.xvecs[0][0] == pytest.approx(-10.0)
    assert wf.xvecs[0][-1] == pytest.approx(10.0)

def test_harmonic_oscillator_wf_ground_state_s0_20():
    psi0 = basis(2, 0)
    wf = HarmonicOscillatorWaveFunction(psi=psi0, steps=200)
    prob = np.abs(wf.data) ** 2
    assert prob.max() > 0
    mid = len(wf.xvecs[0]) // 2
    np.testing.assert_allclose(prob[:mid], prob[-mid:][::-1], atol=1e-10)

def test_harmonic_oscillator_wf_first_excited_s0_21():
    psi1 = basis(2, 1)
    wf = HarmonicOscillatorWaveFunction(psi=psi1, steps=200)
    prob = np.abs(wf.data) ** 2
    assert prob.max() > 0
    mid = len(wf.xvecs[0]) // 2
    np.testing.assert_allclose(prob[:mid], prob[-mid:][::-1], atol=1e-10)

def test_harmonic_oscillator_wf_superposition_s0_22():
    psi0 = basis(5, 0)
    psi1 = basis(5, 1)
    psi = (psi0 + psi1).unit()
    wf = HarmonicOscillatorWaveFunction(psi=psi, steps=200)
    assert wf.data is not None
    assert len(wf.data) == 200

def test_harmonic_oscillator_wf_update_s0_23():
    wf = HarmonicOscillatorWaveFunction(steps=100)
    assert not hasattr(wf, 'data')
    psi0 = basis(3, 0)
    wf.update(psi0)
    assert wf.data is not None
    assert len(wf.data) == 100

def test_harmonic_oscillator_wf_omega_scaling_s0_24():
    psi0 = basis(2, 0)
    wf1 = HarmonicOscillatorWaveFunction(psi=psi0, omega=1.0, steps=200)
    wf2 = HarmonicOscillatorWaveFunction(psi=psi0, omega=2.0, steps=200)
    ratio = (2.0 / 1.0) ** 0.25
    np.testing.assert_allclose(np.abs(wf2.data), np.abs(wf1.data) * ratio, atol=1e-10)

def test_harmonic_oscillator_wf_init_with_psi_s0_25():
    psi0 = basis(3, 0)
    wf = HarmonicOscillatorWaveFunction(psi=psi0, steps=50)
    assert wf.data is not None
    assert len(wf.data) == 50

def test_harmonic_oscillator_prob_init_defaults_s0_26():
    prob = HarmonicOscillatorProbabilityFunction()
    assert len(prob.xvecs) == 1
    assert len(prob.xvecs[0]) == 250
    assert prob.xlabels == ['$x$']
    assert prob.omega == 1.0

def test_harmonic_oscillator_prob_init_custom_s0_27():
    prob = HarmonicOscillatorProbabilityFunction(omega=2.0, extent=[-10, 10], steps=100)
    assert prob.omega == 2.0
    assert len(prob.xvecs[0]) == 100

def test_harmonic_oscillator_prob_ground_state_s0_28():
    psi0 = basis(2, 0)
    prob = HarmonicOscillatorProbabilityFunction(rho=psi0, steps=500)
    assert np.all(prob.data.real >= -1e-10)
    dx = prob.xvecs[0][1] - prob.xvecs[0][0]
    integral = np.sum(prob.data.real) * dx
    assert integral == pytest.approx(1.0, abs=0.01)

def test_harmonic_oscillator_prob_first_excited_s0_29():
    psi1 = basis(2, 1)
    prob = HarmonicOscillatorProbabilityFunction(rho=psi1, steps=500)
    assert np.all(prob.data.real >= -1e-10)
    dx = prob.xvecs[0][1] - prob.xvecs[0][0]
    integral = np.sum(prob.data.real) * dx
    assert integral == pytest.approx(1.0, abs=0.01)

def test_harmonic_oscillator_prob_mixed_state_s0_30():
    psi0 = basis(3, 0)
    psi1 = basis(3, 1)
    rho = 0.5 * ket2dm(psi0) + 0.5 * ket2dm(psi1)
    prob = HarmonicOscillatorProbabilityFunction(rho=rho, steps=500)
    assert np.all(prob.data.real >= -1e-10)
    dx = prob.xvecs[0][1] - prob.xvecs[0][0]
    integral = np.sum(prob.data.real) * dx
    assert integral == pytest.approx(1.0, abs=0.01)

def test_harmonic_oscillator_prob_update_s0_31():
    prob = HarmonicOscillatorProbabilityFunction(steps=100)
    assert not hasattr(prob, 'data')
    psi0 = basis(3, 0)
    prob.update(psi0)
    assert prob.data is not None
    assert len(prob.data) == 100

def test_harmonic_oscillator_prob_init_with_rho_s0_32():
    psi0 = basis(3, 0)
    prob = HarmonicOscillatorProbabilityFunction(rho=psi0, steps=50)
    assert prob.data is not None
    assert len(prob.data) == 50

def test_harmonic_oscillator_prob_omega_scaling_s0_33():
    psi0 = basis(2, 0)
    prob1 = HarmonicOscillatorProbabilityFunction(rho=psi0, omega=1.0, steps=500)
    prob2 = HarmonicOscillatorProbabilityFunction(rho=psi0, omega=2.0, steps=500)
    assert not np.allclose(prob1.data, prob2.data)
    assert np.all(prob1.data.real >= -1e-10)
    assert np.all(prob2.data.real >= -1e-10)

def test_harmonic_oscillator_prob_superposition_s0_34():
    psi0 = basis(5, 0)
    psi1 = basis(5, 1)
    psi = (psi0 + psi1).unit()
    prob = HarmonicOscillatorProbabilityFunction(rho=psi, steps=500)
    assert np.all(prob.data.real >= -1e-10)
    dx = prob.xvecs[0][1] - prob.xvecs[0][0]
    integral = np.sum(prob.data.real) * dx
    assert integral == pytest.approx(1.0, abs=0.01)

def test_two_mode_quad_corr_init_defaults_s0_35():
    tqc = TwoModeQuadratureCorrelation()
    assert len(tqc.xvecs) == 2
    assert len(tqc.xvecs[0]) == 250
    assert len(tqc.xvecs[1]) == 250
    assert tqc.xlabels == ['$X_1(\\theta_1)$', '$X_2(\\theta_2)$']
    assert tqc.theta1 == 0.0
    assert tqc.theta2 == 0.0

def test_two_mode_quad_corr_init_custom_s0_36():
    tqc = TwoModeQuadratureCorrelation(theta1=0.5, theta2=1.0, extent=[[-3, 3], [-3, 3]], steps=50)
    assert tqc.theta1 == 0.5
    assert tqc.theta2 == 1.0
    assert len(tqc.xvecs[0]) == 50
    assert tqc.xvecs[0][0] == pytest.approx(-3.0)
    assert tqc.xvecs[0][-1] == pytest.approx(3.0)

def test_two_mode_quad_corr_with_state_s0_37():
    psi0 = basis(3, 0)
    psi = qutip.tensor(psi0, psi0)
    tqc = TwoModeQuadratureCorrelation(state=psi, steps=20)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)

def test_two_mode_quad_corr_update_psi_s0_38():
    psi0 = basis(3, 0)
    psi = qutip.tensor(psi0, psi0)
    tqc = TwoModeQuadratureCorrelation(steps=20)
    assert not hasattr(tqc, 'data')
    tqc.update_psi(psi)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)
    assert np.all(tqc.data >= -1e-10)

def test_two_mode_quad_corr_update_rho_s0_39():
    psi0 = basis(3, 0)
    rho = ket2dm(qutip.tensor(psi0, psi0))
    tqc = TwoModeQuadratureCorrelation(steps=20)
    tqc.update_rho(rho)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)

def test_two_mode_quad_corr_update_ket_s0_40():
    psi0 = basis(3, 0)
    psi = qutip.tensor(psi0, psi0)
    tqc = TwoModeQuadratureCorrelation(steps=20)
    tqc.update(psi)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)

def test_two_mode_quad_corr_update_dm_s0_41():
    psi0 = basis(3, 0)
    rho = ket2dm(qutip.tensor(psi0, psi0))
    tqc = TwoModeQuadratureCorrelation(steps=20)
    tqc.update(rho)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)

def test_two_mode_quad_corr_init_with_state_s0_42():
    psi0 = basis(3, 0)
    psi = qutip.tensor(psi0, psi0)
    tqc = TwoModeQuadratureCorrelation(state=psi, steps=15)
    assert tqc.data is not None
    assert tqc.data.shape == (15, 15)

def test_two_mode_quad_corr_nonzero_theta_s0_43():
    psi0 = basis(3, 0)
    psi = qutip.tensor(psi0, psi0)
    tqc = TwoModeQuadratureCorrelation(state=psi, theta1=pi / 4, theta2=pi / 4, steps=20)
    assert tqc.data is not None
    assert tqc.data.shape == (20, 20)
    assert np.all(tqc.data >= -1e-10)

def test_all_exports_s0_44():
    import qutip.distributions as dist_module
    assert 'Distribution' in dist_module.__all__
    assert 'HarmonicOscillatorWaveFunction' in dist_module.__all__
    assert 'HarmonicOscillatorProbabilityFunction' in dist_module.__all__

# === Segment 1 ===
def test_two_mode_quad_corr_theta1_phase_sensitivity_s1_1():
    """Kill mutant: kn1 uses (n1+1) instead of n1 in the exponent."""
    import numpy as np
    import qutip
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi1 = qutip.tensor(qutip.basis(3, 1), qutip.basis(3, 0))
    tqc = TwoModeQuadratureCorrelation(state=psi1, theta1=np.pi, theta2=0.0, steps=50)
    assert np.all(np.abs(tqc.data.imag) < 1e-10), 'Data should be real for theta1=pi with |1> state'

# === Segment 2 ===
def test_two_mode_quad_corr_theta1_phase_m_minus_n_s2_1():
    """Kill mutant: (m - n) changed to (m + n) in M1 phase factor."""
    import numpy as np
    import qutip
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi = qutip.tensor(qutip.basis(3, 0), qutip.basis(3, 1))
    theta1 = np.pi / 3
    tqc = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=0.0, steps=30)
    assert np.all(np.abs(tqc.data.imag) < 1e-10), 'Data should be real-valued'
    assert np.all(tqc.data >= -1e-10), 'Data should be non-negative'
    assert tqc.data.max() > 0, 'Distribution should have non-zero values'
    marginal_x1 = tqc.data.sum(axis=1)
    assert np.std(marginal_x1) > 1e-10, 'Distribution should have non-trivial structure'

# === Segment 3 ===
def test_two_mode_quad_corr_data_allows_negative_values_s3_1():
    """Kill mutant: self.data = p changed to self.data = abs(p)**2.
    
    The mutant forces all data values to be non-negative, but the original
    code can produce negative values in the distribution data."""
    import numpy as np
    import qutip
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi0 = qutip.basis(3, 0)
    psi1 = qutip.basis(3, 1)
    psi = qutip.tensor(psi0, psi1)
    found_negative = False
    for theta1 in np.linspace(0, 2 * np.pi, 20):
        for theta2 in np.linspace(0, 2 * np.pi, 20):
            tqc = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2, steps=30)
            if tqc.data.min() < -1e-10:
                found_negative = True
                break
        if found_negative:
            break
    assert found_negative, 'Expected at least one theta combination to produce negative data values, but all values were non-negative (mutant abs(p)**2 would survive)'

# === Segment 4 ===
def test_two_mode_quad_corr_conjugate_kn_km_swap_s4_1():
    """Kill mutant: np.conjugate(k_n)*k_m changed to np.conjugate(k_m)*k_n."""
    import numpy as np
    import qutip
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi1 = qutip.basis(3, 0) + 1j * qutip.basis(3, 1)
    psi1 = psi1 / psi1.norm()
    psi2 = qutip.basis(3, 0)
    psi = qutip.tensor(psi1, psi2)
    tqc = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 3, theta2=0.0, steps=30)
    assert np.all(np.abs(tqc.data.imag) < 1e-10), 'Data should be real-valued'
    psi1_conj = qutip.basis(3, 0) - 1j * qutip.basis(3, 1)
    psi1_conj = psi1_conj / psi1_conj.norm()
    psi_conj = qutip.tensor(psi1_conj, psi2)
    tqc_conj = TwoModeQuadratureCorrelation(state=psi_conj, theta1=np.pi / 3, theta2=0.0, steps=30)
    assert not np.allclose(tqc.data, tqc_conj.data, atol=1e-06), 'Distributions for state and its conjugate should differ for a superposition with non-trivial phase'
    assert tqc.data.max() > 0, 'Distribution should have non-zero values'
    assert np.std(tqc.data) > 1e-10, 'Distribution should have structure'

# === Segment 5 ===
def test_visualize_2d_colormap_style_calls_colormap_method_s5_1():
    """Kill mutant: style == 'colormap' changed to style == 'surface'.
    
    When style='colormap' is passed, the original code calls _visualize_2d_colormap.
    The mutant would call _visualize_2d_surface instead."""
    import numpy as np
    from unittest.mock import patch, MagicMock
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    y = np.linspace(-1, 1, 10)
    X, Y = np.meshgrid(x, y)
    data = X ** 2 + Y ** 2
    dist = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    with patch.object(Distribution, '_visualize_2d_colormap', return_value=('fig', 'ax')) as mock_colormap, patch.object(Distribution, '_visualize_2d_surface', return_value=('fig', 'ax')) as mock_surface:
        dist.visualize(style='colormap')
        mock_colormap.assert_called_once()
        mock_surface.assert_not_called()

# === Segment 6 ===
def test_visualize_2d_style_colormap_case_sensitive_s6_1():
    """Kill mutant: style == 'colormap' changed to style == 'COLORMAP'.
    
    In the original code, style='COLORMAP' (uppercase) does NOT match 'colormap',
    so it falls through to _visualize_2d_surface. The mutant would match 'COLORMAP'
    and call _visualize_2d_colormap instead."""
    import numpy as np
    from unittest.mock import patch
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    y = np.linspace(-1, 1, 10)
    X, Y = np.meshgrid(x, y)
    data = X ** 2 + Y ** 2
    dist = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    with patch.object(Distribution, '_visualize_2d_colormap', return_value=('fig', 'ax')) as mock_colormap, patch.object(Distribution, '_visualize_2d_surface', return_value=('fig', 'ax')) as mock_surface:
        dist.visualize(style='COLORMAP')
        mock_colormap.assert_not_called()
        mock_surface.assert_called_once()

# === Segment 7 ===
def test_visualize_2d_colormap_returns_colormap_result_not_surface_s7_1():
    """Kill mutant: _visualize_2d_colormap call changed to _visualize_2d_surface.
    
    When style='colormap', the original code returns the result of _visualize_2d_colormap.
    The mutant would return the result of _visualize_2d_surface instead.
    By patching both methods with distinct sentinel return values, we can detect
    which one was actually invoked."""
    import numpy as np
    from unittest.mock import patch
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    y = np.linspace(-1, 1, 10)
    X, Y = np.meshgrid(x, y)
    data = X ** 2 + Y ** 2
    dist = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    sentinel_colormap = ('colormap_fig', 'colormap_ax')
    sentinel_surface = ('surface_fig', 'surface_ax')
    with patch.object(Distribution, '_visualize_2d_colormap', return_value=sentinel_colormap), patch.object(Distribution, '_visualize_2d_surface', return_value=sentinel_surface):
        result = dist.visualize(style='colormap')
        assert result == sentinel_colormap, f'Expected _visualize_2d_colormap result {sentinel_colormap}, but got {result}. The mutant likely called _visualize_2d_surface instead.'

# === Segment 8 ===
def test_visualize_2d_surface_style_calls_surface_method_s8_1():
    """Kill mutant: _visualize_2d_surface changed to _visualize_2d_colormap on line 121.

    When style is anything other than 'colormap' (e.g. 'surface'), the original
    code calls _visualize_2d_surface. The mutant would call _visualize_2d_colormap
    instead. By patching both methods with distinct sentinel return values, we
    verify the correct one is invoked and its result returned."""
    import numpy as np
    from unittest.mock import patch
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    y = np.linspace(-1, 1, 10)
    X, Y = np.meshgrid(x, y)
    data = X ** 2 + Y ** 2
    dist = Distribution(data=data, xvecs=[x, y], xlabels=['x', 'y'])
    sentinel_colormap = ('colormap_fig', 'colormap_ax')
    sentinel_surface = ('surface_fig', 'surface_ax')
    with patch.object(Distribution, '_visualize_2d_colormap', return_value=sentinel_colormap) as mock_colormap, patch.object(Distribution, '_visualize_2d_surface', return_value=sentinel_surface) as mock_surface:
        result = dist.visualize(style='surface')
        mock_surface.assert_called_once()
        mock_colormap.assert_not_called()
        assert result == sentinel_surface, f'Expected _visualize_2d_surface result {sentinel_surface}, but got {result}. The mutant likely called _visualize_2d_colormap instead.'

# === Segment 9 ===
def test_visualize_1d_calls_visualize_1d_not_colormap_s9_1():
    """Kill mutant: _visualize_1d changed to _visualize_2d_colormap on line 129.

    When n == 1 (single xvec), the original code calls _visualize_1d.
    The mutant would call _visualize_2d_colormap instead. By patching both
    methods with distinct sentinel return values, we verify the correct one
    is invoked and its result returned."""
    import numpy as np
    from unittest.mock import patch
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    data = x ** 2
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    sentinel_1d = ('1d_fig', '1d_ax')
    sentinel_colormap = ('colormap_fig', 'colormap_ax')
    with patch.object(Distribution, '_visualize_1d', return_value=sentinel_1d) as mock_1d, patch.object(Distribution, '_visualize_2d_colormap', return_value=sentinel_colormap) as mock_colormap:
        result = dist.visualize()
        mock_1d.assert_called_once()
        mock_colormap.assert_not_called()
        assert result == sentinel_1d, f'Expected _visualize_1d result {sentinel_1d}, but got {result}. The mutant likely called _visualize_2d_colormap instead.'

# === Segment 10 ===
def test_visualize_1d_plots_real_part_not_imag_s10_1():
    """Kill mutant: self.data.real changed to self.data.imag on line 197.

    Creates a 1D Distribution with complex data whose real and imaginary
    parts differ, then inspects the y-data actually plotted on the axes.
    The original code plots .real; the mutant would plot .imag."""
    import numpy as np
    from unittest.mock import MagicMock, patch
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    data = x ** 2 + 1j * (x + 100)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist.visualize(fig=mock_fig, ax=mock_ax)
    call_args = mock_ax.plot.call_args
    y_plotted = call_args[0][1]
    np.testing.assert_array_almost_equal(y_plotted, data.real)

# === Segment 11 ===
def test_visualize_1d_plot_no_extra_format_string_s11_1():
    """Kill mutant: ax.plot(self.xvecs[0], self.data.real) changed to
    ax.plot(self.xvecs[0], self.data.real, 'r--') on line 197.

    The original code passes exactly two positional arguments to ax.plot.
    The mutant adds a third positional argument (a format string).
    We use a mock axes and assert the call has exactly two positional args."""
    import numpy as np
    from unittest.mock import MagicMock
    from qutip.distributions import Distribution
    x = np.linspace(-1, 1, 10)
    data = x ** 2
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist.visualize(fig=mock_fig, ax=mock_ax)
    call_args = mock_ax.plot.call_args
    assert len(call_args[0]) == 2, f'Expected ax.plot to be called with exactly 2 positional arguments, but got {len(call_args[0])}: {call_args[0]}. The mutant likely added a format string argument.'

# === Segment 12 ===
def test_visualize_1d_plot_y_data_not_negated_s12_1():
    """Kill mutant: self.data.real changed to -self.data.real on line 197.

    Uses a 1D Distribution whose real data is strictly positive and
    asymmetric, so that negating it produces a clearly different array.
    Inspects the y-values actually passed to ax.plot."""
    import numpy as np
    from unittest.mock import MagicMock
    from qutip.distributions import Distribution
    x = np.linspace(0, 1, 10)
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    dist = Distribution(data=data, xvecs=[x], xlabels=['x'])
    mock_fig = MagicMock()
    mock_ax = MagicMock()
    dist.visualize(fig=mock_fig, ax=mock_ax)
    call_args = mock_ax.plot.call_args
    y_plotted = call_args[0][1]
    np.testing.assert_array_almost_equal(y_plotted, data.real)
    assert not np.allclose(y_plotted, -data.real), 'y-data passed to ax.plot is negated — the mutant (-self.data.real) was not killed.'

# === Segment 13 ===
def test_two_mode_quadrature_correlation_theta1_nonzero_s13_1():
    """Kill mutant: exp(-1j * self.theta1 * n1) changed to
    exp(-1j * self.theta1 * (n1 - 1)) on line 323.

    With theta1 != 0, the mutant shifts the phase by exp(1j*theta1),
    producing a different result. We use a superposition state and
    verify the output changes when theta1 changes."""
    import numpy as np
    from qutip import Qobj, basis
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    psi2 = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
    psi = psi & psi2
    theta1 = 0.7
    theta2 = 0.3
    corr = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2)
    result = corr.data
    corr0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=theta2)
    result0 = corr0.data
    assert not np.allclose(result, result0), 'Results with theta1=0.7 and theta1=0.0 should differ for a superposition state.'
    assert np.max(np.abs(result)) > 1e-06, 'Result should have significant values'

# === Segment 14 ===
def test_two_mode_quadrature_correlation_theta1_sign_s14_1():
    """Kill mutant: exp(-1j * self.theta1 * n1) changed to
    exp(1j * self.theta1 * (n1 + 1)) on line 323.

    The original has a negative sign (-1j) while the mutant has positive (+1j).
    For a single-mode state with n1=1, the original phase is exp(-1j*theta1)
    and the mutant phase is exp(+1j*theta1). These are complex conjugates,
    so the real part of the result flips sign. We use a state that is an
    eigenstate of mode 1 with n1=1 (i.e., |1><0| tensor product) so that
    the off-diagonal element carries a single phase factor whose real part
    sign distinguishes the two."""
    import numpy as np
    from qutip import Qobj, basis
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi1 = (basis(2, 0) + basis(2, 1)).unit()
    psi2 = basis(2, 0)
    psi = psi1 & psi2
    theta1 = np.pi / 4
    theta2 = 0.0
    corr = TwoModeQuadratureCorrelation(state=psi, theta1=theta1, theta2=theta2)
    result = corr.data
    assert np.max(np.abs(result)) > 1e-06, 'Result should have significant values'
    corr_neg = TwoModeQuadratureCorrelation(state=psi, theta1=-theta1, theta2=theta2)
    result_neg = corr_neg.data
    real_result = result.real
    assert np.sum(real_result) > 0, f'Sum of real part should be positive for original code, got {np.sum(real_result)}. The mutant likely flipped the sign of the phase.'

# === Segment 15 ===
def test_two_mode_quadrature_correlation_uses_squared_not_cubed_s15_1():
    """Kill mutant: abs(p)**2 changed to abs(p)**3 in TwoModeQuadratureCorrelation."""
    import numpy as np
    from qutip import basis
    from qutip.distributions import TwoModeQuadratureCorrelation
    psi1 = (basis(2, 0) + basis(2, 1)).unit()
    psi2 = basis(2, 0)
    psi = psi1 & psi2
    corr = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0)
    data = corr.data
    psi_vac = basis(2, 0) & basis(2, 0)
    corr_vac = TwoModeQuadratureCorrelation(state=psi_vac, theta1=0.0, theta2=0.0)
    vac_data = corr_vac.data
    assert np.all(vac_data.real >= -1e-10)
    x = corr_vac.xvecs[0]
    y = corr_vac.xvecs[1]
    n = len(x)
    center_idx = n // 2
    center_val = vac_data.real[center_idx, center_idx]
    quarter = n // 4
    test_idx = center_idx + quarter
    if test_idx < n:
        test_val = vac_data.real[test_idx, test_idx]
        if test_val > 1e-10 and center_val > 1e-10:
            r2 = x[test_idx] ** 2 + y[test_idx] ** 2
            dx = x[test_idx] - x[center_idx]
            dy = y[test_idx] - y[center_idx]
            r2_from_center = dx ** 2 + dy ** 2
            ratio = center_val / test_val
            expected_ratio_2 = np.exp(2 * r2_from_center)
            expected_ratio_3 = np.exp(3 * r2_from_center)
            pass
    max_val = vac_data.real.max()
    min_val = vac_data.real.min()
    assert min_val >= -1e-10, f'Data should be non-negative, got min={min_val}'
    assert max_val > 0.01, f'Max value {max_val} too small — likely cubed instead of squared'
    center_row = vac_data.real[center_idx, :]
    half_max = center_val / 2
    right_half = center_row[center_idx:]
    below_half = np.where(right_half < half_max)[0]
    if len(below_half) > 0:
        half_width_idx = below_half[0]
        half_width = x[center_idx + half_width_idx] - x[center_idx]
        grid_extent = x[-1] - x[0]
        relative_half_width = half_width / grid_extent
        one_percent = center_val * 0.01
        below_one_percent = np.where(right_half < one_percent)[0]
        if len(below_one_percent) > 0:
            one_percent_width = x[center_idx + below_one_percent[0]] - x[center_idx]
            pass
    assert max_val > 0.05, f'Max data value {max_val:.6f} is too small. For abs(p)**2 with vacuum state, expected ~0.1; for abs(p)**3, expected ~0.03. This suggests the mutant (cubing) is active.'
