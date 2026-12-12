# === Segment 0 ===
import numpy as np
import pytest
from qutip import basis, coherent, fock, ket2dm, sigmax, thermal_dm
from qutip.distributions import Distribution, HarmonicOscillatorProbabilityFunction, HarmonicOscillatorWaveFunction, TwoModeQuadratureCorrelation

def test_distribution_init_defaults_s0_1_s0_1_s0_1():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_init_with_data_s0_2_s0_2_s0_2():
    data = np.linspace(0, 1, 10)
    xvec = np.linspace(-5, 5, 10)
    d = Distribution(data=data, xvecs=[xvec], xlabels=['x'])
    assert d.data is data
    assert len(d.xvecs) == 1
    assert d.xlabels == ['x']

def test_distribution_marginal_1d_s0_3_s0_3_s0_3():
    data = np.arange(20, dtype=float).reshape(4, 5)
    x0 = np.linspace(-1, 1, 4)
    x1 = np.linspace(-2, 2, 5)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    m = d.marginal(dim=0)
    assert isinstance(m, Distribution)
    np.testing.assert_allclose(m.data, data.mean(axis=0))
    np.testing.assert_allclose(m.xvecs[0], x0)
    assert m.xlabels == ['a']

def test_distribution_marginal_dim1_s0_4_s0_4_s0_4():
    data = np.arange(20, dtype=float).reshape(4, 5)
    x0 = np.linspace(-1, 1, 4)
    x1 = np.linspace(-2, 2, 5)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    m = d.marginal(dim=1)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    np.testing.assert_allclose(m.xvecs[0], x1)
    assert m.xlabels == ['b']

def test_distribution_project_1d_s0_5_s0_5_s0_5():
    data = np.arange(20, dtype=float).reshape(4, 5)
    x0 = np.linspace(-1, 1, 4)
    x1 = np.linspace(-2, 2, 5)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    p = d.project(dim=0)
    assert isinstance(p, Distribution)
    np.testing.assert_allclose(p.data, data.max(axis=0))
    np.testing.assert_allclose(p.xvecs[0], x0)
    assert p.xlabels == ['a']

def test_distribution_project_dim1_s0_6_s0_6_s0_6():
    data = np.arange(20, dtype=float).reshape(4, 5)
    x0 = np.linspace(-1, 1, 4)
    x1 = np.linspace(-2, 2, 5)
    d = Distribution(data=data, xvecs=[x0, x1], xlabels=['a', 'b'])
    p = d.project(dim=1)
    np.testing.assert_allclose(p.data, data.max(axis=1))
    np.testing.assert_allclose(p.xvecs[0], x1)
    assert p.xlabels == ['b']

def test_distribution_visualize_unsupported_dim_s0_7_s0_7_s0_7():
    d = Distribution(data=np.zeros((2, 2, 2)), xvecs=[np.arange(2)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_howf_init_defaults_s0_8_s0_8_s0_8():
    howf = HarmonicOscillatorWaveFunction()
    assert not hasattr(howf, 'data') or howf.data is None
    assert howf.omega == 1.0
    assert len(howf.xvecs) == 1
    assert howf.xlabels == ['$x$']

def test_howf_init_with_psi_s0_9_s0_9_s0_9():
    psi = basis(5, 0)
    howf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=100)
    assert howf.data is not None
    assert howf.data.shape == (100,)
    assert np.iscomplexobj(howf.data)

def test_howf_update_ground_state_s0_10_s0_10_s0_10():
    psi = basis(5, 0)
    howf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=200)
    x = howf.xvecs[0]
    idx0 = np.argmin(np.abs(x))
    assert howf.data[idx0].real > 0
    norm = np.trapezoid(np.abs(howf.data) ** 2, x)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_howf_update_superposition_s0_11_s0_11_s0_11():
    psi = (basis(5, 0) + basis(5, 1)).unit()
    howf = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=200)
    x = howf.xvecs[0]
    norm = np.trapezoid(np.abs(howf.data) ** 2, x)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_howf_omega_scaling_s0_12_s0_12_s0_12():
    psi = basis(5, 0)
    howf1 = HarmonicOscillatorWaveFunction(psi=psi, omega=1.0, extent=[-5, 5], steps=100)
    howf2 = HarmonicOscillatorWaveFunction(psi=psi, omega=4.0, extent=[-5, 5], steps=100)
    ratio = howf2.data / howf1.data
    np.testing.assert_allclose(ratio.real, 4.0 ** 0.25, rtol=1e-10)

def test_hopf_init_defaults_s0_13_s0_13_s0_13():
    hopf = HarmonicOscillatorProbabilityFunction()
    assert not hasattr(hopf, 'data') or hopf.data is None
    assert hopf.omega == 1.0
    assert len(hopf.xvecs) == 1
    assert hopf.xlabels == ['$x$']

def test_hopf_init_with_rho_s0_14_s0_14_s0_14():
    rho = ket2dm(basis(5, 0))
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=100)
    assert hopf.data is not None
    assert hopf.data.shape == (100,)

def test_hopf_update_ground_state_normalization_s0_15_s0_15_s0_15():
    rho = ket2dm(basis(5, 0))
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=300)
    x = hopf.xvecs[0]
    norm = np.trapezoid(hopf.data.real, x)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_hopf_update_accepts_ket_s0_16_s0_16_s0_16():
    psi = basis(5, 0)
    hopf = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-5, 5], steps=200)
    assert hopf.data is not None
    x = hopf.xvecs[0]
    norm = np.trapezoid(hopf.data.real, x)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_hopf_update_thermal_state_s0_17_s0_17_s0_17():
    rho = thermal_dm(5, 1.0)
    hopf = HarmonicOscillatorProbabilityFunction(rho=rho, omega=1.0, extent=[-5, 5], steps=200)
    x = hopf.xvecs[0]
    norm = np.trapezoid(hopf.data.real, x)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_hopf_update_coherent_state_s0_18_s0_18_s0_18():
    psi = coherent(10, 1.0)
    hopf = HarmonicOscillatorProbabilityFunction(rho=psi, omega=1.0, extent=[-5, 5], steps=300)
    x = hopf.xvecs[0]
    norm = np.trapezoid(hopf.data.real, x)
    assert norm == pytest.approx(1.0, abs=0.01)
    peak_x = x[np.argmax(hopf.data.real)]
    assert peak_x == pytest.approx(np.sqrt(2.0), abs=0.3)

def test_tmqc_init_defaults_s0_19_s0_19_s0_19():
    tmqc = TwoModeQuadratureCorrelation()
    assert not hasattr(tmqc, 'data') or tmqc.data is None
    assert tmqc.theta1 == 0.0
    assert tmqc.theta2 == 0.0
    assert len(tmqc.xvecs) == 2
    assert len(tmqc.xlabels) == 2

def test_tmqc_init_with_state_s0_20_s0_20_s0_20():
    psi = basis([5, 5], [0, 0])
    tmqc = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=50)
    assert tmqc.data is not None
    assert tmqc.data.shape == (50, 50)

def test_tmqc_update_psi_normalization_s0_21_s0_21_s0_21():
    psi = basis([5, 5], [0, 0])
    tmqc = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=100)
    x0 = tmqc.xvecs[0]
    x1 = tmqc.xvecs[1]
    norm = np.trapezoid(np.trapezoid(tmqc.data.real, x1, axis=1), x0)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_tmqc_update_rho_normalization_s0_22_s0_22_s0_22():
    psi = basis([5, 5], [0, 0])
    rho = ket2dm(psi)
    tmqc = TwoModeQuadratureCorrelation(state=rho, theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=100)
    x0 = tmqc.xvecs[0]
    x1 = tmqc.xvecs[1]
    norm = np.trapezoid(np.trapezoid(tmqc.data.real, x1, axis=1), x0)
    assert norm == pytest.approx(1.0, abs=0.01)

def test_tmqc_theta_effect_s0_23_s0_23_s0_23():
    psi = basis([5, 5], [0, 0])
    tmqc0 = TwoModeQuadratureCorrelation(state=psi, theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=50)
    tmqc1 = TwoModeQuadratureCorrelation(state=psi, theta1=np.pi / 2, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=50)
    np.testing.assert_allclose(tmqc0.data, tmqc1.data, atol=1e-10)

def test_tmqc_update_method_s0_24_s0_24_s0_24():
    psi = basis([5, 5], [0, 0])
    tmqc = TwoModeQuadratureCorrelation(theta1=0.0, theta2=0.0, extent=[[-5, 5], [-5, 5]], steps=50)
    assert not hasattr(tmqc, 'data') or tmqc.data is None
    tmqc.update(psi)
    assert tmqc.data is not None
    assert tmqc.data.shape == (50, 50)
import numpy as np
import pytest
from qutip import basis, fock_dm, coherent, sigmax, Qobj
from qutip.distributions import Distribution, HarmonicOscillatorWaveFunction, HarmonicOscillatorProbabilityFunction

def test_distribution_default_construction_s1_1_s0_25_s0_25():
    d = Distribution()
    assert d.data is None
    assert d.xvecs == []
    assert d.xlabels == []

def test_distribution_visualize_unsupported_dimension_raises_s1_2_s0_26_s0_26():
    d = Distribution(data=np.zeros((3, 3, 3)), xvecs=[np.arange(3)] * 3, xlabels=['a', 'b', 'c'])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_distribution_visualize_zero_dimensions_raises_s1_3_s0_27_s0_27():
    d = Distribution(data=np.array([1.0, 2.0]), xvecs=[], xlabels=[])
    with pytest.raises(NotImplementedError):
        d.visualize()

def test_distribution_marginal_axis_one_s1_4_s0_28_s0_28():
    data = np.arange(12, dtype=float).reshape(3, 4)
    d = Distribution(data=data, xvecs=[np.arange(3), np.arange(4)], xlabels=['x', 'y'])
    m = d.marginal(dim=1)
    assert m.data.shape == (3,)
    np.testing.assert_allclose(m.data, data.mean(axis=1))
    assert len(m.xvecs) == 1
    assert m.xlabels == ['y']

def test_distribution_project_axis_one_s1_5_s0_29_s0_29():
    data = np.arange(12, dtype=float).reshape(3, 4)
    d = Distribution(data=data, xvecs=[np.arange(3), np.arange(4)], xlabels=['x', 'y'])
    p = d.project(dim=1)
    assert p.data.shape == (3,)
    np.testing.assert_allclose(p.data, data.max(axis=1))
    assert p.xlabels == ['y']

def test_distribution_marginal_returns_new_object_s1_6_s0_30_s0_30():
    data = np.ones((4, 5))
    d = Distribution(data=data, xvecs=[np.arange(4), np.arange(5)], xlabels=['x', 'y'])
    m = d.marginal(dim=0)
    assert m is not d
    assert d.data.shape == (4, 5)

def test_howf_no_psi_leaves_data_unset_s1_7_s0_31_s0_31():
    howf = HarmonicOscillatorWaveFunction()
    assert not hasattr(howf, 'data') or howf.data is None
    assert howf.omega == 1.0
    assert len(howf.xvecs) == 1

def test_howf_custom_extent_and_steps_s1_8_s0_32_s0_32():
    howf = HarmonicOscillatorWaveFunction(extent=[-2, 2], steps=11)
    assert len(howf.xvecs[0]) == 11
    np.testing.assert_allclose(howf.xvecs[0][0], -2.0)
    np.testing.assert_allclose(howf.xvecs[0][-1], 2.0)

def test_howf_ground_state_matches_analytic_s1_9_s0_33_s0_33():
    omega = 1.0
    howf = HarmonicOscillatorWaveFunction(omega=omega, extent=[-5, 5], steps=101)
    howf.update(basis(5, 0))
    x = howf.xvecs[0]
    expected = (omega / np.pi) ** 0.25 * np.exp(-omega * x ** 2 / 2.0)
    np.testing.assert_allclose(howf.data.real, expected, atol=1e-10)
    np.testing.assert_allclose(howf.data.imag, 0.0, atol=1e-12)

def test_howf_superposition_is_complex_s1_10_s0_34_s0_34():
    psi = (basis(4, 0) + 1j * basis(4, 1)).unit()
    howf = HarmonicOscillatorWaveFunction(extent=[-4, 4], steps=64)
    howf.update(psi)
    assert howf.data.dtype == complex
    assert np.any(np.abs(howf.data.imag) > 1e-08)

def test_howf_omega_scaling_s1_11_s0_35_s0_35():
    psi = basis(3, 0)
    h1 = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-3, 3], steps=51)
    h1.update(psi)
    h2 = HarmonicOscillatorWaveFunction(omega=4.0, extent=[-3, 3], steps=51)
    h2.update(psi)
    ratio = h2.data / h1.data
    np.testing.assert_allclose(ratio.real, 4.0 ** 0.25, rtol=1e-10)

def test_hopf_no_rho_leaves_data_unset_s1_12_s0_36_s0_36():
    hopf = HarmonicOscillatorProbabilityFunction()
    assert not hasattr(hopf, 'data') or hopf.data is None
    assert hopf.omega == 1.0

def test_hopf_ket_input_is_converted_s1_13_s0_37_s0_37():
    hopf = HarmonicOscillatorProbabilityFunction(extent=[-4, 4], steps=64)
    hopf.update(basis(4, 0))
    assert hopf.data.shape == (64,)
    assert np.all(hopf.data.real >= -1e-12)

def test_hopf_ground_state_matches_analytic_s1_14_s0_38_s0_38():
    omega = 1.0
    hopf = HarmonicOscillatorProbabilityFunction(omega=omega, extent=[-5, 5], steps=101)
    hopf.update(fock_dm(5, 0))
    x = hopf.xvecs[0]
    expected = (omega / np.pi) ** 0.5 * np.exp(-omega * x ** 2)
    np.testing.assert_allclose(hopf.data.real, expected, atol=1e-10)

def test_hopf_thermal_like_mixture_nonnegative_s1_15_s0_39_s0_39():
    rho = 0.5 * fock_dm(4, 0) + 0.5 * fock_dm(4, 1)
    hopf = HarmonicOscillatorProbabilityFunction(extent=[-5, 5], steps=80)
    hopf.update(rho)
    assert np.all(hopf.data.real >= -1e-10)

def test_hopf_omega_scaling_s1_16_s0_40_s0_40():
    rho = fock_dm(3, 0)
    h1 = HarmonicOscillatorProbabilityFunction(omega=1.0, extent=[-3, 3], steps=51)
    h1.update(rho)
    h2 = HarmonicOscillatorProbabilityFunction(omega=4.0, extent=[-3, 3], steps=51)
    h2.update(rho)
    ratio = h2.data / h1.data
    np.testing.assert_allclose(ratio.real, 4.0 ** 0.5, rtol=1e-10)

def test_hopf_custom_extent_steps_s1_17_s0_41_s0_41():
    hopf = HarmonicOscillatorProbabilityFunction(extent=[-1, 1], steps=7)
    assert len(hopf.xvecs[0]) == 7
    np.testing.assert_allclose(hopf.xvecs[0][0], -1.0)
    np.testing.assert_allclose(hopf.xvecs[0][-1], 1.0)

def test_distribution_visualize_1d_returns_fig_ax_s1_18_s0_42_s0_42():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    d = Distribution(data=np.linspace(-1, 1, 20), xvecs=[np.linspace(-1, 1, 20)], xlabels=['x'])
    fig, ax = d.visualize()
    assert fig is not None
    assert ax is not None
    plt.close(fig)

def test_distribution_visualize_1d_hides_labels_s1_19_s0_43_s0_43():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    d = Distribution(data=np.linspace(-1, 1, 20), xvecs=[np.linspace(-1, 1, 20)], xlabels=['x'])
    fig, ax = d.visualize(show_xlabel=False, show_ylabel=False)
    assert ax.get_xlabel() == ''
    assert ax.get_ylabel() == ''
    plt.close(fig)

def test_distribution_visualize_2d_colormap_s1_20_s0_44_s0_44():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    x = np.linspace(-2, 2, 15)
    data = np.outer(np.exp(-x ** 2), np.exp(-x ** 2))
    d = Distribution(data=data, xvecs=[x, x], xlabels=['x', 'y'])
    fig, ax = d.visualize(style='colormap', colorbar=False)
    assert fig is not None
    assert ax is not None
    plt.close(fig)

def test_distribution_visualize_2d_surface_s1_21_s0_45_s0_45():
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    x = np.linspace(-2, 2, 10)
    data = np.outer(np.exp(-x ** 2), np.exp(-x ** 2))
    d = Distribution(data=data, xvecs=[x, x], xlabels=['x', 'y'])
    fig, ax = d.visualize(style='surface', colorbar=False)
    assert fig is not None
    assert ax is not None
    plt.close(fig)
import numpy as np
import pytest
from qutip import Qobj, basis, fock_dm, sigmax, sigmay
from qutip.distributions import HarmonicOscillatorWaveFunction

def test_howf_update_uses_nonconjugated_coefficients_s1_22_s1_1_s0_46():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    howf = HarmonicOscillatorWaveFunction(omega=1.0, extent=[-3, 3], steps=41)
    howf.update(psi)
    got = np.array(howf.data, dtype=complex)
    from qutip.distributions import psi_n_single_fock_multiple_position_complex
    x = howf.xvecs[0].astype(complex)
    expected = np.zeros(len(x), dtype=complex)
    for n in range(psi.shape[0]):
        expected += psi_n_single_fock_multiple_position_complex(n, x) * psi[n, 0]
    expected *= pow(howf.omega, 0.25)
    np.testing.assert_allclose(got, expected, atol=1e-12)
    mutated = np.zeros(len(x), dtype=complex)
    for n in range(psi.shape[0]):
        mutated += psi_n_single_fock_multiple_position_complex(n, x) * np.conj(psi[n, 0])
    mutated *= pow(howf.omega, 0.25)
    assert not np.allclose(got, mutated, atol=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.distributions import Distribution

def test_distribution_init_does_not_alias_xvecs_and_xlabels_s1_1():
    xvecs = [np.linspace(-1, 1, 5)]
    xlabels = ['x']
    d = Distribution(data=np.zeros(5), xvecs=xvecs, xlabels=xlabels)
    assert d.xvecs is xvecs
    assert d.xlabels is xlabels
    xvecs.append(np.linspace(-2, 2, 5))
    xlabels.append('y')
    assert len(d.xvecs) == 2
    assert len(d.xlabels) == 2

def test_distribution_init_preserves_none_xvecs_and_xlabels_s1_2():
    d = Distribution(data=np.zeros(5), xvecs=None, xlabels=None)
    assert d.xvecs is None
    assert d.xlabels is None
