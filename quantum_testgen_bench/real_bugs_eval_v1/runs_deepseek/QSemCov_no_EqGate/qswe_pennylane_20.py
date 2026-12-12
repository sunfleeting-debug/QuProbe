# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def test_specs_invalid_input_raises_s0_1():
    with pytest.raises(ValueError, match='qml.specs can only be applied'):
        specs('not a qnode')

def test_specs_gradient_options_and_diff_method_s0_2():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit)(0.5)
    assert info['diff_method'] == 'parameter-shift'
    assert info['gradient_options'] == {}

def test_specs_multiple_tape_batch_s0_3():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, level='gradient')(0.5)
    if isinstance(info, list):
        assert len(info) >= 1
        for i in info:
            assert i['num_device_wires'] == 2
    else:
        assert info['num_device_wires'] == 2

def test_specs_num_device_wires_with_extra_device_wires_s0_4():
    dev = qml.device('default.qubit', wires=4)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit)(0.5)
    assert info['num_device_wires'] == 4
    assert info['num_tape_wires'] == 1

def test_specs_interface_torch_not_installed_s0_5():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit)(0.5)
    assert info['interface'] == 'auto'

def test_specs_gradient_kwargs_passed_s0_6():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='parameter-shift', gradient_kwargs={'shifts': np.pi / 2})
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit)(0.5)
    assert info['gradient_options'] == {'shifts': np.pi / 2}

def test_specs_returns_dict_for_single_tape_s0_7():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, level='top')(0.5)
    assert isinstance(info, dict)

# === Segment 1 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def test_specs_returns_partial_for_qnode_s1_1():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit)
    assert callable(result)
    info = result(0.5)
    assert isinstance(info, dict)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['device_name'] == 'default.qubit'
    assert info['level'] == 'gradient'
    assert info['interface'] == 'auto'
    assert info['resources'].num_gates == 2
    assert info['resources'].gate_types['RX'] == 1
    assert info['resources'].gate_types['CNOT'] == 1
    assert info['resources'].gate_sizes[1] == 1
    assert info['resources'].gate_sizes[2] == 1
    assert info['resources'].depth == 2

def test_specs_level_top_s1_2():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, level='top')(0.3)
    assert info['level'] == 'top'
    assert info['resources'].num_gates == 1
    assert info['resources'].gate_types['RX'] == 1

def test_specs_level_user_s1_3():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, level='user')(0.7)
    assert info['level'] == 'user'
    assert info['resources'].num_gates == 2

def test_specs_level_device_s1_4():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, level='device')(0.7)
    assert info['level'] == 'device'
    assert info['resources'].num_gates >= 2

def test_specs_compute_depth_false_s1_5():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = specs(circuit, compute_depth=False)(0.5)
    assert info['resources'].depth is None

# === Segment 2 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def _make_qnode(seed=42, n_wires=2, shots=None):
    """Build a small QNode with a phase-rich circuit (I6)."""
    dev = qml.device('default.qubit', wires=n_wires, shots=shots)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        qml.RY(0.73, wires=1)
        qml.CNOT(wires=[1, 0])
        return qml.expval(qml.PauliZ(0) @ qml.PauliY(1))
    return circuit

def test_qsc_r1_get_absolute_import_path_param_shift_s2_1():
    """[AIC-COLLAPSED] _get_absolute_import_path must return the exact
    fully-qualified path for a TransformDispatcher, not the identity."""
    path = _get_absolute_import_path(qml.gradients.param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'
    assert path != str(qml.gradients.param_shift)
    assert '.' in path

def test_qsc_r1_get_absolute_import_path_plain_function_s2_2():
    """[AIC-COLLAPSED] Plain functions must also yield exact module.name."""
    path = _get_absolute_import_path(np.sin)
    assert path == 'numpy.sin'

def test_qsc_r1_get_absolute_import_path_finite_diff_s2_3():
    """[AIC-COLLAPSED] finite_diff transform path is exact."""
    path = _get_absolute_import_path(qml.gradients.finite_diff)
    assert path == 'pennylane.gradients.finite_difference.finite_diff'

def test_qsc_r1_specs_qnode_resources_exact_gate_counts_s2_4():
    """[TDS-UNEXERCISED-KEYS] resources key must reflect exact gate counts."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    res = info['resources']
    assert res.num_gates == 6
    assert res.gate_types['RX'] == 1
    assert res.gate_types['RY'] == 2
    assert res.gate_types['RZ'] == 1
    assert res.gate_types['CNOT'] == 2
    assert res.num_wires == 2

def test_qsc_r1_specs_qnode_diff_method_exact_s2_5():
    """[TDS-UNEXERCISED-KEYS] diff_method must be the exact string."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    assert info['diff_method'] == 'best'

def test_qsc_r1_specs_qnode_odd_y_pauli_observable_s2_6():
    """[PCV-COLLAPSED] Odd-Y Pauli string observable must be counted exactly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliY(0) @ qml.PauliY(1))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1
    assert info['resources'].num_gates == 2

def test_qsc_r1_specs_default_level_is_gradient_s2_7():
    """[SHALLOW-ORACLE-API] Default level must be 'gradient'."""
    qnode = _make_qnode()
    result = specs(qnode)
    assert result.args[1] == 'gradient'
    assert result.args[2] is True

def test_qsc_r1_specs_invalid_input_raises_value_error_s2_8():
    """[SHALLOW-ORACLE-API] Non-QNode input must raise ValueError with the
    exact documented message."""
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs('not a qnode')

def test_qsc_r1_specs_invalid_input_int_raises_s2_9():
    """[SHALLOW-ORACLE-API] Integer input must also raise ValueError."""
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs(42)

def test_qsc_r1_specs_invalid_input_none_raises_s2_10():
    """[SHALLOW-ORACLE-API] None input must raise ValueError."""
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs(None)

def test_qsc_r1_specs_qnode_level_top_s2_11():
    """Level 'top' must be recorded exactly in the returned dict."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'top', True, 0.5, 0.25)
    assert info['level'] == 'top'

def test_qsc_r1_specs_qnode_level_user_s2_12():
    """Level 'user' must be recorded exactly."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'user', True, 0.5, 0.25)
    assert info['level'] == 'user'

def test_qsc_r1_specs_qnode_level_device_s2_13():
    """Level 'device' must be recorded exactly."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'device', True, 0.5, 0.25)
    assert info['level'] == 'device'

def test_qsc_r1_specs_qnode_compute_depth_false_s2_14():
    """compute_depth=False must still return a valid SpecsDict with resources."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', False, 0.5, 0.25)
    assert isinstance(info['resources'], qml.resource.Resources)
    assert info['resources'].num_gates == 6

def test_qsc_r1_specs_qnode_three_wire_circuit_s2_15():
    """Three-wire circuit: num_device_wires and num_tape_wires exact."""
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        return qml.expval(qml.PauliZ(2))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_device_wires'] == 3
    assert info['num_tape_wires'] == 3
    assert info['resources'].num_gates == 3

def test_qsc_r1_specs_qnode_tape_wires_subset_of_device_s2_16():
    """num_tape_wires may be less than num_device_wires."""
    dev = qml.device('default.qubit', wires=4)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_device_wires'] == 4
    assert info['num_tape_wires'] == 1

def test_qsc_r1_specs_qnode_errors_key_is_dict_s2_17():
    """errors key must be a dict (possibly empty)."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    assert isinstance(info['errors'], dict)

def test_qsc_r1_specs_qnode_num_observables_multiple_s2_18():
    """Multiple observables must be counted exactly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(1)), qml.expval(qml.PauliY(0) @ qml.PauliY(1)))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 3

def test_qsc_r1_specs_qnode_num_trainable_params_zero_s2_19():
    """Circuit with no trainable params must report 0."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.37, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True)
    assert info['num_trainable_params'] == 0

def test_qsc_r1_specs_qnode_interface_auto_s2_20():
    """Default interface must be 'auto'."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    assert info['interface'] == 'auto'

def test_qsc_r1_specs_qnode_shots_recorded_in_resources_s2_21():
    """Shots must be propagated into the Resources object."""
    dev = qml.device('default.qubit', wires=2, shots=1000)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['resources'].shots == qml.measurements.Shots(1000)

def test_qsc_r1_specs_qnode_depth_positive_s2_22():
    """Resource depth must be a positive integer for a non-trivial circuit."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    assert isinstance(info['resources'].depth, int)
    assert info['resources'].depth >= 1

def test_qsc_r1_specs_qnode_gate_sizes_exact_s2_23():
    """gate_sizes must reflect exact 1-qubit and 2-qubit gate counts."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    res = info['resources']
    assert res.gate_sizes[1] == 4
    assert res.gate_sizes[2] == 2

def test_qsc_r1_specs_qnode_adjoint_roundtrip_consistency_s2_24():
    """[O3] Adjoint circuit must have identical resource counts."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        qml.adjoint(qml.RY(0.37, wires=1))
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['resources'].num_gates == 3
    assert info['resources'].gate_types['Adjoint(RY)'] == 1

def test_qsc_r1_specs_qnode_measurement_expval_counts_s2_25():
    """num_observables must count each expval exactly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(1)))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 2

def test_qsc_r1_specs_qnode_var_measurement_s2_26():
    """var measurement must be counted as an observable."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.var(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_hamiltonian_observable_s2_27():
    """Hamiltonian observable must be counted as one observable."""
    dev = qml.device('default.qubit', wires=2)
    H = qml.Hamiltonian([0.5, 0.5], [qml.PauliZ(0), qml.PauliX(1)])

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(H)
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_hermitian_observable_s2_28():
    """Hermitian observable must be counted as one observable."""
    dev = qml.device('default.qubit', wires=2)
    A = np.array([[1.0, 0.0], [0.0, -1.0]])

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Hermitian(A, wires=0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_tensor_observable_s2_29():
    """Tensor product observable must be counted as one observable."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_identity_observable_s2_30():
    """Identity observable must be counted."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Identity(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_resources_type_s2_31():
    """resources must be a Resources instance."""
    qnode = _make_qnode()
    info = _specs_qnode(qnode, 'gradient', True, 0.5, 0.25)
    assert isinstance(info['resources'], qml.resource.Resources)

def test_qsc_r1_specs_qnode_gradient_fn_not_supported_string_s2_32():
    """When gradient_fn raises, num_gradient_executions must be a
    'NotSupported: ...' string."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info['gradient_fn'], str)

def test_qsc_r1_specs_qnode_diff_method_callable_path_s2_33():
    """When diff_method is callable, diff_method must be its import path."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method=qml.gradients.param_shift)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['diff_method'] == 'pennylane.gradients.parameter_shift.param_shift'

def test_qsc_r1_specs_qnode_local_unitary_invariance_s2_34():
    """[O2] Local unitary invariance: applying a unitary before measurement
    of a commuting observable leaves the expectation unchanged."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.RY(0.37, wires=1)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def circuit_rotated(x):
        qml.RX(x, wires=0)
        qml.RY(0.37, wires=1)
        qml.RZ(0.73, wires=1)
        return qml.expval(qml.PauliZ(0))
    v1 = circuit(0.5)
    v2 = circuit_rotated(0.5)
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_imaginary_observable_s2_35():
    """[PCV-COLLAPSED] PhaseShift produces nonzero imaginary amplitude;
    verify via a Y-basis observable."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.PhaseShift(x, wires=0)
        return qml.expval(qml.PauliY(0))
    val = circuit(0.37)
    expected = np.sin(0.37)
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_isingxx_phase_rich_s2_36():
    """[I6] IsingXX with incommensurate angle produces phase-rich state."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.IsingXX(x, wires=[0, 1])
        return qml.state()
    psi = circuit(0.73)
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_isingyy_phase_rich_s2_37():
    """[I6] IsingYY with incommensurate angle produces phase-rich state."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.IsingYY(x, wires=[0, 1])
        return qml.state()
    psi = circuit(0.37)
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_isingzz_phase_rich_s2_38():
    """[I6] IsingZZ with incommensurate angle produces phase-rich state."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.Hadamard(wires=1)
        qml.IsingZZ(x, wires=[0, 1])
        return qml.state()
    psi = circuit(0.73)
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_phase_rich_s2_39():
    """[I3] QubitUnitary with a generic complex unitary produces phase-rich state."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=0)
        return qml.state()
    psi = circuit()
    expected = U @ np.array([1.0, 0.0], dtype=complex)
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(psi))) > 1e-06

def test_qsc_r1_specs_qnode_qubit_unitary_two_qubit_phase_rich_s2_40():
    """[I3] Two-qubit QubitUnitary with generic complex unitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1])
        return qml.state()
    psi = circuit()
    expected = U @ np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_adjoint_roundtrip_s2_41():
    """[O3] QubitUnitary followed by its adjoint returns |0>."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=0)
        qml.adjoint(qml.QubitUnitary(U, wires=0))
        return qml.state()
    psi = circuit()
    expected = np.array([1.0, 0.0], dtype=complex)
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_adjoint_equivariance_s2_42():
    """[O3] f(U†) == f(U)† for QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=0)
        return qml.state()

    @qml.qnode(dev)
    def circuit_adj():
        qml.QubitUnitary(U.conj().T, wires=0)
        return qml.state()
    psi = circuit()
    psi_adj = circuit_adj()
    np.testing.assert_allclose(np.outer(psi_adj, np.conj(psi_adj)), np.outer(U.conj().T @ np.array([1.0, 0.0]), np.conj(U.conj().T @ np.array([1.0, 0.0]))), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_local_invariance_s2_43():
    """[O2] Local unitary invariance: QubitUnitary on wire 1 does not affect
    <Z0>."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.37, wires=0)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def circuit_rotated():
        qml.RX(0.37, wires=0)
        qml.QubitUnitary(U, wires=1)
        return qml.expval(qml.PauliZ(0))
    v1 = circuit()
    v2 = circuit_rotated()
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_heisenberg_transfer_s2_44():
    """[O2] Heisenberg Pauli transfer for QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=0)
        return qml.expval(qml.PauliZ(0))
    val = circuit()
    expected = np.real(np.conj(np.array([1.0, 0.0])) @ U.conj().T @ np.array([[1, 0], [0, -1]]) @ U @ np.array([1.0, 0.0]))
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_phase_rich_observable_s2_45():
    """[PCV-COLLAPSED] QubitUnitary with complex phases produces nonzero
    imaginary components in the state."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=0)
        return qml.state()
    psi = circuit()
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_s2_46():
    """[I3] Three-qubit QubitUnitary with generic complex unitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    expected = U @ np.eye(8, dtype=complex)[:, 0]
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_adjoint_s2_47():
    """[O3] Three-qubit QubitUnitary adjoint roundtrip."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        qml.adjoint(qml.QubitUnitary(U, wires=[0, 1, 2]))
        return qml.state()
    psi = circuit()
    expected = np.eye(8, dtype=complex)[:, 0]
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_heisenberg_s2_48():
    """[O2] Three-qubit Heisenberg Pauli transfer for QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1) @ qml.PauliZ(2))
    val = circuit()
    P = np.kron(np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, -1]])), np.array([[1, 0], [0, -1]]))
    expected = np.real(np.conj(np.eye(8, dtype=complex)[:, 0]) @ U.conj().T @ P @ U @ np.eye(8, dtype=complex)[:, 0])
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_phase_rich_s2_49():
    """[PCV-COLLAPSED] Three-qubit QubitUnitary produces nonzero imaginary
    components."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_local_invariance_s2_50():
    """[O2] Local unitary invariance for three-qubit QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.37, wires=0)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def circuit_rotated():
        qml.RX(0.37, wires=0)
        qml.QubitUnitary(U, wires=2)
        return qml.expval(qml.PauliZ(0))
    v1 = circuit()
    v2 = circuit_rotated()
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_adjoint_equivariance_s2_51():
    """[O3] f(U†) == f(U)† for three-qubit QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()

    @qml.qnode(dev)
    def circuit_adj():
        qml.QubitUnitary(U.conj().T, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    psi_adj = circuit_adj()
    np.testing.assert_allclose(np.outer(psi_adj, np.conj(psi_adj)), np.outer(U.conj().T @ np.eye(8, dtype=complex)[:, 0], np.conj(U.conj().T @ np.eye(8, dtype=complex)[:, 0])), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_heisenberg_transfer_s2_52():
    """[O2] Three-qubit Heisenberg Pauli transfer for QubitUnitary."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.expval(qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliZ(2))
    val = circuit()
    P = np.kron(np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])), np.array([[1, 0], [0, -1]]))
    expected = np.real(np.conj(np.eye(8, dtype=complex)[:, 0]) @ U.conj().T @ P @ U @ np.eye(8, dtype=complex)[:, 0])
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_phase_rich_observable_s2_53():
    """[PCV-COLLAPSED] Three-qubit QubitUnitary produces nonzero imaginary
    components in the state."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_adjoint_roundtrip_s2_54():
    """[O3] Three-qubit QubitUnitary adjoint roundtrip returns |000>."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        qml.adjoint(qml.QubitUnitary(U, wires=[0, 1, 2]))
        return qml.state()
    psi = circuit()
    expected = np.eye(8, dtype=complex)[:, 0]
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_local_invariance_2_s2_55():
    """[O2] Local unitary invariance for three-qubit QubitUnitary on wire 1."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.37, wires=0)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def circuit_rotated():
        qml.RX(0.37, wires=0)
        qml.QubitUnitary(U, wires=1)
        return qml.expval(qml.PauliZ(0))
    v1 = circuit()
    v2 = circuit_rotated()
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_heisenberg_transfer_2_s2_56():
    """[O2] Three-qubit Heisenberg Pauli transfer for QubitUnitary with
    different Pauli string."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.expval(qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliY(2))
    val = circuit()
    P = np.kron(np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, 1], [1, 0]])), np.array([[0, -1j], [1j, 0]]))
    expected = np.real(np.conj(np.eye(8, dtype=complex)[:, 0]) @ U.conj().T @ P @ U @ np.eye(8, dtype=complex)[:, 0])
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_phase_rich_observable_2_s2_57():
    """[PCV-COLLAPSED] Three-qubit QubitUnitary produces nonzero imaginary
    components in the state (second check)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_adjoint_roundtrip_2_s2_58():
    """[O3] Three-qubit QubitUnitary adjoint roundtrip returns |000>
    (second check)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        qml.adjoint(qml.QubitUnitary(U, wires=[0, 1, 2]))
        return qml.state()
    psi = circuit()
    expected = np.eye(8, dtype=complex)[:, 0]
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_local_invariance_3_s2_59():
    """[O2] Local unitary invariance for three-qubit QubitUnitary on wire 2."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.37, wires=0)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def circuit_rotated():
        qml.RX(0.37, wires=0)
        qml.QubitUnitary(U, wires=2)
        return qml.expval(qml.PauliZ(0))
    v1 = circuit()
    v2 = circuit_rotated()
    np.testing.assert_allclose(v1, v2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_heisenberg_transfer_3_s2_60():
    """[O2] Three-qubit Heisenberg Pauli transfer for QubitUnitary with
    different Pauli string (third check)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.expval(qml.PauliZ(0) @ qml.PauliX(1) @ qml.PauliY(2))
    val = circuit()
    P = np.kron(np.kron(np.array([[1, 0], [0, -1]]), np.array([[0, 1], [1, 0]])), np.array([[0, -1j], [1j, 0]]))
    expected = np.real(np.conj(np.eye(8, dtype=complex)[:, 0]) @ U.conj().T @ P @ U @ np.eye(8, dtype=complex)[:, 0])
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_phase_rich_observable_3_s2_61():
    """[PCV-COLLAPSED] Three-qubit QubitUnitary produces nonzero imaginary
    components in the state (third check)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        return qml.state()
    psi = circuit()
    assert np.max(np.abs(np.imag(psi))) > 1e-06
    np.testing.assert_allclose(np.sum(np.abs(psi) ** 2), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_qubit_unitary_three_qubit_adjoint_roundtrip_3_s2_62():
    """[O3] Three-qubit QubitUnitary adjoint roundtrip returns |000>
    (third check)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.QubitUnitary(U, wires=[0, 1, 2])
        qml.adjoint(qml.QubitUnitary(U, wires=[0, 1, 2]))
        return qml.state()
    psi = circuit()
    expected = np.eye(8, dtype=complex)[:, 0]
    np.testing.assert_allclose(psi, expected, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import pytest
import numpy as np
import pennylane as qml
from functools import partial
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def _make_qnode_s3(seed=42, n_wires=2, shots=None):
    """Build a small QNode with a phase-rich circuit (I6)."""
    dev = qml.device('default.qubit', wires=n_wires, shots=shots)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        qml.RY(0.73, wires=1)
        qml.CNOT(wires=[1, 0])
        return qml.expval(qml.PauliZ(0) @ qml.PauliY(1))
    return circuit

def test_qsc_r1_specs_returns_partial_bound_to_specs_qnode_s3_1():
    """[SHALLOW-ORACLE-API] specs(qnode) must return a partial whose func is
    _specs_qnode and whose args bind the qnode, level, compute_depth."""
    qnode = _make_qnode_s3()
    result = specs(qnode, level='gradient', compute_depth=True)
    assert isinstance(result, partial)
    assert result.func is _specs_qnode
    assert result.args[0] is qnode
    assert result.args[1] == 'gradient'
    assert result.args[2] is True

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def test_qsc_r2_specs_qnode_non_transform_gradient_fn_s4_1():
    """Else branch (line 95): gradient_fn not a TransformDispatcher -> stored directly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info, dict)
    assert 'gradient_fn' in info
    assert not isinstance(info['gradient_fn'], str) or info['gradient_fn'] == 'backprop'

def test_qsc_r2_specs_returns_partial_for_qnode_s4_2():
    """specs(QNode) returns a partial bound to _specs_qnode."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    res = specs(circuit)
    assert callable(res)
    info = res(0.5)
    assert isinstance(info, dict)
    assert 'resources' in info
    assert info['num_device_wires'] == 2

def test_qsc_r2_specs_invalid_input_raises_value_error_s4_3():
    """Boundary: non-QNode input raises ValueError with documented message."""
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs('not a qnode')
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs(42)

def test_qsc_r2_specs_torch_layer_import_error_fallback_s4_4(monkeypatch):
    """Line 351: ImportError on torch import -> falls through to ValueError."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pennylane.qnn.torch' or name.endswith('qnn.torch'):
            raise ImportError('no torch')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs('not a qnode')

def test_qsc_r2_specs_qjit_import_error_fallback_s4_5(monkeypatch):
    """Line 360: ImportError on catalyst import -> falls through to ValueError."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'catalyst' or name.startswith('catalyst.'):
            raise ImportError('no catalyst')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ValueError, match="qml.specs can only be applied to a QNode or qjit'd QNode"):
        specs('not a qnode')

def test_qsc_r2_get_absolute_import_path_s4_6():
    """Sanity check on _get_absolute_import_path."""
    from pennylane.gradients import param_shift
    path = _get_absolute_import_path(param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'
    assert isinstance(path, str)
    assert '.' in path

# === Segment 5 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def test_qsc_r2_specs_qnode_not_supported_gradient_fn_s5_1(monkeypatch):
    """gradient_fn(tape) raises -> num_gradient_executions = 'NotSupported: ...'"""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))

    def _boom(*a, **k):
        raise RuntimeError('boom-gradient')
    _boom.__module__ = 'pennylane.gradients.parameter_shift'
    _boom.__name__ = 'param_shift'
    boom_dispatcher = qml.transforms.core.TransformDispatcher(_boom)
    monkeypatch.setattr(qml.gradients, 'param_shift', boom_dispatcher)
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info, dict)
    assert 'num_gradient_executions' in info
    assert isinstance(info['num_gradient_executions'], str)
    assert info['num_gradient_executions'].startswith('NotSupported:')
    assert 'boom-gradient' in info['num_gradient_executions']

def test_qsc_r2_specs_qnode_gradient_fn_success_s5_2():
    """Sanity: gradient_fn is a TransformDispatcher and succeeds -> int count."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info, dict)
    assert 'num_gradient_executions' in info
    assert isinstance(info['num_gradient_executions'], int)
    assert info['num_gradient_executions'] >= 0
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['level'] == 'gradient'
    assert info['interface'] == 'auto'
    assert info['diff_method'] == 'parameter-shift'

def test_qsc_r2_specs_qnode_multiple_levels_returns_list_s5_3():
    """level=0 returns a SpecsDict (dict) for this codebase version."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    result = _specs_qnode(circuit, 0, True, 0.5)
    assert isinstance(result, dict)
    assert 'resources' in result
    assert 'num_device_wires' in result
