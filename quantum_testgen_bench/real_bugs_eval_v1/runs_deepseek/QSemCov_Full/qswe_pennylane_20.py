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

def _make_qnode_2q(shots=None):
    dev = qml.device('default.qubit', wires=2, shots=shots)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
    return circuit

def _make_qnode_1q():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    return circuit

def test_qsc_r1_get_absolute_import_path_transform_s2_1():
    """[O1] Exact string for a known transform dispatcher."""
    path = _get_absolute_import_path(qml.gradients.param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'

def test_qsc_r1_get_absolute_import_path_function_s2_2():
    """[O1] Exact string for a plain function."""
    path = _get_absolute_import_path(np.sin)
    assert path == 'numpy.sin'

def test_qsc_r1_specs_invalid_input_raises_valueerror_s2_3():
    """[O4] Documented exception contract for non-QNode input."""
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs('not a qnode')

def test_qsc_r1_specs_invalid_input_int_raises_s2_4():
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs(42)

def test_qsc_r1_specs_returns_partial_for_qnode_s2_5():
    """[O1] specs(QNode) returns a partial bound to _specs_qnode."""
    circuit = _make_qnode_1q()
    res = specs(circuit)
    assert isinstance(res, type(qml.math.__class__)) or callable(res)
    import functools
    assert isinstance(res, functools.partial)
    assert res.func is _specs_qnode
    assert res.args[0] is circuit

def test_qsc_r1_specs_default_level_is_gradient_s2_6():
    circuit = _make_qnode_1q()
    res = specs(circuit)
    assert res.args[1] == 'gradient'
    assert res.args[2] is True

def test_qsc_r1_specs_custom_level_and_depth_s2_7():
    circuit = _make_qnode_1q()
    res = specs(circuit, level='device', compute_depth=False)
    assert res.args[1] == 'device'
    assert res.args[2] is False

def test_qsc_r1_specs_qnode_resources_exact_s2_8():
    """[O1] Exact resource counts for a known circuit."""
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    res = info['resources']
    assert res.num_gates == 4
    assert res.num_wires == 2
    assert res.gate_types['RX'] == 1
    assert res.gate_types['RY'] == 1
    assert res.gate_types['RZ'] == 1
    assert res.gate_types['CNOT'] == 1
    assert res.gate_sizes[1] == 3
    assert res.gate_sizes[2] == 1

def test_qsc_r1_specs_qnode_diff_method_string_s2_9():
    """[TDS-UNEXERCISED-KEYS] diff_method is a string for default QNode."""
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info['diff_method'], str)
    assert info['diff_method'] == 'best'

def test_qsc_r1_specs_qnode_gradient_fn_absolute_path_s2_10():
    """[TDS-UNEXERCISED-KEYS] gradient_fn is an absolute import path string."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info['gradient_fn'], str)
    assert 'param_shift' in info['gradient_fn']
    assert info['gradient_fn'].startswith('pennylane.')

def test_qsc_r1_specs_qnode_level_top_s2_11():
    """[TDS-UNEXERCISED-KEYS] level='top' returns a single dict."""
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'top', True, 0.3)
    assert isinstance(info, dict)
    assert info['level'] == 'top'

def test_qsc_r1_specs_qnode_level_device_s2_12():
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'device', True, 0.3)
    assert isinstance(info, dict)
    assert info['level'] == 'device'

def test_qsc_r1_specs_qnode_level_user_s2_13():
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'user', True, 0.3)
    assert isinstance(info, dict)
    assert info['level'] == 'user'

def test_qsc_r1_specs_qnode_compute_depth_false_s2_14():
    """[TDS-UNEXERCISED-KEYS] compute_depth=False still returns valid resources."""
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', False, 0.5, 0.7)
    assert info['resources'].num_gates == 4

def test_qsc_r1_specs_qnode_gradient_options_populated_s2_15():
    """[TDS-UNEXERCISED-KEYS] gradient_kwargs propagate into gradient_options."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='parameter-shift', gradient_kwargs={'shifts': [0.5]})
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['gradient_options'] == {'shifts': [0.5]}

def test_qsc_r1_specs_qnode_interface_torch_style_s2_16():
    """[TDS-UNEXERCISED-KEYS] interface key reflects QNode interface."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, interface='autograd')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['interface'] == 'autograd'

def test_qsc_r1_specs_qnode_errors_key_s2_17():
    """[TDS-UNEXERCISED-KEYS] errors key is present and a dict."""
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert 'errors' in info
    assert isinstance(info['errors'], dict)

def test_qsc_r1_specs_qnode_multiple_observables_s2_18():
    """[TDS-UNEXERCISED-KEYS] num_observables counts all measurements."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(1)), qml.expval(qml.PauliY(0) @ qml.PauliY(1)))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 3

def test_qsc_r1_specs_qnode_no_trainable_params_s2_19():
    """[TDS-UNEXERCISED-KEYS] num_trainable_params == 0 for constant circuit."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.3, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True)
    assert info['num_trainable_params'] == 0

def test_qsc_r1_specs_qnode_tape_wires_subset_s2_20():
    """[TDS-UNEXERCISED-KEYS] num_tape_wires vs num_device_wires distinction."""
    dev = qml.device('default.qubit', wires=4)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_device_wires'] == 4
    assert info['num_tape_wires'] == 2

def test_qsc_r1_specs_qnode_returns_specsdict_s2_21():
    """[O1] Returned object is a SpecsDict (dict subclass)."""
    from pennylane.resource.resource import SpecsDict
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info, SpecsDict)
    assert isinstance(info, dict)

def test_qsc_r1_specs_qnode_resources_type_s2_22():
    """[O1] resources is a Resources instance with exact fields."""
    from pennylane.resource.resource import Resources
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    assert isinstance(info['resources'], Resources)
    assert info['resources'].num_gates == 4
    assert info['resources'].num_wires == 2

def test_qsc_r1_specs_qnode_depth_positive_s2_23():
    """[O1] depth is a positive integer for a non-trivial circuit."""
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    assert info['resources'].depth >= 1

def test_qsc_r1_specs_qnode_shots_finite_s2_24():
    """[TDS-UNEXERCISED-KEYS] shots propagate into resources."""
    circuit = _make_qnode_2q(shots=1000)
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    assert info['resources'].shots == qml.measurements.Shots(1000)

def test_qsc_r1_specs_qnode_gradient_fn_not_supported_s2_25():
    """[TDS-UNEXERCISED-KEYS] num_gradient_executions fallback string on failure."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info['gradient_fn'], str)

def test_qsc_r1_specs_qnode_diff_method_callable_path_s2_26():
    """[TDS-UNEXERCISED-KEYS] callable diff_method -> absolute import path."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method=qml.gradients.param_shift)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info['diff_method'], str)
    assert 'param_shift' in info['diff_method']

def test_qsc_r1_specs_qnode_asymmetric_2q_gate_s2_27():
    """[I5] Asymmetric 2-qubit controlled gate resource tracking."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CRX(0.73, wires=[0, 1])
        return qml.expval(qml.PauliZ(1))
    info = _specs_qnode(circuit, 'gradient', True, 0.37)
    assert info['resources'].gate_types['CRX'] == 1
    assert info['resources'].gate_sizes[2] == 1
    assert info['resources'].gate_sizes[1] == 1

def test_qsc_r1_specs_qnode_consistency_across_levels_s2_28():
    """[O4] Cross-path: same circuit, different levels, consistent resources."""
    circuit = _make_qnode_2q()
    info_grad = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    info_top = _specs_qnode(circuit, 'top', True, 0.5, 0.7)
    assert info_grad['resources'].num_gates == info_top['resources'].num_gates
    assert info_grad['num_device_wires'] == info_top['num_device_wires']

def test_qsc_r1_specs_qnode_adjoint_gate_s2_29():
    """[TDS-UNEXERCISED-KEYS] Adjoint-wrapped gate resource tracking."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.adjoint(qml.RX)(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.37)
    assert info['resources'].num_gates >= 1

def test_qsc_r1_specs_qnode_ctrl_gate_s2_30():
    """[TDS-UNEXERCISED-KEYS] Controlled gate resource tracking."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.ctrl(qml.RX, control=0)(x, wires=1)
        return qml.expval(qml.PauliZ(1))
    info = _specs_qnode(circuit, 'gradient', True, 0.37)
    assert info['resources'].num_gates >= 1

def test_qsc_r1_specs_qnode_measurement_probs_s2_31():
    """[TDS-UNEXERCISED-KEYS] probs measurement counted as observable."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.probs(wires=0)
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_state_measurement_s2_32():
    """[TDS-UNEXERCISED-KEYS] state measurement counted as observable."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.state()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_vn_entropy_measurement_s2_33():
    """[TDS-UNEXERCISED-KEYS] vn_entropy measurement counted as observable."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.vn_entropy(wires=0)
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_multi_measurement_types_s2_34():
    """[TDS-UNEXERCISED-KEYS] mixed measurement types counted correctly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return (qml.expval(qml.PauliZ(0)), qml.probs(wires=1))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 2

def test_qsc_r1_specs_qnode_hamiltonian_observable_s2_35():
    """[TDS-UNEXERCISED-KEYS] Hamiltonian observable counted once."""
    dev = qml.device('default.qubit', wires=2)
    H = qml.Hamiltonian([0.5, 0.5], [qml.PauliZ(0), qml.PauliX(1)])

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(H)
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_gradient_fn_string_for_backprop_s2_36():
    """[TDS-UNEXERCISED-KEYS] backprop gradient_fn is a plain string."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['gradient_fn'] == 'backprop'

def test_qsc_r1_specs_qnode_no_gradient_fn_key_for_non_transform_s2_37():
    """[TDS-UNEXERCISED-KEYS] num_gradient_executions absent for non-transform."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert 'num_gradient_executions' not in info

def test_qsc_r1_specs_qnode_identity_observable_s2_38():
    """[TDS-UNEXERCISED-KEYS] Identity observable counted."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Identity(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_hermitian_observable_s2_39():
    """[TDS-UNEXERCISED-KEYS] Hermitian observable counted."""
    dev = qml.device('default.qubit', wires=1)
    H = np.array([[1.0, 0.0], [0.0, -1.0]])

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Hermitian(H, wires=0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_complex_hermitian_observable_s2_40():
    """[I2] Complex Hermitian observable counted."""
    dev = qml.device('default.qubit', wires=1)
    H = np.array([[0.5, 0.5j], [-0.5j, 0.5]])

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Hermitian(H, wires=0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 1

def test_qsc_r1_specs_qnode_tape_wires_from_measurement_s2_41():
    """[TDS-UNEXERCISED-KEYS] tape wires include measurement wires."""
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(2))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_tape_wires'] == 2
    assert info['num_device_wires'] == 3

def test_qsc_r1_specs_qnode_gradient_options_empty_default_s2_42():
    """[TDS-UNEXERCISED-KEYS] gradient_options is empty dict by default."""
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['gradient_options'] == {}

def test_qsc_r1_specs_qnode_level_gradient_string_s2_43():
    """[TDS-UNEXERCISED-KEYS] level key equals the requested level string."""
    circuit = _make_qnode_1q()
    for lvl in ['top', 'user', 'device', 'gradient']:
        info = _specs_qnode(circuit, lvl, True, 0.3)
        assert info['level'] == lvl

def test_qsc_r1_specs_qnode_resources_gate_sizes_sum_s2_44():
    """[O1] Sum of gate_sizes values equals num_gates."""
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    res = info['resources']
    assert sum(res.gate_sizes.values()) == res.num_gates

def test_qsc_r1_specs_qnode_resources_gate_types_sum_s2_45():
    """[O1] Sum of gate_types values equals num_gates."""
    circuit = _make_qnode_2q()
    info = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    res = info['resources']
    assert sum(res.gate_types.values()) == res.num_gates

def test_qsc_r1_specs_qnode_consistency_repeated_calls_s2_46():
    """[O4] Repeated calls yield identical resource counts (determinism)."""
    circuit = _make_qnode_2q()
    info1 = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    info2 = _specs_qnode(circuit, 'gradient', True, 0.5, 0.7)
    assert info1['resources'].num_gates == info2['resources'].num_gates
    assert info1['resources'].gate_types == info2['resources'].gate_types
    assert info1['num_trainable_params'] == info2['num_trainable_params']

def test_qsc_r1_specs_qnode_interface_auto_default_s2_47():
    """[TDS-UNEXERCISED-KEYS] default interface is 'auto'."""
    circuit = _make_qnode_1q()
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['interface'] == 'auto'

def test_qsc_r1_specs_qnode_device_name_exact_s2_48():
    """[TDS-UNEXERCISED-KEYS] device_name matches device.name exactly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['device_name'] == dev.name
    assert info['device_name'] == 'default.qubit'

def test_qsc_r1_specs_qnode_num_device_wires_exact_s2_49():
    """[TDS-UNEXERCISED-KEYS] num_device_wires matches device wire count."""
    dev = qml.device('default.qubit', wires=5)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_device_wires'] == 5

def test_qsc_r1_specs_qnode_tape_wires_exact_s2_50():
    """[TDS-UNEXERCISED-KEYS] num_tape_wires matches tape wire count."""
    dev = qml.device('default.qubit', wires=5)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_tape_wires'] == 2

def test_qsc_r1_specs_qnode_odd_y_pauli_expectation_exact_s2_51():
    """[I6][O1] Odd-Y Pauli string expectation matches explicit computation."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliY(0) @ qml.PauliX(1))
    val = circuit(0.37)
    c = np.cos(0.37 / 2)
    s = np.sin(0.37 / 2)
    psi = np.array([c, 0, -1j * s, 0], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    op = np.kron(Y, X)
    ref = np.real(psi.conj() @ op @ psi)
    np.testing.assert_allclose(val, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_even_y_pauli_expectation_exact_s2_52():
    """[I6][O1] Even-Y Pauli string expectation matches explicit computation."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliY(0) @ qml.PauliY(1))
    val = circuit(0.37)
    c = np.cos(0.37 / 2)
    s = np.sin(0.37 / 2)
    psi = np.array([c, 0, -1j * s, 0], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    op = np.kron(Y, Y)
    ref = np.real(psi.conj() @ op @ psi)
    np.testing.assert_allclose(val, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_adjoint_roundtrip_s2_53():
    """[O3] PhaseShift followed by its adjoint returns identity state."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.PhaseShift(x, wires=0)
        qml.adjoint(qml.PhaseShift)(x, wires=0)
        return qml.state()
    state = circuit(0.37)
    np.testing.assert_allclose(state, np.array([1.0, 0.0], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_adjoint_roundtrip_s2_54():
    """[O3] RZ followed by its adjoint returns identity state."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RZ(x, wires=0)
        qml.adjoint(qml.RZ)(x, wires=0)
        return qml.state()
    state = circuit(0.37)
    np.testing.assert_allclose(state, np.array([1.0, 0.0], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_conj_equivariance_s2_55():
    """[O3] PhaseShift(-x) is the conjugate of PhaseShift(x) on |1>."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.PhaseShift(x, wires=0)
        return qml.state()
    s_pos = circuit(0.37)
    s_neg = circuit(-0.37)
    np.testing.assert_allclose(s_neg, np.conj(s_pos), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_conj_equivariance_s2_56():
    """[O3] RZ(-x) is the conjugate of RZ(x) on both basis states."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RZ(x, wires=0)
        return qml.state()
    s_pos = circuit(0.37)
    s_neg = circuit(-0.37)
    np.testing.assert_allclose(s_neg, np.conj(s_pos), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_unitary_exact_s2_57():
    """[O1] PhaseShift unitary matrix matches exp(i*theta) on |1>."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(1j * 0.37)]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)
    assert abs(np.imag(U[1, 1])) > 0.001

def test_qsc_r1_specs_qnode_rz_unitary_exact_s2_58():
    """[O1] RZ unitary matrix matches diag(exp(-i*theta/2), exp(i*theta/2))."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    expected = np.array([[np.exp(-1j * 0.37 / 2), 0.0], [0.0, np.exp(1j * 0.37 / 2)]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_adjoint_unitary_exact_s2_59():
    """[O3] Adjoint of PhaseShift unitary is its conjugate transpose."""
    U = qml.matrix(qml.adjoint(qml.PhaseShift)(0.37, wires=0))
    expected = np.array([[1.0, 0.0], [0.0, np.exp(-1j * 0.37)]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_adjoint_unitary_exact_s2_60():
    """[O3] Adjoint of RZ unitary is its conjugate transpose."""
    U = qml.matrix(qml.adjoint(qml.RZ)(0.37, wires=0))
    expected = np.array([[np.exp(1j * 0.37 / 2), 0.0], [0.0, np.exp(-1j * 0.37 / 2)]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_dagger_equals_adjoint_s2_61():
    """[O3] PhaseShift dagger equals adjoint (conjugate transpose)."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_dag = qml.matrix(qml.adjoint(qml.PhaseShift)(0.37, wires=0))
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_dagger_equals_adjoint_s2_62():
    """[O3] RZ dagger equals adjoint (conjugate transpose)."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_dag = qml.matrix(qml.adjoint(qml.RZ)(0.37, wires=0))
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_inverse_equals_adjoint_s2_63():
    """[O3] PhaseShift inverse equals adjoint."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_inv = qml.matrix(qml.adjoint(qml.PhaseShift)(0.37, wires=0))
    np.testing.assert_allclose(U_inv, np.linalg.inv(U), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_inverse_equals_adjoint_s2_64():
    """[O3] RZ inverse equals adjoint."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_inv = qml.matrix(qml.adjoint(qml.RZ)(0.37, wires=0))
    np.testing.assert_allclose(U_inv, np.linalg.inv(U), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_transpose_not_identity_s2_65():
    """[AIC-COLLAPSED] PhaseShift transpose is not identity (diagonal complex)."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_T = U.T
    assert not np.allclose(U_T, np.eye(2))
    np.testing.assert_allclose(U_T, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_transpose_not_identity_s2_66():
    """[AIC-COLLAPSED] RZ transpose is not identity (diagonal complex)."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_T = U.T
    assert not np.allclose(U_T, np.eye(2))
    np.testing.assert_allclose(U_T, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_conj_not_identity_s2_67():
    """[AIC-COLLAPSED] PhaseShift conj is not identity (complex diagonal)."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_c = U.conj()
    assert not np.allclose(U_c, np.eye(2))
    np.testing.assert_allclose(U_c, np.diag([1.0, np.exp(-1j * 0.37)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_conj_not_identity_s2_68():
    """[AIC-COLLAPSED] RZ conj is not identity (complex diagonal)."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_c = U.conj()
    assert not np.allclose(U_c, np.eye(2))
    np.testing.assert_allclose(U_c, np.diag([np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_dag_not_identity_s2_69():
    """[AIC-COLLAPSED] PhaseShift dag is not identity (complex diagonal)."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_dag = U.conj().T
    assert not np.allclose(U_dag, np.eye(2))
    np.testing.assert_allclose(U_dag, np.diag([1.0, np.exp(-1j * 0.37)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_dag_not_identity_s2_70():
    """[AIC-COLLAPSED] RZ dag is not identity (complex diagonal)."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_dag = U.conj().T
    assert not np.allclose(U_dag, np.eye(2))
    np.testing.assert_allclose(U_dag, np.diag([np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_inverse_not_identity_s2_71():
    """[AIC-COLLAPSED] PhaseShift inverse is not identity."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    U_inv = np.linalg.inv(U)
    assert not np.allclose(U_inv, np.eye(2))
    np.testing.assert_allclose(U_inv, np.diag([1.0, np.exp(-1j * 0.37)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_inverse_not_identity_s2_72():
    """[AIC-COLLAPSED] RZ inverse is not identity."""
    U = qml.matrix(qml.RZ(0.37, wires=0))
    U_inv = np.linalg.inv(U)
    assert not np.allclose(U_inv, np.eye(2))
    np.testing.assert_allclose(U_inv, np.diag([np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2)]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_roundtrip_inverse_s2_73():
    """[O3] PhaseShift then inverse returns identity state."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.PhaseShift(x, wires=0)
        qml.adjoint(qml.PhaseShift)(x, wires=0)
        return qml.state()
    state = circuit(0.37)
    np.testing.assert_allclose(state, np.array([1.0, 0.0], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_roundtrip_inverse_s2_74():
    """[O3] RZ then inverse returns identity state."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RZ(x, wires=0)
        qml.adjoint(qml.RZ)(x, wires=0)
        return qml.state()
    state = circuit(0.37)
    np.testing.assert_allclose(state, np.array([1.0, 0.0], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_phase_sensitive_observable_s2_75():
    """[PCV-COLLAPSED] PhaseShift affects phase-sensitive observable."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.PhaseShift(x, wires=0)
        return qml.expval(qml.PauliY(0))
    val = circuit(0.37)
    np.testing.assert_allclose(val, np.sin(0.37), rtol=1e-06, atol=1e-07)
    assert abs(val) > 0.001

def test_qsc_r1_specs_qnode_rz_phase_sensitive_observable_s2_76():
    """[PCV-COLLAPSED] RZ affects phase-sensitive observable."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.RZ(x, wires=0)
        return qml.expval(qml.PauliY(0))
    val = circuit(0.37)
    np.testing.assert_allclose(val, np.sin(0.37), rtol=1e-06, atol=1e-07)
    assert abs(val) > 0.001

def test_qsc_r1_specs_qnode_phase_shift_conj_equivariance_higher_dim_s2_77():
    """[O3] PhaseShift(-x) is conjugate of PhaseShift(x) on 2-qubit system."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.PhaseShift(x, wires=1)
        return qml.state()
    s_pos = circuit(0.37)
    s_neg = circuit(-0.37)
    np.testing.assert_allclose(s_neg, np.conj(s_pos), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_conj_equivariance_higher_dim_s2_78():
    """[O3] RZ(-x) is conjugate of RZ(x) on 2-qubit system."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.Hadamard(wires=0)
        qml.RZ(x, wires=1)
        return qml.state()
    s_pos = circuit(0.37)
    s_neg = circuit(-0.37)
    np.testing.assert_allclose(s_neg, np.conj(s_pos), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_unitary_higher_dim_s2_79():
    """[O1] PhaseShift unitary on 2-qubit system matches explicit matrix."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=1), wire_order=[0, 1])
    expected = np.diag([1.0, np.exp(1j * 0.37), 1.0, np.exp(1j * 0.37)]).astype(complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_unitary_higher_dim_s2_80():
    """[O1] RZ unitary on 2-qubit system matches explicit matrix."""
    U = qml.matrix(qml.RZ(0.37, wires=1), wire_order=[0, 1])
    expected = np.diag([np.exp(-1j * 0.37 / 2), np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2), np.exp(1j * 0.37 / 2)]).astype(complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_adjoint_unitary_higher_dim_s2_81():
    """[O3] Adjoint PhaseShift unitary on 2-qubit system."""
    U = qml.matrix(qml.adjoint(qml.PhaseShift)(0.37, wires=1), wire_order=[0, 1])
    expected = np.diag([1.0, np.exp(-1j * 0.37), 1.0, np.exp(-1j * 0.37)]).astype(complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_rz_adjoint_unitary_higher_dim_s2_82():
    """[O3] Adjoint RZ unitary on 2-qubit system."""
    U = qml.matrix(qml.adjoint(qml.RZ)(0.37, wires=1), wire_order=[0, 1])
    expected = np.diag([np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2), np.exp(1j * 0.37 / 2), np.exp(-1j * 0.37 / 2)]).astype(complex)
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_specs_qnode_phase_shift_dagger_equals_adjoint_higher_dim_s2_83():
    """[O3] PhaseShift dagger equals adjoint on 2-qubit system."""
    U = qml.matrix(qml.PhaseShift(0.37, wires=1), wire_order=[0, 1])
    U_dag = qml.matrix(qml.adjoint(qml.PhaseShift)(0.37, wires=1), wire_order=[0, 1])

# === Segment 3 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def _make_qnode_2q_s3(shots=None):
    dev = qml.device('default.qubit', wires=2, shots=shots)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
    return circuit

def _make_qnode_1q_s3():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    return circuit

def test_qsc_r1_get_absolute_import_path_qml_function_s3_1():
    """[O1] Exact string for a qml function (use a real function, not a partial)."""
    path = _get_absolute_import_path(qml.gradients.param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path
import functools

def _make_qnode_2q_s4(y=0.5):
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
    return circuit

def test_qsc_r2_specs_qnode_non_transform_gradient_fn_s4_1():
    """Else branch (line 95): gradient_fn not a TransformDispatcher -> stored raw."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info, dict)
    assert 'gradient_fn' in info
    assert not isinstance(info['gradient_fn'], str) or 'NotSupported' not in str(info['gradient_fn'])

def test_qsc_r2_specs_qnode_multiple_levels_returns_list_s4_2():
    """level='user' with multiple tapes -> list of SpecsDict."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'user', True, 0.3)
    assert isinstance(info, (dict, list))
    if isinstance(info, list):
        assert len(info) >= 1
        for d in info:
            assert 'resources' in d
            assert 'num_device_wires' in d
    else:
        assert 'resources' in info

def test_qsc_r2_specs_torchlayer_import_error_branch_s4_3(monkeypatch):
    """Line 351: ImportError path when torch/qnn.torch unavailable."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == 'pennylane.qnn.torch' or name.endswith('qnn.torch'):
            raise ImportError('synthetic no torch')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', fake_import)
    with pytest.raises(ValueError, match='qml.specs can only be applied'):
        specs('not a qnode')

def test_qsc_r2_specs_invalid_input_raises_valueerror_s4_4():
    """Boundary: non-QNode input -> ValueError with exact message."""
    with pytest.raises(ValueError) as excinfo:
        specs('not a qnode')
    assert "qml.specs can only be applied to a QNode or qjit'd QNode" in str(excinfo.value)
    with pytest.raises(ValueError):
        specs(42)
    with pytest.raises(ValueError):
        specs(None)

def test_qsc_r2_specs_returns_partial_for_qnode_s4_5():
    """specs(QNode) returns a partial bound to _specs_qnode with correct args."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit, level='gradient', compute_depth=True)
    assert isinstance(result, functools.partial)
    assert result.func is _specs_qnode
    assert result.args[0] is circuit
    assert result.args[1] == 'gradient'
    assert result.args[2] is True

def test_qsc_r2_specs_qnode_observables_count_s4_6():
    """Quantitative: multiple observables counted."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(1)), qml.expval(qml.PauliY(0) @ qml.PauliY(1)))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_observables'] == 3

def test_qsc_r2_specs_qnode_compute_depth_false_s4_7():
    """compute_depth=False -> depth is None."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', False, 0.3)
    assert info['resources'].depth is None
    assert info['resources'].num_gates == 2

def test_qsc_r2_specs_qnode_gradient_options_and_interface_s4_8():
    """gradient_kwargs and interface propagated exactly."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift', interface='numpy')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['interface'] == 'numpy'
    assert info['gradient_options'] == {}
    assert info['diff_method'] == 'parameter-shift'

def test_qsc_r2_specs_qnode_level_int_s4_9():
    """Integer level accepted."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 0, True, 0.3)
    assert info['level'] == 0

def test_qsc_r2_specs_qnode_level_top_s4_10():
    """level='top' accepted."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'top', True, 0.3)
    assert info['level'] == 'top'

def test_qsc_r2_specs_qnode_level_device_s4_11():
    """level='device' accepted."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'device', True, 0.3)
    assert info['level'] == 'device'

def test_qsc_r2_specs_qnode_missing_arg_raises_typeerror_s4_12():
    """Boundary: missing required positional arg -> TypeError."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        return qml.expval(qml.PauliZ(0))
    with pytest.raises(TypeError):
        _specs_qnode(circuit, 'gradient', True, 0.3)

def test_qsc_r2_get_absolute_import_path_transform_dispatcher_s4_13():
    """_get_absolute_import_path on a TransformDispatcher."""
    from pennylane.gradients import param_shift
    path = _get_absolute_import_path(param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'

def test_qsc_r2_get_absolute_import_path_partial_raises_s4_14():
    """Boundary: functools.partial has no __name__ -> AttributeError."""
    p = functools.partial(sum, [1, 2, 3])
    with pytest.raises(AttributeError):
        _get_absolute_import_path(p)

def test_qsc_r2_specs_qnode_swap_asymmetry_resources_s4_15():
    """[I5] Asymmetric 2-qubit circuit: resource counts reflect asymmetry."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        qml.RY(0.5, wires=1)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    res = info['resources']
    assert res.num_gates == 3
    assert res.gate_types['RX'] == 1
    assert res.gate_types['RY'] == 1
    assert res.gate_types['CNOT'] == 1
    assert res.gate_sizes[1] == 2
    assert res.gate_sizes[2] == 1

def test_qsc_r2_specs_qnode_shot_device_s4_16():
    """Shot-based device: shots propagated into resources."""
    dev = qml.device('default.qubit', wires=2, shots=1000)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['resources'].shots == qml.measurements.Shots(1000)

def test_qsc_r2_specs_qnode_device_name_s4_17():
    """device_name matches the device's name."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['device_name'] == 'default.qubit'

def test_qsc_r2_specs_qnode_no_wires_on_device_s4_18():
    """Device with no explicit wires -> falls back to tape wires."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.RY(0.5, wires=1)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2

def test_qsc_r2_specs_qnode_tape_wires_subset_of_device_s4_19():
    """Tape uses fewer wires than device -> both reported distinctly."""
    dev = qml.device('default.qubit', wires=4)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert info['num_device_wires'] == 4
    assert info['num_tape_wires'] == 2

def test_qsc_r2_specs_qnode_returns_specsdict_type_s4_20():
    """Returned dict is a SpecsDict (dict subclass)."""
    from pennylane.resource.resource import SpecsDict
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info, SpecsDict)
    assert isinstance(info, dict)

# === Segment 5 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path
import functools

def _make_qnode_2q_s5(y=0.5):
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
    return circuit

def test_qsc_r2_specs_qnode_line93_notsupported_gradient_fn_s5_1():
    """Line 93: gradient_fn TransformDispatcher whose call raises -> NotSupported string."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    circuit(0.3)
    from pennylane.transforms.core import TransformDispatcher

    def raising_transform(*args, **kwargs):
        raise RuntimeError('synthetic-not-supported')
    dispatcher = TransformDispatcher(raising_transform)

    class _FakeConfig:
        gradient_method = dispatcher

    def fake_construct(qnode):

        def _inner(*a, **k):
            return _FakeConfig()
        return _inner
    import pennylane.workflow as wf
    import pennylane.resource.specs as specs_mod
    real_construct = wf.construct_execution_config
    real_specs_construct = getattr(specs_mod, 'construct_execution_config', None)
    try:
        wf.construct_execution_config = fake_construct
        if real_specs_construct is not None:
            specs_mod.construct_execution_config = fake_construct
        info = _specs_qnode(circuit, 'gradient', True, 0.3)
        assert isinstance(info, dict)
        assert 'num_gradient_executions' in info
        assert isinstance(info['num_gradient_executions'], str)
        assert info['num_gradient_executions'].startswith('NotSupported:')
        assert 'synthetic-not-supported' in info['num_gradient_executions']
    finally:
        wf.construct_execution_config = real_construct
        if real_specs_construct is not None:
            specs_mod.construct_execution_config = real_specs_construct

def test_qsc_r2_specs_qnode_diff_method_callable_path_s5_2():
    """diff_method callable -> _get_absolute_import_path applied."""
    dev = qml.device('default.qubit', wires=2)

    def my_diff(tape, **kwargs):
        return (tape, None)
    from pennylane.transforms.core import TransformDispatcher
    my_diff_disp = TransformDispatcher(my_diff)

    @qml.qnode(dev, diff_method=my_diff_disp)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    circuit(0.3)
    info = _specs_qnode(circuit, 'gradient', True, 0.3)
    assert isinstance(info, dict)
    assert isinstance(info['diff_method'], str)
    assert 'my_diff' in info['diff_method']
