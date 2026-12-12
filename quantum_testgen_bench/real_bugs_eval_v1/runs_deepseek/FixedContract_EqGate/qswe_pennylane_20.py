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

def _make_qnode(seed=42, n_wires=2):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.1, 1.0, size=4)
    dev = qml.device('default.qubit', wires=n_wires)

    @qml.qnode(dev)
    def circuit(x, y, z, w):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(z, wires=0)
        qml.RX(w, wires=1)
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))
    return (circuit, angles)

def test_fceg_r1_specs_returns_partial_for_qnode_s2_1():
    circuit, _ = _make_qnode()
    res = specs(circuit)
    assert callable(res)
    assert res.func is _specs_qnode
    assert res.args[0] is circuit

def test_fceg_r1_specs_resources_gate_counts_s2_2():
    circuit, angles = _make_qnode()
    info = _specs_qnode(circuit, 'gradient', True, *angles)
    res = info['resources']
    assert res.num_wires == 2
    assert res.num_gates == 5
    assert res.gate_types['RX'] == 2
    assert res.gate_types['RY'] == 1
    assert res.gate_types['RZ'] == 1
    assert res.gate_types['CNOT'] == 1
    assert res.gate_sizes[1] == 4
    assert res.gate_sizes[2] == 1

def test_fceg_r1_specs_level_top_vs_gradient_s2_3():
    circuit, angles = _make_qnode()
    info_top = _specs_qnode(circuit, 'top', True, *angles)
    info_grad = _specs_qnode(circuit, 'gradient', True, *angles)
    assert info_top['level'] == 'top'
    assert info_grad['level'] == 'gradient'
    assert info_top['resources'].num_gates == info_grad['resources'].num_gates

def test_fceg_r1_specs_invalid_input_raises_valueerror_s2_4():
    with pytest.raises(ValueError, match='qml.specs can only be applied'):
        specs('not a qnode')
    with pytest.raises(ValueError, match='qml.specs can only be applied'):
        specs(42)

def test_fceg_r1_get_absolute_import_path_param_shift_s2_5():
    path = _get_absolute_import_path(qml.gradients.param_shift)
    assert path == 'pennylane.gradients.parameter_shift.param_shift'

def test_fceg_r1_specs_gradient_fn_is_string_for_param_shift_s2_6():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.37)
    assert isinstance(info['gradient_fn'], str)
    assert 'param_shift' in info['gradient_fn']
    assert info['diff_method'] == 'parameter-shift'

def test_fceg_r1_specs_compute_depth_false_s2_7():
    circuit, angles = _make_qnode()
    info = _specs_qnode(circuit, 'gradient', False, *angles)
    res = info['resources']
    assert res.depth is None
    assert res.num_gates == 5

# === Segment 3 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def _make_qnode_s3(wires=2, shots=None):
    dev = qml.device('default.qubit', wires=wires, shots=shots)

    @qml.qnode(dev)
    def circuit(w, x):
        qml.RX(w, wires=0)
        qml.RY(x, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliY(1))
    return circuit

def test_fceg_r2_specs_returns_partial_for_qnode_s3_1():
    """specs(QNode) returns a partial bound to _specs_qnode with the qnode."""
    qnode = _make_qnode_s3()
    res = specs(qnode)
    assert isinstance(res, type(qml.specs(qnode)))
    info = res(0.5, 0.7)
    assert isinstance(info, dict)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['device_name'] == 'default.qubit'
    assert info['level'] == 'gradient'
    assert info['interface'] == 'auto'

def test_fceg_r2_specs_invalid_input_raises_valueerror_s3_2():
    """Documented contract: non-QNode input raises ValueError."""
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs('not a qnode')
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs(42)

def test_fceg_r2_specs_qnode_levels_differential_s3_3():
    """Differential cross-check: different levels give consistent metadata."""
    qnode = _make_qnode_s3()
    for level in ('top', 'user', 'device', 'gradient'):
        info = specs(qnode, level=level)(0.3, 0.9)
        assert info['level'] == level
        assert info['num_device_wires'] == 2
        assert info['num_tape_wires'] == 2
        assert info['device_name'] == 'default.qubit'
        assert 'resources' in info
        assert 'num_observables' in info
        assert 'num_trainable_params' in info

def test_fceg_r2_specs_qnode_int_level_s3_4():
    """Integer level is accepted and echoed back."""
    qnode = _make_qnode_s3()
    info = specs(qnode, level=0)(0.1, 0.2)
    assert info['level'] == 0
    assert info['num_device_wires'] == 2

def test_fceg_r2_specs_qnode_compute_depth_flag_s3_5():
    """compute_depth flag toggles depth computation but keeps other fields."""
    qnode = _make_qnode_s3()
    info_true = specs(qnode, compute_depth=True)(0.4, 0.6)
    info_false = specs(qnode, compute_depth=False)(0.4, 0.6)
    assert info_true['num_device_wires'] == info_false['num_device_wires'] == 2
    assert info_true['device_name'] == info_false['device_name']
    assert info_true['level'] == info_false['level'] == 'gradient'
    assert 'resources' in info_true
    assert 'resources' in info_false

def test_fceg_r2_get_absolute_import_path_roundtrip_s3_6():
    """_get_absolute_import_path returns module-qualified name for callables."""
    from pennylane.gradients import param_shift
    path = _get_absolute_import_path(param_shift)
    assert isinstance(path, str)
    assert path.endswith('param_shift')
    assert 'pennylane' in path
    module_name, _, attr = path.rpartition('.')
    import importlib
    mod = importlib.import_module(module_name)
    obj = getattr(mod, attr)
    assert obj is param_shift

# === Segment 4 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.resource.specs import specs, _specs_qnode, _get_absolute_import_path

def _make_qnode_s4(wires=2, shots=None):
    dev = qml.device('default.qubit', wires=wires, shots=shots)

    @qml.qnode(dev)
    def circuit(w, x):
        qml.RX(w, wires=0)
        qml.RY(x, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        return qml.expval(qml.PauliZ(0) @ qml.PauliY(1))
    return circuit

def test_fceg_r2_specs_qnode_gradient_fn_absolute_path_s4_1():
    """gradient_fn is reported as a string (path or sentinel like 'backprop')."""
    qnode = _make_qnode_s4()
    info = specs(qnode, level='gradient')(0.5, 0.5)
    assert 'gradient_fn' in info
    gf = info['gradient_fn']
    assert isinstance(gf, str)
    assert len(gf) > 0
    if '.' in gf:
        assert 'pennylane' in gf
    assert 'diff_method' in info

def test_fceg_r2_specs_qnode_phase_rich_circuit_resources_s4_2():
    """Phase-rich circuit with odd-Y Pauli observable: check resource counts."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(w, x):
        qml.RX(w, wires=0)
        qml.RY(x, wires=1)
        qml.CNOT(wires=[0, 1])
        qml.RZ(0.37, wires=0)
        qml.RY(0.73, wires=1)
        return qml.expval(qml.PauliX(0) @ qml.PauliY(1))
    info = specs(circuit, level='gradient')(0.37, 0.73)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['num_observables'] == 1
    ntp = info['num_trainable_params']
    assert isinstance(ntp, int)
    assert 0 <= ntp <= 2
    res = info['resources']
    gt = res.gate_types
    assert gt.get('RX', 0) >= 1
    assert gt.get('RY', 0) >= 1
    assert gt.get('CNOT', 0) >= 1
    assert gt.get('RZ', 0) >= 1

def test_fceg_r2_specs_qnode_qubit_asymmetric_s4_3():
    """Qubit-asymmetric 2-qubit circuit: metadata reflects wire counts."""
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit(w):
        qml.RX(w, wires=0)
        qml.CNOT(wires=[0, 2])
        qml.RY(0.5, wires=2)
        return qml.expval(qml.PauliZ(2))
    info = specs(circuit, level='gradient')(0.3)
    assert info['num_device_wires'] == 3
    assert info['num_tape_wires'] == 2
    assert info['num_observables'] == 1
    ntp = info['num_trainable_params']
    assert isinstance(ntp, int)
    assert 0 <= ntp <= 1
