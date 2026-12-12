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
