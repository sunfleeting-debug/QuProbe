# === Segment 0 ===
import pytest
import pennylane as qml
from pennylane import numpy as pnp

def test_specs_basic_qnode_s0_1():
    """Test specs on a basic QNode with default level."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit)(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['device_name'] == 'default.qubit'
    assert res['num_device_wires'] == 2
    assert res['num_tape_wires'] == 2
    assert res['num_observables'] == 1
    assert res['num_trainable_params'] == 1
    assert 'resources' in res
    assert res['resources'].num_wires == 2
    assert res['resources'].num_gates == 2
    assert res['resources'].depth == 2

def test_specs_compute_depth_false_s0_2():
    """Test specs with compute_depth=False."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, compute_depth=False)(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['resources'].depth is None

def test_specs_level_top_s0_3():
    """Test specs with level='top'."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level='top')(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] == 'top'

def test_specs_level_user_s0_4():
    """Test specs with level='user'."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level='user')(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] == 'user'

def test_specs_level_device_s0_5():
    """Test specs with level='device'."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level='device')(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] == 'device'

def test_specs_level_int_s0_6():
    """Test specs with an integer level."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=(0, 1))
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level=0)(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] == 0

def test_specs_level_slice_s0_7():
    """Test specs with a slice level."""
    dev = qml.device('default.qubit', wires=2)

    @qml.transforms.merge_rotations
    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.RX(-x, wires=0)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level=slice(0, 1))(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] == slice(0, 1)

def test_specs_level_none_s0_8():
    """Test specs with level=None."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit, level=None)(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, dict)
    assert res['level'] is None

def test_specs_with_transforms_s0_9():
    """Test specs with transforms applied to the QNode."""
    dev = qml.device('default.qubit', wires=2)

    @qml.transforms.merge_rotations
    @qml.transforms.cancel_inverses
    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.RX(-x, wires=0)
        qml.X(0)
        qml.X(0)
        return qml.expval(qml.Z(0))
    res_top = qml.specs(circuit, level='top')(pnp.array(0.1, requires_grad=True))
    res_device = qml.specs(circuit, level='device')(pnp.array(0.1, requires_grad=True))
    assert res_top['resources'].num_gates == 4
    assert res_device['resources'].num_gates == 1
    assert res_device['resources'].gate_types['RX'] == 1

def test_specs_with_gradient_kwargs_s0_10():
    """Test specs with gradient_kwargs on the QNode."""
    dev = qml.device('default.qubit', wires=2)
    gradient_kwargs = {'shifts': pnp.pi / 4}

    @qml.qnode(dev, diff_method='parameter-shift', gradient_kwargs=gradient_kwargs)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit)(pnp.array(0.1, requires_grad=True))
    assert res['diff_method'] == 'parameter-shift'
    assert res['gradient_options'] == gradient_kwargs
    assert res['num_gradient_executions'] == 2

def test_specs_with_tape_splitting_transform_s0_11():
    """Test specs returns a list of dicts when a tape-splitting transform is included."""
    dev = qml.device('default.qubit', wires=2)

    @qml.transforms.split_non_commuting
    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0) + qml.X(0))
    res = qml.specs(circuit, level='device')(pnp.array(0.1, requires_grad=True))
    assert isinstance(res, list)
    assert len(res) == 2
    for r in res:
        assert isinstance(r, dict)
        assert 'resources' in r

def test_specs_with_errors_s0_12():
    """Test specs includes errors when a transform produces them."""
    dev = qml.device('default.qubit', wires=2)
    Hamiltonian = qml.dot([1.0, 0.5], [qml.X(0), qml.Y(0)])

    @qml.qnode(dev)
    def circuit():
        qml.TrotterProduct(Hamiltonian, time=1.0, n=4, order=2)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit)()
    assert 'errors' in res
    assert isinstance(res['errors'], dict)

def test_specs_interface_and_gradient_fn_s0_13():
    """Test specs reports interface and gradient_fn."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit)(pnp.array(0.1, requires_grad=True))
    assert 'interface' in res
    assert 'gradient_fn' in res
    assert res['gradient_fn'] is not None

def test_specs_shots_s0_14():
    """Test specs reports shots correctly."""
    dev = qml.device('default.qubit', wires=2, shots=100)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0))
    res = qml.specs(circuit)(pnp.array(0.1, requires_grad=True))
    assert res['resources'].shots.total_shots == 100

def test_specs_returns_callable_s0_15():
    """Test that specs returns a callable with the same signature."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x, y):
        qml.RX(x, wires=0)
        qml.RY(y, wires=1)
        return qml.expval(qml.Z(0))
    spec_fn = qml.specs(circuit)
    assert callable(spec_fn)
    res = spec_fn(pnp.array(0.1, requires_grad=True), pnp.array(0.2, requires_grad=True))
    assert isinstance(res, dict)
    assert res['num_trainable_params'] == 2

# === Segment 1 ===
import dataclasses
import pytest
import pennylane as qml
from pennylane.resource.specs import _specs_qnode

def test_specs_qnode_gradient_fn_raises_exception_s1_1(monkeypatch):
    """Test that when gradient_fn(tape) raises an exception, the except branch
    (line 89) and the NotSupported assignment (line 93) are executed."""
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='parameter-shift')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.Z(0))

    @qml.transform
    def failing_transform(tape):
        raise ValueError('gradient computation not supported')
    original_construct = qml.workflow.construct_execution_config

    def patched_construct(qnode, resolve=True):
        wrapper = original_construct(qnode, resolve=resolve)

        def inner(*args, **kwargs):
            config = wrapper(*args, **kwargs)
            return dataclasses.replace(config, gradient_method=failing_transform)
        return inner
    monkeypatch.setattr(qml.workflow, 'construct_execution_config', patched_construct)
    info = _specs_qnode(circuit, level='gradient', compute_depth=True, x=0.5)
    assert isinstance(info, dict)
    assert 'num_gradient_executions' in info
    assert info['num_gradient_executions'] == 'NotSupported: gradient computation not supported'
    assert info['gradient_fn'].endswith('.failing_transform')
