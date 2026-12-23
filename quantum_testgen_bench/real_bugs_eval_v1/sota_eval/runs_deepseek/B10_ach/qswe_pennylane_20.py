# === Segment 0 ===
import json
import os
from collections import defaultdict
from functools import partial
from unittest.mock import MagicMock, patch
import pytest
import pennylane as qml
from pennylane.resource import specs as specs_module
from pennylane.resource.specs import _get_absolute_import_path, _specs_qnode, specs
from pennylane.resource.resource import Resources, SpecsDict

@pytest.fixture
def simple_qnode():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))
    return circuit

def test_get_absolute_import_path_returns_module_and_name_s0_1():

    def my_fn():
        pass
    path = _get_absolute_import_path(my_fn)
    assert path.endswith('.my_fn')
    assert 'test' in path or 'specs' in path

def test_get_absolute_import_path_builtin_like_s0_2():
    path = _get_absolute_import_path(qml.gradients.param_shift)
    assert isinstance(path, str)
    assert '.' in path

def test_specs_returns_partial_for_qnode_s0_3(simple_qnode):
    result = specs(simple_qnode)
    assert isinstance(result, partial)
    assert result.func is _specs_qnode

def test_specs_raises_for_invalid_object_s0_4():
    with pytest.raises(ValueError, match='can only be applied to a QNode'):
        specs(object())

def test_specs_raises_for_non_qnode_callable_s0_5():

    def not_a_qnode(x):
        return x
    with pytest.raises(ValueError, match='can only be applied to a QNode'):
        specs(not_a_qnode)

def test_specs_accepts_level_and_compute_depth_s0_6(simple_qnode):
    result = specs(simple_qnode, level='device', compute_depth=False)
    assert isinstance(result, partial)
    assert result.args[1] == 'device'
    assert result.args[2] is False

def test_specs_qnode_returns_dict_for_single_tape_s0_7(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info, dict)
    assert 'resources' in info
    assert 'num_device_wires' in info
    assert 'num_tape_wires' in info
    assert 'device_name' in info
    assert 'level' in info
    assert 'gradient_options' in info
    assert 'interface' in info
    assert 'diff_method' in info
    assert 'gradient_fn' in info

def test_specs_qnode_basic_values_s0_8(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['device_name'] == 'default.qubit'
    assert info['level'] == 'gradient'
    assert info['interface'] == 'auto'

def test_specs_qnode_resources_is_resources_instance_s0_9(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info['resources'], Resources)

def test_specs_qnode_resources_gate_counts_s0_10(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    resources = info['resources']
    assert resources.num_gates >= 2
    assert resources.num_wires == 2

def test_specs_qnode_level_top_s0_11(simple_qnode):
    info = _specs_qnode(simple_qnode, 'top', True, 0.5)
    assert info['level'] == 'top'

def test_specs_qnode_level_device_s0_12(simple_qnode):
    info = _specs_qnode(simple_qnode, 'device', True, 0.5)
    assert info['level'] == 'device'

def test_specs_qnode_level_user_s0_13(simple_qnode):
    info = _specs_qnode(simple_qnode, 'user', True, 0.5)
    assert info['level'] == 'user'

def test_specs_qnode_compute_depth_false_s0_14(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', False, 0.5)
    assert isinstance(info, dict)
    assert 'resources' in info

def test_specs_qnode_gradient_options_present_s0_15(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info['gradient_options'], dict)

def test_specs_qnode_diff_method_string_s0_16(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info['diff_method'], str)

def test_specs_qnode_gradient_fn_present_s0_17(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert 'gradient_fn' in info

def test_specs_qnode_num_gradient_executions_s0_18(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    if 'num_gradient_executions' in info:
        nge = info['num_gradient_executions']
        assert isinstance(nge, (int, str))
        if isinstance(nge, str):
            assert nge.startswith('NotSupported:')

def test_specs_qnode_returns_list_for_multiple_tapes_s0_19():
    dev = qml.device('default.qubit', wires=2)

    @qml.transforms.split_non_commuting
    @qml.qnode(dev)
    def circuit2(x):
        qml.RX(x, wires=0)
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0)))
    info = _specs_qnode(circuit2, 'gradient', True, 0.5)
    assert isinstance(info, (dict, list))

def test_specs_qnode_with_callable_diff_method_s0_20():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev, diff_method=qml.gradients.param_shift)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info['diff_method'], str)
    assert '.' in info['diff_method']

def test_specs_qnode_with_interface_s0_21(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert info['interface'] in ('auto', 'numpy', 'torch', 'tf', 'jax', None)

def test_specs_qnode_specs_dict_type_s0_22(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info, SpecsDict)

def test_specs_end_to_end_simple_s0_23(simple_qnode):
    info = specs(simple_qnode)(0.5)
    assert isinstance(info, dict)
    assert 'resources' in info
    assert info['num_device_wires'] == 2

def test_specs_end_to_end_with_level_s0_24(simple_qnode):
    info = specs(simple_qnode, level='device')(0.5)
    assert info['level'] == 'device'

def test_specs_end_to_end_compute_depth_false_s0_25(simple_qnode):
    info = specs(simple_qnode, compute_depth=False)(0.5)
    assert isinstance(info, dict)

def test_specs_end_to_end_resources_attributes_s0_26(simple_qnode):
    info = specs(simple_qnode)(0.5)
    resources = info['resources']
    assert hasattr(resources, 'num_wires')
    assert hasattr(resources, 'num_gates')
    assert hasattr(resources, 'gate_types')
    assert hasattr(resources, 'gate_sizes')
    assert hasattr(resources, 'depth')

def test_specs_end_to_end_gate_types_dict_s0_27(simple_qnode):
    info = specs(simple_qnode)(0.5)
    gate_types = info['resources'].gate_types
    assert isinstance(gate_types, dict)
    assert len(gate_types) > 0

def test_specs_end_to_end_gate_sizes_dict_s0_28(simple_qnode):
    info = specs(simple_qnode)(0.5)
    gate_sizes = info['resources'].gate_sizes
    assert isinstance(gate_sizes, dict)
    assert all((isinstance(k, int) for k in gate_sizes.keys()))

def test_specs_qjit_raises_for_non_qnode_original_function_s0_29():
    pytest.importorskip('catalyst')
    from pennylane.resource.specs import _specs_qjit
    fake_qjit = MagicMock()
    fake_qjit.original_function = lambda x: x
    with pytest.raises(ValueError, match='can only be applied to a QNode'):
        _specs_qjit(fake_qjit, 'device', True, 0.5)

def test_specs_qjit_raises_for_unsupported_level_s0_30():
    pytest.importorskip('catalyst')
    from pennylane.resource.specs import _specs_qjit
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    fake_qjit = MagicMock()
    fake_qjit.original_function = circuit
    fake_qjit.device = dev
    with pytest.raises(NotImplementedError, match='Unsupported level argument'):
        _specs_qjit(fake_qjit, 'gradient', True, 0.5)

def test_specs_dict_is_dict_subclass_s0_31(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info, dict)
    assert isinstance(info, SpecsDict)

def test_specs_dict_contains_expected_keys_s0_32(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    expected_keys = {'resources', 'num_device_wires', 'num_tape_wires', 'device_name', 'level', 'gradient_options', 'interface', 'diff_method', 'gradient_fn'}
    assert expected_keys.issubset(set(info.keys()))

def test_resources_from_specs_has_shots_s0_33(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    resources = info['resources']
    assert hasattr(resources, 'shots')

def test_resources_from_specs_depth_is_int_s0_34(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info['resources'].depth, int)

def test_resources_from_specs_num_gates_is_int_s0_35(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    assert isinstance(info['resources'].num_gates, int)

def test_specs_qnode_num_device_wires_matches_device_s0_36():
    dev = qml.device('default.qubit', wires=4)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_device_wires'] == 4
    assert info['num_tape_wires'] == 1

def test_specs_qnode_num_tape_wires_matches_tape_s0_37():
    dev = qml.device('default.qubit', wires=3)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['num_tape_wires'] == 3

def test_specs_qnode_gradient_fn_string_or_transform_s0_38(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    gradient_fn = info['gradient_fn']
    assert gradient_fn is None or isinstance(gradient_fn, str)

def test_specs_qnode_num_gradient_executions_int_or_str_s0_39(simple_qnode):
    info = _specs_qnode(simple_qnode, 'gradient', True, 0.5)
    if 'num_gradient_executions' in info:
        nge = info['num_gradient_executions']
        assert isinstance(nge, (int, str))
        if isinstance(nge, str):
            assert nge.startswith('NotSupported:')

@pytest.mark.parametrize('level', ['top', 'user', 'device', 'gradient'])
def test_specs_qnode_all_string_levels_s0_40(simple_qnode, level):
    info = _specs_qnode(simple_qnode, level, True, 0.5)
    assert info['level'] == level

def test_specs_qnode_integer_level_s0_41(simple_qnode):
    info = _specs_qnode(simple_qnode, 0, True, 0.5)
    assert info['level'] == 0

def test_specs_qnode_none_level_s0_42(simple_qnode):
    info = _specs_qnode(simple_qnode, None, True, 0.5)
    assert info['level'] is None

def test_specs_torch_layer_dispatch_s0_43():
    pytest.importorskip('torch')
    from pennylane.qnn.torch import TorchLayer
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(inputs, weights):
        qml.RX(inputs[0], wires=0)
        qml.RY(weights[0], wires=1)
        return qml.expval(qml.PauliZ(0))
    layer = TorchLayer(circuit, {'weights': (1,)})
    result = specs(layer)
    assert isinstance(result, partial)
    assert result.func is _specs_qnode

# === Segment 1 ===
import json
import os
import warnings
from collections import defaultdict
from unittest import mock
import pytest
import pennylane as qml
from pennylane.resource import specs as specs_module
from pennylane.resource.specs import _get_absolute_import_path, _specs_qnode, specs
from pennylane.resource.resource import Resources, SpecsDict

def test_get_absolute_import_path_returns_module_and_name_s1_1():

    def my_fn():
        pass
    path = _get_absolute_import_path(my_fn)
    assert path.endswith('.my_fn')
    assert 'test_' in path or 'specs' in path

def test_get_absolute_import_path_builtin_s1_2():
    path = _get_absolute_import_path(len)
    assert path == 'builtins.len'

def test_specs_raises_value_error_for_non_qnode_s1_3():
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs(object())

def test_specs_raises_value_error_for_plain_function_s1_4():

    def f(x):
        return x
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs(f)

def test_specs_raises_value_error_for_none_s1_5():
    with pytest.raises(ValueError, match='qml.specs can only be applied to a QNode'):
        specs(None)

def test_specs_returns_partial_for_qnode_s1_6():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit)
    assert callable(result)
    assert result.func is _specs_qnode

def test_specs_default_level_is_gradient_s1_7():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit)
    assert result.args[1] == 'gradient'

def test_specs_accepts_int_level_s1_8():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit, level=0)
    assert callable(result)

def test_specs_accepts_slice_level_s1_9():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit, level=slice(0, 1))
    assert callable(result)

def test_specs_accepts_none_level_s1_10():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit, level=None)
    assert callable(result)

def test_specs_compute_depth_false_s1_11():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    result = specs(circuit, compute_depth=False)
    assert callable(result)

def test_specs_qnode_returns_specs_dict_for_single_tape_s1_12():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit(x):
        qml.RX(x, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(1))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info, SpecsDict)
    assert info['num_device_wires'] == 2
    assert info['num_tape_wires'] == 2
    assert info['device_name'] == 'default.qubit'
    assert info['level'] == 'gradient'
    assert info['interface'] == 'auto'
    assert 'gradient_fn' in info
    assert 'diff_method' in info
    assert 'gradient_options' in info

def test_specs_qnode_returns_list_for_multiple_tapes_s1_13():
    dev = qml.device('default.qubit', wires=2)

    @qml.transforms.split_non_commuting
    @qml.qnode(dev)
    def circuit2(x):
        qml.RX(x, wires=0)
        return (qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0)))
    info = _specs_qnode(circuit2, 'gradient', True, 0.5)
    if isinstance(info, list):
        assert len(info) >= 1
        for item in info:
            assert isinstance(item, SpecsDict)
    else:
        assert isinstance(info, SpecsDict)

def test_specs_qnode_callable_diff_method_uses_import_path_s1_14():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method=qml.gradients.param_shift)
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert isinstance(info['diff_method'], str)
    assert 'param_shift' in info['diff_method']

def test_specs_qnode_string_diff_method_preserved_s1_15():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, diff_method='backprop')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['diff_method'] == 'backprop'

def test_specs_qnode_gradient_options_preserved_s1_16():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, gradient_kwargs={'shifts': [0.1, 0.2]})
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['gradient_options'] == {'shifts': [0.1, 0.2]}

def test_specs_qnode_device_with_no_wires_uses_tape_wires_s1_17():
    """If device.wires is None, num_device_wires falls back to tape wires."""
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    with mock.patch.object(type(dev), 'wires', new_callable=mock.PropertyMock, return_value=None):
        info = _specs_qnode(circuit, 'gradient', True)
    assert info['num_device_wires'] == info['num_tape_wires']

def test_specs_qnode_level_top_s1_18():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'top', True)
    assert info['level'] == 'top'

def test_specs_qnode_level_device_s1_19():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'device', True)
    assert info['level'] == 'device'

def test_specs_qnode_level_user_s1_20():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'user', True)
    assert info['level'] == 'user'

def test_specs_qnode_compute_depth_false_omits_depth_s1_21():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', False)
    assert info.get('depth', None) is None

def test_specs_qnode_interface_torch_style_s1_22():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev, interface='autograd')
    def circuit(x):
        qml.RX(x, wires=0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True, 0.5)
    assert info['interface'] == 'autograd'

def test_specs_dict_is_dict_subclass_s1_23():
    d = SpecsDict()
    assert isinstance(d, dict)
    d['foo'] = 1
    assert d['foo'] == 1

def test_specs_qnode_resources_present_s1_24():
    dev = qml.device('default.qubit', wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(1))
    info = _specs_qnode(circuit, 'gradient', True)
    assert 'resources' in info
    assert isinstance(info['resources'], Resources)
    assert info['resources'].num_gates == 2
    assert info['resources'].num_wires == 2

def test_specs_qnode_empty_circuit_s1_25():
    dev = qml.device('default.qubit', wires=1)

    @qml.qnode(dev)
    def circuit():
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True)
    assert info['resources'].num_gates == 0
    assert info['num_tape_wires'] == 1

def test_specs_qnode_shots_preserved_s1_26():
    dev = qml.device('default.qubit', wires=1, shots=100)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True)
    assert info['resources'].shots.total_shots == 100

def test_specs_qnode_analytic_shots_s1_27():
    dev = qml.device('default.qubit', wires=1, shots=None)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(0)
        return qml.expval(qml.PauliZ(0))
    info = _specs_qnode(circuit, 'gradient', True)
    assert info['resources'].shots.total_shots is None
