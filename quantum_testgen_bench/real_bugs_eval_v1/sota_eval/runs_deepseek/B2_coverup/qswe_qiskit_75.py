# === Segment 0 ===
import pytest
from qiskit.circuit.library import CXGate, UGate
from qiskit.transpiler import InstructionProperties, Target
from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_lengths_by_qubit

def test_build_gate_lengths_by_qubit_none_target_s0_1():
    """target=None should return an empty dict."""
    assert _build_gate_lengths_by_qubit(None) == {}

def test_build_gate_lengths_by_qubit_empty_target_s0_2():
    """A Target with no qargs should return an empty dict."""
    target = Target()
    assert not target.qargs
    assert _build_gate_lengths_by_qubit(target) == {}

def test_build_gate_lengths_by_qubit_with_durations_s0_3():
    """Target with instructions that have durations should populate the dict."""
    target = Target()
    u_props = {(0,): InstructionProperties(duration=5.23e-08, error=0.00038115), (1,): InstructionProperties(duration=4.52e-08, error=0.00032115)}
    target.add_instruction(UGate(0.1, 0.2, 0.3), u_props)
    cx_props = {(0, 1): InstructionProperties(duration=5.23e-07, error=0.00098115), (1, 0): InstructionProperties(duration=4.52e-07, error=0.00132115)}
    target.add_instruction(CXGate(), cx_props)
    gate_lengths = _build_gate_lengths_by_qubit(target)
    assert set(gate_lengths.keys()) == {(0,), (1,), (0, 1), (1, 0)}
    for qubits, entries in gate_lengths.items():
        assert isinstance(entries, list)
        assert len(entries) >= 1
        for operation, duration in entries:
            assert duration is not None
            assert duration > 0
    durations_by_qubits = {qubits: {op.name: dur for op, dur in entries} for qubits, entries in gate_lengths.items()}
    assert durations_by_qubits[0,]['u'] == pytest.approx(5.23e-08)
    assert durations_by_qubits[1,]['u'] == pytest.approx(4.52e-08)
    assert durations_by_qubits[0, 1]['cx'] == pytest.approx(5.23e-07)
    assert durations_by_qubits[1, 0]['cx'] == pytest.approx(4.52e-07)

def test_build_gate_lengths_by_qubit_no_durations_s0_4():
    """Target with instructions lacking durations should return an empty dict."""
    target = Target()
    u_props = {(0,): InstructionProperties(duration=None, error=0.00038115), (1,): InstructionProperties(duration=None, error=0.00032115)}
    target.add_instruction(UGate(0.1, 0.2, 0.3), u_props)
    gate_lengths = _build_gate_lengths_by_qubit(target)
    assert gate_lengths == {}

def test_build_gate_lengths_by_qubit_mixed_durations_s0_5():
    """Target with some instructions having durations and some not."""
    target = Target()
    u_props = {(0,): InstructionProperties(duration=5.23e-08, error=0.00038115), (1,): InstructionProperties(duration=None, error=0.00032115)}
    target.add_instruction(UGate(0.1, 0.2, 0.3), u_props)
    cx_props = {(0, 1): InstructionProperties(duration=None, error=0.00098115)}
    target.add_instruction(CXGate(), cx_props)
    gate_lengths = _build_gate_lengths_by_qubit(target)
    assert set(gate_lengths.keys()) == {(0,)}
    entries = gate_lengths[0,]
    assert len(entries) == 1
    operation, duration = entries[0]
    assert operation.name == 'u'
    assert duration == pytest.approx(5.23e-08)

# === Segment 1 ===
import pytest
from qiskit.circuit.library import CXGate, UGate
from qiskit.circuit import Parameter
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_errors_by_qubit

def test_build_gate_errors_by_qubit_none_target_s1_1():
    """target=None should return an empty dict."""
    assert _build_gate_errors_by_qubit(None) == {}

def test_build_gate_errors_by_qubit_empty_target_s1_2():
    """A target with no qargs should return an empty dict."""
    target = Target()
    assert not target.qargs
    assert _build_gate_errors_by_qubit(target) == {}

def test_build_gate_errors_by_qubit_with_errors_s1_3():
    """Target with instructions that have errors should populate the dict."""
    target = Target()
    theta = Parameter('theta')
    phi = Parameter('phi')
    lam = Parameter('lambda')
    u_props = {(0,): InstructionProperties(duration=5.23e-08, error=0.00038115), (1,): InstructionProperties(duration=4.52e-08, error=0.00032115)}
    target.add_instruction(UGate(theta, phi, lam), u_props)
    cx_props = {(0, 1): InstructionProperties(duration=5.23e-07, error=0.00098115), (1, 0): InstructionProperties(duration=4.52e-07, error=0.00132115)}
    target.add_instruction(CXGate(), cx_props)
    result = _build_gate_errors_by_qubit(target)
    assert set(result.keys()) == {(0,), (1,), (0, 1), (1, 0)}
    for qubits, expected_error in [((0,), 0.00038115), ((1,), 0.00032115)]:
        entries = result[qubits]
        assert len(entries) == 1
        op, err = entries[0]
        assert op.name == 'u'
        assert err == pytest.approx(expected_error)
    for qubits, expected_error in [((0, 1), 0.00098115), ((1, 0), 0.00132115)]:
        entries = result[qubits]
        assert len(entries) == 1
        op, err = entries[0]
        assert op.name == 'cx'
        assert err == pytest.approx(expected_error)

def test_build_gate_errors_by_qubit_no_error_skipped_s1_4():
    """Instructions with error=None should be skipped, and qubits with no
    valid errors should not appear in the result."""
    target = Target()
    theta = Parameter('theta')
    phi = Parameter('phi')
    lam = Parameter('lambda')
    u_props = {(0,): InstructionProperties(duration=5.23e-08, error=None)}
    target.add_instruction(UGate(theta, phi, lam), u_props)
    cx_props = {(0, 1): InstructionProperties(duration=5.23e-07, error=0.00098115)}
    target.add_instruction(CXGate(), cx_props)
    result = _build_gate_errors_by_qubit(target)
    assert (0,) not in result
    assert (0, 1) in result
    entries = result[0, 1]
    assert len(entries) == 1
    op, err = entries[0]
    assert op.name == 'cx'
    assert err == pytest.approx(0.00098115)

def test_build_gate_errors_by_qubit_missing_qubits_in_props_s1_5():
    """When target[name].get(qubits, None) returns None, error should be None
    and the entry should be skipped."""
    target = Target()
    theta = Parameter('theta')
    phi = Parameter('phi')
    lam = Parameter('lambda')
    u_props = {(0,): InstructionProperties(duration=5.23e-08, error=0.00038115)}
    target.add_instruction(UGate(theta, phi, lam), u_props)
    cx_props = {(0, 1): InstructionProperties(duration=5.23e-07, error=0.00098115)}
    target.add_instruction(CXGate(), cx_props)
    result = _build_gate_errors_by_qubit(target)
    assert (0,) in result
    assert result[0,][0][0].name == 'u'
    assert result[0,][0][1] == pytest.approx(0.00038115)
    assert (0, 1) in result
    assert result[0, 1][0][0].name == 'cx'
    assert result[0, 1][0][1] == pytest.approx(0.00098115)
    assert (1,) not in result

# === Segment 2 ===
from qiskit.transpiler.passes.synthesis.unitary_synthesis import _choose_bases

def test_choose_bases_none_basis_gates_s2_1():
    basis_dict = {'empty': [], 'u': ['u'], 'cx': ['cx']}
    result = _choose_bases(None, basis_dict=basis_dict)
    assert result == ['empty']

def test_choose_bases_with_basis_gates_and_custom_basis_dict_s2_2():
    basis_dict = {'u': ['u'], 'u3': ['u3'], 'cx': ['cx'], 'u_cx': ['u', 'cx']}
    result = _choose_bases(['u', 'cx'], basis_dict=basis_dict)
    assert result == ['u', 'cx', 'u_cx']

def test_choose_bases_default_basis_dict_s2_3():
    result = _choose_bases(['u', 'cx'])
    assert isinstance(result, list)
    assert all((isinstance(basis, str) for basis in result))

# === Segment 3 ===
import pytest
from qiskit.transpiler.passes.synthesis import unitary_synthesis
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis

def test_build_gate_lengths_with_target_s3_1(monkeypatch):
    """Exercise _build_gate_lengths with a target containing durations and None entries."""

    class FakeGateProps:

        def __init__(self, duration):
            self.duration = duration

    class FakeTarget:

        def __init__(self, data):
            self._data = data

        def items(self):
            return self._data.items()
    target_data = {'cx': {(0, 1): FakeGateProps(100.0), (1, 0): FakeGateProps(None), (2, 3): None}, 'u3': {(0,): FakeGateProps(50.0), (1,): FakeGateProps(25.0)}, 'id': {(0,): FakeGateProps(None)}}
    fake_target = FakeTarget(target_data)
    build_gate_lengths = getattr(unitary_synthesis, '_build_gate_lengths', None)
    if build_gate_lengths is None:
        build_gate_lengths = UnitarySynthesis._build_gate_lengths
    result = build_gate_lengths(fake_target)
    assert result == {'cx': {(0, 1): 100.0}, 'u3': {(0,): 50.0, (1,): 25.0}, 'id': {}}

def test_build_gate_lengths_none_target_s3_2():
    """Exercise _build_gate_lengths with target=None (returns empty dict)."""
    build_gate_lengths = getattr(unitary_synthesis, '_build_gate_lengths', None)
    if build_gate_lengths is None:
        build_gate_lengths = UnitarySynthesis._build_gate_lengths
    result = build_gate_lengths(None)
    assert result == {}

def test_build_gate_lengths_empty_target_s3_3():
    """Exercise _build_gate_lengths with an empty target."""

    class FakeTarget:

        def items(self):
            return {}.items()
    build_gate_lengths = getattr(unitary_synthesis, '_build_gate_lengths', None)
    if build_gate_lengths is None:
        build_gate_lengths = UnitarySynthesis._build_gate_lengths
    result = build_gate_lengths(FakeTarget())
    assert result == {}

# === Segment 4 ===
import pytest
from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_errors

class _FakeGateProps:

    def __init__(self, error):
        self.error = error

def test_build_gate_errors_none_target_s4_1():
    """target=None should return an empty dict (covers line 397 and 404)."""
    result = _build_gate_errors(None)
    assert result == {}

def test_build_gate_errors_with_target_s4_2():
    """Non-None target exercises lines 398-404 including all branches."""
    target = {'cx': {(0, 1): _FakeGateProps(0.01), (1, 0): _FakeGateProps(0.02), (2, 3): _FakeGateProps(None), (3, 2): None}, 'u3': {(0,): _FakeGateProps(0.005)}, 'empty_gate': {}}
    result = _build_gate_errors(target)
    assert result == {'cx': {(0, 1): 0.01, (1, 0): 0.02}, 'u3': {(0,): 0.005}, 'empty_gate': {}}
    assert (2, 3) not in result['cx']
    assert (3, 2) not in result['cx']

def test_build_gate_errors_all_none_props_s4_3():
    """Target where every gate_props is None or has error None."""
    target = {'cx': {(0, 1): None, (1, 0): _FakeGateProps(None)}}
    result = _build_gate_errors(target)
    assert result == {'cx': {}}

# === Segment 5 ===
import pytest
from qiskit.circuit.library import CXGate
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis import plugin
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis
from qiskit.transpiler.target import Target

def test_unitary_synthesis_init_default_method_s5_1():
    """Cover lines 140-159 with default method and no target."""
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'], approximation_degree=0.5, coupling_map=CouplingMap.from_line(3), pulse_optimize=False, natural_direction=False, synth_gates=['unitary'], method='default', min_qubits=2, plugin_config={'foo': 'bar'}, target=None, fallback_on_default=True)
    assert pass_._basis_gates == {'u3', 'cx'}
    assert pass_._approximation_degree == 0.5
    assert pass_._min_qubits == 2
    assert pass_.method == 'default'
    assert pass_.plugins is None
    assert pass_._coupling_map is not None
    assert pass_._pulse_optimize is False
    assert pass_._natural_direction is False
    assert pass_._plugin_config == {'foo': 'bar'}
    assert pass_._fallback_on_default is True
    assert pass_._target is None
    assert pass_._synth_gates == {'unitary'}

def test_unitary_synthesis_init_non_default_method_s5_2(monkeypatch):
    """Cover line 147: non-default method instantiates plugin manager."""
    created = {}

    class FakePluginManager:

        def __init__(self):
            created['called'] = True
            self.ext_plugins = {'some_plugin': object()}
    monkeypatch.setattr(plugin, 'UnitarySynthesisPluginManager', FakePluginManager)
    pass_ = UnitarySynthesis(method='some_plugin')
    assert pass_.method == 'some_plugin'
    assert created.get('called') is True
    assert isinstance(pass_.plugins, FakePluginManager)

def test_unitary_synthesis_init_non_default_method_missing_s5_3(monkeypatch):
    """Cover line 168-169: unknown non-default method raises TranspilerError."""

    class FakePluginManager:

        def __init__(self):
            self.ext_plugins = {}
    monkeypatch.setattr(plugin, 'UnitarySynthesisPluginManager', FakePluginManager)
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='missing_plugin')

def test_unitary_synthesis_init_with_target_s5_4():
    """Cover lines 155-158: target with operation names overrides basis/coupling."""
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): None})
    pass_ = UnitarySynthesis(basis_gates=['ignored'], coupling_map=CouplingMap.from_line(5), target=target)
    assert pass_._target is target
    assert pass_._basis_gates == set(target.operation_names)
    assert pass_._coupling_map is not None

def test_unitary_synthesis_init_with_empty_target_s5_5():
    """Cover line 155 branch where target has no operation names -> _target None."""
    target = Target(num_qubits=2)
    assert len(target.operation_names) == 0
    pass_ = UnitarySynthesis(basis_gates=['u3'], coupling_map=CouplingMap.from_line(2), target=target)
    assert pass_._target is None
    assert pass_._basis_gates == set()
    assert pass_._coupling_map is not None

def test_unitary_synthesis_init_synth_gates_default_s5_6():
    """Cover line 159-160 branch where synth_gates is falsy."""
    pass_ = UnitarySynthesis(basis_gates=['u3'])
    assert pass_._synth_gates == {'unitary'}
