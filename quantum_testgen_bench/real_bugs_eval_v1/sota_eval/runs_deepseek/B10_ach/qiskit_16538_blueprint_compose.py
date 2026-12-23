# === Segment 0 ===
import warnings
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint(BlueprintCircuit):
    """Minimal concrete subclass used to exercise BlueprintCircuit."""

    def __init__(self, *regs, name=None, num_qubits=None, build_ops=None):
        self._num_qubits = num_qubits
        self._build_ops = build_ops if build_ops is not None else []
        self._config_ok = True
        self._build_calls = 0
        self._check_calls = 0
        super().__init__(*regs, name=name)

    def _check_configuration(self, raise_on_failure=True):
        self._check_calls += 1
        if not self._config_ok and raise_on_failure:
            raise ValueError('bad configuration')
        return self._config_ok

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._build_calls += 1
        if self._num_qubits is not None and (not self.qregs):
            self.add_register(QuantumRegister(self._num_qubits, 'q'))
        self._is_built = True
        for op in self._build_ops:
            self._append(op)

@pytest.fixture
def bp():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint(num_qubits=2)

def test_blueprint_is_abstract_s0_1():
    with pytest.raises(TypeError):
        BlueprintCircuit()

def test_init_sets_flags_s0_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=2)
    assert circuit._is_initialized is True
    assert circuit._is_built is False
    assert circuit._qregs == []
    assert circuit._cregs == []

def test_init_deprecation_warning_s0_3():
    with pytest.warns(DeprecationWarning):
        _ConcreteBlueprint(num_qubits=1)

def test_qregs_before_initialized_returns_internal_list_s0_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit._is_initialized = False
    circuit._qregs = ['sentinel']
    assert circuit.qregs == ['sentinel']

def test_qregs_after_initialized_uses_super_s0_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=2)
    assert circuit.qregs == []

def test_qregs_setter_before_initialized_is_noop_s0_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit._is_initialized = False
    circuit.qregs = [QuantumRegister(1, 'x')]
    assert circuit._qregs == []

def test_qregs_setter_resets_and_adds_registers_s0_7():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    qr = QuantumRegister(3, 'a')
    circuit.qregs = [qr]
    assert circuit.qregs == [qr]
    assert circuit._is_built is False
    assert circuit.global_phase == 0

def test_data_triggers_build_s0_8(bp):
    assert bp._is_built is False
    _ = bp.data
    assert bp._is_built is True
    assert bp._build_calls == 1

def test_build_only_runs_once_s0_9(bp):
    _ = bp.data
    _ = bp.data
    assert bp._build_calls == 1

def test_check_configuration_failure_raises_s0_10():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit._config_ok = False
    with pytest.raises(ValueError, match='bad configuration'):
        _ = circuit.data

def test_check_configuration_returns_false_when_not_raising_s0_11():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit._config_ok = False
    assert circuit._check_configuration(raise_on_failure=False) is False

def test_invalidate_resets_built_flag_s0_12(bp):
    _ = bp.data
    assert bp._is_built is True
    bp._invalidate()
    assert bp._is_built is False

def test_invalidate_preserves_registers_s0_13(bp):
    _ = bp.data
    qregs_before = list(bp.qregs)
    bp._invalidate()
    assert list(bp.qregs) == qregs_before

def test_invalidate_resets_global_phase_s0_14(bp):
    _ = bp.data
    bp.global_phase = 1.5
    bp._invalidate()
    assert bp.global_phase == 0

def test_invalidate_allows_rebuild_s0_15(bp):
    _ = bp.data
    assert bp._build_calls == 1
    bp._invalidate()
    _ = bp.data
    assert bp._build_calls == 2

def test_num_parameters_triggers_build_s0_16(bp):
    assert bp._is_built is False
    assert bp.num_parameters == 0
    assert bp._is_built is True

def test_parameters_triggers_build_s0_17(bp):
    assert bp._is_built is False
    _ = bp.parameters
    assert bp._is_built is True

def test_parameters_with_parameterized_ops_s0_18():
    from qiskit.circuit.library import RXGate
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit._build_ops = [RXGate(theta)]
    params = circuit.parameters
    assert theta in params
    assert circuit.num_parameters == 1

def test_len_triggers_build_s0_19(bp):
    assert bp._is_built is False
    assert len(bp) == 0
    assert bp._is_built is True

def test_getitem_triggers_build_s0_20(bp):
    assert bp._is_built is False
    with pytest.raises(IndexError):
        _ = bp[0]
    assert bp._is_built is True

def test_size_triggers_build_s0_21(bp):
    assert bp._is_built is False
    assert bp.size() == 0
    assert bp._is_built is True

def test_depth_triggers_build_s0_22(bp):
    assert bp._is_built is False
    assert bp.depth() == 0
    assert bp._is_built is True

def test_count_ops_triggers_build_s0_23(bp):
    assert bp._is_built is False
    result = bp.count_ops()
    assert bp._is_built is True
    assert isinstance(result, dict)

def test_num_nonlocal_gates_triggers_build_s0_24(bp):
    assert bp._is_built is False
    assert bp.num_nonlocal_gates() == 0
    assert bp._is_built is True

def test_num_connected_components_triggers_build_s0_25(bp):
    assert bp._is_built is False
    result = bp.num_connected_components()
    assert bp._is_built is True
    assert result == bp.num_qubits

def test_decompose_triggers_build_s0_26(bp):
    assert bp._is_built is False
    result = bp.decompose()
    assert bp._is_built is True
    assert isinstance(result, QuantumCircuit)

def test_draw_triggers_build_s0_27(bp):
    assert bp._is_built is False
    _ = bp.draw()
    assert bp._is_built is True

def test_inverse_triggers_build_s0_28(bp):
    assert bp._is_built is False
    result = bp.inverse()
    assert bp._is_built is True
    assert isinstance(result, QuantumCircuit)

def test_to_instruction_triggers_build_s0_29(bp):
    assert bp._is_built is False
    result = bp.to_instruction()
    assert bp._is_built is True
    assert result is not None

def test_to_gate_triggers_build_s0_30(bp):
    assert bp._is_built is False
    result = bp.to_gate()
    assert bp._is_built is True
    assert result is not None

def test_compose_triggers_build_s0_31(bp):
    assert bp._is_built is False
    other = QuantumCircuit(2)
    result = bp.compose(other)
    assert bp._is_built is True
    assert isinstance(result, QuantumCircuit)

def test_append_triggers_build_s0_32(bp):
    from qiskit.circuit.library import XGate
    assert bp._is_built is False
    _ = bp.data
    bp._append(XGate(), [bp.qubits[0]])
    assert bp._is_built is True

def test_copy_empty_like_returns_quantum_circuit_s0_33(bp):
    _ = bp.data
    cpy = bp.copy_empty_like()
    assert isinstance(cpy, QuantumCircuit)
    assert not isinstance(cpy, BlueprintCircuit)
    assert len(cpy.data) == 0
    assert cpy.num_qubits == bp.num_qubits

def test_copy_empty_like_with_name_s0_34(bp):
    _ = bp.data
    cpy = bp.copy_empty_like(name='my_copy')
    assert cpy.name == 'my_copy'

def test_copy_returns_blueprint_circuit_s0_35(bp):
    _ = bp.data
    cpy = bp.copy()
    assert isinstance(cpy, BlueprintCircuit)
    assert cpy is not bp

def test_copy_triggers_build_s0_36(bp):
    assert bp._is_built is False
    cpy = bp.copy()
    assert bp._is_built is True
    assert cpy._is_built is True

def test_copy_with_name_s0_37(bp):
    _ = bp.data
    cpy = bp.copy(name='renamed')
    assert cpy.name == 'renamed'

def test_copy_preserves_data_s0_38(bp):
    from qiskit.circuit.library import XGate
    bp._build_ops = [XGate()]
    _ = bp.data
    cpy = bp.copy()
    assert len(cpy.data) == len(bp.data)

def test_copy_is_independent_s0_39(bp):
    _ = bp.data
    cpy = bp.copy()
    cpy._invalidate()
    assert bp._is_built is True
    assert cpy._is_built is False

def test_build_with_ops_populates_data_s0_40():
    from qiskit.circuit.library import XGate, HGate
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=2)
    circuit._build_ops = [XGate(), HGate()]
    _ = circuit.data
    assert len(circuit.data) == 2
    assert circuit.size() == 2

def test_global_phase_preserved_after_build_s0_41():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    circuit.global_phase = 0.5
    _ = circuit.data
    assert circuit.global_phase == 0.5

def test_cregs_preserved_through_invalidate_s0_42():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _ConcreteBlueprint(num_qubits=1)
    cr = ClassicalRegister(2, 'c')
    circuit.add_register(cr)
    _ = circuit.data
    circuit._invalidate()
    assert cr in circuit.cregs

# === Segment 1 ===
import warnings
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint_s1(BlueprintCircuit):
    """Minimal concrete subclass for testing."""

    def __init__(self, *regs, name=None, fail_config=False, build_calls=None):
        self._fail_config = fail_config
        self._build_calls = build_calls if build_calls is not None else []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            super().__init__(*regs, name=name)

    def _check_configuration(self, raise_on_failure=True):
        if self._fail_config:
            if raise_on_failure:
                raise ValueError('bad config')
            return False
        return True

    def _build(self):
        if self._is_built:
            return
        self._build_calls.append(1)
        self._check_configuration()
        if not self._data.qubits:
            self.add_register(QuantumRegister(1, 'q'))
        self.h(0)
        self._is_built = True

def _make(*regs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint_s1(*regs, **kwargs)

def test_init_sets_flags_and_registers_s1_1():
    qc = _make()
    assert qc._is_initialized is True
    assert qc._is_built is False
    assert qc._qregs == []
    assert qc._cregs == []

def test_check_configuration_abstract_not_implemented_s1_2():
    with pytest.raises(NotImplementedError):
        BlueprintCircuit._check_configuration(_make(), raise_on_failure=True)

def test_build_abstract_base_returns_early_when_built_s1_3():
    qc = _make()
    qc._is_built = True
    BlueprintCircuit._build(qc)
    assert qc._is_built is True

def test_build_abstract_base_calls_check_configuration_s1_4():
    qc = _make()
    qc._is_built = False
    BlueprintCircuit._build(qc)
    assert qc._is_built is True

def test_build_raises_on_bad_configuration_s1_5():
    qc = _make(fail_config=True)
    with pytest.raises(ValueError, match='bad config'):
        qc._build()

def test_qregs_property_before_initialized_s1_6():
    qc = _make()
    qc._is_initialized = False
    qc._qregs = [QuantumRegister(1, 'q')]
    assert qc.qregs == qc._qregs

def test_qregs_setter_before_initialized_is_noop_s1_7():
    qc = _make()
    qc._is_initialized = False
    original_data = qc._data
    qc.qregs = [QuantumRegister(1, 'q')]
    assert qc._data is original_data

def test_check_configuration_raise_on_failure_false_s1_8():
    qc = _make(fail_config=True)
    assert qc._check_configuration(raise_on_failure=False) is False

def test_check_configuration_raise_on_failure_true_s1_9():
    qc = _make(fail_config=True)
    with pytest.raises(ValueError):
        qc._check_configuration(raise_on_failure=True)
