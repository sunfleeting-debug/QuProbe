# === Segment 0 ===
import warnings
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _DummyBlueprint(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit for testing."""

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._is_built = True

def _make_dummy(*regs, name=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _DummyBlueprint(*regs, name=name)

def test_qregs_setter_early_return_when_not_initialized_s0_1():
    """Lines 99-102: setter returns early when _is_initialized is False."""
    circuit = _make_dummy()
    circuit._is_initialized = False
    sentinel = [QuantumRegister(2, 'sentinel')]
    circuit._qregs = sentinel
    circuit.qregs = [QuantumRegister(3, 'ignored')]
    assert circuit._qregs is sentinel
    assert circuit._is_initialized is False

def test_qregs_setter_full_path_s0_2():
    """Lines 103-109: setter resets state and adds the new registers."""
    circuit = _make_dummy()
    circuit._is_built = True
    circuit.global_phase = 0.5
    circuit._ancillas = ['dummy_ancilla']
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    circuit.qregs = [qr, cr]
    assert circuit._qregs == []
    assert circuit._ancillas == []
    assert circuit._is_built is False
    assert circuit.global_phase == 0
    assert list(circuit.qregs) == [qr]
    assert list(circuit.cregs) == [cr]
    assert circuit.num_qubits == 2
    assert circuit.num_clbits == 1

def test_qregs_setter_clears_existing_data_s0_3():
    """Lines 105-106: _data is replaced and global_phase reset."""
    circuit = _make_dummy()
    circuit._is_built = True
    circuit.global_phase = 1.25
    qr = QuantumRegister(1, 'q')
    circuit.qregs = [qr]
    assert circuit.global_phase == 0
    assert circuit.num_qubits == 1
    assert circuit.num_clbits == 0
    assert list(circuit.qregs) == [qr]

# === Segment 1 ===
import pytest
from qiskit.circuit import QuantumRegister, ClassicalRegister
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _DummyBlueprint_s1(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit for testing."""

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._is_built = True

def test_qregs_returns_internal_qregs_when_not_initialized_s1_1():
    """Line 93: qregs returns self._qregs when _is_initialized is False."""
    circuit = _DummyBlueprint_s1()
    circuit._is_initialized = False
    circuit._qregs = [QuantumRegister(2, 'q')]
    result = circuit.qregs
    assert result is circuit._qregs
    assert len(result) == 1
    assert result[0].name == 'q'
    assert result[0].size == 2

def test_qregs_returns_super_qregs_when_initialized_s1_2():
    """Complementary branch: qregs delegates to super() when initialized."""
    circuit = _DummyBlueprint_s1()
    assert circuit._is_initialized is True
    result = circuit.qregs
    assert list(result) == []

def test_qregs_after_adding_register_when_initialized_s1_3():
    """Verify super().qregs path returns actual registers."""
    circuit = _DummyBlueprint_s1()
    qreg = QuantumRegister(3, 'qr')
    circuit.add_register(qreg)
    assert circuit._is_initialized is True
    result = circuit.qregs
    assert len(result) == 1
    assert result[0].name == 'qr'
    assert result[0].size == 3

def test_qregs_not_initialized_with_empty_internal_list_s1_4():
    """Line 93 with empty _qregs list."""
    circuit = _DummyBlueprint_s1()
    circuit._is_initialized = False
    circuit._qregs = []
    result = circuit.qregs
    assert result == []
    assert result is circuit._qregs

def test_qregs_not_initialized_with_multiple_registers_s1_5():
    """Line 93 with multiple registers in _qregs."""
    circuit = _DummyBlueprint_s1()
    circuit._is_initialized = False
    q1 = QuantumRegister(1, 'a')
    q2 = QuantumRegister(2, 'b')
    circuit._qregs = [q1, q2]
    result = circuit.qregs
    assert result is circuit._qregs
    assert result == [q1, q2]

# === Segment 2 ===
import warnings
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit used to exercise the data property."""

    def __init__(self, *regs, name=None):
        super().__init__(*regs, name=name)
        self.build_calls = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self.build_calls += 1
        self._check_configuration()
        self._is_built = True

def _make_circuit():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint()

def test_data_builds_when_not_built_s2_1():
    """Accessing .data on an unbuilt blueprint triggers _build and returns data."""
    circuit = _make_circuit()
    assert circuit._is_built is False
    assert circuit.build_calls == 0
    data = circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    assert data is not None
    assert len(data) == 0

def test_data_does_not_rebuild_when_already_built_s2_2():
    """Accessing .data on an already-built blueprint does not call _build again."""
    circuit = _make_circuit()
    first_data = circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    second_data = circuit.data
    assert circuit.build_calls == 1
    assert second_data is not None
    assert len(second_data) == len(first_data) == 0

def test_data_after_invalidate_rebuilds_s2_3():
    """After _invalidate, accessing .data rebuilds the circuit."""
    circuit = _make_circuit()
    circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    circuit._invalidate()
    assert circuit._is_built is False
    data = circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 2
    assert data is not None
    assert len(data) == 0

def test_data_returns_super_data_s2_4():
    """The data property returns the same data as QuantumCircuit.data."""
    circuit = _make_circuit()
    data = circuit.data
    super_data = QuantumCircuit.data.fget(circuit)
    assert len(data) == len(super_data) == 0
    assert list(data) == list(super_data)

# === Segment 3 ===
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _DummyBlueprint_s3(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit for testing."""

    def __init__(self, num_qubits=2, name=None):
        super().__init__(name=name)
        self._num_qubits = num_qubits
        self.build_count = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self.build_count += 1
        if not self.qregs:
            qreg = QuantumRegister(self._num_qubits, 'q')
            self.add_register(qreg)
        self._is_built = True
        self.h(0)
        self.cx(0, 1)

def test_decompose_builds_when_not_built_s3_1():
    """Lines 124-126: decompose() must call _build() when circuit is not built."""
    circuit = _DummyBlueprint_s3(num_qubits=2)
    assert circuit._is_built is False
    assert circuit.build_count == 0
    decomposed = circuit.decompose()
    assert circuit._is_built is True
    assert circuit.build_count == 1
    assert isinstance(decomposed, QuantumCircuit)
    assert decomposed.num_qubits == 2
    assert decomposed.size() == 2

def test_decompose_does_not_rebuild_when_already_built_s3_2():
    """Branch where _is_built is True: _build() must not be called again."""
    circuit = _DummyBlueprint_s3(num_qubits=2)
    circuit._build()
    assert circuit._is_built is True
    assert circuit.build_count == 1
    decomposed = circuit.decompose()
    assert circuit.build_count == 1
    assert isinstance(decomposed, QuantumCircuit)
    assert decomposed.num_qubits == 2

def test_decompose_with_gates_to_decompose_and_reps_s3_3():
    """decompose() forwards gates_to_decompose and reps to super().decompose."""
    circuit = _DummyBlueprint_s3(num_qubits=2)
    assert circuit._is_built is False
    decomposed = circuit.decompose(gates_to_decompose=['cx'], reps=2)
    assert circuit._is_built is True
    assert circuit.build_count == 1
    assert isinstance(decomposed, QuantumCircuit)
    assert decomposed.num_qubits == 2

def test_decompose_after_invalidate_rebuilds_s3_4():
    """After _invalidate(), decompose() must rebuild the circuit."""
    circuit = _DummyBlueprint_s3(num_qubits=2)
    circuit._build()
    assert circuit._is_built is True
    assert circuit.build_count == 1
    circuit._invalidate()
    assert circuit._is_built is False
    decomposed = circuit.decompose()
    assert circuit._is_built is True
    assert circuit.build_count == 2
    assert isinstance(decomposed, QuantumCircuit)
    assert decomposed.num_qubits == 2

# === Segment 4 ===
import warnings
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _DummyBlueprint_s4(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit used to exercise draw()."""

    def __init__(self, num_qubits=2, name=None):
        super().__init__(name=name)
        self._num_qubits = num_qubits
        self.build_calls = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self.build_calls += 1
        self._check_configuration()
        qreg = QuantumRegister(self._num_qubits, 'q')
        self.qregs = [qreg]
        self._is_built = True

def test_draw_builds_when_not_built_s4_1(monkeypatch):
    """Lines 129-131: draw() must call _build() when circuit is not yet built."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _DummyBlueprint_s4(num_qubits=2)
    assert circuit._is_built is False
    assert circuit.build_calls == 0
    draw_called = {'count': 0}
    original_draw = QuantumCircuit.draw

    def spy_draw(self, *args, **kwargs):
        draw_called['count'] += 1
        return original_draw(self, *args, **kwargs)
    monkeypatch.setattr(QuantumCircuit, 'draw', spy_draw)
    output = circuit.draw()
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    assert draw_called['count'] == 1
    assert output is not None

def test_draw_does_not_rebuild_when_already_built_s4_2(monkeypatch):
    """Branch: draw() must NOT call _build() when circuit is already built."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _DummyBlueprint_s4(num_qubits=3)
    _ = circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    draw_called = {'count': 0}
    original_draw = QuantumCircuit.draw

    def spy_draw(self, *args, **kwargs):
        draw_called['count'] += 1
        return original_draw(self, *args, **kwargs)
    monkeypatch.setattr(QuantumCircuit, 'draw', spy_draw)
    output = circuit.draw()
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    assert draw_called['count'] == 1
    assert output is not None

def test_draw_after_invalidate_rebuilds_s4_3(monkeypatch):
    """After _invalidate(), draw() should rebuild the circuit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circuit = _DummyBlueprint_s4(num_qubits=2)
    _ = circuit.data
    assert circuit._is_built is True
    assert circuit.build_calls == 1
    circuit._invalidate()
    assert circuit._is_built is False
    draw_called = {'count': 0}
    original_draw = QuantumCircuit.draw

    def spy_draw(self, *args, **kwargs):
        draw_called['count'] += 1
        return original_draw(self, *args, **kwargs)
    monkeypatch.setattr(QuantumCircuit, 'draw', spy_draw)
    output = circuit.draw()
    assert circuit._is_built is True
    assert circuit.build_calls == 2
    assert draw_called['count'] == 1
    assert output is not None

# === Segment 5 ===
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _DummyBlueprint_s5(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit for testing."""

    def __init__(self, *regs, name=None):
        super().__init__(*regs, name=name)
        self.build_count = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self.build_count += 1
        self._is_built = True
        self.rx(Parameter('theta'), 0)

def test_num_parameters_triggers_build_when_not_built_s5_1():
    """Lines 136-138: num_parameters builds the circuit if not yet built."""
    qc = _DummyBlueprint_s5()
    qc.add_register(QuantumRegister(1, 'q'))
    assert qc._is_built is False
    assert qc.build_count == 0
    n = qc.num_parameters
    assert qc._is_built is True
    assert qc.build_count == 1
    assert n == 1
    assert len(qc.parameters) == 1

def test_num_parameters_does_not_rebuild_when_already_built_s5_2():
    """Branch where _is_built is True: _build must not be called again."""
    qc = _DummyBlueprint_s5()
    qc.add_register(QuantumRegister(1, 'q'))
    qc._build()
    assert qc._is_built is True
    assert qc.build_count == 1
    n = qc.num_parameters
    assert qc.build_count == 1
    assert n == 1

def test_num_parameters_after_invalidate_rebuilds_s5_3():
    """After _invalidate, num_parameters should rebuild the circuit."""
    qc = _DummyBlueprint_s5()
    qc.add_register(QuantumRegister(1, 'q'))
    assert qc.num_parameters == 1
    assert qc.build_count == 1
    qc._invalidate()
    assert qc._is_built is False
    n = qc.num_parameters
    assert qc._is_built is True
    assert qc.build_count == 2
    assert n == 1

def test_num_parameters_zero_for_empty_circuit_s5_4():
    """A blueprint that builds an empty circuit reports zero parameters."""

    class _EmptyBlueprint(BlueprintCircuit):

        def _check_configuration(self, raise_on_failure=True):
            return True

        def _build(self):
            if self._is_built:
                return
            self._check_configuration()
            self._is_built = True
    qc = _EmptyBlueprint()
    qc.add_register(QuantumRegister(1, 'q'))
    assert qc._is_built is False
    assert qc.num_parameters == 0
    assert qc._is_built is True

# === Segment 6 ===
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _SimpleBlueprint(BlueprintCircuit):
    """Minimal concrete BlueprintCircuit for testing."""

    def __init__(self, num_qubits=2, name=None):
        super().__init__(name=name)
        self._num_qubits = num_qubits
        self.build_count = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self.build_count += 1
        self._check_configuration()
        if not self.qregs:
            qreg = QuantumRegister(self._num_qubits, 'q')
            self.add_register(qreg)
        self._is_built = True

def test_compose_builds_when_not_built_s6_1():
    """Lines 221-223: compose() must call _build() when circuit is not yet built."""
    bp = _SimpleBlueprint(num_qubits=2)
    assert bp._is_built is False
    assert bp.build_count == 0
    other = QuantumCircuit(1)
    other.x(0)
    result = bp.compose(other, inplace=False)
    assert bp._is_built is True
    assert bp.build_count == 1
    assert result.num_qubits == 2
    assert result.size() == 1

def test_compose_inplace_builds_when_not_built_s6_2():
    """Lines 221-223 with inplace=True."""
    bp = _SimpleBlueprint(num_qubits=2)
    assert bp._is_built is False
    other = QuantumCircuit(1)
    other.x(0)
    ret = bp.compose(other, inplace=True)
    assert ret is None
    assert bp._is_built is True
    assert bp.build_count == 1
    assert bp.size() == 1

def test_compose_does_not_rebuild_when_already_built_s6_3():
    """Branch: when _is_built is True, _build() must not be called again."""
    bp = _SimpleBlueprint(num_qubits=2)
    bp._build()
    assert bp._is_built is True
    assert bp.build_count == 1
    other = QuantumCircuit(1)
    other.x(0)
    result = bp.compose(other, inplace=False)
    assert bp.build_count == 1
    assert result.num_qubits == 2
    assert result.size() == 1

def test_compose_after_invalidate_rebuilds_s6_4():
    """After _invalidate(), compose() should rebuild the circuit."""
    bp = _SimpleBlueprint(num_qubits=2)
    bp._build()
    assert bp.build_count == 1
    bp._invalidate()
    assert bp._is_built is False
    other = QuantumCircuit(1)
    other.x(0)
    result = bp.compose(other, inplace=False)
    assert bp._is_built is True
    assert bp.build_count == 2
    assert result.num_qubits == 2
    assert result.size() == 1
