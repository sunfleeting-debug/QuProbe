# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint(BlueprintCircuit):
    """Minimal concrete implementation for testing."""

    def __init__(self, num_qubits=2, num_parameters=1, name=None):
        self._num_qubits = num_qubits
        self._num_parameters = num_parameters
        super().__init__(name=name)

    def _check_configuration(self, raise_on_failure=True):
        if self._num_qubits < 1:
            if raise_on_failure:
                raise ValueError('num_qubits must be >= 1')
            return False
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        qr = QuantumRegister(self._num_qubits, 'q')
        self.add_register(qr)
        for i in range(self._num_parameters):
            self.rx(Parameter(f'theta{i}'), i % self._num_qubits)
        for i in range(self._num_qubits - 1):
            self.cx(i, i + 1)
        self._is_built = True

def _make(num_qubits=2, num_parameters=1, name=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint(num_qubits=num_qubits, num_parameters=num_parameters, name=name)

def test_blueprint_is_abstract_s0_1():
    with pytest.raises(TypeError):
        BlueprintCircuit()

def test_init_sets_flags_s0_2():
    bp = _make()
    assert bp._is_initialized is True
    assert bp._is_built is False
    assert bp._qregs == []
    assert bp._cregs == []

def test_check_configuration_failure_s0_3():
    bp = _make(num_qubits=0, num_parameters=1)
    with pytest.raises(ValueError):
        _ = bp.data

def test_check_configuration_no_raise_s0_4():
    bp = _make(num_qubits=0, num_parameters=1)
    assert bp._check_configuration(raise_on_failure=False) is False

# === Segment 1 ===
import warnings
import copy as _copy
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint_s1(BlueprintCircuit):
    """Minimal concrete implementation for testing."""

    def __init__(self, num_qubits=2, num_parameters=1, name=None):
        self._num_qubits = num_qubits
        self._num_parameters = num_parameters
        super().__init__(name=name)

    def _check_configuration(self, raise_on_failure=True):
        if self._num_qubits < 1:
            if raise_on_failure:
                raise ValueError('num_qubits must be >= 1')
            return False
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        qr = QuantumRegister(self._num_qubits, 'q')
        self.add_register(qr)
        for i in range(self._num_parameters):
            self.rx(Parameter(f'theta{i}'), i % self._num_qubits)
        for i in range(self._num_qubits - 1):
            self.cx(i, i + 1)
        self._is_built = True

def _make_s1(num_qubits=2, num_parameters=1, name=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint_s1(num_qubits=num_qubits, num_parameters=num_parameters, name=name)

def test_qregs_setter_ignored_during_init_s1_1():
    circ = _ConcreteBlueprint_s1.__new__(_ConcreteBlueprint_s1)
    circ._is_initialized = False
    circ.qregs = [QuantumRegister(1, 'q')]

# === Segment 2 ===
import warnings
import copy as _copy
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _ConcreteBlueprint_s2(BlueprintCircuit):
    """Minimal concrete implementation for testing."""

    def __init__(self, num_qubits=2, num_parameters=1, name=None):
        self._num_qubits = num_qubits
        self._num_parameters = num_parameters
        super().__init__(name=name)

    def _check_configuration(self, raise_on_failure=True):
        if self._num_qubits < 1:
            if raise_on_failure:
                raise ValueError('num_qubits must be >= 1')
            return False
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        qr = QuantumRegister(self._num_qubits, 'q')
        self.add_register(qr)
        for i in range(self._num_parameters):
            self.rx(Parameter(f'theta{i}'), i % self._num_qubits)
        for i in range(self._num_qubits - 1):
            self.cx(i, i + 1)
        self._is_built = True

def _make_s2(num_qubits=2, num_parameters=1, name=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return _ConcreteBlueprint_s2(num_qubits=num_qubits, num_parameters=num_parameters, name=name)

def test_qregs_getter_empty_before_build_s2_1():
    bp = _make_s2(num_qubits=2, num_parameters=1, name='orig')
    assert bp.qregs == []
    assert bp.num_qubits == 0
