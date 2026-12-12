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

# === Segment 3 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _SimpleBlueprint(BlueprintCircuit):
    """A blueprint that builds an RX(theta) circuit on a single qubit."""

    def __init__(self, theta=0.37, name=None):
        super().__init__(name=name)
        self._theta = theta
        self._qreg = QuantumRegister(1, 'q')
        self.add_register(self._qreg)

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self.rx(self._theta, 0)
        self._is_built = True

class _TwoQubitBlueprint(BlueprintCircuit):
    """A blueprint that builds a non-Clifford 2-qubit circuit."""

    def __init__(self, a=0.37, b=0.73, name=None):
        super().__init__(name=name)
        self._a = a
        self._b = b
        self._qreg = QuantumRegister(2, 'q')
        self.add_register(self._qreg)

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self.rx(self._a, 0)
        self.ry(self._b, 1)
        self.cx(0, 1)
        self.rz(self._a + self._b, 0)
        self._is_built = True

class _ParamBlueprint(BlueprintCircuit):
    """A blueprint with a Parameter."""

    def __init__(self, name=None):
        super().__init__(name=name)
        self._qreg = QuantumRegister(1, 'q')
        self.add_register(self._qreg)
        self._param = Parameter('theta')

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self.rx(self._param, 0)
        self._is_built = True

def test_qsc_r1_check_configuration_returns_bool_s3_1():
    bp = _SimpleBlueprint(theta=0.37)
    assert bp._check_configuration() is True
    assert bp._check_configuration(raise_on_failure=False) is True

def test_qsc_r1_qregs_property_returns_list_s3_2():
    bp = _SimpleBlueprint(theta=0.37)
    regs = bp.qregs
    assert isinstance(regs, list)
    assert len(regs) == 1
    assert regs[0].name == 'q'

def test_qsc_r1_copy_empty_like_unbuilt_s3_3():
    bp = _SimpleBlueprint(theta=0.37)
    assert not bp._is_built
    empty = bp.copy_empty_like()
    assert isinstance(empty, QuantumCircuit)
    assert len(empty.data) == 0

def test_qsc_r1_qregs_unbuilt_s3_4():
    bp = _SimpleBlueprint(theta=0.37)
    regs = bp.qregs
    assert isinstance(regs, list)
    assert len(regs) == 1

def test_qsc_r1_check_configuration_unbuilt_s3_5():
    bp = _SimpleBlueprint(theta=0.37)
    assert bp._check_configuration() is True

def test_qsc_r1_invalidate_unbuilt_s3_6():
    bp = _SimpleBlueprint(theta=0.37)
    assert not bp._is_built
    bp._invalidate()
    assert not bp._is_built

def test_qsc_r1_qregs_setter_unbuilt_s3_7():
    bp = _SimpleBlueprint(theta=0.37)
    new_reg = QuantumRegister(2, 'r')
    bp.qregs = [new_reg]
    assert len(bp.qregs) == 1
    assert bp.qregs[0].name == 'r'
    assert not bp._is_built

def test_qsc_r1_copy_empty_like_unbuilt_check_s3_8():
    bp = _SimpleBlueprint(theta=0.37)
    assert not bp._is_built
    empty = bp.copy_empty_like()
    assert isinstance(empty, QuantumCircuit)
    assert len(empty.data) == 0

def test_qsc_r1_len_getitem_unbuilt_check_s3_9():
    bp = _SimpleBlueprint(theta=0.37)
    assert not bp._is_built

# === Segment 4 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit

class _SimpleBlueprint_s4(BlueprintCircuit):
    """A blueprint that builds an RX(theta) circuit on a single qubit."""

    def __init__(self, theta=0.37, name=None):
        super().__init__(name=name)
        self._theta = theta
        self._qreg = QuantumRegister(1, 'q')
        self.add_register(self._qreg)

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._is_built = True
        self.rx(self._theta, 0)

class _TwoQubitBlueprint_s4(BlueprintCircuit):
    """A blueprint that builds a non-Clifford 2-qubit circuit."""

    def __init__(self, a=0.37, b=0.73, name=None):
        super().__init__(name=name)
        self._a = a
        self._b = b
        self._qreg = QuantumRegister(2, 'q')
        self.add_register(self._qreg)

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._is_built = True
        self.rx(self._a, 0)
        self.ry(self._b, 1)
        self.cx(0, 1)
        self.rz(self._a + self._b, 0)

class _ParamBlueprint_s4(BlueprintCircuit):
    """A blueprint with a Parameter."""

    def __init__(self, name=None):
        super().__init__(name=name)
        self._qreg = QuantumRegister(1, 'q')
        self.add_register(self._qreg)
        self._param = Parameter('theta')

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._is_built = True
        self.rx(self._param, 0)

def test_qsc_r1_parameters_and_num_parameters_build_s4_1():
    """parameters/num_parameters must build and return correct values."""
    bp = _ParamBlueprint_s4()
    assert not bp._is_built
    n = bp.num_parameters
    assert bp._is_built
    assert n == 1
    params = bp.parameters
    assert len(params) == 1
    assert list(params)[0].name == 'theta'

def test_qsc_r1_parameters_phase_rich_circuit_s4_2():
    """A phase-rich circuit with multiple parameters."""
    qc = QuantumCircuit(2)
    p1 = Parameter('a')
    p2 = Parameter('b')
    qc.rx(p1, 0)
    qc.ry(p2, 1)
    qc.cx(0, 1)
    qc.rz(p1 + p2, 0)

    class _BP(BlueprintCircuit):

        def __init__(self):
            super().__init__()
            self.add_register(QuantumRegister(2, 'q'))
            self._p1 = p1
            self._p2 = p2

        def _check_configuration(self, raise_on_failure=True):
            return True

        def _build(self):
            if self._is_built:
                return
            self._check_configuration()
            self._is_built = True
            self.rx(self._p1, 0)
            self.ry(self._p2, 1)
            self.cx(0, 1)
            self.rz(self._p1 + self._p2, 0)
    bp = _BP()
    assert bp.num_parameters == 2
    assert len(bp.parameters) == 2

# === Segment 5 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter
from qiskit.circuit.library.blueprintcircuit import BlueprintCircuit
from qiskit.circuit.exceptions import CircuitError

class _SimpleBlueprint_s5(BlueprintCircuit):
    """A minimal concrete blueprint that builds an RX(theta) circuit."""

    def __init__(self, theta=0.37, name=None):
        super().__init__(name=name)
        self._theta = theta
        self._build_count = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._build_count += 1
        qr = QuantumRegister(1, 'q')
        self.add_register(qr)
        self.rx(self._theta, 0)
        self._is_built = True

class _TwoQubitBlueprint_s5(BlueprintCircuit):
    """A 2-qubit blueprint with a non-Clifford entangling gate."""

    def __init__(self, name=None):
        super().__init__(name=name)
        self._build_count = 0

    def _check_configuration(self, raise_on_failure=True):
        return True

    def _build(self):
        if self._is_built:
            return
        self._check_configuration()
        self._build_count += 1
        qr = QuantumRegister(2, 'q')
        self.add_register(qr)
        self.rx(0.37, 0)
        self.ry(0.73, 1)
        self.cx(0, 1)
        self.rz(0.21, 0)
        self._is_built = True

def _unitary_of(circ):
    return np.asarray(QuantumCircuit.operator(circ).data)

def test_qsc_r2_abstract_methods_raise_not_implemented_s5_1():
    """_check_configuration and _build are abstract; a bare subclass must fail."""

    class _Bare(BlueprintCircuit):
        pass
    with pytest.raises(TypeError):
        _Bare()

def test_qsc_r2_check_configuration_failure_propagates_s5_2():

    class _Failing(BlueprintCircuit):

        def _check_configuration(self, raise_on_failure=True):
            if raise_on_failure:
                raise CircuitError('bad config')
            return False

        def _build(self):
            if self._is_built:
                return
            self._check_configuration()
            self._is_built = True
    bp = _Failing()
    with pytest.raises(CircuitError, match='bad config'):
        _ = bp.data
