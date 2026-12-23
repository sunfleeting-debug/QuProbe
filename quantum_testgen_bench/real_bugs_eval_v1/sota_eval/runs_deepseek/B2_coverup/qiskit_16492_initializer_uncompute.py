# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize
from qiskit.quantum_info.states.statevector import Statevector

def test_initialize_from_statevector_s0_1():
    sv = Statevector([1, 0])
    init = Initialize(sv)
    assert init.num_qubits == 1
    assert init.num_clbits == 0
    assert init.name == 'initialize'
    assert init._stateprep is not None
    assert np.allclose(init.params, [1, 0])

def test_initialize_from_complex_list_s0_2():
    params = [1 / np.sqrt(2), 1j / np.sqrt(2)]
    init = Initialize(params)
    assert init.num_qubits == 1
    assert init.num_clbits == 0
    assert init.name == 'initialize'
    assert np.allclose(init.params, params)

def test_initialize_from_label_s0_3():
    init = Initialize('01')
    assert init.num_qubits == 2
    assert init.num_clbits == 0
    assert init.name == 'initialize'

def test_initialize_from_int_with_num_qubits_s0_4():
    init = Initialize(5, num_qubits=3)
    assert init.num_qubits == 3
    assert init.num_clbits == 0
    assert init.name == 'initialize'

def test_initialize_normalize_s0_5():
    params = [1, 1]
    init = Initialize(params, normalize=True)
    assert init.num_qubits == 1
    assert np.allclose(init.params, [1 / np.sqrt(2), 1 / np.sqrt(2)])

def test_initialize_unnormalized_raises_s0_6():
    with pytest.raises(Exception):
        Initialize([1, 1], normalize=False)

def test_initialize_define_s0_7():
    init = Initialize('01')
    definition = init.definition
    assert definition is not None
    assert definition.num_qubits == 2
    assert definition.name == 'init_def'

def test_initialize_gates_to_uncompute_s0_8():
    init = Initialize('01')
    uncompute = init.gates_to_uncompute()
    assert uncompute is not None
    assert uncompute.num_qubits == 2

def test_initialize_broadcast_arguments_s0_9():
    init = Initialize('01')
    q = QuantumRegister(2, 'q')
    qc = QuantumCircuit(q)
    qargs = [[q[0], q[1]]]
    cargs = [[]]
    result = init.broadcast_arguments(qargs, cargs)
    assert result is not None

def test_initialize_inverse_raises_s0_10():
    init = Initialize('01')
    with pytest.raises(CircuitError):
        init.inverse()

def test_initialize_params_property_s0_11():
    init = Initialize('01')
    assert init.params is not None
    assert init.params == init._stateprep.params

# === Segment 1 ===
import typing
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.initializer import Initialize

def test_initializer_type_checking_branch_executes_s1_1():
    """Execute the `if typing.TYPE_CHECKING:` branch (line 28) by forcing TYPE_CHECKING True."""
    import qiskit.circuit.library.data_preparation.initializer as initializer_module
    original = typing.TYPE_CHECKING
    try:
        typing.TYPE_CHECKING = True
        source = open(initializer_module.__file__, 'r').read()
        namespace = {'__name__': initializer_module.__name__, '__file__': initializer_module.__file__}
        exec(compile(source, initializer_module.__file__, 'exec'), namespace)
        assert 'Statevector' in namespace
    finally:
        typing.TYPE_CHECKING = original

def test_initialize_basic_construction_and_params_s1_2():
    init = Initialize([1, 0])
    assert init.num_qubits == 1
    assert init.params is not None
    assert init.name == 'initialize'

def test_initialize_definition_and_gates_to_uncompute_s1_3():
    init = Initialize([1, 0])
    definition = init.definition
    assert definition is not None
    assert definition.num_qubits == 1
    uncompute = init.gates_to_uncompute()
    assert uncompute is not None
    assert uncompute.num_qubits == 1

def test_initialize_params_setter_s1_4():
    init = Initialize([1, 0])
    init.params = [0, 1]
    assert init.params is not None

def test_initialize_inverse_raises_s1_5():
    init = Initialize([1, 0])
    with pytest.raises(CircuitError):
        init.inverse()

def test_initialize_broadcast_arguments_s1_6():
    init = Initialize([1, 0])
    qargs = [[init.definition.qubits[0]]]
    cargs = [[]]
    result = init.broadcast_arguments(qargs, cargs)
    assert result is not None
