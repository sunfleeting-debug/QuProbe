# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import _parse_output_name
from qiskit.transpiler.exceptions import TranspilerError

def test_parse_output_name_none_returns_circuit_names_s0_1():
    qc1 = QuantumCircuit(1, name='circuit_one')
    qc2 = QuantumCircuit(1, name='circuit_two')
    result = _parse_output_name(None, [qc1, qc2])
    assert result == ['circuit_one', 'circuit_two']

def test_parse_output_name_none_single_circuit_s0_2():
    qc = QuantumCircuit(1, name='only_circuit')
    result = _parse_output_name(None, [qc])
    assert result == ['only_circuit']

def test_parse_output_name_string_single_circuit_s0_3():
    qc = QuantumCircuit(1, name='orig')
    result = _parse_output_name('renamed', [qc])
    assert result == ['renamed']

def test_parse_output_name_string_multiple_circuits_raises_s0_4():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', [qc1, qc2])

def test_parse_output_name_list_matching_length_and_strings_s0_5():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    names = ['x', 'y']
    result = _parse_output_name(names, [qc1, qc2])
    assert result == ['x', 'y']

def test_parse_output_name_list_wrong_length_raises_s0_6():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], [qc1, qc2])

def test_parse_output_name_list_non_string_elements_raises_s0_7():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name(['x', 123], [qc1, qc2])

def test_parse_output_name_invalid_type_raises_s0_8():
    qc = QuantumCircuit(1, name='a')
    with pytest.raises(TranspilerError):
        _parse_output_name(123, [qc])

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import _check_circuits_coupling_map
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import CircuitTooWideForTarget

def test_check_circuits_coupling_map_with_cmap_too_wide_s1_1():
    """Lines 324-334: cmap is not None, circuit wider than cmap -> raise."""
    cmap = CouplingMap.from_line(2)
    circuit = QuantumCircuit(3, name='wide_circuit')
    with pytest.raises(CircuitTooWideForTarget) as exc_info:
        _check_circuits_coupling_map([circuit], cmap, None)
    msg = str(exc_info.value)
    assert '3' in msg
    assert '2' in msg
    assert 'wide_circuit' in msg

def test_check_circuits_coupling_map_with_cmap_fits_s1_2():
    """Lines 324-334: cmap is not None, circuit fits -> no raise."""
    cmap = CouplingMap.from_line(3)
    circuit = QuantumCircuit(2, name='small_circuit')
    _check_circuits_coupling_map([circuit], cmap, None)

def test_check_circuits_coupling_map_with_backend_too_wide_s1_3():
    """Lines 324-334: cmap is None, backend is not None, circuit too wide -> raise."""

    class _FakeBackend:
        num_qubits = 2
    circuit = QuantumCircuit(4, name='too_wide_for_backend')
    with pytest.raises(CircuitTooWideForTarget) as exc_info:
        _check_circuits_coupling_map([circuit], None, _FakeBackend())
    msg = str(exc_info.value)
    assert '4' in msg
    assert '2' in msg
    assert 'too_wide_for_backend' in msg

def test_check_circuits_coupling_map_with_backend_fits_s1_4():
    """Lines 324-334: cmap is None, backend is not None, circuit fits -> no raise."""

    class _FakeBackend:
        num_qubits = 5
    circuit = QuantumCircuit(3, name='fits_backend')
    _check_circuits_coupling_map([circuit], None, _FakeBackend())

def test_check_circuits_coupling_map_no_constraints_s1_5():
    """Lines 324-334: both cmap and backend are None -> max_qubits is None, no raise."""
    circuit = QuantumCircuit(10, name='unconstrained')
    _check_circuits_coupling_map([circuit], None, None)

def test_check_circuits_coupling_map_multiple_circuits_second_too_wide_s1_6():
    """Lines 324-334: iterate over multiple circuits; second one too wide -> raise."""
    cmap = CouplingMap.from_line(2)
    c1 = QuantumCircuit(2, name='ok_circuit')
    c2 = QuantumCircuit(3, name='bad_circuit')
    with pytest.raises(CircuitTooWideForTarget) as exc_info:
        _check_circuits_coupling_map([c1, c2], cmap, None)
    msg = str(exc_info.value)
    assert 'bad_circuit' in msg
    assert '3' in msg
    assert '2' in msg

# === Segment 2 ===
import logging
import pytest
from qiskit.compiler import transpiler as transpiler_module
from qiskit.compiler.transpiler import _log_transpile_time

def test_log_transpile_time_logs_message_s2_1(monkeypatch):
    """Directly exercise _log_transpile_time so lines 341-342 execute."""
    captured = []

    def fake_info(msg, *args, **kwargs):
        captured.append(msg)
    monkeypatch.setattr(transpiler_module.logger, 'info', fake_info)
    _log_transpile_time(1.0, 1.5)
    assert len(captured) == 1
    assert captured[0] == 'Total Transpile Time - 500.00000 (ms)'

def test_log_transpile_time_zero_duration_s2_2(monkeypatch):
    """Verify formatting for zero duration and that logger.info is called once."""
    captured = []

    def fake_info(msg, *args, **kwargs):
        captured.append(msg)
    monkeypatch.setattr(transpiler_module.logger, 'info', fake_info)
    _log_transpile_time(2.0, 2.0)
    assert captured == ['Total Transpile Time - 0.00000 (ms)']

def test_log_transpile_time_uses_module_logger_s2_3(monkeypatch):
    """Ensure the module-level logger is the one used (not a different logger)."""
    captured = []

    def fake_info(msg, *args, **kwargs):
        captured.append(msg)
    monkeypatch.setattr(transpiler_module.logger, 'info', fake_info)
    _log_transpile_time(0.0, 0.001)
    assert len(captured) == 1
    assert captured[0].startswith('Total Transpile Time - ')
    assert captured[0].endswith(' (ms)')
    assert '1.00000' in captured[0]

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError

def test_transpile_with_list_coupling_map_s3_1():
    """Lines 347-350: a list of 2-element lists is converted to a CouplingMap."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    coupling_map = [[0, 1], [1, 0]]
    transpiled = transpile(qc, coupling_map=coupling_map, basis_gates=['cx', 'u3'])
    assert transpiled is not None
    assert transpiled.num_qubits == 2
    assert set(transpiled.count_ops()).issubset({'cx', 'u3'})

def test_transpile_with_invalid_list_coupling_map_raises_s3_2():
    """Lines 351-357: a list that is not a list of 2-element lists raises TranspilerError."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    invalid_coupling_map = [[[0, 1]], [[1, 0]]]
    with pytest.raises(TranspilerError) as exc_info:
        transpile(qc, coupling_map=invalid_coupling_map, basis_gates=['cx', 'u3'])
    assert 'Only a single input coupling map can be used' in str(exc_info.value)

def test_transpile_with_coupling_map_object_s3_3():
    """Line 358: a CouplingMap instance is passed through unchanged."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    coupling_map = CouplingMap([[0, 1], [1, 0]])
    transpiled = transpile(qc, coupling_map=coupling_map, basis_gates=['cx', 'u3'])
    assert transpiled is not None
    assert transpiled.num_qubits == 2
    assert set(transpiled.count_ops()).issubset({'cx', 'u3'})

def test_transpile_with_none_coupling_map_s3_4():
    """Line 358: None coupling_map is passed through unchanged."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    transpiled = transpile(qc, coupling_map=None, basis_gates=['cx', 'u3'])
    assert transpiled is not None
    assert transpiled.num_qubits == 2
    assert set(transpiled.count_ops()).issubset({'cx', 'u3'})
