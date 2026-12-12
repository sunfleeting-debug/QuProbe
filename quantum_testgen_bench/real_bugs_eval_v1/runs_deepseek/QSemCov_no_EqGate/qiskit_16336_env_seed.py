# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def _bell():
    qc = QuantumCircuit(2, name='bell')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc

def _ghz3():
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return qc

def test_parse_coupling_map_from_list_of_pairs_s0_1():
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    assert sorted(cm.get_edges()) == [(0, 1), (1, 2), (2, 3)]

def test_parse_coupling_map_passthrough_object_s0_2():
    original = CouplingMap([[0, 1]])
    assert _parse_coupling_map(original) is original

def test_parse_coupling_map_none_passthrough_s0_3():
    assert _parse_coupling_map(None) is None

def test_parse_coupling_map_invalid_list_raises_s0_4():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_parse_coupling_map_invalid_nested_type_raises_s0_5():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([0, 1, 2])

def test_parse_output_name_none_uses_circuit_names_s0_6():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    assert _parse_output_name(None, [c1, c2]) == ['a', 'b']

def test_parse_output_name_single_string_single_circuit_s0_7():
    c1 = QuantumCircuit(1, name='a')
    assert _parse_output_name('renamed', [c1]) == ['renamed']

def test_parse_output_name_single_string_multiple_circuits_raises_s0_8():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', [c1, c2])

def test_parse_output_name_list_matching_length_s0_9():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    assert _parse_output_name(['x', 'y'], [c1, c2]) == ['x', 'y']

def test_parse_output_name_list_wrong_length_raises_s0_10():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], [c1, c2])

def test_parse_output_name_list_non_string_raises_s0_11():
    c1 = QuantumCircuit(1, name='a')
    with pytest.raises(TranspilerError):
        _parse_output_name([123], [c1])

def test_parse_output_name_invalid_type_raises_s0_12():
    c1 = QuantumCircuit(1, name='a')
    with pytest.raises(TranspilerError):
        _parse_output_name(42, [c1])

def test_check_circuits_coupling_map_ok_s0_13():
    cm = CouplingMap([[0, 1], [1, 2]])
    _check_circuits_coupling_map([_bell()], cm, None)

def test_check_circuits_coupling_map_too_wide_raises_s0_14():
    cm = CouplingMap([[0, 1]])
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([_ghz3()], cm, None)

def test_check_circuits_coupling_map_backend_num_qubits_s0_15():

    class _FakeBackend:
        num_qubits = 2
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([_ghz3()], None, _FakeBackend())

def test_check_circuits_coupling_map_no_constraint_s0_16():
    _check_circuits_coupling_map([_ghz3()], None, None)

def test_log_transpile_time_runs_s0_17(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger='qiskit.compiler.transpiler'):
        _log_transpile_time(0.0, 0.001)
    assert any(('Total Transpile Time' in rec.message for rec in caplog.records))

def test_transpile_single_circuit_returns_circuit_s0_18():
    out = transpile(_bell(), basis_gates=['u', 'cx'], seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2
    assert out.name == 'bell'

def test_transpile_list_returns_list_same_length_s0_19():
    circuits = [_bell(), _ghz3()]
    out = transpile(circuits, basis_gates=['u', 'cx'], seed_transpiler=42)
    assert isinstance(out, list)
    assert len(out) == 2
    assert [c.name for c in out] == ['bell', 'ghz3']

def test_transpile_empty_list_returns_empty_list_s0_20():
    assert transpile([], basis_gates=['u', 'cx']) == []

def test_transpile_basis_gates_respected_s0_21():
    out = transpile(_bell(), basis_gates=['u', 'cx'], seed_transpiler=42)
    names = {inst.operation.name for inst in out.data}
    assert names.issubset({'u', 'cx', 'measure', 'barrier'})

def test_transpile_optimization_level_zero_preserves_gate_count_s0_22():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=0, seed_transpiler=42)
    h_count = sum((1 for inst in out.data if inst.operation.name == 'u'))
    assert h_count >= 2

def test_transpile_optimization_level_three_reduces_or_equal_s0_23():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(0)
    qc.cx(0, 1)
    out0 = transpile(qc, basis_gates=['u', 'cx'], optimization_level=0, seed_transpiler=42)
    out3 = transpile(qc, basis_gates=['u', 'cx'], optimization_level=3, seed_transpiler=42)
    assert out3.size() <= out0.size()

def test_transpile_output_name_single_s0_24():
    out = transpile(_bell(), basis_gates=['u', 'cx'], output_name='renamed', seed_transpiler=42)
    assert out.name == 'renamed'

def test_transpile_output_name_list_s0_25():
    out = transpile([_bell(), _ghz3()], basis_gates=['u', 'cx'], output_name=['x', 'y'], seed_transpiler=42)
    assert [c.name for c in out] == ['x', 'y']

def test_transpile_output_name_mismatch_raises_s0_26():
    with pytest.raises(TranspilerError):
        transpile([_bell(), _ghz3()], basis_gates=['u', 'cx'], output_name='only_one', seed_transpiler=42)

def test_transpile_coupling_map_list_form_s0_27():
    out = transpile(_bell(), basis_gates=['u', 'cx'], coupling_map=[[0, 1]], seed_transpiler=42)
    assert out.num_qubits == 2

def test_transpile_coupling_map_too_small_raises_s0_28():
    with pytest.raises(CircuitTooWideForTarget):
        transpile(_ghz3(), basis_gates=['u', 'cx'], coupling_map=[[0, 1]], seed_transpiler=42)

def test_transpile_coupling_map_invalid_list_raises_s0_29():
    with pytest.raises(TranspilerError):
        transpile(_bell(), basis_gates=['u', 'cx'], coupling_map=[[0, 1], [1, 2, 3]], seed_transpiler=42)

def test_transpile_deterministic_with_seed_s0_30():
    qc = _ghz3()
    out1 = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=123, optimization_level=1)
    out2 = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=123, optimization_level=1)
    assert out1.size() == out2.size()
    assert [inst.operation.name for inst in out1.data] == [inst.operation.name for inst in out2.data]

def test_transpile_initial_layout_list_s0_31():
    out = transpile(_bell(), basis_gates=['u', 'cx'], coupling_map=[[0, 1], [1, 2]], initial_layout=[1, 2], seed_transpiler=42)
    assert out.num_qubits == 3

def test_transpile_qubits_initially_zero_flag_s0_32():
    out = transpile(_bell(), basis_gates=['u', 'cx'], qubits_initially_zero=False, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_approximation_degree_s0_33():
    out = transpile(_bell(), basis_gates=['u', 'cx'], approximation_degree=0.5, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_transpile_preserves_measurements_s0_34():
    out = transpile(_bell(), basis_gates=['u', 'cx'], seed_transpiler=42)
    assert out.num_clbits == 2
    assert any((inst.operation.name == 'measure' for inst in out.data))

def test_transpile_does_not_mutate_input_s0_35():
    qc = _bell()
    original_size = qc.size()
    original_name = qc.name
    _ = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42)
    assert qc.size() == original_size
    assert qc.name == original_name

def test_transpile_optimization_level_none_defaults_s0_36():
    out = transpile(_bell(), basis_gates=['u', 'cx'], seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def _bell_s1():
    qc = QuantumCircuit(2, name='bell')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc

def _ghz3_s1():
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return qc

def test_parse_coupling_map_list_of_pairs_s1_1():
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    assert sorted(cm.get_edges()) == [(0, 1), (1, 2), (2, 3)]

def test_parse_coupling_map_none_returns_none_s1_2():
    assert _parse_coupling_map(None) is None

def test_parse_coupling_map_single_coupling_map_passthrough_s1_3():
    cm = CouplingMap([[0, 1], [1, 2]])
    out = _parse_coupling_map(cm)
    assert out is cm

def test_parse_coupling_map_list_of_coupling_maps_multiple_raises_s1_4():
    cm1 = CouplingMap([[0, 1]])
    cm2 = CouplingMap([[0, 1], [1, 2]])
    with pytest.raises(TranspilerError):
        _parse_coupling_map([cm1, cm2])

def test_parse_coupling_map_ragged_list_raises_s1_5():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_parse_output_name_none_uses_circuit_names_s1_6():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    out = _parse_output_name(None, [qc1, qc2])
    assert out == ['a', 'b']

def test_parse_output_name_list_matching_length_s1_7():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    out = _parse_output_name(['x', 'y'], [qc1, qc2])
    assert out == ['x', 'y']

def test_parse_output_name_list_wrong_length_raises_s1_8():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    with pytest.raises(TranspilerError):
        _parse_output_name(['only_one'], [qc1, qc2])

def test_log_transpile_time_runs_s1_9():
    assert _log_transpile_time(0, 0.001) is None

def test_transpile_single_circuit_default_s1_10():
    out = transpile(_bell_s1())
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2
    assert out.num_clbits == 2
    assert out.count_ops().get('measure', 0) == 2

def test_transpile_list_of_circuits_returns_list_s1_11():
    qc1 = _bell_s1()
    qc2 = _bell_s1()
    out = transpile([qc1, qc2])
    assert isinstance(out, list)
    assert len(out) == 2
    for c in out:
        assert isinstance(c, QuantumCircuit)
        assert c.num_qubits == 2

def test_transpile_output_name_list_s1_12():
    qc1 = _bell_s1()
    qc2 = _bell_s1()
    out = transpile([qc1, qc2], output_name=['one', 'two'])
    assert [c.name for c in out] == ['one', 'two']

def test_transpile_output_name_list_wrong_length_raises_s1_13():
    qc1 = _bell_s1()
    qc2 = _bell_s1()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name=['only_one'])

def test_transpile_with_coupling_map_list_s1_14():
    out = transpile(_bell_s1(), coupling_map=[[0, 1]])
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_with_coupling_map_object_s1_15():
    cm = CouplingMap([[0, 1]])
    out = transpile(_bell_s1(), coupling_map=cm)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_optimization_level_0_s1_16():
    out = transpile(_bell_s1(), optimization_level=0)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_optimization_level_3_s1_17():
    out = transpile(_bell_s1(), optimization_level=3)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_seed_deterministic_s1_18():
    qc = _ghz3_s1()
    out1 = transpile(qc, seed_transpiler=42, optimization_level=1)
    out2 = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert out1.count_ops() == out2.count_ops()

def test_transpile_circuit_too_wide_raises_s1_19():
    with pytest.raises(CircuitTooWideForTarget):
        transpile(_ghz3_s1(), coupling_map=[[0, 1]])

def test_transpile_ragged_coupling_map_raises_s1_20():
    with pytest.raises(TranspilerError):
        transpile(_bell_s1(), coupling_map=[[0, 1], [1, 2, 3]])

def test_transpile_multiple_coupling_maps_raises_s1_21():
    cm1 = CouplingMap([[0, 1]])
    cm2 = CouplingMap([[0, 1], [1, 2]])
    with pytest.raises(TranspilerError):
        transpile([_bell_s1(), _bell_s1()], coupling_map=[cm1, cm2])

def test_transpile_with_initial_layout_s1_22():
    out = transpile(_bell_s1(), initial_layout=[0, 1], coupling_map=[[0, 1]])
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_approximation_degree_s1_23():
    out = transpile(_bell_s1(), approximation_degree=0.5)
    assert isinstance(out, QuantumCircuit)

def test_transpile_qubits_initially_zero_false_s1_24():
    out = transpile(_bell_s1(), qubits_initially_zero=False)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_transpile_num_processes_one_s1_25():
    out = transpile([_bell_s1(), _bell_s1()], num_processes=1)
    assert isinstance(out, list)
    assert len(out) == 2

def test_transpile_preserves_measurements_s1_26():
    out = transpile(_bell_s1(), optimization_level=1)
    ops = out.count_ops()
    assert ops.get('measure', 0) == 2
    assert out.num_clbits == 2

def test_transpile_ghz3_default_s1_27():
    out = transpile(_ghz3_s1())
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 3
    assert out.count_ops().get('cx', 0) >= 2

# === Segment 2 ===
import numpy as np
import pytest
import logging
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget
from qiskit.quantum_info import Operator, Statevector

def _phase_rich_circuit():
    """[I6] Non-Clifford, complex-phase, asymmetric 2-qubit circuit."""
    qc = QuantumCircuit(2, 2, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(0.91, 1)
    qc.sx(0)
    qc.t(1)
    qc.cx(1, 0)
    qc.measure([0, 1], [0, 1])
    return qc

def _asymmetric_2q_circuit():
    """[I5] Asymmetric under qubit swap."""
    qc = QuantumCircuit(2, name='asym')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.41, 0)
    qc.s(1)
    return qc

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r1_parse_coupling_map_list_of_pairs_exact_edges_s2_1():
    """[O1] Exact edge set of the constructed CouplingMap."""
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    edges = set(map(tuple, cm.get_edges()))
    assert edges == {(0, 1), (1, 2), (2, 3)}

def test_qsc_r1_parse_coupling_map_passthrough_identity_s2_2():
    """[O3] Non-list input is returned unchanged (identity round-trip)."""
    cm = CouplingMap([[0, 1], [1, 2]])
    out = _parse_coupling_map(cm)
    assert out is cm

def test_qsc_r1_parse_coupling_map_none_passthrough_s2_3():
    assert _parse_coupling_map(None) is None

def test_qsc_r1_parse_coupling_map_ragged_raises_s2_4():
    """[O4] Documented exception contract for non-pair lists."""
    with pytest.raises(TranspilerError) as exc:
        _parse_coupling_map([[0, 1], [1, 2, 3]])
    assert 'single input coupling map' in str(exc.value)

def test_qsc_r1_parse_coupling_map_list_of_lists_wrong_len_raises_s2_5():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1, 2]])

def test_qsc_r1_parse_coupling_map_empty_list_is_valid_s2_6():
    """Empty list satisfies all(...) vacuously -> CouplingMap([])."""
    cm = _parse_coupling_map([])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 0

def test_qsc_r1_parse_output_name_none_uses_circuit_names_s2_7():
    """[O1] Exact names derived from circuits."""
    c1 = QuantumCircuit(1, name='alpha')
    c2 = QuantumCircuit(1, name='beta')
    out = _parse_output_name(None, [c1, c2])
    assert out == ['alpha', 'beta']

def test_qsc_r1_parse_output_name_single_str_single_circuit_s2_8():
    c = QuantumCircuit(1, name='orig')
    out = _parse_output_name('renamed', [c])
    assert out == ['renamed']

def test_qsc_r1_parse_output_name_str_multi_circuit_raises_s2_9():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError) as exc:
        _parse_output_name('renamed', [c1, c2])
    assert 'Expected a list object of length equal' in str(exc.value)

def test_qsc_r1_parse_output_name_list_matching_length_s2_10():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    out = _parse_output_name(['x', 'y'], [c1, c2])
    assert out == ['x', 'y']

def test_qsc_r1_parse_output_name_list_wrong_length_raises_s2_11():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError) as exc:
        _parse_output_name(['x'], [c1, c2])
    assert 'length of output_name list' in str(exc.value)

def test_qsc_r1_parse_output_name_list_non_str_raises_s2_12():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(['x', 42], [c1, c2])

def test_qsc_r1_parse_output_name_wrong_type_raises_s2_13():
    c = QuantumCircuit(1)
    with pytest.raises(TranspilerError) as exc:
        _parse_output_name(123, [c])
    assert 'should be a string or a' in str(exc.value)

def test_qsc_r1_check_circuits_coupling_map_ok_returns_none_s2_14():
    qc = QuantumCircuit(2, name='ok')
    qc.h(0)
    qc.cx(0, 1)
    cm = CouplingMap([[0, 1]])
    assert _check_circuits_coupling_map([qc], cm, None) is None

def test_qsc_r1_check_circuits_coupling_map_too_wide_raises_exact_msg_s2_15():
    """[O4] Exact exception type and message content."""
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    cm = CouplingMap([[0, 1]])
    with pytest.raises(CircuitTooWideForTarget) as exc:
        _check_circuits_coupling_map([qc], cm, None)
    msg = str(exc.value)
    assert 'Number of qubits (3)' in msg
    assert 'ghz3' in msg
    assert 'maximum (2)' in msg

def test_qsc_r1_check_circuits_coupling_map_backend_max_qubits_s2_16():
    """Backend path: max_qubits from backend.num_qubits."""

    class _FakeBackend:
        num_qubits = 2
    qc = QuantumCircuit(3, name='wide')
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc], None, _FakeBackend())

def test_qsc_r1_check_circuits_coupling_map_no_limit_passes_s2_17():
    """No cmap and no backend -> no limit, no raise."""
    qc = QuantumCircuit(5, name='big')
    assert _check_circuits_coupling_map([qc], None, None) is None

def test_qsc_r1_check_circuits_coupling_map_multiple_circuits_second_fails_s2_18():
    ok = QuantumCircuit(2, name='ok')
    bad = QuantumCircuit(4, name='bad')
    cm = CouplingMap([[0, 1], [1, 2]])
    with pytest.raises(CircuitTooWideForTarget) as exc:
        _check_circuits_coupling_map([ok, bad], cm, None)
    assert 'bad' in str(exc.value)

def test_qsc_r1_log_transpile_time_emits_exact_message_s2_19(caplog):
    """[O1] Exact log message format and numeric value."""
    with caplog.at_level(logging.INFO, logger='qiskit.compiler.transpiler'):
        _log_transpile_time(0.0, 0.001)
    assert any(('Total Transpile Time - 1.00000 (ms)' in rec.getMessage() for rec in caplog.records))

def test_qsc_r1_log_transpile_time_fractional_ms_s2_20(caplog):
    with caplog.at_level(logging.INFO, logger='qiskit.compiler.transpiler'):
        _log_transpile_time(1.0, 1.0001234)
    msgs = [r.getMessage() for r in caplog.records]
    assert any(('0.12340 (ms)' in m for m in msgs))

def test_qsc_r1_transpile_single_returns_circuit_and_preserves_unitary_s2_21():
    """[O1] Unitary equivalence up to global phase for a phase-rich circuit."""
    qc = _phase_rich_circuit()
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)
    qc_nom = qc.remove_final_measurements(inplace=False)
    out_nom = out.remove_final_measurements(inplace=False)
    U_ref = Operator(qc_nom).data
    U_out = Operator(out_nom).data
    assert _hs_overlap(U_ref, U_out) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_list_returns_list_same_length_s2_22():
    c1 = QuantumCircuit(1, name='a')
    c1.h(0)
    c2 = QuantumCircuit(1, name='b')
    c2.x(0)
    out = transpile([c1, c2], seed_transpiler=42)
    assert isinstance(out, list)
    assert len(out) == 2
    assert [c.name for c in out] == ['a', 'b']

def test_qsc_r1_transpile_empty_list_returns_empty_s2_23():
    assert transpile([]) == []

def test_qsc_r1_transpile_output_name_single_str_s2_24():
    qc = QuantumCircuit(1, name='orig')
    qc.h(0)
    out = transpile(qc, output_name='renamed', seed_transpiler=42)
    assert out.name == 'renamed'

def test_qsc_r1_transpile_output_name_list_s2_25():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    out = transpile([c1, c2], output_name=['x', 'y'], seed_transpiler=42)
    assert [c.name for c in out] == ['x', 'y']

def test_qsc_r1_transpile_output_name_mismatch_raises_s2_26():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile([c1, c2], output_name='only_one', seed_transpiler=42)

def test_qsc_r1_transpile_coupling_map_too_wide_raises_s2_27():
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, coupling_map=[[0, 1]], seed_transpiler=42)

def test_qsc_r1_transpile_basis_gates_respected_s2_28():
    """[O4] Output only uses requested basis gates (plus measure/barrier)."""
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42)
    names = set(out.count_ops().keys())
    assert names <= {'u', 'cx', 'measure', 'barrier', 'reset'}

def test_qsc_r1_transpile_optimization_level_0_vs_3_unitary_equiv_s2_29():
    """[O4] Cross-path: different optimization levels give same unitary."""
    qc = _asymmetric_2q_circuit()
    out0 = transpile(qc, optimization_level=0, seed_transpiler=42)
    out3 = transpile(qc, optimization_level=3, seed_transpiler=42)
    U0 = Operator(out0).data
    U3 = Operator(out3).data
    assert _hs_overlap(U0, U3) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_deterministic_with_seed_s2_30():
    """[O4] Same seed -> identical output circuit structure."""
    qc = _phase_rich_circuit()
    out1 = transpile(qc, seed_transpiler=123, optimization_level=2)
    out2 = transpile(qc, seed_transpiler=123, optimization_level=2)
    assert out1.count_ops() == out2.count_ops()
    assert out1.depth() == out2.depth()

def test_qsc_r1_transpile_coupling_map_object_accepted_s2_31():
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.cx(0, 1)
    cm = CouplingMap([[0, 1]])
    out = transpile(qc, coupling_map=cm, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)
    assert _hs_overlap(Operator(qc).data, Operator(out).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_measurement_preserved_s2_32():
    qc = QuantumCircuit(2, 2, name='c')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = transpile(qc, seed_transpiler=42)
    assert out.num_clbits == 2
    assert out.count_ops().get('measure', 0) == 2

def test_qsc_r1_transpile_qubits_initially_zero_false_s2_33():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, qubits_initially_zero=False, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_approximation_degree_fractional_s2_34():
    """[PCV] Fractional approximation_degree accepted."""
    qc = QuantumCircuit(1, name='c')
    qc.rx(0.37, 0)
    out = transpile(qc, approximation_degree=0.5, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_translation_method_s2_35():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, translation_method='translator', seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_dt_parameter_s2_36():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, dt=1e-09, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_unitary_synthesis_method_s2_37():
    qc = QuantumCircuit(2, name='c')
    qc.unitary(np.eye(4), [0, 1])
    out = transpile(qc, basis_gates=['u', 'cx'], unitary_synthesis_method='default', seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_ignore_backend_supplied_default_methods_s2_38():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, ignore_backend_supplied_default_methods=True, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_num_processes_1_s2_39():
    c1 = QuantumCircuit(1, name='a')
    c1.h(0)
    c2 = QuantumCircuit(1, name='b')
    c2.x(0)
    out = transpile([c1, c2], num_processes=1, seed_transpiler=42)
    assert len(out) == 2

def test_qsc_r1_transpile_optimization_level_none_uses_config_default_s2_40():
    """optimization_level=None path reads user config (default 2)."""
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, optimization_level=None, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_seed_from_env_s2_41(monkeypatch):
    """seed_transpiler=None path reads QISKIT_TRANSPILER_SEED env var."""
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', '7')
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=None, optimization_level=1)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_phase_rich_2q_unitary_equivalence_s2_42():
    """[I6]+[O1] Non-Clifford asymmetric 2-qubit circuit unitary preserved."""
    qc = QuantumCircuit(2, name='pr')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.sx(0)
    qc.t(1)
    qc.cx(1, 0)
    out = transpile(qc, seed_transpiler=42, optimization_level=2)
    assert _hs_overlap(Operator(qc).data, Operator(out).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_heisenberg_pauli_transfer_s2_43():
    """[O1] Pauli transfer invariant under transpilation."""
    qc = _asymmetric_2q_circuit()
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    U = Operator(qc).data
    V = Operator(out).data
    d = U.shape[0]
    from qiskit.quantum_info import Pauli
    for p_str, q_str in [('IX', 'XY'), ('YZ', 'ZI'), ('XX', 'YY')]:
        P = Pauli(p_str).to_matrix()
        Q = Pauli(q_str).to_matrix()
        val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
        val_out = np.real(np.trace(V.conj().T @ P @ V @ Q)) / d
        assert val_ref == pytest.approx(val_out, abs=1e-06)

def test_qsc_r1_transpile_adjoint_roundtrip_s2_44():
    """[O3] Transpiling U and U† preserves adjoint relationship."""
    qc = _asymmetric_2q_circuit()
    qc_dag = qc.inverse()
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    out_dag = transpile(qc_dag, seed_transpiler=42, optimization_level=1)
    U = Operator(out).data
    V = Operator(out_dag).data
    prod = U @ V
    d = U.shape[0]
    assert _hs_overlap(prod, np.eye(d)) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_returns_same_type_as_input_s2_45():
    """Single circuit in -> single circuit out; list in -> list out."""
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    single = transpile(qc, seed_transpiler=42)
    assert isinstance(single, QuantumCircuit)
    multi = transpile([qc], seed_transpiler=42)
    assert isinstance(multi, list)
    assert len(multi) == 1

def test_qsc_r1_transpile_ragged_coupling_map_raises_s2_46():
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    with pytest.raises(TranspilerError):
        transpile(qc, coupling_map=[[0, 1], [1, 2, 3]], seed_transpiler=42)

def test_qsc_r1_transpile_hls_config_accepted_s2_47():
    from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, hls_config=HLSConfig(), seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_init_method_s2_48():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, init_method='default', seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_optimization_method_s2_49():
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    out = transpile(qc, optimization_method='default', seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_unitary_synthesis_plugin_config_s2_50():
    qc = QuantumCircuit(2, name='c')
    qc.unitary(np.eye(4), [0, 1])
    out = transpile(qc, basis_gates=['u', 'cx'], unitary_synthesis_plugin_config={}, seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_global_phase_preserved_s2_51():
    """[O1] Global phase of a phase-rich circuit is preserved up to equivalence."""
    qc = QuantumCircuit(1, name='c')
    qc.global_phase = 0.37
    qc.h(0)
    qc.rz(0.73, 0)
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    U = Operator(qc).data
    V = Operator(out).data
    assert _hs_overlap(U, V) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_barrier_preserved_s2_52():
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0)
    assert out.count_ops().get('barrier', 0) >= 1

def test_qsc_r1_transpile_measure_all_s2_53():
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    out = transpile(qc, seed_transpiler=42)
    assert out.num_clbits == 2
    assert out.count_ops().get('measure', 0) == 2

def test_qsc_r1_transpile_1q_phase_rich_unitary_equivalence_s2_54():
    """[I1]+[O1] Single-qubit complex-phase circuit unitary preserved."""
    qc = QuantumCircuit(1, name='c')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.sx(0)
    qc.t(0)
    out = transpile(qc, seed_transpiler=42, optimization_level=2)
    assert _hs_overlap(Operator(qc).data, Operator(out).data) == pytest.approx(1.0, abs=1e-06)

def test_qsc_r1_transpile_statevector_equivalence_s2_55():
    """[O1] Statevector equivalence for a phase-rich circuit."""
    qc = QuantumCircuit(2, name='c')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    sv_ref = Statevector(qc)
    sv_out = Statevector(out)
    P_ref = np.outer(sv_ref.data, sv_ref.data.conj())
    P_out = np.outer(sv_out.data, sv_out.data.conj())
    np.testing.assert_allclose(P_ref, P_out, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

class _FakeBackendWithPlugins:
    """Backend stub exposing get_scheduling_stage_plugin / get_translation_stage_plugin."""

    def __init__(self, num_qubits=2, sched='asap', trans='translator'):
        self.num_qubits = num_qubits
        self._sched = sched
        self._trans = trans
        self.sched_calls = 0
        self.trans_calls = 0

    def get_scheduling_stage_plugin(self):
        self.sched_calls += 1
        return self._sched

    def get_translation_stage_plugin(self):
        self.trans_calls += 1
        return self._trans

def _bell_circuit():
    qc = QuantumCircuit(2, 2, name='bell')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc

def test_qsc_r2_transpile_plugin_branch_too_wide_raises_s3_1():
    """Plugin branch still enforces the coupling-map width contract."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    cmap = CouplingMap([[0, 1]])
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, backend=backend, coupling_map=cmap, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_empty_list_returns_empty_s3_2():
    """Empty list short-circuits before plugin getters are consulted."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    out = transpile([], backend=backend, optimization_level=0, seed_transpiler=42)
    assert out == []
    assert backend.sched_calls == 0
    assert backend.trans_calls == 0

def test_qsc_r2_transpile_plugin_branch_output_name_list_wrong_length_raises_s3_3():
    """Plugin branch: output_name list length mismatch raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc1 = _bell_circuit()
    qc2 = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], backend=backend, optimization_level=0, seed_transpiler=42, output_name=['a'])

def test_qsc_r2_transpile_plugin_branch_output_name_str_multi_raises_s3_4():
    """Plugin branch: output_name str with multiple circuits raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc1 = _bell_circuit()
    qc2 = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], backend=backend, optimization_level=0, seed_transpiler=42, output_name='renamed')

def test_qsc_r2_transpile_plugin_branch_output_name_invalid_type_raises_s3_5():
    """Plugin branch: output_name of invalid type raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, optimization_level=0, seed_transpiler=42, output_name=123)

def test_qsc_r2_transpile_plugin_branch_coupling_map_invalid_list_raises_s3_6():
    """Plugin branch: coupling_map as list of non-2-element lists raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=3, sched='asap', trans='translator')
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, coupling_map=[[0, 1], [1, 2, 3]], optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_list_non_str_raises_s3_7():
    """Plugin branch: output_name list with non-str elements raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=[123], optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_list_empty_raises_s3_8():
    """Plugin branch: output_name empty list with single circuit raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=[], optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_list_multi_mismatch_raises_s3_9():
    """Plugin branch: output_name list length mismatch raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc1 = _bell_circuit()
    qc2 = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], backend=backend, output_name=['a'], optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_str_multi_mismatch_raises_s3_10():
    """Plugin branch: output_name str with multiple circuits raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc1 = _bell_circuit()
    qc2 = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], backend=backend, output_name='renamed', optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_invalid_type_multi_raises_s3_11():
    """Plugin branch: output_name invalid type with multiple circuits raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc1 = _bell_circuit()
    qc2 = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], backend=backend, output_name=123, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_invalid_type_single_raises_s3_12():
    """Plugin branch: output_name invalid type with single circuit raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=123, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_tuple_raises_s3_13():
    """Plugin branch: output_name tuple raises TranspilerError (not str or list)."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=('a',), optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_dict_raises_s3_14():
    """Plugin branch: output_name dict raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name={'a': 1}, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_bytes_raises_s3_15():
    """Plugin branch: output_name bytes raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=b'renamed', optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_int_raises_s3_16():
    """Plugin branch: output_name int raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=42, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_float_raises_s3_17():
    """Plugin branch: output_name float raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=3.14, optimization_level=0, seed_transpiler=42)

def test_qsc_r2_transpile_plugin_branch_output_name_bool_raises_s3_18():
    """Plugin branch: output_name bool raises TranspilerError."""
    backend = _FakeBackendWithPlugins(num_qubits=2, sched='asap', trans='translator')
    qc = _bell_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, backend=backend, output_name=True, optimization_level=0, seed_transpiler=42)
