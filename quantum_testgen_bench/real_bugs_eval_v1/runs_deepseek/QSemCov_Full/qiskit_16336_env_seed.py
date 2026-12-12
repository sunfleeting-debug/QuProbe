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
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget
from qiskit.quantum_info import Operator

def test_qsc_r1_parse_coupling_map_list_of_pairs_exact_edges_s2_1():
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    edges = {frozenset(e) for e in cm.get_edges()}
    assert edges == {frozenset({0, 1}), frozenset({1, 2}), frozenset({2, 3})}

def test_qsc_r1_parse_coupling_map_passthrough_object_identity_s2_2():
    cm_in = CouplingMap([[0, 1], [1, 2]])
    cm_out = _parse_coupling_map(cm_in)
    assert cm_out is cm_in

def test_qsc_r1_parse_coupling_map_none_passthrough_s2_3():
    assert _parse_coupling_map(None) is None

def test_qsc_r1_parse_coupling_map_ragged_raises_s2_4():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_qsc_r1_parse_coupling_map_list_of_lists_wrong_len_raises_s2_5():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1, 2]])

def test_qsc_r1_parse_output_name_none_returns_circuit_names_s2_6():
    qc1 = QuantumCircuit(1, name='alpha')
    qc2 = QuantumCircuit(1, name='beta')
    assert _parse_output_name(None, [qc1, qc2]) == ['alpha', 'beta']

def test_qsc_r1_parse_output_name_single_str_single_circuit_s2_7():
    qc = QuantumCircuit(1, name='orig')
    assert _parse_output_name('renamed', [qc]) == ['renamed']

def test_qsc_r1_parse_output_name_str_multi_circuit_raises_s2_8():
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', [qc1, qc2])

def test_qsc_r1_parse_output_name_list_matching_length_s2_9():
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    assert _parse_output_name(['x', 'y'], [qc1, qc2]) == ['x', 'y']

def test_qsc_r1_parse_output_name_list_wrong_length_raises_s2_10():
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], [qc1, qc2])

def test_qsc_r1_parse_output_name_list_non_str_raises_s2_11():
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(['x', 3], [qc1, qc2])

def test_qsc_r1_parse_output_name_wrong_type_raises_s2_12():
    qc = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(42, [qc])

def test_qsc_r1_check_circuits_coupling_map_ok_returns_none_s2_13():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    cm = CouplingMap([[0, 1]])
    assert _check_circuits_coupling_map([qc], cm, None) is None

def test_qsc_r1_check_circuits_coupling_map_too_wide_raises_exact_message_s2_14():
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

def test_qsc_r1_check_circuits_coupling_map_none_cmap_none_backend_ok_s2_15():
    qc = QuantumCircuit(5)
    assert _check_circuits_coupling_map([qc], None, None) is None

def test_qsc_r1_log_transpile_time_returns_none_and_logs_s2_16(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger='qiskit.compiler.transpiler'):
        res = _log_transpile_time(0.0, 0.001)
    assert res is None
    assert any(('Total Transpile Time' in r.message for r in caplog.records))

def test_qsc_r1_transpile_single_circuit_returns_circuit_s2_17():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2
    assert out.num_clbits == 2

def test_qsc_r1_transpile_empty_list_returns_empty_list_s2_18():
    assert transpile([]) == []

def test_qsc_r1_transpile_list_returns_list_same_length_s2_19():
    qc1 = QuantumCircuit(1, name='a')
    qc1.h(0)
    qc2 = QuantumCircuit(1, name='b')
    qc2.x(0)
    out = transpile([qc1, qc2], seed_transpiler=42, optimization_level=0)
    assert isinstance(out, list)
    assert len(out) == 2
    assert out[0].name == 'a'
    assert out[1].name == 'b'

def test_qsc_r1_transpile_output_name_override_single_s2_20():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = transpile(qc, output_name='my_name', seed_transpiler=42, optimization_level=0)
    assert out.name == 'my_name'

def test_qsc_r1_transpile_output_name_override_list_s2_21():
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    out = transpile([qc1, qc2], output_name=['n1', 'n2'], seed_transpiler=42, optimization_level=0)
    assert [c.name for c in out] == ['n1', 'n2']

def test_qsc_r1_transpile_output_name_mismatch_raises_s2_22():
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name='only_one', seed_transpiler=42)

def test_qsc_r1_transpile_coupling_map_too_wide_raises_s2_23():
    qc = QuantumCircuit(3, name='ghz3')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, coupling_map=[[0, 1]], seed_transpiler=42)

def test_qsc_r1_transpile_ragged_coupling_map_raises_s2_24():
    qc = QuantumCircuit(2)
    qc.h(0)
    with pytest.raises(TranspilerError):
        transpile(qc, coupling_map=[[0, 1], [1, 2, 3]], seed_transpiler=42)

def test_qsc_r1_transpile_preserves_unitary_up_to_global_phase_s2_25():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_preserves_unitary_with_phase_rich_angles_s2_26():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.rx(0.73, 1)
    qc.ry(1.11, 0)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=7, optimization_level=2)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_heisenberg_pauli_transfer_invariant_s2_27():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = [('I', I), ('X', X), ('Y', Y), ('Z', Z)]
    for _, P0 in paulis:
        for _, P1 in paulis:
            P = np.kron(P0, P1)
            val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ P)) / d
            val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ P)) / d
            np.testing.assert_allclose(val_out, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_routing_preserves_unitary_s2_28():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    U_ref = Operator(qc).data
    out = transpile(qc, coupling_map=[[0, 1], [1, 2]], basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_basis_gates_respected_s2_29():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    names = set(out.count_ops().keys())
    assert names.issubset({'u', 'cx', 'barrier', 'measure', 'reset'})

def test_qsc_r1_transpile_initial_layout_respected_s2_30():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, coupling_map=[[0, 1], [1, 2]], initial_layout=[1, 2], basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    used = set()
    for inst in out.data:
        for q in inst.qubits:
            used.add(out.find_bit(q).index)
    assert used.issubset({1, 2})

@pytest.mark.parametrize('opt_level', [0, 1, 2, 3])
def test_qsc_r1_transpile_optimization_levels_s2_31(opt_level):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    out = transpile(qc, seed_transpiler=42, optimization_level=opt_level)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_qsc_r1_transpile_deterministic_with_seed_s2_32():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    out1 = transpile(qc, coupling_map=[[0, 1], [1, 2]], basis_gates=['u', 'cx'], seed_transpiler=123, optimization_level=1)
    out2 = transpile(qc, coupling_map=[[0, 1], [1, 2]], basis_gates=['u', 'cx'], seed_transpiler=123, optimization_level=1)
    assert out1.count_ops() == out2.count_ops()

def test_qsc_r1_transpile_complex_phase_circuit_unitary_preserved_s2_33():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(1.11, 0)
    qc.rz(0.29, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=3)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_asymmetric_2q_gate_unitary_preserved_s2_34():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.crz(0.51, 0, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_measurement_preserved_s2_35():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert out.num_clbits == 2
    assert out.count_ops().get('measure', 0) == 2

def test_qsc_r1_transpile_barrier_preserved_s2_36():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0)
    assert out.count_ops().get('barrier', 0) >= 1

def test_qsc_r1_transpile_single_qubit_phase_unitary_preserved_s2_37():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 0)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_3q_complex_unitary_preserved_s2_38():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(1.11, 2)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_coupling_map_object_s2_39():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    cm = CouplingMap([[0, 1]])
    out = transpile(qc, coupling_map=cm, basis_gates=['u', 'cx'], seed_transpiler=42)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_qsc_r1_transpile_empty_circuit_s2_40():
    qc = QuantumCircuit(1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 1

def test_qsc_r1_transpile_list_mixed_widths_with_coupling_map_s2_41():
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    qc2 = QuantumCircuit(2)
    qc2.x(0)
    qc2.cx(0, 1)
    out = transpile([qc1, qc2], coupling_map=[[0, 1]], basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    assert len(out) == 2
    for c in out:
        assert c.num_qubits == 2

def test_qsc_r1_transpile_list_unitary_preserved_s2_42():
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    qc1.rz(0.37, 0)
    qc2 = QuantumCircuit(2)
    qc2.h(1)
    qc2.cx(1, 0)
    qc2.ry(0.73, 1)
    U_refs = [Operator(qc1).data, Operator(qc2).data]
    out = transpile([qc1, qc2], basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    for U_ref, c in zip(U_refs, out):
        U_out = Operator(c).data
        d = U_ref.shape[0]
        overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_approximation_degree_accepted_s2_43():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    out = transpile(qc, basis_gates=['u', 'cx'], approximation_degree=0.5, seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_translation_method_s2_44():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], translation_method='translator', seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_num_processes_accepted_s2_45():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0, num_processes=1)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_qubits_initially_zero_accepted_s2_46():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0, qubits_initially_zero=False)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_ignore_backend_supplied_default_methods_s2_47():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0, ignore_backend_supplied_default_methods=True)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_unitary_synthesis_method_s2_48():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], unitary_synthesis_method='default', seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_dt_accepted_s2_49():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0, dt=1e-09)
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_init_method_accepted_s2_50():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=0, init_method='default')
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_optimization_method_accepted_s2_51():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=1, optimization_method='default')
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_hls_config_accepted_s2_52():
    from qiskit.transpiler.passes.synthesis.high_level_synthesis import HLSConfig
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, seed_transpiler=42, optimization_level=1, hls_config=HLSConfig())
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_unitary_synthesis_plugin_config_accepted_s2_53():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1, unitary_synthesis_plugin_config={})
    assert isinstance(out, QuantumCircuit)

def test_qsc_r1_transpile_initial_layout_dict_s2_54():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, coupling_map=[[0, 1], [1, 2]], initial_layout={qc.qubits[0]: 1, qc.qubits[1]: 2}, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    used = set()
    for inst in out.data:
        for q in inst.qubits:
            used.add(out.find_bit(q).index)
    assert used.issubset({1, 2})

def test_qsc_r1_transpile_complex_phase_with_routing_s2_55():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(1.11, 2)
    U_ref = Operator(qc).data
    out = transpile(qc, coupling_map=[[0, 1], [1, 2]], basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_output_name_with_coupling_map_s2_56():
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    qc2 = QuantumCircuit(2)
    qc2.x(0)
    qc2.cx(0, 1)
    out = transpile([qc1, qc2], coupling_map=[[0, 1]], basis_gates=['u', 'cx'], output_name=['first', 'second'], seed_transpiler=42, optimization_level=1)
    assert [c.name for c in out] == ['first', 'second']

def test_qsc_r1_transpile_single_output_name_with_coupling_map_s2_57():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, coupling_map=[[0, 1]], basis_gates=['u', 'cx'], output_name='renamed', seed_transpiler=42, optimization_level=1)
    assert out.name == 'renamed'

def test_qsc_r1_transpile_4q_complex_unitary_preserved_s2_58():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(1.11, 2)
    qc.rz(0.29, 3)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_non_commuting_gates_unitary_preserved_s2_59():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.rx(0.73, 0)
    qc.ry(1.11, 0)
    qc.cx(0, 1)
    qc.rz(0.29, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_odd_y_pauli_observable_preserved_s2_60():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    I = np.eye(2)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(I, Y)
    val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ P)) / d
    val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ P)) / d
    np.testing.assert_allclose(val_out, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_even_y_pauli_observable_preserved_s2_61():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(Y, Y)
    val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ P)) / d
    val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ P)) / d
    np.testing.assert_allclose(val_out, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_transpile_xyx_pauli_observable_preserved_s2_62():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(1.11, 2)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    P = np.kron(np.kron(X, Y), X)
    val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ P)) / d
    val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ P)) / d
    np.testing.assert_allclose(val_out, val_ref, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import os
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def test_qsc_r2_transpile_env_seed_line270_s3_1(monkeypatch):
    """Line 270: QISKIT_TRANSPILER_SEED env var path sets seed_transpiler."""
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', '1234')
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = transpile(qc, seed_transpiler=None, optimization_level=1)
    assert isinstance(out, QuantumCircuit)
    out2 = transpile(qc, seed_transpiler=None, optimization_level=1)
    assert out == out2
    assert out.num_qubits == 2

def test_qsc_r2_transpile_env_seed_invalid_raises_s3_2(monkeypatch):
    """Line 270 boundary: non-integer env seed must raise ValueError."""
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', 'not_an_int')
    qc = QuantumCircuit(1)
    qc.h(0)
    with pytest.raises(ValueError):
        transpile(qc, seed_transpiler=None, optimization_level=0)

def test_qsc_r2_transpile_empty_list_returns_empty_s3_3():
    """Line 258-259: empty circuit list returns []."""
    out = transpile([])
    assert out == []

def test_qsc_r2_transpile_output_name_list_applied_s3_4():
    """output_name list is applied to each transpiled circuit."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    out = transpile([qc1, qc2], output_name=['alpha', 'beta'], seed_transpiler=42, optimization_level=0)
    assert [c.name for c in out] == ['alpha', 'beta']

def test_qsc_r2_transpile_output_name_single_str_s3_5():
    """output_name str with single circuit returns renamed circuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    out = transpile(qc, output_name='renamed', seed_transpiler=42, optimization_level=0)
    assert out.name == 'renamed'

def test_qsc_r2_transpile_output_name_str_multi_raises_s3_6():
    """output_name str with multiple circuits raises TranspilerError."""
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name='only_one', optimization_level=0)

def test_qsc_r2_transpile_output_name_wrong_length_raises_s3_7():
    """output_name list length mismatch raises TranspilerError."""
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name=['a'], optimization_level=0)

def test_qsc_r2_transpile_output_name_non_str_list_raises_s3_8():
    """output_name list with non-str entries raises TranspilerError."""
    qc = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile(qc, output_name=[123], optimization_level=0)

def test_qsc_r2_transpile_output_name_bad_type_raises_s3_9():
    """output_name of unsupported type raises TranspilerError."""
    qc = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        transpile(qc, output_name=42, optimization_level=0)

def test_qsc_r2_transpile_coupling_map_list_form_s3_10():
    """coupling_map as list-of-pairs is converted to CouplingMap."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, coupling_map=[[0, 1]], seed_transpiler=42, optimization_level=0)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 2

def test_qsc_r2_transpile_coupling_map_invalid_list_raises_s3_11():
    """Non-pair list coupling_map raises TranspilerError."""
    qc = QuantumCircuit(2)
    with pytest.raises(TranspilerError):
        transpile(qc, coupling_map=[[0, 1], [1, 2, 3]], optimization_level=0)

def test_qsc_r2_transpile_circuit_too_wide_raises_s3_12():
    """Circuit wider than coupling map raises CircuitTooWideForTarget."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, coupling_map=[[0, 1]], optimization_level=0)

def test_qsc_r2_transpile_basis_gates_translation_s3_13():
    """basis_gates restricts output gate set; verify via unitary equivalence."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    for inst in out.data:
        assert inst.operation.name in {'u', 'cx', 'barrier', 'measure'}
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_transpile_optimization_levels_consistent_unitary_s3_14():
    """Different optimization levels preserve the circuit unitary."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    U_ref = Operator(qc).data
    d = U_ref.shape[0]
    for level in (0, 1, 2, 3):
        out = transpile(qc, seed_transpiler=42, optimization_level=level)
        U_out = Operator(out).data
        overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_transpile_seed_determinism_s3_15():
    """Same seed_transpiler yields identical transpiled circuits."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out1 = transpile(qc, seed_transpiler=7, optimization_level=2)
    out2 = transpile(qc, seed_transpiler=7, optimization_level=2)
    assert out1 == out2

def test_qsc_r2_transpile_initial_layout_respected_s3_16():
    """initial_layout dict maps virtual qubits to physical qubits."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = transpile(qc, coupling_map=[[0, 1], [1, 2]], initial_layout={qc.qubits[0]: 1, qc.qubits[1]: 2}, seed_transpiler=42, optimization_level=0)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 3

def test_qsc_r2_transpile_phase_rich_circuit_unitary_s3_17():
    """Phase-rich non-Clifford circuit preserves unitary under transpile."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.13, 1)
    qc.sx(0)
    U_ref = Operator(qc).data
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_transpile_qubit_asymmetry_preserved_s3_18():
    """Asymmetric 2-qubit circuit: unitary preserved, not symmetric under swap."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    U_ref = Operator(qc).data
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    asym = np.linalg.norm(SWAP @ U_ref @ SWAP - U_ref)
    assert asym > 1e-06

def test_qsc_r2_transpile_round_trip_identity_s3_19():
    """Transpiling an already-transpiled circuit preserves unitary."""
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    out1 = transpile(qc, seed_transpiler=42, optimization_level=1)
    out2 = transpile(out1, seed_transpiler=42, optimization_level=1)
    U1 = Operator(out1).data
    U2 = Operator(out2).data
    d = U1.shape[0]
    overlap = abs(np.trace(U1.conj().T @ U2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_parse_coupling_map_passthrough_s3_20():
    """_parse_coupling_map returns CouplingMap unchanged when given one."""
    cm = CouplingMap([[0, 1], [1, 2]])
    out = _parse_coupling_map(cm)
    assert out is cm

def test_qsc_r2_parse_coupling_map_none_s3_21():
    """_parse_coupling_map(None) returns None."""
    assert _parse_coupling_map(None) is None

def test_qsc_r2_parse_coupling_map_list_pairs_s3_22():
    """_parse_coupling_map converts list-of-pairs to CouplingMap."""
    out = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(out, CouplingMap)
    assert out.size() == 4

def test_qsc_r2_parse_coupling_map_bad_list_raises_s3_23():
    """_parse_coupling_map raises on non-pair list."""
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_qsc_r2_parse_output_name_none_uses_circuit_names_s3_24():
    """_parse_output_name(None, circuits) returns circuit names."""
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    assert _parse_output_name(None, [qc1, qc2]) == ['a', 'b']

def test_qsc_r2_parse_output_name_str_single_s3_25():
    """_parse_output_name(str, [single]) returns [str]."""
    qc = QuantumCircuit(1)
    assert _parse_output_name('x', [qc]) == ['x']

def test_qsc_r2_parse_output_name_str_multi_raises_s3_26():
    """_parse_output_name(str, [multi]) raises TranspilerError."""
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name('x', [qc1, qc2])

def test_qsc_r2_parse_output_name_list_ok_s3_27():
    """_parse_output_name(list, circuits) returns list when lengths match."""
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    assert _parse_output_name(['a', 'b'], [qc1, qc2]) == ['a', 'b']

def test_qsc_r2_parse_output_name_list_bad_len_raises_s3_28():
    """_parse_output_name(list, circuits) raises on length mismatch."""
    qc1 = QuantumCircuit(1)
    qc2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(['a'], [qc1, qc2])

def test_qsc_r2_parse_output_name_list_non_str_raises_s3_29():
    """_parse_output_name(list with non-str) raises TranspilerError."""
    qc = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name([1], [qc])

def test_qsc_r2_parse_output_name_bad_type_raises_s3_30():
    """_parse_output_name(int) raises TranspilerError."""
    qc = QuantumCircuit(1)
    with pytest.raises(TranspilerError):
        _parse_output_name(42, [qc])

def test_qsc_r2_check_circuits_coupling_map_ok_s3_31():
    """_check_circuits_coupling_map passes when circuits fit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    cm = CouplingMap([[0, 1], [1, 2]])
    assert _check_circuits_coupling_map([qc], cm, None) is None

def test_qsc_r2_check_circuits_coupling_map_too_wide_s3_32():
    """_check_circuits_coupling_map raises when circuit too wide."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    cm = CouplingMap([[0, 1]])
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc], cm, None)

def test_qsc_r2_check_circuits_backend_num_qubits_s3_33():
    """_check_circuits_coupling_map uses backend.num_qubits when cmap None."""

    class FakeBackend:
        num_qubits = 2
    qc = QuantumCircuit(3)
    qc.h(0)
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc], None, FakeBackend())

def test_qsc_r2_log_transpile_time_no_raise_s3_34():
    """_log_transpile_time runs without raising and logs a message."""
    assert _log_transpile_time(0.0, 0.001) is None
    assert _log_transpile_time(1.0, 1.5) is None
