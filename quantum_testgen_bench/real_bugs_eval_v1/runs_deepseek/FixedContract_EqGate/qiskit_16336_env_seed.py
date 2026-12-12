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

def test_fceg_r1_parse_coupling_map_linear_chain_s2_1():
    cmap = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cmap, CouplingMap)
    assert cmap.size() == 4
    edges = {tuple(sorted(e)) for e in cmap.get_edges()}
    assert edges == {(0, 1), (1, 2), (2, 3)}

def test_fceg_r1_parse_coupling_map_passthrough_and_error_s2_2():
    cm = CouplingMap([[0, 1], [1, 2]])
    assert _parse_coupling_map(cm) is cm
    assert _parse_coupling_map(None) is None
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_fceg_r1_transpile_preserves_unitary_up_to_global_phase_s2_3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(1, 0)
    qc.t(0)
    U_ref = Operator(qc).data
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    U_out = Operator(out).data
    d = U_out.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_transpile_overlap_invariant_under_local_unitary_s2_4():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    U = Operator(out).data
    d = U.shape[0]
    Vloc = np.kron(V, np.eye(2))
    U_ref = Operator(qc).data
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    overlap_loc = abs(np.trace((Vloc @ U_ref).conj().T @ (Vloc @ U))) / d
    np.testing.assert_allclose(overlap, overlap_loc, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_transpile_heisenberg_pauli_transfer_s2_5():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    U = Operator(out).data
    d = U.shape[0]
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    P = np.kron(I, Y)
    Q = np.kron(X, I)
    val = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
    val_ref = np.real(np.trace(P @ (U @ Q @ U.conj().T))) / d
    np.testing.assert_allclose(val, val_ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_parse_output_name_contracts_s2_6():
    qc1 = QuantumCircuit(1, name='a')
    qc2 = QuantumCircuit(1, name='b')
    assert _parse_output_name(None, [qc1, qc2]) == ['a', 'b']
    assert _parse_output_name('renamed', [qc1]) == ['renamed']
    assert _parse_output_name(['x', 'y'], [qc1, qc2]) == ['x', 'y']
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', [qc1, qc2])
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], [qc1, qc2])
    with pytest.raises(TranspilerError):
        _parse_output_name(123, [qc1])

def test_fceg_r1_transpile_list_and_output_name_s2_7():
    qc1 = QuantumCircuit(2, name='c1')
    qc1.h(0)
    qc1.cx(0, 1)
    qc1.rz(0.37, 0)
    qc2 = QuantumCircuit(2, name='c2')
    qc2.h(1)
    qc2.cx(1, 0)
    qc2.ry(0.73, 0)
    outs = transpile([qc1, qc2], basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42, output_name=['n1', 'n2'])
    assert isinstance(outs, list)
    assert len(outs) == 2
    assert outs[0].name == 'n1'
    assert outs[1].name == 'n2'
    for qc, out in zip([qc1, qc2], outs):
        U_ref = Operator(qc).data
        U_out = Operator(out).data
        d = U_out.shape[0]
        np.testing.assert_allclose(abs(np.trace(U_ref.conj().T @ U_out)) / d, 1.0, rtol=1e-06, atol=1e-07)
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name='single', basis_gates=['u', 'cx'])

def test_fceg_r1_log_transpile_time_noop_s2_8():
    assert _log_transpile_time(0.0, 0.001) is None
    assert _log_transpile_time(1.0, 1.5) is None

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget
from qiskit.quantum_info import Operator

def test_fceg_r1_transpile_adjoint_equivariance_s3_1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.sx(1)
    qc.cx(1, 0)
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    out_adj = transpile(qc.inverse(), basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    U = Operator(out).data
    U_adj = Operator(out_adj).data
    d = U.shape[0]
    overlap = abs(np.trace(U_adj.conj().T @ U.conj().T)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(U_adj.flatten(), np.conj(U_adj.flatten())), np.outer(U.conj().T.flatten(), np.conj(U.conj().T.flatten())), rtol=1e-06, atol=1e-07)

def test_fceg_r1_transpile_roundtrip_identity_s3_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.sx(1)
    out = transpile(qc, basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    out_inv = transpile(out.inverse(), basis_gates=['u', 'cx'], optimization_level=1, seed_transpiler=42)
    U = Operator(out).data
    U_inv = Operator(out_inv).data
    d = U.shape[0]
    overlap = abs(np.trace((U_inv @ U).conj().T @ np.eye(d))) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    composed = U_inv @ U
    np.testing.assert_allclose(np.outer(composed.flatten(), np.conj(composed.flatten())), np.outer(np.eye(d).flatten(), np.conj(np.eye(d).flatten())), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def _phase_rich_circuit():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(1, 0)
    qc.rz(0.29, 1)
    qc.measure([0, 1], [0, 1])
    return qc

def test_fceg_r2_parse_coupling_map_roundtrip_and_edges_s4_1():
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    assert set(cm.get_edges()) == {(0, 1), (1, 2), (2, 3)}
    cm2 = CouplingMap([[0, 1]])
    assert _parse_coupling_map(cm2) is cm2
    assert _parse_coupling_map(None) is None
    cm_empty = _parse_coupling_map([])
    assert isinstance(cm_empty, CouplingMap)
    assert cm_empty.size() == 0
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_fceg_r2_parse_output_name_contracts_s4_2():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    assert _parse_output_name(None, [c1, c2]) == ['a', 'b']
    assert _parse_output_name('renamed', [c1]) == ['renamed']
    assert _parse_output_name(['x', 'y'], [c1, c2]) == ['x', 'y']
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', [c1, c2])
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], [c1, c2])
    with pytest.raises(TranspilerError):
        _parse_output_name(['x', 3], [c1, c2])
    with pytest.raises(TranspilerError):
        _parse_output_name(42, [c1, c2])

def test_fceg_r2_check_circuits_coupling_map_boundary_s4_3():
    cm2 = CouplingMap([[0, 1]])
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.cx(0, 1)
    assert _check_circuits_coupling_map([qc2], cm2, None) is None
    qc3 = QuantumCircuit(3)
    qc3.h(0)
    qc3.cx(0, 1)
    qc3.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc3], cm2, None)
    assert _check_circuits_coupling_map([qc3], None, None) is None

def test_fceg_r2_log_transpile_time_no_raise_and_monotone_s4_4():
    _log_transpile_time(0.0, 0.001)
    _log_transpile_time(1.0, 1.0)
    _log_transpile_time(0.0, 0.0)

def test_fceg_r2_transpile_output_name_applied_s4_5():
    qc1 = QuantumCircuit(1, name='orig1')
    qc1.h(0)
    qc2 = QuantumCircuit(1, name='orig2')
    qc2.x(0)
    outs = transpile([qc1, qc2], output_name=['n1', 'n2'], seed_transpiler=42)
    assert [c.name for c in outs] == ['n1', 'n2']
    out = transpile(qc1, output_name='solo', seed_transpiler=42)
    assert out.name == 'solo'
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name=['only_one'], seed_transpiler=42)

def test_fceg_r2_transpile_empty_list_returns_empty_s4_6():
    assert transpile([]) == []

def test_fceg_r2_transpile_coupling_map_too_wide_raises_s4_7():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, coupling_map=[[0, 1]], seed_transpiler=42)

def test_fceg_r2_transpile_basis_gates_respected_s4_8():
    qc = _phase_rich_circuit()
    out = transpile(qc, basis_gates=['u', 'cx'], seed_transpiler=42, optimization_level=1)
    names = set(out.count_ops().keys())
    allowed = {'u', 'cx', 'measure', 'barrier'}
    assert names.issubset(allowed), f'Unexpected gates: {names - allowed}'

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _parse_coupling_map, _parse_output_name, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def _phase_rich_circuit_s5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(1, 0)
    qc.rz(0.29, 1)
    qc.measure([0, 1], [0, 1])
    return qc

def _phase_rich_circuit_no_measure():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(1, 0)
    qc.rz(0.29, 1)
    return qc

def test_fceg_r2_transpile_single_vs_list_equivalence_s5_1():
    qc = _phase_rich_circuit_no_measure()
    out_single = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert isinstance(out_single, QuantumCircuit)
    out_list = transpile([qc], seed_transpiler=42, optimization_level=1)
    assert isinstance(out_list, list) and len(out_list) == 1
    from qiskit.quantum_info import Operator
    U1 = Operator(out_single).data
    U2 = Operator(out_list[0]).data
    d = U1.shape[0]
    overlap = abs(np.trace(U1.conj().T @ U2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_transpile_with_measure_preserves_structure_s5_2():
    qc = _phase_rich_circuit_s5()
    out = transpile(qc, seed_transpiler=42, optimization_level=1)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == qc.num_qubits
    assert out.num_clbits == qc.num_clbits
    assert out.count_ops().get('measure', 0) == 2

def test_fceg_r2_parse_coupling_map_list_of_edges_s5_3():
    cm = _parse_coupling_map([[0, 1], [1, 2], [2, 3]])
    assert isinstance(cm, CouplingMap)
    assert cm.size() == 4
    assert set(cm.get_edges()) == {(0, 1), (1, 2), (2, 3)}

def test_fceg_r2_parse_coupling_map_inconsistent_raises_s5_4():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1], [1, 2, 3]])

def test_fceg_r2_parse_output_name_none_generates_defaults_s5_5():
    circuits = [QuantumCircuit(1), QuantumCircuit(1)]
    names = _parse_output_name(None, circuits)
    assert isinstance(names, list)
    assert len(names) == 2
    assert all((isinstance(n, str) for n in names))
    assert names[0] != names[1]

def test_fceg_r2_parse_output_name_wrong_length_raises_s5_6():
    circuits = [QuantumCircuit(1), QuantumCircuit(1)]
    with pytest.raises(TranspilerError):
        _parse_output_name('renamed', circuits)

def test_fceg_r2_log_transpile_time_returns_none_s5_7():
    assert _log_transpile_time(0, 0.001) is None

def test_fceg_r2_transpile_list_mismatched_output_name_raises_s5_8():
    qc1 = _phase_rich_circuit_s5()
    qc2 = QuantumCircuit(3)
    qc2.h(0)
    qc2.cx(0, 1)
    qc2.cx(1, 2)
    with pytest.raises(TranspilerError):
        transpile([qc1, qc2], output_name='only_one')
