# === Segment 0 ===
import logging
from unittest.mock import MagicMock, patch
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.compiler import transpiler
from qiskit.compiler.transpiler import transpile, _parse_coupling_map, _parse_output_name, _check_circuits_coupling_map, _log_transpile_time
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError, CircuitTooWideForTarget

def _make_circuit(n_qubits=2, name='circ'):
    qc = QuantumCircuit(QuantumRegister(n_qubits, 'q'), name=name)
    qc.h(0)
    if n_qubits > 1:
        qc.cx(0, 1)
    return qc

def _mock_pass_manager():
    """Return a mock pass manager whose run() returns the input circuits."""
    pm = MagicMock()

    def _run(circuits, callback=None, num_processes=None):
        return list(circuits)
    pm.run.side_effect = _run
    return pm

def _mock_backend(num_qubits=5):
    """Return a mock backend with a numeric num_qubits attribute."""
    backend = MagicMock()
    backend.num_qubits = num_qubits
    return backend

def test_transpile_single_circuit_returns_circuit_s0_1_s0_1_s0_1():
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm):
        result = transpile(qc)
    assert isinstance(result, QuantumCircuit)
    assert result is qc

def test_transpile_list_of_circuits_returns_list_s0_2_s0_2_s0_2():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm):
        result = transpile(circuits)
    assert isinstance(result, list)
    assert len(result) == 2
    assert [c.name for c in result] == ['a', 'b']

def test_transpile_empty_list_returns_empty_list_s0_3_s0_3_s0_3():
    result = transpile([])
    assert result == []

def test_transpile_empty_list_does_not_call_pass_manager_s0_4_s0_4_s0_4():
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        result = transpile([])
    assert result == []
    mock_gen.assert_not_called()

def test_transpile_passes_optimization_level_to_pass_manager_s0_5_s0_5_s0_5():
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc, optimization_level=3)
    args, kwargs = mock_gen.call_args
    assert args[0] == 3

def test_transpile_default_optimization_level_is_two_s0_6_s0_6_s0_6():
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc)
    args, _ = mock_gen.call_args
    assert args[0] == 2

def test_transpile_forwards_keyword_arguments_to_pass_manager_s0_7_s0_7_s0_7():
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc, basis_gates=['u3', 'cx'], layout_method='trivial', routing_method='stochastic', translation_method='translator', scheduling_method='alap', approximation_degree=0.5, seed_transpiler=42, optimization_level=1, unitary_synthesis_method='default', init_method='default', optimization_method='default', qubits_initially_zero=False)
    _, kwargs = mock_gen.call_args
    assert kwargs['basis_gates'] == ['u3', 'cx']
    assert kwargs['layout_method'] == 'trivial'
    assert kwargs['routing_method'] == 'stochastic'
    assert kwargs['translation_method'] == 'translator'
    assert kwargs['scheduling_method'] == 'alap'
    assert kwargs['approximation_degree'] == 0.5
    assert kwargs['seed_transpiler'] == 42
    assert kwargs['unitary_synthesis_method'] == 'default'
    assert kwargs['init_method'] == 'default'
    assert kwargs['optimization_method'] == 'default'
    assert kwargs['qubits_initially_zero'] is False

def test_transpile_calls_pass_manager_run_with_callback_and_num_processes_s0_8_s0_8_s0_8():
    qc = _make_circuit()
    pm = _mock_pass_manager()
    callback = MagicMock()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm):
        transpile(qc, callback=callback, num_processes=4)
    _, kwargs = pm.run.call_args
    assert kwargs['callback'] is callback
    assert kwargs['num_processes'] == 4

def test_transpile_sets_output_name_for_single_circuit_s0_9_s0_9_s0_9():
    qc = _make_circuit(name='orig')
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm):
        result = transpile(qc, output_name='renamed')
    assert result.name == 'renamed'

def test_transpile_sets_output_names_for_list_s0_10_s0_10_s0_10():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm):
        result = transpile(circuits, output_name=['x', 'y'])
    assert [c.name for c in result] == ['x', 'y']

def test_transpile_uses_env_seed_when_seed_not_given_s0_11_s0_11_s0_11(monkeypatch):
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', '123')
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc)
    _, kwargs = mock_gen.call_args
    assert kwargs['seed_transpiler'] == 123

def test_transpile_uses_config_seed_when_env_not_set_s0_12_s0_12_s0_12(monkeypatch):
    monkeypatch.delenv('QISKIT_TRANSPILER_SEED', raising=False)
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler.user_config, 'get_config', return_value={'transpiler_seed': 7}):
        with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
            transpile(qc)
    _, kwargs = mock_gen.call_args
    assert kwargs['seed_transpiler'] == 7

def test_transpile_uses_config_optimization_level_s0_13_s0_13_s0_13(monkeypatch):
    qc = _make_circuit()
    pm = _mock_pass_manager()
    with patch.object(transpiler.user_config, 'get_config', return_value={'transpile_optimization_level': 0}):
        with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
            transpile(qc)
    args, _ = mock_gen.call_args
    assert args[0] == 0

def test_transpile_uses_backend_scheduling_stage_plugin_s0_14_s0_14_s0_14():
    qc = _make_circuit()
    backend = _mock_backend(num_qubits=5)
    backend.get_scheduling_stage_plugin.return_value = 'my_sched'
    backend.get_translation_stage_plugin.return_value = 'my_trans'
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc, backend=backend)
    _, kwargs = mock_gen.call_args
    assert kwargs['scheduling_method'] == 'my_sched'
    assert kwargs['translation_method'] == 'my_trans'

def test_transpile_ignores_backend_supplied_default_methods_s0_15_s0_15_s0_15():
    qc = _make_circuit()
    backend = _mock_backend(num_qubits=5)
    backend.get_scheduling_stage_plugin.return_value = 'my_sched'
    backend.get_translation_stage_plugin.return_value = 'my_trans'
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc, backend=backend, ignore_backend_supplied_default_methods=True)
    _, kwargs = mock_gen.call_args
    assert kwargs['scheduling_method'] is None
    assert kwargs['translation_method'] is None

def test_transpile_raises_when_circuit_too_wide_for_coupling_map_s0_16_s0_16_s0_16():
    qc = _make_circuit(n_qubits=5)
    cmap = CouplingMap([[0, 1], [1, 2]])
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, coupling_map=cmap)

def test_transpile_raises_when_circuit_too_wide_for_backend_s0_17_s0_17_s0_17():
    qc = _make_circuit(n_qubits=5)
    backend = _mock_backend(num_qubits=2)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(qc, backend=backend)

def test_transpile_accepts_list_coupling_map_s0_18_s0_18_s0_18():
    qc = _make_circuit(n_qubits=2)
    pm = _mock_pass_manager()
    with patch.object(transpiler, 'generate_preset_pass_manager', return_value=pm) as mock_gen:
        transpile(qc, coupling_map=[[0, 1], [1, 0]])
    _, kwargs = mock_gen.call_args
    assert isinstance(kwargs['coupling_map'], CouplingMap)

def test_transpile_raises_on_invalid_coupling_map_list_s0_19_s0_19_s0_19():
    qc = _make_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, coupling_map=[[0, 1, 2]])

def test_transpile_raises_on_string_output_name_with_multiple_circuits_s0_20_s0_20_s0_20():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    with pytest.raises(TranspilerError):
        transpile(circuits, output_name='single')

def test_transpile_raises_on_mismatched_output_name_list_length_s0_21_s0_21_s0_21():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    with pytest.raises(TranspilerError):
        transpile(circuits, output_name=['only_one'])

def test_transpile_raises_on_non_string_output_name_list_s0_22_s0_22_s0_22():
    circuits = [_make_circuit(name='a')]
    with pytest.raises(TranspilerError):
        transpile(circuits, output_name=[123])

def test_transpile_raises_on_invalid_output_name_type_s0_23_s0_23_s0_23():
    qc = _make_circuit()
    with pytest.raises(TranspilerError):
        transpile(qc, output_name=123)

def test_parse_coupling_map_none_returns_none_s0_24_s0_24_s0_24():
    assert _parse_coupling_map(None) is None

def test_parse_coupling_map_coupling_map_instance_passthrough_s0_25_s0_25_s0_25():
    cmap = CouplingMap([[0, 1]])
    assert _parse_coupling_map(cmap) is cmap

def test_parse_coupling_map_list_of_pairs_returns_coupling_map_s0_26_s0_26_s0_26():
    result = _parse_coupling_map([[0, 1], [1, 2]])
    assert isinstance(result, CouplingMap)
    assert result.size() == 3

def test_parse_coupling_map_empty_list_returns_coupling_map_s0_27_s0_27_s0_27():
    result = _parse_coupling_map([])
    assert isinstance(result, CouplingMap)

def test_parse_coupling_map_invalid_list_raises_s0_28_s0_28_s0_28():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[0, 1, 2]])

def test_parse_coupling_map_nested_list_raises_s0_29_s0_29_s0_29():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([[[0, 1]]])

def test_parse_output_name_none_uses_circuit_names_s0_30_s0_30_s0_30():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    assert _parse_output_name(None, circuits) == ['a', 'b']

def test_parse_output_name_string_single_circuit_s0_31_s0_31_s0_31():
    circuits = [_make_circuit(name='a')]
    assert _parse_output_name('new', circuits) == ['new']

def test_parse_output_name_string_multiple_circuits_raises_s0_32_s0_32_s0_32():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    with pytest.raises(TranspilerError):
        _parse_output_name('new', circuits)

def test_parse_output_name_list_matching_length_s0_33_s0_33_s0_33():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    assert _parse_output_name(['x', 'y'], circuits) == ['x', 'y']

def test_parse_output_name_list_wrong_length_raises_s0_34_s0_34_s0_34():
    circuits = [_make_circuit(name='a'), _make_circuit(name='b')]
    with pytest.raises(TranspilerError):
        _parse_output_name(['x'], circuits)

def test_parse_output_name_list_non_string_raises_s0_35_s0_35_s0_35():
    circuits = [_make_circuit(name='a')]
    with pytest.raises(TranspilerError):
        _parse_output_name([1], circuits)

def test_parse_output_name_invalid_type_raises_s0_36_s0_36_s0_36():
    circuits = [_make_circuit(name='a')]
    with pytest.raises(TranspilerError):
        _parse_output_name(42, circuits)

def test_check_circuits_coupling_map_ok_s0_37_s0_37_s0_37():
    qc = _make_circuit(n_qubits=2)
    cmap = CouplingMap([[0, 1], [1, 2]])
    _check_circuits_coupling_map([qc], cmap, None)

def test_check_circuits_coupling_map_too_wide_s0_38_s0_38_s0_38():
    qc = _make_circuit(n_qubits=4)
    cmap = CouplingMap([[0, 1]])
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc], cmap, None)

def test_check_circuits_coupling_map_backend_too_wide_s0_39_s0_39_s0_39():
    qc = _make_circuit(n_qubits=4)
    backend = _mock_backend(num_qubits=2)
    with pytest.raises(CircuitTooWideForTarget):
        _check_circuits_coupling_map([qc], None, backend)

def test_check_circuits_coupling_map_no_constraints_s0_40_s0_40_s0_40():
    qc = _make_circuit(n_qubits=10)
    _check_circuits_coupling_map([qc], None, None)

def test_check_circuits_coupling_map_cmap_takes_precedence_over_backend_s0_41_s0_41_s0_41():
    qc = _make_circuit(n_qubits=3)
    cmap = CouplingMap([[0, 1], [1, 2]])
    backend = _mock_backend(num_qubits=1)
    _check_circuits_coupling_map([qc], cmap, backend)

def test_log_transpile_time_logs_info_s0_42_s0_42_s0_42(caplog):
    with caplog.at_level(logging.INFO, logger=transpiler.logger.name):
        _log_transpile_time(1.0, 1.5)
    assert any(('Total Transpile Time' in rec.message for rec in caplog.records))
    assert any(('500.00000' in rec.message for rec in caplog.records))
import logging
from unittest.mock import MagicMock, patch
import pytest
from qiskit import QuantumCircuit
from qiskit.compiler import transpiler as transpiler_mod
from qiskit.compiler.transpiler import transpile, _check_circuits_coupling_map, _log_transpile_time, _parse_coupling_map, _parse_output_name
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.exceptions import CircuitTooWideForTarget, TranspilerError

def test_parse_coupling_map_none_returns_none_s1_1_s0_43_s0_43():
    assert _parse_coupling_map(None) is None

def test_parse_coupling_map_valid_list_of_pairs_s1_2_s0_44_s0_44():
    cmap = _parse_coupling_map([[0, 1], [1, 2]])
    assert isinstance(cmap, CouplingMap)
    assert cmap.size() == 3

def test_parse_coupling_map_empty_list_returns_coupling_map_s1_3_s0_45_s0_45():
    cmap = _parse_coupling_map([])
    assert isinstance(cmap, CouplingMap)

def test_parse_coupling_map_invalid_list_raises_s1_4_s0_46_s0_46():
    with pytest.raises(TranspilerError, match='Only a single input coupling map'):
        _parse_coupling_map([[0, 1, 2]])

def test_parse_coupling_map_list_of_non_lists_raises_s1_5_s0_47_s0_47():
    with pytest.raises(TranspilerError):
        _parse_coupling_map([0, 1])

def test_parse_coupling_map_passthrough_coupling_map_instance_s1_6_s0_48_s0_48():
    original = CouplingMap([[0, 1]])
    assert _parse_coupling_map(original) is original

def test_parse_output_name_none_uses_circuit_names_s1_7_s0_49_s0_49():
    c1 = QuantumCircuit(1, name='alpha')
    c2 = QuantumCircuit(1, name='beta')
    assert _parse_output_name(None, [c1, c2]) == ['alpha', 'beta']

def test_parse_output_name_single_string_single_circuit_s1_8_s0_50_s0_50():
    c1 = QuantumCircuit(1, name='alpha')
    assert _parse_output_name('custom', [c1]) == ['custom']

def test_parse_output_name_single_string_multiple_circuits_raises_s1_9_s0_51_s0_51():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='Expected a list object'):
        _parse_output_name('custom', [c1, c2])

def test_parse_output_name_list_matching_length_s1_10_s0_52_s0_52():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    assert _parse_output_name(['a', 'b'], [c1, c2]) == ['a', 'b']

def test_parse_output_name_list_wrong_length_raises_s1_11_s0_53_s0_53():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='length of output_name list'):
        _parse_output_name(['a'], [c1, c2])

def test_parse_output_name_list_non_strings_raises_s1_12_s0_54_s0_54():
    c1 = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='should be strings'):
        _parse_output_name([123], [c1])

def test_parse_output_name_invalid_type_raises_s1_13_s0_55_s0_55():
    c1 = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='should be a string or a'):
        _parse_output_name(42, [c1])

def test_check_circuits_coupling_map_no_limits_passes_s1_14_s0_56_s0_56():
    c = QuantumCircuit(5)
    _check_circuits_coupling_map([c], None, None)

def test_check_circuits_coupling_map_exceeds_cmap_raises_s1_15_s0_57_s0_57():
    c = QuantumCircuit(4, name='wide')
    cmap = CouplingMap([[0, 1], [1, 2]])
    with pytest.raises(CircuitTooWideForTarget, match='Number of qubits'):
        _check_circuits_coupling_map([c], cmap, None)

def test_check_circuits_coupling_map_exceeds_backend_raises_s1_16_s0_58_s0_58():
    c = QuantumCircuit(4, name='wide')
    backend = MagicMock()
    backend.num_qubits = 2
    with pytest.raises(CircuitTooWideForTarget, match='wide'):
        _check_circuits_coupling_map([c], None, backend)

def test_check_circuits_coupling_map_cmap_takes_precedence_over_backend_s1_17_s0_59_s0_59():
    c = QuantumCircuit(3)
    cmap = CouplingMap([[0, 1], [1, 2]])
    backend = MagicMock()
    backend.num_qubits = 1
    _check_circuits_coupling_map([c], cmap, backend)

def test_check_circuits_coupling_map_exact_size_ok_s1_18_s0_60_s0_60():
    c = QuantumCircuit(3)
    cmap = CouplingMap([[0, 1], [1, 2]])
    _check_circuits_coupling_map([c], cmap, None)

def test_log_transpile_time_logs_info_s1_19_s0_61_s0_61(caplog):
    with caplog.at_level(logging.INFO, logger=transpiler_mod.logger.name):
        _log_transpile_time(1.0, 1.5)
    assert any(('Total Transpile Time' in rec.message for rec in caplog.records))
    assert any(('500.00000' in rec.message for rec in caplog.records))

def test_transpile_empty_list_returns_empty_list_s1_20_s0_62_s0_62():
    assert transpile([]) == []

def test_transpile_empty_list_does_not_call_pass_manager_s1_21_s0_63_s0_63():
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        result = transpile([])
    assert result == []
    mock_gen.assert_not_called()

def test_transpile_optimization_level_from_user_config_s1_22_s0_64_s0_64(monkeypatch):
    monkeypatch.delenv('QISKIT_TRANSPILER_SEED', raising=False)
    with patch.object(transpiler_mod.user_config, 'get_config', return_value={'transpile_optimization_level': 1}), patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1))
    assert mock_gen.call_args.args[0] == 1

def test_transpile_seed_from_env_var_s1_23_s0_65_s0_65(monkeypatch):
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', '1234')
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1))
    assert mock_gen.call_args.kwargs['seed_transpiler'] == 1234

def test_transpile_seed_from_user_config_s1_24_s0_66_s0_66(monkeypatch):
    monkeypatch.delenv('QISKIT_TRANSPILER_SEED', raising=False)
    with patch.object(transpiler_mod.user_config, 'get_config', return_value={'transpiler_seed': 99}), patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1))
    assert mock_gen.call_args.kwargs['seed_transpiler'] == 99

def test_transpile_explicit_seed_overrides_env_s1_25_s0_67_s0_67(monkeypatch):
    monkeypatch.setenv('QISKIT_TRANSPILER_SEED', '1234')
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1), seed_transpiler=7)
    assert mock_gen.call_args.kwargs['seed_transpiler'] == 7

def test_transpile_backend_supplied_scheduling_method_s1_26_s0_68_s0_68():
    backend = MagicMock()
    backend.num_qubits = 5
    backend.get_scheduling_stage_plugin.return_value = 'asap'
    backend.get_translation_stage_plugin.return_value = 'translator'
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1), backend=backend)
    assert mock_gen.call_args.kwargs['scheduling_method'] == 'asap'
    assert mock_gen.call_args.kwargs['translation_method'] == 'translator'

def test_transpile_ignore_backend_supplied_default_methods_s1_27_s0_69_s0_69():
    backend = MagicMock()
    backend.num_qubits = 5
    backend.get_scheduling_stage_plugin.return_value = 'asap'
    backend.get_translation_stage_plugin.return_value = 'translator'
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1), backend=backend, ignore_backend_supplied_default_methods=True)
    assert mock_gen.call_args.kwargs['scheduling_method'] is None
    assert mock_gen.call_args.kwargs['translation_method'] is None

def test_transpile_explicit_methods_not_overridden_by_backend_s1_28_s0_70_s0_70():
    backend = MagicMock()
    backend.num_qubits = 5
    backend.get_scheduling_stage_plugin.return_value = 'asap'
    backend.get_translation_stage_plugin.return_value = 'translator'
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1), backend=backend, scheduling_method='alap', translation_method='custom')
    assert mock_gen.call_args.kwargs['scheduling_method'] == 'alap'
    assert mock_gen.call_args.kwargs['translation_method'] == 'custom'

def test_transpile_single_circuit_returns_single_circuit_s1_29_s0_71_s0_71():
    c = QuantumCircuit(1, name='orig')
    out = QuantumCircuit(1, name='out')
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [out]
        mock_gen.return_value = pm
        result = transpile(c)
    assert result is out
    assert result.name == 'orig'

def test_transpile_list_returns_list_s1_30_s0_72_s0_72():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    o1 = QuantumCircuit(1)
    o2 = QuantumCircuit(1)
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [o1, o2]
        mock_gen.return_value = pm
        result = transpile([c1, c2])
    assert isinstance(result, list)
    assert result == [o1, o2]
    assert result[0].name == 'a'
    assert result[1].name == 'b'

def test_transpile_output_name_applied_to_results_s1_31_s0_73_s0_73():
    c1 = QuantumCircuit(1, name='a')
    c2 = QuantumCircuit(1, name='b')
    o1 = QuantumCircuit(1)
    o2 = QuantumCircuit(1)
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [o1, o2]
        mock_gen.return_value = pm
        result = transpile([c1, c2], output_name=['x', 'y'])
    assert [r.name for r in result] == ['x', 'y']

def test_transpile_callback_and_num_processes_forwarded_s1_32_s0_74_s0_74():
    c = QuantumCircuit(1)
    cb = MagicMock()
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(c, callback=cb, num_processes=4)
    pm.run.assert_called_once()
    assert pm.run.call_args.kwargs['callback'] is cb
    assert pm.run.call_args.kwargs['num_processes'] == 4

def test_transpile_invalid_coupling_map_list_raises_s1_33_s0_75_s0_75():
    c = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='Only a single input coupling map'):
        transpile(c, coupling_map=[[0, 1, 2]])

def test_transpile_circuit_too_wide_for_coupling_map_raises_s1_34_s0_76_s0_76():
    c = QuantumCircuit(5)
    with pytest.raises(CircuitTooWideForTarget):
        transpile(c, coupling_map=[[0, 1], [1, 2]])

def test_transpile_circuit_too_wide_for_backend_raises_s1_35_s0_77_s0_77():
    c = QuantumCircuit(5)
    backend = MagicMock()
    backend.num_qubits = 2
    with pytest.raises(CircuitTooWideForTarget):
        transpile(c, backend=backend)

def test_transpile_output_name_string_with_multiple_circuits_raises_s1_36_s0_78_s0_78():
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='Expected a list object'):
        transpile([c1, c2], output_name='only_one')

def test_transpile_output_name_invalid_type_raises_s1_37_s0_79_s0_79():
    c = QuantumCircuit(1)
    with pytest.raises(TranspilerError, match='should be a string or a'):
        transpile(c, output_name=123)

def test_transpile_optional_flags_forwarded_to_pass_manager_s1_38_s0_80_s0_80():
    c = QuantumCircuit(1)
    with patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(c, basis_gates=['u3', 'cx'], approximation_degree=0.5, unitary_synthesis_method='aqc', unitary_synthesis_plugin_config={'foo': 'bar'}, init_method='dense', optimization_method='cobyla', qubits_initially_zero=False, dt=0.001)
    kwargs = mock_gen.call_args.kwargs
    assert kwargs['basis_gates'] == ['u3', 'cx']
    assert kwargs['approximation_degree'] == 0.5
    assert kwargs['unitary_synthesis_method'] == 'aqc'
    assert kwargs['unitary_synthesis_plugin_config'] == {'foo': 'bar'}
    assert kwargs['init_method'] == 'dense'
    assert kwargs['optimization_method'] == 'cobyla'
    assert kwargs['qubits_initially_zero'] is False
    assert kwargs['dt'] == 0.001

def test_transpile_default_optimization_level_is_two_s1_39_s0_81_s0_81(monkeypatch):
    monkeypatch.delenv('QISKIT_TRANSPILER_SEED', raising=False)
    with patch.object(transpiler_mod.user_config, 'get_config', return_value={}), patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1))
    assert mock_gen.call_args.args[0] == 2

def test_transpile_explicit_optimization_level_used_s1_40_s0_82_s0_82(monkeypatch):
    monkeypatch.delenv('QISKIT_TRANSPILER_SEED', raising=False)
    with patch.object(transpiler_mod.user_config, 'get_config', return_value={'transpile_optimization_level': 3}), patch.object(transpiler_mod, 'generate_preset_pass_manager') as mock_gen:
        pm = MagicMock()
        pm.run.return_value = [QuantumCircuit(1)]
        mock_gen.return_value = pm
        transpile(QuantumCircuit(1), optimization_level=0)
    assert mock_gen.call_args.args[0] == 0

def test_parse_output_name_list_returns_same_object_s1_1_s0_83():
    from qiskit.compiler.transpiler import _parse_output_name
    from qiskit import QuantumCircuit
    c1 = QuantumCircuit(1)
    c2 = QuantumCircuit(1)
    names = ['a', 'b']
    result = _parse_output_name(names, [c1, c2])
    assert result is names

# === Segment 1 ===
def test_log_transpile_time_positive_elapsed_s1_1(monkeypatch):
    from qiskit.compiler import transpiler as transpiler_mod
    messages = []
    monkeypatch.setattr(transpiler_mod.logger, 'info', lambda msg: messages.append(msg))
    transpiler_mod._log_transpile_time(1.0, 1.01234567)
    assert len(messages) == 1
    assert messages[0] == 'Total Transpile Time - 12.34567 (ms)'
