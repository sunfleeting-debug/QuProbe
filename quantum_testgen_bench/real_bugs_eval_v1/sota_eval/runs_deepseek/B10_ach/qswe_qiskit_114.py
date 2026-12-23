# === Segment 0 ===
import io
import math
import pytest
from qiskit.circuit import Barrier, ClassicalRegister, Clbit, Delay, Gate, Measure, Parameter, QuantumCircuit, QuantumRegister, Qubit, Reset
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import CXGate, HGate, RXGate, RZGate, SXGate, XGate, YGate, ZGate, CPhaseGate, SwapGate, CCXGate
from qiskit.qasm3 import dumps, dump
from qiskit.qasm3.exporter import DefcalInstruction, Exporter, QASM3Builder, SymbolTable, _gate_canonical_form, _build_ast_type, _infer_variable_declaration
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3 import ast

def test_exporter_defaults_s0_1_s0_1_s0_1():
    exporter = Exporter()
    assert exporter.includes == ['stdgates.inc']
    assert exporter.basis_gates == ('U',)
    assert exporter.disable_constants is False
    assert exporter.allow_aliasing is False
    assert exporter.indent == '  '
    assert exporter.annotation_handlers == {}
    assert exporter.implicit_defcals == {}

def test_exporter_allow_aliasing_from_alias_classical_registers_s0_2_s0_2_s0_2():
    exporter = Exporter(alias_classical_registers=True)
    assert exporter.allow_aliasing is True

def test_exporter_allow_aliasing_explicit_overrides_s0_3_s0_3_s0_3():
    exporter = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert exporter.allow_aliasing is False

def test_exporter_dumps_empty_circuit_s0_4_s0_4_s0_4():
    qc = QuantumCircuit()
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'include "stdgates.inc"' in out

def test_exporter_dumps_simple_bell_circuit_s0_5_s0_5_s0_5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out
    assert 'h ' in out
    assert 'cx ' in out
    assert 'measure' in out

def test_exporter_dump_to_stream_s0_6_s0_6_s0_6():
    qc = QuantumCircuit(1)
    qc.h(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    out = stream.getvalue()
    assert 'OPENQASM 3' in out
    assert 'h ' in out

def test_exporter_dumps_with_custom_indent_s0_7_s0_7_s0_7():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(indent='    ').dumps(qc)
    assert 'OPENQASM 3' in out

def test_exporter_dumps_without_includes_s0_8_s0_8_s0_8():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter(includes=()).dumps(qc)
    assert 'include' not in out

def test_exporter_dumps_disable_constants_s0_9_s0_9_s0_9():
    qc = QuantumCircuit(1)
    qc.rx(math.pi / 2, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_parameters_s0_10_s0_10_s0_10():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'input' in out

def test_exporter_dumps_with_measurement_and_reset_s0_11_s0_11_s0_11():
    qc = QuantumCircuit(1, 1)
    qc.reset(0)
    qc.measure(0, 0)
    out = Exporter().dumps(qc)
    assert 'reset' in out
    assert 'measure' in out

def test_exporter_dumps_with_barrier_s0_12_s0_12_s0_12():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.h(1)
    out = Exporter().dumps(qc)
    assert 'barrier' in out

def test_exporter_dumps_with_delay_s0_13_s0_13_s0_13():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_custom_gate_s0_14_s0_14_s0_14():
    qc = QuantumCircuit(1)
    qc.append(HGate(), [0])
    out = Exporter().dumps(qc)
    assert 'h ' in out

def test_exporter_dumps_with_standard_gates_s0_15_s0_15_s0_15():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.x(0)
    qc.y(0)
    qc.z(0)
    qc.sx(0)
    qc.cx(0, 1)
    qc.swap(0, 1)
    out = Exporter().dumps(qc)
    for gate in ('h', 'x', 'y', 'z', 'sx', 'cx', 'swap'):
        assert gate in out

def test_exporter_dumps_with_ccx_s0_16_s0_16_s0_16():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    out = Exporter().dumps(qc)
    assert 'ccx' in out

def test_exporter_dumps_with_parameterized_gate_s0_17_s0_17_s0_17():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qc.rz(theta, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out
    assert 'rz' in out

def test_exporter_dumps_with_expression_parameter_s0_18_s0_18_s0_18():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(2 * theta + 1, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_loose_qubits_s0_19_s0_19_s0_19():
    qc = QuantumCircuit()
    qc.add_bits([Qubit()])
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'qubit' in out

def test_exporter_dumps_with_loose_clbits_s0_20_s0_20_s0_20():
    qc = QuantumCircuit()
    qc.add_bits([Clbit()])
    out = Exporter().dumps(qc)
    assert 'bit' in out

def test_exporter_dumps_with_registers_s0_21_s0_21_s0_21():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    out = Exporter().dumps(qc)
    assert 'qreg' in out or 'qubit' in out
    assert 'creg' in out or 'bit' in out

def test_exporter_dumps_with_if_statement_s0_22_s0_22_s0_22():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    out = Exporter().dumps(qc)
    assert 'if' in out

def test_exporter_dumps_with_for_loop_s0_23_s0_23_s0_23():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.h(0)
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_exporter_dumps_with_while_loop_s0_24_s0_24_s0_24():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
    out = Exporter().dumps(qc)
    assert 'while' in out

def test_exporter_dumps_with_switch_s0_25_s0_25_s0_25():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(1):
            qc.h(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_box_s0_26_s0_26_s0_26():
    qc = QuantumCircuit(1)
    with qc.box():
        qc.h(0)
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_dumps_with_break_continue_s0_27_s0_27_s0_27():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.h(0)
        qc.break_loop()
    out = Exporter().dumps(qc)
    assert 'break' in out

def test_exporter_dumps_with_continue_s0_28_s0_28_s0_28():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)):
        qc.h(0)
        qc.continue_loop()
    out = Exporter().dumps(qc)
    assert 'continue' in out

def test_exporter_dumps_with_store_s0_29_s0_29_s0_29():
    qc = QuantumCircuit(1, 1)
    qc.store(qc.clbits[0], True)
    out = Exporter().dumps(qc)
    assert '=' in out

def test_exporter_dumps_with_input_var_s0_30_s0_30_s0_30():
    qc = QuantumCircuit(1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'input' in out
    assert 'x' in out

def test_exporter_dumps_with_declared_var_s0_31_s0_31_s0_31():
    qc = QuantumCircuit(1)
    var = expr.Var.new('y', types.Uint(8))
    qc.add_var(var, 0)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert 'y' in out

def test_exporter_dumps_with_stretch_s0_32_s0_32_s0_32():
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('s')
    qc.delay(stretch, 0)
    out = Exporter().dumps(qc)
    assert 'stretch' in out

def test_exporter_dumps_with_defcal_s0_33_s0_33_s0_33():
    qc = QuantumCircuit(1)
    qc.append(Gate('mygate', 1, []), [0])
    defcal = DefcalInstruction('mygate', 0, 1, None)
    out = Exporter(implicit_defcals={'mygate': defcal}).dumps(qc)
    assert 'mygate' in out

def test_exporter_dumps_with_defcal_returning_bool_s0_34_s0_34_s0_34():
    from qiskit.circuit import Instruction

    class MyGateWithClbit(Instruction):

        def __init__(self):
            super().__init__('mygate', 1, 1, [])
    qc = QuantumCircuit(1, 1)
    qc.append(MyGateWithClbit(), [0], [0])
    defcal = DefcalInstruction('mygate', 0, 1, types.Bool())
    out = Exporter(implicit_defcals={'mygate': defcal}).dumps(qc)
    assert 'mygate' in out

def test_exporter_dumps_with_defcal_invalid_return_type_s0_35_s0_35_s0_35():
    qc = QuantumCircuit(1)
    qc.append(Gate('mygate', 1, []), [0])
    defcal = DefcalInstruction('mygate', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'mygate': defcal}).dumps(qc)

def test_exporter_dumps_with_defcal_signature_mismatch_s0_36_s0_36_s0_36():
    qc = QuantumCircuit(1)
    qc.append(Gate('mygate', 1, []), [0])
    defcal = DefcalInstruction('mygate', 0, 2, None)
    with pytest.raises(QASM3ExporterError):
        Exporter(implicit_defcals={'mygate': defcal}).dumps(qc)

def test_exporter_dumps_with_annotation_s0_37_s0_37_s0_37():
    qc = QuantumCircuit(1)
    with qc.box():
        qc.h(0)
    out = Exporter().dumps(qc)
    assert 'box' in out

def test_exporter_dumps_with_annotation_no_handler_s0_38_s0_38_s0_38():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    with qc.box():
        qc.h(0)
    box_instr = qc.data[0]
    box_instr.operation.annotations.append(Annotation('test.ns', 'payload'))
    with pytest.raises(QASM3ExporterError):
        Exporter().dumps(qc)

def test_exporter_dumps_with_overlapping_registers_no_aliasing_s0_39_s0_39_s0_39():
    qc = QuantumCircuit()
    q1 = Qubit()
    q2 = Qubit()
    qc.add_bits([q1, q2])
    qc.add_register(QuantumRegister(1, 'r1'))
    out = Exporter(allow_aliasing=False).dumps(qc)
    assert 'OPENQASM 3' in out

def test_exporter_dumps_with_overlapping_classical_registers_s0_40_s0_40_s0_40():
    qc = QuantumCircuit()
    c1 = Clbit()
    c2 = Clbit()
    qc.add_bits([c1, c2])
    cr1 = ClassicalRegister(1, 'cr1')
    cr2 = ClassicalRegister(1, 'cr2')
    qc.add_register(cr1)
    qc.add_register(cr2)
    out = Exporter(allow_aliasing=True).dumps(qc)
    assert 'OPENQASM 3' in out

def test_exporter_dumps_with_layout_s0_41_s0_41_s0_41():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    from qiskit.transpiler import Layout
    layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    qc._layout = layout
    out = Exporter().dumps(qc)
    assert 'OPENQASM 3' in out

def test_exporter_dumps_with_control_flow_nested_s0_42_s0_42_s0_42():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        with qc.for_loop(range(2)):
            qc.h(0)
    out = Exporter().dumps(qc)
    assert 'if' in out
    assert 'for' in out

def test_exporter_dumps_with_switch_default_s0_43_s0_43_s0_43():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
        with case(case.DEFAULT):
            qc.h(0)
    out = Exporter().dumps(qc)
    assert 'switch' in out
    assert 'default' in out

def test_exporter_dumps_with_switch_experimental_v1_s0_44_s0_44_s0_44():
    from qiskit.qasm3.experimental import ExperimentalFeatures
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.switch(qc.clbits[0]) as case:
        with case(0):
            qc.x(0)
    out = Exporter(experimental=ExperimentalFeatures.SWITCH_CASE_V1).dumps(qc)
    assert 'switch' in out

def test_exporter_dumps_with_for_loop_parameter_s0_45_s0_45_s0_45():
    qc = QuantumCircuit(1)
    with qc.for_loop(range(3)) as i:
        qc.rx(i, 0)
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_exporter_dumps_with_for_loop_list_s0_46_s0_46_s0_46():
    qc = QuantumCircuit(1)
    with qc.for_loop([0, 1, 2]) as i:
        qc.rx(i, 0)
    out = Exporter().dumps(qc)
    assert 'for' in out

def test_exporter_dumps_with_delay_ps_s0_47_s0_47_s0_47():
    qc = QuantumCircuit(1)
    qc.delay(1000, 0, unit='ps')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_dt_s0_48_s0_48_s0_48():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='dt')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_us_s0_49_s0_49_s0_49():
    qc = QuantumCircuit(1)
    qc.delay(10, 0, unit='us')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_ms_s0_50_s0_50_s0_50():
    qc = QuantumCircuit(1)
    qc.delay(1, 0, unit='ms')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_s_s0_51_s0_51_s0_51():
    qc = QuantumCircuit(1)
    qc.delay(1, 0, unit='s')
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_delay_expr_s0_52_s0_52_s0_52():
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('s')
    qc.delay(stretch, 0)
    out = Exporter().dumps(qc)
    assert 'delay' in out

def test_exporter_dumps_with_unsupported_instruction_s0_53_s0_53_s0_53():
    qc = QuantumCircuit(1)
    from qiskit.circuit import Instruction
    instr = Instruction('custom', 1, 0, [])
    qc.append(instr, [0])
    with pytest.raises(QASM3ExporterError):
        Exporter().dumps(qc)

def test_exporter_dumps_with_custom_gate_definition_s0_54_s0_54_s0_54():
    from qiskit.circuit import Gate

    class MyGate(Gate):

        def __init__(self):
            super().__init__('mygate', 1, [])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.h(0)
            self.definition = qc
    qc = QuantumCircuit(1)
    qc.append(MyGate(), [0])
    out = Exporter().dumps(qc)
    assert 'mygate' in out
    assert 'gate mygate' in out

def test_exporter_dumps_with_parameterized_custom_gate_s0_55_s0_55_s0_55():
    from qiskit.circuit import Gate

    class MyParamGate(Gate):

        def __init__(self, theta):
            super().__init__('myparamgate', 1, [theta])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.rx(self.params[0], 0)
            self.definition = qc
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.append(MyParamGate(theta), [0])
    out = Exporter().dumps(qc)
    assert 'myparamgate' in out

def test_exporter_dumps_with_controlled_gate_s0_56_s0_56_s0_56():
    qc = QuantumCircuit(2)
    qc.append(CXGate(), [0, 1])
    out = Exporter().dumps(qc)
    assert 'cx' in out

def test_exporter_dumps_with_cphase_s0_57_s0_57_s0_57():
    qc = QuantumCircuit(2)
    qc.append(CPhaseGate(math.pi / 2), [0, 1])
    out = Exporter().dumps(qc)
    assert 'cp' in out or 'cphase' in out

def test_exporter_dumps_with_rx_ry_rz_s0_58_s0_58_s0_58():
    qc = QuantumCircuit(1)
    qc.rx(0.5, 0)
    qc.ry(0.5, 0)
    qc.rz(0.5, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out
    assert 'ry' in out
    assert 'rz' in out

def test_exporter_dumps_with_pi_constants_s0_59_s0_59_s0_59():
    qc = QuantumCircuit(1)
    qc.rx(math.pi, 0)
    out = Exporter().dumps(qc)
    assert 'pi' in out

def test_exporter_dumps_with_negative_parameter_s0_60_s0_60_s0_60():
    qc = QuantumCircuit(1)
    qc.rx(-0.5, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_zero_parameter_s0_61_s0_61_s0_61():
    qc = QuantumCircuit(1)
    qc.rx(0, 0)
    out = Exporter().dumps(qc)
    assert 'rx' in out

def test_exporter_dumps_with_multiple_parameters_s0_62_s0_62_s0_62():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qc.rz(phi, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'phi' in out

def test_exporter_dumps_with_parameter_expression_s0_63_s0_63_s0_63():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(1)
    qc.rx(theta + phi, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out
    assert 'phi' in out

def test_exporter_dumps_with_parameter_expression_complex_s0_64_s0_64_s0_64():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(2 * theta + 1, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_expression_abs_s0_65_s0_65_s0_65():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(abs(theta), 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_expression_power_s0_66_s0_66_s0_66():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta ** 2, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_expression_neg_s0_67_s0_67_s0_67():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(-theta, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_exporter_dumps_with_parameter_expression_logical_or_s0_68_s0_68_s0_68():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta or 1, 0)
    out = Exporter().dumps(qc)
    assert 'theta' in out

def test_symbol_table_init_s0_69_s0_69_s0_69():
    st = SymbolTable()
    assert st.gates == {}
    assert st.standard_gate_idents == {}
    assert st.user_gate_idents == {}
    assert st.variables == [{}]
    assert st.objects == [{}]

def test_symbol_table_push_pop_scope_s0_70_s0_70_s0_70():
    st = SymbolTable()
    st.push_scope()
    assert len(st.variables) == 2
    assert len(st.objects) == 2
    st.pop_scope()
    assert len(st.variables) == 1
    assert len(st.objects) == 1

def test_symbol_table_new_context_s0_71_s0_71_s0_71():
    st = SymbolTable()
    st.gates['g'] = 'info'
    st.standard_gate_idents['std'] = 'ident'
    st.user_gate_idents[1] = 'ident'
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents
    assert ctx.user_gate_idents is st.user_gate_idents
    assert ctx.variables == [{}]
    assert ctx.objects == [{}]

def test_symbol_table_symbol_defined_reserved_s0_72_s0_72_s0_72():
    st = SymbolTable()
    assert st.symbol_defined('OPENQASM') is True
    assert st.symbol_defined('qubit') is True
    assert st.symbol_defined('not_a_keyword') is False

def test_symbol_table_symbol_defined_gate_s0_73_s0_73_s0_73():
    st = SymbolTable()
    st.gates['mygate'] = 'info'
    assert st.symbol_defined('mygate') is True

def test_symbol_table_symbol_defined_variable_s0_74_s0_74_s0_74():
    st = SymbolTable()
    st.variables[0]['x'] = 'var'
    assert st.symbol_defined('x') is True

def test_symbol_table_can_shadow_symbol_s0_75_s0_75_s0_75():
    st = SymbolTable()
    assert st.can_shadow_symbol('x') is True
    st.variables[-1]['x'] = 'var'
    assert st.can_shadow_symbol('x') is False

def test_symbol_table_can_shadow_symbol_reserved_s0_76_s0_76_s0_76():
    st = SymbolTable()
    assert st.can_shadow_symbol('OPENQASM') is False

def test_symbol_table_can_shadow_symbol_gate_s0_77_s0_77_s0_77():
    st = SymbolTable()
    st.gates['mygate'] = 'info'
    assert st.can_shadow_symbol('mygate') is False

def test_symbol_table_escaped_declarable_name_valid_s0_78_s0_78_s0_78():
    st = SymbolTable()
    assert st.escaped_declarable_name('valid_name', allow_rename=False) == 'valid_name'

def test_symbol_table_escaped_declarable_name_invalid_no_rename_s0_79_s0_79_s0_79():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('123invalid', allow_rename=False)

def test_symbol_table_escaped_declarable_name_invalid_with_rename_s0_80_s0_80_s0_80():
    st = SymbolTable()
    name = st.escaped_declarable_name('123invalid', allow_rename=True)
    assert name.startswith('_')
    assert name != '123invalid'

def test_symbol_table_escaped_declarable_name_reserved_no_rename_s0_81_s0_81_s0_81():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('qubit', allow_rename=False)

def test_symbol_table_escaped_declarable_name_reserved_with_rename_s0_82_s0_82_s0_82():
    st = SymbolTable()
    name = st.escaped_declarable_name('qubit', allow_rename=True)
    assert name != 'qubit'

def test_symbol_table_escaped_declarable_name_shadow_gate_s0_83_s0_83_s0_83():
    st = SymbolTable()
    st.gates['mygate'] = 'info'
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('mygate', allow_rename=False)

def test_symbol_table_escaped_declarable_name_shadow_variable_s0_84_s0_84_s0_84():
    st = SymbolTable()
    st.variables[0]['x'] = 'var'
    with pytest.raises(QASM3ExporterError):
        st.escaped_declarable_name('x', allow_rename=False)

def test_symbol_table_escaped_declarable_name_unique_s0_85_s0_85_s0_85():
    st = SymbolTable()
    st.variables[0]['x'] = 'var'
    name = st.escaped_declarable_name('x', allow_rename=True, unique=True)
    assert name != 'x'

def test_symbol_table_register_variable_s0_86_s0_86_s0_86():
    st = SymbolTable()
    ident = st.register_variable('x', 'var', allow_rename=False)
    assert ident.string == 'x'
    assert st.variables[0]['x'] == 'var'
    assert st.objects[0]['var'] == ident

def test_symbol_table_register_variable_force_global_s0_87_s0_87_s0_87():
    st = SymbolTable()
    st.push_scope()
    ident = st.register_variable('x', 'var', allow_rename=False, force_global=True)
    assert 'x' in st.variables[0]
    assert 'x' not in st.variables[1]

def test_symbol_table_register_variable_hardware_qubit_s0_88_s0_88_s0_88():
    st = SymbolTable()
    ident = st.register_variable('$0', 'qubit', allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_symbol_table_register_variable_none_variable_s0_89_s0_89_s0_89():
    st = SymbolTable()
    ident = st.register_variable('x', None, allow_rename=False)
    assert ident.string == 'x'
    assert 'x' in st.variables[0]
    assert None not in st.objects[0]

def test_symbol_table_set_object_ident_s0_90_s0_90_s0_90():
    st = SymbolTable()
    ident = ast.Identifier('x')
    st.set_object_ident(ident, 'var')
    assert st.objects[-1]['var'] == ident

def test_symbol_table_get_variable_s0_91_s0_91_s0_91():
    st = SymbolTable()
    ident = st.register_variable('x', 'var', allow_rename=False)
    assert st.get_variable('var') == ident

def test_symbol_table_get_variable_not_found_s0_92_s0_92_s0_92():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable('missing')

def test_symbol_table_get_variable_nested_scope_s0_93_s0_93_s0_93():
    st = SymbolTable()
    st.register_variable('x', 'var', allow_rename=False)
    st.push_scope()
    assert st.get_variable('var').string == 'x'

def test_symbol_table_register_gate_without_definition_s0_94_s0_94_s0_94():
    st = SymbolTable()
    ident = st.register_gate_without_definition('mygate', None)
    assert ident.string == 'mygate'
    assert st.gates['mygate'].canonical is None
    assert st.gates['mygate'].node is None

def test_symbol_table_register_gate_without_definition_with_gate_s0_95_s0_95_s0_95():
    st = SymbolTable()
    gate = HGate()
    ident = st.register_gate_without_definition('h', gate)
    assert ident.string == 'h'
    assert st.gates['h'].canonical is not None
    assert st.gates['h'].node is None

def test_symbol_table_register_gate_s0_96_s0_96_s0_96():
    st = SymbolTable()
    gate = HGate()
    body = ast.QuantumBlock([])
    ident = st.register_gate('mygate', gate, [], [], body)
    assert ident.string == 'mygate'
    assert st.gates['mygate'].canonical is gate
    assert st.gates['mygate'].node is not None

def test_symbol_table_register_defcal_s0_97_s0_97_s0_97():
    st = SymbolTable()
    defcal = DefcalInstruction('mygate', 0, 1, None)
    st.register_defcal(defcal)
    assert 'mygate' in st.gates
    assert st.gates['mygate'].canonical is None

def test_symbol_table_get_gate_standard_s0_98_s0_98_s0_98():
    st = SymbolTable()
    gate = HGate()
    st.register_gate_without_definition('h', gate)
    ident = st.get_gate(HGate())
    assert ident is not None
    assert ident.string == 'h'

def test_symbol_table_get_gate_not_found_s0_99_s0_99_s0_99():
    st = SymbolTable()
    ident = st.get_gate(HGate())
    assert ident is None

def test_symbol_table_get_gate_user_s0_100_s0_100_s0_100():
    st = SymbolTable()
    gate = HGate()
    body = ast.QuantumBlock([])
    st.register_gate('mygate', gate, [], [], body)
    ident = st.get_gate(gate)
    assert ident is not None
    assert ident.string == 'mygate'

def test_gate_canonical_form_standard_s0_101_s0_101_s0_101():
    gate = HGate()
    canonical = _gate_canonical_form(gate)
    assert canonical is not None
    assert canonical.name == 'h'

def test_gate_canonical_form_controlled_s0_102_s0_102_s0_102():
    gate = CXGate()
    canonical = _gate_canonical_form(gate)
    assert canonical is not None
    assert canonical.name == 'cx'

def test_gate_canonical_form_user_s0_103_s0_103_s0_103():
    from qiskit.circuit import Gate

    class MyGate(Gate):

        def __init__(self):
            super().__init__('mygate', 1, [])
    gate = MyGate()
    canonical = _gate_canonical_form(gate)
    assert canonical is gate

def test_build_ast_type_bool_s0_104_s0_104_s0_104():
    t = _build_ast_type(types.Bool())
    assert isinstance(t, ast.BoolType)

def test_build_ast_type_float_s0_105_s0_105_s0_105():
    t = _build_ast_type(types.Float())
    assert isinstance(t, ast.FloatType)

def test_build_ast_type_duration_s0_106_s0_106_s0_106():
    t = _build_ast_type(types.Duration())
    assert isinstance(t, ast.DurationType)

def test_infer_variable_declaration_regular_s0_107_s0_107_s0_107():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    ident = ast.Identifier('theta')
    decl = _infer_variable_declaration(qc, theta, ident)
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier == ast.IOModifier.INPUT

def test_builder_init_s0_108_s0_108_s0_108():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    assert builder.scope.circuit is qc
    assert builder.includes == ['stdgates.inc']
    assert builder.basis_gates == ('U',)
    assert builder.disable_constants is False
    assert builder.allow_aliasing is False

def test_builder_build_program_s0_109_s0_109_s0_109():
    qc = QuantumCircuit(1)
    qc.h(0)
    builder = QASM3Builder(qc, includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    program = builder.build_program()
    assert program is not None

def test_builder_build_integer_s0_110_s0_110_s0_110():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    lit = builder.build_integer(42)
    assert isinstance(lit, ast.IntegerLiteral)
    assert lit.value == 42

def test_builder_build_integer_non_integer_s0_111_s0_111_s0_111():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    with pytest.raises(QASM3ExporterError):
        builder.build_integer(3.14)

def test_builder_build_duration_none_s0_112_s0_112_s0_112():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    assert builder.build_duration(None, None) is None

def test_builder_build_duration_ns_s0_113_s0_113_s0_113():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(100, 'ns')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.NANOSECOND

def test_builder_build_duration_ps_s0_114_s0_114_s0_114():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(1000, 'ps')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.NANOSECOND
    assert dur.value == 1

def test_builder_build_duration_us_s0_115_s0_115_s0_115():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(10, 'us')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.MICROSECOND

def test_builder_build_duration_ms_s0_116_s0_116_s0_116():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(1, 'ms')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.MILLISECOND

def test_builder_build_duration_s_s0_117_s0_117_s0_117():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(1, 's')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.SECOND

def test_builder_build_duration_dt_s0_118_s0_118_s0_118():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    dur = builder.build_duration(100, 'dt')
    assert isinstance(dur, ast.DurationLiteral)
    assert dur.unit == ast.DurationUnit.SAMPLE

def test_builder_assert_global_scope_s0_119_s0_119_s0_119():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.assert_global_scope()

def test_builder_assert_global_scope_fails_s0_120_s0_120_s0_120():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.symbols.push_scope()
    with pytest.raises(RuntimeError):
        builder.assert_global_scope()

def test_builder_hoist_global_parameter_declarations_s0_121_s0_121_s0_121():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.hoist_global_parameter_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_hoist_classical_register_declarations_s0_122_s0_122_s0_122():
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_register_declarations()
    assert len(builder._global_classical_forward_declarations) >= 1

def test_builder_hoist_classical_io_var_declarations_s0_123_s0_123_s0_123():
    qc = QuantumCircuit(1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.hoist_classical_io_var_declarations()
    assert len(builder._global_io_declarations) == 1

def test_builder_build_quantum_declarations_s0_124_s0_124_s0_124():
    qc = QuantumCircuit(2)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert len(decls) >= 1

def test_builder_build_quantum_declarations_with_registers_s0_125_s0_125_s0_125():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    decls = builder.build_quantum_declarations()
    assert len(decls) == 1
    assert isinstance(decls[0], ast.QuantumDeclaration)

def test_builder_build_aliases_s0_126_s0_126_s0_126():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    aliases = builder.build_aliases([qr])
    assert len(aliases) == 1
    assert isinstance(aliases[0], ast.AliasStatement)

def test_builder_build_expression_s0_127_s0_127_s0_127():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = expr.lift(True)
    result = builder.build_expression(e)
    assert isinstance(result, ast.BooleanLiteral)

def test_builder_build_expression_integer_s0_128_s0_128_s0_128():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = expr.lift(42)
    result = builder.build_expression(e)
    assert isinstance(result, ast.IntegerLiteral)

def test_builder_build_expression_float_s0_129_s0_129_s0_129():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = expr.lift(3.14)
    result = builder.build_expression(e)
    assert isinstance(result, ast.FloatLiteral)

def test_builder_build_expression_cast_s0_130_s0_130_s0_130():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    e = expr.cast(expr.lift(1), types.Uint(8))
    result = builder.build_expression(e)
    assert isinstance(result, ast.Cast)

def test_builder_build_expression_index_s0_131_s0_131_s0_131():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    var = expr.Var.new('x', types.Uint(8))
    qc.add_var(var, 0)
    builder.symbols.register_variable('x', var, allow_rename=False)
    e = expr.index(var, expr.lift(0))
    result = builder.build_expression(e)
    assert isinstance(result, ast.Index)

def test_builder_build_delay_s0_132_s0_132_s0_132():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    builder.build_quantum_declarations()
    instr = qc.data[0]
    delay = builder.build_delay(instr)
    assert isinstance(delay, ast.QuantumDelay)

def test_builder_build_defcal_call_s0_133_s0_133_s0_133():
    qc = QuantumCircuit(1)
    qc.append(Gate('mygate', 1, []), [0])
    defcal = DefcalInstruction('mygate', 0, 1, None)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False, implicit_defcals={'mygate': defcal})
    builder.build_quantum_declarations()
    instr = qc.data[0]
    stmt = builder.build_defcal_call(instr, defcal)
    assert isinstance(stmt, ast.DefcalCallStatement)

def test_builder_build_defcal_call_with_return_s0_134_s0_134_s0_134():
    from qiskit.circuit import Instruction

    class MyGateWithClbit(Instruction):

        def __init__(self):
            super().__init__('mygate', 1, 1, [])
    qc = QuantumCircuit(1, 1)
    qc.append(MyGateWithClbit(), [0], [0])
    defcal = DefcalInstruction('mygate', 0, 1, types.Bool())
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False, implicit_defcals={'mygate': defcal})
    builder.hoist_classical_register_declarations()
    builder.build_quantum_declarations()
    instr = qc.data[0]
    stmt = builder.build_defcal_call(instr, defcal)
    assert isinstance(stmt, ast.DefcalCallStatement)
    assert stmt.lvalue is not None

def test_builder_build_annotation_no_handler_s0_135_s0_135_s0_135():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    ann = Annotation('test.ns', 'payload')
    with pytest.raises(QASM3ExporterError):
        builder.build_annotation(ann)

def test_builder_new_scope_s0_136_s0_136_s0_136():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(1)
    with builder.new_scope(sub, qc.qubits, []):
        assert builder.scope.circuit is sub

def test_builder_new_scope_wrong_qubit_count_s0_137_s0_137_s0_137():
    qc = QuantumCircuit(1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(2)
    with pytest.raises(QASM3ExporterError):
        with builder.new_scope(sub, qc.qubits, []):
            pass

def test_builder_new_scope_wrong_clbit_count_s0_138_s0_138_s0_138():
    qc = QuantumCircuit(1, 1)
    builder = QASM3Builder(qc, includeslist=[], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    sub = QuantumCircuit(1, 2)
    with pytest.raises(QASM3ExporterError):
        with builder.new_scope(sub, qc.qubits, qc.clbits):
            pass

def test_defcal_instruction_creation_s0_139_s0_139_s0_139():
    defcal = DefcalInstruction('mygate', 2, 3, types.Bool())
    assert defcal.name == 'mygate'
    assert defcal.parameters == 2
    assert defcal.qubits == 3
    assert defcal.return_type == types.Bool()

def test_defcal_instruction_frozen_s0_140_s0_140_s0_140():
    defcal = DefcalInstruction('mygate', 2, 3, None)
    with pytest.raises(Exception):
        defcal.name = 'other'

def test_top_level_dumps_s0_141_s0_141_s0_141():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = dumps(qc)
    assert 'OPENQASM 3' in out

def test_top_level_dump_s0_142_s0_142_s0_142():
    qc = QuantumCircuit(1)
    qc.h(0)
    stream = io.StringIO()
    dump(qc, stream)
    out = stream.getvalue()
    assert 'OPENQASM 3' in out

def test_top_level_dumps_with_options_s0_143_s0_143_s0_143():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = dumps(qc, indent='    ')
    assert 'OPENQASM 3' in out
import io
import math
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Barrier, Clbit, Delay, Gate, Measure, Parameter, Qubit, Reset, Store
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import BoxOp, BreakLoopOp, ContinueLoopOp, ForLoopOp, IfElseOp, SwitchCaseOp, WhileLoopOp, CASE_DEFAULT
from qiskit.circuit.library import XGate, HGate, CXGate, RZGate, UGate
from qiskit.qasm3 import dumps
from qiskit.qasm3.exporter import DefcalInstruction, Exporter, QASM3Builder, SymbolTable, _build_ast_type, _gate_canonical_form, _infer_variable_declaration, _lift_condition
from qiskit.qasm3.exceptions import QASM3ExporterError
from qiskit.qasm3.experimental import ExperimentalFeatures
from qiskit.qasm3 import ast

def _make_builder(qc, **kwargs):
    defaults = dict(includeslist=['stdgates.inc'], basis_gates=('U',), disable_constants=False, allow_aliasing=False)
    defaults.update(kwargs)
    return QASM3Builder(qc, **defaults)

def test_exporter_defaults_and_aliasing_flag_s1_1_s0_144_s0_144():
    exp = Exporter()
    assert exp.includes == ['stdgates.inc']
    assert exp.basis_gates == ('U',)
    assert exp.disable_constants is False
    assert exp.allow_aliasing is False
    assert exp.indent == '  '
    assert exp.annotation_handlers == {}
    assert exp.implicit_defcals == {}

def test_exporter_alias_classical_registers_sets_allow_aliasing_s1_2_s0_145_s0_145():
    exp = Exporter(alias_classical_registers=True)
    assert exp.allow_aliasing is True

def test_exporter_allow_aliasing_overrides_alias_classical_registers_s1_3_s0_146_s0_146():
    exp = Exporter(alias_classical_registers=True, allow_aliasing=False)
    assert exp.allow_aliasing is False

def test_exporter_custom_indent_and_includes_s1_4_s0_147_s0_147():
    exp = Exporter(includes=('custom.inc',), indent='\t')
    assert exp.includes == ['custom.inc']
    assert exp.indent == '\t'

def test_exporter_dumps_returns_string_s1_5_s0_148_s0_148():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = Exporter().dumps(qc)
    assert isinstance(out, str)
    assert 'OPENQASM 3' in out

def test_exporter_dump_writes_to_stream_s1_6_s0_149_s0_149():
    qc = QuantumCircuit(1)
    qc.x(0)
    stream = io.StringIO()
    Exporter().dump(qc, stream)
    assert 'OPENQASM 3' in stream.getvalue()

def test_exporter_disable_constants_keeps_raw_parameter_s1_7_s0_150_s0_150():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    out = Exporter(disable_constants=True).dumps(qc)
    assert 'theta' in out

def test_symbol_table_reserved_keyword_detected_s1_8_s0_151_s0_151():
    st = SymbolTable()
    assert st.symbol_defined('gate') is True
    assert st.symbol_defined('OPENQASM') is True
    assert st.symbol_defined('not_a_keyword') is False

def test_symbol_table_can_shadow_reserved_keyword_false_s1_9_s0_152_s0_152():
    st = SymbolTable()
    assert st.can_shadow_symbol('gate') is False

def test_symbol_table_escaped_name_rename_invalid_identifier_s1_10_s0_153_s0_153():
    st = SymbolTable()
    name = st.escaped_declarable_name('1bad-name', allow_rename=True)
    assert name.startswith('_')
    assert '1bad-name' not in name

def test_symbol_table_escaped_name_no_rename_invalid_raises_s1_11_s0_154_s0_154():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='not a valid identifier'):
        st.escaped_declarable_name('1bad', allow_rename=False)

def test_symbol_table_escaped_name_no_rename_keyword_raises_s1_12_s0_155_s0_155():
    st = SymbolTable()
    with pytest.raises(QASM3ExporterError, match='keyword'):
        st.escaped_declarable_name('gate', allow_rename=False)

def test_symbol_table_escaped_name_shadow_gate_raises_s1_13_s0_156_s0_156():
    st = SymbolTable()
    st.register_gate_without_definition('mygate', XGate())
    with pytest.raises(QASM3ExporterError, match='already defined as a gate'):
        st.escaped_declarable_name('mygate', allow_rename=False)

def test_symbol_table_escaped_name_shadow_variable_raises_s1_14_s0_157_s0_157():
    st = SymbolTable()
    st.register_variable('x', object(), allow_rename=False)
    with pytest.raises(QASM3ExporterError, match='already defined as'):
        st.escaped_declarable_name('x', allow_rename=False)

def test_symbol_table_register_variable_unique_force_global_s1_15_s0_158_s0_158():
    st = SymbolTable()
    st.register_variable('x', object(), allow_rename=True, force_global=True)
    ident = st.register_variable('x', object(), allow_rename=True, force_global=True)
    assert ident.string != 'x'

def test_symbol_table_register_hardware_qubit_s1_16_s0_159_s0_159():
    st = SymbolTable()
    ident = st.register_variable('$0', object(), allow_rename=False, allow_hardware_qubit=True)
    assert ident.string == '$0'

def test_symbol_table_get_variable_missing_raises_s1_17_s0_160_s0_160():
    st = SymbolTable()
    with pytest.raises(KeyError):
        st.get_variable(object())

def test_symbol_table_push_pop_scope_s1_18_s0_161_s0_161():
    st = SymbolTable()
    st.push_scope()
    st.register_variable('x', object(), allow_rename=False)
    assert len(st.variables) == 2
    st.pop_scope()
    assert len(st.variables) == 1

def test_symbol_table_new_context_shares_gates_s1_19_s0_162_s0_162():
    st = SymbolTable()
    st.register_gate_without_definition('g', XGate())
    ctx = st.new_context()
    assert ctx.gates is st.gates
    assert ctx.standard_gate_idents is st.standard_gate_idents

def test_symbol_table_get_gate_unknown_returns_none_s1_20_s0_163_s0_163():
    st = SymbolTable()
    assert st.get_gate(XGate()) is None

def test_symbol_table_register_defcal_s1_21_s0_164_s0_164():
    st = SymbolTable()
    defcal = DefcalInstruction('mycal', 0, 1, None)
    st.register_defcal(defcal)
    assert 'mycal' in st.gates
    assert st.gates['mycal'].canonical is None

def test_gate_canonical_form_standard_gate_s1_22_s0_165_s0_165():
    gate = XGate()
    canonical = _gate_canonical_form(gate)
    assert canonical._standard_gate is not None

def test_gate_canonical_form_controlled_gate_s1_23_s0_166_s0_166():
    gate = CXGate()
    canonical = _gate_canonical_form(gate)
    assert canonical._standard_gate is not None

def test_gate_canonical_form_user_gate_returns_self_s1_24_s0_167_s0_167():
    gate = Gate('custom', 1, [])
    assert _gate_canonical_form(gate) is gate

def test_build_ast_type_bool_s1_25_s0_168_s0_168():
    assert isinstance(_build_ast_type(types.Bool()), ast.BoolType)

def test_build_ast_type_uint_s1_26_s0_169_s0_169():
    t = _build_ast_type(types.Uint(8))
    assert isinstance(t, ast.UintType)
    assert t.size == 8

def test_build_ast_type_float_s1_27_s0_170_s0_170():
    assert isinstance(_build_ast_type(types.Float()), ast.FloatType)

def test_build_ast_type_duration_s1_28_s0_171_s0_171():
    assert isinstance(_build_ast_type(types.Duration()), ast.DurationType)

def test_build_ast_type_unhandled_raises_s1_29_s0_172_s0_172():

    class _FakeKind:
        pass

    class _FakeType:
        kind = _FakeKind()
    with pytest.raises(RuntimeError, match='unhandled expr type'):
        _build_ast_type(_FakeType())

def test_lift_condition_expr_passthrough_s1_30_s0_173_s0_173():
    e = expr.lift(True)
    assert _lift_condition(e) is e

def test_lift_condition_legacy_tuple_s1_31_s0_174_s0_174():
    qc = QuantumCircuit(1, 1)
    lifted = _lift_condition((qc.clbits[0], 1))
    assert isinstance(lifted, expr.Expr)

def test_infer_variable_declaration_plain_parameter_s1_32_s0_175_s0_175():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(theta, 0)
    decl = _infer_variable_declaration(qc, theta, ast.Identifier('theta'))
    assert isinstance(decl, ast.IODeclaration)
    assert decl.modifier == ast.IOModifier.INPUT

def test_builder_build_duration_none_s1_33_s0_176_s0_176():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    assert b.build_duration(None, 'ns') is None

def test_builder_build_duration_ps_converts_to_ns_s1_34_s0_177_s0_177():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    lit = b.build_duration(1000, 'ps')
    assert isinstance(lit, ast.DurationLiteral)
    assert lit.value == 1
    assert lit.unit == ast.DurationUnit.NANOSECOND

def test_builder_build_duration_units_s1_35_s0_178_s0_178():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    for unit, expected in [('ns', ast.DurationUnit.NANOSECOND), ('us', ast.DurationUnit.MICROSECOND), ('ms', ast.DurationUnit.MILLISECOND), ('s', ast.DurationUnit.SECOND), ('dt', ast.DurationUnit.SAMPLE)]:
        lit = b.build_duration(5, unit)
        assert lit.unit == expected

def test_builder_build_duration_expr_unit_s1_36_s0_179_s0_179():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    e = expr.lift(3)
    out = b.build_duration(e, 'expr')
    assert isinstance(out, ast.Expression)

def test_builder_build_integer_non_integral_raises_s1_37_s0_180_s0_180():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    with pytest.raises(QASM3ExporterError, match='not an integer'):
        b.build_integer(1.5)

def test_builder_build_integer_accepts_numpy_like_s1_38_s0_181_s0_181():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    lit = b.build_integer(7)
    assert lit.value == 7

def test_builder_build_delay_with_clbits_raises_s1_39_s0_182_s0_182():
    qc = QuantumCircuit(1, 1)
    qc.delay(10, 0)
    b = _make_builder(qc)
    instr = qc.data[0]
    bad = instr.replace(clbits=[qc.clbits[0]])
    with pytest.raises(QASM3ExporterError, match='classical bits'):
        b.build_delay(bad)

def test_builder_defcal_unsupported_return_type_raises_s1_40_s0_183_s0_183():
    qc = QuantumCircuit(1)
    qc.x(0)
    b = _make_builder(qc)
    defcal = DefcalInstruction('x', 0, 1, types.Uint(8))
    with pytest.raises(QASM3ExporterError, match='unsupported classical type'):
        b.build_defcal_call(qc.data[0], defcal)

def test_builder_defcal_signature_mismatch_raises_s1_41_s0_184_s0_184():
    qc = QuantumCircuit(1)
    qc.x(0)
    b = _make_builder(qc)
    defcal = DefcalInstruction('x', 0, 2, None)
    with pytest.raises(QASM3ExporterError, match='inconsistent'):
        b.build_defcal_call(qc.data[0], defcal)

def test_builder_annotation_no_handler_raises_s1_42_s0_185_s0_185():
    from qiskit.circuit import Annotation
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    ann = Annotation('my.namespace', 'payload')
    with pytest.raises(QASM3ExporterError, match='No configured annotation serializer'):
        b.build_annotation(ann)

def test_build_quantum_declarations_with_layout_uses_hardware_qubits_s1_43_s0_186_s0_186():
    qc = QuantumCircuit(2)
    qc.x(0)
    from qiskit.transpiler import Layout
    qc._layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    b = _make_builder(qc)
    decls = b.build_quantum_declarations()
    assert decls == []

def test_build_expression_bool_value_s1_44_s0_187_s0_187():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_expression(expr.lift(True))
    assert isinstance(out, ast.BooleanLiteral)

def test_build_expression_uint_value_s1_45_s0_188_s0_188():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_expression(expr.lift(5))
    assert isinstance(out, ast.IntegerLiteral)

def test_build_expression_float_value_s1_46_s0_189_s0_189():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_expression(expr.lift(1.5))
    assert isinstance(out, ast.FloatLiteral)

def test_build_expression_cast_s1_47_s0_190_s0_190():
    qc = QuantumCircuit(1)
    b = _make_builder(qc)
    out = b.build_expression(expr.cast(expr.lift(1), types.Uint(8)))
    assert isinstance(out, ast.Cast)

def test_dumps_empty_circuit_s1_48_s0_191_s0_191():
    qc = QuantumCircuit()
    out = dumps(qc)
    assert 'OPENQASM 3' in out

def test_dumps_circuit_with_barrier_and_reset_s1_49_s0_192_s0_192():
    qc = QuantumCircuit(2)
    qc.barrier()
    qc.reset(0)
    out = dumps(qc)
    assert 'barrier' in out
    assert 'reset' in out

def test_dumps_circuit_with_measure_s1_50_s0_193_s0_193():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    out = dumps(qc)
    assert 'measure' in out

def test_dumps_circuit_with_loose_bits_s1_51_s0_194_s0_194():
    qc = QuantumCircuit([Qubit()], [Clbit()])
    qc.x(0)
    out = dumps(qc)
    assert '_qubit' in out
    assert '_bit' in out

def test_dumps_circuit_with_parameter_expression_s1_52_s0_195_s0_195():
    qc = QuantumCircuit(1)
    theta = Parameter('theta')
    qc.rx(2 * theta + 1, 0)
    out = dumps(qc)
    assert 'theta' in out

def test_dumps_circuit_with_delay_s1_53_s0_196_s0_196():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit='ns')
    out = dumps(qc)
    assert 'delay' in out

def test_dumps_circuit_with_input_var_s1_54_s0_197_s0_197():
    qc = QuantumCircuit(1)
    var = expr.Var.new('x', types.Bool())
    qc.add_input(var)
    qc.if_test(var, QuantumCircuit(1), [0], [])
    out = dumps(qc)
    assert 'input' in out

def test_dumps_circuit_with_declared_var_s1_55_s0_198_s0_198():
    qc = QuantumCircuit(1)
    var = expr.Var.new('y', types.Uint(8))
    qc.add_var(var, 0)
    out = dumps(qc)
    assert 'uint' in out

def test_dumps_circuit_with_stretch_s1_56_s0_199_s0_199():
    qc = QuantumCircuit(1)
    stretch = qc.add_stretch('s')
    qc.delay(stretch, 0)
    out = dumps(qc)
    assert 'stretch' in out

def test_dumps_circuit_with_custom_basis_gate_s1_57_s0_200_s0_200():
    qc = QuantumCircuit(1)
    qc.append(Gate('mygate', 1, []), [0])
    out = Exporter(basis_gates=('mygate',)).dumps(qc)
    assert 'mygate' in out

def test_dumps_circuit_with_standard_gate_uses_stdgates_s1_58_s0_201_s0_201():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = dumps(qc)
    assert 'h ' in out or 'h(' in out

def test_dumps_circuit_with_controlled_gate_s1_59_s0_202_s0_202():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    out = dumps(qc)
    assert 'cx' in out

def test_dumps_circuit_with_rz_parameter_s1_60_s0_203_s0_203():
    qc = QuantumCircuit(1)
    qc.rz(math.pi / 2, 0)
    out = dumps(qc)
    assert 'rz' in out

def test_dumps_circuit_with_while_loop_s1_61_s0_204_s0_204():
    qc = QuantumCircuit(1, 1)
    body = QuantumCircuit(1, 1)
    body.x(0)
    qc.while_loop((qc.clbits[0], 1), body, [0], [0])
    out = dumps(qc)
    assert 'while' in out

def test_dumps_circuit_with_if_else_s1_62_s0_205_s0_205():
    qc = QuantumCircuit(1, 1)
    true_body = QuantumCircuit(1, 1)
    true_body.x(0)
    false_body = QuantumCircuit(1, 1)
    false_body.z(0)
    qc.if_else((qc.clbits[0], 1), true_body, false_body, [0], [0])
    out = dumps(qc)
    assert 'if' in out
    assert 'else' in out
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.qasm3 import dumps

def test_register_bit_subscript_indices_start_at_zero_s1_1_s0_206():
    """Register bits must be registered under q[0], q[1], ..., not q[1], q[2], ..."""
    qc = QuantumCircuit(QuantumRegister(3, 'q'))
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dumps(qc)
    assert 'q[0]' in out
    assert 'q[1]' in out
    assert 'q[2]' in out
    assert 'q[3]' not in out

# === Segment 1 ===
def test_annotation_handlers_and_implicit_defcals_not_copied_s1_1():
    """The builder must store the passed-in annotation_handlers and implicit_defcals objects
    directly (no shallow copy), so identity is preserved."""
    from qiskit import QuantumCircuit
    from qiskit.qasm3.exporter import QASM3Builder
    qc = QuantumCircuit(1)
    handlers = {'custom': lambda *args, **kwargs: None}
    defcals = {'mygate': 'gate mygate q {}'}
    builder = QASM3Builder(qc, includeslist=[], basis_gates=[], disable_constants=False, allow_aliasing=False, annotation_handlers=handlers, implicit_defcals=defcals)
    assert builder.annotation_handlers is handlers
    assert builder.implicit_defcals is defcals
