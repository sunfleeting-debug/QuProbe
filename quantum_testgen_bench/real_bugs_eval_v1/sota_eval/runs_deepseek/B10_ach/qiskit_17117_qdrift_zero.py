# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli
from qiskit.exceptions import QiskitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_evolution(paulis, time=1.0):
    op = SparsePauliOp.from_list(paulis)
    return PauliEvolutionGate(op, time=time)

def test_qdrift_init_defaults_s0_1_s0_1():
    qdrift = QDrift()
    assert qdrift.reps == 1
    assert qdrift.insert_barriers is False
    assert qdrift.preserve_order is True
    assert qdrift.sampled_ops is None
    assert qdrift.rng is not None

def test_qdrift_init_custom_args_s0_2_s0_2():
    qdrift = QDrift(reps=3, insert_barriers=True, cx_structure='fountain', seed=42, wrap=True, preserve_order=False)
    assert qdrift.reps == 3
    assert qdrift.insert_barriers is True
    assert qdrift.preserve_order is False

def test_qdrift_seed_reproducibility_s0_3_s0_3():
    evo = _make_evolution([('ZZ', 1.0), ('XX', 0.5), ('YY', 0.25)], time=1.0)
    q1 = QDrift(reps=2, seed=123)
    q2 = QDrift(reps=2, seed=123)
    r1 = q1.expand(evo)
    r2 = q2.expand(evo)
    assert r1 == r2

def test_qdrift_expand_returns_list_of_tuples_s0_4_s0_4():
    evo = _make_evolution([('ZZ', 1.0), ('XX', 0.5)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    assert isinstance(result, list)
    assert len(result) > 0
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 3
        label, indices, coeff = item
        assert isinstance(label, str)
        assert isinstance(indices, (tuple, list))
        assert isinstance(coeff, float)

def test_qdrift_expand_num_gates_formula_s0_5_s0_5():
    paulis = [('ZZ', 1.0), ('XX', 0.5)]
    time = 1.0
    reps = 2
    evo = _make_evolution(paulis, time=time)
    qdrift = QDrift(reps=reps, seed=7)
    result = qdrift.expand(evo)
    lambd = 1.5
    expected_num = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(result) == expected_num

def test_qdrift_expand_rescaled_time_s0_6_s0_6():
    paulis = [('ZZ', 1.0), ('XX', 0.5)]
    time = 1.0
    reps = 1
    evo = _make_evolution(paulis, time=time)
    qdrift = QDrift(reps=reps, seed=11)
    result = qdrift.expand(evo)
    lambd = 1.5
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    expected_time = 2 * lambd / num_gates * time
    for _, _, coeff in result:
        assert coeff == pytest.approx(expected_time)

def test_qdrift_expand_identity_zero_time_s0_7_s0_7():
    evo = _make_evolution([('ZZ', 1.0)], time=0.0)
    qdrift = QDrift(reps=1, seed=0)
    assert qdrift.expand(evo) == []

def test_qdrift_expand_identity_zero_coeffs_s0_8_s0_8():
    evo = _make_evolution([('ZZ', 0.0), ('XX', 0.0)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    assert qdrift.expand(evo) == []

def test_qdrift_expand_negative_coeff_sign_preserved_s0_9_s0_9():
    evo = _make_evolution([('ZZ', -1.0), ('XX', 0.5)], time=1.0)
    qdrift = QDrift(reps=1, seed=3)
    result = qdrift.expand(evo)
    assert len(result) > 0
    for _, _, coeff in result:
        assert coeff != 0

def test_qdrift_expand_list_of_operators_s0_10_s0_10():
    op1 = SparsePauliOp.from_list([('ZZ', 1.0)])
    op2 = SparsePauliOp.from_list([('XX', 0.5)])
    evo = PauliEvolutionGate([op1, op2], time=1.0)
    qdrift = QDrift(reps=1, seed=5)
    result = qdrift.expand(evo)
    assert len(result) > 0

def test_qdrift_expand_preserve_order_false_s0_11_s0_11():
    evo = _make_evolution([('ZZ', 1.0), ('XX', 0.5), ('YY', 0.25)], time=1.0)
    qdrift = QDrift(reps=1, seed=9, preserve_order=False)
    result = qdrift.expand(evo)
    assert len(result) > 0

def test_qdrift_expand_single_pauli_s0_12_s0_12():
    evo = _make_evolution([('ZZ', 1.0)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    assert len(result) > 0
    for label, indices, coeff in result:
        assert label == 'ZZ'
        assert list(indices) == [0, 1]

def test_qdrift_expand_weights_distribution_s0_13_s0_13():
    evo = _make_evolution([('ZZ', 10.0), ('XX', 0.01)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    labels = [label for label, _, _ in result]
    assert labels.count('ZZ') > labels.count('XX')

def test_qdrift_expand_returns_real_coefficients_s0_14_s0_14():
    evo = _make_evolution([('ZZ', 1.0), ('XX', 0.5)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    for _, _, coeff in result:
        assert np.isreal(coeff)
        assert isinstance(coeff, float)

def test_qdrift_expand_indices_are_sequences_s0_15_s0_15():
    evo = _make_evolution([('ZZ', 1.0), ('XX', 0.5)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    for _, indices, _ in result:
        assert isinstance(indices, (tuple, list))
        assert all((isinstance(i, int) for i in indices))

def test_qdrift_expand_three_qubit_pauli_s0_16_s0_16():
    evo = _make_evolution([('ZZZ', 1.0), ('XXX', 0.5)], time=1.0)
    qdrift = QDrift(reps=1, seed=0)
    result = qdrift.expand(evo)
    assert len(result) > 0
    for label, indices, _ in result:
        assert len(label) == 3
        assert len(indices) == 3
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli
from qiskit.exceptions import QiskitError
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate(operator, time=1.0):
    return PauliEvolutionGate(operator, time=time)

def test_qdrift_default_attributes_s1_1_s0_17():
    qdrift = QDrift()
    assert qdrift.reps == 1
    assert qdrift.insert_barriers is False
    assert qdrift.preserve_order is True
    assert qdrift.sampled_ops is None
    assert qdrift.rng is not None

def test_qdrift_seed_reproducibility_s1_2_s0_18():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0), ('Y', 0.5)])
    gate = _make_gate(op, time=1.5)
    q1 = QDrift(seed=42)
    q2 = QDrift(seed=42)
    res1 = q1.expand(gate)
    res2 = q2.expand(gate)
    assert res1 == res2

def test_qdrift_different_seeds_differ_s1_3_s0_19():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0), ('Y', 0.5)])
    gate = _make_gate(op, time=1.5)
    q1 = QDrift(seed=1)
    q2 = QDrift(seed=2)
    res1 = q1.expand(gate)
    res2 = q2.expand(gate)
    assert res1 != res2

def test_qdrift_zero_time_returns_empty_s1_4_s0_20():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0)])
    gate = _make_gate(op, time=0.0)
    qdrift = QDrift(seed=0)
    assert qdrift.expand(gate) == []

def test_qdrift_zero_coefficients_returns_empty_s1_5_s0_21():
    op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(seed=0)
    assert qdrift.expand(gate) == []

def test_qdrift_negative_coefficients_handled_s1_6_s0_22():
    op = SparsePauliOp.from_list([('X', -1.0), ('Z', 2.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    for pauli_str, indices, coeff in result:
        assert isinstance(pauli_str, str)
        assert isinstance(indices, (tuple, list))
        assert isinstance(coeff, float)

def test_qdrift_num_gates_formula_s1_7_s0_23():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    time = 1.0
    reps = 2
    gate = _make_gate(op, time=time)
    qdrift = QDrift(reps=reps, seed=0)
    result = qdrift.expand(gate)
    lambd = 2.0
    expected_num = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(result) == expected_num

def test_qdrift_rescaled_time_value_s1_8_s0_24():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    time = 1.0
    gate = _make_gate(op, time=time)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    lambd = 2.0
    num_gates = len(result)
    expected_time = 2 * lambd / num_gates * time
    for _, _, coeff in result:
        assert coeff == pytest.approx(expected_time)

def test_qdrift_list_of_operators_s1_9_s0_25():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 2.0)])
    gate = _make_gate([op1, op2], time=1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    pauli_strings = {p[0] for p in result}
    assert pauli_strings.issubset({'X', 'Z'})

def test_qdrift_preserve_order_false_reorders_s1_10_s0_26():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0), ('Y', 1.0)])
    gate = _make_gate(op, time=2.0)
    q1 = QDrift(seed=7, preserve_order=True)
    q2 = QDrift(seed=7, preserve_order=False)
    res1 = q1.expand(gate)
    res2 = q2.expand(gate)
    assert len(res1) == len(res2)
    assert sorted((p[0] for p in res1)) == sorted((p[0] for p in res2))

def test_qdrift_insert_barriers_flag_s1_11_s0_27():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(insert_barriers=True, seed=0)
    assert qdrift.insert_barriers is True
    result = qdrift.expand(gate)
    assert len(result) > 0

def test_qdrift_cx_structure_flag_s1_12_s0_28():
    op = SparsePauliOp.from_list([('XX', 1.0), ('ZZ', 1.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(cx_structure='fountain', seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0

def test_qdrift_wrap_flag_s1_13_s0_29():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(wrap=True, seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0

def test_qdrift_single_pauli_operator_s1_14_s0_30():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    for pauli_str, indices, coeff in result:
        assert pauli_str == 'X'

def test_qdrift_multi_qubit_pauli_s1_15_s0_31():
    op = SparsePauliOp.from_list([('XYZ', 1.0), ('ZZZ', 2.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    for pauli_str, indices, coeff in result:
        assert len(pauli_str) == 3
        assert len(indices) == 3

def test_qdrift_reps_affects_num_gates_s1_16_s0_32():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=1.0)
    q1 = QDrift(reps=1, seed=0)
    q2 = QDrift(reps=3, seed=0)
    res1 = q1.expand(gate)
    res2 = q2.expand(gate)
    assert len(res2) == 3 * len(res1)

def test_qdrift_sampled_ops_initially_none_s1_17_s0_33():
    qdrift = QDrift(seed=0)
    assert qdrift.sampled_ops is None

def test_qdrift_rng_is_numpy_generator_s1_18_s0_34():
    qdrift = QDrift(seed=123)
    assert isinstance(qdrift.rng, np.random.Generator)

def test_qdrift_expand_returns_list_of_tuples_s1_19_s0_35():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert isinstance(result, list)
    for item in result:
        assert isinstance(item, tuple)
        assert len(item) == 3
        assert isinstance(item[0], str)
        assert isinstance(item[1], (tuple, list))
        assert isinstance(item[2], float)

def test_qdrift_very_small_time_s1_20_s0_36():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=1e-06)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) == 1

def test_qdrift_large_coefficients_s1_21_s0_37():
    op = SparsePauliOp.from_list([('X', 100.0), ('Z', 200.0)])
    gate = _make_gate(op, time=0.01)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    lambd = 300.0
    expected_num = math.ceil(2 * lambd ** 2 * 0.01 ** 2 * 1)
    assert len(result) == expected_num

def test_qdrift_negative_time_s1_22_s0_38():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = _make_gate(op, time=-1.0)
    qdrift = QDrift(seed=0)
    result = qdrift.expand(gate)
    assert len(result) > 0
    for _, _, coeff in result:
        assert coeff < 0

# === Segment 1 ===
import numpy as np
from qiskit.synthesis.evolution.qdrift import QDrift

def test_qdrift_rng_none_seed_is_not_deterministically_zero_s1_1():
    q1 = QDrift(seed=None)
    q2 = QDrift(seed=None)
    draws1 = q1.rng.random(10)
    draws2 = q2.rng.random(10)
    assert not np.array_equal(draws1, draws2)
